"""Gymnasium environment for wheel-only PPO balancing on the MuJoCo Dynamic Balancing Bot."""

import sys
from typing import Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco

from rl.config import DESC_ROOT, RLConfig
from rl.observations import OBS_CLIP, OBS_SCALES, SensorObservationExtractor
from rl.rewards import compute_reward

if str(DESC_ROOT) not in sys.path:
    sys.path.insert(0, str(DESC_ROOT))

from config.lqr_config import LQRConfig
from estimators.state_estimator import EstimatedState, StateEstimator


class DynamicBalancingEnv(gym.Env):
    """Wheel-only PPO balancing environment with sensor-only observations.

    Action space:
        Box(-1.0, 1.0, shape=(2,), dtype=float32) -> [wheel_R_torque, wheel_L_torque]
        scaled by wheel_torque_limit_nm (1.0 Nm).
        Hip and knee joints are held at 0 rad by the validated Phase 4/6 sensor-driven PD+FF.

    Observation space:
        14D normalized vector built strictly from StateEstimator and MuJoCo joint/wheel sensors.
    """

    metadata = {"render_modes": ["human"], "render_fps": 100}

    def __init__(
        self,
        config: RLConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or RLConfig()
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_path(str(self.cfg.model_path))
        self.data = mujoco.MjData(self.model)

        lqr_cfg = LQRConfig(
            theta_eq_rad=self.cfg.theta_eq_rad,
            wheel_radius_m=self.cfg.wheel_radius_m,
            base_to_wheel_z_m=self.cfg.base_to_wheel_z_m,
            wheel_torque_limit_nm=self.cfg.wheel_torque_limit_nm,
            leg_torque_limit_nm=self.cfg.leg_torque_limit_nm,
            leg_kp=self.cfg.leg_kp,
            leg_kd=self.cfg.leg_kd,
            leg_ff_hip_nm=self.cfg.leg_ff_hip_nm,
            leg_ff_knee_nm=self.cfg.leg_ff_knee_nm,
        )
        self.estimator = StateEstimator(self.model, config=lqr_cfg)
        self.obs_extractor = SensorObservationExtractor(self.model)

        # Named lookups for actuators, leg sensors, and reset/termination bodies
        self.base_bid = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.wr_bid = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "wheel_R")
        self.wl_bid = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "wheel_L")

        free_jid = int(self.model.body_jntadr[self.base_bid])
        self.free_qpos_adr = int(self.model.jnt_qposadr[free_jid])

        self.wr_act_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_R_torque")
        self.wl_act_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_L_torque")

        self.leg_sensor_channels = [
            self._build_leg_sensor_channel("hip_R", "hip_R_torque", self.cfg.leg_ff_hip_nm),
            self._build_leg_sensor_channel("knee_R", "knee_R_torque", self.cfg.leg_ff_knee_nm),
            self._build_leg_sensor_channel("hip_L", "hip_L_torque", self.cfg.leg_ff_hip_nm),
            self._build_leg_sensor_channel("knee_L", "knee_L_torque", self.cfg.leg_ff_knee_nm),
        ]

        # Gymnasium spaces
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-OBS_CLIP,
            high=OBS_CLIP,
            shape=(len(OBS_SCALES),),
            dtype=np.float32,
        )

        self.max_steps = int(round(self.cfg.episode_duration_s / (self.cfg.frame_skip * self.model.opt.timestep)))
        self._step_count = 0
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._last_est: EstimatedState | None = None
        self._vel_buf_r = np.zeros(6, dtype=float)
        self._vel_buf_l = np.zeros(6, dtype=float)

    def _require_id(self, obj_type: mujoco.mjtObj, name: str) -> int:
        oid = mujoco.mj_name2id(self.model, obj_type, name)
        if oid < 0:
            raise ValueError(f"MuJoCo object not found: {name}")
        return int(oid)

    def _build_leg_sensor_channel(self, joint_name: str, act_name: str, ff_nm: float) -> tuple[int, int, int, float]:
        aid = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
        pos_sid = self._require_id(mujoco.mjtObj.mjOBJ_SENSOR, f"{joint_name}_pos")
        vel_sid = self._require_id(mujoco.mjtObj.mjOBJ_SENSOR, f"{joint_name}_vel")
        return (aid, int(self.model.sensor_adr[pos_sid]), int(self.model.sensor_adr[vel_sid]), ff_nm)

    def _refresh_sensors(self) -> None:
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)
        mujoco.mj_sensorPos(self.model, self.data)
        mujoco.mj_sensorVel(self.model, self.data)

    def _apply_leg_pd(self) -> None:
        for aid, q_sadr, v_sadr, ff_nm in self.leg_sensor_channels:
            q_leg = float(self.data.sensordata[q_sadr])
            v_leg = float(self.data.sensordata[v_sadr])
            tau_l = -self.cfg.leg_kp * q_leg - self.cfg.leg_kd * v_leg + ff_nm
            self.data.ctrl[aid] = float(
                np.clip(tau_l, -self.cfg.leg_torque_limit_nm, self.cfg.leg_torque_limit_nm)
            )

    def _true_pitch_rad(self) -> float:
        qw, qx, qy, qz = self.data.qpos[self.free_qpos_adr + 3 : self.free_qpos_adr + 7]
        return float(np.arctan2(2.0 * (qw * qy - qz * qx), 1.0 - 2.0 * (qx * qx + qy * qy)))

    def _ground_truth_info(self) -> dict[str, float]:
        x_m = 0.5 * float(self.data.xpos[self.wr_bid][0] + self.data.xpos[self.wl_bid][0])
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.wr_bid, self._vel_buf_r, 0)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.wl_bid, self._vel_buf_l, 0)
        x_dot = 0.5 * float(self._vel_buf_r[3] + self._vel_buf_l[3])
        pitch_rad = self._true_pitch_rad()
        return {
            "gt_x_m": x_m,
            "gt_x_dot_mps": x_dot,
            "gt_pitch_err_rad": pitch_rad - self.cfg.theta_eq_rad,
            "gt_base_z_m": float(self.data.qpos[self.free_qpos_adr + 2]),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        if options and "init_pitch_deg" in options:
            init_err_deg = float(options["init_pitch_deg"])
        else:
            r = self.cfg.init_pitch_range_deg
            init_err_deg = float(self.np_random.uniform(-r, r))

        mujoco.mj_resetData(self.model, self.data)
        th0 = self.cfg.theta_eq_rad + np.deg2rad(init_err_deg)
        self.data.qpos[self.free_qpos_adr] = self.cfg.base_to_wheel_z_m * np.sin(th0)
        self.data.qpos[self.free_qpos_adr + 2] = (
            self.cfg.wheel_radius_m + self.cfg.base_to_wheel_z_m * np.cos(th0)
        )
        self.data.qpos[self.free_qpos_adr + 3 : self.free_qpos_adr + 7] = [
            np.cos(th0 / 2.0),
            0.0,
            np.sin(th0 / 2.0),
            0.0,
        ]
        mujoco.mj_forward(self.model, self.data)

        # Supported static contact at t=0 so imu_acc observes initial tilt
        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        mujoco.mj_rnePostConstraint(self.model, self.data)
        mujoco.mj_sensorAcc(self.model, self.data)
        self._refresh_sensors()

        self.estimator.reset(self.data)
        self._last_est = self.estimator.update(self.data)
        self._step_count = 0
        self._prev_action = np.zeros(2, dtype=np.float32)

        obs = self.obs_extractor.build(self._last_est, self.data)
        info = {"init_pitch_err_deg": init_err_deg, **self._ground_truth_info()}
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        tau_r = float(act[0]) * self.cfg.wheel_torque_limit_nm
        tau_l = float(act[1]) * self.cfg.wheel_torque_limit_nm

        finite = True
        for _ in range(self.cfg.frame_skip):
            self._refresh_sensors()
            self._last_est = self.estimator.update(self.data)
            self._apply_leg_pd()
            self.data.ctrl[self.wr_act_id] = tau_r
            self.data.ctrl[self.wl_act_id] = tau_l
            mujoco.mj_step(self.model, self.data)
            if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
                finite = False
                break

        self._refresh_sensors()
        self._last_est = self.estimator.update(self.data)
        self._step_count += 1

        gt = self._ground_truth_info()
        pitch_exceeded = abs(gt["gt_pitch_err_rad"]) > np.deg2rad(self.cfg.max_pitch_err_deg)
        collapsed = gt["gt_base_z_m"] < self.cfg.min_base_z_m
        fell = bool((not finite) or pitch_exceeded or collapsed)

        terminated = fell
        truncated = bool((not terminated) and (self._step_count >= self.max_steps))

        reward, reward_terms = compute_reward(
            self._last_est, act, self._prev_action, fell, self.cfg.reward
        )
        self._prev_action = act.copy()

        obs = (
            np.zeros(self.observation_space.shape, dtype=np.float32)
            if not finite
            else self.obs_extractor.build(self._last_est, self.data)
        )

        info = {
            **gt,
            **reward_terms,
            "est_pitch_err_rad": self._last_est.pitch_err_rad,
            "est_x_m": self._last_est.x_m,
            "est_x_dot_mps": self._last_est.x_dot_mps,
            "wheel_tau_r_nm": tau_r,
            "wheel_tau_l_nm": tau_l,
            "wheel_saturated": bool(abs(action[0]) >= 0.999 or abs(action[1]) >= 0.999),
            "fell": fell,
        }
        return obs, reward, terminated, truncated, info
