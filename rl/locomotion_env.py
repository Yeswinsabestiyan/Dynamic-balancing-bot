"""Gymnasium environment for Phase 9 wheel-only PPO locomotion."""

import dataclasses
import sys
from typing import Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco

from rl.config import DESC_ROOT, LocomotionRLConfig
from rl.observations import LOCO_OBS_SCALES, LocomotionObservationExtractor, OBS_CLIP
from rl.rewards import compute_locomotion_reward

if str(DESC_ROOT) not in sys.path:
    sys.path.insert(0, str(DESC_ROOT))

from config.lqr_config import LQRConfig
from estimators.state_estimator import EstimatedState, StateEstimator


class DynamicLocomotionEnv(gym.Env):
    """Wheel-only PPO locomotion environment with sensor-only 17D observations.

    Action space:
        Box(-1.0, 1.0, shape=(2,), dtype=float32) -> [wheel_R_torque, wheel_L_torque]
        scaled by wheel_torque_limit_nm (1.0 Nm).
        Hip and knee joints are held at 0 rad by the validated Phase 4/6 sensor-driven PD+FF.

    Observation space:
        17D normalized vector built strictly from StateEstimator, MuJoCo joint/wheel/gyro
        sensors, the rate-limited target velocity command, and velocity tracking error.
    """

    metadata = {"render_modes": ["human"], "render_fps": 100}

    def __init__(
        self,
        config: LocomotionRLConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or LocomotionRLConfig()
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
        self.obs_extractor = LocomotionObservationExtractor(self.model)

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

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-OBS_CLIP,
            high=OBS_CLIP,
            shape=(len(LOCO_OBS_SCALES),),
            dtype=np.float32,
        )

        self.dt_rl = self.cfg.frame_skip * self.model.opt.timestep
        self.max_steps = int(round(self.cfg.episode_duration_s / self.dt_rl))
        self._cmd_change_steps = max(1, int(round(self.cfg.cmd_change_interval_s / self.dt_rl)))

        self._step_count = 0
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._last_est: EstimatedState | None = None
        self._v_target = 0.0
        self._v_cmd = 0.0
        self._q_hip_ref = 0.0
        self._q_knee_ref = 0.0
        self._command_schedule: list[tuple[float, float]] | None = None
        self._schedule_idx = 0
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
        targets = (self._q_hip_ref, self._q_knee_ref, self._q_hip_ref, self._q_knee_ref)
        for idx, (aid, q_sadr, v_sadr, ff_nm) in enumerate(self.leg_sensor_channels):
            q_leg = float(self.data.sensordata[q_sadr])
            v_leg = float(self.data.sensordata[v_sadr])
            tau_l = -self.cfg.leg_kp * (q_leg - targets[idx]) - self.cfg.leg_kd * v_leg + ff_nm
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

    def set_velocity_target(self, target_vel_mps: float) -> None:
        """Set requested target velocity (m/s); _v_cmd ramps smoothly toward it."""
        self._v_target = float(
            np.clip(target_vel_mps, -self.cfg.max_vel_cmd_mps, self.cfg.max_vel_cmd_mps)
        )

    def _sample_target_velocity(self) -> float:
        if self.np_random.random() < self.cfg.zero_cmd_prob:
            return 0.0
        m = self.cfg.max_vel_cmd_mps
        return float(self.np_random.uniform(-m, m))

    def _update_velocity_command(self) -> None:
        if self._command_schedule is not None:
            t = self._step_count * self.dt_rl
            while (
                self._schedule_idx + 1 < len(self._command_schedule)
                and self._command_schedule[self._schedule_idx + 1][0] <= t
            ):
                self._schedule_idx += 1
            self._v_target = float(self._command_schedule[self._schedule_idx][1])
        elif self.cfg.command_mode == "random_steps" and self._step_count > 0:
            if self._step_count % self._cmd_change_steps == 0:
                self._v_target = self._sample_target_velocity()

        dv = self._v_target - self._v_cmd
        if abs(self._v_target) > abs(self._v_cmd) and (self._v_target * self._v_cmd >= 0.0):
            rate = self.cfg.max_accel_mps2
        else:
            rate = self.cfg.max_decel_mps2
        max_step = rate * self.dt_rl
        self._v_cmd += float(np.clip(dv, -max_step, max_step))
        if abs(self._v_target) < 1e-6 and abs(self._v_cmd) < 1e-6:
            self._v_cmd = 0.0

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

        self._command_schedule = None
        self._schedule_idx = 0
        self._v_cmd = 0.0
        if options and "command_schedule" in options:
            self._command_schedule = list(options["command_schedule"])
            self._v_target = float(self._command_schedule[0][1])
        elif options and "target_vel_mps" in options:
            self._v_target = float(options["target_vel_mps"])
        elif self.cfg.command_mode == "zero":
            self._v_target = 0.0
        else:
            self._v_target = self._sample_target_velocity()

        if self.cfg.crouch_q_range > 0.0:
            self._q_hip_ref = float(self.np_random.uniform(0.0, self.cfg.crouch_q_range))
            self._q_knee_ref = -2.0 * self._q_hip_ref
        else:
            self._q_hip_ref = 0.0
            self._q_knee_ref = 0.0

        mujoco.mj_resetData(self.model, self.data)
        if self._q_hip_ref != 0.0:
            for jname, qval in (
                ("hip_R", self._q_hip_ref), ("hip_L", self._q_hip_ref),
                ("knee_R", self._q_knee_ref), ("knee_L", self._q_knee_ref),
            ):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                self.data.qpos[self.model.jnt_qposadr[jid]] = qval
        # Compute exact equilibrium pitch and wheel-to-base height for current leg posture
        from rl.leg_env import compute_dynamic_theta_eq, compute_kinematic_height
        th_eq = compute_dynamic_theta_eq(self._q_hip_ref, self._q_knee_ref, self._q_hip_ref, self._q_knee_ref)
        h_stand = compute_kinematic_height(self._q_hip_ref, self._q_knee_ref, self._q_hip_ref, self._q_knee_ref, 0.0)
        dz_wb = h_stand - self.cfg.wheel_radius_m
        th0 = th_eq + np.deg2rad(init_err_deg)
        self.data.qpos[self.free_qpos_adr] = dz_wb * np.sin(th0)
        self.data.qpos[self.free_qpos_adr + 2] = self.cfg.wheel_radius_m + dz_wb * np.cos(th0)
        self.data.qpos[self.free_qpos_adr + 3 : self.free_qpos_adr + 7] = [
            np.cos(th0 / 2.0),
            0.0,
            np.sin(th0 / 2.0),
            0.0,
        ]
        mujoco.mj_forward(self.model, self.data)

        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        mujoco.mj_rnePostConstraint(self.model, self.data)
        mujoco.mj_sensorAcc(self.model, self.data)
        self._refresh_sensors()

        self.estimator.reset(self.data)
        self._last_est = self.estimator.update(self.data)
        self._step_count = 0
        self._prev_action = np.zeros(2, dtype=np.float32)

        obs = self.obs_extractor.build_locomotion(self._last_est, self.data, self._v_cmd)
        info = {
            "init_pitch_err_deg": init_err_deg,
            "target_vel_mps": self._v_target,
            "cmd_vel_mps": self._v_cmd,
            **self._ground_truth_info(),
        }
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._update_velocity_command()
        if self.cfg.crouch_q_range > 0.0 and self._step_count > 0 and self._step_count % self._cmd_change_steps == 0:
            self._q_hip_ref = float(self.np_random.uniform(0.0, self.cfg.crouch_q_range))
            self._q_knee_ref = -2.0 * self._q_hip_ref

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

        if self.cfg.crouch_q_range > 0.0:
            from rl.leg_env import compute_dynamic_theta_eq
            s = self.obs_extractor.sensor_adrs
            th_eq = compute_dynamic_theta_eq(
                float(self.data.sensordata[s[0]]), float(self.data.sensordata[s[4]]),
                float(self.data.sensordata[s[2]]), float(self.data.sensordata[s[6]]),
            )
            est_for_obs = dataclasses.replace(self._last_est, pitch_err_rad=self._last_est.pitch_rad - th_eq)
        else:
            est_for_obs = self._last_est

        gt = self._ground_truth_info()
        pitch_exceeded = abs(gt["gt_pitch_err_rad"]) > np.deg2rad(self.cfg.max_pitch_err_deg)
        collapsed = gt["gt_base_z_m"] < self.cfg.min_base_z_m
        fell = bool((not finite) or pitch_exceeded or collapsed)

        terminated = fell
        truncated = bool((not terminated) and (self._step_count >= self.max_steps))

        yaw_rate = self.obs_extractor.get_yaw_rate(self.data)
        reward, reward_terms = compute_locomotion_reward(
            est_for_obs, self._v_cmd, yaw_rate, act, self._prev_action, fell, self.cfg.loco_reward
        )
        self._prev_action = act.copy()

        obs = (
            np.zeros(self.observation_space.shape, dtype=np.float32)
            if not finite
            else self.obs_extractor.build_locomotion(est_for_obs, self.data, self._v_cmd)
        )

        info = {
            **gt,
            **reward_terms,
            "target_vel_mps": self._v_target,
            "cmd_vel_mps": self._v_cmd,
            "est_pitch_err_rad": self._last_est.pitch_err_rad,
            "est_x_m": self._last_est.x_m,
            "est_x_dot_mps": self._last_est.x_dot_mps,
            "wheel_tau_r_nm": tau_r,
            "wheel_tau_l_nm": tau_l,
            "wheel_saturated": bool(abs(action[0]) >= 0.999 or abs(action[1]) >= 0.999),
            "fell": fell,
        }
        return obs, reward, terminated, truncated, info
