"""Phase 11 Gymnasium environment for learned 4-DOF adaptive leg control.

Architecture:
- Phase 11 PPO controls the 4 leg actuators directly (hip_R, knee_R, hip_L, knee_L)
  via pure learned torques (bounded to +-max_learned_leg_tau_nm within +-5 Nm limits),
  without classical leg PD targets.
- Frozen Phase 9 PPO locomotion policy controls the 2 wheel actuators (+-1 Nm) at 100 Hz.
- All observations (20D) are sensor-derived (StateEstimator + joint/wheel sensors + h_target).
"""

import dataclasses
import sys
from typing import Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
from stable_baselines3 import PPO
import torch

from rl.config import DESC_ROOT, LegRLConfig, LegRewardConfig
from rl.observations import LocomotionObservationExtractor

if str(DESC_ROOT) not in sys.path:
    sys.path.insert(0, str(DESC_ROOT))

from config.lqr_config import LQRConfig
from estimators.state_estimator import EstimatedState, StateEstimator


LEG_JOINT_NAMES = ("hip_R", "knee_R", "hip_L", "knee_L")
LEG_ACT_NAMES = ("hip_R_torque", "knee_R_torque", "hip_L_torque", "knee_L_torque")


def compute_dynamic_theta_eq(
    hip_r: float,
    knee_r: float,
    hip_l: float,
    knee_l: float,
) -> float:
    """Sensor-only exact 7-link sagittal equilibrium pitch (rad) for any leg posture."""
    h = 0.5 * (hip_r + hip_l)
    k = 0.5 * (knee_r + knee_l)
    ch, sh = np.cos(h), np.sin(h)
    chk, shk = np.cos(h + k), np.sin(h + k)
    tx = -0.015562 * ch - 0.026954 * sh
    tz = 0.015562 * sh - 0.026954 * ch + 0.025
    kx = -0.05 * ch - 0.086603 * sh
    kz = 0.05 * sh - 0.086603 * ch + 0.025
    sx = 0.015562 * chk - 0.026954 * shk + kx
    sz = -0.015562 * shk - 0.026954 * chk + kz
    wx = 0.05 * chk - 0.086603 * shk + kx
    wz = -0.05 * shk - 0.086603 * chk + kz
    mtot = 0.6 + 0.08088 + 0.08088 + 0.14942
    cx = (0.08088 * tx + 0.08088 * sx + 0.14942 * wx) / mtot
    cz = (0.6 * 0.025 + 0.08088 * tz + 0.08088 * sz + 0.14942 * wz) / mtot
    return float(np.arctan2(-(cx - wx), cz - wz))


def compute_kinematic_height(
    hip_r: float,
    knee_r: float,
    hip_l: float,
    knee_l: float,
    pitch_rad: float,
    wheel_radius_m: float = 0.035,
) -> float:
    """Sensor-only 2-link sagittal kinematic height of base_link above ground."""
    h_avg = 0.5 * (hip_r + hip_l)
    k_avg = 0.5 * (knee_r + knee_l)
    zt = 0.05 * np.sin(h_avg) - 0.086603 * np.cos(h_avg)
    zs = -0.05 * np.sin(h_avg + k_avg) - 0.086603 * np.cos(h_avg + k_avg)
    dz = -(0.025 + zt + zs)
    return float(wheel_radius_m + dz * np.cos(pitch_rad))


def compute_leg_reward(
    est: EstimatedState,
    v_cmd: float,
    h_est: float,
    h_target: float,
    leg_pos: tuple[float, float, float, float],
    leg_vel: tuple[float, float, float, float],
    action: np.ndarray,
    prev_action: np.ndarray,
    fell: bool,
    bar_cleared_now: bool,
    cfg: LegRewardConfig,
) -> tuple[float, dict[str, float]]:
    """Compute scalar reward for learned adaptive leg height and posture control."""
    upright_rew = cfg.w_upright * float(np.exp(-((est.pitch_err_rad / cfg.pitch_scale_rad) ** 2)))
    h_err = h_est - float(h_target)
    h_coarse = cfg.w_height_coarse * float(np.exp(-((h_err / cfg.height_coarse_scale_m) ** 2)))
    h_fine = cfg.w_height_fine * float(np.exp(-((h_err / cfg.height_fine_scale_m) ** 2)))
    h_l1 = -cfg.w_height_l1 * float(np.clip(abs(h_err), 0.0, 0.15))
    vel_pen = -cfg.w_vel_track * float(np.clip(abs(est.x_dot_mps - v_cmd), 0.0, 1.0))

    hip_r, knee_r, hip_l, knee_l = leg_pos
    sym_pen = -cfg.w_leg_sym * float(abs(hip_r - hip_l) + abs(knee_r - knee_l))
    align_pen = -cfg.w_wheel_align * float(abs(hip_r + 0.5 * knee_r) + abs(hip_l + 0.5 * knee_l))
    torque_pen = -cfg.w_torque * float(np.mean(np.square(action)))
    smooth_pen = -cfg.w_smooth * float(np.mean(np.square(action - prev_action)))
    jvel_pen = -cfg.w_joint_vel * float(np.mean(np.square(np.asarray(leg_vel) / 5.0)))

    if fell:
        alive = 0.0
        upright = 0.0
        h_rew = 0.0
        bar_rew = 0.0
        fall_term = cfg.fall_penalty
    else:
        alive = cfg.alive_bonus
        upright = upright_rew
        h_rew = h_coarse + h_fine + h_l1
        bar_rew = cfg.bar_clear_bonus if bar_cleared_now else 0.0
        fall_term = 0.0

    total = alive + upright + h_rew + vel_pen + sym_pen + align_pen + torque_pen + smooth_pen + jvel_pen + bar_rew + fall_term
    terms = {
        "r_alive": alive,
        "r_upright": upright,
        "r_height": h_rew,
        "r_vel": vel_pen,
        "r_sym": sym_pen,
        "r_torque": torque_pen,
        "r_smooth": smooth_pen,
        "r_jvel": jvel_pen,
        "r_bar": bar_rew,
        "r_fall": fall_term,
    }
    return float(total), terms


class AdaptiveLegEnv(gym.Env):
    """Learned 4-DOF leg control environment paired with frozen Phase 9 wheel PPO."""

    metadata = {"render_modes": ["human"], "render_fps": 100}

    def __init__(
        self,
        config: LegRLConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or LegRLConfig()
        self.render_mode = render_mode

        torch.set_num_threads(1)
        self.model = mujoco.MjModel.from_xml_path(str(self.cfg.model_path))
        self.data = mujoco.MjData(self.model)

        self.wheel_policy = PPO.load(str(self.cfg.low_level_wheel_model_path), device="cpu")

        lqr_cfg = LQRConfig(
            theta_eq_rad=self.cfg.theta_eq_rad,
            wheel_radius_m=self.cfg.wheel_radius_m,
            base_to_wheel_z_m=self.cfg.base_to_wheel_z_m,
            wheel_torque_limit_nm=self.cfg.wheel_torque_limit_nm,
            leg_torque_limit_nm=self.cfg.leg_torque_limit_nm,
        )
        self.estimator = StateEstimator(self.model, config=lqr_cfg)
        self.loco_obs_extractor = LocomotionObservationExtractor(self.model)

        self.base_bid = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "base_link")
        free_jid = int(self.model.body_jntadr[self.base_bid])
        self.free_qpos_adr = int(self.model.jnt_qposadr[free_jid])
        self.wr_act_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_R_torque")
        self.wl_act_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_L_torque")

        self.leg_act_ids = [self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in LEG_ACT_NAMES]
        self.leg_pos_adrs = [
            int(self.model.sensor_adr[self._require_id(mujoco.mjtObj.mjOBJ_SENSOR, f"{j}_pos")])
            for j in LEG_JOINT_NAMES
        ]
        self.leg_vel_adrs = [
            int(self.model.sensor_adr[self._require_id(mujoco.mjtObj.mjOBJ_SENSOR, f"{j}_vel")])
            for j in LEG_JOINT_NAMES
        ]
        self.wheel_vel_adrs = [
            int(self.model.sensor_adr[self._require_id(mujoco.mjtObj.mjOBJ_SENSOR, "wheel_R_vel")]),
            int(self.model.sensor_adr[self._require_id(mujoco.mjtObj.mjOBJ_SENSOR, "wheel_L_vel")]),
        ]

        # Low-bar mocap body & geom for Stage 3 low-obstacle traversal
        low_bar_bid = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "low_bar_body")
        self.low_bar_mocap_id = int(self.model.body_mocapid[low_bar_bid])
        self.low_bar_gid = self._require_id(mujoco.mjtObj.mjOBJ_GEOM, "low_bar")
        goal_bid = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "goal_marker_body")
        self.goal_mocap_id = int(self.model.body_mocapid[goal_bid])

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(21,), dtype=np.float32)

        self.dt_rl = self.cfg.frame_skip * self.model.opt.timestep
        self.max_steps = int(round(self.cfg.episode_duration_s / self.dt_rl))
        self._height_change_steps = max(1, int(round(self.cfg.height_change_interval_s / self.dt_rl)))

        self._step_count = 0
        self._prev_action = np.zeros(4, dtype=np.float32)
        self._last_est: EstimatedState | None = None
        self._h_target = self.cfg.stand_height_m
        self._v_target = 0.0
        self._v_cmd = 0.0
        self._height_schedule: list[tuple[float, float]] | None = None
        self._sched_idx = 0
        self._push_step: int | None = None
        self._push_force_n = 0.0
        self._low_bar_x = 0.90
        self._bar_active = False
        self._bar_cleared = False

    def _require_id(self, obj_type: mujoco.mjtObj, name: str) -> int:
        oid = mujoco.mj_name2id(self.model, obj_type, name)
        if oid < 0:
            raise ValueError(f"MuJoCo object not found: {name}")
        return int(oid)

    def _refresh_sensors(self) -> None:
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)
        mujoco.mj_sensorPos(self.model, self.data)
        mujoco.mj_sensorVel(self.model, self.data)

    def _true_pitch_rad(self) -> float:
        qw, qx, qy, qz = self.data.qpos[self.free_qpos_adr + 3 : self.free_qpos_adr + 7]
        return float(np.arctan2(2.0 * (qw * qy - qz * qx), 1.0 - 2.0 * (qx * qx + qy * qy)))

    def _read_leg_sensors(self) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
        pos = tuple(float(self.data.sensordata[a]) for a in self.leg_pos_adrs)
        vel = tuple(float(self.data.sensordata[a]) for a in self.leg_vel_adrs)
        return pos, vel  # type: ignore[return-value]

    def _build_obs(self, h_est: float, pitch_err_dyn: float, leg_pos: tuple[float, ...], leg_vel: tuple[float, ...]) -> np.ndarray:
        assert self._last_est is not None
        wr_v = float(self.data.sensordata[self.wheel_vel_adrs[0]])
        wl_v = float(self.data.sensordata[self.wheel_vel_adrs[1]])
        obs = np.array(
            [
                pitch_err_dyn / np.deg2rad(45.0),
                self._last_est.pitch_rate_rps / 10.0,
                self._last_est.x_dot_mps / 0.5,
                self._v_cmd / 0.5,
                h_est / 0.20,
                self._h_target / 0.20,
                (self._h_target - h_est) / 0.06,
                leg_pos[0] / 0.9,
                leg_vel[0] / 10.0,
                leg_pos[1] / 0.9,
                leg_vel[1] / 10.0,
                leg_pos[2] / 0.9,
                leg_vel[2] / 10.0,
                leg_pos[3] / 0.9,
                leg_vel[3] / 10.0,
                wr_v / 60.0,
                wl_v / 60.0,
                float(self._prev_action[0]),
                float(self._prev_action[1]),
                float(self._prev_action[2]),
                float(self._prev_action[3]),
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -5.0, 5.0).astype(np.float32)

    def _check_low_bar_collision(self) -> bool:
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            if c.geom1 == self.low_bar_gid or c.geom2 == self.low_bar_gid:
                return True
        return False

    def set_target_height(self, h_m: float) -> None:
        self._h_target = float(np.clip(h_m, self.cfg.min_target_height_m, self.cfg.max_target_height_m))

    def _sample_height(self) -> float:
        choices = [self.cfg.stand_height_m, 0.155, self.cfg.crouch_height_m]
        if self.np_random.random() < 0.75:
            return float(self.np_random.choice(choices))
        return float(self.np_random.uniform(self.cfg.min_target_height_m, self.cfg.max_target_height_m))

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

        self._height_schedule = None
        self._sched_idx = 0
        if options and "height_schedule" in options:
            self._height_schedule = list(options["height_schedule"])
            self._h_target = float(self._height_schedule[0][1])
        elif options and "target_height_m" in options:
            self._h_target = float(options["target_height_m"])
        else:
            self._h_target = self.cfg.stand_height_m

        if options and "forward_vel_mps" in options:
            self._v_target = float(options["forward_vel_mps"])
        elif self.cfg.task_mode == "disturbance":
            self._v_target = float(self.np_random.choice([0.0, 0.12, 0.18]))
        elif self.cfg.task_mode == "low_bar":
            self._v_target = self.cfg.forward_vel_mps if self.np_random.random() < 0.6 else float(self.np_random.choice([0.0, 0.15]))
        else:
            self._v_target = self.cfg.forward_vel_mps
        self._v_cmd = 0.0

        mujoco.mj_resetData(self.model, self.data)
        self.data.mocap_pos[self.goal_mocap_id] = [15.0, 15.0, -2.0]
        use_bar = (self.cfg.task_mode == "low_bar" and self._v_target > 0.05) or (options and options.get("enable_low_bar", False))
        self._bar_active = bool(use_bar)
        self._bar_cleared = False
        if use_bar:
            self._low_bar_x = float(options.get("low_bar_x", 0.90)) if options else 0.90
            self.data.mocap_pos[self.low_bar_mocap_id] = [self._low_bar_x, 0.0, 0.26]
        else:
            self.data.mocap_pos[self.low_bar_mocap_id] = [15.0, 15.0, -2.0]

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

        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        mujoco.mj_rnePostConstraint(self.model, self.data)
        mujoco.mj_sensorAcc(self.model, self.data)
        self._refresh_sensors()

        self.estimator.reset(self.data)
        self._last_est = self.estimator.update(self.data)
        self._step_count = 0
        self._prev_action = np.zeros(4, dtype=np.float32)

        self._push_step = None
        if self.np_random.random() < self.cfg.push_prob:
            self._push_step = int(self.np_random.integers(150, max(200, self.max_steps - 150)))
            self._push_force_n = float(self.np_random.choice([-1.5, 1.5]))

        leg_pos, leg_vel = self._read_leg_sensors()
        h_est = compute_kinematic_height(*leg_pos, self._last_est.pitch_rad, self.cfg.wheel_radius_m)
        theta_eq_dyn = compute_dynamic_theta_eq(*leg_pos)
        pitch_err_dyn = self._last_est.pitch_rad - theta_eq_dyn
        obs = self._build_obs(h_est, pitch_err_dyn, leg_pos, leg_vel)
        info = {
            "h_est_m": h_est,
            "h_target_m": self._h_target,
            "gt_base_z_m": float(self.data.qpos[self.free_qpos_adr + 2]),
            "gt_pitch_err_rad": self._true_pitch_rad() - theta_eq_dyn,
        }
        return obs, info

    def _update_target_height(self) -> None:
        t = self._step_count * self.dt_rl
        if self._height_schedule is not None:
            while self._sched_idx + 1 < len(self._height_schedule) and self._height_schedule[self._sched_idx + 1][0] <= t:
                self._sched_idx += 1
            self._h_target = float(self._height_schedule[self._sched_idx][1])
        elif self._bar_active:
            bx = float(self.data.qpos[self.free_qpos_adr])
            if (self._low_bar_x - 0.45) <= bx <= (self._low_bar_x + 0.30):
                self._h_target = self.cfg.crouch_height_m
            else:
                self._h_target = self.cfg.stand_height_m
        elif self._step_count > 0 and self._step_count % self._height_change_steps == 0:
            self._h_target = self._sample_height()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._update_target_height()
        dv = self._v_target - self._v_cmd
        max_dv = self.cfg.max_accel_mps2 * self.dt_rl
        self._v_cmd += float(np.clip(dv, -max_dv, max_dv))
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        leg_taus = act * self.cfg.max_learned_leg_tau_nm

        # Apply optional external disturbance push for 100 ms (10 RL steps)
        if self._push_step is not None and self._push_step <= self._step_count < self._push_step + 10:
            self.data.xfrc_applied[self.base_bid, 0] = self._push_force_n
        else:
            self.data.xfrc_applied[self.base_bid, 0] = 0.0

        finite = True
        collided = False
        policy = self.wheel_policy.policy
        with torch.no_grad():
            for _ in range(self.cfg.frame_skip):
                self._refresh_sensors()
                self._last_est = self.estimator.update(self.data)
                lp_step, _ = self._read_leg_sensors()
                th_eq_step = compute_dynamic_theta_eq(*lp_step)
                est_loco = dataclasses.replace(
                    self._last_est,
                    x_m=0.0,
                    pitch_err_rad=self._last_est.pitch_rad - th_eq_step,
                )
                loco_obs = self.loco_obs_extractor.build_locomotion(est_loco, self.data, self._v_cmd)
                obs_t = torch.from_numpy(loco_obs).unsqueeze(0)
                w_act = torch.clamp(policy.action_net(policy.mlp_extractor.forward_actor(obs_t)), -1.0, 1.0).squeeze(0).numpy()

                self.data.ctrl[self.wr_act_id] = float(w_act[0]) * self.cfg.wheel_torque_limit_nm
                self.data.ctrl[self.wl_act_id] = float(w_act[1]) * self.cfg.wheel_torque_limit_nm
                for idx, aid in enumerate(self.leg_act_ids):
                    self.data.ctrl[aid] = float(np.clip(leg_taus[idx], -self.cfg.leg_torque_limit_nm, self.cfg.leg_torque_limit_nm))

                mujoco.mj_step(self.model, self.data)
                if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
                    finite = False
                    break
                if self._check_low_bar_collision():
                    collided = True
                    break

        self._refresh_sensors()
        self._last_est = self.estimator.update(self.data)
        self._step_count += 1

        pitch_err = self._true_pitch_rad() - self.cfg.theta_eq_rad
        base_z = float(self.data.qpos[self.free_qpos_adr + 2])
        fell = bool(
            (not finite)
            or collided
            or (abs(pitch_err) > np.deg2rad(self.cfg.max_pitch_err_deg))
            or (base_z < 0.06)
        )
        terminated = fell
        truncated = bool((not terminated) and (self._step_count >= self.max_steps))

        leg_pos, leg_vel = self._read_leg_sensors()
        h_est = compute_kinematic_height(*leg_pos, self._last_est.pitch_rad, self.cfg.wheel_radius_m)
        theta_eq_dyn = compute_dynamic_theta_eq(*leg_pos)
        pitch_err_dyn = self._last_est.pitch_rad - theta_eq_dyn
        est_dyn = dataclasses.replace(self._last_est, pitch_err_rad=pitch_err_dyn)

        bar_cleared_now = False
        if self._bar_active and (not self._bar_cleared) and (not fell):
            if float(self.data.qpos[self.free_qpos_adr]) > self._low_bar_x + 0.30:
                self._bar_cleared = True
                bar_cleared_now = True

        reward, reward_terms = compute_leg_reward(
            est_dyn, self._v_cmd, h_est, self._h_target, leg_pos, leg_vel,
            act, self._prev_action, fell, bar_cleared_now, self.cfg.leg_reward,
        )
        self._prev_action = act.copy()

        obs = (
            np.zeros(self.observation_space.shape, dtype=np.float32)
            if not finite
            else self._build_obs(h_est, pitch_err_dyn, leg_pos, leg_vel)
        )
        info = {
            **reward_terms,
            "h_est_m": h_est,
            "h_target_m": self._h_target,
            "h_err_m": h_est - self._h_target,
            "gt_base_z_m": base_z,
            "gt_x_m": float(self.data.qpos[self.free_qpos_adr]),
            "gt_pitch_err_rad": self._true_pitch_rad() - theta_eq_dyn,
            "collided": collided,
            "fell": fell,
            "leg_taus_nm": leg_taus.tolist(),
        }
        return obs, reward, terminated, truncated, info
