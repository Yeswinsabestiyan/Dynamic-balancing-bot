"""Phase 10 Hierarchical RL Environment for Autonomous Obstacle Avoidance.

Architecture:
- High-level PPO policy (10 Hz) observes 9 ray distances, goal distance & bearing,
  and robot motion state (18D total; zero obstacle coordinates exposed).
- High-level action: [desired_vel_norm, steer_norm] in [-1, 1]^2.
- Low-level frozen Phase 9 PPO policy (100 Hz) receives sensor-only 17D observations
  and outputs symmetric wheel torques, combined with differential steering torque
  (clipped to +-1.0 Nm) and validated Phase 4/6 leg PD+FF.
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

from rl.config import DESC_ROOT, NavRLConfig
from rl.observations import LocomotionObservationExtractor

if str(DESC_ROOT) not in sys.path:
    sys.path.insert(0, str(DESC_ROOT))

from config.lqr_config import LQRConfig
from estimators.state_estimator import EstimatedState, StateEstimator


NUM_OBSTACLES = 6


class AutonomousNavEnv(gym.Env):
    """Hierarchical RL obstacle-avoidance navigation environment."""

    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        config: NavRLConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or NavRLConfig()
        self.render_mode = render_mode

        torch.set_num_threads(1)
        self.model = mujoco.MjModel.from_xml_path(str(self.cfg.model_path))
        self.data = mujoco.MjData(self.model)

        # Load frozen Phase 9 wheel-only locomotion policy
        self.low_level_policy = PPO.load(str(self.cfg.low_level_model_path), device="cpu")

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
        self.loco_obs_extractor = LocomotionObservationExtractor(self.model)

        # Named MuJoCo IDs
        self.base_bid = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "base_link")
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

        # Obstacle, wall, ground, and goal marker geom/mocap IDs
        self.ground_gid = self._require_id(mujoco.mjtObj.mjOBJ_GEOM, "ground")
        goal_bid = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "goal_marker_body")
        self.goal_mocap_id = int(self.model.body_mocapid[goal_bid])
        self.obstacle_gids = [
            self._require_id(mujoco.mjtObj.mjOBJ_GEOM, f"obstacle_{i}") for i in range(NUM_OBSTACLES)
        ]
        self.obstacle_mocap_ids = [
            int(self.model.body_mocapid[self._require_id(mujoco.mjtObj.mjOBJ_BODY, f"obstacle_{i}_body")])
            for i in range(NUM_OBSTACLES)
        ]
        self.wall_gids = [
            self._require_id(mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ("wall_north", "wall_south", "wall_east", "wall_west")
        ]
        self.hazard_gids = set(self.obstacle_gids + self.wall_gids)

        # Raycast configuration (group 0 collision geoms only)
        self._ray_angles_rad = np.deg2rad(np.asarray(self.cfg.ray_angles_deg, dtype=float))
        self._ray_geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self._ray_hit_id = np.zeros(1, dtype=np.int32)

        # High-level spaces: 2D action [v_cmd_norm, steer_norm], 18D observation
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        obs_dim = len(self._ray_angles_rad) + 9
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(obs_dim,), dtype=np.float32)

        self.dt_low = self.cfg.frame_skip * self.model.opt.timestep
        self.dt_high = self.cfg.high_level_skip * self.dt_low
        self.max_steps = int(round(self.cfg.episode_duration_s / self.dt_high))

        self._step_count = 0
        self._v_target = 0.0
        self._v_cmd = 0.0
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._last_est: EstimatedState | None = None
        self._goal_xy = np.array([2.8, 0.0], dtype=float)
        self._start_xy = np.array([0.0, 0.0], dtype=float)
        self._prev_goal_dist = 2.8
        self._stuck_steps = 0
        self._active_layout = "open"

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

    def _base_pose_2d(self) -> tuple[float, float, float]:
        x = float(self.data.qpos[self.free_qpos_adr])
        y = float(self.data.qpos[self.free_qpos_adr + 1])
        qw, qx, qy, qz = self.data.qpos[self.free_qpos_adr + 3 : self.free_qpos_adr + 7]
        yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
        return x, y, yaw

    def _true_pitch_rad(self) -> float:
        qw, qx, qy, qz = self.data.qpos[self.free_qpos_adr + 3 : self.free_qpos_adr + 7]
        return float(np.arctan2(2.0 * (qw * qy - qz * qx), 1.0 - 2.0 * (qx * qx + qy * qy)))

    def _cast_rays(self) -> np.ndarray:
        """Cast horizontal MuJoCo rays from outside robot body; returns normalized [0, 1] distances."""
        bx, by, yaw = self._base_pose_2d()
        r_offset = 0.09
        dists = np.ones(len(self._ray_angles_rad), dtype=np.float32)
        for i, ang in enumerate(self._ray_angles_rad):
            theta = yaw + ang
            vec = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
            pnt = np.array([bx + r_offset * vec[0], by + r_offset * vec[1], self.cfg.ray_height_m], dtype=float)
            d = mujoco.mj_ray(
                self.model,
                self.data,
                pnt,
                vec,
                self._ray_geomgroup,
                1,
                self.base_bid,
                self._ray_hit_id,
            )
            if d >= 0.0:
                total_d = d + r_offset
                if total_d < self.cfg.ray_max_range_m:
                    dists[i] = float(total_d / self.cfg.ray_max_range_m)
        return dists

    def _check_collision(self) -> bool:
        """Return True if any robot geom contacts an obstacle or boundary wall."""
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            if c.geom1 in self.hazard_gids or c.geom2 in self.hazard_gids:
                return True
        return False

    def _configure_course(self, layout: str, start_xy: np.ndarray | None = None, goal_xy: np.ndarray | None = None) -> None:
        """Position mocap obstacles and destination marker for the requested course layout."""
        # Park all mocap obstacles out of the arena first
        for mid in self.obstacle_mocap_ids:
            self.data.mocap_pos[mid] = [15.0, 15.0, -2.0]

        sx, sy = (0.0, 0.0) if start_xy is None else (float(start_xy[0]), float(start_xy[1]))
        self._start_xy = np.array([sx, sy], dtype=float)

        # List of (mocap_slot_idx, [x, y, z]) using pre-sized mocap obstacles:
        # slots 0..3 are 0.16-0.20 m boxes; slots 4..5 are 0.18x0.55 m wall blocks
        placements: list[tuple[int, list[float]]] = []
        if layout == "open":
            gx, gy = (2.6, 0.0) if goal_xy is None else (float(goal_xy[0]), float(goal_xy[1]))
        elif layout == "single":
            gx, gy = (2.8, 0.0) if goal_xy is None else (float(goal_xy[0]), float(goal_xy[1]))
            obs_y = float(self.np_random.uniform(-0.12, 0.12))
            placements = [(0, [1.35, obs_y, 0.22])]
        elif layout == "multi":
            gx, gy = (3.2, 0.0) if goal_xy is None else (float(goal_xy[0]), float(goal_xy[1]))
            placements = [
                (0, [1.05, 0.12, 0.22]),
                (1, [1.85, -0.45, 0.22]),
                (2, [2.35, 0.35, 0.22]),
            ]
        elif layout == "narrow":
            gx, gy = (3.0, 0.0) if goal_xy is None else (float(goal_xy[0]), float(goal_xy[1]))
            # 0.56 m passable gap centered at y=+0.48 or y=-0.48 using wide blocks (slots 4 & 5)
            side = 1.0 if self.np_random.random() < 0.5 else -1.0
            gap_y = side * 0.48
            placements = [
                (4, [1.50, gap_y - side * 0.83, 0.22]),
                (5, [1.50, gap_y + side * 0.83, 0.22]),
            ]
        else:  # "random"
            if goal_xy is None:
                gx = float(self.np_random.uniform(2.2, 3.4))
                gy = float(self.np_random.uniform(-1.1, 1.1))
            else:
                gx, gy = float(goal_xy[0]), float(goal_xy[1])
            n_obs = int(self.np_random.integers(2, 5))
            placed = []
            for slot in range(n_obs):
                for _ in range(15):
                    ox = float(self.np_random.uniform(0.75, gx - 0.55))
                    oy = float(self.np_random.uniform(-1.3, 1.3))
                    if np.hypot(ox - sx, oy - sy) < 0.85:
                        continue
                    if np.hypot(ox - gx, oy - gy) < 0.85:
                        continue
                    if any(np.hypot(ox - px, oy - py) < 0.85 for px, py in placed):
                        continue
                    placed.append((ox, oy))
                    placements.append((slot, [ox, oy, 0.22]))
                    break

        for slot, pos in placements:
            self.data.mocap_pos[self.obstacle_mocap_ids[slot]] = pos

        self._goal_xy = np.array([gx, gy], dtype=float)
        self.data.mocap_pos[self.goal_mocap_id] = [gx, gy, 0.008]
        self._active_layout = layout

    def _choose_layout(self, options: dict[str, Any] | None) -> str:
        if options and "layout" in options:
            return str(options["layout"])
        mode = self.cfg.layout_mode
        if mode == "easy":
            return str(self.np_random.choice(["open", "single", "random"]))
        if mode == "mixed":
            return str(self.np_random.choice(["open", "single", "multi", "narrow", "random"], p=[0.1, 0.25, 0.25, 0.15, 0.25]))
        return mode

    def _build_nav_obs(self, ray_dists: np.ndarray) -> np.ndarray:
        bx, by, yaw = self._base_pose_2d()
        dx = float(self._goal_xy[0] - bx)
        dy = float(self._goal_xy[1] - by)
        goal_dist = float(np.hypot(dx, dy))
        goal_angle = float(np.arctan2(dy, dx))
        bearing = float(np.arctan2(np.sin(goal_angle - yaw), np.cos(goal_angle - yaw)))

        yaw_rate = self.loco_obs_extractor.get_yaw_rate(self.data)
        assert self._last_est is not None
        motion_and_goal = np.array(
            [
                np.clip(goal_dist / 5.0, 0.0, 2.0),
                np.sin(bearing),
                np.cos(bearing),
                np.clip(self._last_est.pitch_err_rad / np.deg2rad(45.0), -5.0, 5.0),
                np.clip(self._last_est.pitch_rate_rps / 10.0, -5.0, 5.0),
                np.clip(self._last_est.x_dot_mps / 0.5, -5.0, 5.0),
                np.clip(yaw_rate / 5.0, -5.0, 5.0),
                float(self._prev_action[0]),
                float(self._prev_action[1]),
            ],
            dtype=np.float32,
        )
        return np.concatenate([ray_dists, motion_and_goal]).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        layout = self._choose_layout(options)
        start_xy = options.get("start_xy") if options else None
        goal_xy = options.get("goal_xy") if options else None

        if options and "init_pitch_deg" in options:
            init_err_deg = float(options["init_pitch_deg"])
        else:
            r = self.cfg.init_pitch_range_deg
            init_err_deg = float(self.np_random.uniform(-r, r))

        if options and "init_yaw_deg" in options:
            init_yaw = float(np.deg2rad(options["init_yaw_deg"]))
        else:
            init_yaw = float(self.np_random.uniform(-0.25, 0.25))

        mujoco.mj_resetData(self.model, self.data)
        self._configure_course(layout, start_xy=start_xy, goal_xy=goal_xy)
        th0 = self.cfg.theta_eq_rad + np.deg2rad(init_err_deg)

        # Compose yaw (Z) * pitch (Y) quaternion so robot starts upright at (start_xy, init_yaw)
        cy, sy = np.cos(init_yaw / 2.0), np.sin(init_yaw / 2.0)
        cp, sp = np.cos(th0 / 2.0), np.sin(th0 / 2.0)
        quat = [cy * cp, -sy * sp, cy * sp, sy * cp]

        dx_pitch = self.cfg.base_to_wheel_z_m * np.sin(th0)
        self.data.qpos[self.free_qpos_adr] = self._start_xy[0] + dx_pitch * np.cos(init_yaw)
        self.data.qpos[self.free_qpos_adr + 1] = self._start_xy[1] + dx_pitch * np.sin(init_yaw)
        self.data.qpos[self.free_qpos_adr + 2] = (
            self.cfg.wheel_radius_m + self.cfg.base_to_wheel_z_m * np.cos(th0)
        )
        self.data.qpos[self.free_qpos_adr + 3 : self.free_qpos_adr + 7] = quat
        mujoco.mj_forward(self.model, self.data)

        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        mujoco.mj_rnePostConstraint(self.model, self.data)
        mujoco.mj_sensorAcc(self.model, self.data)
        self._refresh_sensors()

        self.estimator.reset(self.data)
        self._last_est = self.estimator.update(self.data)
        self._step_count = 0
        self._v_target = 0.0
        self._v_cmd = 0.0
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._stuck_steps = 0

        bx, by, _ = self._base_pose_2d()
        self._prev_goal_dist = float(np.hypot(self._goal_xy[0] - bx, self._goal_xy[1] - by))

        rays = self._cast_rays()
        obs = self._build_nav_obs(rays)
        info = {
            "layout": self._active_layout,
            "goal_xy": self._goal_xy.copy(),
            "goal_dist_m": self._prev_goal_dist,
            "min_ray_m": float(np.min(rays)) * self.cfg.ray_max_range_m,
        }
        return obs, info

    def _ramp_v_cmd(self) -> None:
        dv = self._v_target - self._v_cmd
        if abs(self._v_target) > abs(self._v_cmd) and (self._v_target * self._v_cmd >= 0.0):
            rate = self.cfg.max_accel_mps2
        else:
            rate = self.cfg.max_decel_mps2
        max_step = rate * self.dt_low
        self._v_cmd += float(np.clip(dv, -max_step, max_step))
        if abs(self._v_target) < 1e-6 and abs(self._v_cmd) < 1e-6:
            self._v_cmd = 0.0

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        # Map act[0] in [-1, 1] -> [min_vel_cmd_mps, max_vel_cmd_mps] (forward-biased for ray sensors)
        v_mid = 0.5 * (self.cfg.max_vel_cmd_mps + self.cfg.min_vel_cmd_mps)
        v_half = 0.5 * (self.cfg.max_vel_cmd_mps - self.cfg.min_vel_cmd_mps)
        self._v_target = float(v_mid + v_half * float(act[0]))
        omega_z_cmd = float(act[1]) * self.cfg.max_yaw_rate_rps

        finite = True
        collided = False
        fell = False
        steer_tau = 0.0

        policy = self.low_level_policy.policy
        with torch.no_grad():
            for _ in range(self.cfg.high_level_skip):
                self._ramp_v_cmd()
                # Keep Phase 9 low-level velocity tracking translation-invariant over long courses
                est_loco = dataclasses.replace(self._last_est, x_m=0.0)
                loco_obs = self.loco_obs_extractor.build_locomotion(est_loco, self.data, self._v_cmd)
                obs_t = torch.from_numpy(loco_obs).unsqueeze(0)
                latent = policy.mlp_extractor.forward_actor(obs_t)
                low_act = torch.clamp(policy.action_net(latent), -1.0, 1.0).squeeze(0).numpy()

                # Sensor-based yaw-rate tracking using imu_gyro Z-axis
                gyro_z = self.loco_obs_extractor.get_yaw_rate(self.data)
                steer_tau = float(
                    np.clip(self.cfg.yaw_rate_kp * (omega_z_cmd - gyro_z), -self.cfg.max_steer_tau_nm, self.cfg.max_steer_tau_nm)
                )
                tau_r = float(np.clip(low_act[0] * self.cfg.wheel_torque_limit_nm - steer_tau, -1.0, 1.0))
                tau_l = float(np.clip(low_act[1] * self.cfg.wheel_torque_limit_nm + steer_tau, -1.0, 1.0))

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
                    if self._check_collision():
                        collided = True
                        break

                if not finite or collided:
                    break

                pitch_err = self._true_pitch_rad() - self.cfg.theta_eq_rad
                base_z = float(self.data.qpos[self.free_qpos_adr + 2])
                if abs(pitch_err) > np.deg2rad(self.cfg.max_pitch_err_deg) or base_z < self.cfg.min_base_z_m:
                    fell = True
                    break

        self._refresh_sensors()
        self._last_est = self.estimator.update(self.data)
        self._step_count += 1

        bx, by, yaw = self._base_pose_2d()
        goal_dist = float(np.hypot(self._goal_xy[0] - bx, self._goal_xy[1] - by))
        reached_goal = bool(finite and (not collided) and (not fell) and (goal_dist <= self.cfg.goal_tolerance_m))

        rays = self._cast_rays()
        min_ray_m = float(np.min(rays)) * self.cfg.ray_max_range_m

        # Reward calculation
        rw = self.cfg.nav_reward
        r_progress = rw.w_progress * (self._prev_goal_dist - goal_dist)
        self._prev_goal_dist = goal_dist

        r_clearance = 0.0
        if min_ray_m < rw.clearance_thresh_m:
            ratio = (rw.clearance_thresh_m - min_ray_m) / rw.clearance_thresh_m
            r_clearance = -rw.w_clearance * float(ratio ** 2)

        r_smooth = -rw.w_smooth * float(np.mean(np.square(act - self._prev_action)))
        r_time = -rw.w_time

        if abs(self._last_est.x_dot_mps) < 0.03 and not reached_goal:
            self._stuck_steps += 1
        else:
            self._stuck_steps = 0
        r_stuck = -rw.w_stuck if self._stuck_steps >= 15 else 0.0

        r_terminal = 0.0
        if not finite or fell:
            r_terminal = rw.fall_penalty
            fell = True
        elif collided:
            r_terminal = rw.collision_penalty
        elif reached_goal:
            r_terminal = rw.goal_bonus

        reward = float(r_progress + r_clearance + r_smooth + r_time + r_stuck + r_terminal)
        self._prev_action = act.copy()

        terminated = bool(fell or collided or reached_goal)
        truncated = bool((not terminated) and (self._step_count >= self.max_steps))

        obs = (
            np.zeros(self.observation_space.shape, dtype=np.float32)
            if not finite
            else self._build_nav_obs(rays)
        )
        info = {
            "layout": self._active_layout,
            "base_xy": (bx, by),
            "yaw_deg": float(np.rad2deg(yaw)),
            "goal_dist_m": goal_dist,
            "min_ray_m": min_ray_m,
            "reached_goal": reached_goal,
            "collided": collided,
            "fell": fell,
            "v_cmd_mps": self._v_cmd,
            "steer_tau_nm": steer_tau,
            "gt_pitch_err_rad": self._true_pitch_rad() - self.cfg.theta_eq_rad,
        }
        return obs, reward, terminated, truncated, info
