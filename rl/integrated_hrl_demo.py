#!/usr/bin/env python3
"""3-Policy HRL Integration Demo: Phase 10 Nav + Phase 11 Leg + Phase 9 Wheel PPO.

Demonstrates:
- Phase 10 PPO (10 Hz) steering around side obstacles toward the destination.
- Overhead low-bar detection triggering a crouch height request to Phase 11 Leg PPO (100 Hz).
- Phase 9 Wheel PPO (100 Hz) executing velocity tracking and upright balance.
"""

import argparse
import dataclasses
from pathlib import Path
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.config import LegRLConfig, NavRLConfig, RL_ROOT
from rl.leg_env import LEG_ACT_NAMES, LEG_JOINT_NAMES, compute_dynamic_theta_eq, compute_kinematic_height
from rl.navigation_env import AutonomousNavEnv


def run_integrated_demo(
    nav_model_path: Path,
    leg_model_path: Path,
    realtime: bool = True,
) -> None:
    nav_cfg = NavRLConfig(
        layout_mode="single",
        episode_duration_s=20.0,
        low_level_model_path=RL_ROOT / "policies" / "locomotion_v2" / "best_model" / "best_model.zip",
    )
    leg_cfg = LegRLConfig()
    env = AutonomousNavEnv(config=nav_cfg)

    nav_policy = PPO.load(str(nav_model_path), device="cpu")
    leg_policy = PPO.load(str(leg_model_path), device="cpu")

    leg_act_ids = [env._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in LEG_ACT_NAMES]
    leg_pos_adrs = [int(env.model.sensor_adr[env._require_id(mujoco.mjtObj.mjOBJ_SENSOR, f"{j}_pos")]) for j in LEG_JOINT_NAMES]
    leg_vel_adrs = [int(env.model.sensor_adr[env._require_id(mujoco.mjtObj.mjOBJ_SENSOR, f"{j}_vel")]) for j in LEG_JOINT_NAMES]
    wheel_vel_adrs = [
        int(env.model.sensor_adr[env._require_id(mujoco.mjtObj.mjOBJ_SENSOR, "wheel_R_vel")]),
        int(env.model.sensor_adr[env._require_id(mujoco.mjtObj.mjOBJ_SENSOR, "wheel_L_vel")]),
    ]
    low_bar_bid = env._require_id(mujoco.mjtObj.mjOBJ_BODY, "low_bar_body")
    low_bar_mocap_id = int(env.model.body_mocapid[low_bar_bid])
    low_bar_gid = env._require_id(mujoco.mjtObj.mjOBJ_GEOM, "low_bar")
    env.hazard_gids.add(low_bar_gid)

    obs, info = env.reset(seed=42, options={"layout": "single", "init_pitch_deg": 0.0, "init_yaw_deg": 0.0})
    # Place low bar after the side obstacle (at x=2.15) on the path to goal (2.8, 0.0)
    low_bar_x = 2.15
    env.data.mocap_pos[low_bar_mocap_id] = [low_bar_x, 0.0, 0.26]
    mujoco.mj_forward(env.model, env.data)

    prev_leg_act = np.zeros(4, dtype=np.float32)

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 2.6
        viewer.cam.azimuth = 125.0
        viewer.cam.elevation = -25.0

        terminated = False
        truncated = False
        step = 0
        while not (terminated or truncated) and viewer.is_running():
            nav_act, _ = nav_policy.predict(obs, deterministic=True)
            act = np.clip(np.asarray(nav_act, dtype=np.float32), -1.0, 1.0)
            v_mid = 0.5 * (nav_cfg.max_vel_cmd_mps + nav_cfg.min_vel_cmd_mps)
            v_half = 0.5 * (nav_cfg.max_vel_cmd_mps - nav_cfg.min_vel_cmd_mps)
            env._v_target = float(v_mid + v_half * float(act[0]))
            omega_z_cmd = float(act[1]) * nav_cfg.max_yaw_rate_rps

            bx, by, _ = env._base_pose_2d()
            h_target = leg_cfg.crouch_height_m if (low_bar_x - 0.50 <= bx <= low_bar_x + 0.35) else leg_cfg.stand_height_m

            finite = True
            collided = False
            fell = False
            with torch.no_grad():
                for _ in range(nav_cfg.high_level_skip):
                    env._ramp_v_cmd()
                    lp = tuple(float(env.data.sensordata[a]) for a in leg_pos_adrs)
                    lv = tuple(float(env.data.sensordata[a]) for a in leg_vel_adrs)
                    theta_eq_dyn = compute_dynamic_theta_eq(*lp)
                    pitch_err_dyn = env._last_est.pitch_rad - theta_eq_dyn
                    est_loco = dataclasses.replace(env._last_est, x_m=0.0, pitch_err_rad=pitch_err_dyn)
                    loco_obs = env.loco_obs_extractor.build_locomotion(est_loco, env.data, env._v_cmd)
                    w_t = torch.from_numpy(loco_obs).unsqueeze(0)
                    w_act = torch.clamp(
                        env.low_level_policy.policy.action_net(env.low_level_policy.policy.mlp_extractor.forward_actor(w_t)),
                        -1.0, 1.0,
                    ).squeeze(0).numpy()

                    gyro_z = env.loco_obs_extractor.get_yaw_rate(env.data)
                    steer_tau = float(np.clip(nav_cfg.yaw_rate_kp * (omega_z_cmd - gyro_z), -nav_cfg.max_steer_tau_nm, nav_cfg.max_steer_tau_nm))
                    tau_r = float(np.clip(w_act[0] * nav_cfg.wheel_torque_limit_nm - steer_tau, -1.0, 1.0))
                    tau_l = float(np.clip(w_act[1] * nav_cfg.wheel_torque_limit_nm + steer_tau, -1.0, 1.0))

                    # Phase 11 Leg PPO inference
                    h_est = compute_kinematic_height(*lp, env._last_est.pitch_rad, leg_cfg.wheel_radius_m)
                    leg_obs = np.clip(np.array([
                        pitch_err_dyn / np.deg2rad(45.0),
                        env._last_est.pitch_rate_rps / 10.0,
                        env._last_est.x_dot_mps / 0.5,
                        env._v_cmd / 0.5,
                        h_est / 0.20, h_target / 0.20, (h_target - h_est) / 0.06,
                        lp[0]/0.9, lv[0]/10.0, lp[1]/0.9, lv[1]/10.0,
                        lp[2]/0.9, lv[2]/10.0, lp[3]/0.9, lv[3]/10.0,
                        float(env.data.sensordata[wheel_vel_adrs[0]])/60.0,
                        float(env.data.sensordata[wheel_vel_adrs[1]])/60.0,
                        *prev_leg_act,
                    ], dtype=np.float32), -5.0, 5.0)
                    l_t = torch.from_numpy(leg_obs).unsqueeze(0)
                    l_act = torch.clamp(leg_policy.policy.action_net(leg_policy.policy.mlp_extractor.forward_actor(l_t)), -1.0, 1.0).squeeze(0).numpy()
                    prev_leg_act = l_act.copy()

                    for _ in range(nav_cfg.frame_skip):
                        env._refresh_sensors()
                        env._last_est = env.estimator.update(env.data)
                        env.data.ctrl[env.wr_act_id] = tau_r
                        env.data.ctrl[env.wl_act_id] = tau_l
                        for idx_l, aid in enumerate(leg_act_ids):
                            env.data.ctrl[aid] = float(np.clip(l_act[idx_l] * leg_cfg.max_learned_leg_tau_nm, -5.0, 5.0))
                        mujoco.mj_step(env.model, env.data)
                        if not (np.all(np.isfinite(env.data.qpos)) and np.all(np.isfinite(env.data.qvel))):
                            finite = False
                            break
                        if env._check_collision():
                            collided = True
                            break
                    if not finite or collided:
                        break
                    if abs(env._true_pitch_rad() - nav_cfg.theta_eq_rad) > np.deg2rad(nav_cfg.max_pitch_err_deg):
                        fell = True
                        break

            env._refresh_sensors()
            env._last_est = env.estimator.update(env.data)
            step += 1
            bx, by, _ = env._base_pose_2d()
            goal_dist = float(np.hypot(env._goal_xy[0] - bx, env._goal_xy[1] - by))
            reached_goal = bool(finite and (not collided) and (not fell) and (goal_dist <= nav_cfg.goal_tolerance_m))
            terminated = bool(fell or collided or reached_goal)
            truncated = bool((not terminated) and (step >= env.max_steps))
            obs = env._build_nav_obs(env._cast_rays())
            viewer.cam.lookat[0] = bx
            viewer.cam.lookat[1] = by
            viewer.sync()
            if step % 10 == 0:
                print(f"t={step*env.dt_high:4.1f}s | pos=({bx:+.2f},{by:+.2f}) | h_cmd={h_target:.3f} | h_est={h_est:.3f} | goal_d={goal_dist:.2f}m")
            if realtime:
                time.sleep(env.dt_high)

        print(f"\n3-Policy HRL Demo finished -> reached_goal={reached_goal}, collided={collided}, fell={fell}, time={step*env.dt_high:.1f}s")
    env.close()


def main() -> None:
    nav_default = RL_ROOT / "policies" / "navigation" / "best_model" / "best_model.zip"
    leg_default = RL_ROOT / "policies" / "leg_control_v2" / "best_model" / "best_model.zip"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nav-model", type=Path, default=nav_default)
    parser.add_argument("--leg-model", type=Path, default=leg_default)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    run_integrated_demo(args.nav_model, args.leg_model, realtime=not args.fast)


if __name__ == "__main__":
    main()
