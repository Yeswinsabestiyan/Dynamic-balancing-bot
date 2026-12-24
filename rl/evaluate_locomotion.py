#!/usr/bin/env python3
"""Evaluate Phase 9 PPO locomotion policy against Phase 7 classical locomotion controller."""

import argparse
from pathlib import Path
import sys
import numpy as np
import mujoco
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DESC_ROOT = PROJECT_ROOT / "dynamic_balancing_bot_description"
for p in (PROJECT_ROOT, DESC_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config.lqr_config import LQRConfig
from controllers.lqr_balancer import LQRBalancer
from controllers.velocity_controller import VelocityController, VelocityControllerConfig
from estimators.state_estimator import StateEstimator
from rl.config import LocomotionRLConfig, RL_ROOT
from rl.locomotion_env import DynamicLocomotionEnv


def build_scenarios() -> list[dict]:
    """Build the 11 required evaluation scenarios."""
    return [
        {"name": "1_stationary", "schedule": [(0.0, 0.0)], "duration_s": 8.0, "disturb_s": None},
        {"name": "2_fwd_0.1", "schedule": [(0.0, 0.0), (0.2, 0.1)], "duration_s": 8.0, "disturb_s": None},
        {"name": "3_fwd_0.2", "schedule": [(0.0, 0.0), (0.2, 0.2)], "duration_s": 8.0, "disturb_s": None},
        {"name": "4_fwd_0.3", "schedule": [(0.0, 0.0), (0.2, 0.3)], "duration_s": 8.0, "disturb_s": None},
        {"name": "5_bwd_-0.1", "schedule": [(0.0, 0.0), (0.2, -0.1)], "duration_s": 8.0, "disturb_s": None},
        {"name": "6_bwd_-0.2", "schedule": [(0.0, 0.0), (0.2, -0.2)], "duration_s": 8.0, "disturb_s": None},
        {"name": "7_bwd_-0.3", "schedule": [(0.0, 0.0), (0.2, -0.3)], "duration_s": 8.0, "disturb_s": None},
        {"name": "8_move_to_stop", "schedule": [(0.0, 0.0), (0.2, 0.25), (4.0, 0.0)], "duration_s": 8.0, "disturb_s": None},
        {"name": "9_fwd_to_bwd", "schedule": [(0.0, 0.0), (0.2, 0.25), (4.0, -0.25)], "duration_s": 10.0, "disturb_s": None},
        {"name": "10_bwd_to_fwd", "schedule": [(0.0, 0.0), (0.2, -0.25), (4.0, 0.25)], "duration_s": 10.0, "disturb_s": None},
        {"name": "11_disturb_moving", "schedule": [(0.0, 0.0), (0.2, 0.2)], "duration_s": 8.0, "disturb_s": 3.5},
    ]


def eval_ppo_scenario(
    policy: PPO,
    scenario: dict,
    init_deg: float = 0.0,
) -> dict:
    cfg = LocomotionRLConfig(
        episode_duration_s=scenario["duration_s"],
        max_accel_mps2=0.30,
        max_decel_mps2=0.40,
    )
    env = DynamicLocomotionEnv(config=cfg)
    obs, info = env.reset(
        seed=42,
        options={"init_pitch_deg": init_deg, "command_schedule": scenario["schedule"]},
    )

    pitch_errs, vel_errs, wheel_taus, sats = [], [], [], []
    disturb_s = scenario["disturb_s"]
    steps = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        t = steps * env.dt_rl
        # Apply small external pitch/base disturbance if scheduled (0.1s impulse of 1.5 N forward)
        if disturb_s is not None and disturb_s <= t < disturb_s + 0.1:
            env.data.xfrc_applied[env.base_bid, 0] = 1.5
        else:
            env.data.xfrc_applied[env.base_bid, 0] = 0.0

        action, _ = policy.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
        pitch_errs.append(float(np.rad2deg(info["gt_pitch_err_rad"])))
        vel_errs.append(float(info["gt_x_dot_mps"] - info["cmd_vel_mps"]))
        wheel_taus.append(0.5 * (abs(info["wheel_tau_r_nm"]) + abs(info["wheel_tau_l_nm"])))
        sats.append(1.0 if info["wheel_saturated"] else 0.0)

    env.close()
    p_arr = np.asarray(pitch_errs)
    v_arr = np.asarray(vel_errs)
    return {
        "survived": not terminated,
        "survival_s": round(steps * env.dt_rl, 2),
        "vel_rmse_mps": round(float(np.sqrt(np.mean(v_arr**2))), 4),
        "final_vel_err_mps": round(float(v_arr[-1]), 4),
        "pitch_rms_deg": round(float(np.sqrt(np.mean(p_arr**2))), 3),
        "pitch_max_deg": round(float(np.max(np.abs(p_arr))), 3),
        "avg_tau_nm": round(float(np.mean(wheel_taus)), 4),
        "sat_pct": round(100.0 * float(np.mean(sats)), 2),
        "final_x_m": round(float(info["gt_x_m"]), 3),
    }


def eval_phase7_scenario(
    scenario: dict,
    init_deg: float = 0.0,
    control_hz: int = 100,
) -> dict:
    """Evaluate Phase 7 classical controller at the given control rate (100 Hz or 1000 Hz)."""
    cfg = LQRConfig()
    model = mujoco.MjModel.from_xml_path(str(LocomotionRLConfig().model_path))
    data = mujoco.MjData(model)
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg)
    vel_ctrl = VelocityController(
        config=VelocityControllerConfig(max_accel=0.30, max_decel=0.40),
        theta_eq_rad=cfg.theta_eq_rad,
    )

    mujoco.mj_resetData(model, data)
    th0 = cfg.theta_eq_rad + np.deg2rad(init_deg)
    data.qpos[ctrl.free_qpos_adr] = cfg.base_to_wheel_z_m * np.sin(th0)
    data.qpos[ctrl.free_qpos_adr + 2] = cfg.wheel_radius_m + cfg.base_to_wheel_z_m * np.cos(th0)
    data.qpos[ctrl.free_qpos_adr + 3 : ctrl.free_qpos_adr + 7] = [np.cos(th0 / 2.0), 0.0, np.sin(th0 / 2.0), 0.0]
    mujoco.mj_forward(model, data)
    data.qvel[:] = 0.0
    data.qacc[:] = 0.0
    mujoco.mj_rnePostConstraint(model, data)
    mujoco.mj_sensorAcc(model, data)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    mujoco.mj_sensorPos(model, data)
    mujoco.mj_sensorVel(model, data)
    est.reset(data)
    vel_ctrl.reset()

    dt = model.opt.timestep
    ctrl_skip = max(1, int(round(1.0 / (control_hz * dt))))
    dt_ctrl = ctrl_skip * dt
    steps = int(round(scenario["duration_s"] / dt))
    sched = scenario["schedule"]
    s_idx = 0
    disturb_s = scenario["disturb_s"]
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

    pitch_errs, vel_errs, wheel_taus, sats = [], [], [], []
    survived = True
    n_run = 0
    last_cmd_vel = 0.0
    last_tau_abs = 0.0
    last_sat = False

    for i in range(steps):
        t = i * dt
        while s_idx + 1 < len(sched) and sched[s_idx + 1][0] <= t:
            s_idx += 1
        vel_ctrl.set_velocity_command(sched[s_idx][1])

        if disturb_s is not None and disturb_s <= t < disturb_s + 0.1:
            data.xfrc_applied[base_bid, 0] = 1.5
        else:
            data.xfrc_applied[base_bid, 0] = 0.0

        if i % ctrl_skip == 0:
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            mujoco.mj_sensorPos(model, data)
            mujoco.mj_sensorVel(model, data)

            s_est = est.update(data)
            pitch_ref, v_tel = vel_ctrl.update(s_est, dt_ctrl)
            tel = ctrl.apply_control_from_estimate(
                data,
                s_est,
                pitch_ref_rad=pitch_ref,
                x_ref_m=v_tel.x_ref_m,
                x_dot_ref_mps=v_tel.x_dot_cmd_mps,
                u_ff_nm=v_tel.u_ff_nm,
            )
            last_cmd_vel = v_tel.x_dot_cmd_mps
            last_tau_abs = abs(tel.wheel_tau_cmd_nm)
            last_sat = bool(tel.wheel_saturated)

        s_gt, _ = ctrl.extract_state(data)
        err_deg = float(np.rad2deg(s_gt[2]))
        pitch_errs.append(err_deg)
        vel_errs.append(float(s_gt[1] - last_cmd_vel))
        wheel_taus.append(last_tau_abs)
        sats.append(1.0 if last_sat else 0.0)
        n_run += 1
        mujoco.mj_step(model, data)
        if abs(err_deg) > 45.0:
            survived = False
            break

    p_arr = np.asarray(pitch_errs)
    v_arr = np.asarray(vel_errs)
    return {
        "survived": survived,
        "survival_s": round(n_run * dt, 2),
        "vel_rmse_mps": round(float(np.sqrt(np.mean(v_arr**2))), 4),
        "final_vel_err_mps": round(float(v_arr[-1]), 4),
        "pitch_rms_deg": round(float(np.sqrt(np.mean(p_arr**2))), 3),
        "pitch_max_deg": round(float(np.max(np.abs(p_arr))), 3),
        "avg_tau_nm": round(float(np.mean(wheel_taus)), 4),
        "sat_pct": round(100.0 * float(np.mean(sats)), 2),
        "final_x_m": round(float(s_gt[0]), 3),
    }


def evaluate_all(model_path: Path, init_tilts: tuple[float, ...] = (0.0, 2.5, -2.5)) -> None:
    policy = PPO.load(str(model_path), device="cpu")
    scenarios = build_scenarios()

    print(f"=== Phase 9 Evaluation: PPO ({model_path.name}, 100 Hz) vs Phase 7 LQR (100 Hz fair & 1000 Hz) ===")
    print("Scenario            | Tilt | PPO Surv | P7-100 | P7-1k | PPO vRMSE | P7-100 vRMSE | P7-1k vRMSE | PPO pRMS | P7-100 pRMS | PPO x_m")
    ppo_surv, p7_100_surv, p7_1k_surv, total_runs = 0, 0, 0, 0

    for sc in scenarios:
        for deg in init_tilts:
            p = eval_ppo_scenario(policy, sc, init_deg=deg)
            l100 = eval_phase7_scenario(sc, init_deg=deg, control_hz=100)
            l1k = eval_phase7_scenario(sc, init_deg=deg, control_hz=1000)
            total_runs += 1
            ppo_surv += int(p["survived"])
            p7_100_surv += int(l100["survived"])
            p7_1k_surv += int(l1k["survived"])
            print(
                f"{sc['name']:19s} | {deg:+4.1f} | {str(p['survived']):8s} | {str(l100['survived']):6s} | {str(l1k['survived']):5s} | "
                f"{p['vel_rmse_mps']:9.4f} | {l100['vel_rmse_mps']:12.4f} | {l1k['vel_rmse_mps']:11.4f} | "
                f"{p['pitch_rms_deg']:8.3f} | {l100['pitch_rms_deg']:11.3f} | {p['final_x_m']:+7.3f}"
            )

    print(
        f"\nOverall Survival -> PPO (100 Hz): {ppo_surv}/{total_runs} ({100*ppo_surv/total_runs:.1f}%) | "
        f"Phase 7 (100 Hz): {p7_100_surv}/{total_runs} ({100*p7_100_surv/total_runs:.1f}%) | "
        f"Phase 7 (1000 Hz): {p7_1k_surv}/{total_runs} ({100*p7_1k_surv/total_runs:.1f}%)"
    )


def main() -> None:
    default_best = RL_ROOT / "policies" / "locomotion" / "best_model" / "best_model.zip"
    default_final = RL_ROOT / "policies" / "locomotion" / "ppo_locomotion_final.zip"
    default_model = default_best if default_best.exists() else default_final

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=default_model, help="Path to saved Phase 9 PPO .zip")
    args = parser.parse_args()
    evaluate_all(args.model)


if __name__ == "__main__":
    main()
