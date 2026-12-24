#!/usr/bin/env python3
"""Evaluate and compare PPO wheel-only policy against classical LQR balancer."""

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
from estimators.state_estimator import StateEstimator
from rl.config import RLConfig, RL_ROOT
from rl.environment import DynamicBalancingEnv


def eval_ppo_episode(env: DynamicBalancingEnv, policy: PPO, init_deg: float) -> dict:
    obs, info = env.reset(options={"init_pitch_deg": init_deg})
    pitch_errs, wheel_taus, sats = [], [], []
    steps = 0
    while True:
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        pitch_errs.append(float(np.rad2deg(info["gt_pitch_err_rad"])))
        wheel_taus.append(0.5 * (abs(info["wheel_tau_r_nm"]) + abs(info["wheel_tau_l_nm"])))
        sats.append(1.0 if info["wheel_saturated"] else 0.0)
        if terminated or truncated:
            break

    dt_rl = env.cfg.frame_skip * env.model.opt.timestep
    p_arr = np.asarray(pitch_errs)
    return {
        "init_deg": init_deg,
        "survival_s": round(steps * dt_rl, 3),
        "survived": not terminated,
        "final_err_deg": round(float(p_arr[-1]), 3),
        "rms_err_deg": round(float(np.sqrt(np.mean(p_arr**2))), 3),
        "max_err_deg": round(float(np.max(np.abs(p_arr))), 3),
        "avg_tau_nm": round(float(np.mean(wheel_taus)), 4),
        "sat_pct": round(100.0 * float(np.mean(sats)), 2),
        "drift_m": round(float(info["gt_x_m"]), 4),
    }


def eval_lqr_episode(rl_cfg: RLConfig, init_deg: float) -> dict:
    model = mujoco.MjModel.from_xml_path(str(rl_cfg.model_path))
    data = mujoco.MjData(model)
    lqr_cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=lqr_cfg)
    est = StateEstimator(model, config=lqr_cfg)

    mujoco.mj_resetData(model, data)
    th0 = lqr_cfg.theta_eq_rad + np.deg2rad(init_deg)
    data.qpos[ctrl.free_qpos_adr] = lqr_cfg.base_to_wheel_z_m * np.sin(th0)
    data.qpos[ctrl.free_qpos_adr + 2] = lqr_cfg.wheel_radius_m + lqr_cfg.base_to_wheel_z_m * np.cos(th0)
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

    max_steps = int(round(rl_cfg.episode_duration_s / model.opt.timestep))
    pitch_errs, wheel_taus, sats = [], [], []
    survived = True
    steps = 0
    for _ in range(max_steps):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        mujoco.mj_sensorPos(model, data)
        mujoco.mj_sensorVel(model, data)
        s_est = est.update(data)
        tel = ctrl.apply_control_from_estimate(data, s_est)
        s_gt, _ = ctrl.extract_state(data)
        err_deg = float(np.rad2deg(s_gt[2]))
        pitch_errs.append(err_deg)
        wheel_taus.append(abs(tel.wheel_tau_cmd_nm))
        sats.append(1.0 if tel.wheel_saturated else 0.0)
        steps += 1
        mujoco.mj_step(model, data)
        if abs(err_deg) > rl_cfg.max_pitch_err_deg:
            survived = False
            break

    p_arr = np.asarray(pitch_errs)
    return {
        "init_deg": init_deg,
        "survival_s": round(steps * model.opt.timestep, 3),
        "survived": survived,
        "final_err_deg": round(float(p_arr[-1]), 3),
        "rms_err_deg": round(float(np.sqrt(np.mean(p_arr**2))), 3),
        "max_err_deg": round(float(np.max(np.abs(p_arr))), 3),
        "avg_tau_nm": round(float(np.mean(wheel_taus)), 4),
        "sat_pct": round(100.0 * float(np.mean(sats)), 2),
        "drift_m": round(float(s_gt[0]), 4),
    }


def evaluate_all(model_path: Path, seed: int = 123) -> tuple[list[dict], list[dict]]:
    rl_cfg = RLConfig()
    env = DynamicBalancingEnv(config=rl_cfg)
    policy = PPO.load(str(model_path), device="cpu")

    rng = np.random.default_rng(seed)
    rand_tilts = [round(float(x), 2) for x in rng.uniform(-5.0, 5.0, size=5)]
    test_tilts = [0.0, 3.0, -3.0, 5.0, -5.0, *rand_tilts]

    ppo_results = [eval_ppo_episode(env, policy, deg) for deg in test_tilts]
    lqr_results = [eval_lqr_episode(rl_cfg, deg) for deg in test_tilts]
    env.close()

    print(f"=== Evaluation: PPO ({model_path.name}) vs Classical LQR (10s episodes) ===")
    print("Tilt(deg) | PPO Surv(s) | LQR Surv(s) | PPO RMS(deg) | LQR RMS(deg) | PPO Tau(Nm) | LQR Tau(Nm) | PPO Drift(m) | LQR Drift(m)")
    for p, l in zip(ppo_results, lqr_results):
        print(
            f"{p['init_deg']:+8.2f} | {p['survival_s']:11.3f} | {l['survival_s']:11.3f} | "
            f"{p['rms_err_deg']:12.3f} | {l['rms_err_deg']:12.3f} | "
            f"{p['avg_tau_nm']:11.4f} | {l['avg_tau_nm']:11.4f} | "
            f"{p['drift_m']:+12.4f} | {l['drift_m']:+12.4f}"
        )

    ppo_succ = 100.0 * sum(r["survived"] for r in ppo_results) / len(ppo_results)
    lqr_succ = 100.0 * sum(r["survived"] for r in lqr_results) / len(lqr_results)
    print(f"\nSuccess Rate -> PPO: {ppo_succ:.1f}% ({sum(r['survived'] for r in ppo_results)}/{len(ppo_results)}) | "
          f"LQR: {lqr_succ:.1f}% ({sum(r['survived'] for r in lqr_results)}/{len(lqr_results)})")
    return ppo_results, lqr_results


def main() -> None:
    default_best = RL_ROOT / "policies" / "best_model" / "best_model.zip"
    default_final = RL_ROOT / "policies" / "ppo_balancer_final.zip"
    default_model = default_best if default_best.exists() else default_final

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=default_model, help="Path to saved PPO .zip")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for randomized tilts")
    args = parser.parse_args()
    evaluate_all(args.model, seed=args.seed)


if __name__ == "__main__":
    main()
