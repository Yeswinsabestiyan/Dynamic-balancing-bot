#!/usr/bin/env python3
"""Evaluate Phase 11 learned leg PPO policy on standing, crouching, disturbance, and low-bar traversal."""

import argparse
from pathlib import Path
import sys
import numpy as np
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.config import LegRLConfig, RL_ROOT
from rl.leg_env import AdaptiveLegEnv


def run_leg_eval(
    policy: PPO,
    name: str,
    cfg: LegRLConfig,
    options: dict,
    seed: int = 100,
) -> dict:
    env = AdaptiveLegEnv(config=cfg)
    obs, _ = env.reset(seed=seed, options=options)
    h_errs, p_errs, leg_taus = [], [], []
    steps = 0
    while True:
        act, _ = policy.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        steps += 1
        h_errs.append(abs(info["h_err_m"]) * 1000.0)
        p_errs.append(abs(np.rad2deg(info["gt_pitch_err_rad"])))
        leg_taus.append(float(np.mean(np.abs(info["leg_taus_nm"]))))
        if term or trunc:
            break
    env.close()
    return {
        "name": name,
        "survived": not term,
        "collided": info["collided"],
        "h_mae_mm": round(float(np.mean(h_errs)), 2),
        "final_h_m": round(float(info["h_est_m"]), 4),
        "pitch_rms_deg": round(float(np.sqrt(np.mean(np.square(p_errs)))), 3),
        "avg_leg_tau_nm": round(float(np.mean(leg_taus)), 3),
        "final_x_m": round(float(info["gt_x_m"]), 3),
    }


def evaluate_all(model_path: Path) -> None:
    policy = PPO.load(str(model_path), device="cpu")
    stand_h = LegRLConfig().stand_height_m
    crouch_h = LegRLConfig().crouch_height_m

    cases = [
        ("1_stand_0.183m", LegRLConfig(episode_duration_s=6.0), {"init_pitch_deg": 0.0, "height_schedule": [(0.0, stand_h)]}),
        ("2_crouch_0.135m", LegRLConfig(episode_duration_s=6.0), {"init_pitch_deg": 0.0, "height_schedule": [(0.0, stand_h), (1.0, crouch_h)]}),
        ("3_crouch_and_stand", LegRLConfig(episode_duration_s=8.0), {"init_pitch_deg": 2.0, "height_schedule": [(0.0, stand_h), (1.5, crouch_h), (4.5, stand_h)]}),
        ("4_disturbance_push", LegRLConfig(episode_duration_s=8.0, push_prob=1.0), {"init_pitch_deg": -2.5, "height_schedule": [(0.0, stand_h), (2.0, crouch_h), (5.0, stand_h)]}),
        ("5_low_bar_traversal", LegRLConfig(task_mode="low_bar", forward_vel_mps=0.20, episode_duration_s=10.0), {"init_pitch_deg": 0.0, "forward_vel_mps": 0.20, "enable_low_bar": True, "low_bar_x": 0.90}),
    ]

    print(f"=== Phase 11 Evaluation ({model_path.name}) ===")
    print("Task                  | Survived | Collided | h_MAE(mm) | Final_h(m) | PitchRMS(deg) | AvgTau(Nm) | Final_x(m)")
    results = []
    for name, cfg, opts in cases:
        r = run_leg_eval(policy, name, cfg, opts, seed=2026)
        results.append(r)
        print(
            f"{r['name']:21s} | {str(r['survived']):8s} | {str(r['collided']):8s} | "
            f"{r['h_mae_mm']:9.2f} | {r['final_h_m']:10.4f} | {r['pitch_rms_deg']:13.3f} | "
            f"{r['avg_leg_tau_nm']:10.3f} | {r['final_x_m']:+10.3f}"
        )


def main() -> None:
    default_best = RL_ROOT / "policies" / "leg_control_v2" / "best_model" / "best_model.zip"
    default_final = RL_ROOT / "policies" / "leg_control_v2" / "ppo_leg_final.zip"
    default_model = default_best if default_best.exists() else default_final
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=default_model, help="Path to saved Phase 11 PPO .zip")
    args = parser.parse_args()
    evaluate_all(args.model)


if __name__ == "__main__":
    main()
