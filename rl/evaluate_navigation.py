#!/usr/bin/env python3
"""Evaluate Phase 10 HRL PPO navigation policy across unseen obstacle courses."""

import argparse
from pathlib import Path
import sys
import numpy as np
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.config import NavRLConfig, RL_ROOT
from rl.navigation_env import AutonomousNavEnv


def run_eval_episodes(
    policy: PPO,
    layout: str,
    n_episodes: int = 5,
    seed_base: int = 1000,
    start_xy: list[float] | None = None,
) -> dict:
    cfg = NavRLConfig(layout_mode=layout, episode_duration_s=25.0)
    env = AutonomousNavEnv(config=cfg)

    successes, collisions, falls, times = [], [], [], []
    for ep in range(n_episodes):
        opts = {"layout": layout}
        if start_xy is not None:
            opts["start_xy"] = start_xy
        obs, _ = env.reset(seed=seed_base + ep, options=opts)
        steps = 0
        while True:
            act, _ = policy.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            steps += 1
            if term or trunc:
                break
        successes.append(int(info["reached_goal"]))
        collisions.append(int(info["collided"]))
        falls.append(int(info["fell"]))
        times.append(steps * env.dt_high)

    env.close()
    return {
        "layout": layout if start_xy is None else f"{layout} (start={start_xy})",
        "episodes": n_episodes,
        "success_pct": round(100.0 * float(np.mean(successes)), 1),
        "collision_pct": round(100.0 * float(np.mean(collisions)), 1),
        "survival_pct": round(100.0 * (1.0 - float(np.mean(falls))), 1),
        "avg_time_s": round(float(np.mean(times)), 2),
    }


def evaluate_all(model_path: Path, n_episodes: int = 5) -> None:
    policy = PPO.load(str(model_path), device="cpu")
    suites = [
        ("open", None, 1000),
        ("single", None, 2000),
        ("multi", None, 3000),
        ("narrow", None, 4000),
        ("random", None, 5000),
        ("single", [-0.5, 0.4], 6000),
        ("multi", [-0.4, -0.4], 7000),
    ]

    print(f"=== Phase 10 HRL Navigation Evaluation ({model_path.name}) ===")
    print("Course                         | Eps | Success% | Collision% | Survival% | AvgTime(s)")
    all_res = []
    for layout, start_xy, sbase in suites:
        r = run_eval_episodes(policy, layout, n_episodes=n_episodes, seed_base=sbase, start_xy=start_xy)
        all_res.append(r)
        print(
            f"{r['layout']:30s} | {r['episodes']:3d} | {r['success_pct']:8.1f} | "
            f"{r['collision_pct']:10.1f} | {r['survival_pct']:9.1f} | {r['avg_time_s']:10.2f}"
        )

    print(
        f"\nOverall Mean -> Success: {np.mean([r['success_pct'] for r in all_res]):.1f}% | "
        f"Collision: {np.mean([r['collision_pct'] for r in all_res]):.1f}% | "
        f"Survival: {np.mean([r['survival_pct'] for r in all_res]):.1f}%"
    )


def main() -> None:
    default_best = RL_ROOT / "policies" / "navigation" / "best_model" / "best_model.zip"
    default_final = RL_ROOT / "policies" / "navigation" / "ppo_navigation_final.zip"
    default_model = default_best if default_best.exists() else default_final

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=default_model, help="Path to saved Phase 10 PPO .zip")
    parser.add_argument("--episodes", type=int, default=5, help="Episodes per course layout")
    args = parser.parse_args()
    evaluate_all(args.model, n_episodes=args.episodes)


if __name__ == "__main__":
    main()
