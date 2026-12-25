#!/usr/bin/env python3
"""Live MuJoCo GUI demonstration for Phase 10 autonomous HRL obstacle avoidance."""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.config import NavRLConfig, RL_ROOT
from rl.navigation_env import AutonomousNavEnv


def run_live_viewer(
    model_path: Path,
    layouts: tuple[str, ...] = ("single", "multi", "narrow"),
    realtime: bool = True,
) -> None:
    cfg = NavRLConfig(episode_duration_s=20.0)
    env = AutonomousNavEnv(config=cfg)
    policy = PPO.load(str(model_path), device="cpu")

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 3.2
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -32.0

        for idx, layout in enumerate(layouts):
            if not viewer.is_running():
                break
            obs, info = env.reset(
                seed=777 + idx,
                options={"layout": layout, "init_pitch_deg": 0.0, "init_yaw_deg": 0.0},
            )
            terminated = False
            truncated = False
            step = 0
            while not (terminated or truncated) and viewer.is_running():
                act, _ = policy.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(act)
                step += 1
                bx, by = info["base_xy"]
                viewer.cam.lookat[0] = bx
                viewer.cam.lookat[1] = by
                viewer.sync()
                if step % 10 == 0:
                    print(
                        f"[{layout}] t={step * env.dt_high:4.1f}s | pos=({bx:+.2f},{by:+.2f}) | "
                        f"goal_d={info['goal_dist_m']:.2f}m | min_ray={info['min_ray_m']:.2f}m | "
                        f"v={info['v_cmd_mps']:+.2f} | steer={info['steer_tau_nm']:+.2f}"
                    )
                if realtime:
                    time.sleep(env.dt_high)

            print(
                f"Course '{layout}' finished -> reached_goal={info['reached_goal']}, "
                f"collided={info['collided']}, fell={info['fell']}, "
                f"time={step * env.dt_high:.1f}s, final_dist={info['goal_dist_m']:.2f}m\n"
            )

    env.close()


def main() -> None:
    default_best = RL_ROOT / "policies" / "navigation" / "best_model" / "best_model.zip"
    default_final = RL_ROOT / "policies" / "navigation" / "ppo_navigation_final.zip"
    default_model = default_best if default_best.exists() else default_final

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=default_model, help="Path to saved Phase 10 PPO .zip")
    parser.add_argument("--fast", action="store_true", help="Run without real-time sleep")
    args = parser.parse_args()
    run_live_viewer(args.model, realtime=not args.fast)


if __name__ == "__main__":
    main()
