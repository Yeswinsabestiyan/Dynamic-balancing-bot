#!/usr/bin/env python3
"""Live MuJoCo viewer demonstration for Phase 9 PPO locomotion policy."""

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

from rl.config import LocomotionRLConfig, RL_ROOT
from rl.locomotion_env import DynamicLocomotionEnv


DEMO_SCHEDULE = [
    (0.0, 0.0),    # Stand still
    (2.0, 0.25),   # Move forward
    (5.0, 0.0),    # Stop
    (7.0, -0.25),  # Move backward
    (10.0, 0.25),  # Reverse backward -> forward
    (13.0, 0.0),   # Stop again
]


def run_live_viewer(
    model_path: Path,
    duration_s: float = 16.0,
    realtime: bool = True,
) -> None:
    cfg = LocomotionRLConfig(episode_duration_s=duration_s)
    env = DynamicLocomotionEnv(config=cfg)
    policy = PPO.load(str(model_path), device="cpu")
    dt_rl = env.dt_rl

    obs, info = env.reset(
        seed=42,
        options={"init_pitch_deg": 0.0, "command_schedule": DEMO_SCHEDULE},
    )

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 1.1
        viewer.cam.azimuth = 120.0
        viewer.cam.elevation = -18.0

        terminated = False
        truncated = False
        step = 0
        while not (terminated or truncated) and viewer.is_running():
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            step += 1
            viewer.cam.lookat[0] = float(env.data.qpos[env.free_qpos_adr])
            viewer.sync()
            if step % 100 == 0:
                print(
                    f"t={step * dt_rl:4.1f}s | cmd={info['cmd_vel_mps']:+.2f} m/s | "
                    f"gt_v={info['gt_x_dot_mps']:+.3f} m/s | x={info['gt_x_m']:+.3f} m | "
                    f"pitch_err={np.rad2deg(info['gt_pitch_err_rad']):+.2f} deg"
                )
            if realtime:
                time.sleep(dt_rl)

        print(
            f"\nViewer demo finished -> survived={not terminated}, "
            f"final_x={info['gt_x_m']:+.3f} m, "
            f"final_pitch_err={np.rad2deg(info['gt_pitch_err_rad']):+.2f} deg"
        )

    env.close()


def main() -> None:
    default_best = RL_ROOT / "policies" / "locomotion" / "best_model" / "best_model.zip"
    default_final = RL_ROOT / "policies" / "locomotion" / "ppo_locomotion_final.zip"
    default_model = default_best if default_best.exists() else default_final

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=default_model, help="Path to saved PPO .zip")
    parser.add_argument("--duration-s", type=float, default=16.0, help="Total demo duration in seconds")
    parser.add_argument("--fast", action="store_true", help="Run without real-time sleep")
    args = parser.parse_args()
    run_live_viewer(args.model, duration_s=args.duration_s, realtime=not args.fast)


if __name__ == "__main__":
    main()
