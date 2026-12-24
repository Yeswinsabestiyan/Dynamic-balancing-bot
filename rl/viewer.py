#!/usr/bin/env python3
"""Live MuJoCo viewer evaluation for a trained PPO balancing policy."""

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

from rl.config import RLConfig, RL_ROOT
from rl.environment import DynamicBalancingEnv


def run_live_viewer(
    model_path: Path,
    tilts_deg: tuple[float, ...] = (0.0, 5.0, -5.0),
    episode_s: float = 5.0,
    realtime: bool = True,
) -> None:
    cfg = RLConfig(episode_duration_s=episode_s)
    env = DynamicBalancingEnv(config=cfg)
    policy = PPO.load(str(model_path), device="cpu")
    dt_rl = cfg.frame_skip * env.model.opt.timestep

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 0.85
        viewer.cam.azimuth = 120.0
        viewer.cam.elevation = -18.0

        for deg in tilts_deg:
            if not viewer.is_running():
                break
            obs, info = env.reset(options={"init_pitch_deg": deg})
            terminated = False
            truncated = False
            while not (terminated or truncated) and viewer.is_running():
                action, _ = policy.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                viewer.cam.lookat[0] = float(env.data.qpos[env.free_qpos_adr])
                viewer.sync()
                if realtime:
                    time.sleep(dt_rl)
            print(
                f"PPO viewer tilt={deg:+.1f} deg -> survived={not terminated}, "
                f"final_err={np.rad2deg(info['gt_pitch_err_rad']):+.3f} deg, "
                f"drift={info['gt_x_m']:+.4f} m"
            )

    env.close()


def main() -> None:
    default_best = RL_ROOT / "policies" / "best_model" / "best_model.zip"
    default_final = RL_ROOT / "policies" / "ppo_balancer_final.zip"
    default_model = default_best if default_best.exists() else default_final

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=default_model, help="Path to saved PPO .zip")
    parser.add_argument("--episode-s", type=float, default=5.0, help="Seconds per tilt episode")
    parser.add_argument("--fast", action="store_true", help="Run without real-time sleep")
    args = parser.parse_args()
    run_live_viewer(args.model, episode_s=args.episode_s, realtime=not args.fast)


if __name__ == "__main__":
    main()
