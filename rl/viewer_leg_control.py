#!/usr/bin/env python3
"""Live MuJoCo GUI demonstration for Phase 11 learned leg height & low-bar crouch traversal."""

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

from rl.config import LegRLConfig, RL_ROOT
from rl.leg_env import AdaptiveLegEnv


def run_live_viewer(model_path: Path, realtime: bool = True) -> None:
    stand_h = LegRLConfig().stand_height_m
    crouch_h = LegRLConfig().crouch_height_m
    cfg = LegRLConfig(task_mode="height", forward_vel_mps=0.0, episode_duration_s=8.0)
    env = AdaptiveLegEnv(config=cfg)
    policy = PPO.load(str(model_path), device="cpu")

    sched = [(0.0, stand_h), (1.5, crouch_h), (4.5, stand_h)]
    obs, info = env.reset(seed=77, options={"init_pitch_deg": 0.0, "height_schedule": sched})
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 1.2
        viewer.cam.azimuth = 110.0
        viewer.cam.elevation = -12.0

        terminated = False
        truncated = False
        step = 0
        while not (terminated or truncated) and viewer.is_running():
            act, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(act)
            step += 1
            viewer.cam.lookat[0] = info["gt_x_m"]
            viewer.sync()
            if step % 100 == 0:
                print(
                    f"t={step * env.dt_rl:4.1f}s | x={info['gt_x_m']:+.2f}m | "
                    f"h_cmd={info['h_target_m']:.3f}m | h_est={info['h_est_m']:.3f}m | "
                    f"pitch_err={np.rad2deg(info['gt_pitch_err_rad']):+.2f}deg"
                )
            if realtime:
                time.sleep(env.dt_rl)

        print(
            f"\nLow-bar traversal finished -> survived={not terminated}, "
            f"collided={info['collided']}, final_x={info['gt_x_m']:+.2f}m, "
            f"final_h={info['h_est_m']:.3f}m"
        )
    env.close()


def main() -> None:
    default_best = RL_ROOT / "policies" / "leg_control_v2" / "best_model" / "best_model.zip"
    default_final = RL_ROOT / "policies" / "leg_control_v2" / "ppo_leg_final.zip"
    default_model = default_best if default_best.exists() else default_final
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=default_model, help="Path to saved Phase 11 PPO .zip")
    parser.add_argument("--fast", action="store_true", help="Run without real-time sleep")
    args = parser.parse_args()
    run_live_viewer(args.model, realtime=not args.fast)


if __name__ == "__main__":
    main()
