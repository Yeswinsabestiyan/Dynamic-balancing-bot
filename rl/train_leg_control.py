#!/usr/bin/env python3
"""Curriculum PPO training for Phase 11 learned 4-DOF adaptive leg control."""

import argparse
from pathlib import Path
import sys
import time
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rl.config import LegPPOConfig, LegRLConfig, RL_ROOT
from rl.leg_env import AdaptiveLegEnv


class LegMetricsCallback(BaseCallback):
    """Logs height tracking RMSE and pitch error to TensorBoard."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._h_errs: list[float] = []
        self._p_errs: list[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for idx, info in enumerate(infos):
            if "h_err_m" in info:
                self._h_errs.append(abs(float(info["h_err_m"])))
                self._p_errs.append(abs(float(np.rad2deg(info["gt_pitch_err_rad"]))))
            if idx < len(dones) and dones[idx] and self._h_errs:
                self.logger.record("leg/mean_abs_h_err_mm", 1000.0 * float(np.mean(self._h_errs)))
                self.logger.record("leg/mean_abs_pitch_err_deg", float(np.mean(self._p_errs)))
                self._h_errs.clear()
                self._p_errs.clear()
        return True


def make_leg_env(rank: int, seed: int, cfg: LegRLConfig):
    def _init():
        env = AdaptiveLegEnv(config=cfg)
        env.reset(seed=seed + rank)
        return Monitor(env)
    return _init


def train_leg_curriculum(
    n_envs: int | None = None,
    seed: int | None = None,
    scale: float = 1.0,
    use_subproc: bool = True,
) -> Path:
    ppo_cfg = LegPPOConfig()
    envs = n_envs if n_envs is not None else ppo_cfg.n_envs
    run_seed = seed if seed is not None else ppo_cfg.seed

    policies_dir = RL_ROOT / "policies" / "leg_control_v2"
    best_dir = policies_dir / "best_model"
    ckpt_dir = RL_ROOT / "checkpoints" / "leg_control_v2"
    logs_dir = RL_ROOT / "logs" / "leg_control_v2"
    for d in (policies_dir, best_dir, ckpt_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    stages = [
        (
            "Stage1_Height",
            max(10_000, int(round(ppo_cfg.stage1_steps * scale))),
            LegRLConfig(task_mode="height", forward_vel_mps=0.0, push_prob=0.0, init_pitch_range_deg=3.0),
        ),
        (
            "Stage2_MoveAndPush",
            max(10_000, int(round(ppo_cfg.stage2_steps * scale))),
            LegRLConfig(task_mode="disturbance", forward_vel_mps=0.16, push_prob=0.6, init_pitch_range_deg=3.5),
        ),
        (
            "Stage3_LowBar",
            max(10_000, int(round(ppo_cfg.stage3_steps * scale))),
            LegRLConfig(task_mode="low_bar", forward_vel_mps=0.18, push_prob=0.25, episode_duration_s=12.0, init_pitch_range_deg=2.5),
        ),
    ]

    vec_cls = SubprocVecEnv if (use_subproc and envs > 1) else DummyVecEnv
    model: PPO | None = None
    t_total = time.time()

    for idx, (stage_name, stage_steps, stage_cfg) in enumerate(stages):
        print(f"\n=== Leg Curriculum {stage_name} ({stage_steps:,} steps, mode={stage_cfg.task_mode}) ===")
        vec_env = vec_cls([make_leg_env(i, run_seed + idx * 100, stage_cfg) for i in range(envs)])
        eval_env = DummyVecEnv([make_leg_env(999 + idx, run_seed, stage_cfg)])
        stage_best = best_dir if idx == len(stages) - 1 else (policies_dir / "stages" / stage_name.lower())
        stage_best.mkdir(parents=True, exist_ok=True)

        if model is None:
            model = PPO(
                "MlpPolicy",
                vec_env,
                learning_rate=ppo_cfg.learning_rate,
                n_steps=ppo_cfg.n_steps,
                batch_size=ppo_cfg.batch_size,
                n_epochs=ppo_cfg.n_epochs,
                gamma=ppo_cfg.gamma,
                gae_lambda=ppo_cfg.gae_lambda,
                clip_range=ppo_cfg.clip_range,
                ent_coef=ppo_cfg.ent_coef,
                vf_coef=ppo_cfg.vf_coef,
                max_grad_norm=ppo_cfg.max_grad_norm,
                policy_kwargs={"log_std_init": ppo_cfg.log_std_init, "net_arch": [128, 128]},
                seed=run_seed,
                tensorboard_log=str(logs_dir),
                verbose=1,
                device="cpu",
            )
        else:
            model.set_env(vec_env)

        callbacks = CallbackList(
            [
                CheckpointCallback(
                    save_freq=max(1, ppo_cfg.checkpoint_freq // envs),
                    save_path=str(ckpt_dir),
                    name_prefix=f"ppo_leg_{stage_name.lower()}",
                ),
                EvalCallback(
                    eval_env,
                    best_model_save_path=str(stage_best),
                    log_path=str(logs_dir / stage_name.lower()),
                    eval_freq=max(1, ppo_cfg.eval_freq // envs),
                    n_eval_episodes=ppo_cfg.n_eval_episodes,
                    deterministic=True,
                    verbose=1,
                ),
                LegMetricsCallback(),
            ]
        )

        t0 = time.time()
        model.learn(
            total_timesteps=stage_steps,
            callback=callbacks,
            reset_num_timesteps=(idx == 0),
            tb_log_name="PPO_leg_control",
            progress_bar=False,
        )
        print(f"Finished {stage_name} in {time.time() - t0:.1f}s")
        vec_env.close()
        eval_env.close()

    assert model is not None
    final_path = policies_dir / "ppo_leg_final.zip"
    model.save(str(final_path))
    total_steps = sum(s[1] for s in stages)
    elapsed = time.time() - t_total
    print(f"\nLeg curriculum training complete in {elapsed:.1f}s ({total_steps / elapsed:.0f} steps/s). Saved: {final_path}")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-envs", type=int, default=None, help="Number of parallel environments")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor for curriculum steps")
    parser.add_argument("--dummy-vec", action="store_true", help="Use DummyVecEnv instead of SubprocVecEnv")
    args = parser.parse_args()
    train_leg_curriculum(n_envs=args.n_envs, seed=args.seed, scale=args.scale, use_subproc=not args.dummy_vec)


if __name__ == "__main__":
    main()
