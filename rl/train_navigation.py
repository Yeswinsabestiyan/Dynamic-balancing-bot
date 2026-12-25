#!/usr/bin/env python3
"""Train Phase 10 high-level PPO obstacle-avoidance navigation policy (HRL)."""

import argparse
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import numpy as np

from rl.config import NavPPOConfig, NavRLConfig, RL_ROOT
from rl.navigation_env import AutonomousNavEnv


class NavMetricsCallback(BaseCallback):
    """Logs goal success, collision, and fall rates to TensorBoard."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._successes: list[float] = []
        self._collisions: list[float] = []
        self._falls: list[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for idx, done in enumerate(dones):
            if done and idx < len(infos):
                info = infos[idx]
                self._successes.append(float(info.get("reached_goal", False)))
                self._collisions.append(float(info.get("collided", False)))
                self._falls.append(float(info.get("fell", False)))
                if len(self._successes) >= 20:
                    self.logger.record("nav/success_rate", float(np.mean(self._successes)))
                    self.logger.record("nav/collision_rate", float(np.mean(self._collisions)))
                    self.logger.record("nav/fall_rate", float(np.mean(self._falls)))
                    self._successes.clear()
                    self._collisions.clear()
                    self._falls.clear()
        return True


def make_nav_env(rank: int, seed: int, cfg: NavRLConfig):
    def _init():
        env = AutonomousNavEnv(config=cfg)
        env.reset(seed=seed + rank)
        return Monitor(env)
    return _init


def train_navigation(
    n_envs: int | None = None,
    seed: int | None = None,
    scale: float = 1.0,
    use_subproc: bool = True,
) -> Path:
    ppo_cfg = NavPPOConfig()
    envs = n_envs if n_envs is not None else ppo_cfg.n_envs
    run_seed = seed if seed is not None else ppo_cfg.seed

    policies_dir = RL_ROOT / "policies" / "navigation"
    best_dir = policies_dir / "best_model"
    ckpt_dir = RL_ROOT / "checkpoints" / "navigation"
    logs_dir = RL_ROOT / "logs" / "navigation"
    for d in (policies_dir, best_dir, ckpt_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    stages = [
        ("Stage1_Easy", max(5_000, int(round(ppo_cfg.stage1_steps * scale))), NavRLConfig(layout_mode="easy")),
        ("Stage2_Mixed", max(5_000, int(round(ppo_cfg.stage2_steps * scale))), NavRLConfig(layout_mode="mixed")),
    ]

    vec_cls = SubprocVecEnv if (use_subproc and envs > 1) else DummyVecEnv
    model: PPO | None = None
    t_total = time.time()

    for idx, (stage_name, stage_steps, stage_cfg) in enumerate(stages):
        print(f"\n=== Nav Curriculum {stage_name} ({stage_steps:,} HRL steps, layout={stage_cfg.layout_mode}) ===")
        vec_env = vec_cls([make_nav_env(i, run_seed + idx * 100, stage_cfg) for i in range(envs)])
        eval_env = DummyVecEnv([make_nav_env(999 + idx, run_seed, stage_cfg)])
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
                    name_prefix=f"ppo_nav_{stage_name.lower()}",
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
                NavMetricsCallback(),
            ]
        )

        t0 = time.time()
        model.learn(
            total_timesteps=stage_steps,
            callback=callbacks,
            reset_num_timesteps=(idx == 0),
            tb_log_name="PPO_navigation",
            progress_bar=False,
        )
        print(f"Finished {stage_name} in {time.time() - t0:.1f}s")
        vec_env.close()
        eval_env.close()

    assert model is not None
    final_path = policies_dir / "ppo_navigation_final.zip"
    model.save(str(final_path))
    total_steps = sum(s[1] for s in stages)
    elapsed = time.time() - t_total
    print(f"\nNavigation training complete in {elapsed:.1f}s ({total_steps / elapsed:.1f} HRL steps/s). Saved: {final_path}")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-envs", type=int, default=None, help="Number of parallel environments")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor for step counts")
    parser.add_argument("--dummy-vec", action="store_true", help="Use DummyVecEnv instead of SubprocVecEnv")
    args = parser.parse_args()
    train_navigation(
        n_envs=args.n_envs,
        seed=args.seed,
        scale=args.scale,
        use_subproc=not args.dummy_vec,
    )


if __name__ == "__main__":
    main()
