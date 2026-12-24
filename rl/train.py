#!/usr/bin/env python3
"""Train the first wheel-only PPO balancing policy for Dynamic Balancing Bot."""

import argparse
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rl.callbacks import BalanceMetricsCallback
from rl.config import PPOConfig, RLConfig, RL_ROOT
from rl.environment import DynamicBalancingEnv


def make_env(rank: int, seed: int, rl_cfg: RLConfig):
    """Factory creating an independent DynamicBalancingEnv instance per worker."""
    def _init():
        env = DynamicBalancingEnv(config=rl_cfg)
        env.reset(seed=seed + rank)
        return Monitor(env)
    return _init


def train(
    total_timesteps: int | None = None,
    n_envs: int | None = None,
    seed: int | None = None,
    use_subproc: bool = True,
) -> Path:
    rl_cfg = RLConfig()
    ppo_cfg = PPOConfig()

    steps = total_timesteps if total_timesteps is not None else ppo_cfg.total_timesteps
    envs = n_envs if n_envs is not None else ppo_cfg.n_envs
    run_seed = seed if seed is not None else ppo_cfg.seed

    policies_dir = RL_ROOT / "policies"
    best_dir = policies_dir / "best_model"
    ckpt_dir = RL_ROOT / "checkpoints"
    logs_dir = RL_ROOT / "logs"
    for d in (policies_dir, best_dir, ckpt_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    env_fns = [make_env(i, run_seed, rl_cfg) for i in range(envs)]
    vec_cls = SubprocVecEnv if (use_subproc and envs > 1) else DummyVecEnv
    vec_env = vec_cls(env_fns)

    eval_env = DummyVecEnv([make_env(999, run_seed, rl_cfg)])

    callbacks = CallbackList(
        [
            CheckpointCallback(
                save_freq=max(1, ppo_cfg.checkpoint_freq // envs),
                save_path=str(ckpt_dir),
                name_prefix="ppo_balancer",
            ),
            EvalCallback(
                eval_env,
                best_model_save_path=str(best_dir),
                log_path=str(logs_dir),
                eval_freq=max(1, ppo_cfg.eval_freq // envs),
                n_eval_episodes=ppo_cfg.n_eval_episodes,
                deterministic=True,
                verbose=1,
            ),
            BalanceMetricsCallback(),
        ]
    )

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

    t0 = time.time()
    model.learn(total_timesteps=steps, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0

    final_path = policies_dir / "ppo_balancer_final.zip"
    model.save(str(final_path))
    print(f"Training completed in {elapsed:.1f}s ({steps / elapsed:.0f} steps/s). Saved: {final_path}")

    vec_env.close()
    eval_env.close()
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=None, help="Total training timesteps")
    parser.add_argument("--n-envs", type=int, default=None, help="Number of parallel environments")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--dummy-vec", action="store_true", help="Use DummyVecEnv instead of SubprocVecEnv")
    args = parser.parse_args()
    train(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        seed=args.seed,
        use_subproc=not args.dummy_vec,
    )


if __name__ == "__main__":
    main()
