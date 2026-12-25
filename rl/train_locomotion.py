#!/usr/bin/env python3
"""Curriculum PPO training for Phase 9 wheel-only locomotion (Stages A -> B -> C -> D)."""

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
from rl.config import LocomotionPPOConfig, LocomotionRLConfig, RL_ROOT
from rl.locomotion_env import DynamicLocomotionEnv


def make_loco_env(rank: int, seed: int, cfg: LocomotionRLConfig):
    """Factory creating an independent DynamicLocomotionEnv instance per worker."""
    def _init():
        env = DynamicLocomotionEnv(config=cfg)
        env.reset(seed=seed + rank)
        return Monitor(env)
    return _init


def build_stage_configs(ppo_cfg: LocomotionPPOConfig, scale: float = 1.0) -> list[tuple[str, int, LocomotionRLConfig]]:
    """Build curriculum stages A -> B -> C -> D."""
    return [
        (
            "Stage_A_Stationary",
            max(10_000, int(round(ppo_cfg.stage_a_steps * scale))),
            LocomotionRLConfig(
                init_pitch_range_deg=5.0,
                max_vel_cmd_mps=0.0,
                command_mode="zero",
                zero_cmd_prob=1.0,
            ),
        ),
        (
            "Stage_B_SmallVel",
            max(10_000, int(round(ppo_cfg.stage_b_steps * scale))),
            LocomotionRLConfig(
                init_pitch_range_deg=4.0,
                max_vel_cmd_mps=0.10,
                command_mode="constant",
                zero_cmd_prob=0.2,
            ),
        ),
        (
            "Stage_C_FullVel",
            max(10_000, int(round(ppo_cfg.stage_c_steps * scale))),
            LocomotionRLConfig(
                init_pitch_range_deg=4.0,
                max_vel_cmd_mps=0.30,
                command_mode="constant",
                zero_cmd_prob=0.2,
            ),
        ),
        (
            "Stage_D_RandomTransitions",
            max(10_000, int(round(ppo_cfg.stage_d_steps * scale))),
            LocomotionRLConfig(
                init_pitch_range_deg=5.0,
                max_vel_cmd_mps=0.30,
                command_mode="random_steps",
                cmd_change_interval_s=2.5,
                zero_cmd_prob=0.25,
            ),
        ),
    ]


def train_curriculum(
    n_envs: int | None = None,
    seed: int | None = None,
    scale: float = 1.0,
    use_subproc: bool = True,
) -> Path:
    ppo_cfg = LocomotionPPOConfig()
    envs = n_envs if n_envs is not None else ppo_cfg.n_envs
    run_seed = seed if seed is not None else ppo_cfg.seed

    policies_dir = RL_ROOT / "policies" / "locomotion"
    best_dir = policies_dir / "best_model"
    ckpt_dir = RL_ROOT / "checkpoints" / "locomotion"
    logs_dir = RL_ROOT / "logs" / "locomotion"
    for d in (policies_dir, best_dir, ckpt_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    stages = build_stage_configs(ppo_cfg, scale=scale)
    vec_cls = SubprocVecEnv if (use_subproc and envs > 1) else DummyVecEnv
    model: PPO | None = None
    t_total = time.time()

    for idx, (stage_name, stage_steps, stage_cfg) in enumerate(stages):
        print(f"\n=== Curriculum {stage_name} ({stage_steps:,} steps, max_vel=+-{stage_cfg.max_vel_cmd_mps:.2f} m/s) ===")
        vec_env = vec_cls([make_loco_env(i, run_seed + idx * 100, stage_cfg) for i in range(envs)])
        # Evaluate each stage on its own task; only the final Stage D writes to policies/locomotion/best_model
        stage_eval_env = DummyVecEnv([make_loco_env(999 + idx, run_seed, stage_cfg)])
        stage_best_dir = best_dir if idx == len(stages) - 1 else (policies_dir / "stages" / stage_name.lower())
        stage_best_dir.mkdir(parents=True, exist_ok=True)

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
                    name_prefix=f"ppo_loco_{stage_name.lower()}",
                ),
                EvalCallback(
                    stage_eval_env,
                    best_model_save_path=str(stage_best_dir),
                    log_path=str(logs_dir / stage_name.lower()),
                    eval_freq=max(1, ppo_cfg.eval_freq // envs),
                    n_eval_episodes=ppo_cfg.n_eval_episodes,
                    deterministic=True,
                    verbose=1,
                ),
                BalanceMetricsCallback(),
            ]
        )

        t0 = time.time()
        model.learn(
            total_timesteps=stage_steps,
            callback=callbacks,
            reset_num_timesteps=(idx == 0),
            tb_log_name="PPO_locomotion",
            progress_bar=False,
        )
        print(f"Finished {stage_name} in {time.time() - t0:.1f}s")
        vec_env.close()
        stage_eval_env.close()

    assert model is not None
    final_path = policies_dir / "ppo_locomotion_final.zip"
    model.save(str(final_path))
    total_steps = sum(s[1] for s in stages)
    elapsed = time.time() - t_total
    print(f"\nCurriculum training complete in {elapsed:.1f}s ({total_steps / elapsed:.0f} steps/s). Saved: {final_path}")

    return final_path


def finetune_crouch(timesteps: int = 150_000, n_envs: int = 8, seed: int = 42) -> Path:
    """Fine-tune Phase 9 wheel policy across crouched leg postures -> policies/locomotion_v2."""
    ppo_cfg = LocomotionPPOConfig()
    base_model = RL_ROOT / "policies" / "locomotion" / "best_model" / "best_model.zip"
    out_dir = RL_ROOT / "policies" / "locomotion_v2"
    best_dir = out_dir / "best_model"
    logs_dir = RL_ROOT / "logs" / "locomotion_v2"
    for d in (out_dir, best_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    cfg = LocomotionRLConfig(
        init_pitch_range_deg=4.0,
        max_vel_cmd_mps=0.30,
        command_mode="random_steps",
        cmd_change_interval_s=2.5,
        zero_cmd_prob=0.25,
        crouch_q_range=0.38,
    )
    vec_env = SubprocVecEnv([make_loco_env(i, seed, cfg) for i in range(n_envs)])
    eval_env = DummyVecEnv([make_loco_env(999, seed, cfg)])

    model = PPO.load(str(base_model), env=vec_env, device="cpu")
    model.learning_rate = 1.5e-4
    callbacks = CallbackList(
        [
            EvalCallback(
                eval_env,
                best_model_save_path=str(best_dir),
                log_path=str(logs_dir),
                eval_freq=max(1, 20_000 // n_envs),
                n_eval_episodes=5,
                deterministic=True,
                verbose=1,
            ),
            BalanceMetricsCallback(),
        ]
    )
    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=callbacks, reset_num_timesteps=False, tb_log_name="PPO_loco_v2")
    final_path = out_dir / "ppo_locomotion_v2_final.zip"
    model.save(str(final_path))
    print(f"Crouch fine-tuning completed in {time.time() - t0:.1f}s. Saved: {final_path}")
    vec_env.close()
    eval_env.close()
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-envs", type=int, default=None, help="Number of parallel environments")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor for curriculum step counts")
    parser.add_argument("--dummy-vec", action="store_true", help="Use DummyVecEnv instead of SubprocVecEnv")
    parser.add_argument("--crouch-finetune", action="store_true", help="Fine-tune Phase 9 across crouch postures")
    parser.add_argument("--timesteps", type=int, default=150_000, help="Timesteps for crouch fine-tuning")
    args = parser.parse_args()
    if args.crouch_finetune:
        finetune_crouch(timesteps=args.timesteps, n_envs=args.n_envs or 8, seed=args.seed or 42)
    else:
        train_curriculum(
            n_envs=args.n_envs,
            seed=args.seed,
            scale=args.scale,
            use_subproc=not args.dummy_vec,
        )


if __name__ == "__main__":
    main()
