"""Configuration dataclasses for Phase 8 RL environment and PPO training."""

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DESC_ROOT = PROJECT_ROOT / "dynamic_balancing_bot_description"
DEFAULT_MODEL_PATH = DESC_ROOT / "mjcf" / "dynamic_balancing_bot.xml"
RL_ROOT = PROJECT_ROOT / "rl"


@dataclass(frozen=True)
class RewardConfig:
    """Weights and scales for the zero-velocity balancing reward.

    Designed so upright states always yield positive step reward (preventing
    early-termination reward hacking) while strongly preferring small pitch,
    low velocity, and smooth wheel torques.
    """

    alive_bonus: float = 0.5
    w_upright: float = 1.5
    w_pitch_rate: float = 0.05
    w_vel: float = 0.15
    w_pos: float = 0.05
    w_torque: float = 0.02
    w_smooth: float = 0.02
    fall_penalty: float = -10.0

    # Normalization scales for reward shaping
    pitch_scale_rad: float = 0.20       # ~11.5 deg Gaussian width
    pitch_rate_scale_rps: float = 5.0
    vel_scale_mps: float = 1.0
    pos_scale_m: float = 1.0


@dataclass(frozen=True)
class RLConfig:
    """Environment configuration for wheel-only PPO balancing."""

    model_path: Path = DEFAULT_MODEL_PATH
    frame_skip: int = 10                # 10 * 0.001s = 0.01s -> 100 Hz policy
    episode_duration_s: float = 10.0    # 1000 RL steps per episode
    init_pitch_range_deg: float = 5.0   # Randomize initial tilt in [-5, +5] deg
    max_pitch_err_deg: float = 45.0     # Fall termination threshold
    min_base_z_m: float = 0.08          # Catastrophic collapse threshold

    # Physical / validated Phase 4-6 parameters (preserved)
    theta_eq_rad: float = 0.03352627
    wheel_radius_m: float = 0.035
    base_to_wheel_z_m: float = 0.148206
    wheel_torque_limit_nm: float = 1.0
    leg_torque_limit_nm: float = 5.0
    leg_kp: float = 10.0
    leg_kd: float = 0.1
    leg_ff_hip_nm: float = 0.0
    leg_ff_knee_nm: float = 0.1700

    reward: RewardConfig = field(default_factory=RewardConfig)


@dataclass(frozen=True)
class PPOConfig:
    """PPO training hyperparameters."""

    seed: int = 42
    n_envs: int = 8
    total_timesteps: int = 250_000
    learning_rate: float = 3e-4
    n_steps: int = 1024
    batch_size: int = 256
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    log_std_init: float = -1.0          # Initial action std ~0.37 Nm (avoids bang-bang flips)
    checkpoint_freq: int = 25_000
    eval_freq: int = 10_000
    n_eval_episodes: int = 5


@dataclass(frozen=True)
class LocomotionRewardConfig:
    """Weights and scales for Phase 9 velocity-tracking locomotion reward."""

    alive_bonus: float = 1.0
    w_upright: float = 0.5
    w_vel_coarse: float = 2.0
    w_vel_fine: float = 1.0
    w_vel_l1: float = 1.5
    w_pitch_rate: float = 0.05
    w_torque: float = 0.02
    w_smooth: float = 0.03
    w_sym: float = 0.30
    w_yaw_rate: float = 0.30
    fall_penalty: float = -20.0

    pitch_scale_rad: float = 0.25
    pitch_rate_scale_rps: float = 5.0
    yaw_rate_scale_rps: float = 1.5
    vel_coarse_scale_mps: float = 0.15
    vel_fine_scale_mps: float = 0.05


@dataclass(frozen=True)
class LocomotionRLConfig(RLConfig):
    """Environment configuration for Phase 9 wheel-only PPO locomotion."""

    episode_duration_s: float = 10.0
    init_pitch_range_deg: float = 4.0
    max_vel_cmd_mps: float = 0.30
    max_accel_mps2: float = 0.30
    max_decel_mps2: float = 0.40
    # Command mode: "zero" (Stage A), "constant" (Stage B/C), "random_steps" (Stage D)
    command_mode: str = "random_steps"
    cmd_change_interval_s: float = 2.5
    zero_cmd_prob: float = 0.25

    loco_reward: LocomotionRewardConfig = field(default_factory=LocomotionRewardConfig)


@dataclass(frozen=True)
class LocomotionPPOConfig(PPOConfig):
    """PPO hyperparameters and curriculum budget for Phase 9 locomotion."""

    n_steps: int = 1024
    batch_size: int = 256
    n_epochs: int = 10
    learning_rate: float = 3e-4
    ent_coef: float = 0.005
    log_std_init: float = -0.7
    stage_a_steps: int = 60_000
    stage_b_steps: int = 100_000
    stage_c_steps: int = 140_000
    stage_d_steps: int = 300_000
    checkpoint_freq: int = 50_000
    eval_freq: int = 25_000
