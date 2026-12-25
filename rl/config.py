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
    crouch_q_range: float = 0.0         # >0 samples hip in [0, range], knee=-2*hip for Phase 11.1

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


@dataclass(frozen=True)
class NavRewardConfig:
    """Reward weights for Phase 10 high-level PPO obstacle-avoidance navigation."""

    goal_bonus: float = 60.0
    w_progress: float = 20.0
    w_clearance: float = 0.60
    clearance_thresh_m: float = 0.45
    w_smooth: float = 0.04
    w_time: float = 0.03
    w_stuck: float = 0.15
    collision_penalty: float = -25.0
    fall_penalty: float = -30.0


@dataclass(frozen=True)
class NavRLConfig(RLConfig):
    """Environment configuration for Phase 10 HRL autonomous navigation."""

    model_path: Path = DESC_ROOT / "mjcf" / "obstacle_course.xml"
    low_level_model_path: Path = RL_ROOT / "policies" / "locomotion" / "best_model" / "best_model.zip"
    frame_skip: int = 10            # Low-level Phase 9 runs at 100 Hz
    high_level_skip: int = 10       # High-level nav runs at 10 Hz (0.10 s/step)
    episode_duration_s: float = 20.0
    init_pitch_range_deg: float = 2.0

    max_vel_cmd_mps: float = 0.30
    min_vel_cmd_mps: float = -0.05
    max_accel_mps2: float = 0.30
    max_decel_mps2: float = 0.40
    max_yaw_rate_rps: float = 1.20
    yaw_rate_kp: float = 0.10
    max_steer_tau_nm: float = 0.15

    ray_angles_deg: tuple[float, ...] = (-90.0, -60.0, -30.0, -15.0, 0.0, 15.0, 30.0, 60.0, 90.0)
    ray_max_range_m: float = 3.0
    ray_height_m: float = 0.20
    goal_tolerance_m: float = 0.28
    layout_mode: str = "mixed"      # "open", "single", "multi", "narrow", "random", "easy", "mixed"

    nav_reward: NavRewardConfig = field(default_factory=NavRewardConfig)


@dataclass(frozen=True)
class NavPPOConfig(PPOConfig):
    """PPO hyperparameters for Phase 10 high-level navigation."""

    n_steps: int = 512
    batch_size: int = 128
    n_epochs: int = 10
    learning_rate: float = 3e-4
    ent_coef: float = 0.01
    log_std_init: float = -0.5
    stage1_steps: int = 20_000
    stage2_steps: int = 60_000
    checkpoint_freq: int = 10_000
    eval_freq: int = 5_000


@dataclass(frozen=True)
class LegRewardConfig:
    """Reward weights for Phase 11 learned 4-DOF leg height & posture control."""

    alive_bonus: float = 0.2
    w_upright: float = 0.8
    w_height_coarse: float = 2.0
    w_height_fine: float = 1.5
    w_height_l1: float = 25.0
    w_leg_sym: float = 0.50
    w_wheel_align: float = 1.20
    w_vel_track: float = 2.0
    w_torque: float = 0.04
    w_smooth: float = 0.10
    w_joint_vel: float = 0.05
    bar_clear_bonus: float = 30.0
    fall_penalty: float = -25.0

    pitch_scale_rad: float = 0.20
    height_coarse_scale_m: float = 0.020
    height_fine_scale_m: float = 0.006


@dataclass(frozen=True)
class LegRLConfig(RLConfig):
    """Environment configuration for Phase 11 learned leg control."""

    model_path: Path = DESC_ROOT / "mjcf" / "obstacle_course.xml"
    low_level_wheel_model_path: Path = RL_ROOT / "policies" / "locomotion_v2" / "best_model" / "best_model.zip"
    frame_skip: int = 10                # 100 Hz control for both legs and wheels
    episode_duration_s: float = 10.0    # 1000 steps per episode
    init_pitch_range_deg: float = 2.5

    max_learned_leg_tau_nm: float = 0.75 # Smooth learned torque within +-5 Nm limits
    stand_height_m: float = 0.1832
    crouch_height_m: float = 0.135
    min_target_height_m: float = 0.130
    max_target_height_m: float = 0.185

    # Task mode: "height", "disturbance", "low_bar"
    task_mode: str = "height"
    height_change_interval_s: float = 2.5
    forward_vel_mps: float = 0.0
    max_accel_mps2: float = 0.30
    push_prob: float = 0.0

    leg_reward: LegRewardConfig = field(default_factory=LegRewardConfig)


@dataclass(frozen=True)
class LegPPOConfig(PPOConfig):
    """PPO hyperparameters for Phase 11 learned leg control."""

    n_steps: int = 1024
    batch_size: int = 256
    n_epochs: int = 10
    learning_rate: float = 3e-4
    ent_coef: float = 0.003
    log_std_init: float = -1.2
    stage1_steps: int = 100_000
    stage2_steps: int = 120_000
    stage3_steps: int = 120_000
    checkpoint_freq: int = 40_000
    eval_freq: int = 20_000
