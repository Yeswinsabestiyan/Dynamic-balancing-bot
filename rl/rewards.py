"""Reward function for zero-velocity PPO balancing."""

import sys
import numpy as np

from rl.config import DESC_ROOT, LocomotionRewardConfig, RewardConfig

if str(DESC_ROOT) not in sys.path:
    sys.path.insert(0, str(DESC_ROOT))

from estimators.state_estimator import EstimatedState


def compute_reward(
    est: EstimatedState,
    action: np.ndarray,
    prev_action: np.ndarray,
    fell: bool,
    cfg: RewardConfig,
) -> tuple[float, dict[str, float]]:
    """Compute scalar step reward and per-term breakdown.

    Terms:
    - alive_bonus: constant positive reward per step when upright
    - upright_rew: Gaussian upright reward exp(-(pitch_err / scale)^2)
    - pitch_rate_pen: quadratic penalty on pitch angular velocity
    - vel_pen: quadratic penalty on forward velocity (zero-velocity target)
    - pos_pen: quadratic penalty on forward displacement drift
    - torque_pen: quadratic penalty on normalized wheel action magnitude
    - smooth_pen: quadratic penalty on action step change
    - fall_term: negative terminal penalty when robot falls
    """
    upright_rew = cfg.w_upright * float(np.exp(-((est.pitch_err_rad / cfg.pitch_scale_rad) ** 2)))
    pitch_rate_pen = -cfg.w_pitch_rate * float(np.clip((est.pitch_rate_rps / cfg.pitch_rate_scale_rps) ** 2, 0.0, 2.0))
    vel_pen = -cfg.w_vel * float(np.clip((est.x_dot_mps / cfg.vel_scale_mps) ** 2, 0.0, 2.0))
    pos_pen = -cfg.w_pos * float(np.clip((est.x_m / cfg.pos_scale_m) ** 2, 0.0, 2.0))
    torque_pen = -cfg.w_torque * float(np.mean(np.square(action)))
    smooth_pen = -cfg.w_smooth * float(np.mean(np.square(action - prev_action)))

    if fell:
        alive = 0.0
        upright = 0.0
        fall_term = cfg.fall_penalty
    else:
        alive = cfg.alive_bonus
        upright = upright_rew
        fall_term = 0.0

    total = alive + upright + pitch_rate_pen + vel_pen + pos_pen + torque_pen + smooth_pen + fall_term

    terms = {
        "r_alive": alive,
        "r_upright": upright,
        "r_pitch_rate": pitch_rate_pen,
        "r_vel": vel_pen,
        "r_pos": pos_pen,
        "r_torque": torque_pen,
        "r_smooth": smooth_pen,
        "r_fall": fall_term,
    }
    return float(total), terms


def compute_locomotion_reward(
    est: EstimatedState,
    target_vel_mps: float,
    yaw_rate_rps: float,
    action: np.ndarray,
    prev_action: np.ndarray,
    fell: bool,
    cfg: LocomotionRewardConfig,
) -> tuple[float, dict[str, float]]:
    """Compute scalar step reward for Phase 9 velocity-tracking locomotion."""
    upright_rew = cfg.w_upright * float(np.exp(-((est.pitch_err_rad / cfg.pitch_scale_rad) ** 2)))
    vel_err = est.x_dot_mps - float(target_vel_mps)
    vel_coarse = cfg.w_vel_coarse * float(np.exp(-((vel_err / cfg.vel_coarse_scale_mps) ** 2)))
    vel_fine = cfg.w_vel_fine * float(np.exp(-((vel_err / cfg.vel_fine_scale_mps) ** 2)))
    vel_track_rew = vel_coarse + vel_fine
    vel_l1_pen = -cfg.w_vel_l1 * float(np.clip(abs(vel_err), 0.0, 2.0))

    pitch_rate_pen = -cfg.w_pitch_rate * float(
        np.clip((est.pitch_rate_rps / cfg.pitch_rate_scale_rps) ** 2, 0.0, 2.0)
    )
    yaw_rate_pen = -cfg.w_yaw_rate * float(
        np.clip((yaw_rate_rps / cfg.yaw_rate_scale_rps) ** 2, 0.0, 2.0)
    )
    torque_pen = -cfg.w_torque * float(np.mean(np.square(action)))
    smooth_pen = -cfg.w_smooth * float(np.mean(np.square(action - prev_action)))
    sym_pen = -cfg.w_sym * float(abs(action[0] - action[1]))

    if fell:
        alive = 0.0
        upright = 0.0
        vel_track = 0.0
        vel_l1 = 0.0
        fall_term = cfg.fall_penalty
    else:
        alive = cfg.alive_bonus
        upright = upright_rew
        vel_track = vel_track_rew
        vel_l1 = vel_l1_pen
        fall_term = 0.0

    total = (
        alive
        + upright
        + vel_track
        + vel_l1
        + pitch_rate_pen
        + yaw_rate_pen
        + torque_pen
        + smooth_pen
        + sym_pen
        + fall_term
    )

    terms = {
        "r_alive": alive,
        "r_upright": upright,
        "r_vel_track": vel_track,
        "r_vel_l1": vel_l1,
        "r_pitch_rate": pitch_rate_pen,
        "r_yaw_rate": yaw_rate_pen,
        "r_torque": torque_pen,
        "r_smooth": smooth_pen,
        "r_sym": sym_pen,
        "r_fall": fall_term,
    }
    return float(total), terms
