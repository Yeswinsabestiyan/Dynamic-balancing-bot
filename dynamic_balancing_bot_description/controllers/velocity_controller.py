"""Phase 7: Velocity Reference Generator & Feedforward Controller for Locomotion.

Architecture:
- Generates a smooth, rate-limited velocity reference x_dot_cmd(t) using max_accel/max_decel
- Integrates a consistent moving position reference x_ref(t) = integral(x_dot_cmd dt)
- Computes exact viscous-damping torque feedforward u_ff = (2 * b_w / r) * x_dot_cmd
- Supplies (x_ref, x_dot_cmd, theta_eq, u_ff) to the inner LQRBalancer so LQR tracks
  the moving reference without fighting locomotion or stacking a conflicting outer PI loop.
"""

from dataclasses import dataclass
import numpy as np
from estimators.state_estimator import EstimatedState


@dataclass
class VelocityControllerConfig:
    """Configuration for velocity command ramping and physical feedforward."""

    # Velocity command rate limiting (m/s^2)
    max_accel: float = 0.2
    max_decel: float = 0.3

    # Zero-velocity hold threshold (m/s)
    zero_vel_threshold: float = 0.005

    # Physical feedforward parameters (from MJCF: wheel damping=0.01, radius=0.035)
    wheel_damping_nms_per_rad: float = 0.01
    wheel_radius_m: float = 0.035


@dataclass
class VelocityTelemetry:
    """Per-step velocity reference telemetry."""

    x_ref_m: float
    x_dot_cmd_mps: float
    x_dot_est_mps: float
    vel_err_mps: float
    u_ff_nm: float
    pitch_ref_offset_rad: float
    pitch_ref_rad: float
    pitch_err_rad: float


class VelocityController:
    """Rate-limited moving-reference generator with viscous-damping feedforward."""

    def __init__(
        self,
        config: VelocityControllerConfig | None = None,
        theta_eq_rad: float = 0.03352627,
    ) -> None:
        self.cfg = config or VelocityControllerConfig()
        self.theta_eq = float(theta_eq_rad)
        self.k_tau_ff = 2.0 * self.cfg.wheel_damping_nms_per_rad / self.cfg.wheel_radius_m

        self._x_ref = 0.0
        self._x_dot_cmd = 0.0
        self._x_dot_cmd_target = 0.0
        self._zero_vel_mode = True

    def set_velocity_command(self, x_dot_cmd_mps: float) -> None:
        """Set target forward velocity (m/s). Positive = forward, negative = backward."""
        self._x_dot_cmd_target = float(x_dot_cmd_mps)
        self._zero_vel_mode = abs(self._x_dot_cmd_target) < self.cfg.zero_vel_threshold

    def get_velocity_command(self) -> float:
        """Get current rate-limited velocity command (m/s)."""
        return self._x_dot_cmd

    def get_velocity_target(self) -> float:
        """Get target velocity command (m/s)."""
        return self._x_dot_cmd_target

    def get_position_reference(self) -> float:
        """Get integrated moving position reference (m)."""
        return self._x_ref

    def is_zero_velocity_mode(self) -> bool:
        """Return True if target command is within zero-velocity hold threshold."""
        return self._zero_vel_mode

    def reset(self, x_init_m: float = 0.0) -> None:
        """Reset velocity command, target, and integrated position reference."""
        self._x_ref = float(x_init_m)
        self._x_dot_cmd = 0.0
        self._x_dot_cmd_target = 0.0
        self._zero_vel_mode = True

    def update(self, est_state: EstimatedState, dt: float) -> tuple[float, VelocityTelemetry]:
        """Ramp velocity command, integrate x_ref, and compute feedforward torque."""
        target = 0.0 if self._zero_vel_mode else self._x_dot_cmd_target
        dv = target - self._x_dot_cmd

        # Use max_accel when increasing magnitude in the same direction; max_decel otherwise
        if abs(target) > abs(self._x_dot_cmd) and (target * self._x_dot_cmd >= 0.0):
            rate_limit = self.cfg.max_accel
        else:
            rate_limit = self.cfg.max_decel

        max_step = rate_limit * dt
        self._x_dot_cmd += float(np.clip(dv, -max_step, max_step))

        # Snap to exact 0 when target is 0 and within one step
        if target == 0.0 and abs(self._x_dot_cmd) < 1e-6:
            self._x_dot_cmd = 0.0

        self._x_ref += self._x_dot_cmd * dt
        u_ff = self.k_tau_ff * self._x_dot_cmd

        pitch_ref = self.theta_eq
        vel_err = self._x_dot_cmd - est_state.x_dot_mps
        pitch_err = est_state.pitch_rad - pitch_ref

        telemetry = VelocityTelemetry(
            x_ref_m=self._x_ref,
            x_dot_cmd_mps=self._x_dot_cmd,
            x_dot_est_mps=est_state.x_dot_mps,
            vel_err_mps=vel_err,
            u_ff_nm=u_ff,
            pitch_ref_offset_rad=0.0,
            pitch_ref_rad=pitch_ref,
            pitch_err_rad=pitch_err,
        )
        return pitch_ref, telemetry
