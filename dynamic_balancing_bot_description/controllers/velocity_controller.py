"""Phase 7: Outer Velocity Controller for Forward/Backward Locomotion.

Cascaded control architecture:
- Outer loop: PI velocity controller -> generates pitch reference (theta_ref)
- Inner loop: LQR balancer -> tracks pitch reference using estimated state

The LQR state is [x, x_dot, pitch - theta_eq, pitch_rate].
To track a velocity command, the outer loop computes a pitch offset from theta_eq.
"""

from dataclasses import dataclass
import numpy as np
from estimators.state_estimator import EstimatedState


@dataclass
class VelocityControllerConfig:
    """Configuration for the velocity PI controller."""
    # Velocity loop gains
    kp_vel: float = 0.3       # Proportional gain on velocity error (m/s -> rad)
    ki_vel: float = 0.05      # Integral gain on velocity error
    # Pitch reference limits (rad)
    max_pitch_ref_offset: float = 0.26  # ~15 deg max lean from equilibrium
    # Anti-windup
    integral_limit: float = 0.3         # Max integral contribution (rad)
    # Zero-velocity hold threshold (m/s)
    zero_vel_threshold: float = 0.005   # Below this, hold pitch at theta_eq
    # Velocity command rate limiting (m/s^2)
    max_accel: float = 0.2     # Max acceleration of velocity command
    max_decel: float = 0.3     # Max deceleration of velocity command


@dataclass
class VelocityTelemetry:
    """Per-step velocity controller telemetry."""
    x_dot_cmd_mps: float     # Commanded velocity
    x_dot_est_mps: float     # Estimated velocity
    vel_err_mps: float       # Velocity error
    pitch_ref_offset_rad: float  # Pitch reference offset from theta_eq
    pitch_ref_rad: float     # Total pitch reference (theta_eq + offset)
    integral_term_rad: float # Integral term value
    integral_saturated: bool # Whether integral was limited
    pitch_err_rad: float     # Current pitch error (pitch - pitch_ref)


class VelocityController:
    """PI velocity controller generating pitch reference for LQR inner loop."""

    def __init__(
        self,
        config: VelocityControllerConfig | None = None,
        theta_eq_rad: float = 0.03352627,
    ) -> None:
        self.cfg = config or VelocityControllerConfig()
        self.theta_eq = theta_eq_rad

        # Integral state
        self._integral = 0.0
        self._prev_vel_err = 0.0

        # Current commanded velocity (rate-limited)
        self._x_dot_cmd = 0.0
        # Target velocity command (set by user)
        self._x_dot_cmd_target = 0.0

        # Whether we're in zero-velocity hold mode
        self._zero_vel_mode = True

    def set_velocity_command(self, x_dot_cmd_mps: float) -> None:
        """Set the target forward velocity (m/s). Positive = forward, negative = backward.
        The actual command will be rate-limited towards this target."""
        self._x_dot_cmd_target = float(x_dot_cmd_mps)
        self._zero_vel_mode = abs(x_dot_cmd_mps) < self.cfg.zero_vel_threshold

    def get_velocity_command(self) -> float:
        """Get current (rate-limited) velocity command."""
        return self._x_dot_cmd

    def get_velocity_target(self) -> float:
        """Get target velocity command."""
        return self._x_dot_cmd_target

    def is_zero_velocity_mode(self) -> bool:
        """Check if in zero-velocity hold mode."""
        return self._zero_vel_mode

    def reset(self) -> None:
        """Reset integral term and state."""
        self._integral = 0.0
        self._prev_vel_err = 0.0
        self._zero_vel_mode = True
        self._x_dot_cmd = 0.0
        self._x_dot_cmd_target = 0.0

    def update(self, est_state: EstimatedState, dt: float) -> tuple[float, VelocityTelemetry]:
        """Compute pitch reference from velocity error.

        Args:
            est_state: EstimatedState from StateEstimator (uses x_dot_mps)
            dt: Time step (s)

        Returns:
            (pitch_ref_rad, telemetry) where pitch_ref_rad is the absolute pitch
            reference for the LQR inner loop (theta_eq + offset).
        """
        x_dot_est = est_state.x_dot_mps
        vel_err = self._x_dot_cmd - x_dot_est

        # In zero-velocity mode, hold pitch at theta_eq (no integral action)
        if self._zero_vel_mode:
            pitch_ref_offset = 0.0
            self._integral = 0.0  # Reset integral in hold mode
        else:
            # PI control on velocity error
            # Proportional term
            p_term = self.cfg.kp_vel * vel_err

            # Integral term with anti-windup
            self._integral += self.cfg.ki_vel * vel_err * dt

            # Clamp integral
            integral_saturated = False
            if self._integral > self.cfg.integral_limit:
                self._integral = self.cfg.integral_limit
                integral_saturated = True
            elif self._integral < -self.cfg.integral_limit:
                self._integral = -self.cfg.integral_limit
                integral_saturated = True

            pitch_ref_offset = p_term + self._integral

            # Clamp pitch reference offset
            pitch_ref_offset = float(np.clip(
                pitch_ref_offset,
                -self.cfg.max_pitch_ref_offset,
                self.cfg.max_pitch_ref_offset
            ))

        pitch_ref = self.theta_eq + pitch_ref_offset
        pitch_err = est_state.pitch_rad - pitch_ref

        telemetry = VelocityTelemetry(
            x_dot_cmd_mps=self._x_dot_cmd,
            x_dot_est_mps=x_dot_est,
            vel_err_mps=vel_err,
            pitch_ref_offset_rad=pitch_ref_offset,
            pitch_ref_rad=pitch_ref,
            integral_term_rad=self._integral,
            integral_saturated=integral_saturated if not self._zero_vel_mode else False,
            pitch_err_rad=pitch_err,
        )

        self._prev_vel_err = vel_err
        return pitch_ref, telemetry