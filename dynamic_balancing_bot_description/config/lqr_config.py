"""Phase 4 LQR balancing and leg-hold controller configuration."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class LQRConfig:
    """Configuration for the Phase 4 planar LQR balancer and leg PD controller."""

    # Primary LQR gain from MuJoCo numerical linearization (Q=diag[10,1,50,5], R=100)
    k_mujoco_num: Tuple[float, float, float, float] = (-0.3162, -1.2939, -2.4573, -0.3645)

    # Documented theoretical baseline from analytical 7-link Euler-Lagrange model
    k_analytical: Tuple[float, float, float, float] = (-0.3162, -1.2905, -2.4374, -0.3645)

    # Upright equilibrium pitch (rad): atan2(-x_com_rel, z_com_rel) = +1.9209 deg
    theta_eq_rad: float = 0.03352627

    # Physical wheel radius (m) and base-to-wheel upright height (m)
    wheel_radius_m: float = 0.035
    base_to_wheel_z_m: float = 0.148206

    # Validated leg-holding PD gains (holds hip=knee=0 without exciting high-freq ringing)
    leg_kp: float = 10.0
    leg_kd: float = 0.1

    # Static standing gravity + ground-reaction feedforward (Nm) to eliminate steady-state sag
    leg_ff_hip_nm: float = 0.0
    leg_ff_knee_nm: float = 0.1700

    # Actuator torque limits (Nm) matching MJCF/URDF specs
    wheel_torque_limit_nm: float = 1.0
    leg_torque_limit_nm: float = 5.0

    # Named MuJoCo identifiers
    base_body_name: str = "base_link"
    wheel_r_body_name: str = "wheel_R"
    wheel_l_body_name: str = "wheel_L"

    hip_r_joint_name: str = "hip_R"
    knee_r_joint_name: str = "knee_R"
    hip_l_joint_name: str = "hip_L"
    knee_l_joint_name: str = "knee_L"

    wheel_r_actuator_name: str = "wheel_R_torque"
    wheel_l_actuator_name: str = "wheel_L_torque"
    hip_r_actuator_name: str = "hip_R_torque"
    knee_r_actuator_name: str = "knee_R_torque"
    hip_l_actuator_name: str = "hip_L_torque"
    knee_l_actuator_name: str = "knee_L_torque"
