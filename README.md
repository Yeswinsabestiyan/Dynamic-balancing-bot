# Dynamic Balancing Bot

A two-wheeled, two-legged dynamic balancing robot simulated in **MuJoCo 4.1.0**, featuring a 2-state pitch/bias Kalman filter, full-chain wheel odometry, LQR balancing, and moving-reference forward/backward locomotion.

## Robot Overview

- **Structure**: 7 links (`base_link`, `thigh_R/L`, `shin_R/L`, `wheel_R/L`), 6 actuated joints (`hip_R/L`, `knee_R/L`, `wheel_joint_R/L`), plus a 6-DOF `<freejoint>` on `base_link` (`nq = 13`, `nv = 12`, `nu = 6`).
- **Total Mass**: `0.91118 kg` (`base_link`: `0.600 kg`, 4 limb links: `0.04044 kg` each, 2 wheels: `0.07471 kg` each).
- **Actuator Limits**: `±5.0 Nm` (hips/knees), `±1.0 Nm` (wheels).
- **Wheel Radius**: `0.035 m`; **Upright Equilibrium Pitch**: `+1.9209°` (`0.03352627 rad`).

## Control & Estimation Architecture

- **State Estimation** ([state_estimator.py](dynamic_balancing_bot_description/estimators/state_estimator.py)):
  - 2-state Kalman filter fusing `imu_gyro[1]` with dynamically gated `imu_acc` (`atan2(-ax, az)`) to estimate pitch and gyro bias.
  - Full kinematic-chain wheel odometry (`base_pitch + hip + knee + wheel_joint`) for `[x, x_dot]`.
- **Inner Balancing Controller** ([lqr_balancer.py](dynamic_balancing_bot_description/controllers/lqr_balancer.py)):
  - Sensor-driven LQR (`K_mujoco_num = [-0.3162, -1.2939, -2.4573, -0.3645]`) tracking `[x_ref, x_dot_cmd, theta_eq, 0]` with viscous-damping torque feedforward `u_ff`.
  - Leg-hold PD (`kp = 10.0`, `kd = 0.1`) with static standing knee feedforward (`+0.1700 Nm`) using `hip_*` and `knee_*` joint sensors.
- **Velocity Reference Generator** ([velocity_controller.py](dynamic_balancing_bot_description/controllers/velocity_controller.py)):
  - Asymmetric acceleration/deceleration ramping (`max_accel = 0.2 m/s²`, `max_decel = 0.3 m/s²`), integrated `x_ref`, and `u_ff = (2 * b_w / r) * x_dot_cmd`.

## Dependencies & Setup

- Python 3.12+
- `mujoco >= 4.1.0`
- `numpy`, `scipy`, `matplotlib` (optional, for plots)

```powershell
pip install mujoco numpy scipy matplotlib
```

## Running Tests & MuJoCo Viewer

Run from `D:\ros2_ws\Dynamic_bot`:

```powershell
# Phase 3.1 physics validation
python dynamic_balancing_bot_description/scripts/validate_phase3_1.py

# Phase 4 LQR baseline tests
python dynamic_balancing_bot_description/tests/test_phase4_lqr.py

# Phase 5.1 state estimator tests
python dynamic_balancing_bot_description/tests/test_phase5_estimator.py

# Phase 6 architecture & sensor-driven integration tests
python dynamic_balancing_bot_description/tests/test_phase6_architecture.py
python dynamic_balancing_bot_description/tests/test_phase6_integration.py

# Phase 7 forward/backward locomotion tests
python dynamic_balancing_bot_description/tests/test_phase7_integration.py

# Live MuJoCo GUI viewer (stand -> forward -> reverse -> stop)
python dynamic_balancing_bot_description/tests/phase7_viewer_demo.py
```

## Project Roadmap

- **Phases 1–3.1 (Complete)**: Validated URDF, MJCF physics corrections (`<freejoint>`, wheel touch sites, damping, torque limits).
- **Phase 4 (Complete)**: LQR balancing controller and leg PD + standing feedforward.
- **Phase 5.1 (Complete)**: 2-state pitch/bias Kalman filter and full-chain wheel odometry.
- **Phase 6 (Complete)**: Sensor-only closed-loop `StateEstimator` + `LQRBalancer` integration.
- **Phase 7 (Complete)**: Moving-reference LQR + velocity ramping + feedforward for forward/backward locomotion, stopping, and reversal.
- **Future Phases (Not Yet Implemented)**: Leg-height / inverse-kinematics control, steering/yaw control, and hardware deployment.
