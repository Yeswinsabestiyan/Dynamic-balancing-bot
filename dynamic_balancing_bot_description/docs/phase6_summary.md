# Phase 6: Closed-Loop State Estimator + LQR Integration Summary

## 1. Architecture & Ground-Truth Isolation

The operational closed-loop control path is strictly sensor-driven:
$$\text{MuJoCo Sensors} \xrightarrow{\texttt{kinematics/comPos/comVel/sensorPos/sensorVel}} \texttt{StateEstimator.update()} \xrightarrow{\texttt{EstimatedState}} \texttt{LQRBalancer.apply\_control\_from\_estimate()} \rightarrow \texttt{data.ctrl}$$

- **Wheel LQR**: `apply_control_from_estimate()` uses `[est.x_m, est.x_dot_mps, est.pitch_err_rad, est.pitch_rate_rps]` with `K_mujoco_num = [-0.3162, -1.2939, -2.4573, -0.3645]` (`±1.0 Nm` clip).
- **Leg PD + Feedforward**: `apply_control_from_estimate()` reads `hip_R_pos`, `hip_R_vel`, `knee_R_pos`, `knee_R_vel`, `hip_L_pos`, `hip_L_vel`, `knee_L_pos`, `knee_L_vel` exclusively via `data.sensordata` (named `mj_name2id` sensor lookups in `leg_sensor_channels`), with `kp = 10.0`, `kd = 0.1`, `ff_knee = +0.1700 Nm` (`±5.0 Nm` clip). Zero `data.qpos`, `data.qvel`, `data.xpos`, or `data.xvel` reads occur in `apply_control_from_estimate()`.
- **Phase 4 Baseline Preserved**: `LQRBalancer.apply_control()` remains unchanged for ground-truth baseline comparison.

---

## 2. Measured Test Results

### A. Architecture & Regression (`test_phase6_architecture.py`) — **VERDICT: PASS**
- Verified `apply_control_from_estimate` contains zero `qpos`/`qvel`/`xpos`/`xvel`/`extract_state` references and reads `data.sensordata`.
- Runtime anti-leakage check: corrupting `data.qpos`, `data.qvel`, and `data.xpos` while holding `data.sensordata` fixed produces identical `data.ctrl` outputs.

### B. Full Integration (`test_phase6_integration.py`) — **VERDICT: PASS**
- **Initial Tilt Recovery (`0°, ±5°, ±10°`, 5 s, 5-call sensor refresh)**:
  - `+0.0°`: `upright = True`, `final_gt_err = 0.000°`, `pitch_RMSE = 0.004°`, `x_RMSE = 0.00002 m`
  - `+5.0°`: `upright = True`, `final_gt_err = +0.056°`, `pitch_RMSE = 2.878°`, `x_RMSE = 0.00243 m`
  - `-5.0°`: `upright = True`, `final_gt_err = -0.019°`, `pitch_RMSE = 2.585°`, `x_RMSE = 0.00205 m`
  - `+10.0°` (static-supported): `upright = True`, `final_gt_err = +0.113°`, `pitch_RMSE = 0.416°`, `x_RMSE = 1.58937 m`
  - `-10.0°` (static-supported): `upright = True`, `final_gt_err = -0.022°`, `pitch_RMSE = 0.207°`, `x_RMSE = 0.00035 m`
- **`+10°` Startup Comparison (`test_plus10deg_startup_phases`)**:
  - **Free-fall spawn (`|acc0| = 0.48 m/s²`)**: Tilt is unobservable at `t = 0` (`est` initializes at `θ_eq`); with 0-step fresh `imu_gyro`, the robot tips (`upright = False`, `final_gt_err = +74.399°`).
  - **Static-supported release (`|acc0| = 9.81 m/s²`)**: `StateEstimator` initializes at `+10.0°`, recovers upright (`final_gt_err = +0.113°`), with early saturation `820/2000` steps and `0/3000` late saturation.
- **Gyro Bias Rejection (`0.01 rad/s`)**: `5 s`: `final_gt_err = +0.039°`; `30 s`: `final_gt_err = -0.005°`, `bias_est = 0.01032 rad/s`.
- **30s Equilibrium**: `upright = True`, `final_gt_err = +0.0002°`, `pitch_RMSE = 0.0017°`, `x_RMSE = 0.000020 m`, `xd_RMSE = 0.000040 m/s`.
- **Disturbance Recovery**: `0.3 Nm @ 2s` → `max_gt_err = 0.256°`, `final = -0.001°`; `0.5 Nm @ 2s` → `max_gt_err = 0.522°`, `final = -0.003°`.
- **Actuator Saturation**: `wheel_sat = True` (`max_wheel_tau = 1.000 Nm` during `+10°` transient), `leg_sat = False` (`max_leg_tau = 1.170 Nm < 5.0 Nm`).
- **60s Stability**: `upright = True`, `final_gt_err = +0.0002°`, no `NaN`/`Inf`.
- **Phase 4 & Phase 5.1 Suites**: Both `test_phase4_lqr.py` and `test_phase5_estimator.py` pass (`VERDICT: PASS`).

---

## 3. Remaining Limitations

1. **MuJoCo RK4 Sensor Refresh**: Callers must invoke `mj_kinematics`, `mj_comPos`, `mj_comVel`, `mj_sensorPos`, and `mj_sensorVel` before `est.update(data)` so both joint sensors and site-based sensors (`imu_gyro`) reflect the post-`mj_step` state without a 1-step lag.
2. **Free-Fall Startup Envelope**: When spawned in pre-contact free fall (`|imu_acc| < 1.0 m/s²`), `StateEstimator` cannot observe initial tilt from gravity and falls back to `θ_eq`; at `+10°` free fall with 0-step fresh sensors, this exceeds the observable startup envelope (`upright = False`). Static-supported startup at `+10°` (`|imu_acc| ≈ 9.81 m/s²`) recovers cleanly (`+0.113°`).
