# Phase 5.1: State Estimation (2-State Pitch/Bias Kalman Filter + Full-Chain Wheel Odometry)

## 1. Overview & Corrections from Phase 5 Audit

Phase 5.1 resolves all findings from the Phase 5 audit:
1. **Corrected IMU Accelerometer Understanding**: `imu_acc` measures proper acceleration $\mathbf{a}_{\text{world}} - \mathbf{g}_{\text{world}}$ in `base_link` frame, which equals `[-g sin(θ), 0, g cos(θ)]` at rest (`atan2(-ax, az) = +θ`).
2. **2-State Pitch/Bias Kalman Filter**: Fuses `imu_gyro[1]` with gated `imu_acc` (`atan2(-ax, az)`) to initialize at arbitrary tilts and reject gyro bias (`0.01 rad/s`).
3. **Full-Chain Wheel Odometry**: Accounts for `base_link` pitch, `hip_R/L`, `knee_R/L`, and `wheel_joint_R/L` (all `+Y` axes) in both position $x$ and velocity $\dot{x}$.
4. **Closed-Loop LQR Validation**: Verified `LQRBalancer` driven strictly by `StateEstimator` across `0°`, `±5°`, `±10°`, `0.01 rad/s` gyro bias, and a 30-second run.

---

## 2. Mathematical Derivation

### A. 2-State Pitch / Gyro-Bias Kalman Filter
State vector $\mathbf{x}_k = [\theta_k,\; b_k]^T$ (pitch in `rad`, Y-gyro bias in `rad/s`):
- **Predict** ($\omega_{y,k} = \text{imu\_gyro}[1]$):
  $$\hat{\theta}_{k|k-1} = \hat{\theta}_{k-1|k-1} + (\omega_{y,k} - \hat{b}_{k-1|k-1})\Delta t, \quad \hat{b}_{k|k-1} = \hat{b}_{k-1|k-1}$$
- **Gated Accelerometer Update** ($\Delta a = |\|\mathbf{a}\|_2 - g|$):
  - Gated out if $\Delta a > 0.8\text{ m/s}^2$, $\|\mathbf{a}\|_2 < 1.0\text{ m/s}^2$, or $|\omega_{y,k}| > 0.8\text{ rad/s}$ (modified to `0.5` in `StateEstimator` for strict dynamic gating).
  - Otherwise $z_{\text{acc}} = \operatorname{atan2}(-a_x, a_z)$ with adaptive variance $R_{\text{acc}} = R_0\big(1 + (\Delta a / \sigma_a)^2\big)$ ($R_0 = 4.0$, $\sigma_a = 0.20\text{ m/s}^2$).

### B. Full-Chain Wheel Odometry
All sagittal joints (`hip_R/L`, `knee_R/L`, `wheel_joint_R/L`) share the `+Y` axis `(0, 1, 0)`. Thus the world wheel-pitch angle relative to start is:
$$\theta_{w,R/L} = (\theta - \theta_0) + \Delta q_{\text{hip},R/L} + \Delta q_{\text{knee},R/L} + \Delta \phi_{R/L}$$
Under no-slip ($r = 0.035\text{ m}$):
$$x = r \cdot \frac{\theta_{w,R} + \theta_{w,L}}{2}, \qquad \dot{x} = r \cdot \left(\hat{\dot{\theta}} + \frac{\dot{q}_{\text{hip},R}+\dot{q}_{\text{knee},R}+\dot{\phi}_R + \dot{q}_{\text{hip},L}+\dot{q}_{\text{knee},L}+\dot{\phi}_L}{2}\right)$$

*(Note: In MuJoCo RK4 stepping, `mj_sensorPos` and `mj_sensorVel` should be called after `mj_step` so `sensordata` reflects the current state without 1-step lag.)*

---

## 3. Measured Test Results (`test_phase5_estimator.py`)

- **Test 1 (Static init `0°, ±5°, ±10°`)**: PASS (`< 0.05°` error)
- **Test 2 (Accelerometer gating under `ax = 15 m/s²` spike)**: PASS (`acc_gated = True`)
- **Test 3 (Full-chain odometry: forward, backward, leg joints)**: PASS

### Closed-Loop LQR Driven Only by `StateEstimator`

| Case | Duration | Gyro Bias | Upright | Final GT Pitch Err (°) | Pitch Est RMSE (°) | `x` Est RMSE (m) | Max Wheel τ (Nm) | Max Leg τ (Nm) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `0°` | 5 s | `0.00` | Yes | `+0.0002` | `0.0039` | `0.00002` | `0.0203` | `0.1860` |
| `+5°` | 5 s | `0.00` | Yes | `+0.0562` | `2.8790` | `0.00243` | `0.1928` | `0.2582` |
| `-5°` | 5 s | `0.00` | Yes | `-0.0187` | `2.5847` | `0.00205` | `0.0764` | `0.1718` |
| `+10°` | 5 s | `0.00` | Yes | `+0.3640` | `6.7139` | `0.50142` | `1.0000` | `1.3442` |
| `-10°` | 5 s | `0.00` | Yes | `-0.0429` | `5.1615` | `0.00410` | `0.1539` | `0.1737` |
| `0°` | 5 s | `0.01` | Yes | `+0.0390` | `1.0489` | `0.00059` | `0.0183` | `0.1854` |
| `0°` | 30 s | `0.01` | Yes | `-0.0048` | `1.0107` | `0.00052` | `0.0183` | `0.1854` |

- **30s Gyro Bias Convergence**: Estimated `gyro_bias = 0.01032 rad/s` (true `0.01000 rad/s`).
- **Live MuJoCo Viewer (`+10°`, 3 s, `StateEstimator`-driven)**: Upright, `gt_pitch_err = +0.0443°`.
