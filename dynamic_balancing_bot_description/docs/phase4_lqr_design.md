# Phase 4: LQR Balancing Controller Design & Validation

## 1. Architecture & File Separation

- **Configuration**: [`config/lqr_config.py`](../config/lqr_config.py) (`LQRConfig` dataclass)
- **Controller**: [`controllers/lqr_balancer.py`](../controllers/lqr_balancer.py) (`LQRBalancer` using named MuJoCo ID/address lookups)
- **Automated Tests**: [`tests/test_phase4_lqr.py`](../tests/test_phase4_lqr.py)
- **Viewer & Screenshots**: [`scripts/run_phase4_viewer.py`](../scripts/run_phase4_viewer.py)

---

## 2. Control Law & Gains

- **State vector**: $\mathbf{s} = [x,\; \dot{x},\; \theta - \theta_{\text{eq}},\; \dot{\theta}]^T$, with $\theta_{\text{eq}} = +0.03352627\text{ rad}\ (+1.9209^\circ)$.
- **Primary LQR Gain (`K_mujoco_num`)** ($Q = \operatorname{diag}(10, 1, 50, 5)$, $R = 100$):
  $$K_{\text{total}} = \begin{bmatrix}-0.3162 & -1.2939 & -2.4573 & -0.3645\end{bmatrix}, \quad \tau_{\text{wheel}, R/L} = \operatorname{clip}\!\left(\frac{-K_{\text{total}}\mathbf{s}}{2},\; -1.0,\; +1.0\right)\text{ N}\cdot\text{m}$$
- **Documented Theoretical Baseline (`K_analytical`)**:
  $$K_{\text{analytical}} = \begin{bmatrix}-0.3162 & -1.2905 & -2.4374 & -0.3645\end{bmatrix}$$

---

## 3. Equilibrium Compensation (Leg PD + Standing Feedforward)

- **Root Cause of Prior `0.5329°` / `-0.072 m` Drift**: Under pure PD (`kp = 10.0`, `kd = 0.1`), the `0.05 m` horizontal offset between the knee joint and wheel axle causes the ground reaction force (`Fz ≈ 4.47 N` per wheel) to sag the knee by `-1.22°`, shifting the robot's COM and equilibrium pitch by `+0.53°` and requiring `x = -0.072 m` at steady state.
- **Resolution (Before Integral Action)**: Added static standing gravity + ground-reaction feedforward (`leg_ff_hip_nm = 0.0`, `leg_ff_knee_nm = +0.1700 Nm`) to the leg PD hold:
  $$\tau_{\text{leg}} = \operatorname{clip}\!\left(-k_p q_{\text{leg}} - k_d \dot{q}_{\text{leg}} + \tau_{\text{ff}},\; -5.0,\; +5.0\right)\text{ N}\cdot\text{m}$$
  This eliminates steady-state leg sag and reduces pitch/position drift to `0.0002°` and `0.0000 m` without integral action.

---

## 4. Measured Test Results (`test_phase4_lqr.py`)

| Case | Duration | Max `|err|` (°) | Final `err` (°) | Settling (`±0.5°`) | Max `|x|` (m) | Final `x` (m) | Max Wheel τ (Nm) | Max Leg τ (Nm) | Saturation | Upright |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `0°` | 5.0 s | `0.0362` | `+0.0002` | `0.000 s` | `0.0002` | `0.0000` | `0.0212` | `0.1866` | None | Yes |
| `+5°` | 5.0 s | `5.0000` | `+0.0104` | `0.800 s` | `0.0410` | `+0.0045` | `0.1685` | `0.2766` | None | Yes |
| `-5°` | 5.0 s | `5.0000` | `-0.0102` | `0.804 s` | `0.0414` | `-0.0046` | `0.1447` | `0.2018` | None | Yes |
| `+10°` | 5.0 s | `10.0000` | `+0.0284` | `1.123 s` | `0.1085` | `+0.0124` | `0.4655` | `0.4670` | None | Yes |
| `-10°` | 5.0 s | `10.0007` | `-0.0208` | `0.994 s` | `0.0838` | `-0.0093` | `0.2912` | `0.1898` | None | Yes |
| `0°` | 30.0 s | `0.0362` | `+0.0002` | `0.000 s` | `0.0002` | `0.0000` | `0.0212` | `0.1866` | None | Yes |
