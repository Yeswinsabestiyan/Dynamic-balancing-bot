# Phase 8: Reinforcement Learning (`rl/`) — Wheel-Only PPO Balancing

This module provides a Gymnasium reinforcement learning environment around the existing MuJoCo Dynamic Balancing Bot and trains its first **wheel-only PPO balancing policy**.

> **Hybrid Experiment Note**: In this first RL experiment, PPO controls only the **two wheel torques** (`±1.0 Nm`), while the **four leg joints** (`hip_R/L`, `knee_R/L`) are held at `0 rad` by the validated sensor-driven PD + standing feedforward controller (`kp = 10.0`, `kd = 0.1`, `ff_knee = +0.1700 Nm`). This isolates balancing before extending to 6-action full-body control.

## Why PPO?

Proximal Policy Optimization (PPO) handles continuous action spaces (`Box(-1, 1, (2,))`) stably via clipped policy updates, supports parallel MuJoCo rollouts (`SubprocVecEnv`), and requires minimal hyperparameter tuning compared to off-policy methods on short-horizon unstable balancing tasks.

## Environment Design (`rl/environment.py`)

- **Physics**: Existing `dynamic_balancing_bot.xml` (`dt = 0.001 s`), `frame_skip = 10` → **100 Hz** policy control frequency (configurable in `RLConfig`).
- **Sensor Refresh**: Every physics sub-step executes `mj_kinematics` → `mj_comPos` → `mj_comVel` → `mj_sensorPos` → `mj_sensorVel` before `StateEstimator.update()` and leg PD.
- **Action Space**: `Box(low=-1.0, high=1.0, shape=(2,), dtype=float32)` mapped to `±1.0 Nm` on `wheel_R_torque` and `wheel_L_torque`.
- **Observation Space (14D, sensor-only, normalized & clipped to `[-5, 5]`)**:
  1. `pitch_err_rad / 0.7854` (`±45°`)
  2. `pitch_rate_rps / 10.0`
  3. `x_dot_mps / 2.0`
  4. `x_m / 2.0`
  5–12. `hip_R/L_pos (/0.9)`, `hip_R/L_vel (/10.0)`, `knee_R/L_pos (/0.9)`, `knee_R/L_vel (/10.0)`
  13–14. `wheel_R/L_vel (/60.0)`
- **Reward Function (`rl/rewards.py`)**:
  - `alive_bonus`: `+0.5` per upright step
  - `upright_rew`: `+1.5 * exp(-(pitch_err / 0.20)^2)`
  - `pitch_rate_pen`: `-0.05 * (pitch_rate / 5.0)^2`
  - `vel_pen`: `-0.15 * (x_dot / 1.0)^2`
  - `pos_pen`: `-0.05 * (x / 1.0)^2`
  - `torque_pen`: `-0.02 * mean(action^2)`
  - `smooth_pen`: `-0.02 * mean((action - prev_action)^2)`
  - `fall_penalty`: `-10.0` on termination
- **Reset & Termination**:
  - Resets in static-supported wheel-ground contact with randomized pitch in `[-5°, +5°]` around `θ_eq = +1.9209°` (static `mj_rnePostConstraint` + `mj_sensorAcc` before `StateEstimator.reset()`).
  - Terminates if `|pitch_err| > 45°`, `base_z < 0.08 m`, or non-finite state; truncates at `10.0 s` (`1000` steps).

## Installation (Windows PowerShell)

```powershell
pip install gymnasium stable-baselines3 tensorboard
```

## Commands (Run from `D:\ros2_ws\Dynamic_bot`)

### 1. Run RL Environment Unit & Architecture Tests
```powershell
python rl/test_rl_env.py
```

### 2. Train PPO Policy (8 parallel environments, 250k steps)
```powershell
python rl/train.py --timesteps 250000 --n-envs 8
```

### 3. View TensorBoard Logs
```powershell
tensorboard --logdir rl/logs
```

### 4. Evaluate Saved PPO Policy vs Classical LQR
```powershell
python rl/evaluate.py --model rl/policies/best_model/best_model.zip
```

### 5. Live MuJoCo GUI Viewer with Saved PPO Policy
```powershell
python rl/viewer.py --model rl/policies/best_model/best_model.zip
```

## Current Limitations

- **Hybrid control**: Legs remain under classical PD+FF control (wheel-only RL).
- **Zero-velocity task**: Policy is trained for standing balance, not velocity tracking or steering.
- **Startup**: Uses supported static contact at `t = 0` (free-fall `t = 0` tilt unobservability remains a documented physical limitation).
- **Residual drift**: PPO balances all `±5°` tilts with `100%` survival but exhibits slightly larger steady-state `x` drift (`~0.06–1.1 m`) than LQR (`< 0.001 m`).
