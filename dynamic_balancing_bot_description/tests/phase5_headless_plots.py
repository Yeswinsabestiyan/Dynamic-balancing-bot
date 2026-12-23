#!/usr/bin/env python3
"""Phase 5 State Estimator - Headless Plot Generation.

Runs the simulation without viewer and generates comparison plots
of ground truth vs estimated states.
"""

import sys
from pathlib import Path
import numpy as np
import mujoco

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from config.lqr_config import LQRConfig
from controllers.lqr_balancer import LQRBalancer
from estimators.state_estimator import StateEstimator

MODEL_PATH = PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"


def run_headless_simulation(duration_s: float = 30.0, init_deg: float = 5.0):
    """Run headless simulation and collect data for plotting."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg)

    # Initialize at pitch error
    th0 = cfg.theta_eq_rad + np.deg2rad(init_deg)
    data.qpos[ctrl.free_qpos_adr] = cfg.base_to_wheel_z_m * np.sin(th0)
    data.qpos[ctrl.free_qpos_adr + 2] = cfg.wheel_radius_m + cfg.base_to_wheel_z_m * np.cos(th0)
    data.qpos[ctrl.free_qpos_adr + 3 : ctrl.free_qpos_adr + 7] = [
        np.cos(th0 / 2.0), 0.0, np.sin(th0 / 2.0), 0.0
    ]
    mujoco.mj_forward(model, data)
    est.reset(data)

    steps = int(round(duration_s / model.opt.timestep))
    dt = model.opt.timestep

    # Data logging
    log_steps = min(steps, 10000)
    log_every = max(1, steps // log_steps)

    gt_pitch_err = []
    est_pitch_err = []
    gt_pitch_rate = []
    est_pitch_rate = []
    gt_x = []
    est_x = []
    gt_x_dot = []
    est_x_dot = []
    timestamps = []

    print(f"Running headless simulation: {duration_s}s, {init_deg} deg initial pitch error")

    for i in range(steps):
        # Controller (ground truth)
        tel = ctrl.apply_control(data)

        # Estimator (sensors only)
        est_state = est.update(data)

        # Log data
        if i % log_every == 0:
            gt_pitch_err.append(tel.pitch_err_rad)
            est_pitch_err.append(est_state.pitch_err_rad)
            gt_pitch_rate.append(tel.pitch_rate_rps)
            est_pitch_rate.append(est_state.pitch_rate_rps)
            gt_x.append(tel.x_m)
            est_x.append(est_state.x_m)
            gt_x_dot.append(tel.x_dot_mps)
            est_x_dot.append(est_state.x_dot_mps)
            timestamps.append(i * dt)

        mujoco.mj_step(model, data)

    print(f"Simulation completed: {len(timestamps)} data points logged")

    # Generate plots
    generate_plots(
        timestamps, gt_pitch_err, est_pitch_err,
        gt_pitch_rate, est_pitch_rate,
        gt_x, est_x, gt_x_dot, est_x_dot,
        init_deg
    )

    return {
        'timestamps': timestamps,
        'gt_pitch_err': gt_pitch_err,
        'est_pitch_err': est_pitch_err,
        'gt_pitch_rate': gt_pitch_rate,
        'est_pitch_rate': est_pitch_rate,
        'gt_x': gt_x,
        'est_x': est_x,
        'gt_x_dot': gt_x_dot,
        'est_x_dot': est_x_dot,
    }


def generate_plots(
    t, gt_pitch_err, est_pitch_err,
    gt_pitch_rate, est_pitch_rate,
    gt_x, est_x, gt_x_dot, est_x_dot,
    init_deg
):
    """Generate and save comparison plots."""
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plots")
        return

    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    fig.suptitle(f'Phase 5 State Estimator Validation (init={init_deg}°)', fontsize=14)

    # Pitch error
    ax = axes[0]
    ax.plot(t, gt_pitch_err, 'b-', label='Ground Truth', linewidth=1.5)
    ax.plot(t, est_pitch_err, 'r--', label='Estimated', linewidth=1.5)
    ax.set_ylabel('Pitch Error (rad)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Pitch rate
    ax = axes[1]
    ax.plot(t, gt_pitch_rate, 'b-', label='Ground Truth', linewidth=1.5)
    ax.plot(t, est_pitch_rate, 'r--', label='Estimated', linewidth=1.5)
    ax.set_ylabel('Pitch Rate (rad/s)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Position
    ax = axes[2]
    ax.plot(t, gt_x, 'b-', label='Ground Truth', linewidth=1.5)
    ax.plot(t, est_x, 'r--', label='Estimated', linewidth=1.5)
    ax.set_ylabel('Position (m)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Velocity
    ax = axes[3]
    ax.plot(t, gt_x_dot, 'b-', label='Ground Truth', linewidth=1.5)
    ax.plot(t, est_x_dot, 'r--', label='Estimated', linewidth=1.5)
    ax.set_ylabel('Velocity (m/s)')
    ax.set_xlabel('Time (s)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = PKG_ROOT / "tests" / f"phase5_validation_{init_deg}deg.png"
    plt.savefig(output_path, dpi=150)
    print(f"Plots saved to {output_path}")

    # Print summary statistics
    gt_pitch_err = np.array(gt_pitch_err)
    est_pitch_err = np.array(est_pitch_err)
    gt_pitch_rate = np.array(gt_pitch_rate)
    est_pitch_rate = np.array(est_pitch_rate)
    gt_x = np.array(gt_x)
    est_x = np.array(est_x)
    gt_x_dot = np.array(gt_x_dot)
    est_x_dot = np.array(est_x_dot)

    print("\n=== Validation Summary ===")
    print(f"Pitch Error:  RMSE={np.sqrt(np.mean((est_pitch_err - gt_pitch_err)**2)):.6f} rad, "
          f"MaxAbs={np.max(np.abs(est_pitch_err - gt_pitch_err)):.6f} rad")
    print(f"Pitch Rate:   RMSE={np.sqrt(np.mean((est_pitch_rate - gt_pitch_rate)**2)):.6f} rad/s, "
          f"MaxAbs={np.max(np.abs(est_pitch_rate - gt_pitch_rate)):.6f} rad/s")
    print(f"Position:     RMSE={np.sqrt(np.mean((est_x - gt_x)**2)):.6f} m, "
          f"MaxAbs={np.max(np.abs(est_x - gt_x)):.6f} m")
    print(f"Velocity:     RMSE={np.sqrt(np.mean((est_x_dot - gt_x_dot)**2)):.6f} m/s, "
          f"MaxAbs={np.max(np.abs(est_x_dot - gt_x_dot)):.6f} m/s")


def run_multiple_initial_conditions():
    """Run simulations for multiple initial conditions and generate combined plot."""
    conditions = [0.0, 5.0, -5.0, 10.0, -10.0]
    all_data = {}

    for deg in conditions:
        print(f"\n{'='*60}")
        print(f"Running {deg}° initial condition...")
        data = run_headless_simulation(10.0, deg)  # 10s for disturbance tests
        all_data[deg] = data

    # Generate combined summary plot
    generate_combined_plot(all_data)


def generate_combined_plot(all_data):
    """Generate a combined plot showing all initial conditions."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Phase 5 Estimator: Multiple Initial Conditions (10s each)', fontsize=14)

    colors = {'0.0': 'black', '5.0': 'blue', '-5.0': 'cyan', '10.0': 'red', '-10.0': 'magenta'}

    for deg, data in all_data.items():
        t = data['timestamps']
        color = colors.get(str(deg), 'gray')
        label = f"{deg}°"

        # Pitch error
        axes[0, 0].plot(t, data['gt_pitch_err'], '-', color=color, alpha=0.5, linewidth=1)
        axes[0, 0].plot(t, data['est_pitch_err'], '--', color=color, label=label, linewidth=1)

        # Pitch rate
        axes[0, 1].plot(t, data['gt_pitch_rate'], '-', color=color, alpha=0.5, linewidth=1)
        axes[0, 1].plot(t, data['est_pitch_rate'], '--', color=color, label=label, linewidth=1)

        # Position
        axes[1, 0].plot(t, data['gt_x'], '-', color=color, alpha=0.5, linewidth=1)
        axes[1, 0].plot(t, data['est_x'], '--', color=color, label=label, linewidth=1)

        # Velocity
        axes[1, 1].plot(t, data['gt_x_dot'], '-', color=color, alpha=0.5, linewidth=1)
        axes[1, 1].plot(t, data['est_x_dot'], '--', color=color, label=label, linewidth=1)

    axes[0, 0].set_ylabel('Pitch Error (rad)')
    axes[0, 0].set_title('Pitch Error')
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_ylabel('Pitch Rate (rad/s)')
    axes[0, 1].set_title('Pitch Rate')
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_ylabel('Position (m)')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_title('Position')
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_ylabel('Velocity (m/s)')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_title('Velocity')
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = PKG_ROOT / "tests" / "phase5_validation_all_conditions.png"
    plt.savefig(output_path, dpi=150)
    print(f"\nCombined plot saved to {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Phase 5 Estimator Headless Plots")
    parser.add_argument("--duration", type=float, default=30.0, help="Duration in seconds")
    parser.add_argument("--init-deg", type=float, default=5.0, help="Initial pitch error in degrees")
    parser.add_argument("--all", action="store_true", help="Run all initial conditions")
    args = parser.parse_args()

    if args.all:
        run_multiple_initial_conditions()
    else:
        run_headless_simulation(args.duration, args.init_deg)