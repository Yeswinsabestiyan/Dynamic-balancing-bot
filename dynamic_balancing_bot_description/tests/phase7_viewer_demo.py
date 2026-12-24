#!/usr/bin/env python3
"""Phase 7: Live MuJoCo Viewer Demonstration for Forward/Backward Locomotion.

Demonstrates:
- Standing still (0.0 -> 1.5s)
- Moving forward at 0.2 m/s (1.5 -> 5.5s)
- Reversing to backward at -0.2 m/s (5.5 -> 10.5s)
- Slowing down and stopping balanced (10.5 -> 14.0s)
"""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from config.lqr_config import LQRConfig
from controllers.lqr_balancer import LQRBalancer
from controllers.velocity_controller import VelocityController
from estimators.state_estimator import StateEstimator

MODEL_PATH = PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"


def run_viewer_demo(duration_s: float = 14.0, realtime: bool = True) -> None:
    """Run the sensor-driven Phase 7 locomotion sequence in the live MuJoCo viewer."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg)
    vel_ctrl = VelocityController(theta_eq_rad=cfg.theta_eq_rad)

    th0 = cfg.theta_eq_rad
    data.qpos[ctrl.free_qpos_adr] = cfg.base_to_wheel_z_m * np.sin(th0)
    data.qpos[ctrl.free_qpos_adr + 2] = cfg.wheel_radius_m + cfg.base_to_wheel_z_m * np.cos(th0)
    data.qpos[ctrl.free_qpos_adr + 3 : ctrl.free_qpos_adr + 7] = [
        np.cos(th0 / 2.0), 0.0, np.sin(th0 / 2.0), 0.0
    ]
    mujoco.mj_forward(model, data)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    mujoco.mj_sensorPos(model, data)
    mujoco.mj_sensorVel(model, data)
    est.reset(data)
    vel_ctrl.reset()

    profile = [
        (0.0, 0.0),    # Stand still
        (1.5, 0.2),    # Move forward
        (5.5, -0.2),   # Reverse to backward
        (10.5, 0.0),   # Slow down and stop
    ]

    dt = model.opt.timestep
    steps = int(round(duration_s / dt))
    p_idx = 0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 1.4
        viewer.cam.azimuth = 90.0
        viewer.cam.elevation = -18.0

        for i in range(steps):
            if not viewer.is_running():
                break
            t = i * dt
            while p_idx + 1 < len(profile) and profile[p_idx + 1][0] <= t:
                p_idx += 1
            vel_ctrl.set_velocity_command(profile[p_idx][1])

            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            mujoco.mj_sensorPos(model, data)
            mujoco.mj_sensorVel(model, data)

            est_state = est.update(data)
            pitch_ref, vel_tel = vel_ctrl.update(est_state, dt)
            ctrl.apply_control_from_estimate(
                data,
                est_state,
                pitch_ref_rad=pitch_ref,
                x_ref_m=vel_tel.x_ref_m,
                x_dot_ref_mps=vel_tel.x_dot_cmd_mps,
                u_ff_nm=vel_tel.u_ff_nm,
            )
            mujoco.mj_step(model, data)

            if i % 16 == 0:
                viewer.cam.lookat[0] = float(data.qpos[ctrl.free_qpos_adr])
                viewer.sync()
                if realtime:
                    time.sleep(0.016)

    s_gt, _ = ctrl.extract_state(data)
    print(
        f"Phase 7 live viewer finished: final_x={s_gt[0]:+.3f} m, "
        f"final_xd={s_gt[1]:+.4f} m/s, final_pitch_err={np.rad2deg(s_gt[2]):+.3f} deg"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=14.0, help="Duration in seconds")
    parser.add_argument("--fast", action="store_true", help="Run without real-time sleep")
    args = parser.parse_args()
    run_viewer_demo(duration_s=args.duration, realtime=not args.fast)


if __name__ == "__main__":
    main()
