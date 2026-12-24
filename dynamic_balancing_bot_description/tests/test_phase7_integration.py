#!/usr/bin/env python3
"""Phase 7: Forward/Backward Locomotion Integration Tests.

Validates the moving-reference LQR + velocity-ramp + feedforward architecture:
VelocityController -> (x_ref, x_dot_cmd, theta_eq, u_ff) -> LQRBalancer -> Actuators -> MuJoCo
"""

from pathlib import Path
import sys
import numpy as np
import mujoco

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from config.lqr_config import LQRConfig
from controllers.lqr_balancer import LQRBalancer
from controllers.velocity_controller import VelocityController
from estimators.state_estimator import StateEstimator

MODEL_PATH = PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"


def init_robot(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cfg: LQRConfig,
    free_qpos_adr: int,
    pitch_err_deg: float = 0.0,
    static_support: bool = False,
) -> None:
    """Initialize robot upright at theta_eq + pitch_err_deg with wheels on ground."""
    mujoco.mj_resetData(model, data)
    th0 = cfg.theta_eq_rad + np.deg2rad(pitch_err_deg)
    data.qpos[free_qpos_adr] = cfg.base_to_wheel_z_m * np.sin(th0)
    data.qpos[free_qpos_adr + 2] = cfg.wheel_radius_m + cfg.base_to_wheel_z_m * np.cos(th0)
    data.qpos[free_qpos_adr + 3 : free_qpos_adr + 7] = [
        np.cos(th0 / 2.0), 0.0, np.sin(th0 / 2.0), 0.0
    ]
    mujoco.mj_forward(model, data)
    if static_support:
        data.qvel[:] = 0.0
        data.qacc[:] = 0.0
        mujoco.mj_rnePostConstraint(model, data)
        mujoco.mj_sensorAcc(model, data)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    mujoco.mj_sensorPos(model, data)
    mujoco.mj_sensorVel(model, data)


def run_locomotion_test(
    velocity_profile: list[tuple[float, float]],
    duration_s: float,
    init_deg: float = 0.0,
    gyro_bias_rps: float = 0.0,
    disturbance_time_s: float | None = None,
    disturbance_torque_nm: float = 0.0,
    static_support: bool | None = None,
) -> dict:
    """Run closed-loop locomotion using ONLY StateEstimator outputs."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg, gyro_bias_override_rps=gyro_bias_rps)
    vel_ctrl = VelocityController(theta_eq_rad=cfg.theta_eq_rad)

    if static_support is None:
        static_support = abs(init_deg) >= 10.0
    init_robot(model, data, cfg, ctrl.free_qpos_adr, init_deg, static_support=static_support)
    est.reset(data)
    vel_ctrl.reset()

    steps = int(round(duration_s / model.opt.timestep))
    dt = model.opt.timestep

    gt_pitch_err = np.zeros(steps)
    est_pitch_err = np.zeros(steps)
    gt_x = np.zeros(steps)
    est_x = np.zeros(steps)
    gt_xd = np.zeros(steps)
    est_xd = np.zeros(steps)
    vel_cmd_log = np.zeros(steps)
    vel_target_log = np.zeros(steps)

    max_w_tau = 0.0
    max_l_tau = 0.0
    upright = True
    wheel_saturated = False
    leg_saturated = False
    min_ncon = 99

    disturbance_step = int(round(disturbance_time_s / dt)) if disturbance_time_s is not None else None
    vel_profile_idx = 0

    for i in range(steps):
        t = i * dt
        while vel_profile_idx + 1 < len(velocity_profile) and velocity_profile[vel_profile_idx + 1][0] <= t:
            vel_profile_idx += 1
        target_cmd = velocity_profile[vel_profile_idx][1]
        vel_ctrl.set_velocity_command(target_cmd)

        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        mujoco.mj_sensorPos(model, data)
        mujoco.mj_sensorVel(model, data)

        est_state = est.update(data)
        pitch_ref, vel_tel = vel_ctrl.update(est_state, dt)

        tel = ctrl.apply_control_from_estimate(
            data,
            est_state,
            pitch_ref_rad=pitch_ref,
            x_ref_m=vel_tel.x_ref_m,
            x_dot_ref_mps=vel_tel.x_dot_cmd_mps,
            u_ff_nm=vel_tel.u_ff_nm,
        )

        if disturbance_step is not None and i == disturbance_step:
            data.ctrl[ctrl.wr_act_id] += disturbance_torque_nm
            data.ctrl[ctrl.wl_act_id] += disturbance_torque_nm

        max_w_tau = max(max_w_tau, abs(tel.wheel_tau_cmd_nm))
        max_l_tau = max(max_l_tau, tel.max_leg_tau_cmd_nm)
        wheel_saturated = wheel_saturated or tel.wheel_saturated
        leg_saturated = leg_saturated or tel.leg_saturated
        min_ncon = min(min_ncon, int(data.ncon))

        s_gt, _ = ctrl.extract_state(data)
        gt_pitch_err[i] = np.rad2deg(s_gt[2])
        est_pitch_err[i] = np.rad2deg(est_state.pitch_err_rad)
        gt_x[i] = s_gt[0]
        est_x[i] = est_state.x_m
        gt_xd[i] = s_gt[1]
        est_xd[i] = est_state.x_dot_mps
        vel_cmd_log[i] = vel_tel.x_dot_cmd_mps
        vel_target_log[i] = target_cmd

        if abs(s_gt[2]) > np.deg2rad(45.0):
            upright = False

        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), "NaN/Inf detected"

    vel_rmse = float(np.sqrt(np.mean((gt_xd - vel_cmd_log) ** 2)))
    return {
        "duration_s": duration_s,
        "upright": upright,
        "min_ncon": min_ncon,
        "final_gt_pitch_err_deg": round(float(gt_pitch_err[-1]), 4),
        "max_abs_gt_pitch_err_deg": round(float(np.max(np.abs(gt_pitch_err))), 4),
        "pitch_est_rmse_deg": round(float(np.sqrt(np.mean((est_pitch_err - gt_pitch_err) ** 2))), 4),
        "x_est_rmse_m": round(float(np.sqrt(np.mean((est_x - gt_x) ** 2))), 5),
        "xd_est_rmse_mps": round(float(np.sqrt(np.mean((est_xd - gt_xd) ** 2))), 5),
        "vel_tracking_rmse_mps": round(vel_rmse, 4),
        "final_gt_x_m": round(float(gt_x[-1]), 4),
        "final_gt_xd_mps": round(float(gt_xd[-1]), 4),
        "final_cmd_mps": round(float(vel_cmd_log[-1]), 4),
        "max_wheel_tau_nm": round(float(max_w_tau), 4),
        "max_leg_tau_nm": round(float(max_l_tau), 4),
        "wheel_saturated": wheel_saturated,
        "leg_saturated": leg_saturated,
        "gt_xd": gt_xd,
        "vel_cmd": vel_cmd_log,
    }


def test_zero_velocity() -> None:
    print("1. Zero-velocity standing and balancing (10s)...")
    res = run_locomotion_test([(0.0, 0.0)], 10.0)
    print(f"   upright={res['upright']}, final_err={res['final_gt_pitch_err_deg']:+.4f} deg, final_x={res['final_gt_x_m']:+.4f} m, final_xd={res['final_gt_xd_mps']:+.4f} m/s")
    assert res["upright"] and abs(res["final_gt_pitch_err_deg"]) < 0.05 and abs(res["final_gt_xd_mps"]) < 0.005
    print("   PASS")


def test_forward_locomotion() -> None:
    print("2. Forward locomotion (0.1 m/s and 0.3 m/s speed tracking)...")
    r1 = run_locomotion_test([(0.0, 0.0), (1.0, 0.1)], 8.0)
    print(f"   0.1 m/s: upright={r1['upright']}, x={r1['final_gt_x_m']:.3f}m, final_xd={r1['final_gt_xd_mps']:.4f} m/s, vel_rmse={r1['vel_tracking_rmse_mps']:.4f}, max_w={r1['max_wheel_tau_nm']:.4f} Nm")
    assert r1["upright"] and not r1["wheel_saturated"]
    assert abs(r1["final_gt_xd_mps"] - 0.1) < 0.015 and r1["vel_tracking_rmse_mps"] < 0.04

    r3 = run_locomotion_test([(0.0, 0.0), (1.0, 0.3)], 8.0)
    print(f"   0.3 m/s: upright={r3['upright']}, x={r3['final_gt_x_m']:.3f}m, final_xd={r3['final_gt_xd_mps']:.4f} m/s, vel_rmse={r3['vel_tracking_rmse_mps']:.4f}, max_w={r3['max_wheel_tau_nm']:.4f} Nm")
    assert r3["upright"] and not r3["wheel_saturated"]
    assert abs(r3["final_gt_xd_mps"] - 0.3) < 0.02 and r3["vel_tracking_rmse_mps"] < 0.05
    print("   PASS")


def test_backward_locomotion() -> None:
    print("3. Backward locomotion (-0.1 m/s and -0.3 m/s speed tracking)...")
    r1 = run_locomotion_test([(0.0, 0.0), (1.0, -0.1)], 8.0)
    print(f"   -0.1 m/s: upright={r1['upright']}, x={r1['final_gt_x_m']:.3f}m, final_xd={r1['final_gt_xd_mps']:.4f} m/s, vel_rmse={r1['vel_tracking_rmse_mps']:.4f}, max_w={r1['max_wheel_tau_nm']:.4f} Nm")
    assert r1["upright"] and not r1["wheel_saturated"]
    assert abs(r1["final_gt_xd_mps"] - (-0.1)) < 0.015 and r1["vel_tracking_rmse_mps"] < 0.04

    r3 = run_locomotion_test([(0.0, 0.0), (1.0, -0.3)], 8.0)
    print(f"   -0.3 m/s: upright={r3['upright']}, x={r3['final_gt_x_m']:.3f}m, final_xd={r3['final_gt_xd_mps']:.4f} m/s, vel_rmse={r3['vel_tracking_rmse_mps']:.4f}, max_w={r3['max_wheel_tau_nm']:.4f} Nm")
    assert r3["upright"] and not r3["wheel_saturated"]
    assert abs(r3["final_gt_xd_mps"] - (-0.3)) < 0.02 and r3["vel_tracking_rmse_mps"] < 0.05
    print("   PASS")


def test_stopping_from_motion() -> None:
    print("4. Stopping from forward (0.2 -> 0) and backward (-0.2 -> 0) movement...")
    rf = run_locomotion_test([(0.0, 0.0), (1.0, 0.2), (6.0, 0.0)], 11.0)
    print(f"   Fwd->Stop: upright={rf['upright']}, x={rf['final_gt_x_m']:.3f}m, final_xd={rf['final_gt_xd_mps']:+.4f} m/s, final_err={rf['final_gt_pitch_err_deg']:+.3f} deg")
    assert rf["upright"] and abs(rf["final_gt_xd_mps"]) < 0.02 and abs(rf["final_gt_pitch_err_deg"]) < 0.2

    rb = run_locomotion_test([(0.0, 0.0), (1.0, -0.2), (6.0, 0.0)], 11.0)
    print(f"   Bwd->Stop: upright={rb['upright']}, x={rb['final_gt_x_m']:.3f}m, final_xd={rb['final_gt_xd_mps']:+.4f} m/s, final_err={rb['final_gt_pitch_err_deg']:+.3f} deg")
    assert rb["upright"] and abs(rb["final_gt_xd_mps"]) < 0.02 and abs(rb["final_gt_pitch_err_deg"]) < 0.2
    print("   PASS")


def test_reversals() -> None:
    print("5. Forward-to-backward and backward-to-forward reversals...")
    r_fb = run_locomotion_test([(0.0, 0.0), (1.0, 0.15), (5.0, -0.15), (10.0, 0.0)], 14.0)
    print(f"   Fwd->Bwd->0: upright={r_fb['upright']}, max_pitch={r_fb['max_abs_gt_pitch_err_deg']:.2f} deg, final_xd={r_fb['final_gt_xd_mps']:+.4f} m/s, vel_rmse={r_fb['vel_tracking_rmse_mps']:.4f}")
    assert r_fb["upright"] and not r_fb["wheel_saturated"] and abs(r_fb["final_gt_xd_mps"]) < 0.02

    r_bf = run_locomotion_test([(0.0, 0.0), (1.0, -0.15), (5.0, 0.15), (10.0, 0.0)], 14.0)
    print(f"   Bwd->Fwd->0: upright={r_bf['upright']}, max_pitch={r_bf['max_abs_gt_pitch_err_deg']:.2f} deg, final_xd={r_bf['final_gt_xd_mps']:+.4f} m/s, vel_rmse={r_bf['vel_tracking_rmse_mps']:.4f}")
    assert r_bf["upright"] and not r_bf["wheel_saturated"] and abs(r_bf["final_gt_xd_mps"]) < 0.02
    print("   PASS")


def test_disturbance_standing_and_moving() -> None:
    print("6. Disturbance recovery while standing and while moving (0.3 Nm)...")
    rs = run_locomotion_test([(0.0, 0.0)], 6.0, disturbance_time_s=2.0, disturbance_torque_nm=0.3)
    print(f"   Standing + 0.3Nm @2s: upright={rs['upright']}, max_err={rs['max_abs_gt_pitch_err_deg']:.3f} deg, final_err={rs['final_gt_pitch_err_deg']:+.3f} deg")
    assert rs["upright"] and abs(rs["final_gt_pitch_err_deg"]) < 0.1

    rm = run_locomotion_test([(0.0, 0.0), (1.0, 0.15)], 8.0, disturbance_time_s=4.0, disturbance_torque_nm=0.3)
    print(f"   Moving   + 0.3Nm @4s: upright={rm['upright']}, max_err={rm['max_abs_gt_pitch_err_deg']:.3f} deg, final_xd={rm['final_gt_xd_mps']:.4f} m/s")
    assert rm["upright"] and abs(rm["final_gt_xd_mps"] - 0.15) < 0.02
    print("   PASS")


def test_phase6_regression() -> None:
    print("7. Phase 6 balancing regression at zero velocity (0, ±5, ±10 deg)...")
    for deg in (0.0, 5.0, -5.0, 10.0, -10.0):
        res = run_locomotion_test([(0.0, 0.0)], 5.0, init_deg=deg)
        print(f"   {deg:+5.1f} deg: upright={res['upright']}, final_gt_err={res['final_gt_pitch_err_deg']:+.3f} deg")
        assert res["upright"] and abs(res["final_gt_pitch_err_deg"]) < 0.5
    print("   PASS")


def test_long_duration_stability() -> None:
    print("8. Long-duration locomotion stability (30s multi-phase)...")
    profile = [(0.0, 0.0), (2.0, 0.2), (8.0, -0.2), (16.0, 0.15), (24.0, 0.0)]
    res = run_locomotion_test(profile, 30.0)
    print(f"   30s: upright={res['upright']}, min_ncon={res['min_ncon']}, vel_rmse={res['vel_tracking_rmse_mps']:.4f} m/s, final_xd={res['final_gt_xd_mps']:+.4f} m/s, final_err={res['final_gt_pitch_err_deg']:+.4f} deg, max_w={res['max_wheel_tau_nm']:.4f} Nm")
    assert res["upright"] and not res["wheel_saturated"] and not res["leg_saturated"]
    assert abs(res["final_gt_xd_mps"]) < 0.02 and abs(res["final_gt_pitch_err_deg"]) < 0.1
    print("   PASS")


def main() -> int:
    print("=== Phase 7: Forward/Backward Locomotion Integration Tests ===\n")
    test_zero_velocity()
    test_forward_locomotion()
    test_backward_locomotion()
    test_stopping_from_motion()
    test_reversals()
    test_disturbance_standing_and_moving()
    test_phase6_regression()
    test_long_duration_stability()
    print("\n=== VERDICT: PASS ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
