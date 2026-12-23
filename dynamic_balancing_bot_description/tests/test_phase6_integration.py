#!/usr/bin/env python3
"""Phase 6: Full State Estimator + LQR Integration Tests.

Validates the integrated control loop:
MuJoCo sensors -> StateEstimator -> EstimatedState -> LQRBalancer -> Actuators -> MuJoCo physics

Tests:
- 0°, ±5°, ±10° initial conditions using estimated state only
- Gyro bias rejection with estimated state
- 30s equilibrium with estimated state
- Disturbance recovery
- Actuator saturation handling
- Comparison with ground-truth controller (regression)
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


def run_closed_loop_estimated(
    init_deg: float,
    duration_s: float,
    gyro_bias_rps: float = 0.0,
    disturbance_time_s: float = None,
    disturbance_torque_nm: float = 0.0,
    static_support: bool | None = None,
) -> dict:
    """Run closed-loop LQR using ONLY StateEstimator outputs for control.

    Controller uses estimated state exclusively - no ground truth in the loop.
    Ground truth is logged only for validation.

    Args:
        init_deg: Initial pitch error in degrees
        duration_s: Simulation duration
        gyro_bias_rps: Injected gyro bias for estimator
        disturbance_time_s: Time to apply external disturbance torque (None = no disturbance)
        disturbance_torque_nm: External disturbance torque on wheel actuators

    Returns:
        Dict with validation metrics
    """
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg, gyro_bias_override_rps=gyro_bias_rps)

    if static_support is None:
        static_support = abs(init_deg) >= 10.0
    init_robot(model, data, cfg, ctrl.free_qpos_adr, init_deg, static_support=static_support)
    est.reset(data)

    steps = int(round(duration_s / model.opt.timestep))
    dt = model.opt.timestep

    # Logging arrays
    gt_pitch_err = np.zeros(steps)
    est_pitch_err = np.zeros(steps)
    gt_x = np.zeros(steps)
    est_x = np.zeros(steps)
    gt_xd = np.zeros(steps)
    est_xd = np.zeros(steps)
    gt_pitch_rate = np.zeros(steps)
    est_pitch_rate = np.zeros(steps)

    max_w_tau = 0.0
    max_l_tau = 0.0
    upright = True
    wheel_saturated = False
    leg_saturated = False

    disturbance_step = None
    if disturbance_time_s is not None:
        disturbance_step = int(round(disturbance_time_s / dt))

    for i in range(steps):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        mujoco.mj_sensorPos(model, data)
        mujoco.mj_sensorVel(model, data)

        # Get estimated state from sensors
        est_state = est.update(data)

        # Control computed STRICTLY from estimated state (Phase 6 integration)
        tel = ctrl.apply_control_from_estimate(data, est_state)

        # Apply external disturbance if specified
        if disturbance_step is not None and i == disturbance_step:
            data.ctrl[ctrl.wr_act_id] += disturbance_torque_nm
            data.ctrl[ctrl.wl_act_id] += disturbance_torque_nm

        max_w_tau = max(max_w_tau, abs(tel.wheel_tau_cmd_nm))
        max_l_tau = max(max_l_tau, tel.max_leg_tau_cmd_nm)
        wheel_saturated = wheel_saturated or tel.wheel_saturated
        leg_saturated = leg_saturated or tel.leg_saturated

        # Log ground truth for validation ONLY (not used in control)
        s_gt, pitch_gt = ctrl.extract_state(data)
        gt_pitch_err[i] = np.rad2deg(s_gt[2])
        est_pitch_err[i] = np.rad2deg(est_state.pitch_err_rad)
        gt_x[i] = s_gt[0]
        est_x[i] = est_state.x_m
        gt_xd[i] = s_gt[1]
        est_xd[i] = est_state.x_dot_mps
        gt_pitch_rate[i] = np.rad2deg(s_gt[3])
        est_pitch_rate[i] = np.rad2deg(est_state.pitch_rate_rps)

        if abs(s_gt[2]) > np.deg2rad(45.0):
            upright = False

        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), "NaN/Inf detected"

    return {
        "init_deg": init_deg,
        "duration_s": duration_s,
        "gyro_bias_rps": gyro_bias_rps,
        "upright": upright,
        "final_gt_pitch_err_deg": round(float(gt_pitch_err[-1]), 4),
        "final_est_pitch_err_deg": round(float(est_pitch_err[-1]), 4),
        "pitch_est_rmse_deg": round(float(np.sqrt(np.mean((est_pitch_err - gt_pitch_err) ** 2))), 4),
        "pitch_rate_est_rmse_dps": round(float(np.sqrt(np.mean((est_pitch_rate - gt_pitch_rate) ** 2))), 4),
        "x_est_rmse_m": round(float(np.sqrt(np.mean((est_x - gt_x) ** 2))), 5),
        "xd_est_rmse_mps": round(float(np.sqrt(np.mean((est_xd - gt_xd) ** 2))), 5),
        "max_abs_gt_pitch_err_deg": round(float(np.max(np.abs(gt_pitch_err))), 4),
        "max_abs_est_pitch_err_deg": round(float(np.max(np.abs(est_pitch_err))), 4),
        "final_bias_est_rps": round(float(est_state.gyro_bias_rps), 5),
        "max_wheel_tau_nm": round(float(max_w_tau), 4),
        "max_leg_tau_nm": round(float(max_l_tau), 4),
        "wheel_saturated": wheel_saturated,
        "leg_saturated": leg_saturated,
    }


def run_ground_truth_baseline(
    init_deg: float,
    duration_s: float,
) -> dict:
    """Run closed-loop LQR using GROUND TRUTH state (Phase 4 baseline)."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)

    init_robot(model, data, cfg, ctrl.free_qpos_adr, init_deg)

    steps = int(round(duration_s / model.opt.timestep))

    gt_pitch_err = np.zeros(steps)
    gt_x = np.zeros(steps)
    gt_xd = np.zeros(steps)

    max_w_tau = 0.0
    max_l_tau = 0.0
    upright = True

    for i in range(steps):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        mujoco.mj_sensorPos(model, data)
        mujoco.mj_sensorVel(model, data)

        tel = ctrl.apply_control(data)  # Uses ground truth

        max_w_tau = max(max_w_tau, abs(tel.wheel_tau_cmd_nm))
        max_l_tau = max(max_l_tau, tel.max_leg_tau_cmd_nm)

        s_gt, _ = ctrl.extract_state(data)
        gt_pitch_err[i] = np.rad2deg(s_gt[2])
        gt_x[i] = s_gt[0]
        gt_xd[i] = s_gt[1]

        if abs(s_gt[2]) > np.deg2rad(45.0):
            upright = False

        mujoco.mj_step(model, data)

    return {
        "init_deg": init_deg,
        "duration_s": duration_s,
        "upright": upright,
        "final_gt_pitch_err_deg": round(float(gt_pitch_err[-1]), 4),
        "max_abs_gt_pitch_err_deg": round(float(np.max(np.abs(gt_pitch_err))), 4),
        "max_wheel_tau_nm": round(float(max_w_tau), 4),
        "max_leg_tau_nm": round(float(max_l_tau), 4),
    }


def test_initial_conditions() -> None:
    """Test 0°, ±5°, ±10° initial conditions with estimated-state control."""
    print("1. Testing initial conditions (0, ±5, ±10 deg) with estimated-state control...")

    for deg in (0.0, 5.0, -5.0, 10.0, -10.0):
        res = run_closed_loop_estimated(deg, 5.0)
        print(f"   {deg:+5.1f} deg: upright={res['upright']}, "
              f"final_gt_err={res['final_gt_pitch_err_deg']:.3f}°, "
              f"pitch_RMSE={res['pitch_est_rmse_deg']:.3f}°, "
              f"x_RMSE={res['x_est_rmse_m']:.5f}m")
        assert res["upright"], f"Tipped over at {deg} deg"
        assert abs(res["final_gt_pitch_err_deg"]) < 0.5, f"Did not converge at {deg} deg: {res['final_gt_pitch_err_deg']:.3f}°"

    print("   PASS")


def test_gyro_bias_rejection() -> None:
    """Test gyro bias rejection with estimated state."""
    print("2. Testing gyro bias rejection (0.01 rad/s) with estimated state...")

    # 5s test
    r5 = run_closed_loop_estimated(0.0, 5.0, gyro_bias_rps=0.01)
    print(f"   5s  (bias=0.01): upright={r5['upright']}, "
          f"final_gt_err={r5['final_gt_pitch_err_deg']:.3f}°, "
          f"bias_est={r5['final_bias_est_rps']:.5f} rad/s")
    assert r5["upright"] and abs(r5["final_gt_pitch_err_deg"]) < 0.1

    # 30s test
    r30 = run_closed_loop_estimated(0.0, 30.0, gyro_bias_rps=0.01)
    print(f"   30s (bias=0.01): upright={r30['upright']}, "
          f"final_gt_err={r30['final_gt_pitch_err_deg']:.3f}°, "
          f"bias_est={r30['final_bias_est_rps']:.5f} rad/s")
    assert r30["upright"] and abs(r30["final_gt_pitch_err_deg"]) < 0.05
    assert abs(r30["final_bias_est_rps"] - 0.01) < 0.002, "Bias not estimated correctly"

    print("   PASS")


def test_30s_equilibrium() -> None:
    """Test 30s equilibrium with estimated state."""
    print("3. Testing 30s equilibrium with estimated state...")

    res = run_closed_loop_estimated(0.0, 30.0)
    print(f"   30s equilibrium: upright={res['upright']}, "
          f"final_gt_err={res['final_gt_pitch_err_deg']:.4f}°, "
          f"pitch_RMSE={res['pitch_est_rmse_deg']:.6f}°, "
          f"x_RMSE={res['x_est_rmse_m']:.6f}m, "
          f"xd_RMSE={res['xd_est_rmse_mps']:.6f}m/s")
    assert res["upright"]
    assert abs(res["final_gt_pitch_err_deg"]) < 0.05
    assert res["pitch_est_rmse_deg"] < 0.01, f"Pitch estimation RMSE too high: {res['pitch_est_rmse_deg']:.4f}°"
    assert res["x_est_rmse_m"] < 1e-4, f"Position RMSE too high: {res['x_est_rmse_m']:.6f}m"

    print("   PASS")


def test_disturbance_recovery() -> None:
    """Test disturbance recovery with estimated state."""
    print("4. Testing disturbance recovery with estimated state...")

    # Apply 0.3 Nm disturbance at 2s for 5s simulation
    res = run_closed_loop_estimated(
        init_deg=0.0,
        duration_s=5.0,
        disturbance_time_s=2.0,
        disturbance_torque_nm=0.3
    )
    print(f"   Disturbance 0.3Nm @ 2s: upright={res['upright']}, "
          f"max_gt_err={res['max_abs_gt_pitch_err_deg']:.3f}°, "
          f"final_gt_err={res['final_gt_pitch_err_deg']:.3f}°")
    assert res["upright"], "Tipped over during disturbance"
    assert abs(res["final_gt_pitch_err_deg"]) < 0.1, "Did not recover from disturbance"

    # Larger disturbance (0.5 Nm)
    res2 = run_closed_loop_estimated(
        init_deg=0.0,
        duration_s=5.0,
        disturbance_time_s=2.0,
        disturbance_torque_nm=0.5
    )
    print(f"   Disturbance 0.5Nm @ 2s: upright={res2['upright']}, "
          f"max_gt_err={res2['max_abs_gt_pitch_err_deg']:.3f}°, "
          f"final_gt_err={res2['final_gt_pitch_err_deg']:.3f}°")
    assert res2["upright"], "Tipped over during larger disturbance"
    assert abs(res2["final_gt_pitch_err_deg"]) < 0.1, "Did not recover from larger disturbance"

    print("   PASS")


def test_actuator_saturation() -> None:
    """Test actuator saturation handling with estimated state."""
    print("5. Testing actuator saturation handling...")

    # Test that saturation is handled gracefully (no NaN/Inf) at limit
    # Use 10 deg initial + moderate disturbance to trigger saturation
    res = run_closed_loop_estimated(
        init_deg=10.0,
        duration_s=5.0,
        disturbance_time_s=1.0,
        disturbance_torque_nm=0.5
    )
    print(f"   Saturation test: upright={res['upright']}, "
          f"wheel_sat={res['wheel_saturated']}, leg_sat={res['leg_saturated']}, "
          f"max_wheel_tau={res['max_wheel_tau_nm']:.3f}Nm, "
          f"max_leg_tau={res['max_leg_tau_nm']:.3f}Nm")
    assert res["upright"], "Tipped over during saturation test"
    # Verify saturation flags work
    assert res["wheel_saturated"] or res["max_wheel_tau_nm"] >= 0.95, "Expected wheel saturation"

    print("   PASS")


def test_regression_vs_ground_truth() -> None:
    """Regression test: estimated-state control vs ground-truth control."""
    print("6. Regression test: estimated-state vs ground-truth control...")

    for deg in (0.0, 5.0, -5.0, 10.0, -10.0):
        # Ground truth baseline
        gt_res = run_ground_truth_baseline(deg, 5.0)

        # Estimated state control
        est_res = run_closed_loop_estimated(deg, 5.0)

        pitch_diff = abs(est_res["final_gt_pitch_err_deg"] - gt_res["final_gt_pitch_err_deg"])
        print(f"   {deg:+5.1f} deg: GT_final={gt_res['final_gt_pitch_err_deg']:.4f}°, "
              f"EST_final={est_res['final_gt_pitch_err_deg']:.4f}°, "
              f"diff={pitch_diff:.4f}°")

        assert est_res["upright"], f"Estimated control tipped at {deg} deg"
        assert gt_res["upright"], f"Ground truth control tipped at {deg} deg"
        # Estimated control should achieve similar final error
        # Allow larger diff for large initial angles (estimator converges from theta_eq)
        tol = 0.05 if abs(deg) <= 5.0 else 0.5
        assert pitch_diff < tol, f"Regression: estimated control diverges from GT at {deg} deg: diff={pitch_diff:.4f}° > {tol}°"

    print("   PASS")


def test_numerical_stability() -> None:
    """Test numerical stability over long simulation."""
    print("7. Testing numerical stability (60s)...")

    res = run_closed_loop_estimated(0.0, 60.0)
    print(f"   60s: upright={res['upright']}, "
          f"final_gt_err={res['final_gt_pitch_err_deg']:.4f}°, "
          f"no NaN/Inf in logs")

    assert res["upright"], "Numerical instability detected"

    print("   PASS")


def test_plus10deg_startup_phases() -> None:
    """Test +10 deg startup: (1) free-fall unobservability, (2) static-supported recovery."""
    print("8. Testing +10 deg startup (free-fall unobservability vs static-supported recovery)...")

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg)

    # Part A: Pre-contact free-fall spawn (static_support=False, fresh 5-call sensor refresh)
    init_robot(model, data, cfg, ctrl.free_qpos_adr, 10.0, static_support=False)
    acc_ff = data.sensordata[model.sensor_adr[est.imu_acc_id] : model.sensor_adr[est.imu_acc_id] + 3].copy()
    acc_ff_norm = float(np.linalg.norm(acc_ff))
    assert acc_ff_norm < 1.0, f"Expected free-fall |imu_acc| < 1.0 at t=0, got {acc_ff_norm:.3f}"
    ff_res = run_closed_loop_estimated(10.0, 5.0, static_support=False)
    print(f"   Free-fall +10 deg (|acc0|={acc_ff_norm:.2f} m/s^2, unobservable): upright={ff_res['upright']}, final_gt_err={ff_res['final_gt_pitch_err_deg']:+.3f} deg")

    # Part B: Static-supported release at +10 deg with full 5-call sensor refresh
    init_robot(model, data, cfg, ctrl.free_qpos_adr, 10.0, static_support=True)
    acc_sup = data.sensordata[model.sensor_adr[est.imu_acc_id] : model.sensor_adr[est.imu_acc_id] + 3].copy()
    acc_sup_norm = float(np.linalg.norm(acc_sup))
    assert abs(acc_sup_norm - 9.81) < 0.2, f"Expected static |imu_acc| ~ 9.81, got {acc_sup_norm:.3f}"
    est.reset(data)

    sat_early = 0
    sat_late = 0
    for i in range(5000):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        mujoco.mj_sensorPos(model, data)
        mujoco.mj_sensorVel(model, data)
        s_est = est.update(data)
        tel = ctrl.apply_control_from_estimate(data, s_est)
        if tel.wheel_saturated:
            if i < 2000:
                sat_early += 1
            else:
                sat_late += 1
        mujoco.mj_step(model, data)

    s_gt, _ = ctrl.extract_state(data)
    assert abs(np.rad2deg(s_gt[2])) < 0.5, f"Supported +10 deg did not recover upright: {np.rad2deg(s_gt[2]):.3f} deg"
    assert sat_late == 0, f"Unexpected late saturation after recovery: {sat_late} steps"
    print(f"   Supported +10 deg (|acc0|={acc_sup_norm:.2f} m/s^2): early_sat={sat_early}/2000, late_sat={sat_late}/3000, final_gt_err={np.rad2deg(s_gt[2]):+.3f} deg")
    print("   PASS")


def main() -> int:
    print("=== Phase 6: Full State Estimator + LQR Integration Tests ===\n")

    test_initial_conditions()
    test_gyro_bias_rejection()
    test_30s_equilibrium()
    test_disturbance_recovery()
    test_actuator_saturation()
    test_regression_vs_ground_truth()
    test_numerical_stability()
    test_plus10deg_startup_phases()

    print("\n=== VERDICT: PASS ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())