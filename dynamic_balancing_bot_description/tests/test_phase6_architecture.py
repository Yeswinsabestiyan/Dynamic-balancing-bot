#!/usr/bin/env python3
"""Phase 6: Architecture and Regression Tests.

Verifies:
1. No ground-truth leakage into operational controller
2. StateEstimator and LQRBalancer are properly decoupled
3. Phase 4 baseline behavior preserved
4. Phase 5 estimator behavior preserved
5. Interface contracts maintained
"""

from pathlib import Path
import sys
import inspect
import numpy as np
import mujoco

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from config.lqr_config import LQRConfig
from controllers.lqr_balancer import LQRBalancer, ControlTelemetry
from estimators.state_estimator import StateEstimator, EstimatedState


def test_no_ground_truth_leakage() -> None:
    """Verify apply_control_from_estimate doesn't use ground truth."""
    print("1. Verifying no ground-truth leakage in apply_control_from_estimate...")

    model = mujoco.MjModel.from_xml_path(str(PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg)

    # Get source code of apply_control_from_estimate
    source = inspect.getsource(ctrl.apply_control_from_estimate)

    # Check that ground-truth state accessors are NOT called in the operational method
    for forbidden in ("extract_state", "data.qpos", "data.qvel", "data.xpos", "data.xvel", "mj_objectVelocity"):
        assert forbidden not in source, f"apply_control_from_estimate uses {forbidden} (ground truth leak!)"

    # Check that it uses simulated sensor data for leg PD and est for LQR
    assert "data.sensordata" in source, "apply_control_from_estimate doesn't read data.sensordata for leg PD"
    assert "est.x_m" in source, "Doesn't use est.x_m"
    assert "est.x_dot_mps" in source, "Doesn't use est.x_dot_mps"
    assert "est.pitch_err_rad" in source, "Doesn't use est.pitch_err_rad"
    assert "est.pitch_rate_rps" in source, "Doesn't use est.pitch_rate_rps"

    # Runtime proof: corrupt qpos/qvel while keeping sensordata fixed -> ctrl output must be identical
    mujoco.mj_forward(model, data)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    mujoco.mj_sensorPos(model, data)
    mujoco.mj_sensorVel(model, data)
    est.reset(data)
    est_state = est.update(data)
    ctrl.apply_control_from_estimate(data, est_state)
    ctrl_ref = data.ctrl.copy()

    data.qpos[:] = 0.99
    data.qvel[:] = -12.3
    data.xpos[:] = 4.56
    ctrl.apply_control_from_estimate(data, est_state)
    assert np.allclose(data.ctrl, ctrl_ref), "Control output changed when qpos/qvel/xpos were corrupted!"

    print("   PASS: No ground truth leakage detected")


def test_interface_contracts() -> None:
    """Verify interface contracts are maintained."""
    print("2. Verifying interface contracts...")

    model = mujoco.MjModel.from_xml_path(str(PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg)

    # Test EstimatedState has required fields
    est_state = est.update(data)
    assert hasattr(est_state, 'x_m'), "EstimatedState missing x_m"
    assert hasattr(est_state, 'x_dot_mps'), "EstimatedState missing x_dot_mps"
    assert hasattr(est_state, 'pitch_err_rad'), "EstimatedState missing pitch_err_rad"
    assert hasattr(est_state, 'pitch_rate_rps'), "EstimatedState missing pitch_rate_rps"
    assert hasattr(est_state, 'gyro_bias_rps'), "EstimatedState missing gyro_bias_rps"
    assert hasattr(est_state, 'acc_gated'), "EstimatedState missing acc_gated"

    # Test ControlTelemetry has required fields
    tel = ctrl.apply_control(data)
    assert hasattr(tel, 'x_m'), "ControlTelemetry missing x_m"
    assert hasattr(tel, 'x_dot_mps'), "ControlTelemetry missing x_dot_mps"
    assert hasattr(tel, 'pitch_rad'), "ControlTelemetry missing pitch_rad"
    assert hasattr(tel, 'pitch_err_rad'), "ControlTelemetry missing pitch_err_rad"
    assert hasattr(tel, 'pitch_rate_rps'), "ControlTelemetry missing pitch_rate_rps"
    assert hasattr(tel, 'wheel_tau_raw_nm'), "ControlTelemetry missing wheel_tau_raw_nm"
    assert hasattr(tel, 'wheel_tau_cmd_nm'), "ControlTelemetry missing wheel_tau_cmd_nm"
    assert hasattr(tel, 'wheel_saturated'), "ControlTelemetry missing wheel_saturated"

    # Test apply_control_from_estimate returns ControlTelemetry
    est.reset(data)
    est_state = est.update(data)
    tel2 = ctrl.apply_control_from_estimate(data, est_state)
    assert isinstance(tel2, ControlTelemetry), "apply_control_from_estimate doesn't return ControlTelemetry"

    print("   PASS: Interface contracts maintained")


def test_phase4_baseline_preserved() -> None:
    """Verify Phase 4 baseline behavior is unchanged."""
    print("3. Verifying Phase 4 baseline preserved...")

    model = mujoco.MjModel.from_xml_path(str(PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)

    # Initialize upright
    th0 = cfg.theta_eq_rad
    data.qpos[ctrl.free_qpos_adr] = cfg.base_to_wheel_z_m * np.sin(th0)
    data.qpos[ctrl.free_qpos_adr + 2] = cfg.wheel_radius_m + cfg.base_to_wheel_z_m * np.cos(th0)
    data.qpos[ctrl.free_qpos_adr + 3 : ctrl.free_qpos_adr + 7] = [
        np.cos(th0 / 2.0), 0.0, np.sin(th0 / 2.0), 0.0
    ]
    mujoco.mj_forward(model, data)

    # Run for a few steps
    for _ in range(10):
        mujoco.mj_sensorPos(model, data)
        mujoco.mj_sensorVel(model, data)
        tel = ctrl.apply_control(data)
        mujoco.mj_step(model, data)

    # Verify control outputs are reasonable
    assert abs(tel.wheel_tau_cmd_nm) < cfg.wheel_torque_limit_nm + 1e-6
    assert tel.max_leg_tau_cmd_nm < cfg.leg_torque_limit_nm + 1e-6
    assert not np.any(np.isnan(data.qpos))
    assert not np.any(np.isnan(data.qvel))

    print("   PASS: Phase 4 baseline preserved")


def test_phase5_estimator_preserved() -> None:
    """Verify Phase 5 estimator behavior is unchanged."""
    print("4. Verifying Phase 5 estimator preserved...")

    model = mujoco.MjModel.from_xml_path(str(PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg)

    # Initialize upright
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
    est_state = est.update(data)

    # At equilibrium, pitch error should be near zero
    assert abs(est_state.pitch_err_rad) < 0.01, f"Pitch err at equilibrium: {np.rad2deg(est_state.pitch_err_rad):.3f}°"
    assert abs(est_state.pitch_rate_rps) < 0.01
    assert abs(est_state.x_m) < 0.01
    assert abs(est_state.x_dot_mps) < 0.01

    # Test accelerometer gating
    acc_adr = model.sensor_adr[est.imu_acc_id]
    data.sensordata[acc_adr : acc_adr + 3] = [15.0, 0.0, 9.81]
    est_state2 = est.update(data)
    assert est_state2.acc_gated, "Accelerometer gating not working"

    print("   PASS: Phase 5 estimator preserved")


def test_decoupled_modules() -> None:
    """Verify StateEstimator and LQRBalancer can be used independently."""
    print("5. Verifying modules are decoupled...")

    model = mujoco.MjModel.from_xml_path(str(PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"))
    data = mujoco.MjData(model)
    cfg = LQRConfig()

    # Use estimator alone
    est = StateEstimator(model, config=cfg)
    est.reset(data)
    est_state = est.update(data)
    assert est_state is not None

    # Use controller alone (ground truth)
    ctrl = LQRBalancer(model, config=cfg)
    tel = ctrl.apply_control(data)
    assert tel is not None

    # Use together with new interface
    ctrl2 = LQRBalancer(model, config=cfg)
    est2 = StateEstimator(model, config=cfg)
    est2.reset(data)
    est_state2 = est2.update(data)
    tel2 = ctrl2.apply_control_from_estimate(data, est_state2)
    assert tel2 is not None

    print("   PASS: Modules are decoupled")


def test_closed_loop_integration() -> None:
    """Verify closed-loop integration works end-to-end."""
    print("6. Verifying closed-loop integration...")

    model = mujoco.MjModel.from_xml_path(str(PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg)

    # Initialize with 5 deg error
    th0 = cfg.theta_eq_rad + np.deg2rad(5.0)
    data.qpos[ctrl.free_qpos_adr] = cfg.base_to_wheel_z_m * np.sin(th0)
    data.qpos[ctrl.free_qpos_adr + 2] = cfg.wheel_radius_m + cfg.base_to_wheel_z_m * np.cos(th0)
    data.qpos[ctrl.free_qpos_adr + 3 : ctrl.free_qpos_adr + 7] = [
        np.cos(th0 / 2.0), 0.0, np.sin(th0 / 2.0), 0.0
    ]
    mujoco.mj_forward(model, data)
    est.reset(data)

    # Run closed loop for 5 seconds (enough for convergence)
    for i in range(int(5.0 / model.opt.timestep)):
        mujoco.mj_sensorPos(model, data)
        mujoco.mj_sensorVel(model, data)

        est_state = est.update(data)
        tel = ctrl.apply_control_from_estimate(data, est_state)

        mujoco.mj_step(model, data)

        # Should not have NaN
        assert np.all(np.isfinite(data.qpos)), f"NaN in qpos at step {i}"
        assert np.all(np.isfinite(data.qvel)), f"NaN in qvel at step {i}"

        # Should remain upright
        s_gt, _ = ctrl.extract_state(data)
        assert abs(s_gt[2]) < np.deg2rad(45.0), f"Tipped over at step {i}"

    # Should have converged near upright
    s_gt, _ = ctrl.extract_state(data)
    assert abs(s_gt[2]) < np.deg2rad(1.0), f"Did not converge: {np.rad2deg(s_gt[2]):.3f}°"

    print("   PASS: Closed-loop integration works")


def test_config_consistency() -> None:
    """Verify both modules use consistent config."""
    print("7. Verifying config consistency...")

    model = mujoco.MjModel.from_xml_path(str(PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"))
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg)

    # Both should use same theta_eq
    assert ctrl.cfg.theta_eq_rad == est.cfg.theta_eq_rad
    assert ctrl.cfg.wheel_radius_m == est.cfg.wheel_radius_m

    print("   PASS: Config consistent")


def test_sensor_refresh_order() -> None:
    """Verify mj_sensorPos/mj_sensorVel refresh sensordata to latest post-step state."""
    print("8. Verifying MuJoCo sensor refresh order (no stale 1-step lag)...")

    model = mujoco.MjModel.from_xml_path(str(PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)

    th0 = cfg.theta_eq_rad + np.deg2rad(5.0)
    data.qpos[ctrl.free_qpos_adr] = cfg.base_to_wheel_z_m * np.sin(th0)
    data.qpos[ctrl.free_qpos_adr + 2] = cfg.wheel_radius_m + cfg.base_to_wheel_z_m * np.cos(th0)
    data.qpos[ctrl.free_qpos_adr + 3 : ctrl.free_qpos_adr + 7] = [
        np.cos(th0 / 2.0), 0.0, np.sin(th0 / 2.0), 0.0
    ]
    mujoco.mj_forward(model, data)

    gyro_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
    wr_vel_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wheel_R_vel")]
    wr_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wheel_joint_R")
    wr_dof = int(model.jnt_dofadr[wr_jid])

    # Step 20 ms with torque to build non-zero velocities
    data.ctrl[ctrl.wr_act_id] = 0.2
    data.ctrl[ctrl.wl_act_id] = 0.2
    for _ in range(20):
        mujoco.mj_step(model, data)

    # Immediately after mj_step, sensordata lags qvel unless mj_sensorVel is called
    stale_wr_vel = float(data.sensordata[wr_vel_adr])
    true_wr_vel = float(data.qvel[wr_dof])
    assert abs(stale_wr_vel - true_wr_vel) > 1e-4, "Expected mj_step sensordata to lag qvel before refresh"

    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    mujoco.mj_sensorPos(model, data)
    mujoco.mj_sensorVel(model, data)
    fresh_wr_vel = float(data.sensordata[wr_vel_adr])
    fresh_gyro_y = float(data.sensordata[gyro_adr + 1])
    assert abs(fresh_wr_vel - true_wr_vel) < 1e-12, "mj_sensorVel did not refresh wheel_R_vel"
    assert abs(fresh_gyro_y - float(data.qvel[4])) < 1e-12, "mj_sensorVel did not refresh imu_gyro"

    print("   PASS: Sensor refresh order verified")


def main() -> int:
    print("=== Phase 6: Architecture & Regression Tests ===\n")

    test_no_ground_truth_leakage()
    test_interface_contracts()
    test_phase4_baseline_preserved()
    test_phase5_estimator_preserved()
    test_decoupled_modules()
    test_closed_loop_integration()
    test_config_consistency()
    test_sensor_refresh_order()

    print("\n=== VERDICT: PASS ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())