#!/usr/bin/env python3
"""Phase 7: Forward/Backward Locomotion Integration Tests.

Validates the cascaded control loop:
Velocity Controller -> Pitch Reference -> LQR Balancer -> Actuators -> MuJoCo physics

Tests:
1. Zero velocity: robot remains upright at theta_eq
2. Forward velocity: robot moves forward at commanded speed
3. Backward velocity: robot moves backward at commanded speed
4. Stop and return: robot decelerates and stops balanced
5. Velocity reversal: robot changes direction without falling
6. Disturbance during locomotion: robot recovers balance
7. Regression: Phase 6 balancing behavior preserved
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
from controllers.velocity_controller import VelocityController, VelocityControllerConfig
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
    velocity_profile: list[tuple[float, float]],  # [(t_start, x_dot_cmd), ...]
    duration_s: float,
    init_deg: float = 0.0,
    gyro_bias_rps: float = 0.0,
    disturbance_time_s: float = None,
    disturbance_torque_nm: float = 0.0,
    static_support: bool | None = None,
) -> dict:
    """Run closed-loop locomotion with cascaded velocity + LQR control.

    Args:
        velocity_profile: List of (time, velocity_cmd) pairs. Velocity held until next time.
        duration_s: Total simulation duration
        init_deg: Initial pitch error in degrees
        gyro_bias_rps: Injected gyro bias for estimator
        disturbance_time_s: Time to apply external disturbance torque
        disturbance_torque_nm: External disturbance torque on wheel actuators

    Returns:
        Dict with validation metrics
    """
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

    # Logging arrays
    gt_pitch_err = np.zeros(steps)
    est_pitch_err = np.zeros(steps)
    gt_pitch_rate = np.zeros(steps)
    est_pitch_rate = np.zeros(steps)
    gt_x = np.zeros(steps)
    est_x = np.zeros(steps)
    gt_xd = np.zeros(steps)
    est_xd = np.zeros(steps)
    vel_cmd_log = np.zeros(steps)
    pitch_ref_log = np.zeros(steps)
    pitch_ref_offset_log = np.zeros(steps)

    max_w_tau = 0.0
    max_l_tau = 0.0
    upright = True
    wheel_saturated = False
    leg_saturated = False

    disturbance_step = None
    if disturbance_time_s is not None:
        disturbance_step = int(round(disturbance_time_s / dt))

    # Parse velocity profile
    vel_profile_idx = 0
    current_vel_cmd = 0.0

    for i in range(steps):
        t = i * dt

        # Update velocity command from profile
        while vel_profile_idx + 1 < len(velocity_profile) and velocity_profile[vel_profile_idx + 1][0] <= t:
            vel_profile_idx += 1
        current_vel_cmd = velocity_profile[vel_profile_idx][1]
        vel_ctrl.set_velocity_command(current_vel_cmd)

        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        mujoco.mj_sensorPos(model, data)
        mujoco.mj_sensorVel(model, data)

        # Get estimated state from sensors
        est_state = est.update(data)

        # Outer loop: velocity controller -> pitch reference
        pitch_ref, vel_tel = vel_ctrl.update(est_state, dt)

        # Inner loop: LQR balancer tracks pitch reference from estimated state
        tel = ctrl.apply_control_from_estimate(data, est_state, pitch_ref_rad=pitch_ref)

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
        gt_pitch_err[i] = np.rad2deg(s_gt[2])  # pitch - theta_eq
        est_pitch_err[i] = np.rad2deg(vel_tel.pitch_err_rad)  # pitch - pitch_ref
        gt_x[i] = s_gt[0]
        est_x[i] = est_state.x_m
        gt_xd[i] = s_gt[1]
        est_xd[i] = est_state.x_dot_mps
        gt_pitch_rate[i] = np.rad2deg(s_gt[3])
        est_pitch_rate[i] = np.rad2deg(est_state.pitch_rate_rps)
        vel_cmd_log[i] = current_vel_cmd
        pitch_ref_log[i] = np.rad2deg(vel_tel.pitch_ref_rad)
        pitch_ref_offset_log[i] = np.rad2deg(vel_tel.pitch_ref_offset_rad)

        if abs(s_gt[2]) > np.deg2rad(45.0):
            upright = False

        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), "NaN/Inf detected"

    return {
        "duration_s": duration_s,
        "init_deg": init_deg,
        "gyro_bias_rps": gyro_bias_rps,
        "upright": upright,
        "final_gt_pitch_err_deg": round(float(gt_pitch_err[-1]), 4),
        "final_est_pitch_err_deg": round(float(est_pitch_err[-1]), 4),
        "max_abs_gt_pitch_err_deg": round(float(np.max(np.abs(gt_pitch_err))), 4),
        "max_abs_est_pitch_err_deg": round(float(np.max(np.abs(est_pitch_err))), 4),
        "gt_pitch_err_rmse_deg": round(float(np.sqrt(np.mean(gt_pitch_err**2))), 4),
        "est_pitch_err_rmse_deg": round(float(np.sqrt(np.mean(est_pitch_err**2))), 4),
        "x_est_rmse_m": round(float(np.sqrt(np.mean((est_x - gt_x)**2))), 5),
        "xd_est_rmse_mps": round(float(np.sqrt(np.mean((est_xd - gt_xd)**2))), 5),
        "final_gt_x_m": round(float(gt_x[-1]), 4),
        "final_gt_xd_mps": round(float(gt_xd[-1]), 4),
        "final_est_x_m": round(float(est_x[-1]), 4),
        "final_est_xd_mps": round(float(est_xd[-1]), 4),
        "final_bias_est_rps": round(float(est_state.gyro_bias_rps), 5),
        "max_wheel_tau_nm": round(float(max_w_tau), 4),
        "max_leg_tau_nm": round(float(max_l_tau), 4),
        "wheel_saturated": wheel_saturated,
        "leg_saturated": leg_saturated,
        "pitch_ref_offset_max_deg": round(float(np.max(np.abs(pitch_ref_offset_log))), 4),
        "time": np.arange(steps) * dt,
        "gt_x": gt_x,
        "gt_xd": gt_xd,
        "est_x": est_x,
        "est_xd": est_xd,
        "vel_cmd": vel_cmd_log,
        "pitch_ref": pitch_ref_log,
        "gt_pitch_err": gt_pitch_err,
    }


def test_zero_velocity() -> None:
    """Test 1: Zero velocity command - robot remains upright at theta_eq."""
    print("1. Testing zero velocity hold (stand still)...")

    # Constant zero velocity for 10s
    velocity_profile = [(0.0, 0.0)]
    res = run_locomotion_test(velocity_profile, 10.0)

    print(f"   10s zero velocity: upright={res['upright']}, "
          f"final_gt_err={res['final_gt_pitch_err_deg']:.3f}°, "
          f"final_x={res['final_gt_x_m']:.4f}m, "
          f"final_xd={res['final_gt_xd_mps']:.4f}m/s, "
          f"max_pitch_ref_offset={res['pitch_ref_offset_max_deg']:.3f}°")

    assert res["upright"], "Robot tipped over at zero velocity"
    assert abs(res["final_gt_pitch_err_deg"]) < 0.1, f"Did not stay at theta_eq: {res['final_gt_pitch_err_deg']:.3f}°"
    assert abs(res["final_gt_xd_mps"]) < 0.01, f"Drift velocity: {res['final_gt_xd_mps']:.4f} m/s"
    assert res["pitch_ref_offset_max_deg"] < 1.0, "Pitch reference offset too large in zero-vel mode"

    print("   PASS")


def test_forward_locomotion() -> None:
    """Test 2: Forward velocity command - robot moves forward."""
    print("2. Testing forward locomotion...")

    # Accelerate to 0.1 m/s, hold, then decelerate
    velocity_profile = [
        (0.0, 0.0),
        (1.0, 0.1),   # Command 0.1 m/s forward
        (5.0, 0.1),   # Hold
        (8.0, 0.0),   # Stop
    ]
    res = run_locomotion_test(velocity_profile, 10.0)

    # Check forward movement
    distance = res["final_gt_x_m"]
    avg_vel = distance / res["duration_s"]

    print(f"   Forward: upright={res['upright']}, "
          f"distance={distance:.3f}m, avg_vel={avg_vel:.3f}m/s, "
          f"max_pitch_ref_offset={res['pitch_ref_offset_max_deg']:.3f}°, "
          f"max_wheel_tau={res['max_wheel_tau_nm']:.3f}Nm")

    assert res["upright"], "Robot tipped over during forward locomotion"
    assert distance > 0.3, f"Did not move forward enough: {distance:.3f}m"
    assert avg_vel > 0.03, f"Average velocity too low: {avg_vel:.4f} m/s"
    assert res["max_wheel_tau_nm"] < 1.0, "Wheel torque limit exceeded"
    assert res["pitch_ref_offset_max_deg"] > 1.0, "Pitch reference didn't lean forward"
    assert res["pitch_ref_offset_max_deg"] < 25.0, "Pitch reference offset too large"

    print("   PASS")


def test_backward_locomotion() -> None:
    """Test 3: Backward velocity command - robot moves backward."""
    print("3. Testing backward locomotion...")

    velocity_profile = [
        (0.0, 0.0),
        (1.0, -0.1),  # Command 0.1 m/s backward
        (5.0, -0.1),  # Hold
        (8.0, 0.0),   # Stop
    ]
    res = run_locomotion_test(velocity_profile, 10.0)

    distance = res["final_gt_x_m"]
    avg_vel = distance / res["duration_s"]

    print(f"   Backward: upright={res['upright']}, "
          f"distance={distance:.3f}m, avg_vel={avg_vel:.3f}m/s, "
          f"max_pitch_ref_offset={res['pitch_ref_offset_max_deg']:.3f}°")

    assert res["upright"], "Robot tipped over during backward locomotion"
    assert distance < -0.3, f"Did not move backward enough: {distance:.3f}m"
    assert avg_vel < -0.03, f"Average velocity too high (not negative enough): {avg_vel:.4f} m/s"
    assert res["max_wheel_tau_nm"] < 1.0, "Wheel torque limit exceeded"
    assert res["pitch_ref_offset_max_deg"] > 1.0, "Pitch reference didn't lean backward"
    assert res["pitch_ref_offset_max_deg"] < 25.0, "Pitch reference offset too large"

    print("   PASS")


def test_stop_and_return() -> None:
    """Test 4: Move forward, then stop and return to balanced standstill."""
    print("4. Testing stop and return to standstill...")

    velocity_profile = [
        (0.0, 0.0),
        (1.0, 0.15),  # Move forward
        (4.0, 0.15),
        (5.0, 0.0),   # Stop
    ]
    res = run_locomotion_test(velocity_profile, 10.0)

    print(f"   Stop & return: upright={res['upright']}, "
          f"final_x={res['final_gt_x_m']:.3f}m, "
          f"final_xd={res['final_gt_xd_mps']:.4f}m/s, "
          f"final_gt_err={res['final_gt_pitch_err_deg']:.3f}°")

    assert res["upright"], "Robot tipped over during stop"
    assert abs(res["final_gt_xd_mps"]) < 0.01, f"Did not stop: {res['final_gt_xd_mps']:.4f} m/s"
    assert abs(res["final_gt_pitch_err_deg"]) < 0.1, f"Did not return to theta_eq: {res['final_gt_pitch_err_deg']:.3f}°"

    print("   PASS")


def test_velocity_reversal() -> None:
    """Test 5: Velocity command reversal - forward to backward without falling."""
    print("5. Testing velocity reversal (forward to backward)...")

    velocity_profile = [
        (0.0, 0.0),
        (1.0, 0.1),   # Forward
        (3.0, 0.1),
        (4.0, -0.1),  # Reverse to backward
        (6.0, -0.1),
        (7.0, 0.0),   # Stop
    ]
    res = run_locomotion_test(velocity_profile, 10.0)

    print(f"   Reversal: upright={res['upright']}, "
          f"final_x={res['final_gt_x_m']:.3f}m, "
          f"final_xd={res['final_gt_xd_mps']:.4f}m/s, "
          f"max_pitch_err={res['max_abs_gt_pitch_err_deg']:.3f}°")

    assert res["upright"], "Robot tipped over during velocity reversal"
    assert abs(res["final_gt_xd_mps"]) < 0.01, f"Did not stop after reversal: {res['final_gt_xd_mps']:.4f} m/s"
    assert abs(res["final_gt_pitch_err_deg"]) < 0.1, f"Did not return to theta_eq: {res['final_gt_pitch_err_deg']:.3f}°"
    assert res["max_abs_gt_pitch_err_deg"] < 10.0, "Pitch error too large during reversal"

    print("   PASS")


def test_disturbance_during_locomotion() -> None:
    """Test 6: Disturbance recovery during locomotion."""
    print("6. Testing disturbance recovery during locomotion...")

    velocity_profile = [
        (0.0, 0.0),
        (1.0, 0.1),   # Forward
    ]
    # Apply 0.3 Nm disturbance at 3s
    res = run_locomotion_test(
        velocity_profile, 8.0,
        disturbance_time_s=3.0,
        disturbance_torque_nm=0.3
    )

    print(f"   Disturbance @3s (0.3Nm): upright={res['upright']}, "
          f"max_gt_err={res['max_abs_gt_pitch_err_deg']:.3f}°, "
          f"final_gt_err={res['final_gt_pitch_err_deg']:.3f}°, "
          f"final_xd={res['final_gt_xd_mps']:.3f}m/s")

    assert res["upright"], "Robot tipped over during disturbance"
    assert abs(res["final_gt_pitch_err_deg"]) < 0.1, "Did not recover from disturbance"
    # Velocity should still be roughly maintained after recovery
    assert res["final_gt_xd_mps"] > 0.05, f"Velocity not maintained after disturbance: {res['final_gt_xd_mps']:.3f} m/s"

    print("   PASS")


def test_phase6_regression() -> None:
    """Test 7: Regression - Phase 6 balancing behavior preserved at zero velocity."""
    print("7. Testing Phase 6 regression (balancing at zero velocity)...")

    # Test same initial conditions as Phase 6
    for deg in (0.0, 5.0, -5.0, 10.0, -10.0):
        velocity_profile = [(0.0, 0.0)]
        static_support = abs(deg) >= 10.0
        res = run_locomotion_test(velocity_profile, 5.0, init_deg=deg, static_support=static_support)

        print(f"   {deg:+5.1f} deg: upright={res['upright']}, "
              f"final_gt_err={res['final_gt_pitch_err_deg']:.3f}°, "
              f"pitch_RMSE={res['gt_pitch_err_rmse_deg']:.3f}°")

        assert res["upright"], f"Regression: Tipped over at {deg} deg"
        assert abs(res["final_gt_pitch_err_deg"]) < 0.5, f"Regression: Did not converge at {deg} deg"

    print("   PASS")


def test_numerical_stability_locomotion() -> None:
    """Test 8: Numerical stability over longer locomotion."""
    print("8. Testing numerical stability (30s locomotion)...")

    velocity_profile = [
        (0.0, 0.0),
        (2.0, 0.1),
        (10.0, -0.1),
        (20.0, 0.1),
        (28.0, 0.0),
    ]
    res = run_locomotion_test(velocity_profile, 30.0)

    print(f"   30s locomotion: upright={res['upright']}, "
          f"final_gt_err={res['final_gt_pitch_err_deg']:.4f}°, "
          f"final_xd={res['final_gt_xd_mps']:.4f}m/s, "
          f"no NaN/Inf")

    assert res["upright"], "Numerical instability detected"
    assert abs(res["final_gt_pitch_err_deg"]) < 0.1, "Did not return to theta_eq"

    print("   PASS")


def main() -> int:
    print("=== Phase 7: Forward/Backward Locomotion Integration Tests ===\n")

    test_zero_velocity()
    test_forward_locomotion()
    test_backward_locomotion()
    test_stop_and_return()
    test_velocity_reversal()
    test_disturbance_during_locomotion()
    test_phase6_regression()
    test_numerical_stability_locomotion()

    print("\n=== VERDICT: PASS ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())