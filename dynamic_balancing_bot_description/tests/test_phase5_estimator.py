#!/usr/bin/env python3
"""Automated Phase 5.1 State Estimator & Closed-Loop LQR tests."""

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
    mujoco.mj_sensorPos(model, data)
    mujoco.mj_sensorVel(model, data)


def test_stationary_and_init_tilt() -> None:
    """Verify estimator initializes accurately at 0, ±5, ±10 deg when static."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)

    for deg in (0.0, 5.0, -5.0, 10.0, -10.0):
        est = StateEstimator(model, config=cfg)
        init_robot(model, data, cfg, ctrl.free_qpos_adr, deg)
        # Populate static proper acceleration (qvel=0, qacc=0)
        data.qvel[:] = 0.0
        data.qacc[:] = 0.0
        mujoco.mj_rnePostConstraint(model, data)
        mujoco.mj_sensorAcc(model, data)
        est.reset(data)
        s = est.update(data)
        err_deg = abs(np.rad2deg(s.pitch_err_rad) - deg)
        assert err_deg < 0.05, f"Init tilt {deg} deg failed: got {np.rad2deg(s.pitch_err_rad):.3f} deg"


def test_acc_gating() -> None:
    """Verify accelerometer correction is gated during high linear acceleration."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg)

    init_robot(model, data, cfg, ctrl.free_qpos_adr, 0.0)
    est.reset(data)

    # Inject large linear acceleration spike into imu_acc
    acc_adr = model.sensor_adr[est.imu_acc_id]
    data.sensordata[acc_adr : acc_adr + 3] = [15.0, 0.0, 9.81]
    s = est.update(data)
    assert s.acc_gated, "Expected accelerometer update to be gated during high linear acceleration"
    assert abs(s.pitch_err_rad) < 0.01, "Gated spike corrupted pitch estimate"


def test_odometry_forward_backward_and_legs() -> None:
    """Verify forward/backward wheel odometry and hip/knee/pitch kinematic chain."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg)

    init_robot(model, data, cfg, ctrl.free_qpos_adr, 0.0)
    est.reset(data)

    def jnt_adr(name: str) -> tuple[int, int]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])

    wr_q, wr_v = jnt_adr("wheel_joint_R")
    wl_q, wl_v = jnt_adr("wheel_joint_L")
    hr_q, hr_v = jnt_adr("hip_R")
    kr_q, kr_v = jnt_adr("knee_R")
    hl_q, hl_v = jnt_adr("hip_L")
    kl_q, kl_v = jnt_adr("knee_L")

    # 1. Forward (+10 rad) & backward (-10 rad)
    data.qpos[wr_q] = 10.0; data.qpos[wl_q] = 10.0
    data.qvel[wr_v] = 5.0;  data.qvel[wl_v] = 5.0
    mujoco.mj_forward(model, data); mujoco.mj_sensorPos(model, data); mujoco.mj_sensorVel(model, data)
    s_fwd = est.update(data)
    assert abs(s_fwd.x_m - 0.35) < 1e-5 and abs(s_fwd.x_dot_mps - 0.175) < 1e-5

    data.qpos[wr_q] = -10.0; data.qpos[wl_q] = -10.0
    data.qvel[wr_v] = -5.0;  data.qvel[wl_v] = -5.0
    mujoco.mj_forward(model, data); mujoco.mj_sensorPos(model, data); mujoco.mj_sensorVel(model, data)
    s_bwd = est.update(data)
    assert abs(s_bwd.x_m - (-0.35)) < 1e-5 and abs(s_bwd.x_dot_mps - (-0.175)) < 1e-5

    # 2. Leg joint contribution (hip + knee = +1.0 rad on both sides, wheel_joint = 0)
    data.qpos[wr_q] = 0.0; data.qpos[wl_q] = 0.0
    data.qvel[wr_v] = 0.0; data.qvel[wl_v] = 0.0
    data.qpos[hr_q] = 0.4; data.qpos[kr_q] = 0.6
    data.qpos[hl_q] = 0.4; data.qpos[kl_q] = 0.6
    data.qvel[hr_v] = 1.0; data.qvel[kr_v] = 2.0
    data.qvel[hl_v] = 1.0; data.qvel[kl_v] = 2.0
    mujoco.mj_forward(model, data); mujoco.mj_sensorPos(model, data); mujoco.mj_sensorVel(model, data)
    s_leg = est.update(data)
    assert abs(s_leg.x_m - 0.035) < 1e-4, f"Expected leg contribution 0.035 m, got {s_leg.x_m}"
    assert abs(s_leg.x_dot_mps - 0.105) < 1e-4, f"Expected leg vel contribution 0.105 m/s, got {s_leg.x_dot_mps}"


def run_closed_loop_episode(
    init_deg: float,
    duration_s: float,
    gyro_bias_rps: float = 0.0,
) -> dict:
    """Run closed-loop LQR using ONLY StateEstimator outputs (ground truth for logging only)."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    est = StateEstimator(model, config=cfg, gyro_bias_override_rps=gyro_bias_rps)

    init_robot(model, data, cfg, ctrl.free_qpos_adr, init_deg)
    est.reset(data)

    steps = int(round(duration_s / model.opt.timestep))
    gt_pitch_err = np.zeros(steps)
    est_pitch_err = np.zeros(steps)
    gt_x = np.zeros(steps)
    est_x = np.zeros(steps)
    gt_xd = np.zeros(steps)
    est_xd = np.zeros(steps)

    max_w_tau = 0.0
    max_l_tau = 0.0
    upright = True

    for i in range(steps):
        mujoco.mj_sensorPos(model, data)
        mujoco.mj_sensorVel(model, data)
        s_est = est.update(data)

        # Control computed strictly from estimated state
        s_vec = np.array([s_est.x_m, s_est.x_dot_mps, s_est.pitch_err_rad, s_est.pitch_rate_rps])
        tau_w = float(np.clip(0.5 * float(-np.dot(ctrl.K, s_vec)), -cfg.wheel_torque_limit_nm, cfg.wheel_torque_limit_nm))
        data.ctrl[ctrl.wr_act_id] = tau_w
        data.ctrl[ctrl.wl_act_id] = tau_w
        max_w_tau = max(max_w_tau, abs(tau_w))

        for aid, qadr, vadr, ff in ctrl.leg_channels:
            tl = float(np.clip(-cfg.leg_kp * data.qpos[qadr] - cfg.leg_kd * data.qvel[vadr] + ff,
                               -cfg.leg_torque_limit_nm, cfg.leg_torque_limit_nm))
            data.ctrl[aid] = tl
            max_l_tau = max(max_l_tau, abs(tl))

        # Log ground truth for validation only
        s_gt, _ = ctrl.extract_state(data)
        gt_pitch_err[i] = np.rad2deg(s_gt[2])
        est_pitch_err[i] = np.rad2deg(s_est.pitch_err_rad)
        gt_x[i] = s_gt[0]
        est_x[i] = s_est.x_m
        gt_xd[i] = s_gt[1]
        est_xd[i] = s_est.x_dot_mps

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
        "x_est_rmse_m": round(float(np.sqrt(np.mean((est_x - gt_x) ** 2))), 5),
        "xd_est_rmse_mps": round(float(np.sqrt(np.mean((est_xd - gt_xd) ** 2))), 5),
        "final_bias_est_rps": round(float(s_est.gyro_bias_rps), 5),
        "max_wheel_tau_nm": round(float(max_w_tau), 4),
        "max_leg_tau_nm": round(float(max_l_tau), 4),
    }


def main() -> int:
    print("=== Phase 5.1 State Estimator & Closed-Loop LQR Tests ===\n")

    print("1. Static initialization at 0, ±5, ±10 deg...")
    test_stationary_and_init_tilt()
    print("   PASS")

    print("2. Accelerometer gating under linear acceleration...")
    test_acc_gating()
    print("   PASS")

    print("3. Full-chain wheel odometry (forward, backward, leg joints)...")
    test_odometry_forward_backward_and_legs()
    print("   PASS")

    print("\n4. Closed-loop LQR driven ONLY by StateEstimator (5s disturbances):")
    for deg in (0.0, 5.0, -5.0, 10.0, -10.0):
        res = run_closed_loop_episode(deg, 5.0)
        print(f"   {deg:+5.1f} deg: {res}")
        assert res["upright"], f"Tipped over at {deg} deg"
        assert abs(res["final_gt_pitch_err_deg"]) < 0.5, f"Did not converge at {deg} deg"

    print("\n5. Gyro bias rejection (0.01 rad/s, 5s & 30s):")
    r5 = run_closed_loop_episode(0.0, 5.0, gyro_bias_rps=0.01)
    print(f"   5s  (bias=0.01): {r5}")
    assert r5["upright"] and abs(r5["final_gt_pitch_err_deg"]) < 0.1

    r30 = run_closed_loop_episode(0.0, 30.0, gyro_bias_rps=0.01)
    print(f"   30s (bias=0.01): {r30}")
    assert r30["upright"] and abs(r30["final_gt_pitch_err_deg"]) < 0.05
    assert abs(r30["final_bias_est_rps"] - 0.01) < 0.002

    print("\nVERDICT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
