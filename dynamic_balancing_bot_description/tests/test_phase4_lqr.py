#!/usr/bin/env python3
"""Automated Phase 4 LQR balancing tests (5s disturbances + 30s equilibrium)."""

from pathlib import Path
import sys
import numpy as np
import mujoco

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from config.lqr_config import LQRConfig
from controllers.lqr_balancer import LQRBalancer


MODEL_PATH = PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"


def reset_at_pitch_error(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cfg: LQRConfig,
    free_qpos_adr: int,
    err_deg: float,
) -> None:
    """Initialize robot upright with wheel centers on ground and given pitch error."""
    mujoco.mj_resetData(model, data)
    th0 = cfg.theta_eq_rad + np.deg2rad(err_deg)
    data.qpos[free_qpos_adr] = cfg.base_to_wheel_z_m * np.sin(th0)
    data.qpos[free_qpos_adr + 2] = cfg.wheel_radius_m + cfg.base_to_wheel_z_m * np.cos(th0)
    data.qpos[free_qpos_adr + 3 : free_qpos_adr + 7] = [np.cos(th0 / 2.0), 0.0, np.sin(th0 / 2.0), 0.0]
    mujoco.mj_forward(model, data)


def run_episode(
    init_deg: float,
    duration_s: float,
    use_analytical_baseline: bool = False,
) -> dict:
    """Run closed-loop simulation and collect performance & saturation metrics."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg, use_analytical_baseline=use_analytical_baseline)

    reset_at_pitch_error(model, data, cfg, ctrl.free_qpos_adr, init_deg)
    steps = int(round(duration_s / model.opt.timestep))

    err_deg_hist = np.zeros(steps)
    x_hist = np.zeros(steps)
    max_w_tau = 0.0
    max_l_tau = 0.0
    w_sat = False
    l_sat = False
    upright = True

    for i in range(steps):
        tel = ctrl.apply_control(data)
        err_deg = float(np.rad2deg(tel.pitch_err_rad))
        err_deg_hist[i] = err_deg
        x_hist[i] = tel.x_m
        max_w_tau = max(max_w_tau, abs(tel.wheel_tau_cmd_nm))
        max_l_tau = max(max_l_tau, abs(tel.max_leg_tau_cmd_nm))
        w_sat = w_sat or tel.wheel_saturated
        l_sat = l_sat or tel.leg_saturated
        if abs(err_deg) > 45.0:
            upright = False
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), "NaN/Inf detected"

    # Settling time to within ±0.5 deg of zero error
    idx_out = np.where(np.abs(err_deg_hist) > 0.5)[0]
    t_settle = float((idx_out[-1] + 1) * model.opt.timestep) if len(idx_out) > 0 else 0.0

    return {
        "init_deg": init_deg,
        "duration_s": duration_s,
        "max_abs_err_deg": round(float(np.max(np.abs(err_deg_hist))), 4),
        "final_err_deg": round(float(err_deg_hist[-1]), 4),
        "t_settle_0p5deg_s": round(t_settle, 3),
        "max_abs_x_m": round(float(np.max(np.abs(x_hist))), 4),
        "final_x_m": round(float(x_hist[-1]), 4),
        "max_wheel_tau_nm": round(float(max_w_tau), 4),
        "max_leg_tau_nm": round(float(max_l_tau), 4),
        "wheel_saturated": w_sat,
        "leg_saturated": l_sat,
        "upright": upright,
    }


def test_five_second_disturbances() -> list[dict]:
    """Verify all five disturbance cases (0, ±5, ±10 deg) with K_mujoco_num."""
    results = []
    for deg in (0.0, 5.0, -5.0, 10.0, -10.0):
        res = run_episode(deg, duration_s=5.0, use_analytical_baseline=False)
        assert res["upright"], f"Robot tipped over for {deg} deg: {res}"
        assert not res["wheel_saturated"], f"Wheel torque saturated for {deg} deg: {res}"
        assert not res["leg_saturated"], f"Leg torque saturated for {deg} deg: {res}"
        assert abs(res["final_err_deg"]) < 0.1, f"Final pitch error too large for {deg} deg: {res}"
        assert abs(res["final_x_m"]) < 0.02, f"Final x drift too large for {deg} deg: {res}"
        results.append(res)
    return results


def test_thirty_second_equilibrium() -> dict:
    """Verify 30-second continuous balancing from equilibrium pose."""
    res = run_episode(0.0, duration_s=30.0, use_analytical_baseline=False)
    assert res["upright"], f"Robot tipped over in 30s test: {res}"
    assert not res["wheel_saturated"] and not res["leg_saturated"], f"Saturation in 30s test: {res}"
    assert abs(res["final_err_deg"]) < 0.05, f"30s final pitch error too large: {res}"
    assert abs(res["final_x_m"]) < 0.01, f"30s final x drift too large: {res}"
    return res


def main() -> int:
    print("=== Phase 4 Automated LQR Tests (K_mujoco_num + Leg PD/FF) ===")
    dist_results = test_five_second_disturbances()
    for r in dist_results:
        print(f"  5s ({r['init_deg']:+5.1f} deg): {r}")

    eq_30s = test_thirty_second_equilibrium()
    print(f"\n  30s ( +0.0 deg): {eq_30s}")

    print("\nVERDICT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
