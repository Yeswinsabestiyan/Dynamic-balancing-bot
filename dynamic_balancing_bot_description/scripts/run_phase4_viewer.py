#!/usr/bin/env python3
"""Run Phase 4 LQR balancer in the live MuJoCo viewer and save screenshots."""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
import mujoco

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from config.lqr_config import LQRConfig
from controllers.lqr_balancer import LQRBalancer


MODEL_PATH = PKG_ROOT / "mjcf" / "dynamic_balancing_bot.xml"
OUT_DIR = PKG_ROOT / "docs" / "screenshots"


def _save_png(rgb: np.ndarray, path: Path) -> None:
    try:
        from PIL import Image
        Image.fromarray(rgb).save(path)
    except ImportError:
        import matplotlib.image as mpimg
        mpimg.imsave(path, rgb)


def init_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cfg: LQRConfig,
    free_qpos_adr: int,
    err_deg: float,
) -> None:
    mujoco.mj_resetData(model, data)
    th0 = cfg.theta_eq_rad + np.deg2rad(err_deg)
    data.qpos[free_qpos_adr] = cfg.base_to_wheel_z_m * np.sin(th0)
    data.qpos[free_qpos_adr + 2] = cfg.wheel_radius_m + cfg.base_to_wheel_z_m * np.cos(th0)
    data.qpos[free_qpos_adr + 3 : free_qpos_adr + 7] = [np.cos(th0 / 2.0), 0.0, np.sin(th0 / 2.0), 0.0]
    mujoco.mj_forward(model, data)


def capture_phase4_screenshots(init_deg: float = 10.0) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)

    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.11]
    cam.distance = 0.50
    cam.azimuth = 135.0
    cam.elevation = -15.0

    init_pose(model, data, cfg, ctrl.free_qpos_adr, init_deg)
    saved: list[Path] = []

    # 1. Initial +10 deg disturbance
    renderer.update_scene(data, camera=cam)
    p1 = OUT_DIR / "05_phase4_init_10deg.png"
    _save_png(renderer.render(), p1)
    saved.append(p1)

    # 2. Mid-recovery (t = 0.5 s)
    for _ in range(500):
        ctrl.apply_control(data)
        mujoco.mj_step(model, data)
    cam.lookat[0] = float(data.qpos[ctrl.free_qpos_adr])
    renderer.update_scene(data, camera=cam)
    p2 = OUT_DIR / "06_phase4_mid_recovery.png"
    _save_png(renderer.render(), p2)
    saved.append(p2)

    # 3. Balanced equilibrium (t = 5.0 s)
    for _ in range(4500):
        tel = ctrl.apply_control(data)
        mujoco.mj_step(model, data)
    cam.lookat[0] = float(data.qpos[ctrl.free_qpos_adr])
    renderer.update_scene(data, camera=cam)
    p3 = OUT_DIR / "07_phase4_balanced_5s.png"
    _save_png(renderer.render(), p3)
    saved.append(p3)

    renderer.close()
    print(f"Screenshots saved; final pitch_err={np.rad2deg(tel.pitch_err_rad):+.4f} deg, x={tel.x_m:+.4f} m")
    return saved


def run_live_viewer(init_deg: float = 10.0, duration_s: float = 5.0) -> None:
    import mujoco.viewer
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    cfg = LQRConfig()
    ctrl = LQRBalancer(model, config=cfg)
    init_pose(model, data, cfg, ctrl.free_qpos_adr, init_deg)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        t0 = time.time()
        while viewer.is_running() and (duration_s <= 0 or (time.time() - t0) < duration_s):
            for _ in range(10):
                tel = ctrl.apply_control(data)
                mujoco.mj_step(model, data)
            viewer.sync()
    print(f"Live viewer finished; final pitch_err={np.rad2deg(tel.pitch_err_rad):+.4f} deg, x={tel.x_m:+.4f} m")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-deg", type=float, default=10.0, help="Initial pitch error (deg)")
    parser.add_argument("--viewer-seconds", type=float, default=5.0, help="Live viewer duration (0=infinite)")
    parser.add_argument("--skip-viewer", action="store_true", help="Only render offscreen screenshots")
    args = parser.parse_args()

    for p in capture_phase4_screenshots(args.init_deg):
        print(f"Saved: {p}")
    if not args.skip_viewer:
        run_live_viewer(args.init_deg, args.viewer_seconds)


if __name__ == "__main__":
    main()
