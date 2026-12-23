#!/usr/bin/env python3
"""Render MuJoCo viewer screenshots or launch the interactive MuJoCo viewer."""

import argparse
from pathlib import Path
import numpy as np
import mujoco


MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "mjcf" / "dynamic_balancing_bot.xml"
)
DEFAULT_OUT_DIR = (
    Path(__file__).resolve().parent.parent / "docs" / "screenshots"
)


def render_screenshots(out_dir: Path) -> list[Path]:
    """Render spawn, collision-overlay, and passive-settled views to PNG files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.10]
    cam.distance = 0.55
    cam.azimuth = 135.0
    cam.elevation = -20.0

    saved: list[Path] = []

    # 1. Initial spawn pose (visual meshes)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    opt_vis = mujoco.MjvOption()
    renderer.update_scene(data, camera=cam, scene_option=opt_vis)
    p1 = out_dir / "01_spawn_visual.png"
    _save_png(renderer.render(), p1)
    saved.append(p1)

    # 2. Initial spawn pose with collision geoms (group 0) and sites visible
    opt_col = mujoco.MjvOption()
    opt_col.geomgroup[0] = 1
    opt_col.geomgroup[1] = 1
    opt_col.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
    renderer.update_scene(data, camera=cam, scene_option=opt_col)
    p2 = out_dir / "02_spawn_collision_sites.png"
    _save_png(renderer.render(), p2)
    saved.append(p2)

    # 3. Passive gravity settled pose (after 2.0 s with zero torque)
    for _ in range(2000):
        mujoco.mj_step(model, data)
    cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), 0.08]
    renderer.update_scene(data, camera=cam, scene_option=opt_col)
    p3 = out_dir / "03_passive_settled.png"
    _save_png(renderer.render(), p3)
    saved.append(p3)

    renderer.close()
    return saved


def _save_png(rgb: np.ndarray, path: Path) -> None:
    """Write an RGB uint8 numpy array to a PNG file using PIL or matplotlib."""
    try:
        from PIL import Image
        Image.fromarray(rgb).save(path)
    except ImportError:
        import matplotlib.image as mpimg
        mpimg.imsave(path, rgb)


def launch_interactive() -> None:
    """Open the interactive MuJoCo viewer."""
    import mujoco.viewer
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.viewer.launch(model, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive", action="store_true", help="Launch interactive MuJoCo viewer")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Screenshot output directory")
    args = parser.parse_args()

    if args.interactive:
        launch_interactive()
    else:
        paths = render_screenshots(args.out_dir)
        for p in paths:
            print(f"Saved: {p}")


if __name__ == "__main__":
    main()
