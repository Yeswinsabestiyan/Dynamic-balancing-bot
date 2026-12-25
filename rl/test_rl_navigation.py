#!/usr/bin/env python3
"""Unit and architecture tests for Phase 10 AutonomousNavEnv (HRL)."""

import inspect
from pathlib import Path
import sys
import numpy as np
from gymnasium.utils.env_checker import check_env

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.config import NavRLConfig
from rl.navigation_env import AutonomousNavEnv


def test_gymnasium_api() -> None:
    print("1. Gymnasium check_env compliance...")
    env = AutonomousNavEnv(config=NavRLConfig(layout_mode="open", episode_duration_s=5.0))
    check_env(env, skip_render_check=True)
    env.close()
    print("   PASS")


def test_ray_perception_and_no_obstacle_coords() -> None:
    print("2. Ray-based obstacle perception and no obstacle coordinate leakage...")
    src_obs = inspect.getsource(AutonomousNavEnv._build_nav_obs)
    for forbidden in ("obstacle_gids", "geom_pos", "wall_gids"):
        assert forbidden not in src_obs, f"Obstacle coordinate field '{forbidden}' in _build_nav_obs!"

    env = AutonomousNavEnv(config=NavRLConfig(layout_mode="single"))
    obs_open, _ = env.reset(seed=1, options={"layout": "open", "init_pitch_deg": 0.0, "init_yaw_deg": 0.0})
    obs_single, info = env.reset(seed=1, options={"layout": "single", "init_pitch_deg": 0.0, "init_yaw_deg": 0.0})
    # Center ray (index 4, 0 deg) must detect the obstacle at ~1.15 m (< 1.0 normalized)
    assert obs_single[4] < 0.65 and obs_single[4] < obs_open[4], (
        f"Center ray did not detect obstacle: open={obs_open[4]}, single={obs_single[4]}"
    )
    assert obs_single.shape == (18,) and obs_single.dtype == np.float32
    env.close()
    print("   PASS")


def test_hrl_steering_and_torque_limits() -> None:
    print("3. HRL steering torque bounds and frozen Phase 9 low-level execution...")
    env = AutonomousNavEnv(config=NavRLConfig(layout_mode="open", episode_duration_s=5.0))
    env.reset(seed=2, options={"layout": "open", "init_pitch_deg": 0.0, "init_yaw_deg": 0.0})
    # Command forward + left steer; verify wheel & leg actuators stay within limits and robot yaws left (+yaw)
    for _ in range(8):
        obs, rew, term, trunc, info = env.step(np.array([0.8, 1.0], dtype=np.float32))
        assert abs(env.data.ctrl[env.wr_act_id]) <= 1.0
        assert abs(env.data.ctrl[env.wl_act_id]) <= 1.0
        for aid, _, _, _ in env.leg_sensor_channels:
            assert abs(env.data.ctrl[aid]) <= 5.0
    assert info["yaw_deg"] > 2.0, f"Expected positive left turn yaw, got {info['yaw_deg']} deg"
    assert not info["fell"]
    env.close()
    print("   PASS")


def test_goal_and_collision_termination() -> None:
    print("4. Goal arrival and collision termination...")
    # Goal arrival: start right next to goal
    env = AutonomousNavEnv(config=NavRLConfig(layout_mode="open"))
    env.reset(seed=3, options={"layout": "open", "start_xy": [2.5, 0.0], "goal_xy": [2.6, 0.0], "init_pitch_deg": 0.0, "init_yaw_deg": 0.0})
    _, rew, term, _, info = env.step(np.array([0.5, 0.0], dtype=np.float32))
    assert term and info["reached_goal"] and rew > 30.0

    # Collision: drive straight into close obstacle
    env.reset(seed=4, options={"layout": "single", "start_xy": [1.02, 0.0], "goal_xy": [2.8, 0.0], "init_pitch_deg": 0.0, "init_yaw_deg": 0.0})
    collided = False
    for _ in range(50):
        _, rew, term, _, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
        if info["collided"]:
            collided = True
            assert term and rew < -15.0
            break
    assert collided, "Expected collision termination when driving into obstacle"
    env.close()
    print("   PASS")


def test_independent_parallel_envs() -> None:
    print("5. Independent parallel environment states...")
    e1 = AutonomousNavEnv(config=NavRLConfig(layout_mode="open"))
    e2 = AutonomousNavEnv(config=NavRLConfig(layout_mode="single"))
    o1, _ = e1.reset(seed=10, options={"layout": "open", "init_pitch_deg": 0.0, "init_yaw_deg": 0.0})
    o2, _ = e2.reset(seed=20, options={"layout": "single", "init_pitch_deg": 0.0, "init_yaw_deg": 0.0})
    assert not np.allclose(o1, o2)
    e1.step(np.array([0.5, 0.3], dtype=np.float32))
    assert np.allclose(o2[:9], e2._cast_rays())
    e1.close()
    e2.close()
    print("   PASS")


def main() -> int:
    print("=== Phase 10: Autonomous HRL Navigation Unit & Architecture Tests ===\n")
    test_gymnasium_api()
    test_ray_perception_and_no_obstacle_coords()
    test_hrl_steering_and_torque_limits()
    test_goal_and_collision_termination()
    test_independent_parallel_envs()
    print("\n=== VERDICT: PASS ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
