#!/usr/bin/env python3
"""Unit and architecture tests for Phase 11 AdaptiveLegEnv (learned 4-DOF leg control)."""

import inspect
from pathlib import Path
import sys
import numpy as np
from gymnasium.utils.env_checker import check_env

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.config import LegRLConfig
from rl.leg_env import AdaptiveLegEnv, compute_dynamic_theta_eq, compute_kinematic_height, compute_leg_reward


def test_gymnasium_api() -> None:
    print("1. Gymnasium check_env compliance...")
    env = AdaptiveLegEnv(config=LegRLConfig(episode_duration_s=2.0))
    check_env(env, skip_render_check=True)
    env.close()
    print("   PASS")


def test_pure_learned_leg_torques_no_pd() -> None:
    print("2. Pure learned leg torques (no classical PD fallback) & torque bounds...")
    src_step = inspect.getsource(AdaptiveLegEnv.step)
    assert "leg_kp" not in src_step and "leg_ff_" not in src_step, "Classical PD/FF found in AdaptiveLegEnv.step!"

    env = AdaptiveLegEnv()
    env.reset(seed=1, options={"init_pitch_deg": 0.0})
    obs, _, _, _, info = env.step(np.array([2.0, -2.0, 0.5, -0.5], dtype=np.float32))
    assert obs.shape == (21,) and obs.dtype == np.float32
    expected = [0.75, -0.75, 0.375, -0.375]
    for idx, aid in enumerate(env.leg_act_ids):
        assert abs(env.data.ctrl[aid] - expected[idx]) < 1e-6
        assert abs(env.data.ctrl[aid]) <= 5.0
    env.close()
    print("   PASS")


def test_sensor_only_obs_and_reward() -> None:
    print("3. Sensor-only 20D observations and reward (no ground-truth leakage)...")
    src_obs = inspect.getsource(AdaptiveLegEnv._build_obs)
    src_rew = inspect.getsource(compute_leg_reward)
    for forbidden in ("qpos", "qvel", "xpos", "xvel", "cvel", "qacc"):
        assert forbidden not in src_obs, f"Ground truth '{forbidden}' in _build_obs!"
        assert forbidden not in src_rew, f"Ground truth '{forbidden}' in compute_leg_reward!"

    env = AdaptiveLegEnv()
    obs1, _ = env.reset(seed=2, options={"init_pitch_deg": 0.0})
    leg_pos, leg_vel = env._read_leg_sensors()
    h1 = compute_kinematic_height(*leg_pos, env._last_est.pitch_rad)
    rew1, _ = compute_leg_reward(env._last_est, 0.0, h1, 0.15, leg_pos, leg_vel, np.zeros(4), np.zeros(4), False, False, env.cfg.leg_reward)

    # Mutate qpos/qvel directly without updating sensors: obs & reward must remain invariant
    env.data.qpos[env.free_qpos_adr] += 3.0
    env.data.qpos[env.free_qpos_adr + 2] += 0.2
    obs2 = env._build_obs(h1, 0.0, leg_pos, leg_vel)
    rew2, _ = compute_leg_reward(env._last_est, 0.0, h1, 0.15, leg_pos, leg_vel, np.zeros(4), np.zeros(4), False, False, env.cfg.leg_reward)
    obs1 = env._build_obs(h1, 0.0, leg_pos, leg_vel)
    assert np.allclose(obs1, obs2, atol=1e-12)
    assert abs(rew1 - rew2) < 1e-12
    # Verify dynamic theta_eq matches physical equilibrium at stand and crouch
    assert abs(np.rad2deg(compute_dynamic_theta_eq(0.0, 0.0, 0.0, 0.0)) - 1.921) < 0.02
    assert abs(np.rad2deg(compute_dynamic_theta_eq(0.38, -0.76, 0.38, -0.76)) - 4.218) < 0.02
    env.close()
    print("   PASS")


def test_low_bar_collision_detection() -> None:
    print("4. Low-bar obstacle collision detection when standing...")
    env = AdaptiveLegEnv(config=LegRLConfig(task_mode="low_bar", forward_vel_mps=0.25, episode_duration_s=10.0))
    env.reset(seed=3, options={"init_pitch_deg": 0.0, "low_bar_x": 0.18})
    # Apply small holding torque so legs stay near standing height while driving into low bar
    collided = False
    for _ in range(150):
        _, rew, term, _, info = env.step(np.array([0.0, 0.12, 0.0, 0.12], dtype=np.float32))
        if info["collided"]:
            collided = True
            assert term and rew < -10.0
            break
    assert collided, "Expected collision with low bar when standing"
    env.close()
    print("   PASS")


def test_independent_parallel_envs() -> None:
    print("5. Independent parallel environment states...")
    e1 = AdaptiveLegEnv()
    e2 = AdaptiveLegEnv()
    o1, _ = e1.reset(seed=10, options={"init_pitch_deg": 2.0, "target_height_m": 0.14})
    o2, _ = e2.reset(seed=20, options={"init_pitch_deg": -2.0, "target_height_m": 0.18})
    assert not np.allclose(o1, o2)
    e1.step(np.array([0.3, -0.6, 0.3, -0.6], dtype=np.float32))
    lp, lv = e2._read_leg_sensors()
    h2 = compute_kinematic_height(*lp, e2._last_est.pitch_rad)
    pe2 = e2._last_est.pitch_rad - compute_dynamic_theta_eq(*lp)
    assert np.allclose(o2, e2._build_obs(h2, pe2, lp, lv))
    e1.close()
    e2.close()
    print("   PASS")


def main() -> int:
    print("=== Phase 11: Adaptive Leg Control RL Unit & Architecture Tests ===\n")
    test_gymnasium_api()
    test_pure_learned_leg_torques_no_pd()
    test_sensor_only_obs_and_reward()
    test_low_bar_collision_detection()
    test_independent_parallel_envs()
    print("\n=== VERDICT: PASS ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
