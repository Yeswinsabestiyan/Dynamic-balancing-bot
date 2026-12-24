#!/usr/bin/env python3
"""Unit and architecture tests for Phase 8 DynamicBalancingEnv."""

import inspect
from pathlib import Path
import sys
import numpy as np
import mujoco
from gymnasium.utils.env_checker import check_env

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.config import RLConfig
from rl.environment import DynamicBalancingEnv
from rl.observations import SensorObservationExtractor


def test_gymnasium_api() -> None:
    print("1. Gymnasium check_env compliance...")
    env = DynamicBalancingEnv()
    check_env(env, skip_render_check=True)
    env.close()
    print("   PASS")


def test_obs_action_and_torque_limits() -> None:
    print("2. Observation dimensions, ranges, action scaling, and torque limits...")
    env = DynamicBalancingEnv()
    obs, info = env.reset(seed=42, options={"init_pitch_deg": 0.0})
    assert obs.shape == (14,) and obs.dtype == np.float32
    assert np.all(np.isfinite(obs)) and np.all(np.abs(obs) <= 5.0)

    # Extreme action (+2.0, -2.0) must be clipped to (+1.0, -1.0) Nm
    obs, rew, term, trunc, info = env.step(np.array([2.0, -2.0], dtype=np.float32))
    assert abs(info["wheel_tau_r_nm"] - 1.0) < 1e-6
    assert abs(info["wheel_tau_l_nm"] - (-1.0)) < 1e-6
    assert abs(env.data.ctrl[env.wr_act_id]) <= 1.0
    assert abs(env.data.ctrl[env.wl_act_id]) <= 1.0
    for aid, _, _, _ in env.leg_sensor_channels:
        assert abs(env.data.ctrl[aid]) <= 5.0
    env.close()
    print("   PASS")


def test_termination_and_truncation() -> None:
    print("3. Episode termination (fall) and truncation (horizon)...")
    # Fall termination: start near 44 deg tilt with zero torque
    env = DynamicBalancingEnv(config=RLConfig(episode_duration_s=5.0))
    env.reset(seed=1, options={"init_pitch_deg": 44.0})
    terminated = False
    for _ in range(100):
        _, rew, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        if terminated:
            assert info["fell"] and rew < -5.0
            break
    assert terminated, "Expected fall termination when pitched beyond 45 deg"
    env.close()

    # Truncation: short 0.1s episode (10 RL steps)
    env_short = DynamicBalancingEnv(config=RLConfig(episode_duration_s=0.1))
    env_short.reset(seed=1, options={"init_pitch_deg": 0.0})
    truncated = False
    for _ in range(10):
        _, _, terminated, truncated, _ = env_short.step(np.array([0.0, 0.0], dtype=np.float32))
    assert truncated and not terminated
    env_short.close()
    print("   PASS")


def test_reward_calculation() -> None:
    print("4. Reward calculation breakdown...")
    env = DynamicBalancingEnv()
    env.reset(seed=0, options={"init_pitch_deg": 0.0})
    _, r0, _, _, info0 = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert info0["r_alive"] == 0.5 and info0["r_fall"] == 0.0 and r0 > 1.5

    _, r1, _, _, info1 = env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert info1["r_torque"] < 0.0 and info1["r_smooth"] < 0.0
    env.close()
    print("   PASS")


def test_independent_parallel_states() -> None:
    print("5. Independent parallel environment states...")
    e1 = DynamicBalancingEnv()
    e2 = DynamicBalancingEnv()
    o1, _ = e1.reset(seed=10, options={"init_pitch_deg": 3.0})
    o2, _ = e2.reset(seed=20, options={"init_pitch_deg": -3.0})
    assert not np.allclose(o1, o2)
    e1.step(np.array([0.5, 0.5], dtype=np.float32))
    # e2 must be completely unaffected
    o2_check = e2.obs_extractor.build(e2._last_est, e2.data)
    assert np.allclose(o2, o2_check)
    e1.close()
    e2.close()
    print("   PASS")


def test_sensor_only_observations() -> None:
    print("6. Sensor-only observations (no ground-truth leakage)...")
    src_obs = inspect.getsource(SensorObservationExtractor.build)
    src_leg = inspect.getsource(DynamicBalancingEnv._apply_leg_pd)
    for src, name in ((src_obs, "SensorObservationExtractor.build"), (src_leg, "_apply_leg_pd")):
        for forbidden in ("qpos", "qvel", "xpos", "xvel", "mj_objectVelocity"):
            assert forbidden not in src, f"{name} accesses ground truth {forbidden}"

    # Runtime corruption proof: corrupt qpos/qvel/xpos while keeping sensordata fixed
    env = DynamicBalancingEnv()
    env.reset(seed=42, options={"init_pitch_deg": 2.0})
    obs_ref = env.obs_extractor.build(env._last_est, env.data)
    env.data.qpos[:] = 1.23
    env.data.qvel[:] = -9.87
    env.data.xpos[:] = 4.56
    obs_after = env.obs_extractor.build(env._last_est, env.data)
    assert np.allclose(obs_ref, obs_after), "Observation changed when ground truth was corrupted!"
    env.close()
    print("   PASS")


def test_deterministic_seed() -> None:
    print("7. Deterministic evaluation with fixed seeds...")
    def rollout(seed: int) -> tuple[np.ndarray, float]:
        env = DynamicBalancingEnv()
        obs, _ = env.reset(seed=seed)
        tot = 0.0
        for _ in range(15):
            obs, r, _, _, _ = env.step(np.array([0.05, 0.05], dtype=np.float32))
            tot += r
        env.close()
        return obs, tot

    o_a, r_a = rollout(77)
    o_b, r_b = rollout(77)
    assert np.allclose(o_a, o_b) and abs(r_a - r_b) < 1e-12
    print("   PASS")


def main() -> int:
    print("=== Phase 8: RL Environment Unit & Architecture Tests ===\n")
    test_gymnasium_api()
    test_obs_action_and_torque_limits()
    test_termination_and_truncation()
    test_reward_calculation()
    test_independent_parallel_states()
    test_sensor_only_observations()
    test_deterministic_seed()
    print("\n=== VERDICT: PASS ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
