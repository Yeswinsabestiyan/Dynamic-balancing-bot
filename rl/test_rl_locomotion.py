#!/usr/bin/env python3
"""Unit and architecture tests for Phase 9 DynamicLocomotionEnv."""

import inspect
from pathlib import Path
import sys
import numpy as np
from gymnasium.utils.env_checker import check_env

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.config import LocomotionRLConfig
from rl.locomotion_env import DynamicLocomotionEnv
from rl.observations import LocomotionObservationExtractor
from rl.rewards import compute_locomotion_reward


def test_gymnasium_api() -> None:
    print("1. Gymnasium check_env compliance...")
    env = DynamicLocomotionEnv()
    check_env(env, skip_render_check=True)
    env.close()
    print("   PASS")


def test_obs_action_and_torque_limits() -> None:
    print("2. 17D observation, action scaling, and torque limits...")
    env = DynamicLocomotionEnv()
    obs, info = env.reset(seed=42, options={"init_pitch_deg": 0.0, "target_vel_mps": 0.25})
    assert obs.shape == (17,) and obs.dtype == np.float32
    assert np.all(np.isfinite(obs)) and np.all(np.abs(obs) <= 5.0)
    assert abs(info["target_vel_mps"] - 0.25) < 1e-6

    obs, rew, term, trunc, info = env.step(np.array([2.0, -2.0], dtype=np.float32))
    assert abs(info["wheel_tau_r_nm"] - 1.0) < 1e-6
    assert abs(info["wheel_tau_l_nm"] - (-1.0)) < 1e-6
    assert abs(env.data.ctrl[env.wr_act_id]) <= 1.0
    assert abs(env.data.ctrl[env.wl_act_id]) <= 1.0
    for aid, _, _, _ in env.leg_sensor_channels:
        assert abs(env.data.ctrl[aid]) <= 5.0
    env.close()
    print("   PASS")


def test_command_ramping_and_schedule() -> None:
    print("3. Smooth command ramping and scheduled transitions...")
    cfg = LocomotionRLConfig(max_accel_mps2=0.30, max_decel_mps2=0.40, episode_duration_s=4.0)
    env = DynamicLocomotionEnv(config=cfg)
    sched = [(0.0, 0.0), (0.5, 0.3), (2.0, -0.3)]
    obs, info = env.reset(seed=7, options={"init_pitch_deg": 0.0, "command_schedule": sched})
    assert abs(info["cmd_vel_mps"]) < 1e-6

    cmds = []
    for _ in range(250):
        _, _, term, trunc, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        cmds.append(info["cmd_vel_mps"])
        if term or trunc:
            break
    # Must ramp smoothly (never jump instantaneously by more than max_decel * dt_rl)
    diffs = np.abs(np.diff(cmds))
    assert np.max(diffs) <= cfg.max_decel_mps2 * env.dt_rl + 1e-6
    assert any(c > 0.1 for c in cmds), "Expected positive ramped command"
    # Also verify non-zero initial schedule command ramps smoothly from 0.0
    env.reset(seed=8, options={"init_pitch_deg": 0.0, "command_schedule": [(0.0, 0.3)]})
    _, _, _, _, info0 = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert info0["cmd_vel_mps"] <= cfg.max_accel_mps2 * env.dt_rl + 1e-6, (
        f"Initial command jumped to {info0['cmd_vel_mps']}"
    )
    env.close()
    print("   PASS")


def test_termination_and_truncation() -> None:
    print("4. Episode termination (fall) and truncation (horizon)...")
    env = DynamicLocomotionEnv(config=LocomotionRLConfig(episode_duration_s=5.0))
    env.reset(seed=1, options={"init_pitch_deg": 44.0, "target_vel_mps": 0.0})
    terminated = False
    for _ in range(100):
        _, rew, terminated, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        if terminated:
            assert info["fell"] and rew < -10.0
            break
    assert terminated
    env.close()

    env_short = DynamicLocomotionEnv(config=LocomotionRLConfig(episode_duration_s=0.1))
    env_short.reset(seed=1, options={"init_pitch_deg": 0.0, "target_vel_mps": 0.0})
    truncated = False
    for _ in range(10):
        _, _, terminated, truncated, _ = env_short.step(np.array([0.0, 0.0], dtype=np.float32))
    assert truncated and not terminated
    env_short.close()
    print("   PASS")


def test_independent_parallel_states() -> None:
    print("5. Independent parallel environment states...")
    e1 = DynamicLocomotionEnv()
    e2 = DynamicLocomotionEnv()
    o1, _ = e1.reset(seed=10, options={"init_pitch_deg": 3.0, "target_vel_mps": 0.2})
    o2, _ = e2.reset(seed=20, options={"init_pitch_deg": -3.0, "target_vel_mps": -0.2})
    assert not np.allclose(o1, o2)
    e1.step(np.array([0.5, 0.5], dtype=np.float32))
    o2_check = e2.obs_extractor.build_locomotion(e2._last_est, e2.data, e2._v_cmd)
    assert np.allclose(o2, o2_check)
    e1.close()
    e2.close()
    print("   PASS")


def test_sensor_only_observations() -> None:
    print("6. Sensor-only observations and reward (no ground-truth leakage)...")
    src_obs = inspect.getsource(LocomotionObservationExtractor.build_locomotion)
    src_rew = inspect.getsource(compute_locomotion_reward)
    for forbidden in ("qpos", "qvel", "xpos", "xvel", "cvel", "qacc"):
        assert forbidden not in src_obs, f"Forbidden ground-truth field '{forbidden}' in observation builder"
        assert forbidden not in src_rew, f"Forbidden ground-truth field '{forbidden}' in reward function"

    env = DynamicLocomotionEnv()
    obs1, _ = env.reset(seed=3, options={"init_pitch_deg": 2.0, "target_vel_mps": 0.3})
    assert abs(obs1[-2] - (0.0 / 0.5)) < 1e-6
    rew1, _ = compute_locomotion_reward(
        env._last_est, 0.1, env.obs_extractor.get_yaw_rate(env.data),
        np.zeros(2), np.zeros(2), False, env.cfg.loco_reward,
    )

    # Mutate ground-truth qpos/qvel directly without updating sensors: obs & reward must be invariant
    env.data.qpos[env.free_qpos_adr] += 5.0
    env.data.qvel[0] += 3.0
    obs2 = env.obs_extractor.build_locomotion(env._last_est, env.data, env._v_cmd)
    rew2, _ = compute_locomotion_reward(
        env._last_est, 0.1, env.obs_extractor.get_yaw_rate(env.data),
        np.zeros(2), np.zeros(2), False, env.cfg.loco_reward,
    )
    assert np.allclose(obs1, obs2, atol=1e-12), "Observation leaked ground-truth qpos/qvel!"
    assert abs(rew1 - rew2) < 1e-12, "Reward leaked ground-truth qpos/qvel!"
    env.close()
    print("   PASS")


def test_deterministic_seeded_eval() -> None:
    print("7. Deterministic evaluation with fixed seeds...")
    e1 = DynamicLocomotionEnv()
    e2 = DynamicLocomotionEnv()
    o1, _ = e1.reset(seed=99)
    o2, _ = e2.reset(seed=99)
    assert np.allclose(o1, o2)
    for a in ([0.2, 0.2], [-0.3, -0.3], [0.1, 0.1]):
        act = np.array(a, dtype=np.float32)
        s1 = e1.step(act)
        s2 = e2.step(act)
        assert np.allclose(s1[0], s2[0]) and abs(s1[1] - s2[1]) < 1e-8
    e1.close()
    e2.close()
    print("   PASS")


def main() -> int:
    print("=== Phase 9: Locomotion RL Environment Unit & Architecture Tests ===\n")
    test_gymnasium_api()
    test_obs_action_and_torque_limits()
    test_command_ramping_and_schedule()
    test_termination_and_truncation()
    test_independent_parallel_states()
    test_sensor_only_observations()
    test_deterministic_seeded_eval()
    print("\n=== VERDICT: PASS ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
