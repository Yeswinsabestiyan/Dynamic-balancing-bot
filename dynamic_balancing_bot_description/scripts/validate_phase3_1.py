#!/usr/bin/env python3
"""Phase 3.1 physics and simulation validation suite for dynamic_balancing_bot."""

from pathlib import Path
import sys
import numpy as np
import mujoco


MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "mjcf" / "dynamic_balancing_bot.xml"
)


def check_model_structure(model: mujoco.MjModel) -> dict:
    """Verify nq, nv, nu, damping, armature, actuator limits, wheel axes, and sites."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    assert model.nq == 13, f"Expected nq=13, got {model.nq}"
    assert model.nv == 12, f"Expected nv=12, got {model.nv}"
    assert model.nu == 6, f"Expected nu=6, got {model.nu}"

    # Verify freejoint on base_link
    jnt_type = model.jnt_type[0]
    assert jnt_type == mujoco.mjtJoint.mjJNT_FREE, f"Expected freejoint, got {jnt_type}"

    # Verify joint damping (0.01) and zero armature on all 6 hinge joints
    hinge_damping = model.dof_damping[6:]
    assert np.allclose(hinge_damping, 0.01), f"Unexpected damping: {hinge_damping}"
    assert np.allclose(model.dof_armature, 0.0), f"Non-zero armature: {model.dof_armature}"

    # Verify actuator ctrlrange: legs ±5 Nm, wheels ±1 Nm, all pure motors
    expected_ranges = np.array([
        [-5.0, 5.0],
        [-5.0, 5.0],
        [-1.0, 1.0],
        [-5.0, 5.0],
        [-5.0, 5.0],
        [-1.0, 1.0],
    ])
    assert np.allclose(model.actuator_ctrlrange, expected_ranges), (
        f"Unexpected ctrlrange: {model.actuator_ctrlrange}"
    )

    # Verify wheel cylinder axle aligned to +Y (0, 1, 0)
    wheel_axes = {}
    for gname in ("wheel_R_collision", "wheel_L_collision"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        rot = data.geom_xmat[gid].reshape(3, 3)
        axle = rot[:, 2]
        assert np.allclose(axle, [0.0, 1.0, 0.0], atol=1e-6), (
            f"{gname} axle {axle} != [0, 1, 0]"
        )
        wheel_axes[gname] = axle.tolist()

    # Verify touch sites at (0, 0, -0.035) in wheel frame -> world z ≈ 0.0
    site_world = {}
    for sname in ("wheel_R_contact", "wheel_L_contact"):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
        assert np.allclose(model.site_pos[sid], [0.0, 0.0, -0.035], atol=1e-7), (
            f"{sname} local pos {model.site_pos[sid]} != [0, 0, -0.035]"
        )
        assert abs(data.site_xpos[sid][2]) < 1e-5, (
            f"{sname} world z={data.site_xpos[sid][2]} not on ground"
        )
        site_world[sname] = data.site_xpos[sid].tolist()

    total_mass = float(np.sum(model.body_mass))
    assert abs(total_mass - 0.91118) < 1e-5, f"Total mass {total_mass} != 0.91118"

    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "total_mass_kg": total_mass,
        "wheel_axes": wheel_axes,
        "site_world_pos": site_world,
    }


def run_passive_gravity_test(model: mujoco.MjModel, drop_height: float = 0.21, duration: float = 2.0) -> dict:
    """Drop robot from slight height with zero actuator commands and observe natural settling."""
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[2] = drop_height
    mujoco.mj_forward(model, data)

    steps = int(round(duration / model.opt.timestep))
    max_penetration = 0.0
    wheel_contacts_seen = {"wheel_R": False, "wheel_L": False}
    limb_ground_contacts = 0

    ground_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    wheel_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_R_collision")
    wheel_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_L_collision")
    limb_ids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        for n in ("thigh_R_collision", "thigh_L_collision", "shin_R_collision", "shin_L_collision")
    }

    z_history = []
    for _ in range(steps):
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), "NaN/Inf in passive test"
        z_history.append(float(data.qpos[2]))

        for c_idx in range(data.ncon):
            con = data.contact[c_idx]
            g1, g2 = con.geom1, con.geom2
            if con.dist < 0:
                max_penetration = max(max_penetration, float(-con.dist))
            pair = {g1, g2}
            if ground_id in pair:
                if wheel_r_id in pair:
                    wheel_contacts_seen["wheel_R"] = True
                if wheel_l_id in pair:
                    wheel_contacts_seen["wheel_L"] = True
                if pair & limb_ids:
                    limb_ground_contacts += 1

    # Check base moved freely (dropped from 0.21 down)
    assert min(z_history) < drop_height - 0.01, "Robot did not fall under gravity"
    assert wheel_contacts_seen["wheel_R"] and wheel_contacts_seen["wheel_L"], (
        f"Both wheels must contact ground: {wheel_contacts_seen}"
    )

    return {
        "drop_height_m": drop_height,
        "final_base_pos": np.round(data.qpos[:3], 5).tolist(),
        "final_base_quat": np.round(data.qpos[3:7], 5).tolist(),
        "wheel_contacts_seen": wheel_contacts_seen,
        "limb_ground_contact_steps": limb_ground_contacts,
        "max_penetration_mm": round(max_penetration * 1000.0, 4),
    }


def run_wheel_traction_test(model: mujoco.MjModel) -> dict:
    """Apply open-loop wheel torque and verify rolling traction and forward motion."""
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    # Settle 20 ms on ground first so wheel-ground contact is established
    for _ in range(20):
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)

    # Apply +0.15 Nm to both wheels for 0.15 s (short pulse before uncontrolled body tips over)
    wr_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wheel_R")
    wl_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wheel_L")
    wx0 = float(data.xpos[wr_body][0])
    w_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wheel_R_pos")
    w_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wheel_L_pos")
    t_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wheel_R_touch")
    t_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wheel_L_touch")

    max_touch_r = 0.0
    max_touch_l = 0.0
    for _ in range(150):
        data.ctrl[:] = [0.0, 0.0, 0.15, 0.0, 0.0, 0.15]
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)), "NaN in traction test"
        max_touch_r = max(max_touch_r, float(data.sensordata[model.sensor_adr[t_r_id]]))
        max_touch_l = max(max_touch_l, float(data.sensordata[model.sensor_adr[t_l_id]]))

    wheel_dx = float(data.xpos[wr_body][0]) - wx0
    wheel_l_dx = float(data.xpos[wl_body][0]) - wx0
    w_r_angle = float(data.sensordata[model.sensor_adr[w_r_id]])
    w_l_angle = float(data.sensordata[model.sensor_adr[w_l_id]])

    assert wheel_dx > 0.01 and wheel_l_dx > 0.01, (
        f"Expected forward wheel displacement > 0.01 m, got R={wheel_dx:.5f}, L={wheel_l_dx:.5f}"
    )
    assert w_r_angle > 0.5 and w_l_angle > 0.5, f"Wheels did not rotate forward: R={w_r_angle}, L={w_l_angle}"
    assert max_touch_r > 0.1 and max_touch_l > 0.1, "Touch sensors did not register load"

    return {
        "torque_nm": 0.15,
        "duration_s": 0.15,
        "wheel_R_dx_m": round(wheel_dx, 5),
        "wheel_L_dx_m": round(wheel_l_dx, 5),
        "wheel_R_angle_rad": round(w_r_angle, 4),
        "wheel_L_angle_rad": round(w_l_angle, 4),
        "max_touch_R_N": round(max_touch_r, 4),
        "max_touch_L_N": round(max_touch_l, 4),
    }


def run_sensor_validation(model: mujoco.MjModel) -> dict:
    """Validate touch sensors independently and IMU readings at rest and tilted poses."""
    data = mujoco.MjData(model)

    acc_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_acc")
    gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
    tr_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wheel_R_touch")
    tl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wheel_L_touch")

    def read_vec(sid: int, dim: int = 3) -> np.ndarray:
        adr = model.sensor_adr[sid]
        return data.sensordata[adr : adr + dim].copy()

    # 1. Touch sensors at upright ground contact (10 ms settle)
    mujoco.mj_resetData(model, data)
    for _ in range(10):
        mujoco.mj_step(model, data)
    rest_touch_r = float(data.sensordata[model.sensor_adr[tr_id]])
    rest_touch_l = float(data.sensordata[model.sensor_adr[tl_id]])
    assert rest_touch_r > 1.0 and rest_touch_l > 1.0, (
        f"Both wheel touch sensors must be active at rest: R={rest_touch_r}, L={rest_touch_l}"
    )

    # 2. Static upright IMU reading (qvel=0, qacc=0)
    mujoco.mj_resetData(model, data)
    data.qvel[:] = 0.0
    data.qacc[:] = 0.0
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_sensorAcc(model, data)
    rest_acc = read_vec(acc_id)
    rest_gyro = read_vec(gyro_id)
    assert np.allclose(rest_acc, [0.0, 0.0, 9.81], atol=0.05), f"Unexpected static upright acc: {rest_acc}"
    assert np.linalg.norm(rest_gyro) < 1e-6, f"Unexpected static upright gyro: {rest_gyro}"

    # 3. Dynamic settled IMU reading after 2.0 s passive settle (robot resting on ground)
    mujoco.mj_resetData(model, data)
    for _ in range(2000):
        mujoco.mj_step(model, data)
    settled_acc = read_vec(acc_id)
    settled_gyro = read_vec(gyro_id)
    assert abs(np.linalg.norm(settled_acc) - 9.81) < 0.5, f"Settled |acc| != 9.81: {settled_acc}"
    assert np.linalg.norm(settled_gyro) < 0.1, f"Settled gyro not near zero: {settled_gyro}"

    # 2. Independent touch test: roll +10 deg (lifts R wheel, loads L wheel) and -10 deg
    def test_roll(roll_rad: float) -> tuple[float, float]:
        mujoco.mj_resetData(model, data)
        # quat for roll around X: [cos(a/2), sin(a/2), 0, 0]
        data.qpos[3:7] = [np.cos(roll_rad / 2), np.sin(roll_rad / 2), 0.0, 0.0]
        data.qpos[2] = 0.194  # just above ground for 10deg tilt; settles cleanly on lower wheel
        for _ in range(40):
            mujoco.mj_step(model, data)
        return (
            float(data.sensordata[model.sensor_adr[tr_id]]),
            float(data.sensordata[model.sensor_adr[tl_id]]),
        )

    roll_pos_r, roll_pos_l = test_roll(+0.1745)  # +10 deg roll -> L side lower
    roll_neg_r, roll_neg_l = test_roll(-0.1745)  # -10 deg roll -> R side lower
    assert roll_pos_l > 1.0 and roll_pos_r == 0.0, f"+10deg roll expected L>0, R=0; got R={roll_pos_r}, L={roll_pos_l}"
    assert roll_neg_r > 1.0 and roll_neg_l == 0.0, f"-10deg roll expected R>0, L=0; got R={roll_neg_r}, L={roll_neg_l}"

    # 3. IMU tilted orientation check (kinematic static pose via mj_forward + mj_step1)
    # Pitch +15 deg around Y: quat = [cos(a/2), 0, sin(a/2), 0]
    pitch = np.deg2rad(15.0)
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 1.0  # free-fall in air so no contact forces, acc measures 0 in free fall?
    # Wait: in MuJoCo, accelerometer measures proper acceleration = a_world - g_world in body frame!
    # At rest (a_world = 0, held or static), acc = R^T * (0 - [0,0,-9.81]) = R^T * [0,0,9.81].
    # With qacc=0 at static mj_forward + mj_sensorAcc, let's set qpos and call mj_forward (with qacc=0)
    data.qpos[3:7] = [np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0]
    data.qvel[:] = 0.0
    data.qacc[:] = 0.0
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_sensorAcc(model, data)
    pitch_acc = read_vec(acc_id)
    expected_pitch_acc = np.array([-9.81 * np.sin(pitch), 0.0, 9.81 * np.cos(pitch)])
    assert np.allclose(pitch_acc, expected_pitch_acc, atol=0.05), (
        f"Pitch +15deg acc {pitch_acc} != expected {expected_pitch_acc}"
    )

    return {
        "rest_touch_R_N": round(rest_touch_r, 4),
        "rest_touch_L_N": round(rest_touch_l, 4),
        "rest_imu_acc": np.round(rest_acc, 4).tolist(),
        "rest_imu_gyro": np.round(rest_gyro, 4).tolist(),
        "roll_plus10deg_touch_R_L": [round(roll_pos_r, 4), round(roll_pos_l, 4)],
        "roll_minus10deg_touch_R_L": [round(roll_neg_r, 4), round(roll_neg_l, 4)],
        "pitch_plus15deg_acc": np.round(pitch_acc, 4).tolist(),
        "pitch_plus15deg_expected": np.round(expected_pitch_acc, 4).tolist(),
    }


def run_stability_test(model: mujoco.MjModel, duration: float = 10.0) -> dict:
    """Run a 10-second passive stability test checking for NaN, explosions, and penetration."""
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    steps = int(round(duration / model.opt.timestep))

    max_penetration = 0.0
    max_speed = 0.0
    for _ in range(steps):
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), "NaN/Inf in 10s stability test"
        max_speed = max(max_speed, float(np.linalg.norm(data.qvel[:3])))
        for c_idx in range(data.ncon):
            dist = data.contact[c_idx].dist
            if dist < 0:
                max_penetration = max(max_penetration, float(-dist))

    assert max_speed < 5.0, f"Unrealistic speed {max_speed} m/s (explosion)"
    assert max_penetration < 0.005, f"Excessive penetration {max_penetration} m"

    return {
        "duration_s": duration,
        "steps": steps,
        "max_linear_speed_mps": round(max_speed, 4),
        "max_penetration_mm": round(max_penetration * 1000.0, 4),
        "final_base_z_m": round(float(data.qpos[2]), 5),
    }


def main() -> int:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))

    print("=== 1. Model Structure & Parameters ===")
    s_res = check_model_structure(model)
    print(s_res)

    print("\n=== 2. Passive Gravity Test (drop from 0.21m, 2.0s) ===")
    p_res = run_passive_gravity_test(model)
    print(p_res)

    print("\n=== 3. Wheel Torque & Ground Traction Test ===")
    t_res = run_wheel_traction_test(model)
    print(t_res)

    print("\n=== 4. Sensor Validation (Touch + IMU) ===")
    sens_res = run_sensor_validation(model)
    print(sens_res)

    print("\n=== 5. Long Stability Test (10.0s passive) ===")
    stab_res = run_stability_test(model)
    print(stab_res)

    print("\nVERDICT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
