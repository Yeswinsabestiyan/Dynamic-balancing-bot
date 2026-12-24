# Model Differences & Mass Audit (Phase 3.1)

This document records all differences across the three model stages in `dynamic_balancing_bot_description`, explains the `0.911 kg` vs `0.951 kg` mass discrepancy, and separates measured CAD/URDF values from simulation assumptions.

---

## 1. Original Fusion-Exported URDF vs Validated URDF (Phase 1)

- **Original Fusion-exported URDF** (`urdf/dynamic_balancing_bot.urdf.backup` at commit `c136630`) and **Validated URDF** (`urdf/dynamic_balancing_bot.urdf` at commit `c136630`) are **byte-for-byte identical**.
- Phase 1 validation confirmed the generated URDF (from the agreed dimensions) already satisfied kinematic tree requirements:
  - Single root link (`base_link`), 7 links, 6 joints (`hip_R`, `knee_R`, `wheel_joint_R`, `hip_L`, `knee_L`, `wheel_joint_L`).
  - All joint axes aligned to `+Y` (`0 1 0`).
  - All 14 visual/collision STL mesh references resolve (`scale="0.001 0.001 0.001"`).
  - Joint limits: `hip_*` and `knee_*` revolute `[-0.9, 0.9] rad`, `effort="5.0" Nm`, `velocity="10.0" rad/s`, `damping="0.01"`; `wheel_joint_*` continuous, `effort="1.0" Nm`, `velocity="60.0" rad/s`, `damping="0.01"`.

---

## 2. Validated URDF vs MJCF (Phase 3 → Phase 3.1)

| Aspect | Validated URDF | MJCF Phase 3 (`b06a1e9`) | MJCF Phase 3.1 (Current) |
|---|---|---|---|
| **Base / World Attachment** | Fixed root link (`base_link`) | Fixed to `worldbody` (`nq=6, nv=6`) | `<freejoint name="root_freejoint"/>` (`nq=13, nv=12`) |
| **Spawn Height (`base_link` z)** | `0.0 m` (link origin) | `0.1832 m` | `0.183206 m` (exact wheel tangency at `z=0`) |
| **Collision Geometry** | STL meshes (`*.stl`) | Box (`base_link`), capsules (`thigh`: `r=0.015`, `shin`: `r=0.012`), cylinders (`wheel`: `r=0.035, h=0.02`, `euler="1.5708 0 0"`) | Box (`base_link`), reduced capsules (`thigh`: `r=0.008`, `shin`: `r=0.007`), cylinders (`wheel`: `r=0.035, h=0.02`, `xyaxes="1 0 0 0 0 -1"` -> `+Y` axle) |
| **Joint Damping** | `0.01` on all 6 joints | `0.1` on all 6 joints | `0.01` on `leg_joint` and `wheel_joint` classes (configurable) |
| **Joint Armature** | None (`0`) | `0.001` (provisional) | Removed (`0`) |
| **Actuators** | None (URDF limits: `±5 Nm` legs, `±1 Nm` wheels) | `<motor>` with `ctrlrange="-10 10"` on all 6 | `<motor>` with `leg_motor` `±5 Nm`, `wheel_motor` `±1 Nm` |
| **Touch Sites** | None | `wheel_R_contact` `(0, -0.063, 0.113205)`, `wheel_L_contact` `(0, 0.063, 0.113205)` (misplaced) | `pos="0 0 -0.035"` in each wheel frame |
| **Sensors** | None | `imu_acc`, `imu_gyro`, `jointpos`, `jointvel`, `touch`, `base_vel` (velocimeter) | Same sensors; `base_vel` marked `[DIAGNOSTIC ONLY]` (do not use for LQR) |
| **MJCF `<size>`** | N/A | `<size nstack="300000" nconmax="1000" njmax="2000"/>` | Removed (dynamic allocation in MuJoCo 4.x) |
| **Self-Collision** | N/A | 13 `<exclude>` pairs (adjacent + cross-leg) | Preserved (13 `<exclude>` pairs) |

---

## 3. Mass & Inertia Table and `0.911 kg` vs `0.951 kg` Discrepancy

### Mass & Inertia (Preserved Exactly from Validated URDF)

| Body | Mass (kg) | COM in Body Frame (m) | Diagonal / Full Inertia (`kg·m²`) |
|---|---:|---|---|
| `base_link` | `0.60000` | `(0, 0, 0.025)` | `diag: (4.45e-4, 1.105e-3, 1.30e-3)` |
| `thigh_R` | `0.04044` | `(-0.015562, 0.002643, -0.026954)` | `full: (3.8831e-5, 5.1784e-5, 1.4199e-5, -1.6632e-6, -2.1332e-5, -2.8807e-6)` |
| `shin_R` | `0.04044` | `(0.015562, 0.002643, -0.026954)` | `full: (3.8831e-5, 5.1784e-5, 1.4199e-5, 1.6632e-6, 2.1332e-5, -2.8807e-6)` |
| `wheel_R` | `0.07471` | `(0, 0, 0)` | `diag: (2.8061e-5, 5.1141e-5, 2.8061e-5)` |
| `thigh_L` | `0.04044` | `(-0.015562, -0.002643, -0.026954)` | `full: (3.8831e-5, 5.1784e-5, 1.4199e-5, 1.6632e-6, -2.1332e-5, 2.8807e-6)` |
| `shin_L` | `0.04044` | `(0.015562, -0.002643, -0.026954)` | `full: (3.8831e-5, 5.1784e-5, 1.4199e-5, -1.6632e-6, 2.1332e-5, 2.8807e-6)` |
| `wheel_L` | `0.07471` | `(0, 0, 0)` | `diag: (2.8061e-5, 5.1141e-5, 2.8061e-5)` |
| **Total** | **`0.91118`** | — | — |

### Source of `0.911 kg` vs `0.951 kg` Discrepancy
- The exact sum of all 7 links in both `dynamic_balancing_bot.urdf` and `dynamic_balancing_bot.xml` is:
  $$0.60000 + 4 \times 0.04044 + 2 \times 0.07471 = 0.91118\text{ kg}\ (\approx 0.911\text{ kg}).$$
- The `0.951 kg` figure (`0.95162 kg`) equals `0.91118 + 0.04044 kg` — i.e., **double-counting one limb link** (`0.04044 kg`, 5 limb links instead of 4).
- No link masses were modified; both URDF and MJCF retain the exact `0.91118 kg` total.

---

## 4. Measured Values vs Simulation Assumptions

- **Measured / CAD-Derived (Agreed Dimensions & STL):**
  - All 7 link masses, COM positions, inertia tensors, joint origins, joint axes (`0 1 0`), and STL mesh geometries.
  - Wheel radius `0.035 m`, wheel width `0.020 m` (half-width `0.010 m`), limb Y half-width `0.007 m`, `base_link` bounding box `0.14 × 0.08 × 0.05 m`.
  - Joint limits (`±0.9 rad` hip/knee) and effort limits (`±5 Nm` hip/knee, `±1 Nm` wheels) from URDF.
- **Simulation Assumptions (`[ASSUMPTION]`):**
  - Joint damping `0.01 N·m·s/rad` (from URDF, configurable via `leg_joint` / `wheel_joint` classes).
  - Contact parameters (`friction="0.8 0.005 0.0001"`, `solref`, `solimp`) and solver settings (`timestep="0.001"`, `RK4`, `Newton`).
  - Simplified collision primitives (box, capsules `r=0.008 / 0.007`, cylinders) replacing triangle meshes.
