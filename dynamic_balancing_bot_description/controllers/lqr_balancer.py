"""Phase 4 LQR balancing and leg-holding controller using named MuJoCo lookups.

Phase 6: Added support for estimated state input (from StateEstimator)
while preserving ground-truth extract_state for comparison/validation.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
import mujoco

from config.lqr_config import LQRConfig
from estimators.state_estimator import EstimatedState


@dataclass
class ControlTelemetry:
    """Per-step state and actuator telemetry."""

    x_m: float
    x_dot_mps: float
    pitch_rad: float
    pitch_err_rad: float
    pitch_rate_rps: float
    wheel_tau_raw_nm: float
    wheel_tau_cmd_nm: float
    max_leg_tau_raw_nm: float
    max_leg_tau_cmd_nm: float
    wheel_saturated: bool
    leg_saturated: bool


class LQRBalancer:
    """Planar LQR wheel balancer with PD + static standing feedforward leg hold."""

    def __init__(
        self,
        model: mujoco.MjModel,
        config: LQRConfig | None = None,
        use_analytical_baseline: bool = False,
    ) -> None:
        self.model = model
        self.cfg = config or LQRConfig()
        k_tuple = self.cfg.k_analytical if use_analytical_baseline else self.cfg.k_mujoco_num
        self.K = np.asarray(k_tuple, dtype=float)

        # Named body lookups
        self.base_bid = self._require_id(mujoco.mjtObj.mjOBJ_BODY, self.cfg.base_body_name)
        self.wr_bid = self._require_id(mujoco.mjtObj.mjOBJ_BODY, self.cfg.wheel_r_body_name)
        self.wl_bid = self._require_id(mujoco.mjtObj.mjOBJ_BODY, self.cfg.wheel_l_body_name)

        # Freejoint address via base_link body's first joint
        free_jid = int(model.body_jntadr[self.base_bid])
        assert model.jnt_type[free_jid] == mujoco.mjtJoint.mjJNT_FREE, "base_link must have a freejoint"
        self.free_qpos_adr = int(model.jnt_qposadr[free_jid])

        # Named leg joint, sensor, and actuator lookups
        self.leg_channels = [
            self._build_leg_channel(self.cfg.hip_r_joint_name, self.cfg.hip_r_actuator_name, self.cfg.leg_ff_hip_nm),
            self._build_leg_channel(self.cfg.knee_r_joint_name, self.cfg.knee_r_actuator_name, self.cfg.leg_ff_knee_nm),
            self._build_leg_channel(self.cfg.hip_l_joint_name, self.cfg.hip_l_actuator_name, self.cfg.leg_ff_hip_nm),
            self._build_leg_channel(self.cfg.knee_l_joint_name, self.cfg.knee_l_actuator_name, self.cfg.leg_ff_knee_nm),
        ]
        self.leg_sensor_channels = [
            self._build_leg_sensor_channel(self.cfg.hip_r_joint_name, self.cfg.hip_r_actuator_name, self.cfg.leg_ff_hip_nm),
            self._build_leg_sensor_channel(self.cfg.knee_r_joint_name, self.cfg.knee_r_actuator_name, self.cfg.leg_ff_knee_nm),
            self._build_leg_sensor_channel(self.cfg.hip_l_joint_name, self.cfg.hip_l_actuator_name, self.cfg.leg_ff_hip_nm),
            self._build_leg_sensor_channel(self.cfg.knee_l_joint_name, self.cfg.knee_l_actuator_name, self.cfg.leg_ff_knee_nm),
        ]

        # Named wheel actuator lookups
        self.wr_act_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, self.cfg.wheel_r_actuator_name)
        self.wl_act_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, self.cfg.wheel_l_actuator_name)

        self._vel_r = np.zeros(6, dtype=float)
        self._vel_l = np.zeros(6, dtype=float)
        self._vel_base = np.zeros(6, dtype=float)

    def _require_id(self, obj_type: mujoco.mjtObj, name: str) -> int:
        obj_id = mujoco.mj_name2id(self.model, obj_type, name)
        if obj_id < 0:
            raise ValueError(f"MuJoCo object not found: {name} ({obj_type})")
        return int(obj_id)

    def _build_leg_channel(self, joint_name: str, act_name: str, ff_nm: float) -> tuple[int, int, int, float]:
        jid = self._require_id(mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        aid = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
        qadr = int(self.model.jnt_qposadr[jid])
        vadr = int(self.model.jnt_dofadr[jid])
        return (aid, qadr, vadr, ff_nm)

    def _build_leg_sensor_channel(self, joint_name: str, act_name: str, ff_nm: float) -> tuple[int, int, int, float]:
        aid = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
        pos_sid = self._require_id(mujoco.mjtObj.mjOBJ_SENSOR, f"{joint_name}_pos")
        vel_sid = self._require_id(mujoco.mjtObj.mjOBJ_SENSOR, f"{joint_name}_vel")
        q_sadr = int(self.model.sensor_adr[pos_sid])
        v_sadr = int(self.model.sensor_adr[vel_sid])
        return (aid, q_sadr, v_sadr, ff_nm)

    @staticmethod
    def quat_to_pitch_y(quat: np.ndarray) -> float:
        """Extract pitch angle (rad) around +Y from unit quaternion [qw, qx, qy, qz]."""
        qw, qx, qy, qz = quat
        return float(np.arctan2(2.0 * (qw * qy - qz * qx), 1.0 - 2.0 * (qx * qx + qy * qy)))

    def extract_state(self, data: mujoco.MjData) -> tuple[np.ndarray, float]:
        """Return 4D LQR state [x, x_dot, pitch - theta_eq, pitch_rate] and raw pitch."""
        x = 0.5 * float(data.xpos[self.wr_bid][0] + data.xpos[self.wl_bid][0])

        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.wr_bid, self._vel_r, 0)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.wl_bid, self._vel_l, 0)
        x_dot = 0.5 * float(self._vel_r[3] + self._vel_l[3])

        q = data.qpos[self.free_qpos_adr + 3 : self.free_qpos_adr + 7]
        pitch = self.quat_to_pitch_y(q)

        # World-frame angular velocity Y component (equals qvel[4] when roll=yaw=0)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.base_bid, self._vel_base, 0)
        pitch_rate = float(self._vel_base[1])

        s = np.array([x, x_dot, pitch - self.cfg.theta_eq_rad, pitch_rate], dtype=float)
        return s, pitch

    def apply_control(self, data: mujoco.MjData) -> ControlTelemetry:
        """Compute LQR wheel torques and PD+FF leg-hold torques, writing to data.ctrl."""
        s, pitch = self.extract_state(data)
        tau_total = float(-np.dot(self.K, s))
        tau_w_raw = 0.5 * tau_total
        tau_w_cmd = float(np.clip(tau_w_raw, -self.cfg.wheel_torque_limit_nm, self.cfg.wheel_torque_limit_nm))
        wheel_sat = abs(tau_w_raw) > self.cfg.wheel_torque_limit_nm

        data.ctrl[self.wr_act_id] = tau_w_cmd
        data.ctrl[self.wl_act_id] = tau_w_cmd

        max_leg_raw = 0.0
        max_leg_cmd = 0.0
        leg_sat = False
        for aid, qadr, vadr, ff_nm in self.leg_channels:
            q_leg = float(data.qpos[qadr])
            v_leg = float(data.qvel[vadr])
            tau_l_raw = -self.cfg.leg_kp * q_leg - self.cfg.leg_kd * v_leg + ff_nm
            tau_l_cmd = float(np.clip(tau_l_raw, -self.cfg.leg_torque_limit_nm, self.cfg.leg_torque_limit_nm))
            data.ctrl[aid] = tau_l_cmd
            if abs(tau_l_raw) > self.cfg.leg_torque_limit_nm:
                leg_sat = True
            max_leg_raw = max(max_leg_raw, abs(tau_l_raw))
            max_leg_cmd = max(max_leg_cmd, abs(tau_l_cmd))

        return ControlTelemetry(
            x_m=float(s[0]),
            x_dot_mps=float(s[1]),
            pitch_rad=pitch,
            pitch_err_rad=float(s[2]),
            pitch_rate_rps=float(s[3]),
            wheel_tau_raw_nm=tau_w_raw,
            wheel_tau_cmd_nm=tau_w_cmd,
            max_leg_tau_raw_nm=max_leg_raw,
            max_leg_tau_cmd_nm=max_leg_cmd,
            wheel_saturated=wheel_sat,
            leg_saturated=leg_sat,
        )

    def apply_control_from_estimate(
        self,
        data: mujoco.MjData,
        est: EstimatedState,
        *,
        pitch_ref_rad: Optional[float] = None,
        x_ref_m: float = 0.0,
        x_dot_ref_mps: float = 0.0,
        u_ff_nm: float = 0.0,
        pitch_override: Optional[float] = None,
    ) -> ControlTelemetry:
        """Compute LQR wheel torques and PD+FF leg-hold torques from ESTIMATED state.

        This is the Phase 6/7 integration point: controller uses ONLY estimated states
        (from IMU + wheel encoders via StateEstimator), not ground truth.

        Args:
            data: MuJoCo data for writing ctrl outputs and leg joint PD+FF
            est: EstimatedState from StateEstimator.update()
            pitch_ref_rad: Optional absolute pitch reference (rad). If None, uses theta_eq.
            x_ref_m: Moving position reference (m), default 0.0 for Phase 6 balancing.
            x_dot_ref_mps: Velocity reference (m/s), default 0.0 for Phase 6 balancing.
            u_ff_nm: Total wheel feedforward torque (Nm), default 0.0.
            pitch_override: Optional raw pitch for telemetry (uses est.pitch_err_rad + theta_eq if None)

        Returns:
            ControlTelemetry with estimated state values and actuator commands.
        """
        # Determine pitch reference: theta_eq for balance, or commanded pitch_ref for locomotion
        pitch_ref = pitch_ref_rad if pitch_ref_rad is not None else self.cfg.theta_eq_rad

        # Build LQR state vector relative to moving reference [x_ref, x_dot_ref, pitch_ref, 0]
        pitch_err_from_ref = est.pitch_err_rad + self.cfg.theta_eq_rad - pitch_ref

        s = np.array(
            [
                est.x_m - x_ref_m,
                est.x_dot_mps - x_dot_ref_mps,
                pitch_err_from_ref,
                est.pitch_rate_rps,
            ],
            dtype=float,
        )

        # Compute wheel torque from feedforward + LQR feedback
        tau_total = u_ff_nm + float(-np.dot(self.K, s))
        tau_w_raw = 0.5 * tau_total
        tau_w_cmd = float(np.clip(tau_w_raw, -self.cfg.wheel_torque_limit_nm, self.cfg.wheel_torque_limit_nm))
        wheel_sat = abs(tau_w_raw) > self.cfg.wheel_torque_limit_nm

        data.ctrl[self.wr_act_id] = tau_w_cmd
        data.ctrl[self.wl_act_id] = tau_w_cmd

        # Leg PD+FF (strictly from simulated joint-position and joint-velocity sensors)
        max_leg_raw = 0.0
        max_leg_cmd = 0.0
        leg_sat = False
        for aid, q_sadr, v_sadr, ff_nm in self.leg_sensor_channels:
            q_leg = float(data.sensordata[q_sadr])
            v_leg = float(data.sensordata[v_sadr])
            tau_l_raw = -self.cfg.leg_kp * q_leg - self.cfg.leg_kd * v_leg + ff_nm
            tau_l_cmd = float(np.clip(tau_l_raw, -self.cfg.leg_torque_limit_nm, self.cfg.leg_torque_limit_nm))
            data.ctrl[aid] = tau_l_cmd
            if abs(tau_l_raw) > self.cfg.leg_torque_limit_nm:
                leg_sat = True
            max_leg_raw = max(max_leg_raw, abs(tau_l_raw))
            max_leg_cmd = max(max_leg_cmd, abs(tau_l_cmd))

        # Telemetry: use estimated state, raw pitch for display
        pitch_raw = pitch_override if pitch_override is not None else est.pitch_err_rad + self.cfg.theta_eq_rad

        return ControlTelemetry(
            x_m=est.x_m,
            x_dot_mps=est.x_dot_mps,
            pitch_rad=pitch_raw,
            pitch_err_rad=pitch_err_from_ref,  # Error relative to pitch_ref
            pitch_rate_rps=est.pitch_rate_rps,
            wheel_tau_raw_nm=tau_w_raw,
            wheel_tau_cmd_nm=tau_w_cmd,
            max_leg_tau_raw_nm=max_leg_raw,
            max_leg_tau_cmd_nm=max_leg_cmd,
            wheel_saturated=wheel_sat,
            leg_saturated=leg_sat,
        )
