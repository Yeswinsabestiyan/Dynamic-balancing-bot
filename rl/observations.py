"""Sensor-only observation builder for the Dynamic Balancing Bot RL environment."""

import sys
import numpy as np
import mujoco

from rl.config import DESC_ROOT

if str(DESC_ROOT) not in sys.path:
    sys.path.insert(0, str(DESC_ROOT))

from estimators.state_estimator import EstimatedState


# 14D observation order and physical normalization scales
OBS_NAMES = (
    "pitch_err_norm",
    "pitch_rate_norm",
    "x_dot_norm",
    "x_norm",
    "hip_R_pos_norm",
    "hip_R_vel_norm",
    "hip_L_pos_norm",
    "hip_L_vel_norm",
    "knee_R_pos_norm",
    "knee_R_vel_norm",
    "knee_L_pos_norm",
    "knee_L_vel_norm",
    "wheel_R_vel_norm",
    "wheel_L_vel_norm",
)

OBS_SCALES = np.array(
    [
        np.deg2rad(45.0),  # pitch_err_rad
        10.0,              # pitch_rate_rps
        2.0,               # x_dot_mps
        2.0,               # x_m
        0.9,               # hip_R_pos (rad, URDF limit +-0.9)
        10.0,              # hip_R_vel (rad/s, URDF limit 10)
        0.9,               # hip_L_pos
        10.0,              # hip_L_vel
        0.9,               # knee_R_pos
        10.0,              # knee_R_vel
        0.9,               # knee_L_pos
        10.0,              # knee_L_vel
        60.0,              # wheel_R_vel (rad/s, URDF limit 60)
        60.0,              # wheel_L_vel
    ],
    dtype=np.float32,
)

OBS_CLIP = 5.0


class SensorObservationExtractor:
    """Extracts normalized 14D observations strictly from StateEstimator + MuJoCo sensors."""

    SENSOR_NAMES = (
        "hip_R_pos",
        "hip_R_vel",
        "hip_L_pos",
        "hip_L_vel",
        "knee_R_pos",
        "knee_R_vel",
        "knee_L_pos",
        "knee_L_vel",
        "wheel_R_vel",
        "wheel_L_vel",
    )

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.sensor_adrs = [self._require_sensor_adr(name) for name in self.SENSOR_NAMES]

    def _require_sensor_adr(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            raise ValueError(f"Required sensor not found: {name}")
        return int(self.model.sensor_adr[sid])

    def build(self, est: EstimatedState, data: mujoco.MjData) -> np.ndarray:
        """Build clipped normalized observation vector from EstimatedState and sensordata."""
        joint_vals = [float(data.sensordata[adr]) for adr in self.sensor_adrs]
        raw = np.array(
            [
                est.pitch_err_rad,
                est.pitch_rate_rps,
                est.x_dot_mps,
                est.x_m,
                *joint_vals,
            ],
            dtype=np.float32,
        )
        normed = raw / OBS_SCALES
        return np.clip(normed, -OBS_CLIP, OBS_CLIP).astype(np.float32)


LOCO_OBS_NAMES = (
    *OBS_NAMES,
    "yaw_rate_norm",
    "target_vel_norm",
    "vel_err_norm",
)

LOCO_OBS_SCALES = np.array(
    [
        np.deg2rad(45.0),  # pitch_err_rad
        10.0,              # pitch_rate_rps
        2.0,               # x_dot_mps
        5.0,               # x_m (wider scale for multi-meter locomotion)
        0.9,               # hip_R_pos
        10.0,              # hip_R_vel
        0.9,               # hip_L_pos
        10.0,              # hip_L_vel
        0.9,               # knee_R_pos
        10.0,              # knee_R_vel
        0.9,               # knee_L_pos
        10.0,              # knee_L_vel
        60.0,              # wheel_R_vel
        60.0,              # wheel_L_vel
        5.0,               # yaw_rate_rps (from imu_gyro Z-axis)
        0.5,               # target_vel_mps
        0.5,               # vel_err_mps (target_vel - x_dot_mps)
    ],
    dtype=np.float32,
)


class LocomotionObservationExtractor(SensorObservationExtractor):
    """Extracts normalized 17D observations strictly from StateEstimator + sensors + target_vel."""

    def __init__(self, model: mujoco.MjModel) -> None:
        super().__init__(model)
        self.gyro_adr = self._require_sensor_adr("imu_gyro")

    def get_yaw_rate(self, data: mujoco.MjData) -> float:
        """Read sensor-only Z-axis angular velocity from imu_gyro."""
        return float(data.sensordata[self.gyro_adr + 2])

    def build_locomotion(
        self,
        est: EstimatedState,
        data: mujoco.MjData,
        target_vel_mps: float,
    ) -> np.ndarray:
        """Build clipped 17D normalized observation vector including yaw rate, target velocity, and error."""
        joint_vals = [float(data.sensordata[adr]) for adr in self.sensor_adrs]
        yaw_rate = self.get_yaw_rate(data)
        vel_err = float(target_vel_mps) - est.x_dot_mps
        raw = np.array(
            [
                est.pitch_err_rad,
                est.pitch_rate_rps,
                est.x_dot_mps,
                est.x_m,
                *joint_vals,
                yaw_rate,
                float(target_vel_mps),
                vel_err,
            ],
            dtype=np.float32,
        )
        normed = raw / LOCO_OBS_SCALES
        return np.clip(normed, -OBS_CLIP, OBS_CLIP).astype(np.float32)
