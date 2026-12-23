"""Phase 5.1 State Estimator using IMU (2-state Pitch/Bias Kalman Filter) + Full-Chain Wheel Odometry.

Estimates the LQR state vector [x, x_dot, pitch_error, pitch_rate] from
simulated onboard sensors only (no MuJoCo ground-truth access).
"""

from dataclasses import dataclass
import numpy as np
import mujoco

from config.lqr_config import LQRConfig


@dataclass
class EstimatedState:
    """Estimated LQR state vector and filter diagnostics."""

    x_m: float              # Forward wheel-axle position (m), relative to start
    x_dot_mps: float        # Forward wheel-axle velocity (m/s)
    pitch_err_rad: float    # Pitch error from equilibrium (rad)
    pitch_rate_rps: float   # Bias-corrected pitch rate (rad/s)
    pitch_rad: float        # Absolute pitch (rad)
    gyro_bias_rps: float    # Estimated Y-axis gyro bias (rad/s)
    acc_gated: bool         # True when accelerometer update was gated out


class StateEstimator:
    """2-state pitch/bias Kalman filter + full kinematic-chain wheel odometry.

    Sensors used (by named MuJoCo lookup):
    - imu_acc: 3D proper acceleration in base_link frame
    - imu_gyro: 3D angular velocity in base_link frame
    - hip_R_pos, knee_R_pos, wheel_R_pos, hip_L_pos, knee_L_pos, wheel_L_pos
    - hip_R_vel, knee_R_vel, wheel_R_vel, hip_L_vel, knee_L_vel, wheel_L_vel
    """

    GRAVITY_MPS2 = 9.81

    def __init__(
        self,
        model: mujoco.MjModel,
        config: LQRConfig | None = None,
        gyro_bias_override_rps: float = 0.0,
    ) -> None:
        self.model = model
        self.cfg = config or LQRConfig()
        self.gyro_bias_override_rps = float(gyro_bias_override_rps)

        # Named sensor lookups
        self.imu_acc_id = self._require_sensor("imu_acc")
        self.imu_gyro_id = self._require_sensor("imu_gyro")

        self.joint_pos_ids = {
            name: self._require_sensor(f"{name}_pos")
            for name in ("hip_R", "knee_R", "wheel_R", "hip_L", "knee_L", "wheel_L")
        }
        self.joint_vel_ids = {
            name: self._require_sensor(f"{name}_vel")
            for name in ("hip_R", "knee_R", "wheel_R", "hip_L", "knee_L", "wheel_L")
        }

        self.wheel_radius = self.cfg.wheel_radius_m
        self.theta_eq = self.cfg.theta_eq_rad

        # 2-state Kalman filter parameters: state = [pitch (rad), gyro_bias (rad/s)]
        # Slow accelerometer time constant (~1-2s) prevents transient linear acceleration
        # from corrupting fast pitch dynamics while rejecting gyro bias.
        self._x_kf = np.array([self.theta_eq, 0.0], dtype=float)
        self._P = np.diag([0.05**2, 0.005**2])
        self._q_pitch = 1e-5
        self._q_bias = 2e-6
        self._r_acc_base = 4.0
        self._acc_sigma_mps2 = 0.20
        self._acc_gate_mps2 = 0.5
        self._gyro_gate_rps = 0.5

        # Odometry reference angles at reset
        self._pitch0 = self.theta_eq
        self._q0 = {k: 0.0 for k in self.joint_pos_ids}
        self._initialized = False

    def _require_sensor(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            raise ValueError(f"Sensor not found: {name}")
        return int(sid)

    def _read_scalar(self, sid: int, data: mujoco.MjData) -> float:
        return float(data.sensordata[self.model.sensor_adr[sid]])

    def _read_vec3(self, sid: int, data: mujoco.MjData) -> np.ndarray:
        adr = self.model.sensor_adr[sid]
        return np.asarray(data.sensordata[adr : adr + 3], dtype=float)

    @staticmethod
    def pitch_from_acc(acc: np.ndarray) -> float:
        """Compute pitch around +Y from base_link proper acceleration [ax, ay, az].

        At pitch +theta around +Y, proper acceleration is [-g*sin(theta), 0, g*cos(theta)],
        so atan2(-ax, az) = +theta.
        """
        return float(np.arctan2(-acc[0], acc[2]))

    def reset(self, data: mujoco.MjData | None = None) -> None:
        """Initialize pitch from imu_acc (if valid) and capture initial joint encoder zeros."""
        if data is not None:
            acc = self._read_vec3(self.imu_acc_id, data)
            acc_norm = float(np.linalg.norm(acc))
            if acc_norm > 1.0 and abs(acc_norm - self.GRAVITY_MPS2) <= self._acc_gate_mps2:
                init_pitch = self.pitch_from_acc(acc)
            else:
                init_pitch = self.theta_eq
            self._q0 = {k: self._read_scalar(sid, data) for k, sid in self.joint_pos_ids.items()}
        else:
            init_pitch = self.theta_eq
            self._q0 = {k: 0.0 for k in self.joint_pos_ids}

        self._pitch0 = init_pitch
        self._x_kf = np.array([init_pitch, 0.0], dtype=float)
        self._P = np.diag([0.05**2, 0.005**2])
        self._initialized = True

    def update(self, data: mujoco.MjData) -> EstimatedState:
        """Run one Kalman predict/update step and full-chain wheel odometry."""
        if not self._initialized:
            self.reset(data)

        dt = float(self.model.opt.timestep)

        # --- 1. Kalman Predict using IMU gyroscope Y-axis ---
        gyro = self._read_vec3(self.imu_gyro_id, data)
        omega_y_meas = float(gyro[1]) + self.gyro_bias_override_rps

        pitch_pred = self._x_kf[0] + (omega_y_meas - self._x_kf[1]) * dt
        bias_pred = self._x_kf[1]
        x_pred = np.array([pitch_pred, bias_pred], dtype=float)

        F = np.array([[1.0, -dt], [0.0, 1.0]], dtype=float)
        Q = np.diag([self._q_pitch * dt, self._q_bias * dt])
        P_pred = F @ self._P @ F.T + Q

        # --- 2. Gated Accelerometer Update ---
        acc = self._read_vec3(self.imu_acc_id, data)
        acc_norm = float(np.linalg.norm(acc))
        acc_dev = abs(acc_norm - self.GRAVITY_MPS2)
        acc_gated = (
            acc_dev > self._acc_gate_mps2
            or acc_norm < 1.0
            or abs(omega_y_meas) > self._gyro_gate_rps
        )

        if not acc_gated:
            z_acc = self.pitch_from_acc(acc)
            R_acc = self._r_acc_base * (1.0 + (acc_dev / self._acc_sigma_mps2) ** 2)
            y_innov = z_acc - x_pred[0]
            S = P_pred[0, 0] + R_acc
            K_kf = P_pred[:, 0] / S
            self._x_kf = x_pred + K_kf * y_innov
            I2 = np.eye(2, dtype=float)
            H = np.array([[1.0, 0.0]], dtype=float)
            self._P = (I2 - np.outer(K_kf, H)) @ P_pred
        else:
            self._x_kf = x_pred
            self._P = P_pred

        pitch = float(self._x_kf[0])
        gyro_bias = float(self._x_kf[1])
        pitch_rate = omega_y_meas - gyro_bias
        pitch_err = pitch - self.theta_eq

        # --- 3. Full-Chain Wheel Odometry ---
        # All joints (hip, knee, wheel) have +Y axis; world wheel angle = base_pitch + hip + knee + wheel_joint
        dq = {k: self._read_scalar(sid, data) - self._q0[k] for k, sid in self.joint_pos_ids.items()}
        dv = {k: self._read_scalar(sid, data) for k, sid in self.joint_vel_ids.items()}

        dtheta_base = pitch - self._pitch0
        theta_w_r = dtheta_base + dq["hip_R"] + dq["knee_R"] + dq["wheel_R"]
        theta_w_l = dtheta_base + dq["hip_L"] + dq["knee_L"] + dq["wheel_L"]
        x_m = self.wheel_radius * 0.5 * (theta_w_r + theta_w_l)

        omega_w_r = pitch_rate + dv["hip_R"] + dv["knee_R"] + dv["wheel_R"]
        omega_w_l = pitch_rate + dv["hip_L"] + dv["knee_L"] + dv["wheel_L"]
        x_dot_mps = self.wheel_radius * 0.5 * (omega_w_r + omega_w_l)

        return EstimatedState(
            x_m=float(x_m),
            x_dot_mps=float(x_dot_mps),
            pitch_err_rad=float(pitch_err),
            pitch_rate_rps=float(pitch_rate),
            pitch_rad=float(pitch),
            gyro_bias_rps=float(gyro_bias),
            acc_gated=bool(acc_gated),
        )
