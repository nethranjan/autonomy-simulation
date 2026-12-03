"""
Rule-Compliant Localization: 6-DOF IMU Gyro + 4-Wheel Encoder Dead Reckoning.
Strictly NO GPS, NO magnetic compass, NO wall-probing sensors (Page 7 Rules 2-4).

Works identically on the real rover (via update_from_sensors) and in MuJoCo simulation.
"""
import math
import numpy as np
from .config import ARENA_X, ARENA_Y, wrap_angle


class ImuWheelOdometry:
    """
    Fuses 6-DOF IMU gyroscope/accelerometer with 4-wheel quadrature encoders:
      - Integrates yaw from IMU Z-gyro (wz)
      - Estimates body roll & pitch via complementary filter (levels camera point cloud)
      - Integrates planar displacement from 4 wheel encoders with skid-steer turn correction
      - Supports ArUco visual pose relocalization in the Starting/Construction Zone
    """

    def __init__(self, wheel_radius_m: float = 0.100):
        self.wheel_r = wheel_radius_m
        self.x = 1.00
        self.y = 3.75
        self.yaw = 0.0
        self.roll = 0.0
        self.pitch = 0.0
        self.prev_enc = np.zeros(4, dtype=np.float64)

        # Optional MuJoCo sensor index bindings (populated by bind_mujoco)
        self._gyro_adr = None
        self._acc_adr = None
        self._enc_adrs = None

    def bind_mujoco(self, model, data):
        """Bind MuJoCo sensor addresses and lock initial Starting Zone pose."""
        import mujoco
        self._gyro_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
        self._acc_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accel")]
        self._enc_adrs = [
            model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)]
            for name in ("enc_fl", "enc_fr", "enc_rl", "enc_rr")
        ]
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rover_chassis")
        self.x = float(data.xpos[bid, 0])
        self.y = float(data.xpos[bid, 1])
        rmat = data.xmat[bid].reshape(3, 3)
        self.yaw = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
        self.roll = 0.0
        self.pitch = 0.0
        self.prev_enc = np.array([float(data.sensordata[a]) for a in self._enc_adrs])

    def set_pose(self, x: float, y: float, yaw: float, enc=None):
        """Initialize or relocalize rover pose (e.g. from Starting Zone ArUco markers)."""
        self.x = float(x)
        self.y = float(y)
        self.yaw = wrap_angle(float(yaw))
        self.roll = 0.0
        self.pitch = 0.0
        if enc is not None:
            self.prev_enc = np.asarray(enc, dtype=np.float64)

    def apply_aruco_correction(self, obs_x: float, obs_y: float, alpha: float = 0.65):
        """Blend visual ArUco position estimate into dead reckoning to eliminate cycle drift."""
        self.x = (1.0 - alpha) * self.x + alpha * float(obs_x)
        self.y = (1.0 - alpha) * self.y + alpha * float(obs_y)

    def update(self, data, dt: float):
        """MuJoCo convenience wrapper around update_from_sensors."""
        wx = float(data.sensordata[self._gyro_adr + 0])
        wy = float(data.sensordata[self._gyro_adr + 1])
        wz = float(data.sensordata[self._gyro_adr + 2])
        ax = float(data.sensordata[self._acc_adr + 0])
        ay = float(data.sensordata[self._acc_adr + 1])
        az = float(data.sensordata[self._acc_adr + 2])
        enc = [float(data.sensordata[a]) for a in self._enc_adrs]
        self.update_from_sensors((wx, wy, wz), (ax, ay, az), enc, dt)

    def update_from_sensors(self, gyro_rad_s, accel_m_s2, enc_rad, dt: float):
        """
        Real-rover hardware update step.
          gyro_rad_s : (wx, wy, wz) in rad/s from 6-DOF IMU
          accel_m_s2 : (ax, ay, az) in m/s^2 from 6-DOF IMU
          enc_rad    : [fl, fr, rl, rr] cumulative wheel angles in radians
          dt         : timestep in seconds
        """
        wx, wy, wz = gyro_rad_s
        ax, ay, az = accel_m_s2
        self.yaw = wrap_angle(self.yaw + wz * dt)

        # Complementary filter for body roll/pitch
        if abs(az) > 3.0:
            acc_roll = math.atan2(ay, az)
            acc_pitch = math.atan2(-ax, math.hypot(ay, az))
            self.roll = 0.985 * (self.roll + wx * dt) + 0.015 * acc_roll
            self.pitch = 0.985 * (self.pitch + wy * dt) + 0.015 * acc_pitch

        enc = np.asarray(enc_rad, dtype=np.float64)
        d_enc = enc - self.prev_enc
        self.prev_enc = enc

        d_left = 0.5 * (d_enc[0] + d_enc[2]) * self.wheel_r
        d_right = 0.5 * (d_enc[1] + d_enc[3]) * self.wheel_r
        ds = 0.5 * (d_left + d_right)
        if abs(wz) > 0.35:
            ds *= 0.92  # skid-steer scrub factor during sharp turns

        self.x = float(np.clip(self.x + ds * math.cos(self.yaw), 0.15, ARENA_X - 0.15))
        self.y = float(np.clip(self.y + ds * math.sin(self.yaw), 0.15, ARENA_Y - 0.15))
