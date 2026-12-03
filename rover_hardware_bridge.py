"""
Intel i5 Mini PC (Ubuntu Linux) Hardware Autonomy Runner for Waveshare OS02G10.

Configured for Balanced Eco Mode:
  - CPU Capped       : 2 threads (OMP/OPENBLAS/MKL/OpenCV) + Linux CPU affinity {0, 1}
                       (~10-15% i5 load -> saves battery Watt-hours for BCP_energy)
  - Loop Rates       : 15 Hz Vision (StereoSGBM_3WAY) + 20 Hz Control/Odometry
  - Camera           : Waveshare OS02G10 via V4L2 MJPEG (2560x720 SBS default, BUFFERSIZE=1)
  - MCU Serial Bridge: Auto-detects /dev/ttyUSB0 or /dev/ttyACM0 (Arduino / ESP32 / STM32)
  - Headless Default : Zero GUI overhead during competition run (pass --gui for debug view)

Usage on Ubuntu Mini PC:
  python3 rover_hardware_bridge.py --pace balanced
  python3 rover_hardware_bridge.py --sbs-res 3840x1080 --gui   # bench debug mode
"""
import argparse
import os
import sys

# MUST limit BLAS/OpenMP threads BEFORE importing numpy / scipy / cv2
def _parse_early_threads():
    for i, a in enumerate(sys.argv):
        if a == "--threads" and i + 1 < len(sys.argv):
            return max(1, min(8, int(sys.argv[i + 1])))
    return 2

_NUM_THREADS = _parse_early_threads()
os.environ["OMP_NUM_THREADS"] = str(_NUM_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(_NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(_NUM_THREADS)
os.environ["NUMEXPR_NUM_THREADS"] = str(_NUM_THREADS)

import platform
import time
import cv2
import numpy as np

cv2.setNumThreads(_NUM_THREADS)
if hasattr(os, "sched_setaffinity"):
    try:
        os.sched_setaffinity(0, set(range(_NUM_THREADS)))
    except OSError:
        pass

from algorithms import (
    CAM_H,
    CAM_W,
    AStarEDTPlanner,
    AutonomousMissionFSM,
    DWAReactiveController,
    HybridAStarPlanner,
    ImuWheelOdometry,
    PurePursuitController,
    SkidSteerMPCController,
    StereoPerceptionFast,
)


def _auto_detect_serial_port(requested: str) -> str:
    if requested != "auto":
        return requested
    for candidate in ("/dev/ttyACM0", "/dev/ttyUSB0", "/dev/ttyACM1", "/dev/ttyUSB1", "COM3", "COM4"):
        if os.path.exists(candidate):
            return candidate
    return "/dev/ttyUSB0"


class HardwareInterface:
    """
    Physical Rover Abstraction Layer for Ubuntu Intel i5 Mini PC:
      - Waveshare OS02G10 USB Stereo Camera (V4L2 MJPEG, BUFFERSIZE=1 for zero stale-frame lag)
      - USB-Serial Microcontroller Bridge (Arduino / ESP32 / STM32) carrying:
          Telemetry IN  : wx,wy,wz,ax,ay,az,enc_fl,enc_fr,enc_rl,enc_rr[,belt_rad_s]\n
          Commands OUT  : DRV,left_w,right_w,ladder_us,belt_spd,dump_us,gate_us\n
    """

    def __init__(
        self,
        cam_mode="sbs",
        left_cam_id=0,
        right_cam_id=1,
        sbs_res="2560x720",
        serial_port="auto",
        baud=115200,
    ):
        self.cam_mode = cam_mode
        sbs_w, sbs_h = (int(v) for v in sbs_res.lower().split("x"))
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        backend = cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY

        if cam_mode == "sbs":
            print(f"[HARDWARE] Opening Waveshare OS02G10 SBS (ID={left_cam_id}, {sbs_w}x{sbs_h} MJPG)...")
            self.cap_l = cv2.VideoCapture(left_cam_id, backend)
            self.cap_r = None
            self.cap_l.set(cv2.CAP_PROP_FOURCC, mjpg)
            self.cap_l.set(cv2.CAP_PROP_FRAME_WIDTH, sbs_w)
            self.cap_l.set(cv2.CAP_PROP_FRAME_HEIGHT, sbs_h)
            self.cap_l.set(cv2.CAP_PROP_FPS, 30)
            self.cap_l.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            eye_w = sbs_w // 2
            print(f"[HARDWARE] Opening Dual USB Cameras (L={left_cam_id}, R={right_cam_id}, {eye_w}x{sbs_h})...")
            self.cap_l = cv2.VideoCapture(left_cam_id, backend)
            self.cap_r = cv2.VideoCapture(right_cam_id, backend)
            for cap in (self.cap_l, self.cap_r):
                cap.set(cv2.CAP_PROP_FOURCC, mjpg)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, eye_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, sbs_h)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.serial_port = _auto_detect_serial_port(serial_port)
        self.baud = baud
        self.ser = None
        self._init_serial()
        self.prev_enc = np.zeros(4, dtype=np.float64)

    def _init_serial(self):
        try:
            import serial
            self.ser = serial.Serial(self.serial_port, self.baud, timeout=0.01)
            print(f"[HARDWARE] MCU Serial connected: {self.serial_port} @ {self.baud} baud.")
        except Exception as e:
            print(f"[HARDWARE INFO] Serial unavailable ({e}); running in dry-run hardware mode.")
            self.ser = None

    def read_cameras(self):
        if self.cam_mode == "sbs":
            ret, frame = self.cap_l.read()
            if not ret:
                return None, None
            mid = frame.shape[1] // 2
            img_l = cv2.cvtColor(frame[:, :mid], cv2.COLOR_BGR2RGB)
            img_r = cv2.cvtColor(frame[:, mid:], cv2.COLOR_BGR2RGB)
            return img_l, img_r
        ret_l, img_l = self.cap_l.read()
        ret_r, img_r = self.cap_r.read()
        if not ret_l or not ret_r:
            return None, None
        return cv2.cvtColor(img_l, cv2.COLOR_BGR2RGB), cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB)

    def read_mcu_telemetry(self):
        """Drain latest CSV telemetry line from Arduino/ESP32/STM32 without blocking."""
        gyro = (0.0, 0.0, 0.0)
        accel = (0.0, 0.0, 9.81)
        enc = self.prev_enc.copy()
        belt_rad_s = None

        if self.ser and self.ser.in_waiting >= 16:
            latest_line = None
            while self.ser.in_waiting > 0:
                try:
                    raw = self.ser.readline().decode("utf-8", errors="ignore").strip()
                    if raw:
                        latest_line = raw
                except Exception:
                    break
            if latest_line:
                try:
                    parts = [float(p) for p in latest_line.split(",")]
                    if len(parts) >= 10:
                        gyro = (parts[0], parts[1], parts[2])
                        accel = (parts[3], parts[4], parts[5])
                        enc = np.array(parts[6:10], dtype=np.float64)
                        self.prev_enc = enc
                        if len(parts) >= 11:
                            belt_rad_s = parts[10]
                except ValueError:
                    pass
        return gyro, accel, enc, belt_rad_s

    def send_actuators(self, left_w_rad, right_w_rad, conv_tilt, conv_spd, dump_tilt, tailgate):
        servo_ladder_us = int(1500 + np.clip(conv_tilt / 0.40, -1.0, 1.0) * 500)
        servo_dump_us = int(1500 + np.clip(dump_tilt / 0.75, -1.0, 1.0) * 500)
        servo_gate_us = int(1000 + np.clip(tailgate / 1.32, 0.0, 1.0) * 1000)

        cmd = f"DRV,{left_w_rad:.2f},{right_w_rad:.2f},{servo_ladder_us},{conv_spd:.2f},{servo_dump_us},{servo_gate_us}\n"
        if self.ser:
            try:
                self.ser.write(cmd.encode("utf-8"))
            except Exception:
                pass

    def close(self):
        if self.cap_l:
            self.cap_l.release()
        if self.cap_r:
            self.cap_r.release()
        if self.ser:
            self.ser.close()


def main():
    parser = argparse.ArgumentParser(description="Intel i5 Mini PC Autonomy Runner (Balanced Eco Mode)")
    parser.add_argument("--pace", choices=["fast", "balanced", "competition_yield"], default="balanced")
    parser.add_argument("--planner", choices=["astar", "hybrid_astar"], default="astar")
    parser.add_argument("--controller", choices=["dwa", "pure_pursuit", "mpc"], default="dwa")
    parser.add_argument("--matcher", choices=["sgbm_fast", "bm"], default="sgbm_fast")
    parser.add_argument("--cam-mode", choices=["dual", "sbs"], default="dual",
                        help="dual = two Waveshare OV9281 1MP cams (default); sbs = single SBS USB")
    parser.add_argument("--sbs-res", choices=["2560x800", "2560x720", "3840x1080"], default="2560x800",
                        help="2560x800 (1280x800 per OV9281 eye), 2560x720, or 3840x1080")
    parser.add_argument("--left-cam", type=int, default=0)
    parser.add_argument("--right-cam", type=int, default=1)
    parser.add_argument("--calib", type=str, default=None, help="Optional stereo_calib.npz path")
    parser.add_argument("--port", default="auto", help="MCU serial port or 'auto'")
    parser.add_argument("--threads", type=int, default=2, help="CPU thread & affinity limit (default=2)")
    parser.add_argument("--vision-hz", type=float, default=15.0, help="Stereo perception rate (default=15 Hz)")
    parser.add_argument("--control-hz", type=float, default=20.0, help="Control/odometry rate (default=20 Hz)")
    parser.add_argument("--gui", action="store_true", help="Enable OpenCV debug window (headless by default)")
    args = parser.parse_args()

    hw = HardwareInterface(
        cam_mode=args.cam_mode,
        left_cam_id=args.left_cam,
        right_cam_id=args.right_cam,
        sbs_res=args.sbs_res,
        serial_port=args.port,
    )
    odom = ImuWheelOdometry(wheel_radius_m=0.100)
    mapper = StereoPerceptionFast(matcher=args.matcher, calib_file=args.calib)
    planner = HybridAStarPlanner() if args.planner == "hybrid_astar" else AStarEDTPlanner()
    if args.controller == "pure_pursuit":
        controller = PurePursuitController()
    elif args.controller == "mpc":
        controller = SkidSteerMPCController()
    else:
        controller = DWAReactiveController()
    fsm = AutonomousMissionFSM(odom, mapper, planner, controller, pace=args.pace)

    ctrl_dt = 1.0 / max(args.control_hz, 5.0)
    vision_dt = 1.0 / max(args.vision_hz, 2.0)

    print("=" * 72)
    print(f"INTEL i5 MINI PC ECO AUTONOMY | threads={_NUM_THREADS} | vision={args.vision_hz:.0f}Hz | ctrl={args.control_hz:.0f}Hz")
    print(f"  Camera: OS02G10 ({args.sbs_res} {args.cam_mode.upper()}) | Mode: {'GUI' if args.gui else 'HEADLESS'}")
    print(f"  Stack : planner={args.planner} | ctrl={args.controller} | matcher={args.matcher} | pace={args.pace}")
    print("=" * 72)

    t0 = time.perf_counter()
    prev_t = t0
    last_vision_t = -10.0

    try:
        while True:
            loop_start = time.perf_counter()
            dt = max(0.005, loop_start - prev_t)
            prev_t = loop_start
            t_rel = loop_start - t0

            # 1. Always update dead-reckoning odometry at 20 Hz
            gyro, accel, enc, belt_rad_s = hw.read_mcu_telemetry()
            odom.update_from_sensors(gyro, accel, enc, dt)

            # 2. Run StereoSGBM perception at throttled 15 Hz (saves i5 power & thermals)
            if (t_rel - last_vision_t) >= vision_dt:
                last_vision_t = t_rel
                img_l, img_r = hw.read_cameras()
                if img_l is not None and img_r is not None:
                    mapper.process_stereo_or_depth(img_l, img_r, odom.x, odom.y, odom.yaw)
                    if fsm.state in ("INIT_SCAN", "ALIGN_DUMP"):
                        aruco_pose = mapper.detect_aruco_pose(img_l, odom.yaw)
                        if aruco_pose is not None:
                            odom.apply_aruco_correction(aruco_pose[0], aruco_pose[1], alpha=0.45)

                    if args.gui:
                        hud = np.hstack([mapper.last_rgb_vis, mapper.last_disp_vis])
                        cv2.imshow("OS02G10 Bench Debug (Headless in Comp)", hud)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            break

            # 3. Step FSM & dispatch actuator setpoints to Arduino/ESP32/STM32
            cmds = fsm.step(t_rel, measured_belt_rad_s=belt_rad_s)
            hw.send_actuators(*cmds)

            # Sleep cleanly to allow i5 CPU C-states (reduces Watt-hour consumption)
            elapsed = time.perf_counter() - loop_start
            if elapsed < ctrl_dt:
                time.sleep(ctrl_dt - elapsed)

    except KeyboardInterrupt:
        print("\n[HARDWARE] Stopping rover motors safely...")
    finally:
        hw.send_actuators(0.0, 0.0, -0.38, 0.0, 0.0, 0.0)
        hw.close()
        if args.gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
