"""
Interactive Stereo Camera Calibration Tool for Dual 2MP Cameras.
Generates `stereo_calib.npz` required for rectified stereo depth on your real rover.

Usage:
  python calibrate_stereo.py --cam-mode dual --left-cam 0 --right-cam 1
  python calibrate_stereo.py --cam-mode sbs --left-cam 0

Controls:
  SPACE : Capture calibration pair (when checkerboard corners are green)
  C     : Compute calibration & save stereo_calib.npz (need >= 10 pairs)
  Q     : Quit
"""
import argparse
import platform
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Waveshare OS02G10 Stereo Camera Calibration")
    parser.add_argument("--cam-mode", choices=["sbs", "dual"], default="sbs")
    parser.add_argument("--sbs-res", choices=["2560x720", "3840x1080"], default="2560x720")
    parser.add_argument("--left-cam", type=int, default=0)
    parser.add_argument("--right-cam", type=int, default=1)
    parser.add_argument("--cols", type=int, default=9, help="Inner checkerboard corners horizontally")
    parser.add_argument("--rows", type=int, default=6, help="Inner checkerboard corners vertically")
    parser.add_argument("--square-m", type=float, default=0.025, help="Checkerboard square size in meters")
    parser.add_argument("--out", default="stereo_calib.npz")
    args = parser.parse_args()

    sbs_w, sbs_h = (int(v) for v in args.sbs_res.split("x"))
    mjpg = cv2.VideoWriter_fourcc(*"MJPG")
    backend = cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY
    if args.cam_mode == "sbs":
        cap_l = cv2.VideoCapture(args.left_cam, backend)
        cap_r = None
        cap_l.set(cv2.CAP_PROP_FOURCC, mjpg)
        cap_l.set(cv2.CAP_PROP_FRAME_WIDTH, sbs_w)
        cap_l.set(cv2.CAP_PROP_FRAME_HEIGHT, sbs_h)
    else:
        cap_l = cv2.VideoCapture(args.left_cam, backend)
        cap_r = cv2.VideoCapture(args.right_cam, backend)
        for c in (cap_l, cap_r):
            c.set(cv2.CAP_PROP_FOURCC, mjpg)
            c.set(cv2.CAP_PROP_FRAME_WIDTH, sbs_w // 2)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, sbs_h)

    board = (args.cols, args.rows)
    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_m

    obj_pts, img_pts_l, img_pts_r = [], [], []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    img_size = None

    print(f"Show a {args.cols}x{args.rows} checkerboard ({args.square_m*1000:.0f}mm squares).")
    print("Press SPACE to capture (>=12 varied poses), C to calibrate & save, Q to quit.")

    while True:
        if args.cam_mode == "sbs":
            ok, frame = cap_l.read()
            if not ok:
                continue
            mid = frame.shape[1] // 2
            fl, fr = frame[:, :mid], frame[:, mid:]
        else:
            ok1, fl = cap_l.read()
            ok2, fr = cap_r.read()
            if not (ok1 and ok2):
                continue

        img_size = (fl.shape[1], fl.shape[0])
        gl = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)

        found_l, c_l = cv2.findChessboardCorners(gl, board, None)
        found_r, c_r = cv2.findChessboardCorners(gr, board, None)

        vis_l = cv2.resize(fl, (640, 360))
        vis_r = cv2.resize(fr, (640, 360))
        status = f"Pairs: {len(obj_pts)} | L:{found_l} R:{found_r} (SPACE=capture, C=save)"
        vis = np.hstack([vis_l, vis_r])
        cv2.putText(vis, status, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0) if (found_l and found_r) else (0, 140, 255), 2)
        cv2.imshow("2MP Stereo Calibration", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and found_l and found_r:
            c_l = cv2.cornerSubPix(gl, c_l, (11, 11), (-1, -1), criteria)
            c_r = cv2.cornerSubPix(gr, c_r, (11, 11), (-1, -1), criteria)
            obj_pts.append(objp)
            img_pts_l.append(c_l)
            img_pts_r.append(c_r)
            print(f"Captured pair #{len(obj_pts)}")
        elif key == ord("c") and len(obj_pts) >= 10:
            print("Computing stereo calibration...")
            _, k1, d1, _, _ = cv2.calibrateCamera(obj_pts, img_pts_l, img_size, None, None)
            _, k2, d2, _, _ = cv2.calibrateCamera(obj_pts, img_pts_r, img_size, None, None)
            rms, k1, d1, k2, d2, R, T, E, F = cv2.stereoCalibrate(
                obj_pts, img_pts_l, img_pts_r, k1, d1, k2, d2, img_size,
                criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC,
            )
            R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(k1, d1, k2, d2, img_size, R, T)
            map1_l, map2_l = cv2.initUndistortRectifyMap(k1, d1, R1, P1, img_size, cv2.CV_16SC2)
            map1_r, map2_r = cv2.initUndistortRectifyMap(k2, d2, R2, P2, img_size, cv2.CV_16SC2)
            np.savez(args.out, map1_l=map1_l, map2_l=map2_l, map1_r=map1_r, map2_r=map2_r, Q=Q, rms=rms)
            print(f"Saved {args.out} (RMS reprojection error = {rms:.3f} px)")
            break
        elif key == ord("q"):
            break

    cap_l.release()
    if cap_r:
        cap_r.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
