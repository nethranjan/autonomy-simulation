"""
Algorithm Set 2 (Trajectory Controller): Fast Receding-Horizon Skid-Steer MPC.

Evaluates vectorized candidate control rollouts over a 1.0s horizon (N=10, dt=0.1s),
minimizing cross-track path error, heading error, control effort, and obstacle proximity
in < 0.5 ms on CPU without external QP solver dependencies.
"""
import math
import numpy as np
from .config import ARENA_X, ARENA_Y, wrap_angle


class SkidSteerMPCController:
    """Lightweight vectorized Model Predictive Controller for 4WD skid-steer rovers."""

    def __init__(self, horizon_steps: int = 10, dt_mpc: float = 0.10, wheel_r: float = 0.100, track_w: float = 0.510):
        self.N = horizon_steps
        self.dt = dt_mpc
        self.wheel_r = wheel_r
        self.track_w = track_w
        self.prev_v = 0.0
        self.prev_w = 0.0

        # Precompute angular rate candidate grid (rad/s wheel differential)
        self.w_grid = np.linspace(-4.5, 4.5, 19, dtype=np.float32)

    def compute_control(self, pos_xy, yaw: float, path, goal_xy, speed_rad: float = 7.0, detections=None):
        """
        Returns (v_lin_rad, v_ang_rad, need_replan).
        """
        need_replan = False
        obs_pts = []
        min_det = 9.9
        if detections:
            for _, dist_m, ox, oy in detections:
                obs_pts.append((ox, oy))
                min_det = min(min_det, float(dist_m))
                if dist_m < 1.05:
                    need_replan = True

        # Find lookahead reference point starting from closest path index
        target = path[-1] if path else goal_xy
        if path and len(path) > 1:
            ci = int(np.argmin([math.hypot(pt[0] - pos_xy[0], pt[1] - pos_xy[1]) for pt in path]))
            for pt in path[ci:]:
                if math.hypot(pt[0] - pos_xy[0], pt[1] - pos_xy[1]) >= 0.50:
                    target = pt
                    break

        des_yaw = math.atan2(target[1] - pos_xy[1], target[0] - pos_xy[0])
        err_yaw = wrap_angle(des_yaw - yaw)

        # In-place pivot if facing > 28 deg away from path (with 2.9 rad/s sand static-friction floor)
        if abs(err_yaw) > math.radians(28.0):
            v_ang = float(np.clip(5.2 * err_yaw, -4.4, 4.4))
            if abs(v_ang) < 2.9:
                v_ang = 2.9 if err_yaw >= 0.0 else -2.9
            self.prev_v, self.prev_w = 0.0, v_ang
            return 0.0, v_ang, need_replan

        dist_goal = math.hypot(goal_xy[0] - pos_xy[0], goal_xy[1] - pos_xy[1])
        v_nom = speed_rad * min(1.0, max(0.35, dist_goal / 0.60))
        if min_det < 1.65:
            v_nom = min(v_nom, 4.6)

        # Vectorized rollout across candidate (v_rad, w_rad) pairs
        v_cands = np.array([v_nom * 0.4, v_nom * 0.7, v_nom], dtype=np.float32)
        V, W = np.meshgrid(v_cands, self.w_grid, indexing="ij")
        V = V.ravel()
        W = W.ravel()

        v_mps = V * self.wheel_r
        # Account for 2.6x grouser lateral scrub on dry tilled sand
        w_rps = (2.0 * W * self.wheel_r) / (self.track_w * 2.6)

        x = np.full_like(V, pos_xy[0])
        y = np.full_like(V, pos_xy[1])
        th = np.full_like(V, yaw)

        cost = 0.15 * np.abs(V - self.prev_v) + 0.25 * np.abs(W - self.prev_w)

        for _ in range(self.N):
            th = th + w_rps * self.dt
            cth, sth = np.cos(th), np.sin(th)
            x = x + v_mps * cth * self.dt
            y = y + v_mps * sth * self.dt
            nx = x + 0.23 * cth
            ny = y + 0.23 * sth
            rx = x - 0.16 * cth
            ry = y - 0.16 * sth

            # Track target point
            d2 = (x - target[0]) ** 2 + (y - target[1]) ** 2
            cost = cost + 1.4 * d2

            # Arena perimeter wall safety shield across 3-circle body
            wall_d = np.minimum(
                np.minimum(np.minimum(x, ARENA_X - x), np.minimum(y, ARENA_Y - y)),
                np.minimum(
                    np.minimum(np.minimum(nx, ARENA_X - nx), np.minimum(ny, ARENA_Y - ny)),
                    np.minimum(np.minimum(rx, ARENA_X - rx), np.minimum(ry, ARENA_Y - ry)),
                ),
            )
            cost = cost + np.where(wall_d < 0.34, (0.34 - wall_d) * 80.0, 0.0)

            # Soft obstacle repulsion along predicted trajectory (center + nose + rear)
            for ox, oy in obs_pts:
                od = np.minimum(
                    np.hypot(x - ox, y - oy),
                    np.minimum(np.hypot(nx - ox, ny - oy), np.hypot(rx - ox, ry - oy)),
                )
                cost = cost + np.where(od < 0.58, (0.58 - od) * 32.0, 0.0)

        # Terminal heading alignment cost
        th_err = np.arctan2(np.sin(des_yaw - th), np.cos(des_yaw - th))
        cost = cost + 1.8 * (th_err ** 2)

        best = int(np.argmin(cost))
        v_best = float(V[best])
        w_best = float(W[best])
        self.prev_v, self.prev_w = v_best, w_best
        return v_best, w_best, need_replan
