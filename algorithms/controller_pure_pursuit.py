"""
Algorithm Set 1 (Trajectory Controller): Adaptive Pure Pursuit with Zero-Radius Pivot.

- Picks a lookahead target L along the planned path.
- Decouples sharp turns (> 32 deg): stops forward drive and pivots cleanly in place
  so the rover never swings wide into nearby boulders or craters.
- Smoothly decelerates as the rover approaches the final goal.
"""
import math
import numpy as np
from .config import wrap_angle


class PurePursuitController:
    """Adaptive lookahead Pure Pursuit skid-steer controller (high-speed tuned)."""

    def __init__(self, lookahead_m: float = 0.50, pivot_thresh_deg: float = 26.0):
        self.lookahead = lookahead_m
        self.pivot_thresh_rad = math.radians(pivot_thresh_deg)

    def compute_control(self, pos_xy, yaw: float, path, goal_xy, speed_rad: float = 7.0, detections=None):
        """
        Returns (v_lin_rad, v_ang_rad, need_replan).
        """
        need_replan = False
        min_det = 9.9
        if detections:
            for _, dist_m, _, _ in detections:
                min_det = min(min_det, float(dist_m))
                if dist_m < 1.05:
                    need_replan = True

        target = path[-1] if path else goal_xy
        if path and len(path) > 1:
            ci = int(np.argmin([math.hypot(pt[0] - pos_xy[0], pt[1] - pos_xy[1]) for pt in path]))
            for pt in path[ci:]:
                if math.hypot(pt[0] - pos_xy[0], pt[1] - pos_xy[1]) >= self.lookahead:
                    target = pt
                    break

        dx = target[0] - pos_xy[0]
        dy = target[1] - pos_xy[1]
        des_yaw = math.atan2(dy, dx)
        err_yaw = wrap_angle(des_yaw - yaw)

        if abs(err_yaw) > self.pivot_thresh_rad:
            v_lin = 0.0
            v_ang = float(np.clip(5.2 * err_yaw, -4.4, 4.4))
            if abs(v_ang) < 2.9:
                v_ang = 2.9 if err_yaw >= 0.0 else -2.9
        else:
            dist_goal = math.hypot(goal_xy[0] - pos_xy[0], goal_xy[1] - pos_xy[1])
            spd = speed_rad * min(1.0, max(0.35, dist_goal / 0.60))
            if min_det < 1.65:
                spd = min(spd, 4.6)
            v_lin = spd * max(0.25, math.cos(err_yaw))
            v_ang = float(np.clip(4.8 * err_yaw, -4.4, 4.4))

        return v_lin, v_ang, need_replan
