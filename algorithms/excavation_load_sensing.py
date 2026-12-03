"""
Algorithm Set 3 (Excavation Strategy): Load-Sensing Adaptive Regolith Yield Controller.

Monitors conveyor belt speed / motor torque load during digging:
  - If belt slows under heavy sand load -> slows chassis forward creep to prevent stall.
  - If belt spins freely (shallow sand)   -> accelerates creep to keep buckets 100% full.
  - Alternates excavation lanes between Cycle 1 & Cycle 2 to always dig fresh regolith.
"""
import math
import numpy as np
from .config import wrap_angle


class AdaptiveExcavationController:
    """Closed-loop load-sensing excavation controller."""

    def __init__(self, target_belt_rad_s: float = 6.5, base_creep_rad_s: float = 0.55):
        self.target_belt_spd = target_belt_rad_s
        self.base_creep = base_creep_rad_s

    def get_cycle_target(self, cycle: int):
        """Alternate Y-lane per cycle so each pass cuts into untouched regolith mound (8.05, 3.00)."""
        y_lane = 2.94 if (cycle % 2 == 0) else 3.06
        return (7.58, y_lane)

    def compute_dig_drive(
        self,
        est_yaw: float,
        measured_belt_rad_s: float = None,
        base_creep: float = None,
        visual_mound_y: float = None,
        visual_mound_x: float = None,
    ):
        """
        Compute (v_lin_rad, v_ang_rad, conv_tilt, conv_spd) during EXCAVATE state.
        If visual_mound_y / visual_mound_x (m) is provided by stereo camera, centers and paces onto the pile!
        """
        creep = base_creep if base_creep is not None else self.base_creep
        if visual_mound_x is not None and visual_mound_x > 0.56:
            # Pile center is still ahead of scoop tip (+0.24m) -> close distance quickly
            creep = max(creep, 1.45)
        elif measured_belt_rad_s is not None:
            load_ratio = abs(measured_belt_rad_s) / max(self.target_belt_spd, 0.1)
            scale = float(np.clip(load_ratio, 0.50, 1.35))
            creep = creep * scale

        err_yaw = wrap_angle(0.0 - est_yaw)
        if visual_mound_y is not None:
            # Blend visual sand-mound centering directly into steering
            err_yaw = 0.45 * err_yaw + 0.55 * float(np.clip(math.atan2(visual_mound_y, 0.85), -0.45, 0.45))

        v_ang = float(np.clip(2.4 * err_yaw, -1.4, 1.4))
        return creep, v_ang, 0.03, self.target_belt_spd
