"""
8-State Autonomous Mission Executive (Hardware + Simulation Compatible).

States:
  INIT_SCAN -> NAV_TO_EXCAVATION -> ALIGN_EXCAVATION -> EXCAVATE ->
  STOW_AND_BACKOUT -> NAV_TO_CONSTRUCTION -> ALIGN_DUMP -> DUMP_BERM -> Repeat

Supports selectable:
  - pace       : 'fast' (~2m / 2 cycles), 'balanced' (~4.4m / 2 cycles), 'competition_yield' (~7.4m / 2 cycles)
  - planner    : AStarEDTPlanner (Set 1) or HybridAStarPlanner (Set 2)
  - controller : PurePursuitController (Set 1) or SkidSteerMPCController (Set 2)
"""
import math
import numpy as np
from .config import CELL_M, GRID_H, GRID_W, wrap_angle
from .excavation_load_sensing import AdaptiveExcavationController


class AutonomousMissionFSM:
    """Full autonomous mission executive returning hardware-ready actuator commands."""

    def __init__(self, odom, mapper, planner, controller, pace: str = "balanced"):
        self.odom = odom
        self.mapper = mapper
        self.planner = planner
        self.controller = controller
        self.pace = pace

        if pace == "fast":
            self.transit_speed = 7.4
            self.belt_speed = 6.5
            self.dig_duration = 8.0
            self.dig_pause = 2.2
            self.dig_speed = 0.88
        elif pace == "competition_yield":
            self.transit_speed = 4.5
            self.belt_speed = 6.5
            self.dig_duration = 14.0
            self.dig_pause = 2.7
            self.dig_speed = 0.50
        else:  # "balanced" (2 complete cycles in ~115s — safely under 3 mins with full sand yield!)
            self.transit_speed = 6.5
            self.belt_speed = 6.5
            self.dig_duration = 8.5
            self.dig_pause = 2.7
            self.dig_speed = 0.72

        self.excavator = AdaptiveExcavationController(
            target_belt_rad_s=self.belt_speed, base_creep_rad_s=self.dig_speed
        )
        self.reset()

    def reset(self):
        self.state = "INIT_SCAN"
        self.state_t0 = 0.0
        self.scan_phase = 0
        self.scan_sign = 0.0
        self.in_box_t0 = None
        self.cycle = 1
        self.path = []
        self.last_plan_t = -10.0
        self.exc_goal = (7.58, 3.00)
        self.const_goal = (1.35, 0.78)

    def _set_state(self, new_state: str, t: float):
        if new_state != self.state:
            print(f"[AUTONOMY t={t:5.1f}s | Cycle {self.cycle}] {self.state} -> {new_state}")
            self.state = new_state
            self.state_t0 = t
            self.scan_phase = 0
            self.scan_sign = 0.0
            self.in_box_t0 = None
            self.last_plan_t = -10.0

    def _scan_and_plan(self, center_yaw: float, goal_xy, sweep_deg: float = 32.0, dt_state: float = 0.0):
        """
        Panoramic gyro-closed-loop stereo scan while stationary (always picks nearest edge first),
        computes shortest A* path, and aligns heading with path[1] before moving!
        """
        sweep = math.radians(sweep_deg)
        if self.scan_sign == 0.0:
            d_plus = abs(wrap_angle(center_yaw + sweep - self.odom.yaw))
            d_minus = abs(wrap_angle(center_yaw - sweep - self.odom.yaw))
            self.scan_sign = 1.0 if d_plus <= d_minus else -1.0

        pos = (self.odom.x, self.odom.y)
        if self.scan_phase == 0:
            target_yaw = wrap_angle(center_yaw + self.scan_sign * sweep)
        elif self.scan_phase == 1:
            target_yaw = wrap_angle(center_yaw - self.scan_sign * sweep)
        else:
            self.path = self.planner.plan(
                self.mapper.get_obstacle_binary(), pos, goal_xy, start_yaw=self.odom.yaw
            )
            nxt = self.path[1] if len(self.path) > 1 else goal_xy
            target_yaw = math.atan2(nxt[1] - pos[1], nxt[0] - pos[0])

        err = wrap_angle(target_yaw - self.odom.yaw)
        if abs(err) < math.radians(10.0) or dt_state > 5.0:
            if self.scan_phase < 2 and dt_state <= 5.0:
                self.scan_phase += 1
            else:
                self.path = self.planner.plan(
                    self.mapper.get_obstacle_binary(), pos, goal_xy, start_yaw=self.odom.yaw
                )
                return 0.0, True
        v_ang = float(np.clip(5.2 * err, -4.4, 4.4))
        if abs(v_ang) < 3.2:
            v_ang = 3.2 if err >= 0 else -3.2
        return v_ang, False

    def _plan_and_track(self, goal_xy, t: float):
        pos = (self.odom.x, self.odom.y)
        if t - self.last_plan_t >= 0.30 or not self.path:
            new_path = self.planner.plan(
                self.mapper.get_obstacle_binary(), pos, goal_xy, start_yaw=self.odom.yaw
            )
            if self.path and len(self.path) >= 4:
                ci = int(np.argmin([math.hypot(pt[0] - pos[0], pt[1] - pos[1]) for pt in self.path]))
                rem_old = self.path[ci:]
                old_clear = len(rem_old) >= 4
                if old_clear and hasattr(self.planner, "inflated_blocked"):
                    blk = self.planner.inflated_blocked
                    for px, py in rem_old[:18]:
                        gx = int(np.clip(px / CELL_M - 0.5, 0, GRID_W - 1))
                        gy = int(np.clip(py / CELL_M - 0.5, 0, GRID_H - 1))
                        if blk[gy, gx]:
                            old_clear = False
                            break
                if old_clear and len(new_path) > len(rem_old) + 12:
                    new_path = rem_old
                elif old_clear and len(new_path) >= 2:
                    dx0, dy0 = rem_old[min(3, len(rem_old) - 1)][0] - pos[0], rem_old[min(3, len(rem_old) - 1)][1] - pos[1]
                    dx1, dy1 = new_path[min(3, len(new_path) - 1)][0] - pos[0], new_path[min(3, len(new_path) - 1)][1] - pos[1]
                    n0, n1 = math.hypot(dx0, dy0), math.hypot(dx1, dy1)
                    if n0 > 0.05 and n1 > 0.05:
                        dot = (dx0 * dx1 + dy0 * dy1) / (n0 * n1)
                        if dot < -0.25 and len(new_path) > len(rem_old) + 4:
                            new_path = rem_old
            self.path = new_path
            self.last_plan_t = t

        kwargs = {
            "speed_rad": self.transit_speed,
            "detections": self.mapper.detections,
        }
        if hasattr(self.controller, "horizon") and hasattr(self.planner, "dist_obs"):
            kwargs["dist_obs"] = self.planner.dist_obs

        v_lin, v_ang, need_replan = self.controller.compute_control(
            pos, self.odom.yaw, self.path, goal_xy, **kwargs
        )
        if need_replan:
            self.last_plan_t = -10.0
        return v_lin, v_ang

    def step(self, t: float, measured_belt_rad_s: float = None):
        """
        Real-rover step function.
        Returns tuple: (left_w_rad, right_w_rad, conv_tilt, conv_spd, dump_tilt, tailgate)
        """
        dt_state = t - self.state_t0
        pos = (self.odom.x, self.odom.y)

        v_lin, v_ang = 0.0, 0.0
        conv_tilt, conv_spd = -0.38, 0.0
        dump_tilt, tailgate = 0.0, 0.0

        if self.state == "INIT_SCAN":
            # Scan East (+26 to -26 deg, 140 deg HFOV total) from Starting Zone, plan shortest path, align & go!
            v_ang, done = self._scan_and_plan(0.0, self.exc_goal, sweep_deg=26.0, dt_state=dt_state)
            if done:
                self._set_state("NAV_TO_EXCAVATION", t)

        elif self.state == "NAV_TO_EXCAVATION":
            if math.hypot(self.exc_goal[0] - pos[0], self.exc_goal[1] - pos[1]) < 0.22:
                self._set_state("ALIGN_EXCAVATION", t)
            else:
                v_lin, v_ang = self._plan_and_track(self.exc_goal, t)

        elif self.state == "ALIGN_EXCAVATION":
            des_yaw = math.atan2(3.00 - pos[1], 8.10 - pos[0])
            err = wrap_angle(des_yaw - self.odom.yaw)
            if self.mapper.mound_offset_y is not None:
                # Visually center directly onto the observed regolith mound
                vis_err = float(np.clip(math.atan2(self.mapper.mound_offset_y, 0.90), -0.6, 0.6))
                err = 0.35 * err + 0.65 * vis_err
            if abs(err) < math.radians(7.0) or dt_state > 3.0:
                self._set_state("EXCAVATE", t)
                conv_tilt, conv_spd = 0.03, self.belt_speed
            else:
                v_ang = float(np.clip(5.2 * err, -4.4, 4.4))
                if abs(v_ang) < 2.9:
                    v_ang = 2.9 if err >= 0.0 else -2.9
                conv_tilt = -0.10

        elif self.state == "EXCAVATE":
            if dt_state < self.dig_duration and self.odom.x < 8.35:
                v_lin, v_ang, conv_tilt, conv_spd = self.excavator.compute_dig_drive(
                    self.odom.yaw,
                    measured_belt_rad_s=measured_belt_rad_s,
                    base_creep=self.dig_speed,
                    visual_mound_y=self.mapper.mound_offset_y,
                    visual_mound_x=getattr(self.mapper, "mound_offset_x", None),
                )
            elif dt_state < (self.dig_duration + self.dig_pause):
                conv_tilt, conv_spd = 0.02, self.belt_speed
            else:
                self._set_state("STOW_AND_BACKOUT", t)

        elif self.state == "STOW_AND_BACKOUT":
            # Page 8 Rule 4: Lift excavator completely clear of sand before reverse
            conv_tilt = -0.40
            if dt_state < 0.45:
                pass
            elif dt_state < 1.65 or (self.odom.x > 7.40 and dt_state < 2.6):
                v_lin = -4.2
            else:
                self._set_state("SCAN_RETURN", t)

        elif self.state == "SCAN_RETURN":
            # Scan West (pi +/- 26 deg, 140 deg HFOV total) from Excavation exit, choose optimal return path!
            v_ang, done = self._scan_and_plan(math.pi, self.const_goal, sweep_deg=26.0, dt_state=dt_state)
            if done:
                self._set_state("NAV_TO_CONSTRUCTION", t)

        elif self.state == "NAV_TO_CONSTRUCTION":
            if math.hypot(self.const_goal[0] - pos[0], self.const_goal[1] - pos[1]) < 0.22 or (pos[0] <= 1.48 and 0.48 <= pos[1] <= 1.08):
                self._set_state("ALIGN_DUMP", t)
            else:
                v_lin, v_ang = self._plan_and_track(self.const_goal, t)

        elif self.state == "ALIGN_DUMP":
            # BERM_X=(0.375..1.625), BERM_Y=(0.300..1.200): park inside [0.85..1.44, 0.48..1.06] facing EAST (+X)
            # so rear dump hopper overhangs the center of the Berm Box and pulse moves away from walls.
            in_box = (0.85 <= self.odom.x <= 1.44 and 0.48 <= self.odom.y <= 1.06)
            err = wrap_angle(0.0 - self.odom.yaw)
            if in_box or (dt_state > 3.6 and self.odom.x <= 1.68 and self.odom.y >= 0.45):
                if self.in_box_t0 is None:
                    self.in_box_t0 = t
                if abs(err) < math.radians(16.0) or (t - self.in_box_t0) > 2.6:
                    self._set_state("DUMP_BERM", t)
                    conv_tilt, dump_tilt, tailgate = 0.10, -0.75, 1.32
                else:
                    v_ang = float(np.clip(4.8 * err, -4.4, 4.4))
                    if abs(v_ang) < 3.0:
                        v_ang = 3.0 if err >= 0.0 else -3.0
            else:
                des = math.atan2(0.76 - self.odom.y, 1.18 - self.odom.x)
                turn_err = wrap_angle(des - self.odom.yaw)
                # Guard against driving into South (y=0) or West (x=0) walls
                wall_hazard = (self.odom.y < 0.48 and math.sin(self.odom.yaw) < -0.15) or (self.odom.x < 0.65 and math.cos(self.odom.yaw) < -0.15)
                if abs(turn_err) > math.radians(22.0) or wall_hazard:
                    v_ang = float(np.clip(4.8 * turn_err, -4.4, 4.4))
                    if abs(v_ang) < 3.0:
                        v_ang = 3.0 if turn_err >= 0.0 else -3.0
                else:
                    v_lin = 3.6
                    v_ang = float(np.clip(3.8 * turn_err, -3.5, 3.5))

        elif self.state == "DUMP_BERM":
            if dt_state < 0.65:
                conv_tilt, dump_tilt, tailgate = 0.10, -0.75, 1.32
            elif dt_state < 3.55:
                v_lin = 0.90 * math.sin(2.0 * math.pi * 1.6 * dt_state) + 0.30
                conv_tilt, dump_tilt, tailgate = 0.10, -0.75, 1.32
            elif dt_state < 4.25:
                conv_tilt, dump_tilt, tailgate = -0.38, 0.0, 0.0
            else:
                self.cycle += 1
                self.exc_goal = self.excavator.get_cycle_target(self.cycle)
                self._set_state("SCAN_DEPART", t)

        elif self.state == "SCAN_DEPART":
            # Quick scan East (0 +/- 26 deg) from Construction Zone before Cycle 2+ departure
            v_ang, done = self._scan_and_plan(0.0, self.exc_goal, sweep_deg=26.0, dt_state=dt_state)
            if done:
                self._set_state("NAV_TO_EXCAVATION", t)

        left_w = float(np.clip(v_lin - v_ang, -10.0, 10.0))
        right_w = float(np.clip(v_lin + v_ang, -10.0, 10.0))
        return left_w, right_w, conv_tilt, conv_spd, dump_tilt, tailgate
