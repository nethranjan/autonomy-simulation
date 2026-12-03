"""
Algorithm Set 2 (Global Planner): Kinodynamic Hybrid A* in Continuous (x, y, theta) Space.

Generates smooth, continuous-curvature paths using skid-steer motion primitives
(straight, gentle left/right arc, sharp left/right arc) so the rover glides around
boulders without stopping to pivot. Falls back to AStarEDTPlanner if constrained.
"""
import heapq
import math
import numpy as np
from .config import ARENA_X, ARENA_Y, CELL_M, GRID_H, GRID_W, wrap_angle
from .planner_astar_edt import AStarEDTPlanner


class HybridAStarPlanner(AStarEDTPlanner):
    """Continuous-heading Hybrid A* planner with EDT soft repulsion and A* fallback."""

    def __init__(self, hard_radius_m=0.42, wall_margin_m=0.40, soft_radius_m=0.72, step_len_m=0.28):
        super().__init__(hard_radius_m, wall_margin_m, soft_radius_m)
        self.step_len = step_len_m
        self.yaw_bins = 24  # 15 deg resolution
        # Motion primitives: (delta_yaw_rad, curvature_penalty)
        self.primitives = (
            (0.0, 0.00),
            (math.radians(15.0), 0.04),
            (-math.radians(15.0), 0.04),
            (math.radians(32.0), 0.12),
            (-math.radians(32.0), 0.12),
        )

    def _yaw_bin(self, yaw: float) -> int:
        a = (wrap_angle(yaw) + math.pi) / (2.0 * math.pi)
        return int(a * self.yaw_bins) % self.yaw_bins

    def plan(self, obs_grid: np.ndarray, start_xy, goal_xy, start_yaw: float = 0.0):
        self._update_edt_cache(obs_grid)
        dist_obs = self._cached_dist_obs
        soft_cost = self._cached_soft_cost
        occ = self._cached_occ

        sx, sy = self._to_cell(*start_xy)
        gx, gy = self._to_cell(*goal_xy)
        blocked = (dist_obs < self.hard_cells) | occ
        self.inflated_blocked = blocked
        nsx, nsy = self._nearest_free_cell(blocked, sx, sy)
        ngx, ngy = self._nearest_free_cell(blocked, gx, gy)
        eff_start = self._to_world(nsx, nsy) if (nsx, nsy) != (sx, sy) else start_xy
        eff_goal = self._to_world(ngx, ngy) if (ngx, ngy) != (gx, gy) else goal_xy

        # Run fast Hybrid A* in continuous (x, y, yaw) space
        start_state = (float(eff_start[0]), float(eff_start[1]), float(start_yaw))
        start_key = (nsx, nsy, self._yaw_bin(start_yaw))
        g_score = {start_key: 0.0}
        came_from = {}
        state_map = {start_key: start_state}
        h0 = math.hypot(eff_goal[0] - eff_start[0], eff_goal[1] - eff_start[1])
        pq = [(h0, 0.0, start_key)]
        closed = set()

        expansions = 0
        max_expansions = 2200

        while pq and expansions < max_expansions:
            _, cur_g, cur_key = heapq.heappop(pq)
            if cur_key in closed:
                continue
            closed.add(cur_key)
            expansions += 1

            cx, cy, cyaw = state_map[cur_key]
            dist_goal = math.hypot(eff_goal[0] - cx, eff_goal[1] - cy)
            if dist_goal < 0.35 and self._line_clear((cx, cy), eff_goal, blocked):
                pts = [goal_xy]
                if eff_goal != goal_xy:
                    pts.append(eff_goal)
                k = cur_key
                while k in came_from:
                    px, py, _ = state_map[k]
                    pts.append((px, py))
                    k = came_from[k]
                if (nsx, nsy) != (sx, sy):
                    pts.append(eff_start)
                pts.append(start_xy)
                pts.reverse()
                return self._smooth_path(pts, blocked)

            for d_yaw, turn_pen in self.primitives:
                nyaw = wrap_angle(cyaw + d_yaw)
                nx = cx + self.step_len * math.cos(nyaw)
                ny = cy + self.step_len * math.sin(nyaw)
                if not (0.20 < nx < ARENA_X - 0.20 and 0.20 < ny < ARENA_Y - 0.20):
                    continue
                ncx, ncy = self._to_cell(nx, ny)
                if blocked[ncy, ncx] or not self._line_clear((cx, cy), (nx, ny), blocked):
                    continue

                nkey = (ncx, ncy, self._yaw_bin(nyaw))
                ng = cur_g + self.step_len + turn_pen + float(soft_cost[ncy, ncx]) * 0.15
                if ng < g_score.get(nkey, 1e9):
                    g_score[nkey] = ng
                    came_from[nkey] = cur_key
                    state_map[nkey] = (nx, ny, nyaw)
                    h = math.hypot(eff_goal[0] - nx, eff_goal[1] - ny)
                    heapq.heappush(pq, (ng + h * 1.05, ng, nkey))

        # Fallback to deterministic A* if Hybrid A* hits budget in tight clutter
        return super().plan(obs_grid, start_xy, goal_xy, start_yaw)
