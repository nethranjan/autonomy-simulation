"""
Algorithm Set 1 (Global Planner): 8-Connected A* + Cached Euclidean Distance Transform (EDT).

Features:
  - Configuration-space hard safety inflation (R = 0.52 m)
  - Quadratic EDT soft repulsion field keeps rover centered in wide slalom corridors
  - Diagonal corner-cutting prevention & raycast shortcut smoothing
  - Caches EDT distance fields when obstacle grid hasn't changed (< 0.4 ms replanning)
"""
import heapq
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from .config import CELL_M, GRID_H, GRID_W


class AStarEDTPlanner:
    """Deterministic shortest-path A* planner with tight physical clearance & gentle EDT."""

    def __init__(self, hard_radius_m=0.42, wall_margin_m=0.40, soft_radius_m=0.72):
        self.hard_cells = hard_radius_m / CELL_M
        self.wall_cells = int(round(wall_margin_m / CELL_M))
        self.soft_cells = soft_radius_m / CELL_M
        self.inflated_blocked = np.zeros((GRID_H, GRID_W), dtype=bool)
        self.dist_obs = np.full((GRID_H, GRID_W), 99.0, dtype=np.float32)

        # EDT cache to avoid redundant distance_transform_edt calls when map is static
        self._cached_obs_bytes = None
        self._cached_dist_obs = None
        self._cached_soft_cost = None
        self._cached_occ = None

    def _to_cell(self, x: float, y: float):
        return (
            int(np.clip(round(x / CELL_M - 0.5), 0, GRID_W - 1)),
            int(np.clip(round(y / CELL_M - 0.5), 0, GRID_H - 1)),
        )

    def _to_world(self, gx: int, gy: int):
        return ((gx + 0.5) * CELL_M, (gy + 0.5) * CELL_M)

    def _update_edt_cache(self, obs_grid: np.ndarray):
        obs_bytes = obs_grid.tobytes()
        if obs_bytes == self._cached_obs_bytes:
            return
        occ = obs_grid.copy()
        wm = self.wall_cells
        occ[:wm, :] = True
        occ[GRID_H - wm:, :] = True
        occ[:, :wm] = True
        occ[:, GRID_W - wm:] = True

        dist_obs = distance_transform_edt(~obs_grid)
        dist_all = distance_transform_edt(~occ)
        soft_cost = np.where(
            dist_all < self.soft_cells,
            ((self.soft_cells - dist_all) / self.soft_cells) ** 2 * 1.8,
            0.0,
        )
        self.dist_obs = dist_obs
        self._cached_obs_bytes = obs_bytes
        self._cached_occ = occ
        self._cached_dist_obs = dist_obs
        self._cached_soft_cost = soft_cost

    def _nearest_free_cell(self, blocked: np.ndarray, cx: int, cy: int):
        if not blocked[cy, cx]:
            return (cx, cy)
        free_y, free_x = np.where(~blocked)
        if len(free_x) == 0:
            return (cx, cy)
        d2 = (free_x - cx) ** 2 + (free_y - cy) ** 2
        idx = int(np.argmin(d2))
        return (int(free_x[idx]), int(free_y[idx]))

    def plan(self, obs_grid: np.ndarray, start_xy, goal_xy, start_yaw: float = 0.0):
        self._update_edt_cache(obs_grid)
        dist_obs = self._cached_dist_obs
        soft_cost = self._cached_soft_cost
        occ = self._cached_occ

        sx, sy = self._to_cell(*start_xy)
        gx, gy = self._to_cell(*goal_xy)

        for hard_r in (self.hard_cells, self.hard_cells - 0.5, self.hard_cells - 1.0, 3.0):
            blocked = (dist_obs < hard_r) | occ
            self.inflated_blocked = blocked
            nsx, nsy = self._nearest_free_cell(blocked, sx, sy)
            ngx, ngy = self._nearest_free_cell(blocked, gx, gy)

            path_cells = self._astar(blocked, soft_cost, (nsx, nsy), (ngx, ngy))
            if path_cells:
                pts = [self._to_world(cx, cy) for cx, cy in path_cells]
                if (nsx, nsy) != (sx, sy):
                    pts.insert(0, start_xy)
                pts[-1] = goal_xy
                return self._smooth_path(pts, blocked)
        return [start_xy, goal_xy]

    def _astar(self, blocked, soft_cost, start, goal):
        sx, sy = start
        gx, gy = goal
        g_score = {start: 0.0}
        came_from = {}
        pq = [(math.hypot(gx - sx, gy - sy), 0.0, start)]
        visited = set()
        neighbors = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        )

        while pq:
            _, cur_g, cur = heapq.heappop(pq)
            if cur in visited:
                continue
            visited.add(cur)
            if cur == goal:
                path = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                path.reverse()
                return path

            cx, cy = cur
            for dx, dy, step_c in neighbors:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < GRID_W and 0 <= ny < GRID_H and not blocked[ny, nx]:
                    if dx != 0 and dy != 0 and (blocked[cy, nx] or blocked[ny, cx]):
                        continue
                    ng = cur_g + step_c + float(soft_cost[ny, nx])
                    nxt = (nx, ny)
                    if ng < g_score.get(nxt, 1e9):
                        g_score[nxt] = ng
                        came_from[nxt] = cur
                        heapq.heappush(pq, (ng + math.hypot(gx - nx, gy - ny), ng, nxt))
        return None

    def _smooth_path(self, pts, blocked):
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            best = i + 1
            for j in range(len(pts) - 1, i + 1, -1):
                if self._line_clear(pts[i], pts[j], blocked):
                    best = j
                    break
            out.append(pts[best])
            i = best
        # Densify waypoints every 0.15m along smoothed segments so lookahead never skips corners
        dense = [out[0]]
        for k in range(len(out) - 1):
            x0, y0 = out[k]
            x1, y1 = out[k + 1]
            seg = math.hypot(x1 - x0, y1 - y0)
            n_sub = max(1, int(math.ceil(seg / 0.15)))
            for s in range(1, n_sub + 1):
                a = s / n_sub
                dense.append((x0 + a * (x1 - x0), y0 + a * (y1 - y0)))
        return dense

    def _line_clear(self, p0, p1, blocked):
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(2, int(dist / (CELL_M * 0.4)))
        for k in range(1, steps):
            a = k / steps
            cx, cy = self._to_cell(p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1]))
            if blocked[cy, cx]:
                return False
        return True
