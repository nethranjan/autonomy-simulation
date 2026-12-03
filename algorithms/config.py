"""
Shared Rover & Arena Configuration Constants (Shaastra 2027 Caterpillar Challenge).
Used identically by both the MuJoCo simulation and the real rover deployment stack.
"""
import math
import numpy as np

# Arena & Occupancy Grid Geometry (9.0 m x 5.0 m)
ARENA_X = 9.0
ARENA_Y = 5.0
CELL_M = 0.10
GRID_W = int(round(ARENA_X / CELL_M))   # 90 cells
GRID_H = int(round(ARENA_Y / CELL_M))   # 50 cells

# Target Berm Box inside Construction Zone (1.25 m x 0.90 m)
BERM_X = (0.375, 1.625)
BERM_Y = (0.300, 1.200)

# Dual Waveshare OV9281 1MP Global-Shutter Monochrome Stereo Cameras
#   - Native resolution: 1280x800 (1MP, 16:10 aspect ratio, Global Shutter Monochrome)
#   - FOV (OV9281-110/120): 64 deg Vertical, 88 deg Horizontal, ~100 deg Diagonal
#   - Baseline: 290 mm (0.290 m, mounted on rover CAD pods at y = +/- 0.145 m)
RAW_2MP_W, RAW_2MP_H = 1280, 800
RAW_1MP_W, RAW_1MP_H = 1280, 800
CAM_W, CAM_H = 320, 200
CAM_FOVY_DEG = 64.0
CAM_F = (CAM_H / 2.0) / math.tan(math.radians(CAM_FOVY_DEG) / 2.0)  # 160.04 px at 320x200
CAM_CX, CAM_CY = CAM_W / 2.0, CAM_H / 2.0
STEREO_BASELINE = 0.290  # meters (290 mm CAD pod baseline)

# stereo_left mount in rover_chassis frame: pos=(0.324, +0.145, 0.246), pitch=-14.5 deg
CAM_POS_ROVER = np.array([0.324, 0.145, 0.246], dtype=np.float64)
_x_ax = np.array([0.0, -1.0, 0.0])
_y_ax = np.array([0.25, 0.0, 0.968])
_y_ax /= np.linalg.norm(_y_ax)
_z_ax = np.cross(_x_ax, _y_ax)
CAM_ROT_ROVER = np.column_stack([_x_ax, _y_ax, _z_ax])

# Starting Zone ArUco Fiducial World Coordinates (Page 12 Compliant: 25cm x 25cm)
ARUCO_WORLD_POS = {
    0: np.array([0.005, 3.750, 0.350]),  # West wall, facing +X
    1: np.array([0.650, 4.995, 0.350]),  # North wall, facing -Y
    2: np.array([1.600, 4.995, 0.350]),  # North wall, facing -Y
}
ARUCO_MARKER_SIZE_M = 0.250


def wrap_angle(a: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi
