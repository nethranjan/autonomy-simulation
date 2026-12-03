"""
Modular Autonomy Algorithms Package for the Shaastra 2027 Caterpillar Challenge Rover.

Modules:
  - config.py                    : Arena dimensions, camera intrinsics, ArUco coordinates
  - perception_stereo_sgbm.py    : Fast StereoSGBM / StereoBM + IRLS Plane Fit + ArUco Pose
  - localization_imu_encoder.py  : Rule-compliant 6-DOF IMU + 4-wheel encoder dead reckoning
  - planner_astar_edt.py         : Set 1 Global Planner (8-connected A* + Cached EDT)
  - planner_hybrid_astar.py      : Set 2 Global Planner (Kinodynamic Hybrid A*)
  - controller_pure_pursuit.py   : Set 1 Controller (Pure Pursuit + Zero-Radius Pivot)
  - controller_mpc_skidsteer.py  : Set 2 Controller (Vectorized Receding-Horizon MPC)
  - controller_dwa_reactive.py   : Default Reactive Local Planner (DWA + EDT Shield)
  - excavation_load_sensing.py   : Set 3 Excavation (Load-sensing adaptive digging)
  - mission_fsm.py               : 8-State Autonomous Mission Executive
"""
from .config import (
    ARENA_X,
    ARENA_Y,
    BERM_X,
    BERM_Y,
    CAM_CX,
    CAM_CY,
    CAM_F,
    CAM_H,
    CAM_W,
    CELL_M,
    GRID_H,
    GRID_W,
    RAW_1MP_H,
    RAW_1MP_W,
    RAW_2MP_H,
    RAW_2MP_W,
    STEREO_BASELINE,
    wrap_angle,
)
from .perception_stereo_sgbm import StereoPerceptionFast
from .localization_imu_encoder import ImuWheelOdometry
from .planner_astar_edt import AStarEDTPlanner
from .planner_hybrid_astar import HybridAStarPlanner
from .controller_pure_pursuit import PurePursuitController
from .controller_mpc_skidsteer import SkidSteerMPCController
from .controller_dwa_reactive import DWAReactiveController
from .excavation_load_sensing import AdaptiveExcavationController
from .mission_fsm import AutonomousMissionFSM

__all__ = [
    "ARENA_X",
    "ARENA_Y",
    "BERM_X",
    "BERM_Y",
    "CAM_CX",
    "CAM_CY",
    "CAM_F",
    "CAM_H",
    "CAM_W",
    "CELL_M",
    "GRID_H",
    "GRID_W",
    "STEREO_BASELINE",
    "wrap_angle",
    "StereoPerceptionFast",
    "ImuWheelOdometry",
    "AStarEDTPlanner",
    "HybridAStarPlanner",
    "PurePursuitController",
    "SkidSteerMPCController",
    "DWAReactiveController",
    "AdaptiveExcavationController",
    "AutonomousMissionFSM",
]
