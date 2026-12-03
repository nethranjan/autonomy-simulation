# Autonomous 4WD Regolith Excavation Rover (Shaastra 2027 Caterpillar Autonomy Challenge)

Complete MuJoCo digital twin and real-hardware autonomy stack built around dual **Waveshare OV9281 1MP Global-Shutter Monochrome** stereo cameras (`290 mm` baseline, `64°` VFOV / `88°` HFOV) and compliant 6-DOF IMU + 4-wheel encoder dead reckoning (no GPS, compass, ultrasonic, proximity/wall-probing sensors, or bulldozing).

Every simulation launch randomizes all **3 Obstacle-Zone craters** (`40–50 cm`) and **6 Obstacle-Zone rocks**, testing full unknown-terrain navigation, regolith excavation, and Target Berm Box dumping.

---

## 1. Repository Files & Standalone Algorithms (`algorithms/`)

| File | Role | Algorithm & Why It Was Chosen |
| :--- | :--- | :--- |
| [`algorithms/config.py`](algorithms/config.py) | Shared Constants | Arena geometry (`9.0 m x 5.0 m`), Berm Box bounds (`BERM_X=(0.375,1.625)`, `BERM_Y=(0.300,1.200)`), OV9281 intrinsics (`1280x800` native -> `320x200` processing, `CAM_FOVY_DEG=64.0`, `STEREO_BASELINE=0.290`), ArUco marker coordinates, and `wrap_angle()`. |
| [`algorithms/perception_stereo_sgbm.py`](algorithms/perception_stereo_sgbm.py) | Stereo Vision & Mapping (`StereoPerceptionFast`) | **160x100 StereoSGBM + 2-Step IRLS Ground Plane Fitting (`< 13 ms`/frame):** Cancels chassis pitch/roll squat on tilled sand to classify points above ground (`dz > +6.5 cm` rocks) and below ground (`dz < -3.6 cm` craters within `2.65 m`), registers dense clusters on frame 1 with `12 cm` behind-face ray thickness projection, renders synchronized left/right OV9281 monochrome bounding boxes (`last_sbs_vis`), tracks regolith mound offsets (`mound_offset_x/y`), and supports grayscale/RGB ArUco PnP relocalization (`detect_aruco_pose`). |
| [`algorithms/localization_imu_encoder.py`](algorithms/localization_imu_encoder.py) | Rule-Compliant Odometry (`ImuWheelOdometry`) | **6-DOF IMU Gyro + 4-Wheel Encoder Dead Reckoning:** Integrates IMU Z-gyro yaw (`wz`), estimates roll/pitch via complementary filter, applies `0.92` skid-steer scrub factor during high-rate turns, and blends optional Starting/Construction Zone ArUco corrections. |
| [`algorithms/planner_astar_edt.py`](algorithms/planner_astar_edt.py) | Default Global Planner (`AStarEDTPlanner`) | **8-Connected A\* over Cached Euclidean Distance Transform (EDT):** Caches `scipy.ndimage.distance_transform_edt` when the occupancy map is static, finds the shortest path maximizing corridor clearance (`hard_radius_m=0.42 m`, `wall_margin_m=0.40 m`, `soft_radius_m=0.72 m`, `3.0`-cell safety floor > `0.29 m` rover half-width), escapes edge-inflated start/goal via `_nearest_free_cell()`, and line-of-sight smooths + `0.15 m` densifies waypoints. |
| [`algorithms/planner_hybrid_astar.py`](algorithms/planner_hybrid_astar.py) | Alternate Kinodynamic Planner (`HybridAStarPlanner`) | **Continuous `(x, y, theta)` Motion-Primitive Hybrid A\*:** Plans smooth curved skid-steer arcs (`0°, ±15°, ±32°`) with edge `_line_clear()` validation and falls back to `AStarEDTPlanner` in heavy clutter. |
| [`algorithms/controller_dwa_reactive.py`](algorithms/controller_dwa_reactive.py) | Default Reactive Controller (`DWAReactiveController`) | **Vectorized Dynamic Window Approach (DWA) with 3-Circle Footprint Shield:** Evaluates `60` `(v, w)` forward arcs (`1.10 s` horizon, `2.6x` sand lateral-scrub turn model, rear/center/front-nose circles at `-0.16 / 0 / +0.23 m`), scales speed dynamically in tight clutter (`< 1.85 m`) so turning radius tracks sharp bends, clamps non-worsening escape thresholds when grazing halos, enforces `>= 2.9 rad/s` sand static-friction pivot floor, and latches `_escape_turn_dir` to avoid oscillation. |
| [`algorithms/controller_pure_pursuit.py`](algorithms/controller_pure_pursuit.py) | Alternate Controller (`PurePursuitController`) | **Closest-Point Lookahead Pure Pursuit + Zero-Radius Pivot:** `0.50 m` lookahead from closest path index, `26°` pivot threshold with `2.9 rad/s` sand friction floor, and obstacle proximity throttling (`< 1.65 m`). |
| [`algorithms/controller_mpc_skidsteer.py`](algorithms/controller_mpc_skidsteer.py) | Alternate Controller (`SkidSteerMPCController`) | **Vectorized Receding-Horizon Skid-Steer MPC (`N=10`):** Models `2.6x` grouser sand scrub, `2.9 rad/s` pivot floor, perimeter wall shields, and 3-circle nose/rear obstacle costs. |
| [`algorithms/excavation_load_sensing.py`](algorithms/excavation_load_sensing.py) | Excavation Strategy (`AdaptiveExcavationController`) | **Load-Sensing Creep & Alternating-Lane Digging:** Alternates `y=3.06 / 2.94` lanes across Cycle 1 & Cycle 2 toward the `(8.05, 3.00)` regolith mound, uses stereo `mound_offset_x/y` + conveyor belt speed feedback to pace through the mound (`scoop tip = +0.239 m`), and prevents conveyor stalls. |
| [`algorithms/mission_fsm.py`](algorithms/mission_fsm.py) | 8-State Autonomy Executive (`AutonomousMissionFSM`) | Orchestrates `INIT_SCAN -> NAV_TO_EXCAVATION -> ALIGN_EXCAVATION -> EXCAVATE -> STOW_AND_BACKOUT -> SCAN_RETURN -> NAV_TO_CONSTRUCTION -> ALIGN_DUMP -> DUMP_BERM -> SCAN_DEPART` with nearest-edge panoramic gyro scans (`±26°`), path-commitment / U-turn hysteresis, conveyor stow interlock before reversing, and wall-guarded Construction Zone alignment facing `+X` inside `[0.85..1.44, 0.48..1.06]`. |

### Simulation & Hardware Scripts

| File | Purpose |
| :--- | :--- |
| [`autonomy_sim.py`](autonomy_sim.py) | Main MuJoCo full-autonomy simulator + `Waveshare OV9281` side-by-side stereo & occupancy dashboard. |
| [`sim_arena.py`](sim_arena.py) | Competition judge (`CompetitionJudge`), penalty checker (walls/rocks/craters), manual sandbox controls, and crater/rock randomizers. |
| [`sim.py`](sim.py) | Continuous bucket-conveyor belt synchronizer & rover manual viewer. |
| [`rover_hardware_bridge.py`](rover_hardware_bridge.py) | Ubuntu Intel i5 Mini PC Eco Mode runner (`15 Hz` vision / `20 Hz` control, 2-thread CPU cap, V4L2 MJPEG camera bridge, MCU serial bridge). |
| [`calibrate_stereo.py`](calibrate_stereo.py) | Checkerboard stereo calibration tool generating `stereo_calib.npz`. |
| [`build_rover_assets.py`](build_rover_assets.py), [`build_arena_assets.py`](build_arena_assets.py), [`build_arena_xml.py`](build_arena_xml.py) | Mesh, heightfield terrain, albedo texture, and XML generators. |

---

## 2. Commands & Usage Instructions

### Run MuJoCo Autonomous Simulation (`rover_workspace/`)

```powershell
cd "c:\mujoco simulation\rover_workspace"

# 1. Recommended Fast 2-Cycle View (Clean Side-by-Side OV9281 Cameras, No MuJoCo UI Panels)
python autonomy_sim.py --pace fast --random-start --no-ui

# 2. Clean OV9281 Camera View + Live Dynamic Occupancy Map / HUD Window
python autonomy_sim.py --pace fast --random-start --no-ui --hud

# 3. Full MuJoCo 3D Inspector + Side-by-Side OV9281 Dashboard
python autonomy_sim.py --pace fast --random-start

# 4. Headless Benchmark Test (e.g., 145 seconds simulated time, saves dashboard snapshot)
python -u autonomy_sim.py --headless 145 --pace fast --random-start

# 5. Alternate Pace / Planner / Controller Options
python autonomy_sim.py --pace balanced --planner hybrid_astar --controller mpc --matcher sgbm_fast --random-start
```

**CLI Flags (`autonomy_sim.py`):**
- `--pace {fast,balanced,competition_yield}`: Mission speed profile (`fast` targets 2 complete cycles comfortably under 3 minutes).
- `--random-start`: Spawns rover at a randomized Starting Zone `(x, y)` and N/S/E/W heading (`INIT_SCAN` handles all orientations).
- `--no-ui` / `--cam-view`: Hides MuJoCo left/right control sidebars and shows onboard stereo camera view cleanly.
- `--hud`: Forces the OpenCV OV9281 stereo + dynamic occupancy map dashboard open even with `--no-ui`.
- `--headless N`: Runs `N` simulated seconds without GUI and prints 3s judge telemetry.
- `--planner {astar,hybrid_astar}`, `--controller {dwa,pure_pursuit,mpc}`, `--matcher {sgbm_fast,bm}`.

### Manual Arena Sandbox Controls (`sim_arena.py`)

```powershell
python sim_arena.py --random-start
```
- **Up / Down / Left / Right**: Drive / Steer | **Enter**: Brake | **`[` / `]`**: Cycle cameras (`arena_overview`, `stereo_left`, `stereo_right`, `chase_cam`)
- **`6` / `7`**: Stow / Lower bucket conveyor | **`8`**: Toggle belt drive | **`Z` / `X`**: Tilt / Lower dump hopper | **`O`**: Open / close tailgate

### Real-World Deployment on Ubuntu Mini PC (Dual Waveshare OV9281)

1. **Calibrate dual cameras (creates `stereo_calib.npz`):**
   ```bash
   python3 calibrate_stereo.py --cam-mode dual --left-cam 0 --right-cam 1
   ```
   Hold a 9x6 (`25 mm`) checkerboard in view of both lenses; press `SPACE` to capture `>= 10` pairs, `C` to compute calibration, `Q` to quit.

2. **Run autonomous hardware loop (Intel i5 Balanced Eco Mode):**
   ```bash
   # Headless competition mode (15 Hz stereo, 20 Hz control, 2-thread CPU cap)
   python3 rover_hardware_bridge.py --pace fast --cam-mode dual --sbs-res 2560x800 --calib stereo_calib.npz

   # Bench debug with live OpenCV disparity window
   python3 rover_hardware_bridge.py --pace fast --cam-mode dual --sbs-res 2560x800 --calib stereo_calib.npz --gui
   ```

### Rebuild Arena or Rover Assets (Optional)

```powershell
python build_rover_assets.py
python build_arena_assets.py
python build_arena_xml.py
```

---

## 3. Summary of Verification & Audit Fixes Verified

- **Monte Carlo Random Start + Unknown Crater/Rock Stress Tests (`24s` each, `Penalties = (walls, rocks, craters)`):**
  - `Seed6_Exact_Repro`: `true=(7.35, 3.33)`, `NAV_TO_EXCAVATION`, **`penalties=(0,0,0)`**
  - `Random_Seed7` (westward start facing away from Obstacle Zone): `true=(6.83, 2.65)`, `NAV_TO_EXCAVATION`, **`penalties=(0,0,0)`**
  - `Random_Seed8`: `true=(6.88, 3.25)`, `NAV_TO_EXCAVATION`, **`penalties=(0,0,0)`**
  - `Random_Seed9`: `true=(6.50, 3.53)`, `NAV_TO_EXCAVATION`, **`penalties=(0,0,0)`**
- **Targeted Excavation + Berm Alignment Check (`test_exc_dump.py`):**
  - Scooped **`Hopper = 45` pellets** (`t=10.3s`), stowed & aligned cleanly into Berm Box (`t=17.1s`), and dumped **`Berm = 180 cm3`** (`t=21.4s`, **`penalties=(0,0,0)`**).
- **Full Random-Start 2-Cycle Headless Run (`autonomy_sim.py --headless 145 --pace fast --random-start`, starting `(0.55, 4.12)` facing North):**
  - Cycle 1 completed in **`69.7s`** (`Hopper=35`, `Berm=75 cm3`, **`penalties=(0,0,0)`**).
  - Cycle 2 reached Excavation at `t=92.3s`, scooped up to **`Hopper=80`** (`+49` new clods), navigated back cleanly, and reached `CONSTRUCTION ZONE (TARGET BERM)` (`pos=(1.35, 0.84)`) at **`t=02:09` (`129s`)** with **`Penalties: walls=0 rocks=0 craters=0`** before user requested halting background simulation runs.
