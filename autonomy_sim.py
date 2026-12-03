"""
100% Autonomous Rover Simulation for the Shaastra 2027 Caterpillar Autonomy Challenge.

Uses the exact same modular `algorithms/` package as the real rover (`rover_hardware_bridge.py`):
  - algorithms/perception_stereo_sgbm.py   (Fast half-res StereoSGBM_3WAY / StereoBM + IRLS ground fit)
  - algorithms/localization_imu_encoder.py (IMU gyro + 4-wheel encoder dead reckoning, no GPS/compass)
  - algorithms/planner_astar_edt.py        (Set 1: A* + Cached EDT) or planner_hybrid_astar.py (Set 2)
  - algorithms/controller_pure_pursuit.py  (Set 1: Pure Pursuit) or controller_mpc_skidsteer.py (Set 2)
  - algorithms/excavation_load_sensing.py  (Set 3: Adaptive load-sensing digging)
  - algorithms/mission_fsm.py              (8-State Autonomous Mission Executive)

Usage:
  python autonomy_sim.py                                    # Balanced mode (2 cycles in ~4.4 mins)
  python autonomy_sim.py --pace fast                        # Fast mode (2 cycles in ~2.0 mins)
  python autonomy_sim.py --pace competition_yield           # Max sand mode (2 cycles in ~7.4 mins)
  python autonomy_sim.py --planner hybrid_astar --controller mpc
  python autonomy_sim.py --random-start
"""
import argparse
import math
import os
import time
import cv2
import numpy as np
import mujoco
import mujoco.viewer

from sim import BucketBeltSynchronizer
from sim_arena import CompetitionJudge, apply_random_start, randomize_craters, randomize_rocks, BERM_X, BERM_Y
from algorithms import (
    ARENA_X,
    ARENA_Y,
    CELL_M,
    GRID_H,
    GRID_W,
    AStarEDTPlanner,
    AutonomousMissionFSM,
    DWAReactiveController,
    HybridAStarPlanner,
    ImuWheelOdometry,
    PurePursuitController,
    SkidSteerMPCController,
    StereoPerceptionFast,
)


class MuJoCoActuatorBridge:
    """Binds AutonomousMissionFSM output commands to MuJoCo actuators + rollover safety."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.act = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
            for i in range(model.nu)
        }
        self.head_spin_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "conv_head_spin")
        self.head_dof = model.jnt_dofadr[self.head_spin_jnt]

    def get_belt_speed(self, data: mujoco.MjData) -> float:
        return float(data.qvel[self.head_dof])

    def apply(self, data: mujoco.MjData, odom: ImuWheelOdometry, fsm: AutonomousMissionFSM, cmds):
        # Anti-Rollover Watchdog: upright if tilted > 42 deg
        if abs(odom.roll) > math.radians(42.0) or abs(odom.pitch) > math.radians(42.0):
            data.qpos[2] = 0.08
            data.qpos[3] = 1.0
            data.qpos[4] = 0.0
            data.qpos[5] = 0.0
            data.qpos[6] = 0.0
            data.qvel[:] = 0.0
            fsm.last_plan_t = -10.0
            odom.roll = 0.0
            odom.pitch = 0.0

        left_w, right_w, conv_tilt, conv_spd, dump_tilt, tailgate = cmds
        data.ctrl[self.act["fl_drive"]] = left_w
        data.ctrl[self.act["rl_drive"]] = left_w
        data.ctrl[self.act["fr_drive"]] = right_w
        data.ctrl[self.act["rr_drive"]] = right_w
        data.ctrl[self.act["conveyor_tilt"]] = conv_tilt
        data.ctrl[self.act["conveyor_drive"]] = conv_spd
        data.ctrl[self.act["dump_tilt"]] = dump_tilt
        data.ctrl[self.act["tailgate_open"]] = tailgate


def render_dashboard(mapper: StereoPerceptionFast, fsm: AutonomousMissionFSM, odom: ImuWheelOdometry,
                     judge: CompetitionJudge, data: mujoco.MjData):
    """Compose a 960x540 live OpenCV Dashboard (OV9281 Left | OV9281 Right | Disparity + 2D Map)."""
    top = np.hstack([mapper.last_rgb_vis, mapper.last_right_vis, mapper.last_disp_vis])  # 200 x 960
    panel = np.full((340, top.shape[1], 3), (32, 34, 38), dtype=np.uint8)
    ox0, oy0, scale = 25, 12, 60
    mw, mh = int(ARENA_X * scale), int(ARENA_Y * scale)  # 540 x 300

    def w2p(x, y):
        return (int(ox0 + x * scale), int(oy0 + (ARENA_Y - y) * scale))

    cv2.rectangle(panel, w2p(0.0, 5.0), w2p(9.0, 0.0), (135, 165, 195), -1)  # sand
    cv2.rectangle(panel, w2p(0.0, 5.0), w2p(2.0, 2.5), (110, 175, 110), -1)  # start
    cv2.rectangle(panel, w2p(0.0, 1.5), w2p(2.0, 0.0), (165, 130, 105), -1)  # construction
    cv2.rectangle(panel, w2p(7.5, 5.0), w2p(9.0, 0.0), (175, 130, 200), -1)  # excavation
    cv2.rectangle(panel, w2p(BERM_X[0], BERM_Y[1]), w2p(BERM_X[1], BERM_Y[0]), (45, 45, 225), 2)

    infl = fsm.planner.inflated_blocked
    obs_raw = mapper.get_obstacle_binary()
    for gy in range(GRID_H):
        for gx in range(GRID_W):
            wx, wy = (gx + 0.5) * CELL_M, (gy + 0.5) * CELL_M
            if obs_raw[gy, gx]:
                color = (30, 40, 240) if mapper.rock_hits[gy, gx] >= mapper.crater_hits[gy, gx] else (0, 145, 255)
                cv2.circle(panel, w2p(wx, wy), 4, color, -1)
            elif infl[gy, gx] and 0.5 < wx < 8.5 and 0.5 < wy < 4.5:
                px, py = w2p(wx, wy)
                panel[max(0, py - 2):py + 2, max(0, px - 2):px + 2] = (
                    0.65 * panel[max(0, py - 2):py + 2, max(0, px - 2):px + 2] + 0.35 * np.array([40, 40, 180])
                ).astype(np.uint8)

    if len(fsm.path) >= 2:
        pts = np.array([w2p(p[0], p[1]) for p in fsm.path], dtype=np.int32)
        cv2.polylines(panel, [pts], False, (255, 245, 40), 2, cv2.LINE_AA)

    rp = w2p(odom.x, odom.y)
    fov_len = 2.4
    p_l = w2p(odom.x + fov_len * math.cos(odom.yaw + 0.62), odom.y + fov_len * math.sin(odom.yaw + 0.62))
    p_r = w2p(odom.x + fov_len * math.cos(odom.yaw - 0.62), odom.y + fov_len * math.sin(odom.yaw - 0.62))
    cv2.line(panel, rp, p_l, (220, 255, 220), 1, cv2.LINE_AA)
    cv2.line(panel, rp, p_r, (220, 255, 220), 1, cv2.LINE_AA)
    cv2.circle(panel, rp, 8, (255, 255, 255), -1)
    cv2.circle(panel, rp, 8, (20, 20, 20), 2)
    tip = w2p(odom.x + 0.35 * math.cos(odom.yaw), odom.y + 0.35 * math.sin(odom.yaw))
    cv2.arrowedLine(panel, rp, tip, (20, 180, 20), 2, tipLength=0.45)
    cv2.rectangle(panel, w2p(0.0, 5.0), w2p(9.0, 0.0), (20, 200, 240), 2)

    rx0 = ox0 + mw + 12
    h_pos = data.xpos[judge.hopper_body_id]
    h_rot = data.xmat[judge.hopper_body_id].reshape(3, 3)
    in_h, in_b = 0, 0
    for pid in judge.pellet_ids:
        p = data.xpos[pid]
        if BERM_X[0] <= p[0] <= BERM_X[1] and BERM_Y[0] <= p[1] <= BERM_Y[1] and p[2] < 0.18:
            in_b += 1
        else:
            loc = h_rot.T @ (p - h_pos)
            if -0.005 <= loc[0] <= 0.198 and -0.156 <= loc[1] <= 0.156 and -0.002 <= loc[2] <= 0.145:
                in_h += 1

    mm, ss = divmod(int(data.time), 60)
    hud_lines = [
        ("AUTONOMY", (80, 240, 255)),
        (f"Cycle: {fsm.cycle}", (255, 255, 255)),
        (f"Time: {mm:02d}:{ss:02d}", (220, 220, 220)),
        ("State:", (180, 180, 180)),
        (fsm.state[:12], (100, 255, 140)),
        (fsm.state[12:] if len(fsm.state) > 12 else "", (100, 255, 140)),
        (f"Hopper: {in_h}", (120, 200, 255)),
        (f"Berm: {in_b*15}cc", (100, 255, 180)),
        (f"Walls: {judge.wall_rams}", (80, 80, 255) if judge.wall_rams else (180, 230, 180)),
        (f"Rocks: {judge.rock_hits}", (80, 80, 255) if judge.rock_hits else (180, 230, 180)),
        (f"Craters: {judge.crater_hits}", (80, 80, 255) if judge.crater_hits else (180, 230, 180)),
    ]
    for i, (txt, col) in enumerate(hud_lines):
        if txt:
            cv2.putText(panel, txt, (rx0, 24 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    cv2.putText(panel, "DYNAMIC OCCUPANCY MAP (RED=ROCK, ORANGE=CRATER, CYAN=PATH)",
                (ox0, oy0 + mh + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (210, 215, 220), 1, cv2.LINE_AA)

    return np.vstack([top, panel])


def main():
    parser = argparse.ArgumentParser(description="Full Autonomous Shaastra 2027 Caterpillar Rover Simulation")
    parser.add_argument("--random-start", action="store_true", help="Random Starting Zone pose & N/S/E/W heading")
    parser.add_argument("--headless", type=float, default=0.0, help="Run headless for N seconds and save dashboard snapshots")
    parser.add_argument("--pace", choices=["fast", "balanced", "competition_yield"], default="fast")
    parser.add_argument("--planner", choices=["astar", "hybrid_astar"], default="astar")
    parser.add_argument("--controller", choices=["dwa", "pure_pursuit", "mpc"], default="dwa")
    parser.add_argument("--matcher", choices=["sgbm_fast", "bm"], default="sgbm_fast")
    parser.add_argument("--no-ui", "--cam-view", dest="no_ui", action="store_true",
                        help="Clean onboard Waveshare OS02G10 camera view without MuJoCo UI panels or extra dashboard window")
    parser.add_argument("--hud", action="store_true", help="Force OpenCV dashboard window open even with --no-ui")
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    randomize_craters()
    model = mujoco.MjModel.from_xml_path("arena.xml")
    data = mujoco.MjData(model)
    randomize_rocks(model, data)
    belt_sync = BucketBeltSynchronizer(model)
    judge = CompetitionJudge(model)

    if args.random_start:
        apply_random_start(model, data)

    for _ in range(75):
        belt_sync.update(data)
        mujoco.mj_step(model, data)

    odom = ImuWheelOdometry(wheel_radius_m=0.100)
    odom.bind_mujoco(model, data)
    mapper = StereoPerceptionFast(matcher=args.matcher)
    mapper.bind_mujoco(model)

    planner = HybridAStarPlanner() if args.planner == "hybrid_astar" else AStarEDTPlanner()
    if args.controller == "pure_pursuit":
        controller = PurePursuitController()
    elif args.controller == "mpc":
        controller = SkidSteerMPCController()
    else:
        controller = DWAReactiveController()
    fsm = AutonomousMissionFSM(odom, mapper, planner, controller, pace=args.pace)
    bridge = MuJoCoActuatorBridge(model)
    dt = model.opt.timestep

    if args.headless > 0.0:
        t_wall0 = time.perf_counter()
        print(f"Running headless autonomy test ({args.headless:.1f}s | planner={args.planner} | ctrl={args.controller} | matcher={args.matcher} | pace={args.pace})...")
        scratch = r"C:\Users\abhi1\.gemini\antigravity\brain\e5c79b9f-99bc-447e-92cb-ddfe65a1426e\scratch"
        os.makedirs(scratch, exist_ok=True)
        total_steps = int(args.headless / dt)
        for step in range(total_steps):
            belt_sync.update(data)
            mujoco.mj_step(model, data)
            odom.update(data, dt)
            judge.step(data)
            if step % 50 == 0:  # 10 Hz fast stereo vision + planner update
                mapper.process_frame(data, odom.x, odom.y, odom.yaw, odom.roll, odom.pitch)
            cmds = fsm.step(float(data.time), measured_belt_rad_s=bridge.get_belt_speed(data))
            bridge.apply(data, odom, fsm, cmds)

        dash = render_dashboard(mapper, fsm, odom, judge, data)
        cv2.imwrite(os.path.join(scratch, "autonomy_dash_final.png"), dash)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rover_chassis")
        tx, ty = float(data.xpos[bid, 0]), float(data.xpos[bid, 1])
        wall_elapsed = time.perf_counter() - t_wall0
        print(f"Wall time: {wall_elapsed:.2f}s for {args.headless:.1f}s sim ({args.headless/wall_elapsed:.2f}x real-time)")
        print(f"Odometry error at end: true=({tx:.2f},{ty:.2f}) vs est=({odom.x:.2f},{odom.y:.2f}) -> err={math.hypot(tx-odom.x, ty-odom.y):.3f} m")
        judge.print_status(data)
        return

    show_ui = not args.no_ui
    show_hud = args.hud or (not args.no_ui)

    print("=" * 72)
    print(f"FULL AUTONOMOUS MODE | planner={args.planner} | ctrl={args.controller} | matcher={args.matcher} | pace={args.pace}")
    if args.no_ui:
        print("  - Camera View (No UI): Waveshare OV9281 Side-by-Side (Left | Right) + UI-free stereo_left")
    else:
        print("  - MuJoCo 3D Window   : Press [ / ] to switch to stereo_left / chase_cam / arena_cam_1..3")
    if show_hud:
        print("  - OpenCV Dashboard   : Side-by-side OV9281 (Left | Right) + Depth + A* map (Q to exit)")
    print("=" * 72)

    # Render initial OV9281 stereo frame right on startup so camera view appears immediately
    mapper.process_frame(data, odom.x, odom.y, odom.yaw, odom.roll, odom.pitch)
    if show_hud:
        cv2.imshow("Waveshare OV9281 Stereo Dashboard", render_dashboard(mapper, fsm, odom, judge, data))
    else:
        cv2.imshow("Waveshare OV9281 Side-by-Side (Left | Right)", mapper.last_sbs_vis)
    cv2.waitKey(1)

    with mujoco.viewer.launch_passive(model, data, show_left_ui=show_ui, show_right_ui=show_ui) as viewer:
        if args.no_ui:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "stereo_left")
        else:
            viewer.cam.lookat[:] = [4.2, 2.5, 0.2]
            viewer.cam.distance = 8.4
            viewer.cam.azimuth = -112.0
            viewer.cam.elevation = -35.0

        step = 0
        while viewer.is_running():
            step_start = time.perf_counter()

            belt_sync.update(data)
            mujoco.mj_step(model, data)
            odom.update(data, dt)
            judge.step(data)

            if step % 50 == 0:  # 10 Hz fast stereo vision + Side-by-Side OV9281 view
                mapper.process_frame(data, odom.x, odom.y, odom.yaw, odom.roll, odom.pitch)
                if show_hud:
                    cv2.imshow("Waveshare OV9281 Stereo Dashboard", render_dashboard(mapper, fsm, odom, judge, data))
                else:
                    cv2.imshow("Waveshare OV9281 Side-by-Side (Left | Right)", mapper.last_sbs_vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            cmds = fsm.step(float(data.time), measured_belt_rad_s=bridge.get_belt_speed(data))
            bridge.apply(data, odom, fsm, cmds)
            viewer.sync()
            step += 1

            dt_remain = dt - (time.perf_counter() - step_start)
            if dt_remain > 0:
                time.sleep(dt_remain)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
