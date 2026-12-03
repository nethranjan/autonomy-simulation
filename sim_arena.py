"""
Shaastra 2027 Caterpillar Autonomy Challenge — Full 9m x 5m Arena Simulation.

Usage:
  python sim_arena.py                 # Start centered in Starting Zone facing +X
  python sim_arena.py --random-start  # Random Starting Zone pose & N/S/E/W heading (Rule 8)

Controls (Conflict-Free with MuJoCo Viewer):
  - Right-hand "Control" panel sliders work directly for all 8 actuators.
  - Keyboard Shortcuts (focus the MuJoCo window):
      Up / Down    : Drive forward / reverse
      Left / Right : Turn left / right
      Enter        : Stop wheels (brake)
      6 / 7        : Tilt bucket conveyor UP (stow) / DOWN (dig)
      8            : Toggle bucket conveyor belt drive ON / OFF
      Z / X        : Tilt rear dump hopper UP (dump) / DOWN (level)
      O            : Toggle rear tailgate meter door OPEN / CLOSED
      [ / ]        : Cycle cameras (arena_overview, arena_cam_1..3, stereo_left/right, chase_cam)
      R / Backspace: Upright & reset rover level on ground
"""
import argparse
import math
import time
import numpy as np
import mujoco
import mujoco.viewer

from sim import (
    BucketBeltSynchronizer,
    KEY_ENTER,
    KEY_BACKSPACE,
    KEY_RIGHT,
    KEY_LEFT,
    KEY_DOWN,
    KEY_UP,
)

# Exact Shaastra 2027 Arena Zones (meters)
BERM_X = (0.375, 1.625)   # 1.25 m
BERM_Y = (0.300, 1.200)   # 0.90 m
OBS_CRATERS = [
    (4.20, 4.15, 0.25),
    (4.55, 1.95, 0.24),
    (6.35, 3.15, 0.21),
]
# Each simulated regolith clod represents ~15 cm^3 of bulk excavated sand
CM3_PER_PELLET = 15.0


def classify_zone(x: float, y: float) -> str:
    if x <= 2.0 and y >= 2.5:
        return "STARTING ZONE"
    if x <= 2.0 and y <= 1.5:
        if BERM_X[0] <= x <= BERM_X[1] and BERM_Y[0] <= y <= BERM_Y[1]:
            return "CONSTRUCTION ZONE (TARGET BERM)"
        return "CONSTRUCTION ZONE"
    if x >= 7.5:
        return "EXCAVATION ZONE"
    return "OBSTACLE ZONE"


class CompetitionJudge:
    """Tracks live Shaastra 2027 Caterpillar Autonomy Challenge scoring & rule penalties."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        rover_body_names = {
            "rover_chassis", "fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel",
            "conveyor_ladder", "conv_head_pulley", "conv_tail_pulley",
            "dump_hopper", "dump_tailgate", "servo_horn", "servo_pusharm",
            "rear_lift_nut", "rear_lift_arm",
        }
        self.rover_mass_kg = float(sum(
            model.body_mass[bid]
            for bid in range(model.nbody)
            if (bname := (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "")) in rover_body_names
            or bname.startswith("bucket_")
        ))

        self.rover_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rover_chassis")
        self.hopper_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dump_hopper")

        # Collect geom IDs belonging to the rover, walls, and obstacle-zone boulders
        self.rover_geoms = set()
        self.wall_geoms = set()
        self.obs_rock_geoms = set()
        for gid in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid]) or ""
            if gname.startswith("wall_"):
                self.wall_geoms.add(gid)
            elif gname.startswith("rock_obs_"):
                self.obs_rock_geoms.add(gid)
            elif bname in (
                "rover_chassis", "fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel",
                "conveyor_ladder", "dump_hopper", "dump_tailgate",
            ) or bname.startswith("bucket_"):
                self.rover_geoms.add(gid)

        # Regolith pellet body IDs (discovered dynamically)
        self.pellet_ids = [
            bid for bid in range(model.nbody)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").startswith("regolith_")
        ]

        self.reset()

    def reset(self):
        self.wall_rams = 0
        self.rock_hits = 0
        self.crater_hits = 0
        self._last_wall_t = -10.0
        self._last_rock_t = -10.0
        self._last_crater_t = -10.0
        self._last_print_t = -10.0

    def step(self, data: mujoco.MjData):
        t = float(data.time)
        # Check contacts for wall rams & obstacle-zone boulder collisions (debounced 2.5s)
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            rover_hit = (g1 in self.rover_geoms) or (g2 in self.rover_geoms)
            if not rover_hit:
                continue
            other = g2 if g1 in self.rover_geoms else g1
            if other in self.wall_geoms and (t - self._last_wall_t) > 2.5:
                self.wall_rams += 1
                self._last_wall_t = t
                status = "RUN CANCELLED (3rd ram!)" if self.wall_rams >= 3 else f"-50 pts ({self.wall_rams}/2)"
                print(f"[PENALTY t={t:5.1f}s] WALL RAM DETECTED! {status}")
            elif other in self.obs_rock_geoms and (t - self._last_rock_t) > 2.5:
                self.rock_hits += 1
                self._last_rock_t = t
                print(f"[PENALTY t={t:5.1f}s] OBSTACLE ZONE BOULDER CONTACT! (-30 pts, count={self.rock_hits})")

        # Check obstacle-zone crater entry
        rx, ry = float(data.xpos[self.rover_body_id, 0]), float(data.xpos[self.rover_body_id, 1])
        if (t - self._last_crater_t) > 3.0:
            for cx, cy, cr in OBS_CRATERS:
                if math.hypot(rx - cx, ry - cy) < (cr + 0.15):
                    self.crater_hits += 1
                    self._last_crater_t = t
                    print(f"[PENALTY t={t:5.1f}s] OBSTACLE ZONE CRATER TRAVERSAL! (-30 pts, count={self.crater_hits})")
                    break

        # Print periodic competition scoreboard every 3.0s of sim time
        if t - self._last_print_t >= 3.0:
            self._last_print_t = t
            self.print_status(data)

    def print_status(self, data: mujoco.MjData):
        t = float(data.time)
        rx, ry = float(data.xpos[self.rover_body_id, 0]), float(data.xpos[self.rover_body_id, 1])
        h_pos = data.xpos[self.hopper_body_id]
        h_rot = data.xmat[self.hopper_body_id].reshape(3, 3)
        zone = classify_zone(rx, ry)

        in_berm = 0
        in_hopper = 0
        for pid in self.pellet_ids:
            p = data.xpos[pid]
            px, py, pz = float(p[0]), float(p[1]), float(p[2])
            if BERM_X[0] <= px <= BERM_X[1] and BERM_Y[0] <= py <= BERM_Y[1] and pz < 0.18:
                in_berm += 1
            else:
                # Exact hopper interior bounds in dump_hopper local frame (origin = rear hinge)
                loc = h_rot.T @ (p - h_pos)
                if -0.005 <= loc[0] <= 0.198 and -0.156 <= loc[1] <= 0.156 and -0.002 <= loc[2] <= 0.145:
                    in_hopper += 1

        berm_vol_cm3 = in_berm * CM3_PER_PELLET
        mins = max(t / 60.0, 1.0 / 60.0)
        bcp_mass = berm_vol_cm3 / (mins * self.rover_mass_kg) if in_berm > 0 else 0.0
        mm, ss = divmod(int(t), 60)
        print(
            f"[t={mm:02d}:{ss:02d}] {zone:31s} | pos=({rx:4.2f},{ry:4.2f}) | "
            f"Hopper={in_hopper:3d} | Berm={berm_vol_cm3:6.0f} cm3 | "
            f"BCP-mass={bcp_mass:6.2f} | Penalties: walls={self.wall_rams} rocks={self.rock_hits} craters={self.crater_hits}"
        )


def apply_random_start(model: mujoco.MjModel, data: mujoco.MjData):
    """Random position & N/S/E/W heading inside the Starting Zone (Page 3 Rule 8)."""
    rng = np.random.default_rng()
    x = float(rng.uniform(0.55, 1.45))
    y = float(rng.uniform(3.05, 4.45))
    yaw = float(rng.choice([0.0, math.pi / 2, math.pi, -math.pi / 2]))
    root_q = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
    data.qpos[root_q + 0] = x
    data.qpos[root_q + 1] = y
    data.qpos[root_q + 2] = 0.008
    data.qpos[root_q + 3] = math.cos(yaw / 2.0)
    data.qpos[root_q + 4] = 0.0
    data.qpos[root_q + 5] = 0.0
    data.qpos[root_q + 6] = math.sin(yaw / 2.0)
    mujoco.mj_forward(model, data)
    heading_name = {0.0: "EAST (+X)", math.pi / 2: "NORTH (+Y)", math.pi: "WEST (-X)", -math.pi / 2: "SOUTH (-Y)"}[yaw]
    print(f"Random Start Assigned: pos=({x:.2f}, {y:.2f}), heading={heading_name}")


def randomize_craters():
    """Randomize the 3 Obstacle-Zone craters every round & update arena heightfield/texture."""
    from build_arena_assets import build_heightfield_and_texture, generate_random_craters
    craters = generate_random_craters()
    build_heightfield_and_texture(craters=craters, quiet=True)
    OBS_CRATERS[:] = [(cx, cy, r) for cx, cy, r, _, _ in craters[:-1]]
    coords = ", ".join(f"({cx:.2f},{cy:.2f})" for cx, cy, _ in OBS_CRATERS)
    print(f"Randomized {len(OBS_CRATERS)} obstacle craters: {coords}")


def randomize_rocks(model: mujoco.MjModel, data: mujoco.MjData):
    """
    Randomize obstacle boulder positions every run inside the Obstacle Zone,
    keeping safe clearance from all randomized craters, walls, and other boulders.
    """
    rng = np.random.default_rng()
    fixed_craters = list(OBS_CRATERS) + [(8.45, 2.05, 0.23)]
    placed = []

    for i in range(1, 7):
        bname = f"rock_obs_{i}"
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid < 0:
            continue

        for _ in range(200):
            rx = float(rng.uniform(2.40, 7.05))
            ry = float(rng.uniform(0.60, 4.40))
            if any(math.hypot(rx - cx, ry - cy) < (cr + 0.80) for cx, cy, cr in fixed_craters):
                continue
            if any(math.hypot(rx - px, ry - py) < 1.15 for px, py in placed):
                continue
            placed.append((rx, ry))
            model.body_pos[bid, 0] = rx
            model.body_pos[bid, 1] = ry
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            model.body_quat[bid] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
            break

    mujoco.mj_forward(model, data)
    coords = ", ".join(f"({px:.2f},{py:.2f})" for px, py in placed)
    print(f"Randomized {len(placed)} obstacle rocks: {coords}")


def main():
    parser = argparse.ArgumentParser(description="Shaastra 2027 Caterpillar Autonomy Challenge Arena")
    parser.add_argument("--random-start", action="store_true", help="Randomize rover start pose & N/S/E/W heading")
    args = parser.parse_args()

    randomize_craters()
    model = mujoco.MjModel.from_xml_path("arena.xml")
    data = mujoco.MjData(model)
    randomize_rocks(model, data)
    belt_sync = BucketBeltSynchronizer(model)
    judge = CompetitionJudge(model)

    if args.random_start:
        apply_random_start(model, data)

    act = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
        for i in range(model.nu)
    }

    state = {
        "v_lin": 0.0,
        "v_ang": 0.0,
        "conv_tilt": 0.0,
        "conv_on": False,
        "dump_tilt": 0.0,
        "tailgate_open": False,
    }

    def apply_teleop():
        left_w = np.clip(state["v_lin"] - state["v_ang"], -12.0, 12.0)
        right_w = np.clip(state["v_lin"] + state["v_ang"], -12.0, 12.0)
        data.ctrl[act["fl_drive"]] = left_w
        data.ctrl[act["rl_drive"]] = left_w
        data.ctrl[act["fr_drive"]] = right_w
        data.ctrl[act["rr_drive"]] = right_w
        data.ctrl[act["conveyor_tilt"]] = state["conv_tilt"]
        data.ctrl[act["conveyor_drive"]] = 5.5 if state["conv_on"] else 0.0
        data.ctrl[act["dump_tilt"]] = state["dump_tilt"]
        data.ctrl[act["tailgate_open"]] = 1.20 if state["tailgate_open"] else 0.0

    def key_callback(keycode: int):
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        if keycode == KEY_UP:
            state["v_lin"] = min(state["v_lin"] + 2.0, 10.0)
            apply_teleop()
        elif keycode == KEY_DOWN:
            state["v_lin"] = max(state["v_lin"] - 2.0, -10.0)
            apply_teleop()
        elif keycode == KEY_LEFT:
            state["v_ang"] = min(state["v_ang"] + 2.0, 8.0)
            apply_teleop()
        elif keycode == KEY_RIGHT:
            state["v_ang"] = max(state["v_ang"] - 2.0, -8.0)
            apply_teleop()
        elif keycode == KEY_ENTER:
            state["v_lin"] = 0.0
            state["v_ang"] = 0.0
            apply_teleop()
        elif ch == "6":
            state["conv_tilt"] = max(state["conv_tilt"] - 0.08, -0.45)
            apply_teleop()
        elif ch == "7":
            state["conv_tilt"] = min(state["conv_tilt"] + 0.08, 0.28)
            apply_teleop()
        elif ch == "8":
            state["conv_on"] = not state["conv_on"]
            apply_teleop()
        elif ch == "Z":
            state["dump_tilt"] = max(state["dump_tilt"] - 0.15, -0.75)
            apply_teleop()
        elif ch == "X":
            state["dump_tilt"] = min(state["dump_tilt"] + 0.15, 0.0)
            apply_teleop()
        elif ch == "O":
            state["tailgate_open"] = not state["tailgate_open"]
            apply_teleop()
        elif ch == "R" or keycode == KEY_BACKSPACE:
            # Immediate un-flip / upright rover back onto its wheels
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rover_chassis")
            rx = float(np.clip(data.xpos[bid, 0], 0.35, 8.65))
            ry = float(np.clip(data.xpos[bid, 1], 0.35, 4.65))
            data.qpos[0] = rx
            data.qpos[1] = ry
            data.qpos[2] = 0.08
            data.qpos[3] = 1.0
            data.qpos[4] = 0.0
            data.qpos[5] = 0.0
            data.qpos[6] = 0.0
            data.qvel[:] = 0.0
            for k in state:
                state[k] = False if isinstance(state[k], bool) else 0.0
            apply_teleop()
            judge.reset()
            print(f"[RECOVERY] Rover uprighted level at ({rx:.2f}, {ry:.2f})!")

    print(__doc__)
    print(f"Rover mass = {judge.rover_mass_kg:.2f} kg (limit 80.0 kg) | Arena = 9.0 m x 5.0 m")
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.cam.lookat[:] = [4.2, 2.5, 0.2]
        viewer.cam.distance = 8.4
        viewer.cam.azimuth = -112.0
        viewer.cam.elevation = -35.0

        while viewer.is_running():
            step_start = time.perf_counter()

            belt_sync.update(data)
            mujoco.mj_step(model, data)
            judge.step(data)
            viewer.sync()

            dt_remain = model.opt.timestep - (time.perf_counter() - step_start)
            if dt_remain > 0:
                time.sleep(dt_remain)


if __name__ == "__main__":
    main()
