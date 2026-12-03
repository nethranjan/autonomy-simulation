"""
Interactive MuJoCo Simulation for the 4WD Regolith Excavation Rover.

Controls:
  - Right-hand MuJoCo "Control" panel sliders work directly for all 8 actuators:
      fl_drive, fr_drive, rl_drive, rr_drive,
      conveyor_tilt, conveyor_drive, dump_tilt, tailgate_open
  - Conflict-Free Keyboard Shortcuts (focus the MuJoCo window):
      Up / Down    : Drive forward / reverse
      Left / Right : Turn left / right
      Enter        : Stop wheels (brake)
      6 / 7        : Tilt bucket conveyor UP (stow) / DOWN (dig)
      8            : Toggle bucket conveyor belt drive ON / OFF
      Z / X        : Tilt rear dump hopper UP (dump) / DOWN (level)
      O            : Toggle rear tailgate meter door OPEN / CLOSED
      Backspace    : Reset rover & all actuators
"""
import math
import time
import numpy as np
import mujoco
import mujoco.viewer

# GLFW keycodes for special keys (conflict-free with MuJoCo built-in viewer hotkeys)
KEY_ENTER = 257
KEY_BACKSPACE = 259
KEY_RIGHT = 262
KEY_LEFT = 263
KEY_DOWN = 264
KEY_UP = 265

# Exact CAD conveyor stadium-loop constants (in conveyor_ladder local frame)
TAIL_LOCAL = np.array([0.0710, 0.0, -0.1230])
HEAD_LOCAL = np.array([-0.1810, 0.0, 0.3135])
LADDER_VEC = HEAD_LOCAL - TAIL_LOCAL
LADDER_LEN = float(np.linalg.norm(LADDER_VEC))          # 0.50402 m
U_LADDER = LADDER_VEC / LADDER_LEN                      # (-0.500, 0, +0.866)
N_LADDER = np.array([U_LADDER[2], 0.0, -U_LADDER[0]])   # (+0.866, 0, +0.500)
R_PULLEY = 0.0250                                       # 50 mm pulley pitch radius
R_BUCKET = 0.0390                                       # bucket centroid radial offset
BELT_PERIM = 2.0 * LADDER_LEN + 2.0 * math.pi * R_PULLEY

# Evenly-spaced initial arc-length positions around the full closed belt loop
N_BUCKETS = 14
BUCKET_S0 = [(0.045 + i * (BELT_PERIM / N_BUCKETS)) % BELT_PERIM for i in range(N_BUCKETS)]


def bucket_track_pose(s: float):
    """Return (pos_local_xz, angle_y_rad) on the closed stadium conveyor belt loop."""
    s = s % BELT_PERIM
    arc = math.pi * R_PULLEY
    if s < LADDER_LEN:
        pos = TAIL_LOCAL + s * U_LADDER + R_BUCKET * N_LADDER
        ang = 0.0
    elif s < LADDER_LEN + arc:
        alpha = (s - LADDER_LEN) / R_PULLEY
        pos = HEAD_LOCAL + R_BUCKET * (math.cos(alpha) * N_LADDER + math.sin(alpha) * U_LADDER)
        ang = -alpha
    elif s < 2.0 * LADDER_LEN + arc:
        d = s - (LADDER_LEN + arc)
        pos = HEAD_LOCAL - d * U_LADDER - R_BUCKET * N_LADDER
        ang = -math.pi
    else:
        beta = (s - (2.0 * LADDER_LEN + arc)) / R_PULLEY
        pos = TAIL_LOCAL + R_BUCKET * (-math.cos(beta) * N_LADDER - math.sin(beta) * U_LADDER)
        ang = -(math.pi + beta)
    return pos, ang


class BucketBeltSynchronizer:
    """Synchronizes the 7 enclosed U-buckets to conv_head_spin along the exact belt track."""

    def __init__(self, model: mujoco.MjModel):
        self.head_qpos_adr = model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "conv_head_spin")
        ]
        self.head_dof_adr = model.jnt_dofadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "conv_head_spin")
        ]
        self.buckets = []
        for i in range(1, N_BUCKETS + 1):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bucket_{i}")
            if bid < 0:
                continue
            jx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"b{i}_x")
            jz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"b{i}_z")
            jr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"b{i}_r")
            p0 = model.body_pos[bid].copy()
            self.buckets.append((
                BUCKET_S0[i - 1],
                p0,
                model.jnt_qposadr[jx], model.jnt_qposadr[jz], model.jnt_qposadr[jr],
                model.jnt_dofadr[jx],  model.jnt_dofadr[jz],  model.jnt_dofadr[jr],
            ))

    def update(self, data: mujoco.MjData):
        theta = float(data.qpos[self.head_qpos_adr])
        omega = float(data.qvel[self.head_dof_adr])
        ds = R_PULLEY * theta
        v_belt = R_PULLEY * omega
        eps = 1e-4

        for s0, p0, qx, qz, qr, dx, dz, dr in self.buckets:
            s = s0 + ds
            pos, ang = bucket_track_pose(s)
            data.qpos[qx] = pos[0] - p0[0]
            data.qpos[qz] = pos[2] - p0[2]
            data.qpos[qr] = ang

            # Finite-difference tangent for physical scooping velocity
            pos_next, ang_next = bucket_track_pose(s + eps)
            dpos_ds = (pos_next - pos) / eps
            dang_ds = (ang_next - ang) / eps
            if dang_ds > 100.0:
                dang_ds = (ang_next - ang - 2.0 * math.pi) / eps
            elif dang_ds < -100.0:
                dang_ds = (ang_next - ang + 2.0 * math.pi) / eps
            data.qvel[dx] = dpos_ds[0] * v_belt
            data.qvel[dz] = dpos_ds[2] * v_belt
            data.qvel[dr] = dang_ds * v_belt


def main():
    model = mujoco.MjModel.from_xml_path("rover.xml")
    data = mujoco.MjData(model)
    belt_sync = BucketBeltSynchronizer(model)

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
        elif keycode == KEY_BACKSPACE:
            for k in state:
                state[k] = False if isinstance(state[k], bool) else 0.0
            apply_teleop()

    print(__doc__)
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.20]
        viewer.cam.distance = 1.25
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -24.0

        while viewer.is_running():
            step_start = time.perf_counter()

            belt_sync.update(data)
            mujoco.mj_step(model, data)
            viewer.sync()

            dt_remain = model.opt.timestep - (time.perf_counter() - step_start)
            if dt_remain > 0:
                time.sleep(dt_remain)


if __name__ == "__main__":
    main()
