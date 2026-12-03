"""
Builds merged, Z-up, joint-centered binary STL meshes for MuJoCo from the
SolidWorks assembly STL exports in c:\\mujoco simulation\\.

SolidWorks (Y-up, +X forward, +Z right) -> MuJoCo (Z-up, +X forward, +Y left)
using proper rotation Rx(+90 deg):
    x_mj =  x_sw
    y_mj = -z_sw
    z_mj =  y_sw
"""
import os
import struct
import numpy as np
from collections import defaultdict

RAW_DIR = r"c:\mujoco simulation"
OUT_DIR = r"c:\mujoco simulation\rover_workspace\meshes"

STL_DTYPE = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])

# Exact joint origins in MuJoCo Z-up coordinates (meters)
ORIGINS = {
    "chassis":          np.array([ 0.0000,  0.0000,  0.0000], dtype=np.float32),
    "wheel_fr":         np.array([ 0.2000, -0.2550,  0.1000], dtype=np.float32),
    "wheel_rr":         np.array([-0.2000, -0.2550,  0.1000], dtype=np.float32),
    "wheel_fl":         np.array([ 0.2000,  0.2550,  0.1000], dtype=np.float32),
    "wheel_rl":         np.array([-0.2000,  0.2550,  0.1000], dtype=np.float32),
    "conveyor":         np.array([ 0.1680,  0.0000,  0.1600], dtype=np.float32),
    "conv_head_pulley": np.array([-0.0130,  0.0000,  0.4735], dtype=np.float32),
    "conv_tail_pulley": np.array([ 0.2390,  0.0000,  0.0370], dtype=np.float32),
    "servo_horn":       np.array([-0.0083,  0.0000,  0.2183], dtype=np.float32),
    "servo_pusharm":    np.array([ 0.0056,  0.0000,  0.2327], dtype=np.float32),
    "dump_hopper":      np.array([-0.2850,  0.0000,  0.1970], dtype=np.float32),
    "dump_tailgate":    np.array([-0.2890,  0.0000,  0.2670], dtype=np.float32),
    "rear_lift_nut":    np.array([-0.1329,  0.0000,  0.1960], dtype=np.float32),
    "rear_lift_arm":    np.array([-0.1329,  0.0000,  0.1960], dtype=np.float32),
}


def load_stl_mj(path):
    sz = os.path.getsize(path)
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        if sz == 84 + n * 50:
            raw = np.frombuffer(f.read(), dtype=STL_DTYPE).copy()
        else:
            # ASCII fallback
            f.seek(0)
            verts = []
            for line in f:
                s = line.strip()
                if s.startswith(b"vertex"):
                    p = s.split()
                    verts.append([float(p[1]), float(p[2]), float(p[3])])
            verts = np.array(verts, dtype=np.float32).reshape(-1, 3, 3)
            raw = np.zeros(len(verts), dtype=STL_DTYPE)
            raw["v"] = verts

    # Apply Rx(+90 deg): (x, y, z) -> (x, -z, y)
    for field in ("n", "v"):
        arr = raw[field].copy()
        out = np.empty_like(arr)
        out[..., 0] = arr[..., 0]
        out[..., 1] = -arr[..., 2]
        out[..., 2] = arr[..., 1]
        raw[field] = out
    return raw


def save_stl(path, tris):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        hdr = b"MuJoCo Rover Mesh (Z-up, meters)".ljust(80, b"\x00")
        f.write(hdr)
        f.write(struct.pack("<I", len(tris)))
        f.write(tris.tobytes())


def classify_file(fname):
    """Map every SolidWorks exported STL filename to (mesh_group_name, origin_key)."""
    s = fname.replace("Rover_4WD_Full_Assembly - ", "")

    # 1. Wheel Drive Module Assemblies (1=FR, 2=RR, 3=FL, 4=RL)
    if s.startswith("Wheel_Drive_Module_Assembly-"):
        idx = int(s[len("Wheel_Drive_Module_Assembly-")])
        sub = s.split(" ", 1)[1]
        # Bearing carrier housing is bolted statically to the chassis!
        if sub.startswith("Bearing_Carrier_Housing"):
            return ("chassis_plates_grey", "chassis")
        # All 4 wheels share identical local geometry around their axle center.
        # Only build the canonical wheel meshes from Wheel 1 (FR); skip duplicates 2,3,4
        # after verifying them in MuJoCo instancing!
        if idx != 1:
            return (None, None)  # instanced from canonical wheel_1 meshes
        if sub.startswith(("CageWheel_Sprocket", "Transverse_Rod")):
            return ("wheel_cage_bronze", "wheel_fr")
        if sub.startswith(("Hub_Flange", "Hub_Sleeve")):
            return ("wheel_hub_silver", "wheel_fr")
        return ("wheel_bolts_dark", "wheel_fr")

    # 2. Bucket Conveyor Subassembly
    if s.startswith("Bucket_Conveyor_Subassembly-1 "):
        sub = s[len("Bucket_Conveyor_Subassembly-1 "):]
        # Head pulley + shaft
        if sub.startswith("Conveyor_Head_Shaft") or sub in (
            "Conveyor_SplitPulley_D50_W18-3.STL",
            "Conveyor_SplitPulley_D50_W18-4.STL",
        ):
            return ("conv_head_pulley_silver", "conv_head_pulley")
        # Tail pulley + shaft
        if sub.startswith("Conveyor_Tail_Shaft") or sub in (
            "Conveyor_SplitPulley_D50_W18-1.STL",
            "Conveyor_SplitPulley_D50_W18-2.STL",
        ):
            return ("conv_tail_pulley_silver", "conv_tail_pulley")
        # Enclosed U-Buckets (export Bucket 1 centered on its own centroid; instanced x7)
        if sub.startswith("Conveyor_U_Bucket_Enclosed_96x32-"):
            if sub == "Conveyor_U_Bucket_Enclosed_96x32-1.STL":
                return ("conv_bucket_grey", "bucket_1_auto")
            return (None, None)  # instanced x7
        # Blue deflector chute, cheeks, motor bracket, push bridge & lugs
        if sub.startswith((
            "Conveyor_Head_Deflector_Shoot",
            "Conveyor_Head_Shoot_SideCheek",
            "Conveyor_Head_Motor_Bracket",
            "Conveyor_Stanchion_PushBridge",
            "Conveyor_PushBridge_AftLug",
        )):
            return ("conv_frame_blue", "conveyor")
        # Dark motor & twin belt loops
        if sub.startswith(("RMCS5030_Robokits_Motor", "Conveyor_Twin_Belt_Loop")):
            return ("conv_dark", "conveyor")
        # Silver stanchions, bearing bridges, hinge rod, pivot blocks, collars, fasteners
        return ("conv_frame_silver", "conveyor")

    # 3. Conveyor Tilt Servo Linkage
    if s.startswith(("Conveyor_Servo_DualHorn_R20", "Conveyor_Servo_HornCrossBar_D5")):
        return ("servo_horn_silver", "servo_horn")
    if s.startswith(("Conveyor_Servo_PushArm_84", "Conveyor_Servo_ClevisPin_D5")) or s in (
        "Hex_Nut_M5_Locknut-1.STL",
        "Hex_Nut_M5_Locknut-2.STL",
        "Hex_Nut_M5_Locknut-3.STL",
        "Hex_Nut_M5_Locknut-4.STL",
    ):
        return ("servo_pusharm_silver", "servo_pusharm")

    # 4. Dump Hopper & Tailgate & Rear Tilt Scissor Lift
    if s.startswith("Dump_Hull_Payload_Hopper"):
        return ("dump_hopper_brown", "dump_hopper")
    if s.startswith((
        "Clevis_ShoulderBolt_M5x55",
        "Clevis_Spacer_M5_L16",
        "Detachable_CapScrew_M5x16",
    )) or s in ("Hex_Nut_M5_Locknut-5.STL", "Hex_Nut_M5_Locknut-6.STL"):
        return ("dump_hopper_silver", "dump_hopper")
    if s.startswith("Dump_Tailgate_Meter_Door"):
        return ("dump_tailgate_orange", "dump_tailgate")
    if s.startswith("Rear_Tilt_Traveling_NutBlock"):
        return ("rear_lift_nut_brass", "rear_lift_nut")
    if s.startswith(("Rear_Tilt_Scissor_LiftArm", "Detachable_CapScrew_M5x12")):
        return ("rear_lift_arm_silver", "rear_lift_arm")

    # 5. Chassis Static Parts (color-grouped to match SolidWorks render)
    if s.startswith((
        "Glass_Wall_FrontCheek",
        "Glass_Wall_Rear",
        "Glass_Wall_Side",
    )):
        return ("chassis_glass", "chassis")

    if s.startswith((
        "Battery_Pack_24V_Saddle",
        "Battery_Saddle_Tray_UpperDeck",
        "Rear_Berm_Chute_Screed",
    )):
        return ("chassis_blue", "chassis")

    if s.startswith((
        "Conveyor_InChassis_HingeBlock",
        "Clamp_ShaftCollar_D12",
        "Dump_Rear_Hinge_Clevis",
    )):
        return ("chassis_brass", "chassis")

    if s.startswith((
        "RMCS5030_Robokits_Motor",
        "Conveyor_Tilt_RDS51150_Servo",
        "Front_Stereo_Camera_Pod",
        "Control_PDB_Electronics_Hub",
        "Motor_Driver_Carrier",
        "Battery_TopHoldDown_ClampBar",
        "UnderBay_Power_Wire_Harness",
        "Wire_Harness_PClip",
    )):
        return ("chassis_dark", "chassis")

    if s.startswith((
        "Chassis_Deck_Lower_Cutout",
        "Chassis_Deck_Upper_Cutout",
        "Motor_Mount_Bracket_Underdeck",
        "Front_Camera_Mount_Bracket",
        "Conveyor_Servo_ChassisBracket",
        "Rear_Berm_Screed_Cheek",
        "Rear_Tilt_Leadscrew_DriveBase",
        "Rear_Tilt_Leadscrew_FrontPillow",
        "Glass_Bay_MountClip",
    )):
        return ("chassis_plates_grey", "chassis")

    # Remaining fasteners, standoffs, leadscrews, bolts, nuts
    return ("chassis_silver", "chassis")


def main():
    stls = sorted([f for f in os.listdir(RAW_DIR) if f.lower().endswith(".stl")])
    print(f"Found {len(stls)} raw STL files.")

    buckets_tris = defaultdict(list)
    origins_used = {}
    instanced_skipped = 0

    for fname in stls:
        grp, okey = classify_file(fname)
        if grp is None:
            instanced_skipped += 1
            continue
        tris = load_stl_mj(os.path.join(RAW_DIR, fname))
        buckets_tris[grp].append(tris)
        origins_used[grp] = okey

    print(f"Merged into {len(buckets_tris)} mesh groups ({instanced_skipped} duplicate instances shared).")
    total_out_tris = 0
    for grp, tlist in sorted(buckets_tris.items()):
        merged = np.concatenate(tlist, axis=0)
        okey = origins_used[grp]
        if okey == "bucket_1_auto":
            # Center bucket 1 at its exact bounding-box center (0.2463, 0, 0.1024)
            v = merged["v"].reshape(-1, 3)
            origin = ((v.min(0) + v.max(0)) / 2.0).astype(np.float32)
            print(f"  [auto-origin] {grp}: {origin.round(5)}")
        else:
            origin = ORIGINS[okey]
        merged["v"] -= origin
        out_path = os.path.join(OUT_DIR, f"{grp}.stl")
        save_stl(out_path, merged)
        v = merged["v"].reshape(-1, 3)
        total_out_tris += len(merged)
        print(
            f"  {grp:28s}: {len(merged):6d} tris | "
            f"local min={v.min(0).round(4)} max={v.max(0).round(4)}"
        )
    print(f"Done! Total output triangles: {total_out_tris}")


if __name__ == "__main__":
    main()
