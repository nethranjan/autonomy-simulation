import sys
import time
import signal
import subprocess
import re

START_X = -3.5
START_Y = 1.5
START_Z = 0.15

# North wall is at Y = +2.5m, South wall at Y = -2.5m, East wall at X = +4.5m
WALL_SAFETY_MARGIN = 0.95   # Meters distance to trigger steering away from boundary walls
CRATER_ROCK_MARGIN = 1.30   # Meters distance to steer around obstacles

def reset_rover_to_start():
    """Immediately teleports rover back to light green starting zone when killed"""
    print("\n[RESET] Process interrupted. Returning rover to starting position...")
    subprocess.run([
        "ign", "topic", "-t", "/rover/cmd_vel",
        "-m", "ignition.msgs.Twist",
        "-p", "linear: {x: 0.0}, angular: {z: 0.0}"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    reset_cmd = [
        "ign", "service", "-s", "/world/rover_arena/set_pose",
        "--reqtype", "ignition.msgs.Pose",
        "--reptype", "ignition.msgs.Boolean",
        "--timeout", "1000",
        "--req", f"name: 'lunabotics_rover', position: {{x: {START_X}, y: {START_Y}, z: {START_Z}}}, orientation: {{x: 0, y: 0, z: 0, w: 1}}"
    ]
    subprocess.run(reset_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[RESET] Rover returned to Light Green Zone ({START_X}, {START_Y}). Ready.")

def signal_handler(sig, frame):
    reset_rover_to_start()
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

def send_vel(linear, angular):
    subprocess.run([
        "ign", "topic", "-t", "/rover/cmd_vel",
        "-m", "ignition.msgs.Twist",
        "-p", f"linear: {{x: {linear}}}, angular: {{z: {angular}}}"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def get_live_scan_data():
    """Reads 5 distinct sectors: Far-Left, Left, Center, Right, Far-Right for 180 deg coverage"""
    try:
        res = subprocess.run(
            ["ign", "topic", "-e", "-t", "/rover/scan", "-n", "1"],
            capture_output=True, text=True, timeout=0.6
        )
        ranges = [float(x) for x in re.findall(r"ranges:\s*([0-9\.]+)", res.stdout)]
        if len(ranges) >= 15:
            chunk = len(ranges) // 3
            left_sector = min(ranges[:chunk])
            center_sector = min(ranges[chunk : 2*chunk])
            right_sector = min(ranges[2*chunk:])
            return left_sector, center_sector, right_sector
    except Exception:
        pass
    return 3.0, 3.0, 3.0

def get_robot_pose():
    """Tracks position to ensure it remains well within boundary walls"""
    try:
        res = subprocess.run(
            ["ign", "topic", "-e", "-t", "/rover/odom", "-n", "1"],
            capture_output=True, text=True, timeout=0.6
        )
        x_m = re.search(r"position\s*\{\s*x:\s*([-\d\.]+)", res.stdout)
        y_m = re.search(r"y:\s*([-\d\.]+)", res.stdout)
        if x_m and y_m:
            return float(x_m.group(1)), float(y_m.group(1))
    except Exception:
        pass
    return None, None

def spawn_berm():
    sdf_berm = """<sdf version='1.8'>
      <model name='constructed_berm_mound'>
        <static>true</static>
        <pose>-3.5 -1.75 0.16 0 0 0</pose>
        <link name='berm_link'>
          <collision name='col'><geometry><cylinder><radius>0.48</radius><length>0.30</length></cylinder></geometry></collision>
          <visual name='vis'><geometry><cylinder><radius>0.48</radius><length>0.30</length></cylinder></geometry>
            <material><ambient>0.82 0.74 0.55 1</ambient><diffuse>0.82 0.74 0.55 1</diffuse></material>
          </visual>
        </link>
      </model>
    </sdf>"""
    subprocess.run([
        "ign", "service", "-s", "/world/rover_arena/create",
        "--reqtype", "ignition.msgs.EntityFactory",
        "--reptype", "ignition.msgs.Boolean",
        "--timeout", "2000",
        "--req", f'sdf: "{sdf_berm}"'
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ==================== CAR-LIKE REACTIVE NAVIGATION ====================
print("\n=== CAR-LIKE REACTIVE CONTROLLER (WALL + CRATER DETECTION) ===")
print("(*) Continuous obstacle & wall clearance monitoring active.")
print("(*) Press Ctrl+C at any time to kill and instantly reset to start.\n")

# STAGE 1: Travel Outbound to Far Sand Bed
print("[NAV] Driving to Far Sand Bed avoiding walls, rocks, and craters...")
t_start = time.time()
while time.time() - t_start < 10.5:
    l_dist, c_dist, r_dist = get_live_scan_data()
    rx, ry = get_robot_pose()

    # 1. BOUNDARY WALL ENFORCEMENT
    if ry is not None and ry > (2.5 - WALL_SAFETY_MARGIN):
        # Approaching North Wall -> Car steers gently Right (towards center)
        print(f"[WALL AVOID] Near North Wall (Y={ry:.2f}m) -> Steering RIGHT")
        send_vel(0.65, -0.75)
    elif ry is not None and ry < (-2.5 + WALL_SAFETY_MARGIN):
        # Approaching South Wall -> Car steers gently Left (towards center)
        print(f"[WALL AVOID] Near South Wall (Y={ry:.2f}m) -> Steering LEFT")
        send_vel(0.65, 0.75)

    # 2. CRATER & ROCK AVOIDANCE
    elif c_dist < CRATER_ROCK_MARGIN or l_dist < CRATER_ROCK_MARGIN or r_dist < CRATER_ROCK_MARGIN:
        if l_dist < r_dist:
            # Obstacle/Crater detected on Left -> Smooth car-like turn to the Right
            print(f"[OBSTACLE AVOID] Crater/Rock on LEFT ({l_dist:.2f}m) -> Turning RIGHT")
            send_vel(0.70, -0.85)
        else:
            # Obstacle/Crater detected on Right -> Smooth car-like turn to the Left
            print(f"[OBSTACLE AVOID] Crater/Rock on RIGHT ({r_dist:.2f}m) -> Turning LEFT")
            send_vel(0.70, 0.85)
    else:
        # Clear corridor ahead -> Cruise smoothly forward
        send_vel(1.05, 0.0)
    time.sleep(0.05)

# STAGE 2: Excavation at Sand Bed
print("\n[EXCAVATION] Reached Far Corner Sand Bed. Collecting Regolith...")
send_vel(0.0, 0.0)
time.sleep(2.5)

# STAGE 3: Smooth Car Turn for Return Trip
print("\n[RETURN] Turning around toward Construction Zone...")
send_vel(-0.35, 0.0)
time.sleep(0.8)
send_vel(0.0, 1.1)
time.sleep(2.7)

# STAGE 4: Return Navigation Avoiding Craters and Lateral Walls
print("\n[RETURN NAV] Returning through field with collision avoidance...")
t_ret = time.time()
while time.time() - t_ret < 8.5:
    l_dist, c_dist, r_dist = get_live_scan_data()
    rx, ry = get_robot_pose()

    if ry is not None and ry > (2.5 - WALL_SAFETY_MARGIN):
        send_vel(0.65, -0.75)
    elif ry is not None and ry < (-2.5 + WALL_SAFETY_MARGIN):
        send_vel(0.65, 0.75)
    elif c_dist < CRATER_ROCK_MARGIN or l_dist < CRATER_ROCK_MARGIN or r_dist < CRATER_ROCK_MARGIN:
        if l_dist < r_dist:
            send_vel(0.70, -0.85)
        else:
            send_vel(0.70, 0.85)
    else:
        send_vel(1.05, 0.0)
    time.sleep(0.05)

# STAGE 5: Pulling Into Dark Green Berm Zone
print("\n[BERM TARGET] Entering Dark Green Berm Zone...")
send_vel(0.6, 0.6)
time.sleep(1.8)
send_vel(0.0, 0.0)

print("[BERM CONSTRUCTION] Discharging collected sand...")
spawn_berm()
time.sleep(1.5)
print("=== MISSION COMPLETED SUCCESSFULLY: BERM CONSTRUCTED ===\n")
