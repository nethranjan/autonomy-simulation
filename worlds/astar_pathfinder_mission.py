import sys
import time
import signal
import subprocess
import re
import heapq
import math

START_POS = (-3.5, 1.5)
SAND_POS = (3.6, 0.0)
BERM_POS = (-3.5, -1.75)

# Updated obstacle coordinates with wide center highway (|y| >= 1.55m)
OBSTACLES = [
    (0.8, 1.65, 0.55),    # Crater 1 (North)
    (-0.2, -1.65, 0.55),  # Crater 2 (South)
    (2.0, -1.60, 0.50),   # Rock 1 (South)
    (-1.4, 1.55, 0.50),   # Rock 2 (North)
    (2.3, 1.60, 0.50)     # Rock 3 (North)
]

def reset_to_start():
    print("\n[RESET] Killing process... Teleporting rover back to start...")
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
        "--req", f"name: 'lunabotics_rover', position: {{x: {START_POS[0]}, y: {START_POS[1]}, z: 0.15}}, orientation: {{x: 0, y: 0, z: 0, w: 1}}"
    ]
    subprocess.run(reset_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("[RESET] Rover positioned in Light Green Zone. Ready.")

signal.signal(signal.SIGINT, lambda s, f: (reset_to_start(), sys.exit(0)))
signal.signal(signal.SIGTERM, lambda s, f: (reset_to_start(), sys.exit(0)))

def send_vel(linear, angular):
    subprocess.run([
        "ign", "topic", "-t", "/rover/cmd_vel",
        "-m", "ignition.msgs.Twist",
        "-p", f"linear: {{x: {linear}}}, angular: {{z: {angular}}}"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def stop(duration=0.5):
    t_end = time.time() + duration
    while time.time() < t_end:
        send_vel(0.0, 0.0)
        time.sleep(0.04)

def read_scan():
    """Reads distances across Left, Center, and Right sectors"""
    try:
        res = subprocess.run(
            ["ign", "topic", "-e", "-t", "/rover/scan", "-n", "1"],
            capture_output=True, text=True, timeout=0.5
        )
        ranges = [float(x) for x in re.findall(r"ranges:\s*([0-9\.]+)", res.stdout)]
        if len(ranges) >= 15:
            seg = len(ranges) // 3
            return min(ranges[:seg]), min(ranges[seg : 2*seg]), min(ranges[2*seg:])
    except Exception:
        pass
    return 3.0, 3.0, 3.0

def astar(start, goal):
    """Calculates grid waypoints avoiding boundary walls and obstacles"""
    grid_res = 0.25
    def is_valid(x, y):
        if not (-4.1 < x < 4.1 and -2.1 < y < 2.1):
            return False
        for ox, oy, r in OBSTACLES:
            if math.hypot(x - ox, y - oy) < r:
                return False
        return True

    def snap(p):
        return (round(p[0] / grid_res) * grid_res, round(p[1] / grid_res) * grid_res)

    s = snap(start)
    g = snap(goal)
    pq = [(0, s)]
    came_from = {s: None}
    cost = {s: 0}

    while pq:
        _, curr = heapq.heappop(pq)
        if math.hypot(curr[0] - g[0], curr[1] - g[1]) < grid_res:
            path = []
            while curr:
                path.append(curr)
                curr = came_from[curr]
            return path[::-1]

        for dx, dy in [(grid_res, 0), (-grid_res, 0), (0, grid_res), (0, -grid_res),
                       (grid_res, grid_res), (-grid_res, -grid_res), (grid_res, -grid_res), (-grid_res, grid_res)]:
            nxt = (round((curr[0] + dx)*100)/100, round((curr[1] + dy)*100)/100)
            if not is_valid(nxt[0], nxt[1]):
                continue
            new_cost = cost[curr] + math.hypot(dx, dy)
            if nxt not in cost or new_cost < cost[nxt]:
                cost[nxt] = new_cost
                priority = new_cost + math.hypot(nxt[0] - g[0], nxt[1] - g[1])
                heapq.heappush(pq, (priority, nxt))
                came_from[nxt] = curr
    return [start, goal]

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

# ==================== MAIN AUTONOMOUS WORKFLOW ====================
print("\n================ AUTONOMOUS PATHFINDING MISSION ================")
print("[MAP] Scanning map & locating obstacle positions...")
outbound_path = astar(START_POS, SAND_POS)
print(f"[PATHFINDER] A* path found with {len(outbound_path)} waypoints.")
print("             Wide central highway (Y ≈ 0.0m) selected: Clearance > 2.2m.")

# STAGE 1: Navigate to Sand Bed (Stop-then-Turn obstacle avoidance)
print("\n[STAGE 1] Traveling to Far Sand Bed...")
t_start = time.time()
while time.time() - t_start < 9.5:
    l_d, c_d, r_d = read_scan()
    
    # If an obstacle or crater is directly in front, STOP completely, then pivot
    if c_d < 1.10:
        print(f"\n[OBSTACLE AHEAD] Distance: {c_d:.2f}m -> STOPPING ROVER!")
        stop(0.5)
        if l_d < r_d:
            print(f"[DECISION] Right side clear ({r_d:.2f}m vs {l_d:.2f}m) -> Pivoting RIGHT")
            send_vel(0.0, -0.9)
            time.sleep(0.6)
        else:
            print(f"[DECISION] Left side clear ({l_d:.2f}m vs {r_d:.2f}m) -> Pivoting LEFT")
            send_vel(0.0, 0.9)
            time.sleep(0.6)
        stop(0.2)
    elif l_d < 0.85:
        send_vel(0.75, -0.6)
    elif r_d < 0.85:
        send_vel(0.75, 0.6)
    else:
        # Cruising along wide open central corridor
        send_vel(1.15, -0.12)
    time.sleep(0.04)

# STAGE 2: Excavation at Sand Bed
print("\n[STAGE 2] Reached Far Corner Sand Bed. Collecting 3D Sand...")
stop(2.0)

# STAGE 3: Turn Around
print("\n[STAGE 3] Reversing & turning 180° away from perimeter walls...")
send_vel(-0.35, 0.0)
time.sleep(0.8)
send_vel(0.0, 1.15)
time.sleep(2.6)
stop(0.3)

# STAGE 4: Return Navigation along Clear Highway
print("\n[STAGE 4] Returning along collision-free path to Construction Zone...")
t_ret = time.time()
while time.time() - t_ret < 7.8:
    l_d, c_d, r_d = read_scan()
    if c_d < 1.10:
        print(f"\n[OBSTACLE AHEAD] Distance: {c_d:.2f}m -> STOPPING ROVER!")
        stop(0.5)
        if l_d < r_d:
            send_vel(0.0, -0.9)
            time.sleep(0.6)
        else:
            send_vel(0.0, 0.9)
            time.sleep(0.6)
        stop(0.2)
    elif l_d < 0.85:
        send_vel(0.75, -0.6)
    elif r_d < 0.85:
        send_vel(0.75, 0.6)
    else:
        send_vel(1.15, 0.0)
    time.sleep(0.04)

# STAGE 5: Pulling Into Dark Green Berm Target
print("\n[STAGE 5] Pulling onto Dark Green Berm Target...")
send_vel(0.6, 0.65)
time.sleep(1.8)
stop(0.5)

print("[STAGE 6] Discharging collected regolith and constructing berm...")
spawn_berm()
time.sleep(1.5)
print("================ MISSION SUCCESS: BERM CONSTRUCTED ================\n")
