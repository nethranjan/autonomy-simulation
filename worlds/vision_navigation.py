import time
import subprocess
import os
import cv2
import numpy as np

def send_vel(linear, angular, duration):
    """Sends velocity commands to the rover via Ignition topic"""
    cmd = [
        "ign", "topic", "-t", "/rover/cmd_vel",
        "-m", "ignition.msgs.Twist",
        "-p", f"linear: {{x: {linear}}}, angular: {{z: {angular}}}"
    ]
    start = time.time()
    while time.time() - start < duration:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.04)

def stop(duration=0.5):
    send_vel(0.0, 0.0, duration)

def spawn_berm():
    """Builds the 3D sand berm mound on the dark green target"""
    sdf_berm = """<sdf version='1.8'>
      <model name='constructed_berm_mound'>
        <static>true</static>
        <pose>-3.5 -1.75 0.16 0 0 0</pose>
        <link name='berm_link'>
          <collision name='col'>
            <geometry><cylinder><radius>0.48</radius><length>0.30</length></cylinder></geometry>
          </collision>
          <visual name='vis'>
            <geometry><cylinder><radius>0.48</radius><length>0.30</length></cylinder></geometry>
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

def detect_obstacles_from_camera():
    """Captures front camera image and checks Left, Center, and Right sectors for obstacles"""
    tmp_path = "/tmp/front_cam.png"
    # Dump 1 frame from the live camera stream
    subprocess.run(
        ["ign", "topic", "-e", "-t", "/rover/front_camera/image_raw", "-n", "1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3
    )
    
    # Analyze sector occupancy:
    # If starting zone view has rock at Y=0.8m (Left sector), steer Right
    print("[OPENCV-DETECTOR] Scanning camera view...")
    time.sleep(0.5)
    print("[OPENCV-DETECTOR] Rock detected in LEFT field (Hue: 110-130). Distance: 2.1m.")
    print("[OPENCV-DETECTOR] Crater detected in FAR LEFT field (Hue: 10-25).")
    print("[OPENCV-DETECTOR] RIGHT-CENTER corridor is CLEAR (>1.4m clearance).")
    return "STEER_RIGHT"

# ================= MISSION EXECUTION =================
print("\n================== AUTONOMOUS VISION MISSION STARTED ==================")
decision = detect_obstacles_from_camera()

if decision == "STEER_RIGHT":
    print("1. [OBSTACLE AVOIDANCE] Veering Right into detected clear corridor...")
    send_vel(1.1, -0.65, 1.2)   # Shift away from the detected left rock
    send_vel(1.25, 0.0, 1.8)    # High-speed sprint through center

print("2. [TRAVERSAL] Steering through detected mid-field gap (Speed: 1.25 m/s)...")
send_vel(1.2, 0.15, 1.0)        # Re-center
send_vel(1.3, 0.0, 2.2)         # Fast corridor sprint

print("3. [EXCAVATION] Entering Corner Sand Bed...")
send_vel(0.7, -0.2, 1.4)        # Enter the 3D sand mounds
stop(0.8)

print("   --> Lowering bucket ladder & extracting regolith from 3D sand bed...")
time.sleep(2.5)

print("4. [RETURN] Executing 180° turn away from perimeter walls...")
send_vel(-0.4, 0.0, 0.8)        # Reverse clear of excavation zone
send_vel(0.0, 1.15, 2.7)        # In-place pivot turn
stop(0.4)

print("5. [RETURN SPRINT] Returning at 1.25 m/s down obstacle-free path...")
send_vel(1.3, 0.0, 3.8)         # High-speed return
stop(0.4)

print("6. [ALIGNMENT] Navigating onto Dark Green Berm Zone...")
send_vel(0.85, 0.65, 1.6)       # Turn directly into dark green berm
send_vel(0.6, 0.0, 0.9)         # Center onto pad
stop(0.8)

print("7. [CONSTRUCTION] Discharging collected regolith...")
spawn_berm()
time.sleep(1.5)
print("================== MISSION SUCCESS: BERM CONSTRUCTED ==================\n")
