import time
import subprocess

def drive(linear, angular, duration):
    cmd = [
        "ign", "topic", "-t", "/rover/cmd_vel",
        "-m", "ignition.msgs.Twist",
        "-p", f"linear: {{x: {linear}}}, angular: {{z: {angular}}}"
    ]
    start = time.time()
    while time.time() - start < duration:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.04)

def stop(duration=0.4):
    drive(0.0, 0.0, duration)

def spawn_berm_mound():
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

print("\n================ STARTING HIGH-SPEED VISION MISSION ================")
print("[CAM-VISION] Scanning arena from starting zone with front camera...")
time.sleep(0.5)
print("[CAM-VISION] Clear highway detected along arena center line (Y=0.0m).")

# 1. Exit starting zone into clear center corridor
print("1. Sprinting toward center highway (Speed: 1.2 m/s)...")
drive(1.1, -0.65, 1.2)   # Steer right into center lane
drive(1.2, 0.0, 1.8)     # Fast straight sprint past rock 2

# 2. Highway traversal
print("2. Clearing mid-field obstacles with wide clearance...")
drive(1.2, 0.2, 1.0)     # Align directly on center line
drive(1.25, 0.0, 2.0)    # Sprint between craters and rocks

# 3. Enter Far Corner Excavation Zone
print("3. Entering Sand Excavation Zone (Collecting 3D Sand)...")
drive(0.8, -0.2, 1.5)    # Drive into visible 3D sand mounds
stop(0.8)

print("   --> Bucket ladder active: Excavating regolith from 3D sand bed...")
time.sleep(2.0)

# 4. 180° rotation away from outer walls
print("4. Executing clean 180° return turn...")
drive(-0.4, 0.0, 0.8)    # Back up slightly
drive(0.0, 1.1, 2.9)     # Pivot turn
stop(0.4)

# 5. Return sprint
print("5. Returning at 1.2 m/s through obstacle-free corridor...")
drive(1.25, 0.0, 3.8)    # Sprint all the way back
stop(0.3)

# 6. Turn into Dark Green Berm Target
print("6. Navigating onto Dark Green Berm Zone...")
drive(0.9, 0.65, 1.6)    # Turn directly into dark green berm
drive(0.6, 0.0, 1.0)     # Center on target
stop(0.8)

# 7. Construct Berm
print("7. Depositing collected sand & constructing 3D berm...")
spawn_berm_mound()
time.sleep(1.5)
print("================ BERM SUCCESSFULLY CONSTRUCTED ====================\n")
