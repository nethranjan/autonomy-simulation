import math
import random

# ================= Configuration =================
ARENA_X = 9.0  # Length (m)
ARENA_Y = 5.0  # Width (m)
WALL_H = 0.5
WALL_T = 0.1

ROCK_RADIUS = 0.15     # 30 cm diameter
CRATER_RADIUS = 0.25   # 50 cm diameter

# Sand Particle Parameters
PARTICLE_RADIUS = 0.035  # ~7 cm diameter per grain (balances physics stability and particle count)
PARTICLE_MASS = 0.15     # kg
PARTICLE_MU = 1.4        # High friction for granular interlocking
PARTICLE_RESTITUTION = 0.01  # Inelastic (dampens bouncing)

# Excavation Zone Particle Bed (Pink Zone)
EXCAVATION_PARTICLE_LAYERS = 2  # Set to 2 or 3 layers for deep digging
EXCAVATION_GRID_STEP = 0.09    # Spacing between particles in the bed

# Arena floor background sand count
BG_SAND_COUNT = 80

def is_in_forbidden_zone(x, y, r):
    # Starting Zone (0 to 2m, 0 to 2m)
    if (x - r < 2.05) and (y - r < 2.05):
        return True
    # Construction Zone (0 to 2m, 3.5 to 5.0m)
    if (x - r < 2.05) and (y + r > 3.45):
        return True
    return False

def generate_obstacles():
    items = []
    def try_add(x_min, x_max, y_min, y_max, radius, obj_type):
        for _ in range(500):
            x = random.uniform(x_min + radius + 0.1, x_max - radius - 0.1)
            y = random.uniform(y_min + radius + 0.1, y_max - radius - 0.1)
            if is_in_forbidden_zone(x, y, radius):
                continue
            if not any(math.hypot(x - ex, y - ey) < (radius + er + 0.3) for ex, ey, er, _ in items):
                items.append((x, y, radius, obj_type))
                return True
        return False

    # Obstacle Zone: 6 rocks, 2 craters
    for _ in range(2): try_add(2.2, 7.3, 0.3, 4.7, CRATER_RADIUS, "crater")
    for _ in range(6): try_add(2.2, 7.3, 0.3, 4.7, ROCK_RADIUS, "rock")
    # Excavation Zone: 1 crater, 2 rocks
    for _ in range(1): try_add(7.6, 8.7, 0.4, 4.6, CRATER_RADIUS, "crater")
    for _ in range(2): try_add(7.6, 8.7, 0.4, 4.6, ROCK_RADIUS, "rock")

    return items

def generate_sand_particles(obstacles):
    particles = []
    
    # 1. Dense multi-layer sand bed in the Pink Excavation Zone (X: 7.6m to 8.8m, Y: 0.3m to 4.7m)
    x_curr = 7.6
    while x_curr <= 8.8:
        y_curr = 0.3
        while y_curr <= 4.7:
            # Check collision with static craters or rocks in excavation zone
            conflict = False
            for ox, oy, orad, _ in obstacles:
                if math.hypot(x_curr - ox, y_curr - oy) < (orad + PARTICLE_RADIUS):
                    conflict = True
                    break
            
            if not conflict:
                for layer in range(EXCAVATION_PARTICLE_LAYERS):
                    jitter_x = random.uniform(-0.01, 0.01)
                    jitter_y = random.uniform(-0.01, 0.01)
                    z_pos = PARTICLE_RADIUS + (layer * PARTICLE_RADIUS * 1.8)
                    particles.append((x_curr + jitter_x, y_curr + jitter_y, z_pos))
            y_curr += EXCAVATION_GRID_STEP
        x_curr += EXCAVATION_GRID_STEP

    # 2. Scattered loose sand grains in the middle obstacle zone
    placed_bg = 0
    attempts = 0
    while placed_bg < BG_SAND_COUNT and attempts < 2000:
        attempts += 1
        rx = random.uniform(2.1, 7.4)
        ry = random.uniform(0.2, 4.8)
        if is_in_forbidden_zone(rx, ry, PARTICLE_RADIUS):
            continue
        if any(math.hypot(rx - ox, ry - oy) < (orad + 0.1) for ox, oy, orad, _ in obstacles):
            continue
        particles.append((rx, ry, PARTICLE_RADIUS))
        placed_bg += 1

    return particles

def build_world(filename="sandy_lunabotics.world"):
    obstacles = generate_obstacles()
    sand_particles = generate_sand_particles(obstacles)

    x_off = -ARENA_X / 2.0
    y_off = -ARENA_Y / 2.0

    sdf = f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <world name="sandy_lunabotics_arena">
    <physics type="ode">
      <max_step_size>0.002</max_step_size>
      <real_time_update_rate>500</real_time_update_rate>
      <ode>
        <solver>
          <type>quick</type>
          <iters>50</iters>
          <sor>1.3</sor>
        </solver>
      </ode>
    </physics>

    <include><uri>model://sun</uri></include>

    <!-- Base Floor -->
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="col"><geometry><plane><normal>0 0 1</normal><size>{ARENA_X} {ARENA_Y}</size></plane></geometry></collision>
        <visual name="vis">
          <geometry><plane><normal>0 0 1</normal><size>{ARENA_X} {ARENA_Y}</size></plane></geometry>
          <material><ambient>0.72 0.65 0.52 1</ambient><diffuse>0.72 0.65 0.52 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- Floor Demarcations -->
    <model name="arena_zones">
      <static>true</static>
      <!-- Green Starting Zone: 2m x 2m -->
      <link name="starting_zone">
        <pose>{-ARENA_X/2 + 1.0} {ARENA_Y/2 - 1.0} 0.002 0 0 0</pose>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>2.0 2.0</size></plane></geometry>
        <material><ambient>0.6 0.85 0.6 0.7</ambient><diffuse>0.6 0.85 0.6 0.7</diffuse></material></visual>
      </link>

      <!-- Purple Construction Zone: 2m x 1.5m (Empty) -->
      <link name="construction_zone">
        <pose>{-ARENA_X/2 + 1.0} {-ARENA_Y/2 + 0.75} 0.002 0 0 0</pose>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>2.0 1.5</size></plane></geometry>
        <material><ambient>0.7 0.72 0.82 0.8</ambient><diffuse>0.7 0.72 0.82 0.8</diffuse></material></visual>
      </link>

      <!-- Berm Target Marker: 1.25m x 0.9m -->
      <link name="berm_target_marker">
        <pose>{-ARENA_X/2 + 1.0} {-ARENA_Y/2 + 0.75} 0.004 0 0 0</pose>
        <visual name="v"><geometry><box><size>1.25 0.9 0.002</size></box></geometry>
        <material><ambient>0.2 0.7 0.3 0.9</ambient><diffuse>0.2 0.7 0.3 0.9</diffuse></material></visual>
      </link>

      <!-- Pink Excavation Ground Area: 1.5m x 5m -->
      <link name="excavation_zone_floor">
        <pose>{ARENA_X/2 - 0.75} 0 0.002 0 0 0</pose>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>1.5 {ARENA_Y}</size></plane></geometry>
        <material><ambient>0.82 0.65 0.72 1</ambient><diffuse>0.85 0.62 0.72 1</diffuse></material></visual>
      </link>
    </model>

    <!-- Outer Perimeter Walls -->
    <model name="arena_boundary">
      <static>true</static>
      <link name="walls">
        <collision name="wall_n"><pose>0 {ARENA_Y/2 + WALL_T/2} {WALL_H/2} 0 0 0</pose><geometry><box><size>{ARENA_X + 2*WALL_T} {WALL_T} {WALL_H}</size></box></geometry></collision>
        <visual name="v_n"><pose>0 {ARENA_Y/2 + WALL_T/2} {WALL_H/2} 0 0 0</pose><geometry><box><size>{ARENA_X + 2*WALL_T} {WALL_T} {WALL_H}</size></box></geometry></visual>

        <collision name="wall_s"><pose>0 {-ARENA_Y/2 - WALL_T/2} {WALL_H/2} 0 0 0</pose><geometry><box><size>{ARENA_X + 2*WALL_T} {WALL_T} {WALL_H}</size></box></geometry></collision>
        <visual name="v_s"><pose>0 {-ARENA_Y/2 - WALL_T/2} {WALL_H/2} 0 0 0</pose><geometry><box><size>{ARENA_X + 2*WALL_T} {WALL_T} {WALL_H}</size></box></geometry></visual>

        <collision name="wall_w"><pose>{-ARENA_X/2 - WALL_T/2} 0 {WALL_H/2} 0 0 0</pose><geometry><box><size>{WALL_T} {ARENA_Y} {WALL_H}</size></box></geometry></collision>
        <visual name="v_w"><pose>{-ARENA_X/2 - WALL_T/2} 0 {WALL_H/2} 0 0 0</pose><geometry><box><size>{WALL_T} {ARENA_Y} {WALL_H}</size></box></geometry></visual>

        <collision name="wall_e"><pose>{ARENA_X/2 + WALL_T/2} 0 {WALL_H/2} 0 0 0</pose><geometry><box><size>{WALL_T} {ARENA_Y} {WALL_H}</size></box></geometry></collision>
        <visual name="v_e"><pose>{ARENA_X/2 + WALL_T/2} 0 {WALL_H/2} 0 0 0</pose><geometry><box><size>{WALL_T} {ARENA_Y} {WALL_H}</size></box></geometry></visual>
      </link>
    </model>
"""

    # Add Obstacles (Rocks & Craters)
    for i, (x, y, r, otype) in enumerate(obstacles):
        gx = x + x_off
        gy = -(y + y_off)
        if otype == "rock":
            sdf += f"""
    <model name="rock_{i}">
      <static>true</static>
      <pose>{gx:.3f} {gy:.3f} {r*0.75:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="col"><geometry><sphere><radius>{r:.3f}</radius></sphere></geometry></collision>
        <visual name="vis"><geometry><sphere><radius>{r:.3f}</radius></sphere></geometry>
        <material><ambient>0.1 0.45 0.75 1</ambient><diffuse>0.2 0.6 0.9 1</diffuse></material></visual>
      </link>
    </model>"""
        else:
            sdf += f"""
    <model name="crater_{i}">
      <static>true</static>
      <pose>{gx:.3f} {gy:.3f} 0.04 0 0 0</pose>
      <link name="link">
        <collision name="col"><geometry><cylinder><radius>{r:.3f}</radius><length>0.08</length></cylinder></geometry></collision>
        <visual name="vis"><geometry><cylinder><radius>{r:.3f}</radius><length>0.08</length></cylinder></geometry>
        <material><ambient>0.45 0.25 0.1 1</ambient><diffuse>0.5 0.28 0.12 1</diffuse></material></visual>
      </link>
    </model>"""

    # Add Dynamic Sand Particles (Physically scooper-interactable)
    for idx, (x, y, z) in enumerate(sand_particles):
        gx = x + x_off
        gy = -(y + y_off)
        sdf += f"""
    <model name="sand_{idx}">
      <static>false</static>
      <pose>{gx:.3f} {gy:.3f} {z:.3f} 0 0 0</pose>
      <link name="link">
        <inertial>
          <mass>{PARTICLE_MASS}</mass>
          <inertia>
            <ixx>{0.4 * PARTICLE_MASS * PARTICLE_RADIUS**2:.6f}</ixx><ixy>0</ixy><ixz>0</ixz>
            <iyy>{0.4 * PARTICLE_MASS * PARTICLE_RADIUS**2:.6f}</iyy><iyz>0</iyz>
            <izz>{0.4 * PARTICLE_MASS * PARTICLE_RADIUS**2:.6f}</izz>
          </inertia>
        </inertial>
        <collision name="c">
          <geometry><sphere><radius>{PARTICLE_RADIUS}</radius></sphere></geometry>
          <surface>
            <friction>
              <ode><mu>{PARTICLE_MU}</mu><mu2>{PARTICLE_MU}</mu2></ode>
            </friction>
            <bounce>
              <restitution_coefficient>{PARTICLE_RESTITUTION}</restitution_coefficient>
            </bounce>
          </surface>
        </collision>
        <visual name="v">
          <geometry><sphere><radius>{PARTICLE_RADIUS}</radius></sphere></geometry>
          <material><ambient>0.82 0.74 0.58 1</ambient><diffuse>0.82 0.74 0.58 1</diffuse></material>
        </visual>
      </link>
    </model>"""

    sdf += "\n  </world>\n</sdf>"

    with open(filename, "w") as f:
        f.write(sdf)
    print(f"World written to {filename} with {len(sand_particles)} dynamic sand particles.")

if __name__ == "__main__":
    build_world()
