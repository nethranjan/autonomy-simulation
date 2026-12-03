"""
Generates arena.xml for the Shaastra 2027 Caterpillar Autonomy Challenge (9m x 5m)
embedding the exact 4WD Regolith Excavation Rover inside the Starting Zone.
"""
import os
import math
import numpy as np

OUT_XML = r"c:\mujoco simulation\rover_workspace\arena.xml"
ROVER_XML = r"c:\mujoco simulation\rover_workspace\rover.xml"

# Exact Obstacle Zone static boulders (30-40 cm diam, varying heights, slalom layout)
# Tuple: (name, mesh_idx, x, y, diam_m, z_scale, yaw_deg)
OBS_BOULDERS = [
    ("rock_obs_1", 1, 2.85, 3.95, 0.32, 0.34,  25),  # 30cm-class rock near upper-left obstacle zone
    ("rock_obs_2", 2, 5.45, 4.35, 0.38, 0.34, 110),  # upper-east obstacle zone
    ("rock_obs_3", 3, 5.65, 1.45, 0.36, 0.36, 200),  # lower-east obstacle zone
    ("rock_obs_4", 4, 3.85, 0.95, 0.34, 0.26,  70),  # lower-mid obstacle zone
    ("rock_obs_5", 1, 3.25, 0.55, 0.30, 0.30, 160),  # near construction zone approach
    ("rock_obs_6", 2, 0.65, 2.05, 0.32, 0.26, 305),  # corridor between Starting & Construction zones
]

# Excavation Zone movable boulders (smaller, movable per Page 2 rules)
EXC_BOULDERS = [
    ("rock_exc_1", 3, 7.90, 3.95, 0.26, 0.26,  45, 2.2),
    ("rock_exc_2", 4, 8.65, 4.30, 0.24, 0.22, 130, 1.8),
    ("rock_exc_3", 1, 7.95, 0.65, 0.28, 0.28, 250, 2.5),
]


def extract_rover_sections():
    """Reuse the exact rover asset/body/contact/equality/actuator blocks from rover.xml."""
    txt = open(ROVER_XML, "r", encoding="utf-8").read()

    def between(start_tag, end_tag):
        i = txt.index(start_tag) + len(start_tag)
        j = txt.index(end_tag, i)
        return txt[i:j]

    # Extract rover meshes + materials from <asset>
    asset_all = between("<asset>", "</asset>")
    # Strip standalone skybox/regolith_tex/regolith_mat since arena defines its own
    asset_lines = [
        ln for ln in asset_all.splitlines()
        if not any(k in ln for k in ("skybox", "regolith_tex", "regolith_mat", "Sky & Ground"))
    ]
    rover_assets = "\n".join(asset_lines)

    # Extract rover_chassis body from <worldbody>
    wb = between("<worldbody>", "</worldbody>")
    rc_idx = wb.index('<body name="rover_chassis"')
    rover_body = wb[rc_idx:].rstrip()
    # Reposition rover cleanly into Starting Zone center (X=1.00, Y=3.75, Z=0.008) facing +X
    rover_body = rover_body.replace(
        '<body name="rover_chassis" pos="0 0 0.002">',
        '<body name="rover_chassis" pos="1.00 3.75 0.008">',
        1,
    )

    rover_contacts = between("<contact>", "</contact>").strip()
    rover_equalities = between("<equality>", "</equality>").strip()
    rover_actuators = between("<actuator>", "</actuator>").strip()
    rover_sensors = between("<sensor>", "</sensor>").strip()
    return rover_assets, rover_body, rover_contacts, rover_equalities, rover_actuators, rover_sensors


def build_regolith_pellets_xml():
    """Generate 240 scoopable granular regolith clods (1.5-1.7 cm diam) in a dense Excavation Zone mound."""
    rng = np.random.default_rng(42)
    lines = []
    # 5 dense mounded layers centered at (8.05, 3.00) -> 64 + 56 + 48 + 42 + 30 = 240 clods
    idx = 0
    layers = [
        (0.010, 8, 8, 0.28, 0.30),
        (0.027, 7, 8, 0.25, 0.28),
        (0.044, 6, 8, 0.22, 0.26),
        (0.061, 6, 7, 0.20, 0.23),
        (0.078, 5, 6, 0.16, 0.19),
    ]
    for z0, nx, ny, wx, wy in layers:
        xs = np.linspace(8.05 - wx / 2, 8.05 + wx / 2, nx)
        ys = np.linspace(3.00 - wy / 2, 3.00 + wy / 2, ny)
        for x in xs:
            for y in ys:
                idx += 1
                px = x + float(rng.uniform(-0.006, 0.006))
                py = y + float(rng.uniform(-0.006, 0.006))
                pz = z0 + float(rng.uniform(0.0, 0.003))
                r = float(rng.uniform(0.0076, 0.0086))
                shade = float(rng.uniform(-0.06, 0.06))
                cr = np.clip(0.54 + shade, 0.38, 0.70)
                cg = np.clip(0.44 + shade, 0.30, 0.60)
                cb = np.clip(0.32 + shade, 0.22, 0.46)
                lines.append(
                    f'        <body name="regolith_{idx}" pos="{px:.4f} {py:.4f} {pz:.4f}">\n'
                    f'            <freejoint name="reg_j_{idx}"/>\n'
                    f'            <geom name="reg_g_{idx}" type="sphere" size="{r:.4f}" '
                    f'contype="3" conaffinity="3" '
                    f'mass="0.005" condim="6" friction="1.70 0.12 0.08" '
                    f'solref="0.014 1.2" solimp="0.92 0.96 0.001" '
                    f'rgba="{cr:.2f} {cg:.2f} {cb:.2f} 1"/>\n'
                    f'        </body>'
                )
    return "\n".join(lines)


def build_arena_xml():
    rover_assets, rover_body, rover_contacts, rover_equalities, rover_actuators, rover_sensors = (
        extract_rover_sections()
    )

    # Boulder mesh assets with per-instance scales
    boulder_assets = []
    boulder_bodies = []

    for name, midx, x, y, diam, zs, yaw in OBS_BOULDERS:
        mname = f"{name}_mesh"
        boulder_assets.append(
            f'        <mesh name="{mname}" file="boulder_{midx}.stl" scale="{diam:.3f} {diam:.3f} {zs:.3f}"/>'
        )
        # Embed slightly into sand (-0.015m) so boulders sit naturally in tilled sand
        boulder_bodies.append(
            f'        <body name="{name}" pos="{x:.3f} {y:.3f} -0.012" euler="0 0 {yaw}">\n'
            f'            <geom name="{name}_geom" type="mesh" mesh="{mname}" '
            f'material="mat_boulder_obs" friction="1.2 0.02 0.005"/>\n'
            f'        </body>'
        )

    for name, midx, x, y, diam, zs, yaw, mass in EXC_BOULDERS:
        mname = f"{name}_mesh"
        boulder_assets.append(
            f'        <mesh name="{mname}" file="boulder_{midx}.stl" scale="{diam:.3f} {diam:.3f} {zs:.3f}"/>'
        )
        boulder_bodies.append(
            f'        <body name="{name}" pos="{x:.3f} {y:.3f} 0.008" euler="0 0 {yaw}">\n'
            f'            <freejoint name="{name}_free"/>\n'
            f'            <geom name="{name}_geom" type="mesh" mesh="{mname}" '
            f'mass="{mass:.2f}" material="mat_boulder_exc" friction="1.1 0.04 0.02"/>\n'
            f'        </body>'
        )

    regolith_xml = build_regolith_pellets_xml()

    xml = f"""<mujoco model="caterpillar_autonomy_challenge_arena">
    <compiler angle="degree" coordinate="local" meshdir="meshes" texturedir="meshes"/>
    <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal" iterations="50" impratio="4"/>

    <visual>
        <headlight diffuse="0.32 0.32 0.30" ambient="0.22 0.22 0.22" specular="0.12 0.12 0.12"/>
        <rgba haze="0.16 0.19 0.23 1"/>
        <global azimuth="130" elevation="-35" offwidth="1440" offheight="900"/>
    </visual>

    <default>
        <joint damping="0.3" armature="0.01"/>
        <default class="visual">
            <geom type="mesh" contype="0" conaffinity="0" group="1" density="0"/>
        </default>
        <default class="collision">
            <geom contype="1" conaffinity="1" group="3" rgba="0.2 0.8 0.2 0.25"/>
        </default>
        <default class="bucket_scoop">
            <geom type="box" contype="2" conaffinity="2" group="3"
                  friction="1.6 0.06 0.03" solref="0.012 1.2" solimp="0.92 0.96 0.001"
                  rgba="0.1 0.6 0.9 0.35"/>
        </default>
        <default class="wheel_col">
            <geom type="cylinder" size="0.100 0.030" euler="90 0 0"
                  contype="1" conaffinity="1" group="3"
                  friction="1.6 0.01 0.002" solref="0.015 1" solimp="0.9 0.95 0.001"
                  rgba="0.8 0.2 0.2 0.25"/>
        </default>
    </default>

    <asset>
        <!-- Sky & Arena Terrain Textures -->
        <texture type="skybox" builtin="gradient" rgb1="0.78 0.83 0.88" rgb2="0.36 0.41 0.48" width="512" height="512"/>
        <texture name="arena_sand_tex" type="2d" file="arena_surface.png"/>
        <material name="arena_sand_mat" texture="arena_sand_tex" reflectance="0.03" roughness="0.92"/>

        <!-- 9m x 5m Tilled Sand Heightfield with 4 Sculpted 3D Craters -->
        <hfield name="arena_sand_hf" file="arena_heightfield.png" size="4.5 2.5 0.30 0.05"/>

        <!-- ArUco Navigation Fiducial Textures (25cm x 25cm, Page 12 Compliant) -->
        <texture name="aruco_0_tex" type="2d" file="aruco_0.png"/>
        <texture name="aruco_1_tex" type="2d" file="aruco_1.png"/>
        <texture name="aruco_2_tex" type="2d" file="aruco_2.png"/>
        <material name="mat_aruco_0" texture="aruco_0_tex" specular="0.05" roughness="0.9"/>
        <material name="mat_aruco_1" texture="aruco_1_tex" specular="0.05" roughness="0.9"/>
        <material name="mat_aruco_2" texture="aruco_2_tex" specular="0.05" roughness="0.9"/>

        <!-- Arena Structural & Rock Materials -->
        <material name="mat_wall_wood"   rgba="0.22 0.23 0.26 1.0" specular="0.15" roughness="0.8"/>
        <material name="mat_wall_frame"  rgba="0.12 0.13 0.15 1.0" specular="0.30" roughness="0.5"/>
        <material name="mat_cat_yellow"  rgba="0.92 0.72 0.10 1.0" specular="0.30" roughness="0.5"/>
        <material name="mat_boulder_obs" rgba="0.38 0.36 0.34 1.0" specular="0.10" roughness="0.95"/>
        <material name="mat_boulder_exc" rgba="0.46 0.42 0.37 1.0" specular="0.10" roughness="0.95"/>
        <material name="mat_lab_floor"   rgba="0.30 0.32 0.35 1.0" specular="0.05" roughness="0.9"/>

        <!-- Faceted Arena Boulder Meshes -->
{chr(10).join(boulder_assets)}

        <!-- Exact 4WD Rover CAD Materials & Meshes -->
{rover_assets}
    </asset>

    <worldbody>
        <!-- Overhead Arena Lighting (balanced for rich sand texture & crater shadows) -->
        <light pos="4.5 2.5 6.5" dir="-0.15 0.15 -1" directional="true" diffuse="0.58 0.56 0.52" castshadow="true"/>
        <light pos="1.5 0.5 5.0" dir="0.3 0.3 -1" directional="true" diffuse="0.18 0.20 0.22" castshadow="false"/>

        <!-- Surrounding Lab Floor below the raised 30cm sand bin -->
        <geom name="lab_floor" type="plane" pos="4.5 2.5 -0.25" size="20 20 0.1" material="mat_lab_floor" contype="0" conaffinity="0"/>

        <!-- ================================================================== -->
        <!-- 9m x 5m ARENA SAND BED HEIGHTFIELD (Nominal flat surface at Z=0.0) -->
        <!-- ================================================================== -->
        <geom name="arena_sand" type="hfield" hfield="arena_sand_hf" pos="4.5 2.5 -0.20"
              material="arena_sand_mat" friction="1.25 0.01 0.002" solref="0.015 1"/>

        <!-- ================================================================== -->
        <!-- 3 ARENA SITUATIONAL AWARENESS CAMERAS (Page 6 & Page 10 Rule 6)    -->
        <!-- ================================================================== -->
        <camera name="arena_overview" pos="4.5 2.5 9.8"  xyaxes="1 0 0 0 1 0" fovy="52"/>
        <camera name="arena_cam_1"    pos="-0.8 2.5 3.6" xyaxes="0 -1 0 0.58 0 0.81" fovy="58"/>
        <camera name="arena_cam_2"    pos="4.5 -1.4 3.4" xyaxes="1 0 0 0 0.62 0.78" fovy="60"/>
        <camera name="arena_cam_3"    pos="9.8 2.5 3.6"  xyaxes="0 1 0 -0.58 0 0.81" fovy="58"/>

        <!-- ================================================================== -->
        <!-- ARENA PERIMETER CONTAINMENT WALLS (9.0 m x 5.0 m, H=0.65m above Z0)-->
        <!-- ================================================================== -->
        <body name="arena_walls" pos="0 0 0">
            <!-- South Wall (Y = 0) - Smooth painted plywood/acrylic (priority=1, low friction prevents wheel climbing/rollover) -->
            <geom name="wall_south" type="box" pos="4.50 -0.04 0.20" size="4.58 0.04 0.45" material="mat_wall_wood" priority="1" friction="0.08 0.001 0.0001"/>
            <!-- North Wall (Y = 5.0) -->
            <geom name="wall_north" type="box" pos="4.50  5.04 0.20" size="4.58 0.04 0.45" material="mat_wall_wood" priority="1" friction="0.08 0.001 0.0001"/>
            <!-- West Wall (X = 0) -->
            <geom name="wall_west"  type="box" pos="-0.04 2.50 0.20" size="0.04 2.50 0.45" material="mat_wall_wood" priority="1" friction="0.08 0.001 0.0001"/>
            <!-- East Wall (X = 9.0) -->
            <geom name="wall_east"  type="box" pos="9.04  2.50 0.20" size="0.04 2.50 0.45" material="mat_wall_wood" priority="1" friction="0.08 0.001 0.0001"/>

            <!-- Caterpillar Yellow Top Rail Trim -->
            <geom name="trim_south" type="box" pos="4.50 -0.04 0.665" size="4.58 0.045 0.015" material="mat_cat_yellow" contype="0" conaffinity="0"/>
            <geom name="trim_north" type="box" pos="4.50  5.04 0.665" size="4.58 0.045 0.015" material="mat_cat_yellow" contype="0" conaffinity="0"/>
            <geom name="trim_west"  type="box" pos="-0.04 2.50 0.665" size="0.045 2.58 0.015" material="mat_cat_yellow" contype="0" conaffinity="0"/>
            <geom name="trim_east"  type="box" pos="9.04  2.50 0.665" size="0.045 2.58 0.015" material="mat_cat_yellow" contype="0" conaffinity="0"/>

            <!-- Structural Bin Frame Posts along Perimeter -->
            <geom type="box" pos="-0.05 -0.05 0.22" size="0.06 0.06 0.47" material="mat_wall_frame" contype="0" conaffinity="0"/>
            <geom type="box" pos=" 9.05 -0.05 0.22" size="0.06 0.06 0.47" material="mat_wall_frame" contype="0" conaffinity="0"/>
            <geom type="box" pos="-0.05  5.05 0.22" size="0.06 0.06 0.47" material="mat_wall_frame" contype="0" conaffinity="0"/>
            <geom type="box" pos=" 9.05  5.05 0.22" size="0.06 0.06 0.47" material="mat_wall_frame" contype="0" conaffinity="0"/>
            <geom type="box" pos=" 2.00  5.05 0.22" size="0.05 0.05 0.47" material="mat_wall_frame" contype="0" conaffinity="0"/>
            <geom type="box" pos=" 7.50  5.05 0.22" size="0.05 0.05 0.47" material="mat_wall_frame" contype="0" conaffinity="0"/>
            <geom type="box" pos=" 2.00 -0.05 0.22" size="0.05 0.05 0.47" material="mat_wall_frame" contype="0" conaffinity="0"/>
            <geom type="box" pos=" 7.50 -0.05 0.22" size="0.05 0.05 0.47" material="mat_wall_frame" contype="0" conaffinity="0"/>
        </body>

        <!-- ================================================================== -->
        <!-- NAVIGATION FIDUCIAL MARKERS (Page 12: <=25x25cm, <=60cm height,    -->
        <!-- mounted ONLY on the 2 perimeter walls of the Starting Zone)        -->
        <!-- ================================================================== -->
        <body name="nav_markers" pos="0 0 0">
            <!-- ArUco ID 0 on West Starting Wall (X=0.005, Y=3.75, Z=0.35), facing +X -->
            <geom name="marker_aruco_0" type="box" pos="0.005 3.75 0.35" size="0.004 0.125 0.125"
                  material="mat_aruco_0" contype="0" conaffinity="0"/>
            <!-- ArUco ID 1 on North Starting Wall (X=0.65, Y=4.995, Z=0.35), facing -Y -->
            <geom name="marker_aruco_1" type="box" pos="0.65 4.995 0.35" size="0.125 0.004 0.125"
                  material="mat_aruco_1" contype="0" conaffinity="0"/>
            <!-- ArUco ID 2 on North Starting Wall (X=1.60, Y=4.995, Z=0.35), facing -Y -->
            <geom name="marker_aruco_2" type="box" pos="1.60 4.995 0.35" size="0.125 0.004 0.125"
                  material="mat_aruco_2" contype="0" conaffinity="0"/>
        </body>

        <!-- ================================================================== -->
        <!-- OBSTACLE ZONE STATIC BOULDERS (6) & EXCAVATION MOVABLE ROCKS (3)   -->
        <!-- ================================================================== -->
{chr(10).join(boulder_bodies)}

        <!-- ================================================================== -->
        <!-- SCOOPABLE REGOLITH PELLETS IN EXCAVATION ZONE (120 clods)          -->
        <!-- ================================================================== -->
{regolith_xml}

        <!-- ================================================================== -->
        <!-- EXACT 4WD REGOLITH EXCAVATION ROVER (Spawned in Starting Zone)     -->
        <!-- ================================================================== -->
{rover_body}
    </worldbody>

    <contact>
{rover_contacts}
    </contact>

    <equality>
{rover_equalities}
    </equality>

    <actuator>
{rover_actuators}
    </actuator>

    <sensor>
{rover_sensors}
    </sensor>
</mujoco>
"""
    with open(OUT_XML, "w", encoding="utf-8") as f:
        f.write(xml)
    print(f"Generated {OUT_XML} successfully!")


if __name__ == "__main__":
    build_arena_xml()
