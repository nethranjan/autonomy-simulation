#!/usr/bin/env python3

import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def rover_model():
    """Create a basic four-wheel rover model for Gazebo Fortress."""

    model = ET.Element("model", name="lunabotics_rover")
    ET.SubElement(model, "static").text = "false"

    # Chassis
    chassis = ET.SubElement(model, "link", name="base_link")
    ET.SubElement(chassis, "pose").text = "0 0 0.22 0 0 0"

    inertial = ET.SubElement(chassis, "inertial")
    ET.SubElement(inertial, "mass").text = "42"
    inertia = ET.SubElement(inertial, "inertia")
    for key, value in {
        "ixx": "1.5", "iyy": "3.0", "izz": "3.5",
        "ixy": "0", "ixz": "0", "iyz": "0"
    }.items():
        ET.SubElement(inertia, key).text = value

    collision = ET.SubElement(chassis, "collision", name="chassis_collision")
    geometry = ET.SubElement(collision, "geometry")
    box = ET.SubElement(geometry, "box")
    ET.SubElement(box, "size").text = "1.15 0.52 0.20"

    visual = ET.SubElement(chassis, "visual", name="chassis_visual")
    geometry = ET.SubElement(visual, "geometry")
    box = ET.SubElement(geometry, "box")
    ET.SubElement(box, "size").text = "1.15 0.52 0.20"

    material = ET.SubElement(visual, "material")
    ET.SubElement(material, "ambient").text = "0.85 0.35 0.05 1"
    ET.SubElement(material, "diffuse").text = "0.85 0.35 0.05 1"

    # Wheel locations: front/rear, left/right
    wheels = [
        ("front_left", 0.41, 0.32),
        ("front_right", 0.41, -0.32),
        ("rear_left", -0.41, 0.32),
        ("rear_right", -0.41, -0.32),
    ]

    for name, x, y in wheels:
        link_name = name + "_wheel"
        link = ET.SubElement(model, "link", name=link_name)
        ET.SubElement(link, "pose").text = (
            f"{x} {y} 0.17 1.5708 0 0"
        )

        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass").text = "4.5"
        inertia = ET.SubElement(inertial, "inertia")
        for key, value in {
            "ixx": "0.03", "iyy": "0.03", "izz": "0.03",
            "ixy": "0", "ixz": "0", "iyz": "0"
        }.items():
            ET.SubElement(inertia, key).text = value

        collision = ET.SubElement(
            link, "collision", name="wheel_collision"
        )
        geometry = ET.SubElement(collision, "geometry")
        cylinder = ET.SubElement(geometry, "cylinder")
        ET.SubElement(cylinder, "radius").text = "0.17"
        ET.SubElement(cylinder, "length").text = "0.09"

        visual = ET.SubElement(link, "visual", name="wheel_visual")
        geometry = ET.SubElement(visual, "geometry")
        cylinder = ET.SubElement(geometry, "cylinder")
        ET.SubElement(cylinder, "radius").text = "0.17"
        ET.SubElement(cylinder, "length").text = "0.09"

        material = ET.SubElement(visual, "material")
        ET.SubElement(material, "ambient").text = "0.12 0.12 0.12 1"
        ET.SubElement(material, "diffuse").text = "0.12 0.12 0.12 1"

        joint = ET.SubElement(
            model, "joint", name=name + "_wheel_joint", type="continuous"
        )
        ET.SubElement(joint, "parent").text = "base_link"
        ET.SubElement(joint, "child").text = link_name
        axis = ET.SubElement(joint, "axis")
        ET.SubElement(axis, "xyz").text = "0 1 0"
        limit = ET.SubElement(axis, "limit")
        ET.SubElement(limit, "effort").text = "100"
        ET.SubElement(limit, "velocity").text = "20"

    return model


def main():
    if len(sys.argv) != 2:
        print("Usage: python3 add_four_wheel_rover.py <world_file>")
        sys.exit(1)

    world_path = Path(sys.argv[1]).expanduser()

    if not world_path.is_file():
        print(f"ERROR: World file not found: {world_path}")
        sys.exit(1)

    # Parse first, before modifying anything.
    tree = ET.parse(world_path)
    root = tree.getroot()

    # Avoid adding the rover twice.
    for existing in root.iter("model"):
        if existing.get("name") == "lunabotics_rover":
            print("The rover is already present in this world.")
            return

    world = root.find("world")
    if world is None:
        print("ERROR: No <world> element found. World file unchanged.")
        sys.exit(1)

    model = rover_model()
    ET.SubElement(model, "pose").text = "0 0 0.3 0 0 0"
    world.append(model)

    # Keep a backup before writing.
    backup_path = world_path.with_suffix(world_path.suffix + ".backup")
    backup_path.write_bytes(world_path.read_bytes())

    ET.indent(tree, space="  ")
    tree.write(world_path, encoding="UTF-8", xml_declaration=True)

    print(f"Rover added to: {world_path}")
    print(f"Backup saved to: {backup_path}")
    print("Note: the rover has no driving controller yet.")


if __name__ == "__main__":
    main()
