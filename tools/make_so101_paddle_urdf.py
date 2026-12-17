#!/usr/bin/env python3
"""Generate a prototype SO-101 URDF with a clamped cardboard tray paddle."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import so101_spec as spec  # noqa: E402

# Keep the derived URDF beside the upstream URDF.  Its mesh references are
# relative (`assets/*.stl`), so moving only the XML makes the robot invisible.
OUT = spec.ASSET_ROOT / "so101_cardboard_paddle_proto.urdf"
SIDE = 0.170
THICKNESS = 0.002
RIM_HEIGHT = 0.010
RIM_WALL = 0.003
DENSITY = 0.020 / (0.150 * 0.150 * 0.002)  # derived from the old 20 g placeholder
CENTER_OUT = 0.023923  # near edge at measured inner stop -61.077 mm; tip ~3 mm


def add_box(link, tag, name, size, xyz, color=None):
    node = ET.SubElement(link, tag, name=name)
    ET.SubElement(node, "origin", xyz=" ".join(f"{v:.6g}" for v in xyz), rpy="0 0 0")
    geom = ET.SubElement(node, "geometry")
    ET.SubElement(geom, "box", size=" ".join(f"{v:.6g}" for v in size))
    if tag == "visual" and color is not None:
        material = ET.SubElement(node, "material", name=f"cardboard_{name}")
        ET.SubElement(material, "color", rgba=color)


def main():
    tree = ET.parse(spec.URDF_PATH)
    robot = tree.getroot()
    robot.set("name", "so101_cardboard_paddle_proto")
    robot.insert(1, ET.Comment(
        "PROTOTYPE ONLY: 170 mm cardboard tray, 2 mm base, 10 mm high / 3 mm thick rim; not for sim-to-real"
    ))
    link = ET.SubElement(robot, "link", name="paddle")
    rim_z = THICKNESS / 2.0 + RIM_HEIGHT / 2.0
    edge = (SIDE - RIM_WALL) / 2.0
    boxes = [
        ((SIDE, SIDE, THICKNESS), (0.0, 0.0, 0.0)),
        ((SIDE, RIM_WALL, RIM_HEIGHT), (0.0, edge, rim_z)),
        ((SIDE, RIM_WALL, RIM_HEIGHT), (0.0, -edge, rim_z)),
        ((RIM_WALL, SIDE - 2 * RIM_WALL, RIM_HEIGHT), (edge, 0.0, rim_z)),
        ((RIM_WALL, SIDE - 2 * RIM_WALL, RIM_HEIGHT), (-edge, 0.0, rim_z)),
    ]
    masses = [DENSITY * sx * sy * sz for (sx, sy, sz), _ in boxes]
    mass = sum(masses)
    com_z = sum(m * xyz[2] for m, (_, xyz) in zip(masses, boxes)) / mass
    inertia = [0.0, 0.0, 0.0]
    for m, ((sx, sy, sz), (x, y, z)) in zip(masses, boxes):
        inertia[0] += m * (sy * sy + sz * sz) / 12.0 + m * (y * y + (z - com_z) ** 2)
        inertia[1] += m * (sx * sx + sz * sz) / 12.0 + m * (x * x + (z - com_z) ** 2)
        inertia[2] += m * (sx * sx + sy * sy) / 12.0 + m * (x * x + y * y)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=f"0 0 {com_z:.9g}", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{mass:.9g}")
    ET.SubElement(inertial, "inertia", ixx=f"{inertia[0]:.9g}", ixy="0", ixz="0",
                  iyy=f"{inertia[1]:.9g}", iyz="0", izz=f"{inertia[2]:.9g}")
    for index, (size, xyz) in enumerate(boxes):
        add_box(link, "visual", f"tray_part_{index}", size, xyz, "0.55 0.32 0.12 1")
        add_box(link, "collision", f"tray_part_{index}", size, xyz)
    joint = ET.SubElement(robot, "joint", name="cardboard_paddle_fixed", type="fixed")
    # paddle +Z = gripper-frame -X; paddle +X = gripper-frame +Z (outward).
    ET.SubElement(joint, "origin", xyz=f"-0.001000010205371 0 {CENTER_OUT}", rpy="0 -1.57079632679 0")
    ET.SubElement(joint, "parent", link=spec.EE_LINK)
    ET.SubElement(joint, "child", link="paddle")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(OUT, encoding="utf-8", xml_declaration=True)
    print(f"wrote {OUT}")
    print(f"prototype tray: {SIDE*1000:.0f} x {SIDE*1000:.0f} mm, base {THICKNESS*1000:.1f} mm, "
          f"rim {RIM_HEIGHT*1000:.0f} mm high / {RIM_WALL*1000:.0f} mm thick")
    print(f"placeholder mass {mass*1000:.1f} g, center {CENTER_OUT*1000:.1f} mm beyond gripper frame")


if __name__ == "__main__":
    main()
