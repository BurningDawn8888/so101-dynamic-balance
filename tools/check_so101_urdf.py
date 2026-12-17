#!/usr/bin/env python3
"""Static, simulator-independent audit of the pinned official SO-101 URDF."""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import so101_spec as spec  # noqa: E402


def main():
    errors, warnings = [], []
    if not spec.URDF_PATH.is_file():
        print(f"FAIL: missing URDF: {spec.URDF_PATH}")
        return 1
    root = ET.parse(spec.URDF_PATH).getroot()
    links = {n.attrib["name"]: n for n in root.findall("link")}
    joints = {n.attrib["name"]: n for n in root.findall("joint")}
    movable = [n.attrib["name"] for n in root.findall("joint") if n.attrib.get("type") != "fixed"]
    for name in (spec.BASE_LINK, spec.EE_LINK):
        if name not in links:
            errors.append(f"missing required link {name!r}")
    if set(movable) != set(spec.JOINT_NAMES):
        errors.append(f"movable joints {movable!r} differ from expected {list(spec.JOINT_NAMES)!r}")
    meshes = root.findall(".//mesh")
    for mesh in meshes:
        filename = mesh.attrib.get("filename", "")
        if not (spec.URDF_PATH.parent / filename).resolve().is_file():
            errors.append(f"missing mesh {filename!r}")
    total_mass = 0.0
    for name, link in links.items():
        inertial = link.find("inertial")
        if inertial is None:
            warnings.append(f"link {name!r} has no inertial")
            continue
        mass_node, inertia = inertial.find("mass"), inertial.find("inertia")
        if mass_node is None or inertia is None:
            errors.append(f"link {name!r} has incomplete inertial")
            continue
        mass = float(mass_node.attrib["value"])
        total_mass += mass
        if not math.isfinite(mass) or mass <= 0:
            errors.append(f"link {name!r} has invalid mass {mass}")
        # Dummy fixed frames may legally be massless in URDF, but PhysX can warn.
        for key in ("ixx", "iyy", "izz"):
            value = float(inertia.attrib[key])
            if not math.isfinite(value) or value < 0:
                errors.append(f"link {name!r} has invalid {key}={value}")
            elif value == 0:
                warnings.append(f"link {name!r} has zero {key}; inspect PhysX importer log")
    print(f"URDF: {spec.URDF_PATH}")
    print(f"links={len(links)} joints={len(joints)} movable={len(movable)} meshes={len(meshes)}")
    print(f"URDF order: {movable}")
    print(f"LeRobot order: {list(spec.JOINT_NAMES)}")
    print(f"total modeled mass: {total_mass:.6f} kg")
    for name in spec.JOINT_NAMES:
        node = joints.get(name)
        limit = node.find("limit") if node is not None else None
        if limit is None:
            errors.append(f"joint {name!r} has no limit")
            continue
        print(f"  {name:14s} [{float(limit.attrib['lower']):+.6f}, {float(limit.attrib['upper']):+.6f}] "
              f"effort={limit.attrib.get('effort')} velocity={limit.attrib.get('velocity')}")
    if movable != list(spec.JOINT_NAMES):
        warnings.append("URDF declaration order differs; map joints by name")
    warnings.append("URDF gripper radians are not calibrated to LeRobot's 0..100 convention")
    for item in dict.fromkeys(warnings):
        print(f"WARN: {item}")
    for item in errors:
        print(f"ERROR: {item}")
    print("PASS" if not errors else "FAIL")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
