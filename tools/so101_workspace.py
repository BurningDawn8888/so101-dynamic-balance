#!/usr/bin/env python3
"""Sample the SO-101 URDF workspace and propose a conservative reach target box.

This is pure NumPy/URDF FK: it does not launch Isaac Sim or access robot hardware.
The proposal is selected around a densely sampled reachable pose and its reported
coverage is the share of uniform box targets within ``--tolerance`` of a sampled
FK point.  It is a training bootstrap, not a collision-free IK certificate.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import so101_spec as spec  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402


def joint_limits(path: Path, names: list[str]) -> np.ndarray:
    root = ET.parse(path).getroot()
    joints = {node.attrib["name"]: node for node in root.findall("joint")}
    out = []
    for name in names:
        limit = joints[name].find("limit")
        if limit is None:
            raise ValueError(f"joint {name!r} has no finite limit")
        out.append((float(limit.attrib["lower"]), float(limit.attrib["upper"])))
    return np.asarray(out, dtype=np.float64)


def nearest_coverage(targets: np.ndarray, cloud: np.ndarray, tolerance: float) -> tuple[float, np.ndarray]:
    """Return coverage and nearest distances without requiring scipy or a huge distance matrix."""
    nearest = np.full(len(targets), np.inf)
    for start in range(0, len(targets), 32):
        chunk = targets[start : start + 32]
        distances2 = ((chunk[:, None, :] - cloud[None, :, :]) ** 2).sum(axis=2)
        nearest[start : start + len(chunk)] = np.sqrt(distances2.min(axis=1))
    return float(np.mean(nearest <= tolerance)), nearest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=50000)
    parser.add_argument("--targets", type=int, default=1000)
    parser.add_argument("--safe-factor", type=float, default=0.70,
                        help="fraction of each URDF range retained around its midpoint")
    parser.add_argument("--half-width", type=float, nargs=3, default=(0.035, 0.045, 0.035),
                        metavar=("X", "Y", "Z"))
    parser.add_argument("--min-z", type=float, default=0.06)
    parser.add_argument("--min-radius", type=float, default=0.10)
    parser.add_argument("--max-home-distance", type=float, default=0.16,
                        help="candidate box center must stay this close to the zero-pose tip")
    parser.add_argument("--tolerance", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--json", type=Path, help="optional path for the machine-readable report")
    args = parser.parse_args()
    if args.samples < 1000 or args.targets < 100:
        parser.error("use at least 1000 samples and 100 targets")
    if not 0.0 < args.safe_factor <= 1.0:
        parser.error("--safe-factor must be in (0, 1]")

    rng = np.random.default_rng(args.seed)
    chain = UrdfChain(spec.URDF_PATH, tip_link=spec.EE_LINK)
    limits = joint_limits(spec.URDF_PATH, chain.joint_names)
    midpoint = limits.mean(axis=1)
    half_range = (limits[:, 1] - limits[:, 0]) * 0.5 * args.safe_factor
    safe_limits = np.column_stack((midpoint - half_range, midpoint + half_range))
    q = rng.uniform(safe_limits[:, 0], safe_limits[:, 1], size=(args.samples, len(chain.joint_names)))
    xyz = np.empty((args.samples, 3), dtype=np.float64)
    for i, pose in enumerate(q):
        xyz[i] = chain.fk(pose)[:3, 3]

    radius = np.linalg.norm(xyz[:, :2], axis=1)
    usable = xyz[(xyz[:, 2] >= args.min_z) & (radius >= args.min_radius)]
    if len(usable) < 100:
        raise RuntimeError("too few usable samples; relax --min-z/--min-radius")

    half_width = np.asarray(args.half_width, dtype=np.float64)
    # Search a deterministic subset of actual reachable poses for the axis-aligned box
    # containing the most sampled FK points.  This avoids choosing the hollow center of
    # an annular workspace merely because it is the coordinate-wise median.
    home_xyz = chain.fk(np.zeros(len(chain.joint_names)))[:3, 3]
    center_pool = usable[np.linalg.norm(usable - home_xyz, axis=1) <= args.max_home_distance]
    if len(center_pool) < 100:
        raise RuntimeError("too few candidate centers near home; increase --max-home-distance")
    candidate_ids = rng.choice(len(center_pool), size=min(512, len(center_pool)), replace=False)
    best_center, best_count = None, -1
    for center in center_pool[candidate_ids]:
        # shoulder_pan and its limits are symmetric: keep the bootstrap target
        # region centered on the robot's sagittal plane rather than accepting
        # a finite-sampling left/right bias.
        center = center.copy()
        center[1] = 0.0
        count = int(np.all(np.abs(usable - center) <= half_width, axis=1).sum())
        if count > best_count:
            best_center, best_count = center.copy(), count
    low, high = best_center - half_width, best_center + half_width
    target_xyz = rng.uniform(low, high, size=(args.targets, 3))
    coverage, nearest = nearest_coverage(target_xyz, usable, args.tolerance)

    quantiles = np.quantile(xyz, (0.01, 0.05, 0.5, 0.95, 0.99), axis=0)
    report = {
        "urdf": str(spec.URDF_PATH),
        "tip_link": spec.EE_LINK,
        "joint_names": chain.joint_names,
        "urdf_limits_rad": limits.tolist(),
        "safe_factor": args.safe_factor,
        "safe_limits_rad": safe_limits.tolist(),
        "samples": args.samples,
        "usable_samples": int(len(usable)),
        "filters_m": {"min_z": args.min_z, "min_xy_radius": args.min_radius},
        "zero_pose_tip_xyz_m": home_xyz.tolist(),
        "max_candidate_center_distance_from_home_m": args.max_home_distance,
        "workspace_xyz_quantiles_m": {
            label: values.tolist()
            for label, values in zip(("p01", "p05", "p50", "p95", "p99"), quantiles)
        },
        "suggested_target_box_m": {"low": low.tolist(), "high": high.tolist()},
        "coverage": {
            "targets": args.targets,
            "tolerance_m": args.tolerance,
            "fraction": coverage,
            "nearest_median_m": float(np.median(nearest)),
            "nearest_p95_m": float(np.quantile(nearest, 0.95)),
            "nearest_max_m": float(nearest.max()),
        },
        "caveat": "FK sample density only; self-collision and table collision are not checked",
    }
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if coverage >= 0.95 else 2


if __name__ == "__main__":
    raise SystemExit(main())
