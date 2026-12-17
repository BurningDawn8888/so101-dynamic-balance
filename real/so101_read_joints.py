#!/usr/bin/env python3
"""Strictly read SO-101 encoder positions without configuring or commanding motors.

Safety properties:
* calls only the low-level bus connect/handshake and Present_Position read;
* never calls SOFollower.connect()/configure();
* never writes Torque_Enable, PID coefficients, operating mode, or Goal_Position;
* closes with disconnect(disable_torque=False), avoiding even a torque-register write.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

ARM_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="COM24")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--period", type=float, default=0.05)
    args = ap.parse_args()

    config = SOFollowerRobotConfig(port=args.port, id=args.robot_id, use_degrees=True, cameras={})
    robot = SOFollower(config)
    rows = []
    try:
        # Deliberately bypass robot.connect(): it configures motor registers.
        robot.bus.connect()
        for _ in range(args.samples):
            t = time.perf_counter()
            degrees = robot.bus.sync_read("Present_Position", num_retry=2)
            arm_deg = np.array([degrees[name] for name in ARM_NAMES], dtype=float)
            row = {
                "time": t,
                "arm_deg": arm_deg.tolist(),
                "arm_rad": np.radians(arm_deg).tolist(),
                "gripper_percent": float(degrees["gripper"]),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            time.sleep(args.period)
    finally:
        if robot.bus.is_connected:
            # False is essential: no Torque_Enable register write on exit.
            robot.bus.disconnect(disable_torque=False)

    if len(rows) >= 2:
        q = np.array([r["arm_rad"] for r in rows])
        print(json.dumps({
            "samples": len(rows),
            "mean_arm_rad": q.mean(axis=0).tolist(),
            "peak_to_peak_rad": np.ptp(q, axis=0).tolist(),
            "read_only": True,
        }, indent=2), flush=True)


if __name__ == "__main__":
    main()
