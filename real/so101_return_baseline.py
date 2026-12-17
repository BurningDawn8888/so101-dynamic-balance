#!/usr/bin/env python3
"""Return J1/J4 to a recorded micro-jog baseline, slowly, then disable their torque."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

NAMES = ("shoulder_pan", "wrist_flex")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--port", default="COM24")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    ap.add_argument("--speed-deg-s", type=float, default=1.0)
    args = ap.parse_args()
    if not 0 < args.speed_deg_s <= 1.0:
        raise SystemExit("Safety limit: speed must be in (0, 1] deg/s")

    old = json.loads(args.log.read_text(encoding="utf-8"))
    arm_names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
    baseline_all = dict(zip(arm_names, old["baseline_deg"]))
    target = np.array([baseline_all[n] for n in NAMES], float)

    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.robot_id, use_degrees=True, cameras={}))
    bus = robot.bus
    start = None
    passed = False
    try:
        bus.connect()
        current_dict = bus.sync_read("Present_Position", NAMES, num_retry=2)
        start = np.array([current_dict[n] for n in NAMES], float)
        delta = target - start
        if np.max(np.abs(delta)) > 3.0:
            raise RuntimeError(f"Refusing recovery larger than 3 deg: {dict(zip(NAMES, delta))}")
        # No-jump enable: latch the exact measured positions first.
        bus.sync_write("Goal_Position", {n: float(start[i]) for i, n in enumerate(NAMES)})
        bus.enable_torque(list(NAMES), num_retry=2)
        time.sleep(0.3)

        duration = max(0.1, float(np.max(np.abs(delta)) / args.speed_deg_s))
        steps = max(2, int(np.ceil(duration * 20)))
        t0 = time.perf_counter()
        for k in range(1, steps + 1):
            cmd = start + delta * (k / steps)
            bus.sync_write("Goal_Position", {n: float(cmd[i]) for i, n in enumerate(NAMES)})
            status = bus.sync_read("Status", NAMES, normalize=False, num_retry=2)
            current = bus.sync_read("Present_Current", NAMES, normalize=False, num_retry=2)
            if any(int(status[n]) != 0 for n in NAMES):
                raise RuntimeError(f"motor status alarm: {status}")
            if any(abs(int(current[n])) > 1000 for n in NAMES):
                raise RuntimeError(f"current limit exceeded: {current}")
            deadline = t0 + duration * k / steps
            time.sleep(max(0.0, deadline - time.perf_counter()))
        time.sleep(1.0)
        final = bus.sync_read("Present_Position", NAMES, num_retry=2)
        error = {n: float(final[n] - target[i]) for i, n in enumerate(NAMES)}
        passed = all(abs(v) <= 0.35 for v in error.values())
        print(json.dumps({"start_deg": dict(zip(NAMES, start)), "target_deg": dict(zip(NAMES, target)),
                          "final_deg": final, "error_deg": error, "pass": passed}, indent=2), flush=True)
    finally:
        if bus.is_connected:
            try:
                bus.disable_torque(list(NAMES), num_retry=2)
            finally:
                bus.disconnect(disable_torque=False)
    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()
