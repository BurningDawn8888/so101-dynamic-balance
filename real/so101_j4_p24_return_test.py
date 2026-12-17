#!/usr/bin/env python3
"""Temporarily use J4 P=24 to return at most 0.5 degree, then restore P/acceleration."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "real" / "so101_j4_p24_return"
JOINT = "wrist_flex"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target-deg", type=float, required=True)
    ap.add_argument("--port", default="COM24")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    args = ap.parse_args()
    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.robot_id, use_degrees=True, cameras={}))
    bus = robot.bus
    initial_p = initial_accel = None
    start = None
    rows = []

    def read_sample(label):
        r = {"label": label, "t": time.perf_counter()}
        for reg in ("P_Coefficient", "Acceleration", "Torque_Enable", "Goal_Position", "Present_Position",
                    "Present_Velocity", "Present_Load", "Present_Current", "Status", "Moving"):
            r[reg] = bus.read(reg, JOINT, normalize=False, num_retry=2)
        r["position_deg"] = float(bus.read("Present_Position", JOINT, num_retry=2))
        rows.append(r)
        if int(r["Status"]) != 0 or abs(int(r["Present_Current"])) > 1000:
            raise RuntimeError(f"J4 protection stop: {r}")
        return r

    try:
        bus.connect()
        start = float(bus.read("Present_Position", JOINT, num_retry=2))
        delta = args.target_deg - start
        if not -0.5 <= delta < 0:
            raise RuntimeError(f"Refusing: required negative return must be <=0.5 deg, got {delta:+.3f}")
        initial_p = int(bus.read("P_Coefficient", JOINT, normalize=False, num_retry=2))
        initial_accel = int(bus.read("Acceleration", JOINT, normalize=False, num_retry=2))
        bus.write("Goal_Position", JOINT, start, num_retry=2)
        bus.write("P_Coefficient", JOINT, 24, normalize=False, num_retry=2)
        bus.write("Acceleration", JOINT, 10, normalize=False, num_retry=2)
        bus.enable_torque(JOINT, num_retry=2)
        time.sleep(0.3)
        read_sample("hold_start")

        duration = max(0.1, abs(delta) / 0.5)
        steps = max(3, int(np.ceil(duration * 20)))
        t0 = time.perf_counter()
        for k in range(1, steps + 1):
            cmd = start + delta * k / steps
            bus.write("Goal_Position", JOINT, float(cmd), num_retry=2)
            read_sample("return_ramp")
            time.sleep(max(0.0, t0 + duration * k / steps - time.perf_counter()))
        time.sleep(1.0)
        final = read_sample("final")
        error = final["position_deg"] - args.target_deg
        result = {"start_deg": start, "target_deg": args.target_deg, "final_deg": final["position_deg"],
                  "error_deg": error, "pass": abs(error) <= 0.25}
        print(json.dumps(result, indent=2), flush=True)
    finally:
        if bus.is_connected:
            try:
                bus.disable_torque(JOINT, num_retry=2)
                if initial_p is not None:
                    bus.write("P_Coefficient", JOINT, initial_p, normalize=False, num_retry=2)
                if initial_accel is not None:
                    bus.write("Acceleration", JOINT, initial_accel, normalize=False, num_retry=2)
            finally:
                bus.disconnect(disable_torque=False)
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"j4_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps({"initial_p": initial_p, "initial_acceleration": initial_accel,
                                    "start_deg": start, "target_deg": args.target_deg, "samples": rows}, indent=2), encoding="utf-8")
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
