#!/usr/bin/env python3
"""Test J4 with Acceleration=10: +0.5 degree and back, then restore all touched state."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "real" / "so101_j4_low_accel"
JOINT = "wrist_flex"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="COM24")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    args = ap.parse_args()
    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.robot_id, use_degrees=True, cameras={}))
    bus = robot.bus
    initial_accel = None
    start = None
    rows = []

    def sample(label):
        r = {"label": label, "t": time.perf_counter()}
        for reg in ("Acceleration", "Torque_Enable", "Goal_Position", "Present_Position", "Present_Velocity",
                    "Present_Load", "Present_Current", "Status", "Moving"):
            r[reg] = bus.read(reg, JOINT, normalize=False, num_retry=2)
        r["position_deg"] = float(bus.read("Present_Position", JOINT, num_retry=2))
        rows.append(r)
        if int(r["Status"]) != 0 or abs(int(r["Present_Current"])) > 1000:
            raise RuntimeError(f"J4 protection stop: {r}")
        return r

    def ramp(a, b, duration=1.0):
        steps = 20
        t0 = time.perf_counter()
        for k in range(1, steps + 1):
            cmd = a + (b - a) * k / steps
            bus.write("Goal_Position", JOINT, float(cmd), num_retry=2)
            sample("ramp")
            time.sleep(max(0.0, t0 + duration * k / steps - time.perf_counter()))

    try:
        bus.connect()
        initial_accel = int(bus.read("Acceleration", JOINT, normalize=False, num_retry=2))
        start = float(bus.read("Present_Position", JOINT, num_retry=2))
        bus.write("Goal_Position", JOINT, start, num_retry=2)
        bus.write("Acceleration", JOINT, 10, normalize=False, num_retry=2)
        bus.enable_torque(JOINT, num_retry=2)
        time.sleep(0.3)
        sample("hold_start")
        ramp(start, start + 0.5)
        time.sleep(0.5)
        peak = sample("peak")
        ramp(start + 0.5, start)
        time.sleep(1.0)
        final = sample("final")
        result = {
            "start_deg": start,
            "peak_deg": peak["position_deg"],
            "final_deg": final["position_deg"],
            "outward_delta_deg": peak["position_deg"] - start,
            "return_error_deg": final["position_deg"] - start,
        }
        result["pass"] = result["outward_delta_deg"] >= 0.25 and abs(result["return_error_deg"]) <= 0.25
        print(json.dumps(result, indent=2), flush=True)
    finally:
        if bus.is_connected:
            try:
                if start is not None:
                    bus.write("Goal_Position", JOINT, start, num_retry=2)
                    time.sleep(0.3)
                bus.disable_torque(JOINT, num_retry=2)
                if initial_accel is not None:
                    bus.write("Acceleration", JOINT, initial_accel, normalize=False, num_retry=2)
            finally:
                bus.disconnect(disable_torque=False)
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"j4_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps({"initial_acceleration": initial_accel, "start_deg": start, "samples": rows}, indent=2), encoding="utf-8")
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
