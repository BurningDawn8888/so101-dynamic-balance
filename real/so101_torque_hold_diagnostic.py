#!/usr/bin/env python3
"""Latch one SO-101 joint at its present position and observe torque state for two seconds."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "real" / "so101_torque_hold"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--joint", default="wrist_flex", choices=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"))
    ap.add_argument("--port", default="COM24")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    ap.add_argument("--seconds", type=float, default=2.0)
    args = ap.parse_args()
    if not 0 < args.seconds <= 2.0:
        raise SystemExit("Safety limit: duration must be in (0, 2] seconds")

    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.robot_id, use_degrees=True, cameras={}))
    bus = robot.bus
    samples = []
    start_deg = None
    try:
        bus.connect()
        start_deg = float(bus.read("Present_Position", args.joint, num_retry=2))
        # No-jump enable sequence.
        bus.write("Goal_Position", args.joint, start_deg, num_retry=2)
        bus.enable_torque(args.joint, num_retry=2)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 <= args.seconds:
            sample = {"t": time.perf_counter() - t0}
            for reg in ("Torque_Enable", "Lock", "Goal_Position", "Present_Position", "Present_Velocity",
                        "Present_Load", "Present_Current", "Present_Voltage", "Present_Temperature", "Status", "Moving"):
                sample[reg] = bus.read(reg, args.joint, normalize=False, num_retry=2)
            # Also read normalized degrees for an unambiguous movement guard.
            sample["Present_Position_Deg"] = float(bus.read("Present_Position", args.joint, num_retry=2))
            samples.append(sample)
            print(json.dumps(sample), flush=True)
            if int(sample["Status"]) != 0:
                raise RuntimeError(f"motor alarm status {sample['Status']}")
            if abs(sample["Present_Position_Deg"] - start_deg) > 0.5:
                raise RuntimeError("position moved more than 0.5 degree")
            time.sleep(0.05)
    finally:
        if bus.is_connected:
            try:
                bus.disable_torque(args.joint, num_retry=2)
            finally:
                bus.disconnect(disable_torque=False)
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{args.joint}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps({"joint": args.joint, "start_deg": start_deg, "samples": samples}, indent=2), encoding="utf-8")
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
