#!/usr/bin/env python3
"""Verify the normal SOFollower connect/configure path by holding J1-J5 briefly."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower


ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="COM24")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    ap.add_argument("--seconds", type=float, default=3.0)
    args = ap.parse_args()
    if not 0.5 <= args.seconds <= 5.0:
        raise SystemExit("Safety limit: --seconds must be between 0.5 and 5.0")

    print("STANDARD CONNECT/HOLD TEST")
    print("J1-J5 will hold their measured positions; no gripper goal will be sent.")
    print("The normal connect/configure path enables torque and may cause a small initial motion.")
    if input("Area clear, hand on E-stop, tray removed? Type yes: ").strip().lower() != "yes":
        raise SystemExit("Cancelled")

    robot = SOFollower(
        SOFollowerRobotConfig(port=args.port, id=args.robot_id, use_degrees=True, cameras={})
    )
    rows: list[dict] = []
    start: dict[str, float] = {}
    try:
        robot.connect()
        start = robot.bus.sync_read("Present_Position", num_retry=2)
        hold = {name: float(start[name]) for name in ARM}
        t0 = time.perf_counter()
        next_tick = t0
        while time.perf_counter() - t0 < args.seconds:
            robot.bus.sync_write("Goal_Position", hold)
            pos = robot.bus.sync_read("Present_Position", num_retry=2)
            status = robot.bus.sync_read("Status", num_retry=2)
            row = {"t": time.perf_counter() - t0, "position_deg": pos, "status": status}
            rows.append(row)
            if any(int(status[name]) != 0 for name in ARM):
                raise RuntimeError(f"Motor status alarm: {status}")
            if any(abs(float(pos[name]) - hold[name]) > 3.0 for name in ARM):
                raise RuntimeError(f"Position moved more than 3 degrees: start={hold}, now={pos}")
            next_tick += 1.0 / 30.0
            time.sleep(max(0.0, next_tick - time.perf_counter()))
        final = rows[-1]["position_deg"]
        drift = {name: float(final[name]) - hold[name] for name in ARM}
        print("PASS: standard connection and 30 Hz hold completed")
        print("drift_deg:", json.dumps(drift, ensure_ascii=False))
    finally:
        if robot.is_connected:
            robot.disconnect()
        out = ROOT / "logs" / "real" / "so101_standard_hold"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"hold_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps({"start_deg": start, "samples": rows}, indent=2), encoding="utf-8")
        print(f"Log: {path}")


if __name__ == "__main__":
    main()
