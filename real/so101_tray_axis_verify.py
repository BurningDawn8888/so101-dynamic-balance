#!/usr/bin/env python3
"""Smooth +/-1 degree tray-axis verification through the normal SOFollower path."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

ROOT = Path(__file__).resolve().parents[1]
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TESTS = (("J4", "wrist_flex"), ("J5", "wrist_roll"))
FPS = 30.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--axis", choices=("J4", "J5", "both"), default="both")
    ap.add_argument("--delta-deg", type=float, default=1.0)
    args = ap.parse_args()
    if not 0.1 <= args.delta_deg <= 3.0:
        raise SystemExit("Safety limit: --delta-deg must be between 0.1 and 3.0")
    ramp_s = max(1.0, args.delta_deg / 2.0)
    tests = TESTS if args.axis == "both" else tuple(item for item in TESTS if item[0] == args.axis)
    print("TRAY TWO-AXIS MICRO-MOTION TEST")
    print(f"{args.axis}: +{args.delta_deg:g} deg -> center -> -{args.delta_deg:g} deg -> center; no gripper goal.")
    if input("Tray empty and secure, area clear, hand on E-stop? Type yes: ").strip().lower() != "yes":
        raise SystemExit("Cancelled")

    robot = SOFollower(SOFollowerRobotConfig(
        port="COM24", id="my_awesome_follower_arm", use_degrees=True, cameras={}
    ))
    rows: list[dict] = []
    home: dict[str, float] = {}

    def sample(phase: str, command: dict[str, float]) -> None:
        pos = robot.bus.sync_read("Present_Position", num_retry=2)
        status = robot.bus.sync_read("Status", num_retry=2)
        rows.append({"t": time.perf_counter(), "phase": phase, "command_deg": dict(command),
                     "position_deg": pos, "status": status})
        if any(int(status[n]) != 0 for n in ARM):
            raise RuntimeError(f"Motor alarm during {phase}: {status}")
        if any(abs(float(pos[n]) - home[n]) > 3.0 for n in ARM):
            raise RuntimeError(f"3 degree safety guard during {phase}: home={home}, now={pos}")

    def ramp(phase: str, joint: str, start_offset: float, end_offset: float) -> None:
        count = int(ramp_s * FPS)
        next_tick = time.perf_counter()
        for i in range(1, count + 1):
            alpha = i / count
            offset = start_offset + alpha * (end_offset - start_offset)
            cmd = dict(home)
            cmd[joint] = home[joint] + offset
            robot.bus.sync_write("Goal_Position", cmd)
            sample(phase, cmd)
            next_tick += 1.0 / FPS
            time.sleep(max(0.0, next_tick - time.perf_counter()))
        time.sleep(0.25)

    try:
        robot.connect()
        measured = robot.bus.sync_read("Present_Position", num_retry=2)
        home = {n: float(measured[n]) for n in ARM}
        robot.bus.sync_write("Goal_Position", home)
        time.sleep(0.4)
        for label, joint in tests:
            print(f"{label} +{args.delta_deg:g} degree")
            ramp(f"{label}_positive", joint, 0.0, args.delta_deg)
            ramp(f"{label}_center_from_positive", joint, args.delta_deg, 0.0)
            print(f"{label} -{args.delta_deg:g} degree")
            ramp(f"{label}_negative", joint, 0.0, -args.delta_deg)
            ramp(f"{label}_center_from_negative", joint, -args.delta_deg, 0.0)
        final = robot.bus.sync_read("Present_Position", num_retry=2)
        drift = {n: float(final[n]) - home[n] for n in ARM}
        print("PASS: both tray axes completed and returned")
        print("final drift_deg:", json.dumps(drift))
    finally:
        if robot.is_connected:
            try:
                if home:
                    robot.bus.sync_write("Goal_Position", home)
                    time.sleep(0.3)
            finally:
                robot.disconnect()
        out = ROOT / "logs" / "real" / "so101_tray_axis_verify"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"axis_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps({"home_deg": home, "samples": rows}, indent=2), encoding="utf-8")
        print(f"Log: {path}")


if __name__ == "__main__":
    main()
