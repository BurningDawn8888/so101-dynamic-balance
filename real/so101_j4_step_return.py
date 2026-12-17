#!/usr/bin/env python3
"""Apply one bounded negative J4 step to overcome stiction, monitor, then disable torque."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "real" / "so101_j4_step_return"
JOINT = "wrist_flex"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--delta-deg", type=float, default=-0.75)
    ap.add_argument("--acceleration", type=int, default=10)
    ap.add_argument("--port", default="COM24")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    args = ap.parse_args()
    if not -0.75 <= args.delta_deg < 0:
        raise SystemExit("Safety limit: delta must be negative and no larger than 0.75 degree")
    if not 1 <= args.acceleration <= 254:
        raise SystemExit("Safety limit: acceleration must be in [1, 254]")
    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.robot_id, use_degrees=True, cameras={}))
    bus = robot.bus
    initial_accel = None
    start = target = None
    rows = []
    passed = False
    try:
        bus.connect()
        start = float(bus.read("Present_Position", JOINT, num_retry=2))
        target = start + args.delta_deg
        initial_accel = int(bus.read("Acceleration", JOINT, normalize=False, num_retry=2))
        initial_p = int(bus.read("P_Coefficient", JOINT, normalize=False, num_retry=2))
        if initial_p != 16:
            raise RuntimeError(f"Expected restored P=16, got {initial_p}")
        bus.write("Goal_Position", JOINT, start, num_retry=2)
        bus.write("Acceleration", JOINT, args.acceleration, normalize=False, num_retry=2)
        bus.enable_torque(JOINT, num_retry=2)
        time.sleep(0.3)
        # One bounded step: do not interpolate through the static-friction zone.
        bus.write("Goal_Position", JOINT, target, num_retry=2)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 <= 2.0:
            r = {"t": time.perf_counter() - t0}
            for reg in ("Goal_Position", "Present_Position", "Present_Velocity", "Present_Load",
                        "Present_Current", "Status", "Moving", "Torque_Enable"):
                r[reg] = bus.read(reg, JOINT, normalize=False, num_retry=2)
            r["position_deg"] = float(bus.read("Present_Position", JOINT, num_retry=2))
            rows.append(r)
            if int(r["Status"]) != 0 or abs(int(r["Present_Current"])) > 1000:
                raise RuntimeError(f"J4 protection stop: {r}")
            if abs(r["position_deg"] - start) > 1.2:
                raise RuntimeError(f"J4 exceeded 1.2 degree movement guard: {r['position_deg'] - start:+.3f}")
            time.sleep(0.05)
        final = rows[-1]["position_deg"]
        actual = final - start
        passed = actual <= -0.35 and abs(final - target) <= 0.35
        print(json.dumps({"start_deg": start, "target_deg": target, "final_deg": final,
                          "actual_delta_deg": actual, "target_error_deg": final - target,
                          "pass": passed}, indent=2), flush=True)
    finally:
        if bus.is_connected:
            try:
                bus.disable_torque(JOINT, num_retry=2)
                if initial_accel is not None:
                    bus.write("Acceleration", JOINT, initial_accel, normalize=False, num_retry=2)
            finally:
                bus.disconnect(disable_torque=False)
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"j4_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps({"start_deg": start, "target_deg": target, "samples": rows}, indent=2), encoding="utf-8")
        print(f"wrote {path}", flush=True)
    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()
