#!/usr/bin/env python3
"""Direct-write J1 +2 degree and back test with goal readback and safety guards."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "real" / "so101_j1_bidirectional"
JOINT = "shoulder_pan"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--delta-deg", type=float, default=2.0)
    ap.add_argument("--port", default="COM24")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    args = ap.parse_args()
    if not 0 < args.delta_deg <= 2.0:
        raise SystemExit("Safety limit: delta must be in (0, 2] degrees")
    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.robot_id, use_degrees=True, cameras={}))
    bus = robot.bus
    initial_accel = None
    start_deg = target_deg = None
    start_raw = None
    rows = []

    def sample(phase, t0):
        r = {"phase": phase, "t": time.perf_counter() - t0}
        for reg in ("Goal_Position", "Present_Position", "Present_Velocity", "Present_Load",
                    "Present_Current", "Status", "Moving", "Torque_Enable"):
            r[reg] = bus.read(reg, JOINT, normalize=False, num_retry=2)
        r["position_deg"] = float(bus.read("Present_Position", JOINT, num_retry=2))
        rows.append(r)
        if int(r["Status"]) != 0 or abs(int(r["Present_Current"])) > 1000:
            raise RuntimeError(f"J1 protection stop: {r}")
        if abs(r["position_deg"] - start_deg) > 3.0:
            raise RuntimeError(f"J1 exceeded 3 degree guard: {r['position_deg'] - start_deg:+.3f}")
        return r

    def monitor(phase, seconds):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 <= seconds:
            sample(phase, t0)
            time.sleep(0.05)

    try:
        bus.connect()
        start_deg = float(bus.read("Present_Position", JOINT, num_retry=2))
        start_raw = int(bus.read("Present_Position", JOINT, normalize=False, num_retry=2))
        target_deg = start_deg + args.delta_deg
        initial_accel = int(bus.read("Acceleration", JOINT, normalize=False, num_retry=2))
        bus.write("Goal_Position", JOINT, start_deg, num_retry=2)
        goal_raw = int(bus.read("Goal_Position", JOINT, normalize=False, num_retry=2))
        if abs(goal_raw - start_raw) > 1:
            raise RuntimeError(f"No-jump goal readback failed: present={start_raw}, goal={goal_raw}")
        bus.write("Acceleration", JOINT, 254, normalize=False, num_retry=2)
        bus.enable_torque(JOINT, num_retry=2)
        time.sleep(0.3)
        bus.write("Goal_Position", JOINT, target_deg, num_retry=2)
        monitor("outward", 2.0)
        peak_deg = rows[-1]["position_deg"]
        bus.write("Goal_Position", JOINT, start_deg, num_retry=2)
        monitor("return", 2.0)
        final_deg = rows[-1]["position_deg"]
        result = {"start_deg": start_deg, "target_deg": target_deg, "peak_deg": peak_deg,
                  "final_deg": final_deg, "outward_delta_deg": peak_deg - start_deg,
                  "return_error_deg": final_deg - start_deg}
        result["pass"] = result["outward_delta_deg"] >= 1.0 and abs(result["return_error_deg"]) <= 0.35
        print(json.dumps(result, indent=2), flush=True)
    finally:
        if bus.is_connected:
            try:
                bus.disable_torque(JOINT, num_retry=2)
                if initial_accel is not None:
                    bus.write("Acceleration", JOINT, initial_accel, normalize=False, num_retry=2)
            finally:
                bus.disconnect(disable_torque=False)
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"j1_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps({"start_deg": start_deg, "target_deg": target_deg, "samples": rows}, indent=2), encoding="utf-8")
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
