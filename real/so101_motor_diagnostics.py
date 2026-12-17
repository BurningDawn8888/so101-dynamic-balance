#!/usr/bin/env python3
"""Strictly read SO-101 motor configuration and live status; never writes registers."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "real" / "so101_motor_diagnostics"
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
REGISTERS = (
    "Firmware_Major_Version", "Firmware_Minor_Version", "Model_Number",
    "Torque_Enable", "Operating_Mode", "P_Coefficient", "I_Coefficient", "D_Coefficient",
    "Phase", "Unloading_Condition", "LED_Alarm_Condition",
    "Max_Torque_Limit", "Torque_Limit", "Protection_Current", "Protective_Torque",
    "Protection_Time", "Overload_Torque", "Minimum_Startup_Force", "CW_Dead_Zone", "CCW_Dead_Zone",
    "Max_Temperature_Limit", "Min_Voltage_Limit", "Max_Voltage_Limit",
    "Acceleration", "Goal_Time", "Goal_Velocity", "Maximum_Acceleration", "Moving_Velocity_Threshold",
    "Goal_Position", "Present_Position", "Present_Velocity",
    "Present_Load", "Present_Current", "Present_Voltage", "Present_Temperature", "Status", "Moving",
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="COM24")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    ap.add_argument("--joint", choices=ARM, default=None)
    args = ap.parse_args()
    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.robot_id, use_degrees=True, cameras={}))
    bus = robot.bus
    result = {"port": args.port, "robot_id": args.robot_id, "read_only": True, "motors": {}}
    try:
        bus.connect()
        for motor in ([args.joint] if args.joint else ARM):
            values = {}
            for register in REGISTERS:
                try:
                    values[register] = bus.read(register, motor, normalize=False, num_retry=2)
                except Exception as exc:
                    values[register] = f"ERROR: {exc}"
            result["motors"][motor] = values
            print(motor, json.dumps(values), flush=True)
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"diagnostics_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
