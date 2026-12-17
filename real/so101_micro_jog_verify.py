#!/usr/bin/env python3
"""Safely jog each SO-101 arm joint +2 degrees and return while logging ArUco motion.

The gripper is never addressed.  The low-level bus is used directly, avoiding
SOFollower.configure().  Goal_Position is first set to the measured current
position before arm torque is enabled.  Initial arm torque states are restored.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import so101_tray_ball_tracker as vision  # noqa: E402

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig  # noqa: E402
from lerobot.robots.so_follower.so_follower import SOFollower  # noqa: E402

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
OUT = ROOT / "logs" / "real" / "so101_micro_jog"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="COM24")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    ap.add_argument("--delta-deg", type=float, default=2.0)
    ap.add_argument("--speed-deg-s", type=float, default=2.0)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    if not 0 < args.delta_deg <= 2.0 or not 0 < args.speed_deg_s <= 2.0:
        raise SystemExit("Safety limit: delta and speed must both be in (0, 2].")

    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = OUT / f"micro_jog_{stamp}.json"
    cap = vision.open_camera(args.camera, 1280, 720, 30)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)

    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.robot_id, use_degrees=True, cameras={}))
    bus = robot.bus
    baseline = None
    initial_torque = None
    log = {"delta_deg": args.delta_deg, "speed_deg_s": args.speed_deg_s, "joints": []}

    def observe(label):
        ok, frame = cap.read()
        found = vision.marker_map(frame, detector) if ok and frame is not None else {}
        pos = bus.sync_read("Present_Position", ARM, num_retry=2)
        centres = {str(i): found[i].mean(axis=0).tolist() for i in sorted(set(found) & set(vision.EXPECTED))}
        return {"label": label, "time": time.perf_counter(), "arm_deg": pos, "marker_centres_px": centres}

    def send(values):
        bus.sync_write("Goal_Position", {name: float(values[i]) for i, name in enumerate(ARM)})

    def ramp(start, target):
        duration = float(np.max(np.abs(target - start)) / args.speed_deg_s)
        steps = max(2, int(np.ceil(duration * 20.0)))
        t0 = time.perf_counter()
        for k in range(1, steps + 1):
            send(start + (target - start) * (k / steps))
            cap.grab()
            deadline = t0 + duration * k / steps
            time.sleep(max(0.0, deadline - time.perf_counter()))

    try:
        for _ in range(20):
            cap.read()
        bus.connect()
        baseline_dict = bus.sync_read("Present_Position", ARM, num_retry=2)
        baseline = np.array([baseline_dict[n] for n in ARM], float)
        initial_torque = bus.sync_read("Torque_Enable", ARM, normalize=False, num_retry=2)
        # Critical no-jump sequence: latch the measured pose as the goal first.
        send(baseline)
        bus.enable_torque(list(ARM), num_retry=2)
        time.sleep(0.3)
        log["baseline_deg"] = baseline.tolist()
        log["initial_torque"] = initial_torque
        log["before"] = observe("before")

        for index, name in enumerate(ARM):
            target = baseline.copy()
            target[index] += args.delta_deg
            before = observe(f"{name}_before")
            ramp(baseline, target)
            time.sleep(0.2)
            peak = observe(f"{name}_plus")
            ramp(target, baseline)
            time.sleep(0.2)
            after = observe(f"{name}_return")
            measured_delta = peak["arm_deg"][name] - before["arm_deg"][name]
            log["joints"].append({"name": name, "measured_delta_deg": measured_delta,
                                  "before": before, "peak": peak, "after": after})
            print(f"{name}: commanded +{args.delta_deg:.1f} deg, measured {measured_delta:+.2f} deg, returned", flush=True)
        log["after"] = observe("after")
    finally:
        if bus.is_connected:
            if baseline is not None:
                try:
                    send(baseline)
                    time.sleep(0.3)
                except Exception:
                    pass
            if initial_torque is not None:
                originally_off = [name for name in ARM if int(initial_torque[name]) == 0]
                if originally_off:
                    try:
                        bus.disable_torque(originally_off, num_retry=2)
                    except Exception:
                        pass
            bus.disconnect(disable_torque=False)
        cap.release()
        log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        print(f"wrote {log_path}", flush=True)


if __name__ == "__main__":
    main()
