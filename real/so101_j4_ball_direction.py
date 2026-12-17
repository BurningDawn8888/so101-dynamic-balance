#!/usr/bin/env python3
"""Calibrate which tray-camera direction a small positive wrist-axis tilt moves the ball."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import so101_tray_ball_tracker as vision  # noqa: E402

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
AXES = {"J4": "wrist_flex", "J5": "wrist_roll"}
HOLD_S = 0.5


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--axis", choices=tuple(AXES), default="J4")
    ap.add_argument("--delta-deg", type=float, default=3.0)
    args = ap.parse_args()
    if not 1.0 <= args.delta_deg <= 5.0:
        raise SystemExit("Safety limit: --delta-deg must be between 1 and 5 degrees")
    joint = AXES[args.axis]
    ramp_s = args.delta_deg / 2.0
    print(f"{args.axis} +{args.delta_deg:g} DEG BALL-DIRECTION CALIBRATION")
    print(f"The command sequence is: current -> {args.axis} +{args.delta_deg:g} deg -> current. No gripper goal.")
    if input("Ball centered, tray secure, area clear, hand on E-stop? Type yes: ").strip().lower() != "yes":
        raise SystemExit("Cancelled")

    cal_path = ROOT / "logs" / "camera" / "so101_tray_ball_tracker" / "marker_to_tray.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    marker_corners = {int(k): np.asarray(v, np.float32) for k, v in cal["marker_corners_tray_px"].items()}
    size = int(round(vision.TRAY_MM * 4.0))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    cap = vision.open_camera(0, 1920, 1080, 30)
    robot = SOFollower(SOFollowerRobotConfig(
        port="COM24", id="my_awesome_follower_arm", use_degrees=True, cameras={}
    ))
    home: dict[str, float] = {}
    rows: list[dict] = []
    last_h = None

    def observe(phase: str, command_offset: float) -> None:
        nonlocal last_h
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Camera frame unavailable")
        found = vision.marker_map(frame, detector)
        visible = sorted(set(found) & set(vision.EXPECTED))
        if len(visible) >= 2:
            src = np.concatenate([found[i] for i in visible]).astype(np.float32)
            dst = np.concatenate([marker_corners[i] for i in visible]).astype(np.float32)
            last_h, _ = cv2.findHomography(src, dst, method=0)
        if last_h is None:
            raise RuntimeError("Fewer than two tray markers visible")
        tray = cv2.warpPerspective(frame, last_h, (size, size))
        ball, _ = vision.orange_ball(tray)
        if ball is None:
            raise RuntimeError("Ball lost; returning J4 to its start position")
        x = ball["x_px"] / (size - 1) * vision.TRAY_MM - vision.TRAY_MM / 2
        y = ball["y_px"] / (size - 1) * vision.TRAY_MM - vision.TRAY_MM / 2
        pos = robot.bus.sync_read("Present_Position", num_retry=2)
        status = robot.bus.sync_read("Status", num_retry=2)
        if any(int(status[n]) != 0 for n in ARM):
            raise RuntimeError(f"Motor alarm: {status}")
        if abs(float(pos[joint]) - home[joint]) > args.delta_deg + 1.0:
            raise RuntimeError(f"{args.axis} exceeded the motion safety guard")
        rows.append({"t": time.perf_counter(), "phase": phase, "command_offset_deg": command_offset,
                     "ball_x_mm": float(x), "ball_y_mm": float(y),
                     "axis": args.axis, "joint_deg": float(pos[joint]), "markers": len(visible)})

    def hold(phase: str, offset: float, seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            cmd = dict(home)
            cmd[joint] = home[joint] + offset
            robot.bus.sync_write("Goal_Position", cmd)
            observe(phase, offset)

    def ramp(phase: str, start: float, end: float) -> None:
        t0 = time.perf_counter()
        while True:
            elapsed = time.perf_counter() - t0
            alpha = min(1.0, elapsed / ramp_s)
            offset = start + alpha * (end - start)
            cmd = dict(home)
            cmd[joint] = home[joint] + offset
            robot.bus.sync_write("Goal_Position", cmd)
            observe(phase, offset)
            if alpha >= 1.0:
                break

    try:
        for _ in range(20):
            cap.read()
        robot.connect()
        measured = robot.bus.sync_read("Present_Position", num_retry=2)
        home = {n: float(measured[n]) for n in ARM}
        robot.bus.sync_write("Goal_Position", home)
        hold("baseline", 0.0, 1.0)
        ramp("tilt_positive", 0.0, args.delta_deg)
        hold("tilt_hold", args.delta_deg, HOLD_S)
        ramp("return", args.delta_deg, 0.0)
        hold("settle", 0.0, 0.5)
        baseline = np.mean([[r["ball_x_mm"], r["ball_y_mm"]] for r in rows if r["phase"] == "baseline"], axis=0)
        tilted = np.asarray([[r["ball_x_mm"], r["ball_y_mm"]]
                             for r in rows if r["phase"] in ("tilt_positive", "tilt_hold")])
        displacement = tilted[-1] - baseline
        print(f"PASS: {args.axis} direction capture completed")
        print(json.dumps({"baseline_xy_mm": baseline.tolist(),
                          "end_tilt_xy_mm": tilted[-1].tolist(),
                          "displacement_xy_mm": displacement.tolist()}, indent=2))
    finally:
        if robot.is_connected:
            try:
                if home:
                    robot.bus.sync_write("Goal_Position", home)
                    time.sleep(0.4)
            finally:
                robot.disconnect()
        cap.release()
        out = ROOT / "logs" / "real" / "so101_tray_ball_direction"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{args.axis.lower()}_ball_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps({"axis": args.axis, "joint": joint, "home_deg": home,
                                    "samples": rows}, indent=2), encoding="utf-8")
        print(f"Log: {path}")


if __name__ == "__main__":
    main()
