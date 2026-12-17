#!/usr/bin/env python3
"""First real SO-101 ball-centering run: five seconds, tight pose and slew limits."""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT / "tools"))
import so101_ball_center_shadow as shadow  # noqa: E402
import so101_tray_ball_tracker as vision  # noqa: E402

ARM = shadow.ARM_NAMES
OFFSET_LIMIT_DEG = np.array([5.0, 2.0, 2.0, 5.0, 5.0], np.float32)
SLEW_DEG_S = 2.0
RUN_S = 5.0


def main() -> None:
    print("SO-101 LIMITED 5-SECOND CLOSED-LOOP TEST")
    print("Limits from manual level: J1/J4/J5 +/-5 deg; J2/J3 +/-2 deg; slew <=2 deg/s.")
    print("The gripper receives no position command.")
    if input("Ball near center, tray secure, area clear, hand on E-stop? Type yes: ").strip().lower() != "yes":
        raise SystemExit("Cancelled")

    mapping = json.loads(shadow.DEFAULT_JOINT_MAP.read_text(encoding="utf-8"))
    real_ref = np.asarray(mapping["real_reference_deg"], np.float32)
    sim_ref = np.asarray(mapping["sim_reference_rad"], np.float32)
    direction = np.asarray(mapping["direction"], np.float32)
    camera_to_policy = np.asarray(mapping["camera_xy_to_policy_xy"], np.float32)
    policy = shadow.Policy(shadow.DEFAULT_POLICY.with_suffix(".pt"))

    cal = json.loads(shadow.DEFAULT_CALIBRATION.read_text(encoding="utf-8"))
    marker_corners = {int(k): np.asarray(v, np.float32) for k, v in cal["marker_corners_tray_px"].items()}
    size = int(round(vision.TRAY_MM * 4.0))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    cap = vision.open_camera(0, 1280, 720, 30)
    robot = SOFollower(SOFollowerRobotConfig(
        port="COM24", id="my_awesome_follower_arm", use_degrees=True, cameras={}
    ))

    rows: list[dict] = []
    ball_hist = deque(maxlen=8)
    last_h = None
    previous_q = sim_ref.copy()
    previous_time = None
    previous_action = np.zeros(5, np.float32)
    previous_target = sim_ref.copy()
    command_deg = real_ref.copy()
    safe_to_return = False

    def smooth_return() -> None:
        nonlocal command_deg
        if not robot.is_connected or not safe_to_return:
            return
        end = time.perf_counter() + 3.0
        while time.perf_counter() < end:
            step = np.clip(real_ref - command_deg, -SLEW_DEG_S / 20.0, SLEW_DEG_S / 20.0)
            command_deg = command_deg + step
            robot.send_action({f"{name}.pos": float(command_deg[i]) for i, name in enumerate(ARM)})
            time.sleep(0.05)

    try:
        for _ in range(20):
            cap.read()
        robot.connect()
        measured = robot.bus.sync_read("Present_Position", num_retry=2)
        measured_deg = np.array([measured[n] for n in ARM], np.float32)
        if np.any(np.abs(measured_deg - real_ref) > np.array([2, 2, 2, 2, 2], np.float32)):
            raise RuntimeError(f"Start pose differs from manual level reference: {measured_deg - real_ref}")
        command_deg = measured_deg.copy()
        robot.send_action({f"{name}.pos": float(command_deg[i]) for i, name in enumerate(ARM)})
        safe_to_return = True
        start = time.monotonic()
        previous_time = start
        frame_i = 0
        while time.monotonic() - start < RUN_S:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Camera frame unavailable")
            now = time.monotonic()
            found = vision.marker_map(frame, detector)
            visible = sorted(set(found) & set(vision.EXPECTED))
            if len(visible) < 2:
                raise RuntimeError("Fewer than two ArUco markers visible")
            src = np.concatenate([found[i] for i in visible]).astype(np.float32)
            dst = np.concatenate([marker_corners[i] for i in visible]).astype(np.float32)
            last_h, _ = cv2.findHomography(src, dst, method=0)
            tray = cv2.warpPerspective(frame, last_h, (size, size))
            ball, _ = vision.orange_ball(tray)
            if ball is None:
                raise RuntimeError("Ball lost")
            camera_xy = np.array([
                ball["x_px"] / (size - 1) * vision.TRAY_MM / 1000.0 - vision.TRAY_MM / 2000.0,
                ball["y_px"] / (size - 1) * vision.TRAY_MM / 1000.0 - vision.TRAY_MM / 2000.0,
            ], np.float32)
            x, y = camera_to_policy @ camera_xy
            ball_hist.append((now, x, y))
            vx, vy = shadow.velocity(ball_hist)

            positions = robot.bus.sync_read("Present_Position", num_retry=2)
            real_q_deg = np.array([positions[n] for n in ARM], np.float32)
            if np.any(np.abs(real_q_deg - real_ref) > OFFSET_LIMIT_DEG + 1.0):
                raise RuntimeError(f"Measured pose exceeded safety guard: {real_q_deg - real_ref}")
            q = sim_ref + direction * np.radians(real_q_deg - real_ref)
            dt = max(now - previous_time, 1e-3)
            dq = (q - previous_q) / dt
            obs = np.concatenate((q, dq, np.array([x, y, 0.021, vx, vy, 0.0], np.float32),
                                  previous_action)).reshape(1, 21)
            action = policy(obs)
            target = shadow.decode_action(action, previous_target)
            desired_deg = real_ref + np.degrees(direction * (target - sim_ref))
            desired_deg = np.clip(desired_deg, real_ref - OFFSET_LIMIT_DEG, real_ref + OFFSET_LIMIT_DEG)
            max_step = SLEW_DEG_S * dt
            command_deg = command_deg + np.clip(desired_deg - command_deg, -max_step, max_step)
            robot.send_action({f"{name}.pos": float(command_deg[i]) for i, name in enumerate(ARM)})
            if frame_i % 5 == 0:
                status = robot.bus.sync_read("Status", num_retry=2)
                if any(int(status[n]) != 0 for n in ARM):
                    raise RuntimeError(f"Motor alarm: {status}")
            rows.append({"t": now - start, "camera_x_m": float(camera_xy[0]), "camera_y_m": float(camera_xy[1]),
                         **{f"q_deg_{i+1}": float(real_q_deg[i]) for i in range(5)},
                         **{f"cmd_deg_{i+1}": float(command_deg[i]) for i in range(5)}})
            previous_q, previous_time = q.copy(), now
            previous_action, previous_target = action, target
            frame_i += 1
        print("CONTROL PHASE COMPLETE; returning toward manual reference")
        smooth_return()
        final = robot.bus.sync_read("Present_Position", num_retry=2)
        final_deg = np.array([final[n] for n in ARM], np.float32)
        print("final encoder error_deg:", (final_deg - real_ref).round(3).tolist())
        print("IMPORTANT: verify physical level with the ball; encoder return is not proof of level.")
    finally:
        if robot.is_connected:
            try:
                smooth_return()
            finally:
                robot.disconnect()
        cap.release()
        out = ROOT / "logs" / "real" / "so101_ball_center_limited"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"limited_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        fields = (["t", "camera_x_m", "camera_y_m"] +
                  [f"q_deg_{i+1}" for i in range(5)] + [f"cmd_deg_{i+1}" for i in range(5)])
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"Log: {path}")


if __name__ == "__main__":
    main()
