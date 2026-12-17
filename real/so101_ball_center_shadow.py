#!/usr/bin/env python3
"""Camera + ONNX policy shadow run for SO-101 ball centering.

This program does not open a serial port and cannot command the robot.  It uses
zero joint position/velocity observations (the policy's trained home pose),
tracks the ball with the fixed top camera, and logs the targets the policy would
request.  The next deployment stage replaces the zero joint state with read-only
encoder values before any motor-control path is considered.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import so101_tray_ball_tracker as vision  # noqa: E402

DEFAULT_POLICY = ROOT / "logs" / "rsl_rl" / "so101_ball_center" / "2026-12-13_14-50-05" / "exported" / "policy.onnx"
DEFAULT_CALIBRATION = ROOT / "logs" / "camera" / "so101_tray_ball_tracker" / "marker_to_tray.json"
DEFAULT_OUT = ROOT / "logs" / "shadow" / "so101_ball_center"
DEFAULT_JOINT_MAP = ROOT / "logs" / "calib" / "so101_sim_real_joint_map.json"

# URDF hard limits in policy joint order; Isaac uses a 0.70 soft-limit factor.
LOWER = np.array([-1.91986, -1.74533, -1.69, -1.65806, -2.74385], np.float32)
UPPER = np.array([1.91986, 1.74533, 1.69, 1.65806, 2.84121], np.float32)
SOFT_FACTOR = 0.70
EMA_ALPHA = 0.15
ARM_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


class Policy:
    def __init__(self, path: Path):
        if path.suffix == ".pt":
            import torch
            self.torch = torch
            self.model = torch.jit.load(str(path), map_location="cpu").eval()
            self.session = None
        else:
            if ort is None:
                raise RuntimeError("onnxruntime is unavailable; pass the exported policy.pt instead")
            self.torch, self.model = None, None
            self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def __call__(self, obs):
        if self.model is not None:
            with self.torch.inference_mode():
                return self.model(self.torch.from_numpy(obs))[0].numpy().astype(np.float32)
        return self.session.run(["actions"], {"obs": obs})[0][0].astype(np.float32)


def velocity(history):
    """Least-squares velocity (m/s) over recent (time, x_m, y_m) samples."""
    if len(history) < 3:
        return np.zeros(2, np.float32)
    a = np.asarray(history, np.float64)
    t = a[:, 0] - a[-1, 0]
    if np.ptp(t) < 0.08:
        return np.zeros(2, np.float32)
    A = np.column_stack((t, np.ones_like(t)))
    return np.array([np.linalg.lstsq(A, a[:, k], rcond=None)[0][0] for k in (1, 2)], np.float32)


def decode_action(action, previous_target):
    mid = (LOWER + UPPER) / 2
    half = (UPPER - LOWER) / 2 * SOFT_FACTOR
    absolute = mid + np.clip(action, -1.0, 1.0) * half
    return EMA_ALPHA * absolute + (1.0 - EMA_ALPHA) * previous_target


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    ap.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--port", default=None, help="optional strict read-only SO-101 port, e.g. COM24")
    ap.add_argument("--robot-id", default="my_awesome_follower_arm")
    ap.add_argument("--encoder-home", type=Path, default=ROOT / "logs" / "calib" / "so101_encoder_home.json")
    ap.add_argument("--joint-map", type=Path, default=DEFAULT_JOINT_MAP)
    ap.add_argument("--saved-pose", type=Path, help="Camera-only shadow at a manually leveled pose")
    args = ap.parse_args()
    if args.saved_pose and args.port:
        ap.error("Saved pose mode excludes serial access")
    if args.saved_pose:
        pose = json.loads(args.saved_pose.read_text(encoding="utf-8"))
        mapping = json.loads(args.joint_map.read_text(encoding="utf-8"))
        if any(tuple(m["joint_names"]) != ARM_NAMES for m in (pose, mapping)):
            ap.error("Invalid joint order")
        real_reference = np.asarray(pose["measured_arm_deg"], np.float32)
        sim_reference = np.asarray(mapping["sim_reference_rad"], np.float32)
        camera_to_policy = np.asarray(mapping["camera_xy_to_policy_xy"], np.float32)
        direction = np.asarray(mapping["direction"], np.float32)

    cal = json.loads(args.calibration.read_text(encoding="utf-8"))
    marker_tray = np.asarray(cal["marker_centres_tray_px"], np.float32)
    marker_corners_tray = {int(k): np.asarray(v, np.float32)
                           for k, v in cal.get("marker_corners_tray_px", {}).items()}
    size = int(round(vision.TRAY_MM * 4.0))
    detector_params = cv2.aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), detector_params)
    policy = Policy(args.policy)
    # Open the camera before the serial bus, so a camera error can never leave
    # a real-arm connection open outside the cleanup block below.
    cap = vision.open_camera(args.camera, args.width, args.height, args.fps)

    bus = None
    encoder_home = None
    joint_map = None
    if args.saved_pose:
        joint_map = mapping
    previous_q, previous_q_time = None, None
    if args.port:
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
        from lerobot.robots.so_follower.so_follower import SOFollower
        if args.joint_map.exists():
            joint_map = json.loads(args.joint_map.read_text(encoding="utf-8"))
            if tuple(joint_map["joint_names"]) != ARM_NAMES:
                raise RuntimeError(f"Joint map order does not match {ARM_NAMES}")
            real_reference = np.asarray(joint_map["real_reference_deg"], np.float32)
            sim_reference = np.asarray(joint_map["sim_reference_rad"], np.float32)
            direction = np.asarray(joint_map["direction"], np.float32)
            camera_to_policy = np.asarray(joint_map.get("camera_xy_to_policy_xy", np.eye(2)), np.float32)
            if camera_to_policy.shape != (2, 2):
                raise RuntimeError("camera_xy_to_policy_xy must be a 2x2 matrix")
            if not np.all(np.isin(direction, (-1.0, 1.0))):
                raise RuntimeError("Joint-map direction values must be +1 or -1")
        else:
            encoder_home = np.asarray(json.loads(args.encoder_home.read_text(encoding="utf-8"))["arm_deg"], np.float32)
        robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.robot_id, use_degrees=True, cameras={}))
        bus = robot.bus
        # Deliberately bypass SOFollower.connect(), which configures registers.
        try:
            bus.connect()
        except Exception:
            cap.release()
            raise

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = args.out / f"shadow_{stamp}.csv"
    report_path = args.out / f"shadow_{stamp}.json"
    samples = deque(maxlen=8)
    previous_action = np.zeros(5, np.float32)
    previous_target = sim_reference.copy() if joint_map is not None else np.zeros(5, np.float32)
    last_H, last_marker_time = None, -1e9
    rows = []
    start = None
    try:
        for _ in range(30):
            cap.read()
        start = time.monotonic()
        while time.monotonic() - start < args.seconds:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            now = time.monotonic()
            found = vision.marker_map(frame, detector)
            centres = vision.marker_centres(found)
            visible = sorted(set(found) & set(vision.EXPECTED))
            row = {"t": now - start, "found": 0, "markers": len(visible), "homography_cached": 0}
            if marker_corners_tray and len(visible) >= 2:
                src_pts = np.concatenate([found[i] for i in visible]).astype(np.float32)
                dst_pts = np.concatenate([marker_corners_tray[i] for i in visible]).astype(np.float32)
                last_H, _ = cv2.findHomography(src_pts, dst_pts, method=0)
                last_marker_time = now
            elif centres is not None:
                last_H = cv2.getPerspectiveTransform(centres, marker_tray)
                last_marker_time = now
            elif last_H is not None and now - last_marker_time <= 0.25:
                row["homography_cached"] = 1
            else:
                samples.clear()
                rows.append(row)
                continue
            tray = cv2.warpPerspective(frame, last_H, (size, size))
            ball, _ = vision.orange_ball(tray)
            if ball is None:
                samples.clear()
                rows.append(row)
                continue
            camera_x = ball["x_px"] / (size - 1) * vision.TRAY_MM / 1000.0 - vision.TRAY_MM / 2000.0
            camera_y = ball["y_px"] / (size - 1) * vision.TRAY_MM / 1000.0 - vision.TRAY_MM / 2000.0
            if joint_map is not None:
                x, y = camera_to_policy @ np.array([camera_x, camera_y], np.float32)
            else:
                x, y = camera_x, camera_y
            samples.append((now, x, y))
            vx, vy = velocity(samples)

            if bus is None:
                q = np.zeros(5, np.float32)
                if args.saved_pose:
                    real_q_deg = real_reference
                    q = sim_reference.copy()
                dq = np.zeros(5, np.float32)
            else:
                positions = bus.sync_read("Present_Position", num_retry=2)
                real_q_deg = np.array([positions[n] for n in ARM_NAMES], np.float32)
                if joint_map is not None:
                    q = sim_reference + direction * np.radians(real_q_deg - real_reference)
                else:
                    q = np.radians(real_q_deg - encoder_home).astype(np.float32)
                if previous_q is None:
                    dq = np.zeros(5, np.float32)
                else:
                    dq = (q - previous_q) / max(now - previous_q_time, 1e-3)
                previous_q, previous_q_time = q.copy(), now

            # Observation order from SO101BallCenterEnvCfg: q(5), dq(5),
            # ball position in paddle frame(3), velocity(3), previous action(5).
            obs = np.concatenate((q, dq, np.array([x, y, 0.021, vx, vy, 0.0], np.float32),
                                  previous_action)).reshape(1, 21)
            action = policy(obs)
            target = decode_action(action, previous_target)
            intent_obs = np.concatenate((q, dq, np.array([x, y, 0.021, vx, vy, 0.0], np.float32),
                                         np.zeros(5, np.float32))).reshape(1, 21)
            intent_action = policy(intent_obs)
            intent_target = decode_action(intent_action, q)
            row.update({"found": 1, "camera_x_m": float(camera_x), "camera_y_m": float(camera_y),
                        "x_m": float(x), "y_m": float(y), "vx_m_s": float(vx), "vy_m_s": float(vy)})
            row.update({f"action_{i + 1}": float(action[i]) for i in range(5)})
            row.update({f"target_rad_{i + 1}": float(target[i]) for i in range(5)})
            if joint_map is not None:
                target_real_deg = real_reference + np.degrees(direction * (target - sim_reference))
                row.update({f"target_real_deg_{i + 1}": float(target_real_deg[i]) for i in range(5)})
                row.update({f"target_real_delta_deg_{i + 1}": float(target_real_deg[i] - real_q_deg[i])
                            for i in range(5)})
                intent_real_deg = real_reference + np.degrees(direction * (intent_target - sim_reference))
                row.update({f"intent_real_delta_deg_{i + 1}": float(intent_real_deg[i] - real_q_deg[i])
                            for i in range(5)})
            rows.append(row)
            previous_action, previous_target = action, target
    finally:
        cap.release()
        if bus is not None and bus.is_connected:
            bus.disconnect(disable_torque=False)

    fields = ["t", "found", "markers", "homography_cached", "camera_x_m", "camera_y_m",
              "x_m", "y_m", "vx_m_s", "vy_m_s"]
    fields += [f"action_{i + 1}" for i in range(5)] + [f"target_rad_{i + 1}" for i in range(5)]
    fields += [f"target_real_deg_{i + 1}" for i in range(5)]
    fields += [f"target_real_delta_deg_{i + 1}" for i in range(5)]
    fields += [f"intent_real_delta_deg_{i + 1}" for i in range(5)]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    valid = [r for r in rows if r["found"]]
    action_values = np.array([[r[f"action_{i + 1}"] for i in range(5)] for r in valid]) if valid else np.empty((0, 5))
    real_delta_values = np.array([[r[f"target_real_delta_deg_{i + 1}"] for i in range(5)] for r in valid
                                  if f"target_real_delta_deg_1" in r])
    intent_delta_values = np.array([[r[f"intent_real_delta_deg_{i + 1}"] for i in range(5)] for r in valid
                                    if f"intent_real_delta_deg_1" in r])
    report = {
        "mode": "real-joint-readonly-shadow" if bus is not None else "vision-only-shadow-no-serial-port",
        "frames": len(rows), "ball_frames": len(valid),
        "four_marker_frames": sum(r["markers"] == 4 for r in rows),
        "two_or_more_marker_frames": sum(r["markers"] >= 2 for r in rows),
        "cached_homography_frames": sum(r["homography_cached"] for r in rows),
        "detection_rate": len(valid) / max(1, len(rows)),
        "max_abs_action": np.max(np.abs(action_values), axis=0).tolist() if valid else None,
        "joint_map": str(args.joint_map) if joint_map is not None else None,
        "max_abs_real_target_delta_deg": (
            np.max(np.abs(real_delta_values), axis=0).tolist() if len(real_delta_values) else None
        ),
        "max_abs_one_step_intent_delta_deg": (
            np.max(np.abs(intent_delta_values), axis=0).tolist() if len(intent_delta_values) else None
        ),
        "last": valid[-1] if valid else None,
        "csv": str(csv_path),
    }
    if args.saved_pose:
        report["mode"] = "camera-only-fixed-pose-no-serial"
        report["pose"] = pose
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if valid else 2)


if __name__ == "__main__":
    main()
