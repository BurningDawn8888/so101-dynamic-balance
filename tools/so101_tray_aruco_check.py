#!/usr/bin/env python3
"""Find the fixed top camera and verify tray ArUco IDs 0..3 without moving the robot."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "logs" / "camera" / "so101_tray_aruco_check"
EXPECTED = {0, 1, 2, 3}


def open_camera(index: int):
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def detect(frame, detector):
    corners, ids, rejected = detector.detectMarkers(frame)
    found = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
    return found, rejected


def score(found):
    wanted = EXPECTED.intersection(found)
    return len(wanted), sum(cv2.contourArea(found[i].astype(np.float32)) for i in wanted)


def capture_best(index: int, detector, frames=30):
    cap = open_camera(index)
    if cap is None:
        return None
    best = None
    try:
        for _ in range(frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            found, _ = detect(frame, detector)
            item = (score(found), frame.copy(), found)
            if best is None or item[0] > best[0]:
                best = item
            time.sleep(0.01)
    finally:
        cap.release()
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", type=int, default=None, help="OpenCV camera index; default scans 0..9")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)

    candidates = [args.camera] if args.camera is not None else list(range(10))
    results = []
    for index in candidates:
        result = capture_best(index, detector)
        if result is not None:
            results.append((result[0], index, result[1], result[2]))
            print(f"camera {index}: IDs {sorted(result[2])}", flush=True)
    if not results:
        raise SystemExit("No camera could be opened. Close other camera programs and try again.")
    _, index, frame, found = max(results, key=lambda x: x[0])
    args.out.mkdir(parents=True, exist_ok=True)
    annotated = frame.copy()
    report = {"camera_index": index, "frame_size": [int(frame.shape[1]), int(frame.shape[0])], "markers": {}}
    for marker_id, pts in sorted(found.items()):
        if marker_id not in EXPECTED:
            continue
        p = pts.astype(np.float32)
        sides = [float(np.linalg.norm(p[(k + 1) % 4] - p[k])) for k in range(4)]
        center = p.mean(axis=0)
        report["markers"][str(marker_id)] = {
            "corners_px": p.round(3).tolist(), "center_px": center.round(3).tolist(),
            "mean_side_px": float(np.mean(sides)), "min_side_px": float(np.min(sides)),
        }
        cv2.polylines(annotated, [p.astype(np.int32)], True, (0, 255, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated, f"ID {marker_id}  {np.mean(sides):.0f}px",
                    tuple(center.astype(int) + np.array([8, -8])), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2, cv2.LINE_AA)
    missing = sorted(EXPECTED - {int(k) for k in report["markers"]})
    report["missing_ids"] = missing
    report["pass"] = not missing and min(v["min_side_px"] for v in report["markers"].values()) >= 30
    cv2.putText(annotated, "PASS" if report["pass"] else f"MISSING {missing}", (30, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0) if report["pass"] else (0, 0, 255), 3)
    image_path = args.out / "annotated.png"
    json_path = args.out / "report.json"
    cv2.imwrite(str(image_path), annotated)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"wrote {image_path}")
    raise SystemExit(0 if report["pass"] else 2)


if __name__ == "__main__":
    main()
