#!/usr/bin/env python3
"""Track an orange ball in tray coordinates using four fixed ArUco markers.

Marker IDs must surround the 170 x 170 mm tray as follows::

    0 -------- 1
    |          |
    3 -------- 2

The marker corner nearest the four-marker centroid is treated as the matching
outer tray corner.  This lets the paper cards extend outward by any distance.
The script only reads the camera; it never communicates with the robot.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "logs" / "camera" / "so101_tray_ball_tracker"
DEFAULT_CALIBRATION = DEFAULT_OUT / "marker_to_tray.json"
TRAY_MM = 170.0
EXPECTED = (0, 1, 2, 3)


def open_camera(index: int, width: int, height: int, fps: int):
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened() and platform.system() == "Windows":
        cap.release()
        cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if not cap.isOpened():
        raise RuntimeError(f"camera {index} could not be opened")
    # Most USB UVC cameras only sustain 1080p/30 over USB when using MJPEG.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def marker_map(frame, detector):
    corners, ids, _ = detector.detectMarkers(frame)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float32) for i, c in zip(ids.ravel(), corners)}


def marker_centres(found):
    if any(i not in found for i in EXPECTED):
        return None
    return np.array([found[i].mean(axis=0) for i in EXPECTED], np.float32)


def estimate_cardboard_corners(frame):
    """Estimate TL, TR, BR, BL of the dark-brown tray for one-time calibration."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # The orange ball is brighter than this range; the white gripper has little
    # saturation.  Closing joins the base and rim around small highlights.
    mask = cv2.inRange(hsv, (2, 28, 20), (38, 230, 185))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 100000:
        return None, mask
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float32)
    sums, diffs = hull.sum(axis=1), hull[:, 0] - hull[:, 1]
    corners = np.array([hull[np.argmin(sums)], hull[np.argmax(diffs)],
                        hull[np.argmax(sums)], hull[np.argmin(diffs)]], np.float32)
    return corners, mask


def orange_ball(warped):
    """Return the most ball-like bright orange blob in the rectified tray."""
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    # Orange wraps neither end of OpenCV's hue range.  Brightness separates the
    # orange ball from the darker brown cardboard under the current lighting.
    mask = cv2.inRange(hsv, (0, 105, 105), (28, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if not 800.0 <= area <= 30000.0:
            continue
        (x, y), radius = cv2.minEnclosingCircle(c)
        fill = area / max(np.pi * radius * radius, 1.0)
        if 12.0 <= radius <= 100.0 and fill >= 0.58:
            candidates.append((fill * area, x, y, radius, area, fill))
    if not candidates:
        return None, mask
    _, x, y, radius, area, fill = max(candidates)
    return {"x_px": x, "y_px": y, "radius_px": radius, "area_px": area, "fill": fill}, mask


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--pixels-per-mm", type=float, default=4.0)
    ap.add_argument("--seconds", type=float, default=5.0, help="0 runs until Q or Escape")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    ap.add_argument("--recalibrate", action="store_true", help="redetect the cardboard outer corners")
    ap.add_argument("--tray-corners", type=float, nargs=8, metavar=("TL_X", "TL_Y", "TR_X", "TR_Y", "BR_X", "BR_Y", "BL_X", "BL_Y"),
                    help="one-time image coordinates of the four real tray corners")
    args = ap.parse_args()

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    size = int(round(TRAY_MM * args.pixels_per_mm))
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    args.out.mkdir(parents=True, exist_ok=True)

    cap = open_camera(args.camera, args.width, args.height, args.fps)
    history = deque(maxlen=5)
    rows, last_vis, last_warp = [], None, None
    start = None
    marker_tray_points = None
    if args.calibration.exists() and not args.recalibrate:
        saved = json.loads(args.calibration.read_text(encoding="utf-8"))
        marker_tray_points = np.array(saved["marker_centres_tray_px"], np.float32)
    try:
        for _ in range(30):
            cap.read()
        start = time.monotonic()
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            found = marker_map(frame, detector)
            centres = marker_centres(found)
            if centres is not None and marker_tray_points is None:
                if args.tray_corners is not None:
                    tray_corners = np.array(args.tray_corners, np.float32).reshape(4, 2)
                    calibration_mask = np.zeros(frame.shape[:2], np.uint8)
                else:
                    tray_corners, calibration_mask = estimate_cardboard_corners(frame)
                if tray_corners is not None:
                    initial_H = cv2.getPerspectiveTransform(tray_corners, dst)
                    marker_tray_points = cv2.perspectiveTransform(centres[None, ...], initial_H)[0]
                    marker_corners_tray = {
                        str(i): cv2.perspectiveTransform(found[i][None, ...], initial_H)[0].tolist()
                        for i in EXPECTED
                    }
                    args.calibration.parent.mkdir(parents=True, exist_ok=True)
                    args.calibration.write_text(json.dumps({
                        "tray_size_mm": TRAY_MM,
                        "marker_ids": list(EXPECTED),
                        "marker_centres_tray_px": marker_tray_points.tolist(),
                        "marker_corners_tray_px": marker_corners_tray,
                        "detected_tray_corners_image_px": tray_corners.tolist(),
                    }, indent=2), encoding="utf-8")
                    cv2.imwrite(str(args.out / "calibration_mask.png"), calibration_mask)
            src = centres
            vis = frame.copy()
            row = {"time_s": time.monotonic() - start, "markers": sorted(set(found) & set(EXPECTED)), "ball": None}
            if src is not None and marker_tray_points is not None:
                H = cv2.getPerspectiveTransform(src, marker_tray_points)
                warped = cv2.warpPerspective(frame, H, (size, size))
                ball, _ = orange_ball(warped)
                tray_in_image = cv2.perspectiveTransform(dst[None, ...], np.linalg.inv(H))[0]
                cv2.polylines(vis, [tray_in_image.astype(np.int32)], True, (255, 255, 0), 3, cv2.LINE_AA)
                if ball is not None:
                    history.append((ball["x_px"], ball["y_px"]))
                    sx, sy = np.mean(history, axis=0)
                    x_mm = sx / (size - 1) * TRAY_MM
                    y_mm = sy / (size - 1) * TRAY_MM
                    dx, dy = x_mm - TRAY_MM / 2, y_mm - TRAY_MM / 2
                    row["ball"] = {"x_mm": float(x_mm), "y_mm": float(y_mm),
                                   "dx_mm": float(dx), "dy_mm": float(dy),
                                   "radius_px": float(ball["radius_px"]), "fill": float(ball["fill"])}
                    cv2.circle(warped, (int(sx), int(sy)), int(ball["radius_px"]), (0, 255, 0), 3)
                    cv2.line(warped, (size // 2, size // 2), (int(sx), int(sy)), (0, 255, 255), 2)
                    label = f"dx={dx:+.1f} mm  dy={dy:+.1f} mm"
                    cv2.putText(warped, label, (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
                else:
                    history.clear()
                    cv2.putText(warped, "BALL NOT FOUND", (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
                cv2.drawMarker(warped, (size // 2, size // 2), (255, 0, 255), cv2.MARKER_CROSS, 28, 3)
                last_warp = warped
            else:
                history.clear()
                missing = sorted(set(EXPECTED) - set(found))
                message = f"MISSING MARKERS {missing}" if missing else "TRAY CALIBRATION FAILED"
                cv2.putText(vis, message, (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            rows.append(row)
            last_vis = vis
            if not args.no_window:
                cv2.imshow("SO-101 tray camera", vis)
                if last_warp is not None:
                    cv2.imshow("SO-101 rectified tray (170 x 170 mm)", last_warp)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            if args.seconds > 0 and time.monotonic() - start >= args.seconds:
                break
    finally:
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    detected = [r for r in rows if r["ball"] is not None]
    report = {
        "camera_index": args.camera,
        "tray_size_mm": TRAY_MM,
        "frames": len(rows),
        "four_markers_frames": sum(len(r["markers"]) == 4 for r in rows),
        "ball_frames": len(detected),
        "ball_detection_rate": len(detected) / max(len(rows), 1),
        "last_ball": detected[-1]["ball"] if detected else None,
    }
    if last_vis is not None:
        cv2.imwrite(str(args.out / "camera_annotated.png"), last_vis)
    if last_warp is not None:
        cv2.imwrite(str(args.out / "tray_rectified.png"), last_warp)
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"wrote {args.out}", flush=True)
    raise SystemExit(0 if detected else 2)


if __name__ == "__main__":
    main()
