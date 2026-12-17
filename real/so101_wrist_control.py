"""Tray-frame PD control in mm, seconds and degrees. No serial access."""
import csv
import json
import sys
import time
from pathlib import Path
from typing import NamedTuple
from collections import deque
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check_frame(t,x,y,markers):
    if not np.isfinite([t,x,y,markers]).all():
        raise ValueError("球坐标或时间无效")
    if markers < 3:
        raise ValueError("定位标记不足三个")
    if max(abs(x),abs(y)) > 85:
        raise ValueError("球心在托盘投影外，定位不可靠")


class ReturnGuard:
    """Latch return on a valid edge observation or fast inward roll."""
    def __init__(self):
        self.history = deque(maxlen=4)
        self.reason = None
        self.velocity = np.zeros(2)

    def update(self,t,x,y,markers, *, calibration=True):
        check_frame(t,x,y,markers)
        h = self.history
        if h and not 0 < t-h[-1][0] <= .15:
            raise ValueError("相机帧间隔异常")
        p = np.array([y,x],dtype=float)
        h.append((t,p))
        if self.reason:
            return self.reason
        if max(abs(p)) >= 82:
            self.reason = "球靠近挡框"
        elif len(h)>=3 and t-h[0][0] >= .07:
            self.velocity = (p-h[0][1])/(t-h[0][0])
            # Require a sustained displacement above observed stationary jitter.
            travel = p-h[0][1]
            inward = (p*self.velocity<0) & (abs(travel)>=3.5)
            if calibration and np.any(inward & (abs(self.velocity)*.8 >= abs(p))):
                self.reason = "球正快速接近中心"
            elif np.linalg.norm(self.velocity)>180:
                self.reason = "球速过高或定位跳变"
        return self.reason


class Sweep(NamedTuple):
    joint: str
    sign: int
    tag: str
    placement: str


# Rectified image: +x right, +y down. Offset both J4 tracks to clear the jaw.
SWEEPS = {
    "J4 正向": Sweep("wrist_flex", 1, "j4_positive", "右 3.5 cm、上 3 cm"),
    "J4 负向": Sweep("wrist_flex", -1, "j4_negative", "右 3.5 cm、下 3 cm"),
    "J5 正向": Sweep("wrist_roll", 1, "j5_positive", "左 3 cm"),
    "J5 负向": Sweep("wrist_roll", -1, "j5_negative", "右 3 cm"),
}


class RollTest:
    """Normalize each sweep to a decreasing coordinate, keep signed encoder data."""
    def __init__(self, initial, mode="J5 负向"):
        self.mode = mode
        self.spec = SWEEPS[mode]
        self.initial = initial
        self.phase = "baseline"
        self.points = []
        self.onset = self.candidate = self.last = self.at_limit = None
        self.first_crossing = None

    def observe_onset(self,t,x,y,q):
        """Independent two-frame measurement, including early protective returns."""
        if self.phase=="baseline" or self.onset is not None:
            return
        along = y if self.spec.joint=="wrist_flex" else x
        if -self.spec.sign*along > self.x0-5:
            self.first_crossing = None
        elif self.first_crossing is None:
            self.first_crossing = (t,q-self.initial)
        elif t>self.first_crossing[0]:
            self.onset = self.first_crossing[1]
            return self.first_crossing

    def step(self,t,x,y,m,q,cmd):
        check_frame(t,x,y,m)
        # Original negative sweep is the canonical case.
        scale = -self.spec.sign
        along,cross = (y,x) if self.spec.joint=="wrist_flex" else (x,y)
        return scale*self._step(t,scale*along,cross,q,scale*cmd)

    def _step(self,t,x,y,q,cmd):
        if not np.isfinite([q,cmd]).all():
            raise ValueError(f"{self.mode} 角度无效")
        if self.last is None:
            self.start = t
        elif not 0<t-self.last<=.15:
            raise ValueError("相机帧间隔异常")
        self.last = t
        delta = q-self.initial
        if t-self.start>15 or not -1<=self.spec.sign*delta<=5 or not -5.001<=cmd<=.001:
            raise ValueError(f"{self.mode} 超时或越界")
        if self.phase=="baseline":
            self.points.append((x,y))
            if self.spec.joint == "wrist_flex":
                # Broad right-side safety area. Keep the ball away from the
                # tray rim and the jaw, without requiring a precise spot.
                lane = 15 <= y <= 55
            else:
                lane = abs(y) <= 15
            if self.spec.joint == "wrist_flex":
                position_ok = 10 <= abs(x) <= 50 and lane
            else:
                position_ok = 20 <= x <= 50 and lane
            if not position_ok or np.ptp(self.points,axis=0).max()>4:
                if self.spec.joint == "wrist_flex":
                    expected = "校正坐标 |x|=10..50 mm，右侧安全区 y=15..55 mm"
                else:
                    expected = "x=20..50 mm，|y|<=15 mm"
                raise ValueError(f"J4/J5 起始位置不符合：当前校正坐标 x={x:.1f} mm、y={y:.1f} mm，要求 {expected}。请避开夹爪后重新放球")
            if t-self.start>=1:
                self.x0,self.y0 = np.median(self.points,axis=0)
                self.phase = "tilt"
            return 0.
        if self.phase=="tilt":
            if x>self.x0+5 or abs(y-self.y0)>10:
                raise ValueError("球滚动方向异常")
            if x<=self.x0-5:
                if self.candidate is None:
                    self.candidate = delta
                    return cmd
                self.onset = self.candidate
                self.phase = "return"
            else:
                self.candidate = None
                if cmd<=-4.999:
                    if self.at_limit is None:
                        self.at_limit = t
                    if t-self.at_limit>=.5:
                        self.phase = "return"
                if self.phase=="tilt":
                    return max(-5.,cmd-.05)
        if self.phase=="return":
            if abs(cmd)<.0001:
                self.phase = "settle"
                self.settle = t
            return min(0.,cmd+.05)
        if t-self.settle>=.6:
            self.phase = "done"
            label = "未检测到起滚" if self.onset is None else f"检测起滚时 J5 偏移 {self.onset:+.2f}°"
            self.result = f"结束，{label}，回位误差 {delta:+.2f}°"
        return 0.


class Wrist:
    def __init__(self):
        self.history = deque(maxlen=5)
        self.offset = np.zeros(2)
        self.velocity = np.zeros(2)
        self.goal = np.zeros(2)
        self.phase = ["等待", "等待"]
        self.rolling = np.zeros(2,dtype=bool)

    def step(self, t, x, y, markers):
        check_frame(t,x,y,markers)
        h = self.history
        dt = t-h[-1][0] if h else 0
        if h and not 0 < dt <= .15:
            raise ValueError("相机帧间隔异常")
        p = np.array([y,x])
        h.append((t,p))
        if len(h) < 4:
            return self.offset.copy()
        # Estimate speed over a short window, ignoring isolated sub-mm jitter.
        travel = p-h[0][1]
        v = self.velocity = travel/(t-h[0][0])
        self.rolling = ((abs(travel)>=2.5) & (abs(v)>=12)) | (self.rolling & (abs(v)>7))
        for i,(pos,speed) in enumerate(zip(p,v)):
            if max(abs(p))>=82 or np.linalg.norm(v)>180:
                phase, target = "保护回位", 0.
            elif self.rolling[i]:
                # Anticipate the time needed to unwind the current tilt at 2 deg/s.
                horizon = .25 + abs(self.offset[i])/2
                crossing = pos*speed<0 and abs(pos)<=abs(speed)*horizon
                if abs(speed)>=20 and (crossing or abs(pos)<=10 or pos*speed>0):
                    phase, target = "制动", np.clip(-.025*speed,-1.5,1.5)
                else:
                    phase, target = "减倾", 0.
            elif abs(pos)<=10:
                phase, target = "居中跟踪", 0.
            else:
                phase, target = "纠偏", np.clip(-.115*pos,-5,5)
            self.phase[i], self.goal[i] = phase, target
        self.offset += np.clip(self.goal-self.offset,-2*dt,2*dt)
        return self.offset.copy()


def camera(stop, publish, display=None, raw_display=None, diagnostics=None):
    """Publish validated frames; optional diagnostics callback must be nonblocking.

    Timestamps remain capture-start times, not sensor exposure timestamps.
    Diagnostics contain monotonic times and no images; they do not authorize a
    frame or change any validation. Stage start events locate blocked calls.
    """
    import cv2
    sys.path.insert(0,str(ROOT/"tools"))
    import so101_tray_ball_tracker as vision
    state = {"sequence": 0}
    stage = "initialization"
    started = time.perf_counter()

    def report(status, **fields):
        if diagnostics is not None:
            diagnostics({"event": "camera_diagnostic", "stage": stage,
                         "status": status, "monotonic_s": time.monotonic(),
                         **state, **fields})

    def begin(name):
        nonlocal stage, started
        stage, started = name, time.perf_counter()
        report("started")

    def finish(**fields):
        elapsed = 1000*(time.perf_counter()-started)
        state[stage+"_ms"] = elapsed
        report("completed", stage_ms=elapsed, **fields)

    cap = None
    try:
        report("started")
        cal = json.loads((ROOT/"logs/camera/so101_tray_ball_tracker/marker_to_tray.json").read_text())
        corners = {int(k):np.asarray(v,np.float32) for k,v in cal["marker_corners_tray_px"].items()}
        expected = sorted(corners)
        state["expected_ids"] = expected
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),params)
        finish()
        begin("open")
        cap = vision.open_camera(0,1280,720,30)
        finish()
        begin("warmup")
        failures = 0
        for _ in range(15):
            ok, _ = cap.read()
            failures += not ok
        finish(read_failures=failures)
        sequence = 0
        while not stop.is_set():
            sequence += 1
            t = time.monotonic()
            capture_perf = time.perf_counter()
            state = {"sequence": sequence, "capture_started_s": t,
                     "expected_ids": expected}
            begin("acquisition")
            ok,frame = cap.read()
            state["acquired_s"] = time.monotonic()
            acquired_perf = time.perf_counter()
            finish(read_ok=bool(ok))
            if not ok:
                raise ValueError("相机采集未返回图像（cap.read 失败；不等同于已确认 USB 断开）")
            if raw_display is not None:
                begin("raw_display")
                raw_display(frame.copy())
                finish()
            begin("markers")
            found = vision.marker_map(frame,detector)
            ids = sorted(found.keys() & corners.keys())
            missing = [i for i in expected if i not in ids]
            state.update(seen_ids=ids, missing_ids=missing,
                         detected_ids=sorted(found), marker_count=len(ids))
            finish()
            if len(ids)<3:
                seen_text = "、".join(map(str,ids)) if ids else "无"
                missing_text = "、".join(map(str,missing)) if missing else "未知"
                raise ValueError(f"相机画面正常，但可见 ArUco 标记不足 3 个：看到 ID {seen_text}，缺少 ID {missing_text}。请调整相机或补光")
            begin("homography")
            src,dst = [np.concatenate([a[i] for i in ids]) for a in (found,corners)]
            H,_ = cv2.findHomography(src,dst)
            finish()
            if H is None or not np.isfinite(H).all():
                raise ValueError("托盘定位失败")
            begin("warp")
            tray = cv2.warpPerspective(frame,H,(680,680))
            finish()
            begin("ball")
            ball,_ = vision.orange_ball(tray)
            finish(ball_detected=ball is not None)
            if ball is None:
                raise ValueError("球丢失")
            xy = np.array([ball["x_px"],ball["y_px"]])*170/679-85
            if display is not None:
                begin("display")
                display(frame.copy(), (float(xy[0]), float(xy[1])), len(ids))
                finish()
            state["processing_ms"] = 1000*(time.perf_counter()-acquired_perf)
            begin("publish")
            publish((t,*xy,len(ids)))
            finish(frame_age_ms=1000*(time.monotonic()-t), total_elapsed_ms=1000*(time.perf_counter()-capture_perf))
    except Exception as exc:
        report("error", error_type=type(exc).__name__, error=str(exc),
               stage_ms=1000*(time.perf_counter()-started))
        raise
    finally:
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    for path in sys.argv[1:]:
        ctrl = Wrist()
        with open(path,newline="") as f:
            offsets = [ctrl.step(float(r["t"]),1000*float(r["camera_x_m"]),
                                 1000*float(r["camera_y_m"]),int(r["markers"]))
                       for r in csv.DictReader(f) if float(r["t"])<=5]
        print(path,len(offsets),np.min(offsets,0),np.max(offsets,0))
