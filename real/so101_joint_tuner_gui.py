#!/usr/bin/env python3
"""Safe GUI for manually positioning SO-101 follower joints J2-J5."""
from __future__ import annotations

import json
import logging
from collections import deque
from datetime import datetime
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox
try:
    from PIL import Image, ImageTk
except ImportError:
    Image = ImageTk = None
import so101_wrist_control as wrist

import numpy as np

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

ROOT = Path(__file__).resolve().parents[1]
SAVE_PATH = ROOT / "logs" / "calib" / "so101_manual_level_reference.json"
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
EDITABLE = ARM[1:]
LABELS = {
    "shoulder_lift": "J2  shoulder_lift",
    "elbow_flex": "J3  elbow_flex",
    "wrist_flex": "J4  wrist_flex",
    "wrist_roll": "J5  wrist_roll",
}
SLEW_DEG_S = 3.0
CONTROL_HZ = 20.0
LIMIT_MARGIN_DEG = 3.0
PREVIEW_TOLERANCE = 1.0
# Lined tray, five-point static check, 2026-12-15 15:27:26. Independent of ordinary saves.
STANDARD = dict(zip(EDITABLE, (-47.42857142857143, 41.45054945054945, 17.582417582417584, 88.0989010989011)))
STANDARD_MEASURED = dict(zip(EDITABLE, (-47.42857142857143, 41.8021978021978, 19.208791208791208, 88.3956043956044)))


class FrameLog:
    """One file per run. Camera and control events share a monotonic clock."""
    def __init__(self, mode, base, measured):
        folder = ROOT / "logs/real/so101_wrist_frames"
        folder.mkdir(parents=True, exist_ok=True)
        tag = wrist.SWEEPS[mode].tag if mode in wrist.SWEEPS else ("live" if mode=="实机" else "preview")
        self.path = folder / f"{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
        self.start = time.monotonic()
        self.pending = queue.SimpleQueue()
        self.error = None
        stream = self.path.open("x", encoding="utf-8", buffering=1)
        self.thread = threading.Thread(target=self.write, args=(stream,),daemon=True)
        self.thread.start()
        self.add("start", mode=mode, base_deg=dict(base), measured_deg=dict(measured))

    def add(self, event, **fields):
        self.pending.put(dict(event=event, t_s=time.monotonic()-self.start, **fields))

    def write(self, stream):
        try:
            with stream:
                while (row := self.pending.get()) is not None:
                    stream.write(json.dumps(row,ensure_ascii=False,default=float)+"\n")
        except Exception as exc:
            self.error = str(exc)
            logging.exception("Frame log failed")

    def close(self, reason):
        self.add("end",reason=reason)
        self.pending.put(None)
        logging.info("Frame log %s",self.path)


class JointTuner:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SO-101 从臂手工调姿（J2–J5） · 双腕规则控制（未使用神经网络）")
        self.root.geometry("1150x680")
        self.mode = None
        self.session_pose = None
        self.recent_positions = deque(maxlen=12)
        self.trace = None
        self.camstop = threading.Event()
        self.previewed = False
        self.preview_reason = "尚未完成 5 秒预览"
        self.frame = None
        self.camera_thread = None
        self.view_window = None
        self.view_label = None
        self.view_photo = None
        self.view_queue = queue.Queue(maxsize=1)
        self.camera_heartbeat = None
        self.view_stop = threading.Event()
        self.view_thread = None
        self.root.protocol("WM_DELETE_WINDOW", self.on_window_close)
        self.robot: SOFollower | None = None
        self.connected = False
        self.worker: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.events: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.desired = {name: 0.0 for name in ARM}
        self.commanded = {name: 0.0 for name in ARM}
        self.measured = {name: 0.0 for name in ARM}
        self.limits = {name: (-180.0, 180.0) for name in ARM}
        self.scales: dict[str, tk.Scale] = {}
        self.measured_vars = {name: tk.StringVar(value="--") for name in EDITABLE}
        self.target_vars = {name: tk.StringVar(value="--") for name in EDITABLE}
        self.status_vars = {name: tk.StringVar(value="--") for name in EDITABLE}
        self.connection_var = tk.StringVar(value="未连接：机械臂不会动作")
        self._build()
        self.root.after(50, self.poll_events)

    def _build(self):
        tk.Label(self.root, text="SO-101 从臂手工调姿", font=("Microsoft YaHei UI", 20, "bold")).pack(pady=(14, 4))
        tk.Label(
            self.root,
            text="只控制 J2–J5；J1保持初始位置；夹爪不发送目标。滑条按 3°/秒限速移动。",
            font=("Microsoft YaHei UI", 11),
        ).pack()
        tk.Label(self.root, textvariable=self.connection_var, fg="#b00020", font=("Microsoft YaHei UI", 11, "bold")).pack(pady=8)

        top = tk.Frame(self.root)
        top.pack(pady=4)
        self.connect_btn = tk.Button(top, text="连接并保持当前位置", width=22, height=2, command=self.connect)
        self.connect_btn.pack(side=tk.LEFT, padx=8)
        self.attach_btn = tk.Button(self.root,text="接管已保持的从臂（不切换扭矩）",command=lambda:self.connect(True))
        self.attach_btn.pack()
        self.baseline_btn = tk.Button(self.root,text="设为当前基准并预览（仅本次连接）",
                                      command=lambda:self.begin(False,rebase=True),
                                      state=tk.DISABLED,bg="#c9e9ff")
        self.baseline_btn.pack()
        self.save_btn = tk.Button(top, text="保存当前实测角度", width=22, height=2, state=tk.DISABLED, command=self.save)
        self.save_btn.pack(side=tk.LEFT, padx=8)
        self.hold_exit_btn = tk.Button(top, text="保存并保持扭矩退出", width=22, height=2, state=tk.DISABLED,
                                       command=self.save_hold_exit)
        self.hold_exit_btn.pack(side=tk.LEFT, padx=8)
        self.release_btn = tk.Button(top, text="释放扭矩并退出", width=20, height=2, state=tk.DISABLED,
                                     bg="#ffd6d6", command=self.release_exit)
        self.release_btn.pack(side=tk.LEFT, padx=8)

        bar = tk.Frame(self.root)
        bar.pack()
        self.home_btn = tk.Button(bar,text="回到标准位置（带垫片）",command=self.return_standard,
                                  state=tk.DISABLED,bg="#c9e9ff")
        self.home_btn.pack(side=tk.LEFT,padx=6)
        self.preview_btn = tk.Button(bar,text="双腕预览 5 秒",command=lambda:self.begin(False),state=tk.DISABLED)
        self.preview_btn.pack(side=tk.LEFT)
        self.live_btn = tk.Button(bar,text="双腕实机 5 秒",command=lambda:self.begin(True),state=tk.DISABLED)
        self.live_btn.pack(side=tk.LEFT)
        calibration_bar = tk.Frame(self.root)
        calibration_bar.pack(pady=3)
        tk.Label(calibration_bar,text="起滚标定（按校正画面放球）").pack(side=tk.LEFT)
        self.cal_buttons = {}
        for name,spec in wrist.SWEEPS.items():
            button = tk.Button(calibration_bar,text=name+"\n"+spec.placement,
                               command=lambda key=name:self.begin(True,key),state=tk.DISABLED)
            button.pack(side=tk.LEFT,padx=4)
            self.cal_buttons[name] = button

        tk.Button(bar,text="停止调整，保持当前指令",bg="#ffd6d6",command=self.cancel).pack(side=tk.LEFT)
        self.info = tk.StringVar(value="先保存调平姿态，再预览。停止按钮不能代替硬件急停。")
        tk.Label(self.root,textvariable=self.info,wraplength=950).pack()
        tk.Button(self.root, text="打开实时画面（含球心和位置区域）", command=self.open_view).pack(pady=(2, 0))
        table = tk.Frame(self.root, bd=1, relief=tk.GROOVE)
        table.pack(fill=tk.BOTH, expand=True, padx=18, pady=12)
        headers = ("关节", "粗调", "微调", "常用", "目标角度滑条", "常用", "微调", "粗调", "目标", "实测", "状态")
        for c, text in enumerate(headers):
            tk.Label(table, text=text, font=("Microsoft YaHei UI", 10, "bold")).grid(row=0, column=c, padx=5, pady=8)

        for row, name in enumerate(EDITABLE, start=1):
            tk.Label(table, text=LABELS[name], width=18, anchor="w").grid(row=row, column=0, padx=6, pady=12)
            tk.Button(table, text="−2°", width=6, command=lambda n=name: self.nudge(n, -2.0)).grid(row=row, column=1)
            tk.Button(table, text="−0.5°", width=7, command=lambda n=name: self.nudge(n, -0.5)).grid(row=row, column=2)
            tk.Button(table, text="−1°", width=7, command=lambda n=name: self.nudge(n, -1.0)).grid(row=row, column=3)
            scale = tk.Scale(table, from_=-180, to=180, resolution=0.1, orient=tk.HORIZONTAL, length=430,
                             state=tk.DISABLED, command=lambda value, n=name: self.scale_changed(n, value))
            scale.grid(row=row, column=4, padx=6)
            self.scales[name] = scale
            tk.Button(table, text="+1°", width=7, command=lambda n=name: self.nudge(n, 1.0)).grid(row=row, column=5)
            tk.Button(table, text="+0.5°", width=7, command=lambda n=name: self.nudge(n, 0.5)).grid(row=row, column=6)
            tk.Button(table, text="+2°", width=6, command=lambda n=name: self.nudge(n, 2.0)).grid(row=row, column=7)
            tk.Label(table, textvariable=self.target_vars[name], width=9).grid(row=row, column=8)
            tk.Label(table, textvariable=self.measured_vars[name], width=9).grid(row=row, column=9)
            tk.Label(table, textvariable=self.status_vars[name], width=8).grid(row=row, column=10)

        warning = (
            "安全：连接前取下球并清空工作区，手放在急停处。绿色状态应为 0。\n"
            "“保持扭矩退出”后机械臂仍带电，禁止用手强行掰动；需要释放时重新打开界面或切断电机电源。"
        )
        tk.Label(self.root, text=warning, fg="#8a3b00", justify=tk.LEFT, font=("Microsoft YaHei UI", 10)).pack(pady=(0, 12))

    def refresh_buttons(self):
        idle = self.connected and not self.mode and not (
            self.camera_thread and self.camera_thread.is_alive())
        self.preview_btn.config(state=tk.NORMAL if idle else tk.DISABLED)
        self.baseline_btn.config(state=tk.NORMAL if idle else tk.DISABLED)
        self.home_btn.config(state=tk.NORMAL if idle else tk.DISABLED)
        self.live_btn.config(state=tk.NORMAL if idle and self.previewed else tk.DISABLED)
        for button in self.cal_buttons.values():
            button.config(state=tk.NORMAL if idle and self.previewed else tk.DISABLED)

    def open_view(self):
        """Show the latest rectified tray frame. It is fed by an active preview/run."""
        if self.view_window is not None and self.view_window.winfo_exists():
            self.view_window.lift()
            return
        self.view_window = tk.Toplevel(self.root)
        self.view_window.title("顶部相机 · 托盘位置标记")
        self.view_window.geometry("1280x820")
        self.view_label = tk.Label(self.view_window, text="尚未开始预览或实机运行\n点击主窗口的预览按钮后显示画面")
        self.view_label.pack(fill=tk.BOTH, expand=True)
        self.view_window.protocol("WM_DELETE_WINDOW", self.close_view)
        if not (self.camera_thread and self.camera_thread.is_alive()):
            self.view_stop.clear()
            self.view_thread = threading.Thread(target=self._view_capture, daemon=True)
            self.view_thread.start()
        self._refresh_view()

    def _view_capture(self):
        import cv2
        try:
            import sys
            sys.path.insert(0, str(ROOT / "tools"))
            import so101_tray_ball_tracker as vision
            cap = vision.open_camera(0, 1280, 720, 30)
            try:
                while not self.view_stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    self._show_raw_frame(frame)
            finally:
                cap.release()
        except Exception as exc:
            self.events.put(("info", "实时画面打开失败：" + str(exc)))

    def _show_raw_frame(self, frame):
        cv2 = __import__("cv2")
        cv2.putText(frame, "standalone camera view | no motor command", (18, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        try:
            self.view_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.view_queue.put_nowait(frame)
        except queue.Full:
            pass

    def close_view(self):
        self.view_stop.set()
        if self.view_thread and self.view_thread.is_alive():
            self.view_thread.join(timeout=1.0)
        if self.view_window is not None:
            self.view_window.destroy()
        self.view_window = self.view_label = self.view_photo = None

    def _refresh_view(self):
        if self.view_window is None or not self.view_window.winfo_exists():
            return
        try:
            image = self.view_queue.get_nowait()
        except queue.Empty:
            image = None
        if image is not None and ImageTk is not None:
            rgb = image[:, :, ::-1]
            pil = Image.fromarray(rgb)
            pil.thumbnail((1200,720), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(pil)
            self.view_photo = photo
            self.view_label.configure(image=photo, text="")
        self.view_window.after(80, self._refresh_view)

    def _show_frame(self, tray, xy, markers):
        """Show the raw top-camera view so the four corner markers remain visible."""
        import cv2
        # This timestamp is updated by the camera worker, independently of
        # the control loop. It lets advance() distinguish camera stalls from
        # a delayed motor/control cycle.
        self.camera_heartbeat = time.monotonic()
        image = tray
        cv2.putText(image,f"top camera | ball x={xy[0]:+.1f} y={xy[1]:+.1f} mm  markers={markers}",(18,38),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,255,255),2)
        try:
            self.view_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.view_queue.put_nowait(image)
        except queue.Full:
            pass

    def blocked(self, reason):
        self.previewed = False
        self.preview_reason = reason
        self.info.set(reason)
        logging.warning(reason)
        self.refresh_buttons()

    def return_standard(self):
        if not self.connected or self.mode:
            return
        lines = [f"J{i}   当前 {self.measured[n]:.2f}°   指令 {STANDARD[n]:.2f}°   参考实测 {STANDARD_MEASURED[n]:.2f}°"
                 for i,n in enumerate(EDITABLE,2)]
        prompt = "\n".join(lines)+"\n仅调 J2–J5，目标限速 1°/秒。\n请取下球，清空工作区，手放在急停处。点击确定开始回位。"
        if not messagebox.askokcancel("回到标准位置",prompt,parent=self.root,default=messagebox.CANCEL):
            return
        with self.lock:
            if self.mode or not self.connected or self.stop_event.is_set():
                return
            for i,n in enumerate(EDITABLE,2):
                lo,hi = self.limits[n]
                if not (lo <= STANDARD[n] <= hi and
                        abs(self.desired[n]-self.commanded[n])<.01 and
                        all(abs(v-STANDARD[n])<=5 for v in (self.measured[n],self.commanded[n]))):
                    self.info.set(f"未启动。J{i} 仍在调节、超限或距标准超过 5°。")
                    return
            self.previewed = False
            self.preview_reason = "回位后请重新预览"
            self.mode = "回位"
            self.home_start = self.measured.copy()
            self.home_deadline = time.monotonic()+9
            self.settled = 0
            self.desired.update(STANDARD)
        self.refresh_buttons()
        self.info.set("正在缓慢回位，可随时点击停止调整")
        self.save_btn.config(state=tk.DISABLED)
        for scale in self.scales.values():
            scale.config(state=tk.DISABLED)

    def check_return(self):
        if time.monotonic()>self.home_deadline:
            self.finish_locked("超时，保持最后指令")
            return
        for n in EDITABLE:
            a,b = sorted((self.home_start[n],STANDARD[n]))
            if not a-1 <= self.measured[n] <= b+1:
                self.finish_locked("偏离预期范围，停止调整")
                return
        if any(abs(self.commanded[n]-STANDARD[n])>.001 for n in EDITABLE):
            return
        self.settled += 1
        if self.settled>=16:
            errors = [self.measured[n]-STANDARD_MEASURED[n] for n in EDITABLE]
            ok = max(map(abs,errors)) < .5
            report = "实测达标" if ok else "实测未达标，请检查托盘"
            self.finish_locked(report+"，J2–J5 误差 "+", ".join(f"{e:+.2f}°" for e in errors))

    def begin(self, live, calibrate=None, rebase=False):
        if not self.connected or self.mode:
            return
        if self.camera_thread and self.camera_thread.is_alive():
            self.info.set("相机正在释放，请稍后再点。"+self.preview_reason)
            return
        self.view_stop.set()
        if live and not self.previewed:
            self.info.set("实机未启动。"+self.preview_reason)
            return
        try:
            prompt = (f"以托盘中心为原点，球放在{wrist.SWEEPS[calibrate].placement}，确认路径避开夹爪。\n仅 {calibrate}，目标限速 1°/秒，最多 5°，起滚后回到起始目标。\n异常停止会保持最后指令，托盘可能倾斜。"
                      if calibrate else "J4/J5 最多 ±5°，目标限速 2°/秒，含回程共 5 秒。")
            if live and not messagebox.askokcancel("实机确认",prompt+"\n请清空工作区，手放在急停处。点击确定开始。",parent=self.root,default=messagebox.CANCEL):
                return
            if live and not self.previewed:
                self.info.set(self.preview_reason)
                return
            if rebase and (live or calibrate):
                raise ValueError("重设基准只允许预览")
            pose = None if rebase else self.session_pose or json.loads(SAVE_PATH.read_text())
            with self.lock:
                if rebase:
                    recent = list(self.recent_positions)
                    if (len(recent)<12 or time.monotonic()-recent[-1][0]>.2 or
                            recent[-1][0]-recent[0][0]>1.0 or
                            not np.all(np.ptp([p for _,p in recent],axis=0)<=.3)):
                        raise ValueError("请等关节稳定约 1 秒后再试")
                    pose = dict(joint_names=list(ARM),measured_arm_deg=[self.measured[n] for n in ARM],
                                desired_arm_deg=[self.commanded[n] for n in ARM])
                if tuple(pose["joint_names"]) != ARM:
                    raise ValueError("关节顺序不符")
                for i,n in enumerate(ARM):
                    lo,hi = self.limits[n]
                    pad = 5 if i>=3 else 0
                    cmd = self.commanded[n]
                    if not lo+pad <= cmd <= hi-pad:
                        raise ValueError(f"J{i+1} 目标 {cmd:.3f}° 超出允许范围 [{lo+pad:.2f}, {hi-pad:.2f}]°")
                    if not abs(self.desired[n]-cmd)<.01:
                        raise ValueError(f"J{i+1} 仍在调整，请等目标发送完毕")
                    for label,diff in (
                        ("实测与基准姿态",self.measured[n]-pose["measured_arm_deg"][i]),
                        ("已发目标与基准目标",cmd-pose["desired_arm_deg"][i])):
                        if not abs(diff)<=PREVIEW_TOLERANCE:
                            raise ValueError(f"J{i+1} {label}相差 {diff:+.3f}°，允许 ±1°。调平后可重设当前基准")
                self.base = self.commanded.copy()
                self.initial_angles = self.measured.copy()
                self.guard = wrist.ReturnGuard()
                self.return_started = self.return_settle = None
                self.previewed = False
                self.preview_reason = "请重新完成 5 秒预览"
                self.frame_count = 0
                self.frame = None
                self.ctrl = wrist.Wrist()
                self.started = self.last_frame = None
                self.deadline = time.monotonic()+10
                self.camstop = threading.Event()
                mode = "实机" if live else "预览"
                if calibrate:
                    mode = calibrate
                    self.roll = wrist.RollTest(self.measured[wrist.SWEEPS[mode].joint],mode)
                    self.desired.update(self.base)
                trace = FrameLog(mode,self.base,self.measured)
                if rebase:
                    self.session_pose = pose
                    trace.add("session_reference",**pose)
                self.trace = trace
                self.mode = mode
        except Exception as exc:
            self.blocked(("实机" if live else "预览")+"未启动，"+str(exc))
            return
        self.refresh_buttons()
        logging.info("%s started",self.mode)
        self.info.set("已设置本次连接基准，等待顶部相机" if rebase else "等待顶部相机")
        self.save_btn.config(state=tk.DISABLED)
        for scale in self.scales.values():
            scale.config(state=tk.DISABLED)
        def publish(frame):
            t,x,y,m = frame
            trace.add("camera",frame_s=t-trace.start,x_mm=x,y_mm=y,markers=m)
            self.frame = frame

        def capture():
            try:
                wrist.camera(self.camstop,publish,self._show_frame)
            except Exception as exc:
                trace.add("camera_error",error=str(exc))
                self.frame = exc
        self.camera_thread = threading.Thread(target=capture,daemon=True)
        self.camera_thread.start()

    def finish_locked(self, reason, success=False):
        if self.mode:
            self.camstop.set()
            self.previewed = success and self.mode=="预览"
            self.preview_reason = (f"预览通过，已处理 {self.frame_count} 帧，可进入实机确认"
                                   if self.previewed else self.mode+reason+"。请重新预览")
            if self.mode == "回位":
                self.preview_reason = "回位"+reason+"。确认托盘水平后，保存当前实测角度再预览。"
            if self.trace:
                self.trace.close(self.preview_reason)
                self.trace = None
            self.events.put(("info",self.preview_reason))
            self.mode = None
        self.desired.update(self.commanded)
        self.events.put(("reset",dict(self.commanded)))

    def cancel(self):
        if self.connected:
            with self.lock:
                self.finish_locked("已停止，检查托盘角度")

    def advance(self):
        if self.trace and self.trace.error:
            raise RuntimeError("日志写入失败 "+self.trace.error)
        now = time.monotonic()
        frame = self.frame
        if isinstance(frame,Exception):
            detail = str(frame)
            if detail.startswith("相机画面正常"):
                raise ValueError(detail)
            raise ValueError("相机采集失败："+detail+"。请检查顶部相机、USB连接和光线")
        if frame is None:
            if now>self.deadline:
                raise ValueError("相机超时：启动后 10 秒仍未收到有效画面。请检查相机是否被其他程序占用")
            return
        t,x,y,m = frame
        if now-t>.15:
            delay_ms=(now-t)*1000
            heartbeat_age = None if self.camera_heartbeat is None else now-self.camera_heartbeat
            if heartbeat_age is not None and heartbeat_age < .15:
                raise ValueError(f"控制循环处理延迟 {delay_ms:.0f} ms，但实时相机仍在更新。已停止控制以保护机械臂，请关闭其他占用 CPU/电机串口的程序后重新预览")
            raise ValueError(f"相机画面延迟 {delay_ms:.0f} ms，且最近相机帧已超过 150 ms 未更新。已停止控制，请检查相机 USB 连接或占用相机的程序")
        if self.started is None:
            self.started = now
        elapsed = now-self.started
        if t==self.last_frame:
            return
        self.last_frame = t
        sweep = wrist.SWEEPS.get(self.mode)
        axes = (sweep.joint,) if sweep else ARM[3:]
        for n in axes:
            delta = self.measured[n]-self.initial_angles[n]
            if not abs(delta)<=5 or (sweep and sweep.sign*delta < -1):
                raise ValueError("腕部实测偏移超限")
            if self.mode=="实机" and abs(self.measured[n]-self.base[n])>5:
                raise ValueError("腕部超范围")
        reason = self.guard.update(t,x,y,m,calibration=bool(sweep))
        if sweep:
            crossing = self.roll.observe_onset(t,x,y,self.measured[sweep.joint])
            if crossing is not None:
                self.trace.add("roll_onset",joint=sweep.joint,sign=sweep.sign,
                               frame_s=crossing[0]-self.trace.start,onset_deg=crossing[1])
        if reason:
            if self.mode=="预览":
                self.finish_locked("未通过，"+reason)
                return
            if self.return_started is None:
                self.return_started = now
                self.edge_seen = False
                self.trace.add("return_trigger",reason=reason,x_mm=x,y_mm=y,
                               velocity_yx_mm_s=self.guard.velocity.tolist(),
                               j5_delta_deg=self.measured[ARM[4]]-self.initial_angles[ARM[4]],
                               j4_delta_deg=self.measured[ARM[3]]-self.initial_angles[ARM[3]])
            if max(abs(x),abs(y))>=82 and not self.edge_seen:
                self.edge_seen = True
                self.trace.add("near_rim",x_mm=x,y_mm=y)
            if self.edge_seen:
                reason = "球靠近挡框"
            if self.mode=="实机" and elapsed>=5:
                self.finish_locked("到时停止，"+reason+"，请核对实测角度")
                return
            if now-self.return_started>6.5:
                raise ValueError("受控回位超时")
            for n in axes:
                self.desired[n] = self.base[n]
            errors = [self.measured[n]-self.initial_angles[n] for n in axes]
            self.trace.add("controlled_return",frame_s=t-self.trace.start,
                           reason=reason,encoder_error_deg=errors,x_mm=x,y_mm=y)
            self.events.put(("info",reason+"，正在限速回到起始目标"))
            if all(abs(self.commanded[n]-self.base[n])<.001 for n in axes):
                if self.return_settle is None:
                    self.return_settle = now
                if now-self.return_settle>=.5 and sweep:
                    self.finish_locked(reason+"，已回到起始指令，实测偏差 "+
                                       " / ".join(f"{e:+.2f}°" for e in errors)+"，请核对水平")
            return
        if sweep:
            n = sweep.joint
            offset = self.roll.step(t,x,y,m,self.measured[n],self.commanded[n]-self.base[n])
            self.trace.add("calibration",frame_s=t-self.trace.start,phase=self.roll.phase,
                           x_mm=x,y_mm=y,joint=n,sign=sweep.sign,joint_deg=self.measured[n],
                           j4_deg=self.measured[ARM[3]],j5_deg=self.measured[ARM[4]],offset_deg=offset,
                           onset_deg=self.roll.onset)
            if self.roll.phase=="done":
                self.finish_locked(self.roll.result)
                return
            self.desired[n] = self.base[n]+offset
            self.events.put(("info",f"{self.mode}标定 {elapsed:.1f}s  目标偏移 {offset:+.2f}°  球 ({x:.1f}, {y:.1f}) mm"))
            return
        if self.mode=="实机":
            self.ctrl.offset[:] = [self.commanded[n]-self.base[n] for n in ARM[3:]]
        offset = self.ctrl.step(t,x,y,m)
        self.frame_count += 1
        if elapsed>=5:
            self.finish_locked("结束，请核对实测姿态",True)
            return
        remaining = max(0,4.85-elapsed)*2
        offset = np.clip(offset,-remaining,remaining)
        if self.trace:
            self.trace.add("decision",frame_s=t-self.trace.start,elapsed_s=elapsed,
                           x_mm=x,y_mm=y,markers=m,offset_j4_j5_deg=offset.tolist(),
                           phase_j4_j5=list(self.ctrl.phase),velocity_yx_mm_s=self.ctrl.velocity.tolist(),
                           goal_j4_j5_deg=self.ctrl.goal.tolist(),
                           before_return_limit_deg=self.ctrl.offset.tolist())
        self.events.put(("info",f"{self.mode} {elapsed:.1f}s  球 ({x:.1f}, {y:.1f}) mm  J4 {self.ctrl.phase[0]} {offset[0]:+.2f}°  J5 {self.ctrl.phase[1]} {offset[1]:+.2f}°"))
        if self.mode=="实机":
            for n,d in zip(ARM[3:],offset):
                self.desired[n] = self.base[n]+float(d)

    def connect(self, attach=False):
        if self.connected:
            return
        msg = "沿用电机当前目标，不切换扭矩。" if attach else "标准连接将暂时释放扭矩，请先可靠支撑从臂。"
        if not messagebox.askyesno("连接确认", msg+"\n球已取下、工作区已清空、手在急停处吗？"):
            return
        self.attach_btn.config(state=tk.DISABLED)
        self.connect_btn.config(state=tk.DISABLED)
        self.connection_var.set("正在连接 COM24…")
        threading.Thread(target=self._connect_worker,args=(attach,), daemon=True).start()

    def _connect_worker(self,attach=False):
        robot = None
        try:
            robot = SOFollower(SOFollowerRobotConfig(
                port="COM24", id="my_awesome_follower_arm", use_degrees=True, cameras={}
            ))
            if attach:
                robot.bus.connect()
                if not robot.is_calibrated:
                    raise ValueError("电机校准不匹配")
                for key,expected in (("Status",0),("Torque_Enable",1),("Operating_Mode",0)):
                    result = robot.bus.sync_read(key,normalize=False,num_retry=2)
                    if any(result[n]!=expected for n in ARM):
                        raise ValueError(f"{key} 异常 {result}")
            else:
                robot.connect()
            positions = robot.bus.sync_read("Present_Position", num_retry=2)
            values = {name: float(positions[name]) for name in ARM}
            limits = {}
            resolution = 4095.0
            for name in ARM:
                cal = robot.calibration[name]
                half = (cal.range_max - cal.range_min) * 180.0 / resolution
                limits[name] = (-half + LIMIT_MARGIN_DEG, half - LIMIT_MARGIN_DEG)
            measured = values.copy()
            if attach:
                pose = json.loads(SAVE_PATH.read_text())
                goals = robot.bus.sync_read("Goal_Position",num_retry=2)
                if tuple(pose["joint_names"]) != ARM:
                    raise ValueError("关节顺序不符")
                for i,n in enumerate(ARM):
                    lo,hi = limits[n]
                    if not (lo <= goals[n] <= hi and
                            abs(measured[n]-pose["measured_arm_deg"][i])<.5 and
                            abs(goals[n]-pose["desired_arm_deg"][i])<.1):
                        raise ValueError(f"{n} 与已保存姿态不符，未接管")
                    values[n] = float(goals[n])
            else:
                robot.send_action({f"{name}.pos": values[name] for name in ARM})
            self.robot = robot
            with self.lock:
                self.desired.update(values)
                self.commanded.update(values)
                self.measured.update(measured)
                self.limits.update(limits)
            self.connected = True
            self.stop_event.clear()
            self.worker = threading.Thread(target=self._control_loop, daemon=True)
            self.worker.start()
            self.events.put(("connected", values, limits))
        except Exception as exc:
            if attach and robot and robot.bus.is_connected and not self.connected:
                robot.bus.disconnect(disable_torque=False)
            self.events.put(("error", f"连接失败：{exc}"))

    def _control_loop(self):
        assert self.robot is not None
        dt = 1.0 / CONTROL_HZ
        tick = time.perf_counter()
        cycle = 0
        try:
            while not self.stop_event.is_set():
                status = self.robot.bus.sync_read("Status", num_retry=2)
                if any(status[n] for n in ARM):
                    if self.trace:
                        self.trace.add("alarm",status=status)
                    raise RuntimeError(f"电机报警 {status}")
                with self.lock:
                    automatic = self.mode=="实机"
                    if self.mode=="回位":
                        self.check_return()
                    elif self.mode:
                        try:
                            self.advance()
                        except Exception as exc:
                            self.finish_locked("停止："+str(exc))
                    desired = dict(self.desired)
                    commanded = dict(self.commanded)
                    trace = self.trace
                    frame_s = self.last_frame-trace.start if trace and self.last_frame is not None else None
                    max_step = (1 if self.mode=="回位" or self.mode in wrist.SWEEPS else 2 if automatic else SLEW_DEG_S) * dt
                for name in EDITABLE:
                    commanded[name] += float(np.clip(desired[name] - commanded[name], -max_step, max_step))
                # J1 remains at its connection-time target; the gripper is deliberately omitted.
                changed = {f"{n}.pos": commanded[n] for n in EDITABLE if commanded[n]!=self.commanded[n]}
                sent = {}
                if changed:
                    if trace:
                        trace.add("send_attempt",frame_s=frame_s,targets_deg=changed)
                    sent = self.robot.send_action(changed)
                    if trace:
                        trace.add("send_returned",frame_s=frame_s,targets_deg=sent)
                positions = self.robot.bus.sync_read("Present_Position", num_retry=2)
                measured = {name: float(positions[name]) for name in ARM}
                if trace:
                    trace.add("control",frame_s=frame_s,desired_deg=desired,command_deg=commanded,
                              sent_deg=sent,measured_deg=measured,status=status)
                with self.lock:
                    self.commanded.update(commanded)
                    self.measured.update(measured)
                    self.recent_positions.append((time.monotonic(),[measured[n] for n in ARM]))
                self.events.put(("sample", desired, measured, status))
                cycle += 1
                # Budget serial IO inside the 50 ms period, not before it.
                # Skip missed periods instead of issuing a catch-up burst.
                tick += dt
                now = time.perf_counter()
                if tick <= now:
                    tick += (int((now-tick)/dt)+1)*dt
                self.stop_event.wait(max(0.0, tick-now))
        except Exception as exc:
            with self.lock:
                if self.trace:
                    self.finish_locked("异常停止 "+str(exc))
            self.events.put(("fatal", str(exc)))

    def scale_changed(self, name: str, value: str):
        if not self.connected or self.mode or abs(float(value)-self.desired[name])<.051:
            return
        self.previewed = False
        self.preview_reason = "滑条目标已改变，请重新预览"
        self.blocked(self.preview_reason)
        lo, hi = self.limits[name]
        val = float(np.clip(float(value), lo, hi))
        with self.lock:
            self.desired[name] = val
        self.target_vars[name].set(f"{val:.1f}°")

    def nudge(self, name: str, delta: float):
        if not self.connected or self.mode:
            return
        self.previewed = False
        self.preview_reason = "已手动调整，请重新预览"
        self.blocked(self.preview_reason)
        with self.lock:
            lo, hi = self.limits[name]
            val = float(np.clip(self.desired[name] + delta, lo, hi))
            self.desired[name] = val
        self.scales[name].set(val)

    def save(self) -> Path:
        if self.mode:
            raise RuntimeError("请先停止双腕模式")
        self.previewed = False
        self.preview_reason = "已重新保存参考姿态，请重新预览"
        self.blocked(self.preview_reason)
        with self.lock:
            measured = [self.measured[name] for name in ARM]
            desired = [self.desired[name] for name in ARM]
        data = {
            "description": "SO-101 pose saved from the manual J2-J5 tuner",
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "joint_names": list(ARM),
            "measured_arm_deg": measured,
            "desired_arm_deg": desired,
            "j1_locked": True,
            "gripper_commanded": False,
        }
        SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
        SAVE_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.session_pose = None
        self.connection_var.set(f"已保存实测角度：{SAVE_PATH}")
        return SAVE_PATH

    def save_hold_exit(self):
        if self.mode:
            self.info.set("请先停止双腕模式")
            return
        if not messagebox.askyesno("保持扭矩退出", "退出后从臂仍保持扭矩。禁止用手强行移动。\n确认保存并保持吗？"):
            return
        self.save()
        self.shutdown(disable_torque=False)

    def release_exit(self):
        if not messagebox.askyesno("释放扭矩", "机械臂可能下垂。你已经扶住机械臂和托盘了吗？"):
            return
        self.shutdown(disable_torque=True)

    def shutdown(self, disable_torque: bool):
        self.view_stop.set()
        if self.mode:
            self.camstop.set()
        self.stop_event.set()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=1.0)
        if self.trace:
            self.trace.close("窗口退出")
            self.trace.thread.join(timeout=1)
            self.trace = None
        try:
            if self.robot is not None and self.robot.is_connected:
                self.robot.bus.disconnect(disable_torque=disable_torque)
        finally:
            self.connected = False
            self.root.destroy()

    def on_window_close(self):
        if not self.connected:
            self.root.destroy()
            return
        messagebox.showwarning("请选择退出方式", "请使用“保存并保持扭矩退出”或“释放扭矩并退出”按钮。")

    def poll_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "info":
                    self.info.set(event[1])
                elif kind == "reset":
                    logging.info(self.preview_reason)
                    self.save_btn.config(state=tk.NORMAL)
                    for n in EDITABLE:
                        self.scales[n].config(state=tk.NORMAL, command="")
                        self.scales[n].set(event[1][n])
                        self.scales[n].config(command=lambda v,name=n:self.scale_changed(name,v))
                elif kind == "connected":
                    values, limits = event[1], event[2]
                    self.connection_var.set("已连接：J1锁定，J2–J5可调，夹爪不控制")
                    for name in EDITABLE:
                        lo, hi = limits[name]
                        self.scales[name].config(from_=lo, to=hi, state=tk.NORMAL, command="")
                        self.scales[name].set(values[name])
                        self.scales[name].config(command=lambda v,n=name:self.scale_changed(n,v))
                    self.save_btn.config(state=tk.NORMAL)
                    self.hold_exit_btn.config(state=tk.NORMAL)
                    self.release_btn.config(state=tk.NORMAL)
                elif kind == "sample":
                    desired, measured, status = event[1], event[2], event[3]
                    for name in EDITABLE:
                        self.target_vars[name].set(f"{desired[name]:.1f}°")
                        self.measured_vars[name].set(f"{measured[name]:.1f}°")
                        code = int(status.get(name, 0))
                        self.status_vars[name].set(str(code))
                elif kind in ("error", "fatal"):
                    self.connection_var.set(event[1])
                    messagebox.showerror("SO-101 错误", event[1]+("。控制停止，扭矩状态未确认，请安全支撑从臂。" if kind=="fatal" else ""))
                    if kind == "fatal" and self.connected:
                        self.shutdown(disable_torque=False)
                        return
                    else:
                        self.connect_btn.config(state=tk.NORMAL)
                        self.attach_btn.config(state=tk.NORMAL)
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.refresh_buttons()
            self.root.after(50, self.poll_events)


def main() -> None:
    log_dir = ROOT / "logs" / "real"
    log_dir.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=log_dir/"joint_tuner.log",encoding="utf-8",
                        format="%(asctime)s %(message)s",level=logging.INFO,force=True)
    root = tk.Tk()
    JointTuner(root)
    root.mainloop()


if __name__ == "__main__":
    main()
