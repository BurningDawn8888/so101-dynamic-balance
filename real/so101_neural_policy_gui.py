"""Explicit-button neural policy runner. Importing this module never opens hardware."""
import hashlib
import logging
import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
import numpy as np
import torch
from so101_dynamic_shadow_inference import Shadow, actor_from_checkpoint
import so101_wrist_control as wrist
from so101_camera_diagnostics import CameraDiagnostics

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT/'logs/real/so101_neural'
ARM = ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll')
WRISTS = ARM[3:]
CHECKPOINT = ROOT/'logs/rsl_rl/so101_real_response_settling_v3/2026-12-16_13-41-46_braking_precise_center/model_500.pt'
HASH = '3602ab1f02e703bd614d100cdab6c22b71363afeeb156da1c77d126233565616'
POLICY_VERSION = 'V3'
SHADOW_SECONDS = 5.
LIVE_SECONDS = 30.
POST_OBSERVE_SECONDS = 15.
EDITABLE = ARM[1:]
GOAL_WINDOWS = dict(zip(ARM,(1.,2.,2.,5.,5.)))

def baseline_issues(q, goals, measured, desired, measured_windows=None):
    issues=[]
    for i,n in enumerate(ARM,1):
        width=1. if measured_windows is None else measured_windows[n]
        if not np.isfinite(q[n]) or abs(q[n]-measured[n])>width:
            issues.append(f'J{i} 实测 {q[n]:.2f}°，参考 {measured[n]:.2f}°，差 {q[n]-measured[n]:+.2f}°（工作范围 ±{width:g}°）')
        if not np.isfinite(goals[n]) or abs(goals[n]-desired[n])>GOAL_WINDOWS[n]:
            issues.append(f'J{i} 当前目标 {goals[n]:.2f}°，保存目标 {desired[n]:.2f}°')
    return issues

def readiness_issues(q,goals,measured,desired):
    """Use existing runtime envelopes, not a tighter wrist start-only gate.

    References and total wrist excursion stay frozen. Camera validity, alarms,
    calibration limits and user confirmation remain separate requirements.
    """
    return baseline_issues(q,goals,measured,desired,
        {n:5. if n in WRISTS else 1. for n in ARM})

def targets(base, offsets, previous, dt):
    """Only wrist goals; a delayed cycle never permits a catch-up jump."""
    step = 2 * min(max(dt, 0), .05)
    wanted = {n:base[n]+float(np.clip(d,-5,5)) for n,d in zip(WRISTS,offsets)}
    return {n:previous[n]+float(np.clip(wanted[n]-previous[n],-step,step)) for n in WRISTS}

from so101_unified_view import UnifiedView

class App(UnifiedView):
    def __init__(self, root, ui_preview=False):
        self.root=root; self.requests=queue.Queue(); self.events=queue.Queue()
        self.stop=threading.Event(); self.connected=False; self.running=False; self.passed=False
        self.manual_armed=False; self.manual_rows={}; self.latest_goals={};self.latest_q={}
        self.slider_dragging=False;self.active_command='';self.completed_trials=0;self.last_log=None
        self._closing=False;self.ui_preview=ui_preview
        self.arm_names=ARM;self.editable=EDITABLE;self.goal_windows=GOAL_WINDOWS
        self.readiness_check=readiness_issues
        self.build_ui(root)
        if POLICY_VERSION=='V12':root.title('SO-101 动态平衡 · V12 等待策略 · 30秒 + 15秒只读')
        root.protocol('WM_DELETE_WINDOW',self.close)
        if not ui_preview:threading.Thread(target=self.worker,daemon=True).start()
        else:root.title('界面预览 · 未连接硬件');self.info.set('界面预览模式；所有设备请求已禁用。')
        root.after(100,self.poll)
    def request(self, what):
        if self.running or self.ui_preview:return
        if what=='attach' and self.connected:return
        if what=='live' and not self.passed:
            self.info.set('还不能启动：请先完成本次只读检查。');return
        if what in ('attach','detach','shadow','recover','check_manual') or isinstance(what,tuple):
            self.passed=False
        if what in ('attach','detach','shadow','live'):
            self.manual_armed=False;self.manual_confirm.set(False);self.live_confirm.set(False)
        self.stop.clear();self.running=True;self.active_command=what
        self.requests.put(what);self.refresh_ui()
    def manual_request(self,kind,n,value):
        if not self.manual_armed or not self.connected or self.running:return
        self.request((kind,n,float(value)))
    def telemetry(self,bus):
        q=bus.sync_read('Present_Position',num_retry=2);g=bus.sync_read('Goal_Position',num_retry=2)
        self.events.put(dict(telemetry=True,q=q,goals=g));return q,g
    def live(self):
        if self.running or not self.connected:return
        if not self.passed:
            self.info.set('还不能启动：请先完成“只读检查5秒”。');return
        if not self.live_confirm.get():
            self.info.set('启动前请勾选：球已放好、区域清空、手在急停处。');return
        self.request('live')
    def recover(self):
        if self.running or not self.connected:return
        if not self.manual_armed or not self.manual_confirm.get():
            self.info.set('恢复目标会移动 J4/J5。请先取下球，再勾选下方“启用手工调整”。');return
        self.request('recover')
    def stop_action(self):
        self.stop.set();self.passed=False;self.manual_armed=False
        self.live_confirm.set(False);self.manual_confirm.set(False)
        self.info.set('已请求停止；保持最后目标，不自动回位。下次测试需重新只读检查。')
        self.refresh_ui()
    def close(self):
        self.stop_action();self._closing=True
        self.info.set('正在停止并断开通信；保持扭矩，不自动回位。')
        if not self.connected and not self.running:self.root.destroy()
    def poll(self):
        while not self.events.empty():
            event=self.events.get()
            if isinstance(event,dict):
                if event.get('telemetry'):
                    self.latest_goals=event['goals'];self.latest_q=event['q']
                elif event.get('run_finished'):
                    self.last_log=event['path']
                    if event['mode']=='live' and event['complete']:self.completed_trials+=1
            else:
                self.info.set(str(event).replace('shadow','只读检查').replace('live','实机测试'))
        self.refresh_ui();self.render_frame()
        if self.ui_preview:self.connect_button.configure(state='disabled')
        if self._closing and not self.running:
            if self.connected:self.request('detach')
            else:self.root.destroy();return
        self.root.after(100,self.poll)
    def worker(self):
        bus=None
        while True:
            try:command=self.requests.get(timeout=.3)
            except queue.Empty:
                if bus and self.connected:
                    try:self.telemetry(bus)
                    except Exception as exc:self.events.put(f'只读刷新失败：{exc}')
                continue
            try:
                if command=='attach':
                    if bus is not None: raise ValueError('已连接')
                    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
                    from lerobot.robots.so_follower.so_follower import SOFollower
                    robot=SOFollower(SOFollowerRobotConfig(port='COM24',id='my_awesome_follower_arm',use_degrees=True,cameras={}))
                    bus=robot.bus; bus.connect()
                    if not robot.is_calibrated: raise ValueError('校准不匹配')
                    for reg,value in [('Status',0),('Torque_Enable',1),('Operating_Mode',0)]:
                        data=bus.sync_read(reg,normalize=False,num_retry=2)
                        if any(data[n]!=value for n in ARM): raise ValueError(f'{reg} 异常')
                    q=bus.sync_read('Present_Position',num_retry=2); goals=bus.sync_read('Goal_Position',num_retry=2)
                    mapping=json.loads((ROOT/'docs/so101_ab/local_mapping_20261216.json').read_text())
                    self.limits={}
                    for n in ARM:
                        cal=robot.calibration[n]; half=(cal.range_max-cal.range_min)*180/4095
                        self.limits[n]=(-half+3,half-3)
                        pad=5 if n in WRISTS else 0
                        if not np.isfinite([q[n],goals[n]]).all(): raise ValueError('非有限关节读数')
                        lo,hi=self.limits[n]
                        if not lo+pad<=goals[n]<=hi-pad: raise ValueError(f'{n} 限位余量不足')
                    saved=json.loads((ROOT/'logs/calib/so101_manual_level_reference.json').read_text())
                    if tuple(saved['joint_names'])!=ARM: raise ValueError('保存关节顺序不符')
                    self.base=dict(zip(ARM,saved['desired_arm_deg']))
                    self.measured=dict(zip(ARM,saved['measured_arm_deg']))
                    if any(abs(self.measured[n]-mapping['real_reference_deg'][n])>1e-6 for n in ARM):
                        raise ValueError('保存的实测基准与训练映射不一致，禁止使用该基准')
                    self.connected=True; self.passed=False;self.manual_armed=False
                    self.telemetry(bus)
                    issues=readiness_issues(q,goals,self.measured,self.base)
                    self.events.put('已只读接管，未发送动作。'+ ('；'.join(issues)+'。请查看下方关节工作范围；仍可进行只读检查。' if issues else '关节工作范围通过；放好球后点击只读检查。'))
                elif command=='detach':
                    if bus: bus.disconnect(disable_torque=False)
                    bus=None; self.connected=False; self.passed=False;self.manual_armed=False
                    self.events.put('已断开通信，保留扭矩和最后目标。')
                else:
                    if not bus or not self.connected: raise ValueError('请先接管连接')
                    if isinstance(command,tuple):
                        if not self.manual_armed:raise ValueError('手工调整未启用')
                        self.passed=False;self.manual_move(bus,*command);continue
                    if command=='check_manual':
                        self.passed=False;q,goals=self.telemetry(bus)
                        issues=readiness_issues(q,goals,self.measured,self.base)
                        LOG_DIR.mkdir(parents=True,exist_ok=True)
                        path=LOG_DIR/f'manual_check_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
                        path.write_text(json.dumps(dict(measured_deg=q,goal_deg=goals,frozen_measured_reference=self.measured,frozen_goal_reference=self.base,issues=issues),ensure_ascii=False,indent=2),encoding='utf-8')
                        self.events.put('；'.join(issues) if issues else '工作范围检查通过，记录已保存；无需精确复原角度。请放球并做只读检查。');continue
                    if command=='recover':
                        self.passed=False; self.return_baseline(bus); continue
                    if command=='live' and not self.passed: raise ValueError('shadow 未通过')
                    q=bus.sync_read('Present_Position',num_retry=2); goals=bus.sync_read('Goal_Position',num_retry=2)
                    issues=readiness_issues(q,goals,self.measured,self.base)
                    if issues and command=='live':
                        self.passed=False
                        self.events.put('未启动，仍保持只读连接：'+'；'.join(issues)+'。请查看关节表；只有超出工作范围的关节需要调整。')
                        continue
                    self.passed=False; self.run(bus,command)
            except Exception as exc:
                logging.exception('Neural interface operation failed: %s', command)
                cause=exc
                details=[]
                while cause is not None:
                    details.append(str(cause));cause=cause.__cause__
                detail=' '.join(details)
                if command=='attach' and ('PermissionError' in detail or '拒绝访问' in detail):
                    message='无法打开 COM24：Windows 拒绝访问串口，可能是启动权限受限或被其他程序占用。这不是角度问题；关闭其他串口程序后，用正常权限启动本界面再连接。'
                else:message=f'停止：{exc}'
                self.passed=False; self.events.put(message+'；未释放扭矩。')
                if bus and bus.is_connected:
                    try: bus.disconnect(disable_torque=False)
                    except Exception: logging.exception('Communication close failed')
                bus=None
                self.connected=False;self.manual_armed=False
            finally: self.running=False
    def manual_move(self,bus,kind,n,value):
        if n not in EDITABLE or kind not in ('jog','manual') or not np.isfinite(value):raise ValueError('无效手工目标')
        q,goals=self.telemetry(bus);previous=goals[n]
        target=previous+value if kind=='jog' else value
        lo=max(self.limits[n][0],self.base[n]-GOAL_WINDOWS[n]);hi=min(self.limits[n][1],self.base[n]+GOAL_WINDOWS[n])
        if not lo<=target<=hi:
            self.events.put(f'J{ARM.index(n)+1} 目标 {target:.2f}° 超出本次微调范围 {lo:.2f}～{hi:.2f}°，未移动。');return
        if not np.isfinite(previous) or not lo<=previous<=hi:raise ValueError('当前目标超出手工调整范围')
        LOG_DIR.mkdir(parents=True,exist_ok=True)
        path=LOG_DIR/f'manual_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl'
        start=time.monotonic();last=start
        with path.open('x',encoding='utf-8',buffering=1) as log:
            def record(**row):log.write(json.dumps(row,ensure_ascii=False)+'\n')
            record(event='start',joint=n,target_deg=target,initial_goals=goals,initial_measured=q)
            try:
                while not self.stop.is_set() and abs(target-previous)>1e-6:
                    if time.monotonic()-start>12:raise ValueError('手工调整超时')
                    status=bus.sync_read('Status',num_retry=2);q,_=self.telemetry(bus)
                    if any(status.values()):raise ValueError(f'电机报警 {status}')
                    if not np.isfinite([q[k] for k in ARM]).all():raise ValueError('非有限读数')
                    if any(abs(q[k]-self.measured[k])>(5 if k in WRISTS else (1 if k==ARM[0] else 2)) for k in ARM):raise ValueError('实测超出本次微调范围，停止')
                    now=time.monotonic();step=min(max(now-last,0),.05)
                    sent=previous+float(np.clip(target-previous,-step,step))
                    if self.stop.is_set():break
                    bus.sync_write('Goal_Position',{n:sent});last=time.monotonic();previous=sent
                    record(event='step',t_s=last-start,sent_deg={n:sent},measured_deg=q)
                    self.stop.wait(.05)
                q,g=self.telemetry(bus);record(event='end',stopped=self.stop.is_set(),measured_deg=q,goal_deg=g)
                self.events.put('手工调整已停止，保持最后目标。' if self.stop.is_set() else '手工目标已发送；请看实测偏差，调整后点击检查并保存调整记录。')
            except Exception as exc:record(event='fault',reason=str(exc));raise
    def return_baseline(self,bus):
        """Explicit-button recovery to saved goals; no automatic baseline rewrite."""
        q=bus.sync_read('Present_Position',num_retry=2)
        previous=bus.sync_read('Goal_Position',num_retry=2)
        def check(q):
            if not np.isfinite([q[n] for n in ARM]).all(): raise ValueError('回位读数非有限')
            if any(abs(q[n]-self.measured[n])>1 for n in ARM[:3]): raise ValueError('J1–J3 偏离基准，未继续回位')
            if any(abs(q[n]-self.measured[n])>5 for n in WRISTS): raise ValueError('腕部超出原有 ±5°范围，未继续回位')
            if any(bus.sync_read('Status',num_retry=2).values()): raise ValueError('回位时电机报警')
        check(q)
        if not np.isfinite([previous[n] for n in ARM]).all(): raise ValueError('回位目标非有限')
        if any(abs(previous[n]-self.base[n])>1 for n in ARM[:3]): raise ValueError('J1–J3 目标与保存基准不同')
        if any(abs(previous[n]-self.base[n])>5 for n in WRISTS): raise ValueError('回位目标距离超过 5°')
        if any(not self.limits[n][0]<=v<=self.limits[n][1] for n in WRISTS for v in (self.base[n],previous[n])):
            raise ValueError('回位目标超出校准范围')
        LOG_DIR.mkdir(parents=True,exist_ok=True)
        path=LOG_DIR/f'recover_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl'
        start=time.monotonic();last=start
        with path.open('x',encoding='utf-8',buffering=1) as log:
            def record(**row): log.write(json.dumps(row,ensure_ascii=False)+'\n')
            record(event='start',mode='recover',saved_goal_deg=self.base,initial_goal_deg=previous,initial_measured_deg=q)
            try:
                while not self.stop.is_set() and any(abs(previous[n]-self.base[n])>1e-6 for n in WRISTS):
                    if time.monotonic()-start>10: raise ValueError('回位超时，保持最后目标')
                    q=bus.sync_read('Present_Position',num_retry=2);check(q)
                    now=time.monotonic();step=min(max(now-last,0),.05)
                    sent={n:previous[n]+float(np.clip(self.base[n]-previous[n],-step,step)) for n in WRISTS}
                    if self.stop.is_set(): break
                    bus.sync_write('Goal_Position',sent);last=time.monotonic();previous.update(sent)
                    record(event='return_step',t_s=last-start,targets_deg=sent,measured_deg=q)
                    self.events.put('正在缓慢回到保存目标，可点击停止。')
                    self.stop.wait(.05)
                if not self.stop.is_set(): self.stop.wait(1.)
                q=bus.sync_read('Present_Position',num_retry=2);goals=bus.sync_read('Goal_Position',num_retry=2);check(q)
                issues=readiness_issues(q,goals,self.measured,self.base)
                record(event='end',stopped=self.stop.is_set(),measured_deg=q,goal_deg=goals,issues=issues)
                if self.stop.is_set(): self.events.put('回位已停止，保持最后目标。')
                elif issues: self.events.put('已恢复保存目标，但实测仍未达标：'+'；'.join(issues)+'。未启动测试；需检查手工调姿，不能直接重设基准。')
                else: self.events.put('回位检查通过，保持扭矩。请放球，再运行 shadow。')
            except Exception as exc:
                record(event='fault',reason=str(exc),last_goal_deg=previous);raise
    def run(self,bus,mode):
        if mode not in ('shadow','live'): raise ValueError('未知运行模式')
        duration=LIVE_SECONDS if mode=='live' else SHADOW_SECONDS
        if getattr(self,'camera_thread',None) and self.camera_thread.is_alive():
            raise ValueError('上次相机尚未释放，禁止重复启动')
        torch.set_num_threads(1)
        if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()!=HASH: raise ValueError('模型哈希不匹配')
        mapping=json.loads((ROOT/'docs/so101_ab/local_mapping_20261216.json').read_text())
        if any(mapping['increment_sign'][n]!=1 for n in WRISTS): raise ValueError('当前入口仅支持已验证的正方向映射')
        for rel,h in mapping['source_hashes'].items():
            if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=h: raise ValueError('映射来源已改变')
        if POLICY_VERSION=='V12':
            from so101_v12_inference import V12Shadow
            engine=V12Shadow(CHECKPOINT,mapping)
        else:engine=Shadow(actor_from_checkpoint(CHECKPOINT),mapping)
        q=bus.sync_read('Present_Position',num_retry=2); goals=bus.sync_read('Goal_Position',num_retry=2)
        if not np.isfinite([q[n] for n in ARM]+[goals[n] for n in ARM]).all(): raise ValueError('非有限关节读数')
        issues=readiness_issues(q,goals,self.measured,self.base)
        if issues and mode=='live':raise ValueError('；'.join(issues))
        engine.offset=np.deg2rad([goals[n]-self.base[n] for n in WRISTS])
        if POLICY_VERSION=='V12':engine.initialize_command(engine.offset)
        frames=queue.Queue(); camera_stop=threading.Event()
        camera_diagnostics=CameraDiagnostics()
        def capture():
            try:
                options=dict(diagnostics=camera_diagnostics.queue.put)
                if hasattr(self,'frame_queue'):options['raw_display']=self.capture_frame
                wrist.camera(camera_stop,frames.put,**options)
            except Exception as exc: frames.put(exc)
        camera_thread=threading.Thread(target=capture,daemon=True)
        self.camera_thread=camera_thread
        folder=LOG_DIR; folder.mkdir(parents=True,exist_ok=True)
        path=folder/f'{mode}_{datetime.now():%Y%m%d_%H%M%S}.jsonl'
        start=time.monotonic(); tick=start; begun=None; count=0; previous=dict(goals); last_frame=None; last_write=start; progress_second=-1
        try:
            camera_thread.start()
            with path.open('x',encoding='utf-8',buffering=1) as log:
                def record(**row): log.write(json.dumps(row,ensure_ascii=False)+'\n')
                record(event='start',mode=mode,checkpoint=str(CHECKPOINT),checkpoint_sha256=HASH,policy_version=POLICY_VERSION,duration_s=duration,base_goal_deg=self.base,measured_reference_deg=self.measured,initial_goal_deg=dict(goals),initial_measured_deg=dict(q))
                def camera_timeout(context):
                    camera_diagnostics.drain(record,start)
                    details,text=camera_diagnostics.describe(last_frame)
                    record(event='camera_timeout',context=context,t_s=time.monotonic()-start,**details)
                    return ValueError(context+'：有效帧超过 150 ms，已停止输出。'+text)
                while not self.stop.is_set():
                    camera_diagnostics.drain(record,start)
                    now=time.monotonic()
                    if begun is None and now-start>10: raise ValueError('10 秒内未获得有效推理观测')
                    if begun is not None and now-begun>=duration: break
                    if begun is not None and int(now-begun)!=progress_second:
                        progress_second=int(now-begun)
                        self.events.put(f'{mode} 运行中：{now-begun:.0f}/{duration:.0f} 秒；可随时点击停止，保持最后目标。')
                    while not frames.empty():
                        f=frames.get()
                        if isinstance(f,Exception): raise f
                        ft,x,y,m=f; last_frame=ft
                        engine.feed(dict(event='camera',t_s=time.monotonic()-start,frame_s=ft-start,x_mm=x,y_mm=y,markers=m))
                    if last_frame is None:
                        if now-start>10: raise ValueError('10 秒内没有有效相机帧')
                        time.sleep(.02); continue
                    if now-last_frame>.15: raise camera_timeout('控制前检查')
                    status=bus.sync_read('Status',num_retry=2); q=bus.sync_read('Present_Position',num_retry=2)
                    if not np.isfinite([q[n] for n in ARM]).all(): raise ValueError('非有限编码器读数')
                    if any(status.values()): raise ValueError(f'电机报警 {status}')
                    if mode=='live' and any(not np.isfinite(q[n]) or abs(q[n]-self.measured[n])>1 for n in ARM[:3]):
                        raise ValueError('J1–J3 偏离保持姿态，停止输出')
                    if mode=='live' and any(abs(q[n]-self.measured[n])>5 for n in WRISTS): raise ValueError('腕部实测偏移超过 5°')
                    now=time.monotonic()
                    if now-last_frame>.15: raise camera_timeout('读取关节后检查')
                    if mode=='live' or begun is None: engine.offset=np.deg2rad([previous[n]-self.base[n] for n in WRISTS])
                    result=engine.feed(dict(event='control',t_s=now-start,measured_deg=q,status=status,sent_deg={},command_deg=previous))
                    if result and result['event']=='shadow':
                        if begun is None: begun=now
                        sent={}
                        if mode=='live' and not self.stop.is_set():
                            desired=targets(self.base,result['hypothetical_offset_deg'],previous,time.monotonic()-last_write)
                            sent={n:desired[n] for n in WRISTS}
                            record(event='send_attempt',t_s=now-start,targets_deg=sent)
                            if self.stop.is_set(): break
                            if time.monotonic()-begun>=duration: break
                            if time.monotonic()-last_frame>.15: raise camera_timeout('发送动作前检查')
                            if any(not self.limits[n][0]<=v<=self.limits[n][1] for n,v in sent.items()): raise ValueError('目标超出校准限位')
                            bus.sync_write('Goal_Position',sent)
                            last_write=time.monotonic()
                            previous.update(sent)
                        result['sent_to_motor']=bool(sent)
                        record(event='inference',mode=mode,result=result,sent_deg=sent,measured_deg=q)
                        self.events.put(dict(telemetry=True,q=q,goals=dict(previous)))
                        count+=1
                    elif result is not None and begun is not None: raise ValueError('推理观测无效，停止输出')
                    tick+=.05
                    if tick<time.monotonic():
                        record(event='overrun',seconds=time.monotonic()-tick); tick=time.monotonic()+.05
                    self.stop.wait(max(0,tick-time.monotonic()))
                elapsed=0 if begun is None else time.monotonic()-begun
                control_complete=not self.stop.is_set() and elapsed>=duration
                record(event='control_end',samples=count,stopped=self.stop.is_set(),elapsed_control_s=elapsed,last_goal_deg=previous)
                if mode=='live' and control_complete:
                    self.active_command='post_observe'
                    self.observe_tail(bus,frames,camera_diagnostics,record,start,previous)
                self.events.put(dict(run_finished=True,mode=mode,path=str(path),complete=control_complete))
                record(event='end',samples=count,stopped=self.stop.is_set(),duration_s=duration,elapsed_control_s=elapsed,control_complete=control_complete)
            final_issues=readiness_issues(q,previous,self.measured,self.base)
            self.passed=mode=='shadow' and count>=60 and not self.stop.is_set() and not final_issues
            if mode=='shadow' and final_issues:
                self.events.put('只读观测已完成；实机尚不能启动：'+'；'.join(final_issues)+f'。日志：{path}')
            elif mode=='shadow' and self.passed:
                self.events.put(f'识别、推理和工作范围检查通过；球无需静止。日志：{path}')
            else:self.events.put(f'{mode} 结束：{count} 次推理；保持最后目标。日志：{path}')
        except Exception as exc:
            with path.open('a',encoding='utf-8') as fault_log:
                fault_log.write(json.dumps(dict(event='fault',reason=str(exc),t_s=time.monotonic()-start,last_goal_deg=previous),ensure_ascii=False)+'\n')
            raise
        finally:
            camera_stop.set(); camera_thread.join(timeout=3)
            with path.open('a',encoding='utf-8') as diagnostic_log:
                camera_diagnostics.drain(lambda **row: diagnostic_log.write(json.dumps(row,ensure_ascii=False)+'\n'),start)
            if camera_thread.is_alive():
                self.passed=False
                self.events.put('相机仍在释放，禁止再次启动；当前目标保持不变。')

    def observe_tail(self,bus,frames,diagnostics,record,origin,held_goals):
        """Observe only: never invoke inference, sync_write, recovery or torque changes."""
        start=time.monotonic();last=None;second=-1
        record(event='post_observe_start',t_s=start-origin,duration_s=POST_OBSERVE_SECONDS,held_goal_deg=held_goals)
        while not self.stop.is_set() and time.monotonic()-start<POST_OBSERVE_SECONDS:
            diagnostics.drain(record,origin)
            now=time.monotonic()
            if int(now-start)!=second:
                second=int(now-start)
                self.events.put(f'30秒控制已结束；只读记录 {second}/{POST_OBSERVE_SECONDS:g} 秒，不再发送动作，保持最后目标。')
            while not frames.empty():
                frame=frames.get()
                if isinstance(frame,Exception):
                    record(event='post_camera_error',t_s=now-origin,reason=str(frame));last=None
                else:last=frame
            try:
                status=bus.sync_read('Status',num_retry=2)
                q=bus.sync_read('Present_Position',num_retry=2)
            except Exception as exc:
                record(event='post_observe_fault',t_s=time.monotonic()-origin,reason=str(exc));break
            stamp=time.monotonic();age=None if last is None else stamp-last[0]
            valid=age is not None and 0<=age<=.15
            record(event='post_observation',t_s=stamp-origin,tail_s=stamp-start,
                   valid_ball=valid,camera_age_s=age,
                   camera_frame_s=None if last is None else last[0]-origin,
                   camera_xy_mm=None if not valid else list(last[1:3]),
                   markers=None if last is None else last[3],measured_deg=q,status=status,
                   held_goal_deg=held_goals,sent_deg={})
            self.events.put(dict(telemetry=True,q=q,goals=dict(held_goals)))
            if any(status.values()):
                record(event='post_observe_fault',t_s=stamp-origin,reason=f'电机报警 {status}');break
            self.stop.wait(.05)
        record(event='post_observe_end',t_s=time.monotonic()-origin,elapsed_s=time.monotonic()-start,
               stopped=self.stop.is_set(),complete=not self.stop.is_set() and time.monotonic()-start>=POST_OBSERVE_SECONDS)

if __name__=='__main__':
    import sys
    if '--policy-v12' in sys.argv:
        POLICY_VERSION='V12'
        CHECKPOINT=ROOT/'logs/rsl_rl/so101_soft_recovery_v12/2026-12-16_18-10-06_soft_slew_physical_effort/model_399.pt'
        HASH='d9fd4d10cd7ea4f3cbb7e6c79483d2df919450312695f8ce2369ef955ec15409'
    root=tk.Tk(); App(root,ui_preview='--ui-preview' in sys.argv); root.mainloop()
