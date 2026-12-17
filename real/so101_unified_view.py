"""Single-window presentation only; no serial access or autonomous motion."""
import queue
import time
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

JOINTS=('shoulder_lift','elbow_flex','wrist_flex','wrist_roll')
WIDTHS=(2.,2.,5.,5.)

class UnifiedView:
    def build_ui(self,root):
        root.title('SO-101 动态平衡 · 旧策略 · 30秒')
        root.geometry('1120x760');root.minsize(960,690)
        root.columnconfigure(0,weight=1);root.rowconfigure(0,weight=1)
        main=ttk.Frame(root,padding=14);main.grid(sticky='nsew')
        main.columnconfigure(0,weight=1);main.rowconfigure(2,weight=1)
        ttk.Label(main,text='SO-101 动态平衡',font=('Microsoft YaHei UI',18,'bold')).grid(row=0,column=0,sticky='w')
        ttk.Label(main,text='动态平衡 · 无需精确调平 · 30秒控制 + 15秒只读记录').grid(row=1,column=0,sticky='w',pady=(3,10))
        upper=ttk.Frame(main);upper.grid(row=2,column=0,sticky='nsew');upper.columnconfigure(1,weight=1);upper.rowconfigure(0,weight=1)
        steps=ttk.LabelFrame(upper,text='按顺序操作',padding=10);steps.grid(row=0,column=0,sticky='ns',padx=(0,12))
        self.connect_button=ttk.Button(steps,text='1  连接并读取角度',command=lambda:self.request('attach'),width=29)
        self.connect_button.pack(fill='x',pady=5)
        ttk.Label(steps,text='需要调整时，使用下方关节控制。').pack(anchor='w',pady=(0,12))
        self.preview_button=ttk.Button(steps,text='2  只读检查5秒（不动）',command=lambda:self.request('shadow'))
        self.preview_button.pack(fill='x',pady=5)
        ttk.Label(steps,text='检查识别和设备；球可以运动。').pack(anchor='w',pady=(0,12))
        self.live_confirm=tk.BooleanVar(value=False)
        self.live_check=ttk.Checkbutton(steps,text='球已放好，区域清空，\n手在急停处',variable=self.live_confirm)
        self.live_check.pack(anchor='w',pady=5)
        self.live_button=ttk.Button(steps,text='3  开始30秒动态平衡',command=self.live)
        self.live_button.pack(fill='x',pady=5)
        ttk.Label(steps,text='勾选确认后点击，移动 J4 / J5。').pack(anchor='w')
        top_actions=ttk.Frame(main);top_actions.grid(row=0,column=0,sticky='e')
        self.stop_button=tk.Button(top_actions,text='停止 · 保持最后目标',command=self.stop_action,bg='#fee2e2',fg='#991b1b',padx=12,pady=5)
        self.stop_button.pack(side='left',padx=8)
        self.detach_button=ttk.Button(top_actions,text='断开通信（保持扭矩）',command=lambda:self.request('detach'))
        self.detach_button.pack(side='left')
        self.camera_label=ttk.Label(upper,text='相机画面\n\n点击“只读检查”后显示；测试时持续更新。\n结束后保留最后画面。',anchor='center',background='#e9edf1')
        self.camera_label.grid(row=0,column=1,sticky='nsew')
        self.camera_hint=tk.StringVar(value='尚未开始采集；只读检查和测试时更新画面。')
        ttk.Label(upper,textvariable=self.camera_hint).grid(row=1,column=1,sticky='w')
        self.frame_queue=queue.Queue(maxsize=1);self._last_image=None;self._photo=None;self._frame_size=None
        self.next_hint=tk.StringVar(value='下一步：点击“连接并读取角度”。')
        ttk.Label(main,textvariable=self.next_hint,font=('Microsoft YaHei UI',11,'bold'),wraplength=1050).grid(row=3,column=0,sticky='w',pady=9)
        manual=ttk.LabelFrame(main,text='姿态调整 · 仅需要时使用',padding=8);manual.grid(row=4,column=0,sticky='ew')
        def toggle_manual():
            if manual.winfo_ismapped():
                manual.grid_remove();adjust_toggle.configure(text='展开手工调整')
                root.minsize(960,690);root.geometry('1120x760')
            else:
                manual.grid();adjust_toggle.configure(text='收起手工调整')
                root.minsize(960,850);root.geometry('1120x900')
        adjust_toggle=ttk.Button(main,text='展开手工调整',command=toggle_manual)
        adjust_toggle.grid(row=1,column=0,sticky='e')
        manual.columnconfigure(3,weight=1)
        self.manual_confirm=tk.BooleanVar(value=False)
        self.manual_check=ttk.Checkbutton(manual,text='球已取下，区域清空，手在急停处；启用手工调整',variable=self.manual_confirm,command=self._manual_consent)
        self.manual_check.grid(row=0,column=0,columnspan=7,sticky='w',pady=(0,6))
        self.manual_rows={};self.manual_widgets=[]
        headers=('关节','−1°','−0.5°','目标角度（滑条松开执行）','+0.5°','+1°','目标 / 实测 / 基准偏差')
        for col,label in enumerate(headers):ttk.Label(manual,text=label).grid(row=1,column=col,padx=5)
        for row,n in enumerate(JOINTS,2):
            ttk.Label(manual,text=f'J{row}').grid(row=row,column=0)
            for col,delta in ((1,-1.),(2,-.5),(4,.5),(5,1.)):
                button=ttk.Button(manual,text=f'{delta:+g}°',width=7,command=lambda n=n,d=delta:self.manual_request('jog',n,d))
                button.grid(row=row,column=col,padx=3);self.manual_widgets.append(button)
            scale=tk.Scale(manual,from_=-1,to=1,resolution=.1,orient='horizontal',length=270,showvalue=True)
            scale.grid(row=row,column=3,sticky='ew',padx=8);self.manual_widgets.append(scale)
            scale.bind('<ButtonPress-1>',lambda e:setattr(self,'slider_dragging',True))
            def release(event,n=n,s=scale):
                value=s.get();self.slider_dragging=False
                if self.manual_armed and self.connected and not self.running:self.manual_request('manual',n,value)
            scale.bind('<ButtonRelease-1>',release)
            values=tk.StringVar(value='等待连接');error=tk.StringVar(value='')
            ttk.Label(manual,textvariable=values,width=31).grid(row=row,column=6,padx=5)
            self.manual_rows[n]=(scale,values,error)
        footer=ttk.Frame(manual);footer.grid(row=6,column=0,columnspan=7,sticky='ew',pady=(7,0))
        self.check_button=ttk.Button(footer,text='检查角度并保存调整记录',command=lambda:self.request('check_manual'));self.check_button.pack(side='left')
        self.recover_button=ttk.Button(footer,text='缓慢恢复保存目标',command=self.recover);self.recover_button.pack(side='left',padx=8)
        ttk.Label(footer,text='恢复目标不保证实测回位；请看偏差。').pack(side='left')
        self.info=tk.StringVar(value='未连接；不会自动运动。')
        ttk.Label(main,textvariable=self.info,wraplength=1050,justify='left').grid(row=5,column=0,sticky='ew',pady=8)
        ttk.Label(main,text='结束或停止后保持最后目标，不自动回位。调整记录不会改写训练基准。').grid(row=6,column=0,sticky='w')
        manual.grid_remove()
        self.refresh_ui()

    def _manual_consent(self):
        allowed=bool(self.manual_confirm.get() and self.connected and not self.running)
        self.manual_armed=allowed;self.manual_confirm.set(allowed)
        if allowed:self.passed=False
        self.refresh_ui()

    def refresh_ui(self):
        idle=not self.running;connected=self.connected
        def enabled(widget,value):widget.configure(state='normal' if value else 'disabled')
        enabled(self.connect_button,idle and not connected)
        enabled(self.preview_button,idle and connected)
        camera=getattr(self,'camera_thread',None)
        q=getattr(self,'latest_q',{});goals=getattr(self,'latest_goals',{})
        issues=[]
        if connected and q and goals and hasattr(self,'readiness_check'):
            issues=self.readiness_check(q,goals,self.measured,self.base)
        ready=connected and self.passed and idle and not issues and not (camera and camera.is_alive())
        enabled(self.live_button,ready)
        enabled(self.live_check,idle and connected)
        enabled(self.detach_button,idle and connected)
        enabled(self.manual_check,idle and connected)
        enabled(self.check_button,idle and connected)
        enabled(self.recover_button,idle and connected and self.manual_armed)
        if not connected:self.manual_armed=False;self.manual_confirm.set(False)
        for widget in self.manual_widgets:enabled(widget,idle and connected and self.manual_armed)
        if not connected:hint='下一步：点击“连接并读取角度”。'
        elif self.running:
            action=getattr(self,'active_command','')
            name={'attach':'连接并读取角度','shadow':'只读检查（机械臂不动）','live':'30秒实机测试','post_observe':'15秒只读记录（不再发送动作）','recover':'缓慢恢复目标'}.get(action if isinstance(action,str) else '', '手工调整 / 读取状态')
            hint=f'正在{name}；可随时点击停止。'
        elif issues:hint='当前角度需要调整：'+ '；'.join(issues)
        elif ready:hint='检查通过：勾选启动确认，点击“开始30秒动态平衡”。不要求球先静止。'
        elif self.manual_armed:hint='手工调整已启用；调好后保存调整记录，再放球做只读检查。'
        else:hint='下一步：放好球，点击“只读检查5秒”。每次实机测试前重新检查。'
        count=getattr(self,'completed_trials',0)
        self.next_hint.set(f'本次已完成 {count} 次测试。'+hint if count else hint)
        if connected and hasattr(self,'limits'):
            for n,width in zip(JOINTS,WIDTHS):
                scale,values,error=self.manual_rows[n]
                scale.configure(from_=max(self.limits[n][0],self.base[n]-width),to=min(self.limits[n][1],self.base[n]+width))
                if n in goals and not self.slider_dragging:scale.set(goals[n])
                if n in q and n in goals:
                    delta=q[n]-self.measured[n]
                    values.set(f'{goals[n]:.2f}° / {q[n]:.2f}° / {delta:+.2f}°')
                    error.set(f'基准 {self.measured[n]:.2f}°；差 {delta:+.2f}°')

    def capture_frame(self,frame):
        # Camera thread: bounded queue only, never call Tk here.
        self._frame_received_s=time.monotonic()
        try:self.frame_queue.get_nowait()
        except queue.Empty:pass
        try:self.frame_queue.put_nowait(frame)
        except queue.Full:pass

    def render_frame(self):
        try:
            frame=self.frame_queue.get_nowait()
            self._last_image=Image.fromarray(frame[:,:,::-1]);self._frame_size=None
        except queue.Empty:pass
        if self._last_image is not None:
            age=time.monotonic()-getattr(self,'_frame_received_s',time.monotonic())
            active=self.running and getattr(self,'active_command','') in ('shadow','live','post_observe')
            self.camera_hint.set(f'画面更新中 · 距最近图像 {age:.1f} 秒' if active else '采集已结束 · 上方为最后一帧，不是实时画面')
        size=(max(1,self.camera_label.winfo_width()),max(1,self.camera_label.winfo_height()))
        if self._last_image is not None and size!=self._frame_size:
            copy=self._last_image.copy();copy.thumbnail(size,Image.Resampling.LANCZOS)
            self._photo=ImageTk.PhotoImage(copy);self.camera_label.configure(image=self._photo,text='')
            self._frame_size=size
