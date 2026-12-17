"""No serial/camera access. Exercise runner with synthetic telemetry and real actor."""
import json
import queue
import threading
import time
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import so101_neural_policy_gui as gui

class Bus:
    def __init__(self, app, fault=False): self.app=app; self.writes=[]; self.fault=fault
    def sync_read(self, reg, **kw):
        if reg=='Status': return {n:(16 if self.fault and len(self.writes)>=2 and n=='wrist_flex' else 0) for n in gui.ARM}
        return dict(self.app.measured if reg=='Present_Position' else self.app.base)
    def sync_write(self, reg, data):
        assert reg=='Goal_Position'
        assert set(data)==set(gui.WRISTS)
        self.writes.append((time.monotonic(),dict(data)))

def camera(stop,publish,diagnostics=None):
    while not stop.is_set():
        publish((time.monotonic(),-4.,49.,4)); stop.wait(.02)

class MockRunner(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        p=patch.object(gui,'LOG_DIR',Path(self.temp.name))
        p.start(); self.addCleanup(p.stop)
    def app(self):
        a=gui.App.__new__(gui.App)
        saved=json.loads((gui.ROOT/'logs/calib/so101_manual_level_reference.json').read_text())
        a.base=dict(zip(gui.ARM,saved['desired_arm_deg']))
        a.measured=dict(zip(gui.ARM,saved['measured_arm_deg']))
        a.stop=threading.Event(); a.events=queue.Queue(); a.camera_thread=None
        a.limits={n:(-180,180) for n in gui.ARM}; a.passed=False
        return a
    def test_shadow_zero_writes(self):
        a=self.app(); b=Bus(a)
        with patch.object(gui.wrist,'camera',camera): a.run(b,'shadow')
        self.assertEqual(b.writes,[]); self.assertTrue(a.passed)

    def test_outside_motion_envelope_can_observe_but_not_enable_live(self):
        a=self.app();b=Bus(a);q=dict(a.measured);q['wrist_flex']+=6
        b.sync_read=lambda reg,**kw: (dict.fromkeys(gui.ARM,0) if reg=='Status' else dict(q if reg=='Present_Position' else a.base))
        with patch.object(gui.wrist,'camera',camera):a.run(b,'shadow')
        self.assertEqual(b.writes,[]);self.assertFalse(a.passed)
        messages=[]
        while not a.events.empty():messages.append(a.events.get())
        self.assertTrue(any(isinstance(m,str) and '实机尚不能启动' in m for m in messages))

    def test_explicit_recovery_and_stop(self):
        class RecoveryBus(Bus):
            def __init__(self,app,stop_after=None):
                super().__init__(app);self.goals=dict(app.base)
                self.goals['wrist_flex']-=.2;self.goals['wrist_roll']+=.15
                self.stop_after=stop_after
            def sync_read(self,reg,**kw):
                if reg=='Status':return dict.fromkeys(gui.ARM,0)
                if reg=='Goal_Position':return dict(self.goals)
                return {n:self.app.measured[n]+self.goals[n]-self.app.base[n] for n in gui.ARM}
            def sync_write(self,reg,data):
                for n,v in data.items():self.assert_step(n,v)
                super().sync_write(reg,data);self.goals.update(data)
                if self.stop_after and len(self.writes)>=self.stop_after:self.app.stop.set()
            def assert_step(self,n,v):
                assert abs(v-self.goals[n])<=.050001
        a=self.app();b=RecoveryBus(a);a.return_baseline(b)
        self.assertTrue(b.writes)
        self.assertTrue(all(abs(b.goals[n]-a.base[n])<1e-6 for n in gui.WRISTS))
        self.assertFalse(a.passed)
        a=self.app();b=RecoveryBus(a,2);a.return_baseline(b)
        self.assertEqual(len(b.writes),2)
        self.assertGreater(abs(b.goals['wrist_flex']-a.base['wrist_flex']),.05)

    def test_baseline_issue_preserves_reference(self):
        a=self.app();q=dict(a.measured);q['wrist_flex']-=2.11
        issues=gui.baseline_issues(q,a.base,a.measured,a.base)
        self.assertEqual(len(issues),1)
        self.assertIn('J4',issues[0]);self.assertIn('-2.11',issues[0])
        b=Bus(a);a.measured['shoulder_pan']+=0 # unchanged base
        with patch.object(b,'sync_read',side_effect=lambda reg,**kw: (dict.fromkeys(gui.ARM,16) if reg=='Status' else dict(a.base if reg=='Goal_Position' else a.measured))):
            with self.assertRaisesRegex(ValueError,'电机报警'):a.return_baseline(b)
        self.assertFalse(b.writes)

    def test_manual_single_joint_limits_and_stop(self):
        a=self.app();b=Bus(a)
        b.sync_write=lambda reg,data:b.writes.append((time.monotonic(),dict(data)))
        a.manual_move(b,'jog','wrist_flex',.2)
        self.assertGreater(len(b.writes),0)
        self.assertTrue(all(set(g)=={'wrist_flex'} for _,g in b.writes))
        self.assertAlmostEqual(b.writes[-1][1]['wrist_flex'],a.base['wrist_flex']+.2)
        count=len(b.writes);a.manual_move(b,'jog','wrist_flex',6)
        self.assertEqual(len(b.writes),count)
        with self.assertRaisesRegex(ValueError,'无效手工目标'):a.manual_move(b,'jog','gripper',1)
        a=self.app();b=Bus(a)
        def stopwrite(reg,data):
            # Manual writes exactly one editable joint.
            b.writes.append((time.monotonic(),dict(data)))
            if len(b.writes)==2:a.stop.set()
        b.sync_write=stopwrite
        a.manual_move(b,'jog','shoulder_lift',1.)
        self.assertEqual(len(b.writes),2)
        self.assertTrue(all(set(g)=={'shoulder_lift'} for _,g in b.writes))

    def test_adjusted_goal_has_no_start_jump(self):
        a=self.app();b=Bus(a);initial=dict(a.base);initial['wrist_flex']+=1.5
        b.sync_read=lambda reg,**kw: (dict.fromkeys(gui.ARM,0) if reg=='Status' else dict(initial if reg=='Goal_Position' else a.measured))
        def stopwrite(reg,data):
            b.writes.append((time.monotonic(),dict(data)));a.stop.set()
        b.sync_write=stopwrite
        with patch.object(gui.wrist,'camera',camera):a.run(b,'live')
        self.assertEqual(len(b.writes),1)
        self.assertLessEqual(abs(b.writes[0][1]['wrist_flex']-initial['wrist_flex']),.100001)
        self.assertEqual(gui.baseline_issues(a.measured,initial,a.measured,a.base),[])
    def test_live_stop_and_fault(self):
        a=self.app(); b=Bus(a)
        def stopwrite(reg,data):
            Bus.sync_write(b,reg,data)
            if len(b.writes)==3:a.stop.set()
        b.sync_write=stopwrite
        with patch.object(gui.wrist,'camera',camera): a.run(b,'live')
        self.assertEqual(len(b.writes),3)
        for (_,prev),(_,cur) in zip(b.writes,b.writes[1:]):
            self.assertTrue(all(abs(cur[n]-prev[n])<=.100001 for n in gui.WRISTS))
        time.sleep(1.05) # output filenames are second-resolution
        a=self.app(); b=Bus(a,fault=True)
        with patch.object(gui.wrist,'camera',camera):
            with self.assertRaisesRegex(ValueError,'电机报警'):a.run(b,'live')
        self.assertEqual(len(b.writes),2)

    def test_live_full_30_seconds(self):
        a=self.app(); b=Bus(a)
        with patch.object(gui.wrist,'camera',camera): a.run(b,'live')
        self.assertGreater(len(b.writes),400)
        self.assertGreater(b.writes[-1][0]-b.writes[0][0],29.)
        self.assertLess(b.writes[-1][0]-b.writes[0][0],30.)
        rows=[json.loads(line) for file in Path(self.temp.name).glob('*.jsonl') for line in file.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(rows[0]['duration_s'],30.)
        self.assertEqual(rows[-1]['event'],'end')
        self.assertFalse(rows[-1]['stopped'])
        self.assertGreaterEqual(rows[-1]['elapsed_control_s'],30.)
        self.assertLess(rows[-1]['elapsed_control_s'],31.)
        tail_start=next(r for r in rows if r['event']=='post_observe_start')
        tail_end=next(r for r in rows if r['event']=='post_observe_end')
        self.assertTrue(tail_end['complete'])
        self.assertGreaterEqual(tail_end['elapsed_s'],15.)
        self.assertTrue(all(r['t_s']<tail_start['t_s'] for r in rows if r['event']=='send_attempt'))
        tail=[r for r in rows if r['event']=='post_observation']
        self.assertGreater(len(tail),200)
        self.assertTrue(all(r['sent_deg']=={} for r in tail))
        self.assertTrue(all(set(data)==set(gui.WRISTS) for _,data in b.writes))
        for (_,prev),(_,cur) in zip(b.writes,b.writes[1:]):
            self.assertTrue(all(abs(cur[n]-prev[n])<=.100001 for n in gui.WRISTS))

    def test_tail_missing_camera_still_reads_and_stop_exits_without_writes(self):
        from so101_camera_diagnostics import CameraDiagnostics
        a=self.app();b=Bus(a);rows=[]
        def record(**r):
            rows.append(r)
            if r['event']=='post_observation':a.stop.set()
        a.observe_tail(b,queue.Queue(),CameraDiagnostics(),record,time.monotonic(),a.base)
        self.assertEqual(b.writes,[])
        sample=next(r for r in rows if r['event']=='post_observation')
        self.assertFalse(sample['valid_ball']);self.assertIsNone(sample['camera_xy_mm'])
        self.assertTrue(rows[-1]['stopped']);self.assertFalse(rows[-1]['complete'])

if __name__=='__main__':unittest.main()
