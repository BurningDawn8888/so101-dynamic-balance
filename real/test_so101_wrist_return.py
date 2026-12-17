"""Offline tests only. No robot, camera or Tk window is created."""
import unittest
from unittest.mock import Mock, patch
import queue
import threading
import so101_joint_tuner_gui as gui


class TestReturn(unittest.TestCase):
    def fixture(self, mode):
        a = gui.JointTuner.__new__(gui.JointTuner)
        a.mode = mode
        a.base = dict.fromkeys(gui.ARM, 0.)
        a.initial_angles = a.base.copy()
        a.commanded = a.base.copy()
        a.commanded['wrist_roll'] = -3.
        a.desired = a.commanded.copy()
        a.measured = a.commanded.copy()
        a.guard = gui.wrist.ReturnGuard()
        a.events = queue.Queue()
        a.camstop = threading.Event()
        a.trace = Mock(error=None,start=0.)
        a.return_started = a.return_settle = a.started = a.last_frame = None
        return a

    def test_edge_return(self):
        for mode in ('实机',*gui.wrist.SWEEPS):
            a = self.fixture(mode)
            joint = 'wrist_roll'
            if mode in gui.wrist.SWEEPS:
                spec = gui.wrist.SWEEPS[mode]
                a.roll = gui.wrist.RollTest(0,mode)
                joint = spec.joint
                a.commanded = a.base.copy()
                a.commanded[joint] = spec.sign*3.
                a.desired.update(a.commanded)
                a.measured.update(a.commanded)
            for i in range(102):
                t = i*.05
                a.frame = (t,-65.72,6.,4)
                with patch.object(gui.time,'monotonic',return_value=t):
                    a.advance()
                if not a.mode:
                    break
                self.assertEqual(a.desired,a.base)
                a.commanded[joint] -= max(-.05,min(.05,a.commanded[joint]))
                a.measured.update(a.commanded)
            self.assertIsNone(a.mode)
            self.assertEqual(a.commanded,a.base)
            self.assertIn('挡框',a.preview_reason)

    def test_four_directions(self):
        for mode,x,y,sign,axis in [('J4 正向',35,-30,1,0),('J4 负向',35,30,-1,0),
                                   ('J5 正向',-30,0,1,1),('J5 负向',30,0,-1,1)]:
            for moving in (True,False):
                a = self.fixture(mode)
                a.commanded = a.base.copy()
                a.measured = a.base.copy()
                a.desired = a.base.copy()
                a.roll = gui.wrist.RollTest(0,mode)
                joint = gui.ARM[3+axis]
                peak = 0
                for i in range(290):
                    t = i*.05
                    distance = min(7,max(0,i-45)*.8) * sign if moving else 0
                    a.frame = (t,x+axis*distance,y+(1-axis)*distance,3)
                    with patch.object(gui.time,'monotonic',return_value=t):
                        a.advance()
                    self.assertTrue(all(v==0 for n,v in a.desired.items() if n!=joint))
                    self.assertLessEqual(abs(a.desired[joint]-a.commanded[joint]),.05001)
                    self.assertTrue(0<=sign*a.desired[joint]<=5)
                    peak = max(peak,abs(a.desired[joint]))
                    a.commanded.update(a.desired)
                    a.measured.update(a.commanded)
                    if not a.mode:
                        break
                self.assertIsNone(a.mode)
                self.assertGreater(peak,1)
                self.assertAlmostEqual(a.commanded[joint],0)
                if not moving:
                    self.assertAlmostEqual(peak,5)
                else:
                    self.assertGreater(sign*a.roll.onset,0)
            with self.assertRaises(ValueError):
                gui.wrist.RollTest(0,mode).step(0,-x,-y,3,0,0)

    def test_fast_return_onset(self):
        r = gui.wrist.RollTest(88,"J4 正向")
        for i in range(21):
            r.step(i*.05,35,-30,3,88,0)
        self.assertIsNone(r.observe_onset(1.1,35,-24,89))
        self.assertEqual(r.observe_onset(1.15,35,-18,89.1),(1.1,1))

    def test_brake_and_resume(self):
        ctrl = gui.wrist.Wrist()
        guard = gui.wrist.ReturnGuard()
        phases = []
        for i,x in enumerate([35]*6+[32,27,22,17,12,7,2]+[2]*12+[24]*10):
            t = i*.05
            self.assertIsNone(guard.update(t,x,0,3,calibration=False))
            cmd = ctrl.step(t,x,0,3)
            phases.append(ctrl.phase[1])
            if ctrl.phase[1]=="制动" and x<20:
                self.assertGreater(ctrl.goal[1],0)
            self.assertLessEqual(abs(cmd[1]),5)
        self.assertIn("制动",phases)
        self.assertIn("居中跟踪",phases)
        self.assertEqual(phases[-1],"纠偏")

    def test_velocity_and_latch(self):
        g = gui.wrist.ReturnGuard()
        for i,x in enumerate([33,32,27]):
            reason = g.update(.05*i,x,4,3)
        self.assertIn('接近中心',reason)
        self.assertEqual(g.update(.15,10,4,3),reason)
        with self.assertRaisesRegex(ValueError,'标记'):
            g.update(.20,10,4,2)

    def test_loss_during_return(self):
        a = self.fixture('实机')
        a.frame = (gui.time.monotonic(),60.,0.,3)
        a.advance()
        self.assertIsNotNone(a.return_started)
        a.frame = ValueError('球丢失')
        with self.assertRaisesRegex(ValueError,'球丢失'):
            a.advance()
        a.finish_locked('停止：球丢失')
        self.assertEqual(a.commanded,a.desired)

    def test_preview_never_moves(self):
        a = self.fixture('预览')
        a.frame = (gui.time.monotonic(),60.,0.,3)
        a.advance()
        self.assertFalse(a.previewed)
        self.assertEqual(a.desired,a.commanded)


if __name__ == '__main__':
    unittest.main()
