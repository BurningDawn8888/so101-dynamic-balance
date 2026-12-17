"""No hardware: startup envelopes and one-window authorization transitions."""
import copy,json,queue,threading,unittest
import so101_neural_policy_gui as gui

class Var:
    def __init__(self,value=False):self.value=value
    def set(self,value):self.value=value
    def get(self):return self.value

class FlowTests(unittest.TestCase):
    def app(self):
        a=gui.App.__new__(gui.App)
        a.connected=True;a.running=False;a.passed=True;a.ui_preview=False
        a.manual_armed=True;a.stop=threading.Event();a.requests=queue.Queue()
        a.manual_confirm=Var(True);a.live_confirm=Var(True);a.info=Var('')
        a.refresh_ui=lambda:None
        return a
    def test_user_ready_pose_allowed_without_changing_reference(self):
        record=json.loads((gui.ROOT/'logs/real/so101_neural/manual_check_20261216_152419_615545.json').read_text(encoding='utf-8'))
        before=copy.deepcopy(record)
        self.assertEqual(gui.readiness_issues(record['measured_deg'],record['goal_deg'],record['frozen_measured_reference'],record['frozen_goal_reference']),[])
        self.assertEqual(record,before)
        self.assertEqual(len(gui.baseline_issues(record['measured_deg'],record['goal_deg'],record['frozen_measured_reference'],record['frozen_goal_reference'])),2)
    def test_runtime_envelopes_still_enforced(self):
        ref=dict.fromkeys(gui.ARM,0.)
        for n,width in zip(gui.ARM,(1,1,1,5,5)):
            q=dict(ref);q[n]=width+.01
            self.assertTrue(gui.readiness_issues(q,ref,ref,ref))
        goal=dict(ref);goal['wrist_roll']=5.01
        self.assertTrue(gui.readiness_issues(ref,goal,ref,ref))
        goal['wrist_roll']=float('nan')
        self.assertTrue(gui.readiness_issues(ref,goal,ref,ref))
    def test_stop_invalidates_ready_and_manual(self):
        a=self.app();a.stop_action();a.live()
        self.assertFalse(a.passed);self.assertFalse(a.manual_armed)
        self.assertTrue(a.stop.is_set());self.assertTrue(a.requests.empty())
    def test_live_requires_inline_consent_and_consumes_it(self):
        a=self.app();a.live_confirm.set(False);a.live();self.assertTrue(a.requests.empty())
        a.live_confirm.set(True);a.live();self.assertEqual(a.requests.get(),'live')
        self.assertFalse(a.live_confirm.get());self.assertFalse(a.manual_armed)
    def test_manual_request_and_recheck_invalidate_ready(self):
        a=self.app();a.manual_armed=False;a.manual_request('jog','wrist_flex',.5)
        self.assertTrue(a.requests.empty())
        a.manual_armed=True;a.manual_request('jog','wrist_flex',.5)
        self.assertFalse(a.passed);self.assertEqual(a.requests.get(),('jog','wrist_flex',.5))
    def test_readonly_preview_clears_manual_authorization(self):
        a=self.app();a.request('shadow')
        self.assertFalse(a.passed);self.assertFalse(a.manual_armed)
        self.assertFalse(a.live_confirm.get());self.assertEqual(a.requests.get(),'shadow')
if __name__=='__main__':unittest.main()
