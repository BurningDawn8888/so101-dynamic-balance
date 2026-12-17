"""No hardware: compare deployment action execution against training tensor contract."""
import importlib.util,json,math,unittest
from pathlib import Path
import numpy as np
import torch
from so101_v12_inference import V12Shadow
ROOT=Path(__file__).resolve().parents[1]
CHECKPOINT=ROOT/'logs/rsl_rl/so101_soft_recovery_v12/2026-12-16_18-10-06_soft_slew_physical_effort/model_399.pt'
s=importlib.util.spec_from_file_location('soft',ROOT/'source/rebot_lab/tasks/so101_dynamic_balance_real_response/tensor_soft_slew.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

class Contract(unittest.TestCase):
    def engine(self):return V12Shadow(CHECKPOINT,json.loads((ROOT/'docs/so101_ab/local_mapping_20261216.json').read_text()))
    def test_action_parity_and_limits(self):
        e=self.engine();e.initialize_command(np.deg2rad([1.2,-.8]));rng=np.random.default_rng(42)
        for k in range(1000):
            raw=rng.normal(size=3);dt=[.05,.15,.02][k%3]
            goal=torch.tensor(e.remembered_goal[None]);q=torch.tensor(e.offset[None])
            out=e.advance_action(raw,dt)
            action=torch.tensor([[raw[0],raw[1],out['gate_sample']]])
            g,d=m.retain_and_soft_slew(action,goal,q,min(dt,.05))
            np.testing.assert_allclose(e.remembered_goal,g[0],atol=1e-9)
            np.testing.assert_allclose(e.offset,(q+d)[0],atol=1e-9)
            self.assertLessEqual(float(np.max(np.abs(e.offset))),math.radians(5)+1e-9)
    def test_history_and_warmup_preserve_current_goal(self):
        e=self.engine();initial=np.deg2rad([1.,-1.]);e.initialize_command(initial)
        for k in range(4):
            t=k*.05
            e.feed(dict(event='camera',t_s=t,frame_s=t,x_mm=10.,y_mm=15.,markers=4))
            out=e.feed(dict(event='control',t_s=t,measured_deg=dict(zip(('wrist_flex','wrist_roll'),e.ref)),status={'ok':0},sent_deg={}))
            if k==0:np.testing.assert_array_equal(e.offset,initial)
            if out['event']=='shadow':
                self.assertEqual(len(out['observation']),56)
                if k==1:np.testing.assert_allclose(np.array(out['observation']).reshape(4,14)[:,-2:],np.tile(initial,(4,1)))
                self.assertFalse(out['sent_to_motor'])

if __name__=='__main__':unittest.main()
