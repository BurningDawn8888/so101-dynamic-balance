"""CPU-only contract checks; never imports the robot driver."""
import unittest
import numpy as np
import torch
from so101_dynamic_shadow_inference import Shadow

class Constant(torch.nn.Module):
    def forward(self, x):
        return torch.tensor([[2., -2.]])

class ShadowContract(unittest.TestCase):
    def engine(self):
        return Shadow(Constant(), {'real_reference_deg': {'wrist_flex': 15., 'wrist_roll': 88.},
            'increment_sign': {'wrist_flex': 1, 'wrist_roll': 1},
            'rectified_camera_mm_to_tray_m': [[0,.001],[.001,0]]})

    def control(self, t):
        return dict(event='control', t_s=t, measured_deg={'wrist_flex':15.,'wrist_roll':88.},
            status={'wrist_flex':0,'wrist_roll':0}, sent_deg={})

    def sample(self, e, t):
        e.feed(dict(event='camera',t_s=t,frame_s=t,x_mm=10.,y_mm=20.,markers=4))
        return e.feed(self.control(t))

    def test_history_axes_slew(self):
        e=self.engine(); self.sample(e,0.)
        out=self.sample(e,.05)
        h=np.array(out['observation']).reshape(4,12)
        np.testing.assert_allclose(h, np.repeat(h[:1],4,axis=0))
        np.testing.assert_allclose(h[0,:2],[.02,.01])
        np.testing.assert_allclose(out['hypothetical_offset_deg'],[.1,-.1])
        for k in range(2,121):
            out=self.sample(e,k*.05)
        self.assertLessEqual(max(abs(v) for v in out['hypothetical_offset_deg']),5.)
        self.assertFalse(out['sent_to_motor'])

    def test_reject_motor_writes_and_missing_status(self):
        for field,value in [('sent_deg',{'wrist_flex.pos':20}),('status',{})]:
            r=self.control(.1); r[field]=value
            with self.assertRaises(ValueError): self.engine().feed(r)

    def test_stale_clears_counterfactual_history(self):
        e=self.engine(); self.sample(e,0.); self.sample(e,.05)
        out=e.feed(self.control(.4))
        self.assertEqual(out['event'],'skipped')
        self.assertEqual(len(e.history),0)
        np.testing.assert_array_equal(e.offset,[0,0])

    def test_bad_timestamp(self):
        for t in [float('nan'),float('inf'),-.1]:
            with self.assertRaises(ValueError): self.engine().feed(self.control(t))

if __name__=='__main__': unittest.main()
