"""Offline regression tests; never construct hardware or a Tk window."""
import json
import unittest
import numpy as np
import torch
from so101_neural_policy_gui import targets, ROOT, WRISTS
from so101_dynamic_shadow_inference import Shadow

class Tests(unittest.TestCase):
    def test_goal_reference_and_slew(self):
        base=dict(zip(WRISTS,[13.934,88.044]))
        q=targets(base,[-5,5],base,1.0)
        self.assertEqual(set(q),set(WRISTS))
        np.testing.assert_allclose(list(q.values()),[13.834,88.144])
        for _ in range(200): q=targets(base,[-100,100],q,.05)
        np.testing.assert_allclose(list(q.values()),[8.934,93.044])

    def test_history_and_early_tick(self):
        mapping=json.loads((ROOT/'docs/so101_ab/local_mapping_20261216.json').read_text())
        model=torch.nn.Linear(48,2)
        torch.nn.init.zeros_(model.weight); torch.nn.init.zeros_(model.bias)
        s=Shadow(model,mapping)
        def feed(t):
            s.feed(dict(event='camera',t_s=t,frame_s=t,x_mm=2,y_mm=3,markers=4))
            return s.feed(dict(event='control',t_s=t,measured_deg=mapping['real_reference_deg'],sent_deg={},status={'wrist_flex':0,'wrist_roll':0}))
        feed(0); r=feed(.05)
        self.assertEqual(r['event'],'shadow')
        history=np.array(r['observation']).reshape(4,12)
        np.testing.assert_allclose(history,np.repeat(history[:1],4,axis=0))
        self.assertIsNone(feed(.08))
        self.assertEqual(feed(.11)['event'],'shadow')

if __name__=='__main__': unittest.main()
