"""Regression checks: hold retains intent, not a partially completed slew."""
import importlib.util,math,unittest
from pathlib import Path
import torch
p=Path(__file__).resolve().parents[1]/'source/rebot_lab/tasks/so101_dynamic_balance_real_response/tensor_goal_wait.py'
s=importlib.util.spec_from_file_location('goal_wait',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

class GoalWaitTest(unittest.TestCase):
    def test_hold_continues_old_motion(self):
        remembered=torch.deg2rad(torch.tensor([[2.,-2.]]));applied=torch.zeros((1,2))
        goal,delta=m.retain_and_slew(torch.tensor([[-1.,1.,-1.]]),remembered,applied,.05)
        self.assertTrue(torch.equal(goal,remembered))
        self.assertTrue(torch.allclose(torch.rad2deg(delta),torch.tensor([[.1,-.1]])))
    def test_hold_after_arrival_is_exact(self):
        remembered=torch.tensor([[.03,-.04]])
        goal,delta=m.retain_and_slew(torch.tensor([[1.,1.,0.]]),remembered,remembered,.05)
        self.assertTrue(torch.equal(goal,remembered));self.assertEqual(torch.count_nonzero(delta),0)
    def test_network_can_interrupt_immediately(self):
        remembered=torch.deg2rad(torch.tensor([[2.,2.]]));applied=torch.deg2rad(torch.tensor([[1.,1.]]))
        goal,delta=m.retain_and_slew(torch.tensor([[-10.,-10.,.01]]),remembered,applied,.05)
        self.assertTrue(torch.allclose(torch.rad2deg(goal),torch.tensor([[-5.,-5.]])))
        self.assertTrue(torch.allclose(torch.rad2deg(delta),torch.tensor([[-.1,-.1]])))
    def test_decisions_are_per_environment(self):
        goal,delta=m.retain_and_slew(torch.tensor([[1.,1.,-1.],[1.,1.,1.]]),torch.zeros((2,2)),torch.zeros((2,2)),.05)
        self.assertEqual(torch.count_nonzero(goal[0]),0)
        self.assertTrue(torch.allclose(torch.rad2deg(delta[1]),torch.tensor([.1,.1])))

if __name__=='__main__':unittest.main()
