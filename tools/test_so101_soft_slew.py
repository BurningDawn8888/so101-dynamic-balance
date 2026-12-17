import importlib.util,math,unittest
from pathlib import Path
import torch
p=Path(__file__).resolve().parents[1]/'source/rebot_lab/tasks/so101_dynamic_balance_real_response/tensor_soft_slew.py'
s=importlib.util.spec_from_file_location('soft',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

class SoftSlewTest(unittest.TestCase):
    def test_hold_completes_without_overshoot(self):
        goal=torch.deg2rad(torch.tensor([[1.,-1.]]));q=torch.zeros_like(goal)
        for _ in range(100):
            g,d=m.retain_and_soft_slew(torch.tensor([[-1.,1.,-1.]]),goal,q,.05)
            self.assertTrue(torch.equal(g,goal))
            self.assertTrue(torch.all(d.abs()<=math.radians(.1)+1e-8))
            self.assertTrue(torch.all(d.abs()<=(goal-q).abs()+1e-8))
            q+=d
        self.assertTrue(torch.allclose(q,goal,atol=1e-7))
    def test_small_errors_are_not_full_speed(self):
        goal=torch.deg2rad(torch.tensor([[.01,2.]]))
        _,d=m.retain_and_soft_slew(torch.zeros((1,3)),goal,torch.zeros_like(goal),.05)
        self.assertLess(float(d[0,0]),math.radians(.01))
        self.assertGreater(float(d[0,1]),math.radians(.099))
    def test_interrupt_and_limits(self):
        torch.manual_seed(15);q=torch.zeros((128,2));goal=q.clone()
        for _ in range(300):
            actions=torch.randn((128,3))*3
            old=goal.clone();goal,d=m.retain_and_soft_slew(actions,goal,q,.05)
            self.assertTrue(torch.equal(goal[actions[:,2]<=0],old[actions[:,2]<=0]))
            q+=d
            self.assertTrue(torch.all(q.abs()<=math.radians(5)+1e-7))
            self.assertTrue(torch.all(d.abs()<=math.radians(.1)+1e-7))

if __name__=='__main__':unittest.main()
