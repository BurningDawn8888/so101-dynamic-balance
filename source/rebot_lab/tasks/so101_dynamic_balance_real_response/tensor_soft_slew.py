"""Software target shaper; the fitted physical actuator response is separate."""
import math
import torch

def retain_and_soft_slew(actions, remembered, applied, dt):
    goal=torch.where(actions[:,2:3]>0,actions[:,:2].clamp(-1,1)*math.radians(5),remembered)
    error=goal-applied
    magnitude=math.radians(2)*dt*torch.tanh(error.abs()/math.radians(.5))
    delta=error.sign()*torch.minimum(magnitude,error.abs())
    return goal,delta
