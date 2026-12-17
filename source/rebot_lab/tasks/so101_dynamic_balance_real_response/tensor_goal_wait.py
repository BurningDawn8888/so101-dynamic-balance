"""Pure tensor action contract, independent of simulator and hardware."""
import math
import torch

def retain_and_slew(actions,remembered,applied,dt):
    update=actions[:,2]>0
    proposed=actions[:,:2].clamp(-1,1)*math.radians(5)
    goal=torch.where(update[:,None],proposed,remembered)
    delta=(goal-applied).clamp(-math.radians(2)*dt,math.radians(2)*dt)
    return goal,delta
