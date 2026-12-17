"""Joint-specific response filter in radians, independent of Isaac initialization."""
import torch

class ResponseFilter:
    def __init__(self, n, device, dt, capacity=121):
        self.dt=dt; self.capacity=capacity; self.cursor=-1
        self.ids=torch.arange(n,device=device)[:,None]; self.joints=torch.arange(2,device=device)[None,:]
        self.history=torch.zeros((capacity,n,2),device=device)
        self.delay_steps=torch.zeros((n,2),device=device,dtype=torch.long)
        self.width_pos=torch.zeros((n,2),device=device);self.width_neg=self.width_pos.clone()
        self.tau=self.width_pos.clone();self.play=self.width_pos.clone();self.sent=self.width_pos.clone();self.delayed=self.width_pos.clone()
    def reset(self,ids):
        self.history[:,ids]=0;self.play[ids]=0;self.sent[ids]=0;self.delayed[ids]=0
    def apply(self,requested):
        self.cursor=(self.cursor+1)%self.capacity
        self.history[self.cursor].copy_(requested)
        u=self.history[(self.cursor-self.delay_steps)%self.capacity,self.ids,self.joints]
        self.delayed=u
        self.play=torch.maximum(u-self.width_pos,torch.minimum(self.play,u+self.width_neg))
        alpha=torch.where(self.tau>0,1-torch.exp(-self.dt/self.tau.clamp_min(1e-9)),torch.ones_like(self.tau))
        self.sent+=alpha*(self.play-self.sent)
        return self.sent
