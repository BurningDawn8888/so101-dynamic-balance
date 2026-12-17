"""Vectorized delay/deadband buffers, independent of Isaac initialization."""
import math
import torch

class CommandBuffer:
    def __init__(self,num_envs,device,physics_dt,max_delay_steps):
        self.dt=physics_dt;self.capacity=max_delay_steps+1;self.cursor=-1
        self.ids=torch.arange(num_envs,device=device)
        self.history=torch.zeros((self.capacity,num_envs,2),device=device)
        self.delay_steps=torch.zeros(num_envs,dtype=torch.long,device=device)
        self.deadband=torch.zeros((num_envs,1),device=device)
        self.sent=torch.zeros((num_envs,2),device=device)
        self.accepted=self.sent.clone();self.delayed=self.sent.clone()
    def reset(self,ids):
        self.history[:,ids]=0
        self.sent[ids]=0;self.accepted[ids]=0;self.delayed[ids]=0
    def apply(self,requested):
        self.cursor=(self.cursor+1)%self.capacity
        self.history[self.cursor].copy_(requested)
        self.delayed=self.history[(self.cursor-self.delay_steps)%self.capacity,self.ids]
        self.accepted=torch.where((self.delayed-self.accepted).abs()>self.deadband,self.delayed,self.accepted)
        step=math.radians(2)*self.dt
        ramped=self.sent+(self.accepted-self.sent).clamp(-step,step)
        ideal=(self.delay_steps==0)[:,None] & (self.deadband==0)
        self.sent=torch.where(ideal,requested,ramped)
        return self.sent

class ObservationBuffer:
    def __init__(self,num_envs,device,max_delay_steps):
        self.capacity=max_delay_steps+1;self.cursor=-1;self.last_tick=None
        self.ids=torch.arange(num_envs,device=device)
        self.history=torch.zeros((self.capacity,num_envs,4),device=device)
        self.delay_steps=torch.zeros(num_envs,dtype=torch.long,device=device)
        self.needs_initial=torch.ones(num_envs,dtype=torch.bool,device=device)
        self.raw=None;self.received=None
    def reset(self,ids):self.needs_initial[ids]=True
    def apply(self,raw,tick,reset_mask):
        if tick!=self.last_tick:
            self.cursor=(self.cursor+1)%self.capacity
            self.history[self.cursor].copy_(raw[:,:4]);self.last_tick=tick
        fill=self.needs_initial|reset_mask
        # No per-environment scalar synchronization; fill reset environments only.
        self.history=torch.where(fill[None,:,None],raw[None,:,:4],self.history)
        self.needs_initial.fill_(False)
        received=raw.clone()
        received[:,:4]=self.history[(self.cursor-self.delay_steps)%self.capacity,self.ids]
        self.raw=raw;self.received=received
        return received
