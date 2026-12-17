"""V12 deployment inference only: no hardware access, no motor writes."""
import math
import numpy as np
import torch
from so101_dynamic_shadow_inference import Shadow,actor_from_checkpoint

class V12Shadow(Shadow):
    def __init__(self,checkpoint,mapping,seed=20261218):
        super().__init__(actor_from_checkpoint(checkpoint,56,3),mapping)
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)['actor_state_dict']
        self.gate_std=float(state['distribution.std_param'][2])
        if not math.isfinite(self.gate_std) or self.gate_std<=0:raise ValueError('Invalid trained gate distribution')
        self.generator=torch.Generator(device='cpu').manual_seed(seed)
        self.seed=seed;self.remembered_goal=np.zeros(2)

    def initialize_command(self,offset_rad):
        offset=np.asarray(offset_rad,dtype=float)
        if offset.shape!=(2,) or not np.isfinite(offset).all() or np.max(np.abs(offset))>math.radians(5)+1e-8:
            raise ValueError('初始腕部目标超出 ±5° 工作范围')
        self.offset=offset.copy();self.remembered_goal=offset.copy()

    def reset_inference(self):
        # Warmup never invents a zero command or changes the remembered target.
        self.history.clear();self.last=None;self.next_tick=None

    def make_observation(self,v,q,dq):
        return np.concatenate((super().make_observation(v,q,dq),self.remembered_goal))

    def advance_action(self,raw,dt):
        if raw.shape!=(3,) or not np.isfinite(raw).all():raise ValueError('Invalid V12 action')
        gate=float(raw[2])+self.gate_std*float(torch.randn((),generator=self.generator))
        update=gate>0
        if update:self.remembered_goal=np.clip(raw[:2],-1,1)*math.radians(5)
        error=self.remembered_goal-self.offset
        step=math.radians(2)*min(max(dt,0.),.05)
        self.offset+=np.sign(error)*np.minimum(np.abs(error),step*np.tanh(np.abs(error)/math.radians(.5)))
        return dict(policy_version='V12',gate_sample=gate,gate_mean=float(raw[2]),gate_std=self.gate_std,
                    gate_seed=self.seed,update_target=bool(update),remembered_goal_deg=np.rad2deg(self.remembered_goal).tolist(),
                    action_model='soft-goal-wait',effective_step_s=min(max(dt,0.),.05))
