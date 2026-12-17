"""V8: network chooses target update versus hold; no forced dwell timer."""
import math
import torch
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as Reward
from .dynamic_recovery import RecoveryAction,SO101DynamicRecoveryEnvCfg,SO101DynamicRecoveryPPORunnerCfg
from rebot_lab.tasks.so101_dynamic_balance import mdp as ball

class LearnedWaitAction(RecoveryAction):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self._raw=torch.zeros((env.num_envs,3),device=env.device)
        self.update_selected=torch.zeros(env.num_envs,device=env.device)
        self.gate_changed=torch.zeros_like(self.update_selected)
    @property
    def action_dim(self):return 3
    def process_actions(self,actions):
        self._raw[:]=actions
        update=(actions[:,2]>0).float()
        self.gate_changed=(update!=self.update_selected).float()
        self.update_selected=update
        goal=actions[:,:2].clamp(-1,1)*math.radians(5)
        step=math.radians(2)*self._env.step_dt
        self.target_delta=(goal-self._applied).clamp(-step,step)*update[:,None]
        self._applied+=self.target_delta
        direction=torch.where(self.target_delta.abs()>math.radians(.015),self.target_delta.sign(),0.)
        self.reversed=((direction*self.last_direction)<0).float()
        self.last_direction=torch.where(direction!=0,direction,self.last_direction)
    def reset(self,env_ids=None):
        super().reset(env_ids)
        if hasattr(self,'update_selected'):
            ids=slice(None) if env_ids is None else env_ids
            self.update_selected[ids]=0;self.gate_changed[ids]=0

def update_cost(env):return env.action_manager.get_term('wrist').update_selected
def gate_change_cost(env):return env.action_manager.get_term('wrist').gate_changed

def recovery_region(env):
    # Flat utility in a useful region: no incentive to chase millimetres inside it.
    distance=ball.ball_position(env)[:,:2].norm(dim=-1)
    return torch.exp(-torch.clamp(distance-.025,min=0.)/.04)

def tolerant_braking(env):
    position=ball.ball_position(env)[:,:2];velocity=ball.ball_velocity(env)[:,:2]
    desired=-position*1.2
    desired*=torch.clamp(.07/desired.norm(dim=-1,keepdim=True).clamp_min(1e-6),max=1.)
    error=(velocity-desired).norm(dim=-1)
    return (torch.clamp(error-.025,min=0.)/.07).square().clamp(max=16.)

@configclass
class SO101LearnedWaitEnvCfg(SO101DynamicRecoveryEnvCfg):
    task_version='so101_learned_wait_v8_20261216'
    def __post_init__(self):
        super().__post_init__()
        self.actions.wrist.class_type=LearnedWaitAction
        self.rewards.center=Reward(func=recovery_region,weight=3.)
        self.rewards.speed=Reward(func=tolerant_braking,weight=-.8)
        self.rewards.command_effort.weight=-.2
        self.rewards.reversal.weight=-.5
        self.rewards.update=Reward(func=update_cost,weight=-.6)
        self.rewards.gate_change=Reward(func=gate_change_cost,weight=-.15)

@configclass
class SO101LearnedWaitPPORunnerCfg(SO101DynamicRecoveryPPORunnerCfg):
    experiment_name='so101_learned_wait_v8'
