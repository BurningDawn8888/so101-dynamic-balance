"""V7: dynamic recovery, predictive braking and economical target changes."""
import math
import torch
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as Reward,EventTermCfg as Event
from rebot_lab.compat import t,write_root_state
from rebot_lab.tasks.so101_dynamic_balance import mdp as ball
from .seven_run_response import SO101SevenRunResponseEnvCfg
from .long_response import LongResponseAction,reset_long_scene
from .agents.rsl_rl_ppo_cfg import SO101RealResponsePPORunnerCfg

class RecoveryAction(LongResponseAction):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.target_delta=torch.zeros_like(self._applied)
        self.last_direction=torch.zeros_like(self._applied)
        self.reversed=torch.zeros_like(self._applied)
    def process_actions(self,actions):
        before=self._applied.clone();super().process_actions(actions)
        self.target_delta=self._applied-before
        direction=torch.where(self.target_delta.abs()>math.radians(.015),self.target_delta.sign(),0.)
        self.reversed=((direction*self.last_direction)<0).float()
        self.last_direction=torch.where(direction!=0,direction,self.last_direction)
    def reset(self,env_ids=None):
        super().reset(env_ids)
        if hasattr(self,'target_delta'):
            ids=slice(None) if env_ids is None else env_ids
            for field in (self.target_delta,self.last_direction,self.reversed):field[ids]=0

def ids_for(env,env_ids):
    ids=torch.arange(env.num_envs,device=env.device)
    return ids if env_ids is None else ids[env_ids]

def kick_ball(env,env_ids,magnitude=.06):
    """Simulation disturbance only. Preserve pose; add horizontal velocity."""
    ids=ids_for(env,env_ids);b=env.scene['ball'];state=t(b.data.root_state_w)[ids].clone()
    delta=torch.zeros((len(ids),3),device=env.device)
    angle=torch.rand(len(ids),device=env.device)*2*math.pi
    delta[:,0]=torch.cos(angle)*magnitude;delta[:,1]=torch.sin(angle)*magnitude
    state[:,7:10]+=delta@torch.tensor(env.cfg.reference_tray_rotation,device=env.device).T
    write_root_state(b,state,env_ids=ids)

def reset_recovery(env,env_ids,evaluation=False):
    reset_long_scene(env,env_ids,evaluation)
    if not evaluation:kick_ball(env,env_ids,magnitude=.04)

def recovery_reward(env):
    return torch.exp(-ball.ball_position(env)[:,:2].norm(dim=-1)/.04)

def braking_error(env):
    p=ball.ball_position(env)[:,:2];v=ball.ball_velocity(env)[:,:2]
    desired=-p*1.2
    desired*=torch.clamp(.07/desired.norm(dim=-1,keepdim=True).clamp_min(1e-6),max=1.)
    return ((v-desired)/.07).square().sum(-1).clamp(max=16.)

def command_effort(env):
    a=env.action_manager.get_term('wrist')
    return (a.target_delta/math.radians(2*env.step_dt)).square().mean(-1)

def reversal_cost(env):return env.action_manager.get_term('wrist').reversed.mean(-1)

@configclass
class SO101DynamicRecoveryEnvCfg(SO101SevenRunResponseEnvCfg):
    task_version='so101_dynamic_recovery_v7_20261216'
    def __post_init__(self):
        super().__post_init__()
        self.actions.wrist.class_type=RecoveryAction
        self.events.reset_scene.func=reset_recovery
        self.events.ball_impulse=Event(func=kick_ball,mode='interval',interval_range_s=(7.,11.),params={'magnitude':.06})
        self.rewards.center=Reward(func=recovery_reward,weight=3.)
        self.rewards.settle=None
        self.rewards.speed=Reward(func=braking_error,weight=-.8)
        self.rewards.command_effort=Reward(func=command_effort,weight=-.15)
        self.rewards.reversal=Reward(func=reversal_cost,weight=-.08)

@configclass
class SO101DynamicRecoveryPPORunnerCfg(SO101RealResponsePPORunnerCfg):
    experiment_name='so101_dynamic_recovery_v7'
    max_iterations=600
