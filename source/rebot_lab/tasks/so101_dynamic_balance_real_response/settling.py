"""V3 reward-only refinement: braking and precise centering, unchanged physics."""
import torch
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as Reward
from rebot_lab.tasks.so101_dynamic_balance import mdp as base
from .env_cfg import SO101RealResponseEnvCfg
from .agents.rsl_rl_ppo_cfg import SO101RealResponsePPORunnerCfg

def precise_center(env):
    d=base.ball_position(env)[:,:2].norm(dim=-1)
    return torch.exp(-d/.012)

def precise_settle(env):
    p=base.ball_position(env)[:,:2];v=base.ball_velocity(env)[:,:2]
    return torch.exp(-p.square().sum(-1)/.007**2-v.square().sum(-1)/.015**2)

def braking_velocity_error(env):
    p=base.ball_position(env)[:,:2];v=base.ball_velocity(env)[:,:2]
    # Desired inward velocity tends continuously to zero at the centre.
    # This is a reward, never a motor command or state override.
    desired=-p*1.5
    desired*=torch.clamp(.06/desired.norm(dim=-1,keepdim=True).clamp_min(1e-6),max=1.)
    return ((v-desired)/.06).square().sum(-1).clamp(max=16.)

@configclass
class SO101SettlingEnvCfg(SO101RealResponseEnvCfg):
    task_version='so101_real_response_settling_v3_20261216'
    def __post_init__(self):
        super().__post_init__()
        self.rewards.center=Reward(func=precise_center,weight=3.)
        self.rewards.settle=Reward(func=precise_settle,weight=5.)
        self.rewards.speed=Reward(func=braking_velocity_error,weight=-1.)

@configclass
class SO101SettlingPPORunnerCfg(SO101RealResponsePPORunnerCfg):
    experiment_name='so101_real_response_settling_v3'
    max_iterations=1000
