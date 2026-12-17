"""V11: recovery-first learning with explicit cumulative command travel cost."""
import math
import torch
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as Reward
from rebot_lab.tasks.so101_dynamic_balance import mdp as ball
from .wait_recovery_finetune import SO101WaitRecoveryEnvCfg,SO101WaitRecoveryPPORunnerCfg

def economy_weight(env):
    distance=ball.ball_position(env)[:,:2].norm(dim=-1)
    speed=ball.ball_velocity(env)[:,:2].norm(dim=-1)
    return .15+.85*torch.exp(-(distance/.045).square()-(speed/.08).square())

def command_travel(env):
    action=env.action_manager.get_term('wrist')
    return economy_weight(env)*(action.target_delta.abs()/math.radians(2*env.step_dt)).mean(-1)

def excessive_goal_gap(env):
    action=env.action_manager.get_term('wrist')
    gap=(action.remembered_goal-action.processed_actions).abs().mean(-1)
    return economy_weight(env)*(gap/math.radians(2)).clamp(max=3.)

@configclass
class SO101EconomicalRecoveryEnvCfg(SO101WaitRecoveryEnvCfg):
    task_version='so101_economical_recovery_v11_20261216'
    def __post_init__(self):
        super().__post_init__()
        self.rewards.center.weight=5.
        self.rewards.command_effort=Reward(func=command_travel,weight=-1.)
        self.rewards.goal_gap=Reward(func=excessive_goal_gap,weight=-.2)
        self.rewards.update.weight=-.2

@configclass
class SO101EconomicalRecoveryPPORunnerCfg(SO101WaitRecoveryPPORunnerCfg):
    experiment_name='so101_economical_recovery_v11'
    max_iterations=400
