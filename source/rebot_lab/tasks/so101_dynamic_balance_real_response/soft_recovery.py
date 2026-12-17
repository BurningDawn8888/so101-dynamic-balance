"""V12: train goal retention with a smooth bounded software slew and physical effort."""
import math
import torch
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as Reward
from rebot_lab.compat import t
from .learned_goal_wait import LearnedGoalWaitAction
from .economical_recovery import SO101EconomicalRecoveryEnvCfg, SO101EconomicalRecoveryPPORunnerCfg, economy_weight
from .tensor_soft_slew import retain_and_soft_slew

class SoftGoalWaitAction(LearnedGoalWaitAction):
    def process_actions(self,actions):
        self._raw[:]=actions
        update=(actions[:,2]>0).float()
        self.gate_changed=(update!=self.update_selected).float();self.update_selected=update
        self.remembered_goal,self.target_delta=retain_and_soft_slew(actions,self.remembered_goal,self._applied,self._env.step_dt)
        self._applied+=self.target_delta
        direction=torch.where(self.target_delta.abs()>math.radians(.015),self.target_delta.sign(),0.)
        self.reversed=((direction*self.last_direction)<0).float()
        self.last_direction=torch.where(direction!=0,direction,self.last_direction)

def physical_effort(env):
    a=env.action_manager.get_term('wrist')
    return economy_weight(env)*(t(a.robot.data.joint_vel)[:,a.ids].abs()/math.radians(2)).mean(-1)

@configclass
class SO101SoftRecoveryEnvCfg(SO101EconomicalRecoveryEnvCfg):
    task_version='so101_soft_recovery_v12_20261216'
    def __post_init__(self):
        super().__post_init__()
        self.actions.wrist.class_type=SoftGoalWaitAction
        self.rewards.physical_effort=Reward(func=physical_effort,weight=-.3)

@configclass
class SO101SoftRecoveryPPORunnerCfg(SO101EconomicalRecoveryPPORunnerCfg):
    experiment_name='so101_soft_recovery_v12'
