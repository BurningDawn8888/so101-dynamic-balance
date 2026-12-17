"""V9: learn to retain a desired target while actuator slew/response continues."""
import math
import torch
from isaaclab.utils import configclass
from rebot_lab.tasks.so101_dynamic_balance import mdp as ball
from .learned_wait import LearnedWaitAction,SO101LearnedWaitEnvCfg,SO101LearnedWaitPPORunnerCfg
from .tensor_goal_wait import retain_and_slew

class LearnedGoalWaitAction(LearnedWaitAction):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.remembered_goal=torch.zeros_like(self._applied)
    def process_actions(self,actions):
        self._raw[:]=actions
        update=(actions[:,2]>0).float()
        self.gate_changed=(update!=self.update_selected).float();self.update_selected=update
        self.remembered_goal,self.target_delta=retain_and_slew(actions,self.remembered_goal,self._applied,self._env.step_dt)
        self._applied+=self.target_delta
        direction=torch.where(self.target_delta.abs()>math.radians(.015),self.target_delta.sign(),0.)
        self.reversed=((direction*self.last_direction)<0).float()
        self.last_direction=torch.where(direction!=0,direction,self.last_direction)
    def reset(self,env_ids=None):
        super().reset(env_ids)
        if hasattr(self,'remembered_goal'):self.remembered_goal[slice(None) if env_ids is None else env_ids]=0

def observation(env):
    action=env.action_manager.get_term('wrist')
    raw=torch.cat((ball.observation(env),action.remembered_goal),dim=-1)
    return action.sensor.apply(raw,int(env.common_step_counter),env.episode_length_buf==0)

@configclass
class SO101LearnedGoalWaitEnvCfg(SO101LearnedWaitEnvCfg):
    task_version='so101_learned_goal_wait_v9_20261216'
    def __post_init__(self):
        super().__post_init__()
        self.actions.wrist.class_type=LearnedGoalWaitAction
        self.observations.policy.state.func=observation

@configclass
class SO101LearnedGoalWaitPPORunnerCfg(SO101LearnedWaitPPORunnerCfg):
    experiment_name='so101_learned_goal_wait_v9'
