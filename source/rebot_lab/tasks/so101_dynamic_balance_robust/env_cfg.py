"""Separate robust-v1 task: same 48 observations, 2 actions and frozen pose."""
from isaaclab.utils import configclass
from rebot_lab.tasks.so101_dynamic_balance.env_cfg import SO101DynamicBalanceEnvCfg
from . import mdp

@configclass
class SO101DynamicBalanceRobustEnvCfg(SO101DynamicBalanceEnvCfg):
    robust_obs_delay_ms=(0.,50.,100.)
    robust_command_delay_ms=(0.,25.,50.,75.)
    robust_deadband_deg=(0.,.2,.4)
    robust_friction_scales=(.5,1.,2.)
    task_version='so101_dynamic_balance_robust_v1_20261216'
    def __post_init__(self):
        super().__post_init__()
        for name in ('robust_obs_delay_ms','robust_command_delay_ms','robust_deadband_deg','robust_friction_scales'):
            values=getattr(self,name)
            if not values or min(values)<0:raise ValueError(f'Invalid robust choices {name}')
        if min(self.robust_friction_scales)<=0:raise ValueError('Friction scales must be positive')
        self.actions.wrist.class_type=mdp.RobustWristAction
        self.observations.policy.state.func=mdp.observation
        self.events.reset_scene.func=mdp.reset_scene

@configclass
class SO101DynamicBalanceRobustEnvCfg_PLAY(SO101DynamicBalanceRobustEnvCfg):
    def __post_init__(self):
        super().__post_init__();self.scene.num_envs=1
        self.events.reset_scene.params['evaluation']=True
