from pathlib import Path
from isaaclab.utils import configclass
from rebot_lab.tasks.so101_dynamic_balance_robust.env_cfg import SO101DynamicBalanceRobustEnvCfg
from . import mdp

@configclass
class SO101RealResponseEnvCfg(SO101DynamicBalanceRobustEnvCfg):
    response_fit_path=str(Path(__file__).resolve().parents[4]/'output/real_actuator_fit_20261216/fit.json')
    response_scale_choices=(.8,1.,1.2)
    response_enabled=True
    task_version='so101_real_response_v2_20261216'
    robust_command_delay_ms=(0.,)
    robust_deadband_deg=(0.,)
    def __post_init__(self):
        super().__post_init__()
        self.actions.wrist.class_type=mdp.RealResponseAction
        self.events.reset_scene.func=mdp.reset_scene

@configclass
class SO101RealResponseEnvCfg_PLAY(SO101RealResponseEnvCfg):
    def __post_init__(self):
        super().__post_init__();self.scene.num_envs=1
        self.events.reset_scene.params['evaluation']=True
