from isaaclab.utils import configclass
from rebot_lab.tasks.so101_dynamic_balance.agents.rsl_rl_ppo_cfg import SO101DynamicBalancePPORunnerCfg

@configclass
class SO101DynamicBalanceRobustPPORunnerCfg(SO101DynamicBalancePPORunnerCfg):
    experiment_name='so101_dynamic_balance_robust_v1'
    max_iterations=600
    resume=False

    def __post_init__(self):
        self.algorithm.learning_rate=3e-4
