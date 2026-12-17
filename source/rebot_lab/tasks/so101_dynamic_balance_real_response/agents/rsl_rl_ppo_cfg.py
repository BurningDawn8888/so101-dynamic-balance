from isaaclab.utils import configclass
from rebot_lab.tasks.so101_dynamic_balance_robust.agents.rsl_rl_ppo_cfg import SO101DynamicBalanceRobustPPORunnerCfg
@configclass
class SO101RealResponsePPORunnerCfg(SO101DynamicBalanceRobustPPORunnerCfg):
    experiment_name='so101_dynamic_balance_real_response_v2'
    max_iterations=600
