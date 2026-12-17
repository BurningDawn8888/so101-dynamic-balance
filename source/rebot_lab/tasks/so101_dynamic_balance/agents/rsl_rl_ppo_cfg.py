from isaaclab.utils import configclass
from rebot_lab.tasks.so101_paddle_reach.agents.rsl_rl_ppo_cfg import SO101PaddleReachPPORunnerCfg

@configclass
class SO101DynamicBalancePPORunnerCfg(SO101PaddleReachPPORunnerCfg):
    experiment_name='so101_dynamic_balance_v1'
    max_iterations=1000
    num_steps_per_env=32
    save_interval=50
    resume=False
