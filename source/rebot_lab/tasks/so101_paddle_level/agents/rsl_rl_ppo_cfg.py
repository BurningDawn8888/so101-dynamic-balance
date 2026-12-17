from isaaclab.utils import configclass
from rebot_lab.tasks.so101_paddle_reach.agents.rsl_rl_ppo_cfg import SO101PaddleReachPPORunnerCfg


@configclass
class SO101PaddleLevelPPORunnerCfg(SO101PaddleReachPPORunnerCfg):
    max_iterations = 500
    save_interval = 50
    experiment_name = "so101_paddle_level"
