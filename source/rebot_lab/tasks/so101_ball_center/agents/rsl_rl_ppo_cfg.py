from isaaclab.utils import configclass
from rebot_lab.tasks.so101_paddle_level.agents.rsl_rl_ppo_cfg import SO101PaddleLevelPPORunnerCfg


@configclass
class SO101BallCenterPPORunnerCfg(SO101PaddleLevelPPORunnerCfg):
    max_iterations = 1000
    save_interval = 50
    experiment_name = "so101_ball_center"
