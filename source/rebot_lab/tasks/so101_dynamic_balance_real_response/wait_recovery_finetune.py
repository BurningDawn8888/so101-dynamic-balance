"""V10: preserve learned goal waiting while prioritizing recovery over update economy."""
from isaaclab.utils import configclass
from .learned_goal_wait import SO101LearnedGoalWaitEnvCfg,SO101LearnedGoalWaitPPORunnerCfg

@configclass
class SO101WaitRecoveryEnvCfg(SO101LearnedGoalWaitEnvCfg):
    task_version='so101_wait_recovery_v10_20261216'
    def __post_init__(self):
        super().__post_init__()
        self.rewards.center.weight=4.
        self.rewards.speed.weight=-1.2
        self.rewards.update.weight=-.25

@configclass
class SO101WaitRecoveryPPORunnerCfg(SO101LearnedGoalWaitPPORunnerCfg):
    experiment_name='so101_wait_recovery_v10'
    max_iterations=200
