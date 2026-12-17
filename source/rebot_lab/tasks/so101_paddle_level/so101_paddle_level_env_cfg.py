"""Stage 5: hold the 170 mm tray at a fixed safe home pose and keep it level and still."""
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from rebot_lab import mdp
from rebot_lab.tasks.so101_paddle_reach.so101_paddle_reach_env_cfg import (
    ARM, PADDLE, CommandsCfg as ReachCommandsCfg, RewardsCfg as ReachRewardsCfg,
    SO101PaddleReachEnvCfg, SO101PaddleReachEnvCfg_PLAY,
)


@configclass
class CommandsCfg(ReachCommandsCfg):
    def __post_init__(self):
        # Fixed verified home centre: no target hopping in the leveling stage.
        self.paddle_position.resampling_time_range = (1000.0, 1000.0)
        self.paddle_position.ranges.pos_x = (0.41136147, 0.41136147)
        self.paddle_position.ranges.pos_y = (0.0, 0.0)
        self.paddle_position.ranges.pos_z = (0.22646989, 0.22646989)


@configclass
class RewardsCfg(ReachRewardsCfg):
    position_error = RewTerm(
        func=mdp.ee_position_error, weight=-0.25,
        params={"asset_cfg": PADDLE, "command_name": "paddle_position"},
    )
    position_fine = RewTerm(
        func=mdp.ee_position_tanh, weight=0.5,
        params={"asset_cfg": PADDLE, "std": 0.03, "command_name": "paddle_position"},
    )
    position_very_fine = RewTerm(
        func=mdp.ee_position_tanh, weight=0.25,
        params={"asset_cfg": PADDLE, "std": 0.01, "command_name": "paddle_position"},
    )
    tilt_error = RewTerm(func=mdp.paddle_tilt_error, weight=-1.0, params={"asset_cfg": PADDLE})
    tilt_fine = RewTerm(func=mdp.paddle_tilt_tanh, weight=4.0,
                        params={"asset_cfg": PADDLE, "std": 0.0174533})
    paddle_angular_velocity = RewTerm(
        func=mdp.paddle_angular_velocity_l2, weight=-0.05, params={"asset_cfg": PADDLE}
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.03)
    arm_velocity = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-3, params={"asset_cfg": ARM})
    arm_acceleration = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-5, params={"asset_cfg": ARM})


@configclass
class SO101PaddleLevelEnvCfg(SO101PaddleReachEnvCfg):
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()


@configclass
class SO101PaddleLevelEnvCfg_PLAY(SO101PaddleLevelEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.scene.env_spacing = 0.8
