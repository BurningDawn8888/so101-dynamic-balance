"""Minimal position-only reach task for the five arm joints of SO-101."""
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from rebot_lab import mdp, so101_spec as spec
from rebot_lab.so101_assets import SO101_CFG

R = spec.REACH
ARM = SceneEntityCfg("robot", joint_names=list(spec.ARM_JOINT_NAMES), preserve_order=True)
EE = SceneEntityCfg("robot", body_names=[spec.EE_LINK])


@configclass
class SO101ReachSceneCfg(InteractiveSceneCfg):
    # No GroundPlaneCfg here: Isaac Lab 3's checkerboard plane is a remote USD.
    # The arm is fixed-base and this minimal reach task has no falling objects, so
    # omitting it keeps training fully offline without changing the dynamics.
    robot: ArticulationCfg = SO101_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot", soft_joint_pos_limit_factor=R.SAFE_LIMIT_FACTOR
    )
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.8, 0.8, 0.8), intensity=2200.0)
    )


@configclass
class CommandsCfg:
    ee_position = mdp.UniformPoseCommandCfg(
        asset_name="robot", body_name=spec.EE_LINK,
        resampling_time_range=(R.RESAMPLE_S, R.RESAMPLE_S), debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=R.TARGET_X, pos_y=R.TARGET_Y, pos_z=R.TARGET_Z,
            roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0),
        ),
    )


@configclass
class ActionsCfg:
    arm_action = mdp.EMAJointPositionToLimitsActionCfg(
        asset_name="robot", joint_names=list(spec.ARM_JOINT_NAMES), preserve_order=True,
        scale=1.0, rescale_to_limits=True, alpha=R.EMA_ALPHA,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ARM})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": ARM})
        target_position = ObsTerm(func=mdp.position_command, params={"command_name": "ee_position"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_arm = EventTerm(
        func=mdp.reset_joints_by_offset, mode="reset",
        params={
            "asset_cfg": ARM,
            "position_range": (-R.RESET_RANGE, R.RESET_RANGE),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class RewardsCfg:
    position_error = RewTerm(
        func=mdp.ee_position_error, weight=-1.0,
        params={"asset_cfg": EE, "command_name": "ee_position"},
    )
    position_fine = RewTerm(
        func=mdp.ee_position_tanh, weight=1.0,
        params={"asset_cfg": EE, "std": 0.05, "command_name": "ee_position"},
    )
    position_very_fine = RewTerm(
        func=mdp.ee_position_tanh, weight=2.0,
        params={"asset_cfg": EE, "std": 0.02, "command_name": "ee_position"},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.002)
    arm_velocity = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-4, params={"asset_cfg": ARM})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class SO101ReachEnvCfg(ManagerBasedRLEnvCfg):
    scene: SO101ReachSceneCfg = SO101ReachSceneCfg(num_envs=1024, env_spacing=1.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.sim.dt = spec.SIM_DT
        self.decimation = R.DECIMATION
        self.sim.render_interval = self.decimation
        self.episode_length_s = R.EPISODE_S
        self.viewer.eye = (0.75, 0.75, 0.55)
        self.viewer.lookat = (0.25, 0.0, 0.22)


@configclass
class SO101ReachEnvCfg_PLAY(SO101ReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 0.8
