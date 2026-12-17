"""Stage 6: tilt the tray smoothly so a ping-pong ball rolls back to its centre."""
import numpy as np
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas.schemas_cfg import CollisionPropertiesCfg, MassPropertiesCfg, RigidBodyPropertiesCfg
from isaaclab.sim.spawners.materials import PreviewSurfaceCfg, RigidBodyMaterialCfg
from isaaclab.utils import configclass

from rebot_lab import mdp, so101_spec as spec
from rebot_lab.tasks.so101_paddle_level.so101_paddle_level_env_cfg import (
    CommandsCfg, RewardsCfg as LevelRewardsCfg, SO101PaddleLevelEnvCfg,
)
from rebot_lab.tasks.so101_paddle_reach.so101_paddle_reach_env_cfg import ARM, PADDLE, SceneCfg as ReachSceneCfg

BALL = SceneEntityCfg("ball")
HOME = (0.41136147, 0.0, 0.22646989)
BALL_RADIUS = 0.020


@configclass
class SceneCfg(ReachSceneCfg):
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(HOME[0], HOME[1], HOME[2] + BALL_RADIUS + 0.001)),
        spawn=sim_utils.SphereCfg(
            radius=BALL_RADIUS,
            mass_props=MassPropertiesCfg(mass=0.0027),
            rigid_props=RigidBodyPropertiesCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=4,
                max_depenetration_velocity=2.0, linear_damping=0.05, angular_damping=0.02,
                disable_gravity=False,
            ),
            collision_props=CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.002, rest_offset=0.0),
            physics_material=RigidBodyMaterialCfg(
                static_friction=0.25, dynamic_friction=0.20, restitution=0.05,
                friction_combine_mode="average", restitution_combine_mode="max",
            ),
            visual_material=PreviewSurfaceCfg(diffuse_color=(1.0, 0.55, 0.05)),
        ),
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # 21 dims, matching Stage 5 so its checkpoint can initialize this policy.
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ARM})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": ARM})
        ball_position = ObsTerm(func=mdp.ball_pos_paddle, params={"paddle_cfg": PADDLE, "ball_cfg": BALL})
        ball_velocity = ObsTerm(func=mdp.ball_vel_paddle, params={"paddle_cfg": PADDLE, "ball_cfg": BALL})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_arm = EventTerm(
        func=mdp.reset_joints_by_offset, mode="reset",
        params={"asset_cfg": ARM, "position_range": (-0.02, 0.02), "velocity_range": (0.0, 0.0)},
    )
    reset_ball = EventTerm(
        func=mdp.reset_ball_on_tray, mode="reset",
        params={"home": HOME, "radius": BALL_RADIUS, "xy_range": 0.045, "ball_cfg": BALL},
    )


@configclass
class RewardsCfg(LevelRewardsCfg):
    centered = RewTerm(
        func=mdp.ball_centered_tanh, weight=5.0,
        params={"std": 0.025, "paddle_cfg": PADDLE, "ball_cfg": BALL},
    )
    center_distance = RewTerm(
        func=mdp.ball_center_distance, weight=-2.0, params={"paddle_cfg": PADDLE, "ball_cfg": BALL},
    )
    ball_speed = RewTerm(
        func=mdp.ball_planar_speed, weight=-0.2, params={"paddle_cfg": PADDLE, "ball_cfg": BALL},
    )
    # Permit small intentional tilts; still discourage violent motion.
    tilt_error = RewTerm(func=mdp.paddle_tilt_error, weight=-0.15, params={"asset_cfg": PADDLE})
    tilt_fine = RewTerm(func=mdp.paddle_tilt_tanh, weight=0.5,
                        params={"asset_cfg": PADDLE, "std": 0.05236})
    paddle_angular_velocity = RewTerm(
        func=mdp.paddle_angular_velocity_l2, weight=-0.08, params={"asset_cfg": PADDLE}
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    ball_lost = DoneTerm(
        func=mdp.ball_out_of_tray,
        params={"half_extent": 0.095, "paddle_cfg": PADDLE, "ball_cfg": BALL},
    )


@configclass
class SO101BallCenterEnvCfg(SO101PaddleLevelEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=1024, env_spacing=1.0)
    observations: ObservationsCfg = ObservationsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 8.0


@configclass
class SO101BallCenterEnvCfg_PLAY(SO101BallCenterEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.scene.env_spacing = 0.8


@configclass
class SO101BallCenterEnvCfg_REAL_PLAY(SO101BallCenterEnvCfg_PLAY):
    """Visual replay with the confirmed real J1-J5 pose and fixed J6."""
    def __post_init__(self):
        super().__post_init__()
        measured_arm = {
            "shoulder_pan": np.deg2rad(3.25),
            "shoulder_lift": np.deg2rad(-47.0),
            "elbow_flex": np.deg2rad(46.0),
            "wrist_flex": np.deg2rad(14.0),
            "wrist_roll": np.deg2rad(88.7),
        }
        self.scene.robot.init_state.joint_pos.update(measured_arm)
        self.scene.robot.init_state.joint_pos["gripper"] = spec.PADDLE_GRIPPER_CLOSED
        self.events.reset_arm.params["position_range"] = (0.0, 0.0)
        self.scene.num_envs = 1
        self.scene.env_spacing = 1.0
