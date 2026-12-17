"""Isaac Lab articulation config for the official SO-101 follower URDF.

Import only after the Isaac Sim application has launched.
"""
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from . import so101_spec as spec
from .compat import ISAACLAB3


def _actuator(names):
    effort_key, velocity_key = (("joint_effort_limit", "joint_velocity_limit") if ISAACLAB3
                                else ("effort_limit_sim", "velocity_limit_sim"))
    return ImplicitActuatorCfg(
        joint_names_expr=[f"^{name}$" for name in names],
        stiffness={name: spec.IMPORT_TEST_STIFFNESS[name] for name in names},
        damping={name: spec.IMPORT_TEST_DAMPING[name] for name in names},
        armature=0.0, friction=0.0,
        **{effort_key: {name: spec.IMPORT_TEST_EFFORT[name] for name in names},
           velocity_key: {name: spec.IMPORT_TEST_VELOCITY[name] for name in names}},
    )


def make_so101_cfg(urdf_path=spec.URDF_PATH):
    """Fixed-base SO-101 config for asset validation, not motor identification."""
    spawn = sim_utils.UrdfFileCfg(
        asset_path=str(urdf_path), fix_base=not ISAACLAB3,
        merge_fixed_joints=False, self_collision=False,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)),
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=2.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=1),
    )
    if ISAACLAB3:
        from isaaclab_physx.sim.schemas import PhysxArticulationCfg
        spawn.articulation_props = [PhysxArticulationCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=1)]
        spawn.fix_root_link = True
    else:
        spawn.make_instanceable = True
    return ArticulationCfg(
        spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0), joint_pos=spec.DEFAULT_JOINT_POS,
            joint_vel={name: 0.0 for name in spec.JOINT_NAMES}),
        actuators={"arm": _actuator(spec.ARM_JOINT_NAMES), "gripper": _actuator(("gripper",))},
        soft_joint_pos_limit_factor=1.0,
    )


SO101_CFG = make_so101_cfg()
SO101_PADDLE_CFG = make_so101_cfg(spec.PADDLE_PROTO_URDF)
SO101_PADDLE_CFG.init_state.joint_pos["gripper"] = spec.PADDLE_GRIPPER_CLOSED

