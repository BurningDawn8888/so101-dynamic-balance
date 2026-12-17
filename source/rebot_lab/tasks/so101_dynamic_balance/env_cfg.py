"""Independent two-wrist dynamic centering baseline; no old leveling rewards."""
import os,json,math
from pathlib import Path
import isaaclab.sim as sim
from isaaclab.assets import AssetBaseCfg,RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as Group,ObservationTermCfg as Obs,RewardTermCfg as Reward,TerminationTermCfg as Done,EventTermCfg as Event
from isaaclab.utils import configclass
from isaaclab.envs import mdp as builtin
from rebot_lab.so101_assets import make_so101_cfg
from rebot_lab import so101_spec as spec
from rebot_lab.urdf_fk import UrdfChain
from . import mdp

ROOT=Path(__file__).resolve().parents[4]
REFERENCE=ROOT/'docs/so101_ab/accepted_static_20261216/static_review.json'
REF=json.loads(REFERENCE.read_text())
URDF=Path(os.environ.get('SO101_DYNAMIC_URDF',str(ROOT/'assets/so101/contact_v1/so101_contact_v1.urdf')))
Q={n:math.radians(v) for n,v in REF['sim_reference_deg'].items()}
Q['gripper']=spec.PADDLE_GRIPPER_CLOSED
# Reference FK uses the frozen visual geometry until the collision-only asset exists.
chain=UrdfChain(spec.PADDLE_PROTO_URDF,'paddle')
TRAY=chain.fk([Q[n] for n in chain.joint_names])

@configclass
class SceneCfg(InteractiveSceneCfg):
    robot=make_so101_cfg(URDF).replace(prim_path='{ENV_REGEX_NS}/Robot')
    robot.init_state.joint_pos=Q.copy()
    ball=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Ball',
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(TRAY[:3,3]+TRAY[:3,2]*.0215)),
        spawn=sim.SphereCfg(radius=.02,mass_props=sim.MassPropertiesCfg(mass=.0027),
            rigid_props=sim.RigidBodyPropertiesCfg(max_depenetration_velocity=1.,linear_damping=.02,angular_damping=.02),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
            physics_material=sim.RigidBodyMaterialCfg(static_friction=.25,dynamic_friction=.20,restitution=.05),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(1.,.4,.02))))
    light=AssetBaseCfg(prim_path='/World/Light',spawn=sim.DomeLightCfg(intensity=1800))

@configclass
class ActionsCfg:
    wrist=mdp.WristActionCfg()

@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(Group):
        state=Obs(func=mdp.observation)
        def __post_init__(self):
            self.enable_corruption=False;self.concatenate_terms=True
            self.history_length=4;self.flatten_history_dim=True
    policy=PolicyCfg()

@configclass
class RewardsCfg:
    center=Reward(func=mdp.centering,weight=2.)
    settle=Reward(func=mdp.settled,weight=3.)
    speed=Reward(func=mdp.speed_cost,weight=-.5)
    action_rate=Reward(func=builtin.action_rate_l2,weight=-.005)
    lost=Reward(func=mdp.lost,weight=-10.)

@configclass
class EventsCfg:
    reset_scene=Event(func=mdp.reset_scene,mode='reset',params={'evaluation':False})

@configclass
class TerminationsCfg:
    time_out=Done(func=builtin.time_out,time_out=True)
    ball_lost=Done(func=mdp.lost)

@configclass
class SO101DynamicBalanceEnvCfg(ManagerBasedRLEnvCfg):
    scene=SceneCfg(num_envs=256,env_spacing=1.)
    observations=ObservationsCfg()
    actions=ActionsCfg()
    events=EventsCfg()
    rewards=RewardsCfg()
    terminations=TerminationsCfg()
    commands=None
    reference_tray_position=TRAY[:3,3].tolist()
    reference_tray_rotation=TRAY[:3,:3].tolist()
    task_version='so101_dynamic_balance_v1_20261216'
    def __post_init__(self):
        self.sim.dt=1/120;self.decimation=6;self.sim.render_interval=6
        self.episode_length_s=20.
        self.viewer.eye=(.65,.65,.45);self.viewer.lookat=(.17,0,.16)

@configclass
class SO101DynamicBalanceEnvCfg_PLAY(SO101DynamicBalanceEnvCfg):
    def __post_init__(self):
        super().__post_init__();self.scene.num_envs=1
        self.events.reset_scene.params['evaluation']=True
