"""Version 1 dynamic wrist task; SI units and tray-relative states."""
import math
import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from rebot_lab.compat import t, write_joint_state, write_root_state, set_joint_position_target, QUAT_XYZW
from rebot_lab.so101_sim_drive import apply_budgeted_gravity_feedforward

def _tray(env):
    robot=env.scene['robot'];i=robot.body_names.index('paddle')
    return robot,i,t(robot.data.body_pos_w)[:,i],t(robot.data.body_quat_w)[:,i]

def ball_position(env):
    _,_,p,q=_tray(env)
    return quat_apply_inverse(q,t(env.scene['ball'].data.root_pos_w)-p)

def ball_velocity(env):
    r,i,p,q=_tray(env);b=env.scene['ball']
    rel=t(b.data.root_pos_w)-p
    v=t(b.data.root_lin_vel_w)-t(r.data.body_lin_vel_w)[:,i]-torch.cross(t(r.data.body_ang_vel_w)[:,i],rel,dim=-1)
    return quat_apply_inverse(q,v)

def tilt(env):
    _,_,_,q=_tray(env)
    z=torch.zeros((env.num_envs,3),device=env.device);z[:,2]=1
    return torch.acos(quat_apply(q,z)[:,2].clamp(-1,1))

class WristAction(ActionTerm):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.robot=env.scene['robot']
        self.ids=[self.robot.joint_names.index(n) for n in ('wrist_flex','wrist_roll')]
        self.ref=t(self.robot.data.default_joint_pos).clone()
        self._raw=torch.zeros((env.num_envs,2),device=env.device)
        self._applied=self._raw.clone()
    @property
    def action_dim(self): return 2
    @property
    def raw_actions(self): return self._raw
    @property
    def processed_actions(self): return self._applied
    def process_actions(self,actions):
        self._raw[:]=actions
        goal=actions.clamp(-1,1)*math.radians(5)
        step=math.radians(2)*self._env.step_dt
        self._applied+=(goal-self._applied).clamp(-step,step)
    def apply_actions(self):
        target=self.ref.clone();target[:,self.ids]+=self._applied
        set_joint_position_target(self.robot,target)
        self.feedforward_nm,self.feedforward_saturated,self.drive_budget_nm=apply_budgeted_gravity_feedforward(self.robot)
    def reset(self,env_ids=None):
        ids=slice(None) if env_ids is None else env_ids
        self._raw[ids]=0;self._applied[ids]=0

@configclass
class WristActionCfg(ActionTermCfg):
    class_type:type=WristAction
    asset_name:str='robot'

def observation(env):
    a=env.action_manager.get_term('wrist');r=env.scene['robot']
    return torch.cat((ball_position(env)[:,:2],ball_velocity(env)[:,:2],
        t(r.data.joint_pos)[:,a.ids]-a.ref[:,a.ids],t(r.data.joint_vel)[:,a.ids],
        a.processed_actions,torch.zeros((env.num_envs,1),device=env.device),
        torch.ones((env.num_envs,1),device=env.device)),dim=-1)

def centering(env):
    d=ball_position(env)[:,:2].norm(dim=-1)
    return torch.exp(-d/.035)

def settled(env):
    d=ball_position(env)[:,:2].norm(dim=-1);v=ball_velocity(env)[:,:2].norm(dim=-1)
    return torch.exp(-(d/.015)**2-(v/.025)**2)

def speed_cost(env):
    return ball_velocity(env)[:,:2].square().sum(-1)

def lost(env):
    p=ball_position(env)
    # Rim touch is allowed. Ball is lost only after its footprint clears the
    # physical tray, or its centre falls below the bottom surface.
    return (p[:,:2].abs().amax(-1)>.115)|(p[:,2]<-.025)|(~torch.isfinite(p).all(-1))

def reset_scene(env,env_ids,evaluation=False):
    all_ids=torch.arange(env.num_envs,device=env.device)
    ids=all_ids if env_ids is None else (all_ids[env_ids] if isinstance(env_ids,slice) else torch.as_tensor(env_ids,device=env.device,dtype=torch.long))
    r=env.scene['robot'];q=t(r.data.default_joint_pos)[ids].clone()
    write_joint_state(r,q,torch.zeros_like(q),env_ids=ids)
    set_joint_position_target(r,q,env_ids=ids)
    # Initial tray transform comes from independently computed frozen FK,
    # avoiding stale body buffers between reset and the first physics step.
    R=torch.tensor(env.cfg.reference_tray_rotation,device=env.device,dtype=q.dtype)
    p=torch.tensor(env.cfg.reference_tray_position,device=env.device,dtype=q.dtype)
    # Initial placement only; these bounds never terminate a rolling episode.
    # Geometry review found real finger intrusion at x=-8 mm, but centre clear.
    points=torch.tensor([[0,0],[.035,0],[.005,.04],[.005,-.04],
        [.03,.03],[.03,-.03],[.055,0],[.055,.04]],device=env.device)
    if evaluation:
        xy=points[ids%len(points)]
    else:
        # Keep free starts away from the real upper finger. Centre remains an
        # explicit evaluation scenario. Jitter clearance is separately checked.
        train_points=points[1:6]
        xy=train_points[torch.randint(len(train_points),(len(ids),),device=env.device)].clone()
        xy+=(torch.rand_like(xy)*2-1)*.002
    local=torch.zeros((len(ids),3),device=env.device);local[:,:2]=xy;local[:,2]=.0215
    b=env.scene['ball'];state=torch.zeros((len(ids),13),device=env.device,dtype=q.dtype)
    state[:,6 if QUAT_XYZW else 3]=1.0
    state[:,:3]=local@R.T+p+t(env.scene.env_origins)[ids]
    state[:,7:]=0
    write_root_state(b,state,env_ids=ids)
