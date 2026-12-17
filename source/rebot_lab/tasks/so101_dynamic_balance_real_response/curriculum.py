"""Centre-hold and far-start curriculum; frozen robot geometry and response."""
import torch
from isaaclab.utils import configclass
from rebot_lab.compat import t, write_root_state, QUAT_XYZW
from . import mdp
from .settling import SO101SettlingEnvCfg, SO101SettlingPPORunnerCfg

def reset_curriculum(env,env_ids,evaluation=False):
    mdp.reset_scene(env,env_ids,evaluation)
    if evaluation:
        return
    ids=torch.arange(env.num_envs,device=env.device)
    if env_ids is not None: ids=ids[env_ids]
    # Only exact starts already covered by the independent collision probes.
    # Three centre entries give a 30% centre-hold curriculum, no centre jitter.
    points=torch.tensor([[0.,0.],[0.,0.],[0.,0.],[.035,0.],[.005,.04],
                         [.005,-.04],[.03,.03],[.03,-.03],[.055,0.],[.055,.04]],device=env.device)
    xy=points[torch.randint(len(points),(len(ids),),device=env.device)]
    local=torch.zeros((len(ids),3),device=env.device);local[:,:2]=xy;local[:,2]=.0215
    rotation=torch.tensor(env.cfg.reference_tray_rotation,device=env.device)
    position=torch.tensor(env.cfg.reference_tray_position,device=env.device)
    state=torch.zeros((len(ids),13),device=env.device)
    state[:,6 if QUAT_XYZW else 3]=1.
    state[:,:3]=local@rotation.T+position+t(env.scene.env_origins)[ids]
    write_root_state(env.scene['ball'],state,env_ids=ids)

@configclass
class SO101CenterCurriculumEnvCfg(SO101SettlingEnvCfg):
    task_version='so101_center_curriculum_v4_20261216'
    def __post_init__(self):
        super().__post_init__()
        self.events.reset_scene.func=reset_curriculum

@configclass
class SO101CenterCurriculumPPORunnerCfg(SO101SettlingPPORunnerCfg):
    experiment_name='so101_center_curriculum_v4'
    max_iterations=400
