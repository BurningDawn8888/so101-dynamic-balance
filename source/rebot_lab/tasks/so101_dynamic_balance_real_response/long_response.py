"""V5: long episodes, cross-run J5 response, frozen accepted pose/assets."""
import json
from pathlib import Path
import torch
from isaaclab.utils import configclass
from rebot_lab.compat import t, write_root_state, QUAT_XYZW
from . import mdp
from .settling import SO101SettlingEnvCfg, SO101SettlingPPORunnerCfg
from .long_response_data import TRAIN_STARTS, EXTENDED_STARTS, assign_j5, initialize_zero_consistent_history

class LongResponseAction(mdp.RealResponseAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.long_fit = json.loads(Path(env.cfg.long_response_fit_path).read_text())
        self.sampled_j5_blend = torch.zeros(env.num_envs, device=env.device)
        self.initial_held_offset = torch.zeros((env.num_envs, 2), device=env.device)

def reset_long_scene(env, env_ids, evaluation=False):
    mdp.reset_scene(env, env_ids, evaluation)
    ids = torch.arange(env.num_envs, device=env.device)
    if env_ids is not None:
        ids = ids[env_ids]
    action = env.action_manager.get_term('wrist')
    choices = torch.tensor(env.cfg.j5_response_blends, device=env.device)
    blend = choices[torch.randint(len(choices), (len(ids),), device=env.device)]
    action.sampled_j5_blend[ids] = blend
    assign_j5(action.response, ids, action.fit['joints']['wrist_roll'],
              action.long_fit['joints']['wrist_roll'], blend,
              action.response_scale[ids, 1], env.physics_dt)
    if env.cfg.randomize_held_history:
        action.initial_held_offset[ids] = initialize_zero_consistent_history(
            action.response, ids, torch.rand((len(ids), 2), device=env.device))
    else:
        action.response.reset(ids)
        action.initial_held_offset[ids] = 0
    points = torch.tensor(EXTENDED_STARTS if evaluation else TRAIN_STARTS, device=env.device)
    xy = points[ids % len(points)] if evaluation else points[
        torch.randint(len(points), (len(ids),), device=env.device)]
    local = torch.zeros((len(ids), 3), device=env.device)
    local[:, :2] = xy
    local[:, 2] = .0215
    rotation = torch.tensor(env.cfg.reference_tray_rotation, device=env.device)
    position = torch.tensor(env.cfg.reference_tray_position, device=env.device)
    state = torch.zeros((len(ids), 13), device=env.device)
    state[:, 6 if QUAT_XYZW else 3] = 1.
    state[:, :3] = local @ rotation.T + position + t(env.scene.env_origins)[ids]
    write_root_state(env.scene['ball'], state, env_ids=ids)

@configclass
class SO101LongResponseEnvCfg(SO101SettlingEnvCfg):
    task_version = 'so101_long_response_v5_20261216'
    long_response_fit_path = str(Path(__file__).resolve().parents[4] /
        'output/long_real_actuator_fit_20261216/fit.json')
    j5_response_blends = (0., .5, 1.)
    randomize_held_history = True
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 30.
        self.actions.wrist.class_type = LongResponseAction
        self.events.reset_scene.func = reset_long_scene

@configclass
class SO101LongResponseEnvCfg_PLAY(SO101LongResponseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.events.reset_scene.params['evaluation'] = True

@configclass
class SO101LongResponsePPORunnerCfg(SO101SettlingPPORunnerCfg):
    experiment_name = 'so101_long_response_v5'
    max_iterations = 600
