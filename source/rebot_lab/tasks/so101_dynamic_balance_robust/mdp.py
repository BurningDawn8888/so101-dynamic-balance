"""Independent domain-randomized task wrapper; no hardware IO."""
import math
import torch
import warp as wp
from rebot_lab.tasks.so101_dynamic_balance import mdp as base
from rebot_lab.compat import set_joint_position_target
from rebot_lab.so101_sim_drive import apply_budgeted_gravity_feedforward
from .tensor_buffers import CommandBuffer,ObservationBuffer

class RobustWristAction(base.WristAction):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        obs_ms=env.cfg.robust_obs_delay_ms;cmd_ms=env.cfg.robust_command_delay_ms
        self.command=CommandBuffer(env.num_envs,env.device,env.physics_dt,math.ceil(max(cmd_ms)/1000/env.physics_dt-1e-9))
        self.sensor=ObservationBuffer(env.num_envs,env.device,math.ceil(max(obs_ms)/1000/env.step_dt-1e-9))
        self.original_materials=None;self.material_readback={}
        self.friction_scale=torch.ones(env.num_envs,device=env.device)
        self.sampled_obs_delay_ms=torch.zeros(env.num_envs,device=env.device)
        self.sampled_command_delay_ms=torch.zeros(env.num_envs,device=env.device)
        self.sampled_deadband_deg=torch.zeros(env.num_envs,device=env.device)
        self.reset_counts=torch.zeros(env.num_envs,dtype=torch.long,device=env.device)
    def reset(self,env_ids=None):
        super().reset(env_ids)
        if hasattr(self,'command'):
            ids=slice(None) if env_ids is None else env_ids
            self.command.reset(ids);self.sensor.reset(ids)
    def apply_actions(self):
        self.command.apply(self._applied)
        target=self.ref.clone();target[:,self.ids]+=self.command.sent
        set_joint_position_target(self.robot,target)
        self.feedforward_nm,self.feedforward_saturated,self.drive_budget_nm=apply_budgeted_gravity_feedforward(self.robot)

def observation(env):
    action=env.action_manager.get_term('wrist')
    return action.sensor.apply(base.observation(env),int(env.common_step_counter),env.episode_length_buf==0)

def reset_scene(env,env_ids,evaluation=False):
    # Preserve the v1 accepted physical pose and placement semantics exactly.
    base.reset_scene(env,env_ids,evaluation=evaluation)
    ids=torch.arange(env.num_envs,device=env.device)
    if env_ids is not None:ids=ids[env_ids]
    action=env.action_manager.get_term('wrist')
    def sample(values):
        options=torch.tensor(values,device=env.device,dtype=torch.float32)
        return options[torch.randint(len(values),(len(ids),),device=env.device)]
    obs_ms=sample(env.cfg.robust_obs_delay_ms);cmd_ms=sample(env.cfg.robust_command_delay_ms)
    dead=sample(env.cfg.robust_deadband_deg);friction=sample(env.cfg.robust_friction_scales)
    action.sampled_obs_delay_ms[ids]=obs_ms;action.sampled_command_delay_ms[ids]=cmd_ms
    action.sampled_deadband_deg[ids]=dead;action.friction_scale[ids]=friction
    action.sensor.delay_steps[ids]=torch.ceil(obs_ms/1000/env.step_dt-1e-6).long()
    action.command.delay_steps[ids]=torch.ceil(cmd_ms/1000/env.physics_dt-1e-6).long()
    action.command.deadband[ids]=torch.deg2rad(dead)[:,None]
    action.reset_counts[ids]+=1
    action.command.reset(ids);action.sensor.reset(ids)
    # Material access is intentionally reset-only. Always scale cached originals.
    if action.original_materials is None:
        action.original_materials={name:wp.to_torch(env.scene[name].root_view.get_material_properties()).clone() for name in ('robot','ball')}
    cpu_ids=ids.to(device='cpu',dtype=torch.int32).contiguous()
    for name,original in action.original_materials.items():
        view=env.scene[name].root_view
        current=wp.to_torch(view.get_material_properties()).clone()
        wanted=original[cpu_ids].clone();wanted[...,:2]*=friction.to(device=wanted.device)[:,None,None]
        current[cpu_ids]=wanted
        view.set_material_properties(wp.from_torch(current.contiguous(),dtype=wp.float32),wp.from_torch(cpu_ids,dtype=wp.int32))
        actual=wp.to_torch(view.get_material_properties()).clone()
        if not torch.allclose(actual[cpu_ids],wanted,atol=1e-6,rtol=1e-5):raise RuntimeError(f'Robust training {name} friction readback mismatch')
        action.material_readback[name]=actual
