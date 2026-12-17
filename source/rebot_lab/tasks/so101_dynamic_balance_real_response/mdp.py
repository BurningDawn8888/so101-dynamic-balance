import json,math
from pathlib import Path
import torch
from rebot_lab.tasks.so101_dynamic_balance_robust import mdp as old
from rebot_lab.compat import set_joint_position_target
from rebot_lab.so101_sim_drive import apply_budgeted_gravity_feedforward
from .tensor_response import ResponseFilter

class RealResponseAction(old.RobustWristAction):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.fit=json.loads(Path(env.cfg.response_fit_path).read_text())
        self.response=ResponseFilter(env.num_envs,env.device,env.physics_dt)
        self.response_scale=torch.ones((env.num_envs,2),device=env.device)
    def reset(self,env_ids=None):
        super().reset(env_ids)
        if hasattr(self,'response'):self.response.reset(slice(None) if env_ids is None else env_ids)
    def apply_actions(self):
        sent=self.response.apply(self._applied) if self._env.cfg.response_enabled else self._applied
        self.command.sent=sent;self.command.accepted=self.response.play;self.command.delayed=self.response.delayed
        target=self.ref.clone();target[:,self.ids]+=sent
        set_joint_position_target(self.robot,target)
        self.feedforward_nm,self.feedforward_saturated,self.drive_budget_nm=apply_budgeted_gravity_feedforward(self.robot)

def reset_scene(env,env_ids,evaluation=False):
    old.reset_scene(env,env_ids,evaluation)
    a=env.action_manager.get_term('wrist');ids=torch.arange(env.num_envs,device=env.device)
    if env_ids is not None: ids=ids[env_ids]
    choices=torch.tensor(env.cfg.response_scale_choices,device=env.device)
    scale=choices[torch.randint(len(choices),(len(ids),2),device=env.device)]
    a.response_scale[ids]=scale
    for j,n in enumerate(('wrist_flex','wrist_roll')):
        p=a.fit['joints'][n]
        a.response.width_pos[ids,j]=math.radians(p['positive_width_deg'])*scale[:,j]
        a.response.width_neg[ids,j]=math.radians(p['negative_width_deg'])*scale[:,j]
        a.response.tau[ids,j]=p['tau_s']*scale[:,j]
        a.response.delay_steps[ids,j]=torch.ceil(p['delay_s']*scale[:,j]/env.physics_dt).long()
    if torch.any(a.response.delay_steps>=a.response.capacity):raise ValueError('Response delay exceeds buffer')
    a.response.reset(ids)
