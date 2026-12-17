"""Paired simulation-only robustness audit; never changes task assets or checkpoint."""
import argparse, json, math, sys, hashlib
from pathlib import Path
from datetime import datetime
from collections import deque
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser()
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--profiles',nargs='+',default=['ideal'],choices=['ideal','delay','deadband','friction_low','friction_high','combined','command_only','obs_only'])
p.add_argument('--obs-delay-ms',type=float,default=0.)
p.add_argument('--command-delay-ms',type=float,default=0.)
p.add_argument('--deadband-deg',type=float,default=0.)
p.add_argument('--friction-scale',type=float,default=1.)
p.add_argument('--friction-low',type=float,default=.5)
p.add_argument('--friction-high',type=float,default=1.5)
p.add_argument('--seed',type=int,default=20261216)
p.add_argument('--seconds',type=float,default=20.)
p.add_argument('--num_envs',type=int,default=8)
p.add_argument('--output',type=Path)
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
if min(args.obs_delay_ms,args.command_delay_ms,args.deadband_deg)<0 or min(args.friction_scale,args.friction_low,args.friction_high)<=0: p.error('Delays/deadband must be nonnegative; friction scales positive')
app=AppLauncher(args).app
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'source'))
import torch
import warp as wp
from isaaclab.envs import ManagerBasedRLEnv
from rebot_lab.compat import t,set_joint_position_target
from rebot_lab.so101_sim_drive import apply_budgeted_gravity_feedforward
from rebot_lab.tasks.so101_dynamic_balance.env_cfg import SO101DynamicBalanceEnvCfg
from rebot_lab.tasks.so101_dynamic_balance import mdp

class RobustWrist(mdp.WristAction):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.delay_steps=0;self.deadband=0.;self.queue=deque()
        self.sent=self._applied.clone();self.accepted=self.sent.clone();self.delayed=self.sent.clone()
        self.max_physics_slew=0.;self.max_sent_offset=0.
    def reset(self,env_ids=None):
        super().reset(env_ids)
        if not hasattr(self,'sent'):return
        ids=slice(None) if env_ids is None else env_ids
        for x in [self.sent,self.accepted,self.delayed,*self.queue]:x[ids]=0
    def apply_actions(self):
        self.queue.append(self._applied.clone())
        while len(self.queue)>self.delay_steps+1:self.queue.popleft()
        self.delayed=self.queue[0].clone() if len(self.queue)>self.delay_steps else torch.zeros_like(self.sent)
        change=(self.delayed-self.accepted).abs()>self.deadband
        self.accepted=torch.where(change,self.delayed,self.accepted)
        old=self.sent.clone();step=math.radians(2)*self._env.physics_dt
        self.sent+=(self.accepted-self.sent).clamp(-step,step)
        # Exact ideal path retains the original control-step-held target.
        if self.delay_steps==0 and self.deadband==0:self.sent.copy_(self._applied)
        slew_dt=self._env.step_dt if self.delay_steps==0 and self.deadband==0 else self._env.physics_dt
        self.max_physics_slew=max(self.max_physics_slew,float((self.sent-old).abs().max()/slew_dt))
        self.max_sent_offset=max(self.max_sent_offset,float(self.sent.abs().max()))
        target=self.ref.clone();target[:,self.ids]+=self.sent
        set_joint_position_target(self.robot,target)
        self.feedforward_nm,self.feedforward_saturated,self.drive_budget_nm=apply_budgeted_gravity_feedforward(self.robot)

class DelayedObservation:
    def __init__(self):self.steps=0;self.queue=deque();self.tick=None;self.raw=None;self.received=None
    def clear(self):self.queue.clear();self.tick=None
    def __call__(self,env):
        raw=mdp.observation(env);tick=int(env.common_step_counter)
        if self.tick!=tick:
            self.queue.append(raw[:,:4].clone())
            while len(self.queue)>self.steps+1:self.queue.popleft()
            self.tick=tick
        ids=env.episode_length_buf==0
        for x in self.queue:x[ids]=raw[ids,:4]
        received=raw.clone();received[:,:4]=self.queue[0]
        self.raw=raw.clone();self.received=received.clone()
        return received

OBSERVER=DelayedObservation()
def delayed_observation(env):return OBSERVER(env)

def actor_from_checkpoint(path,device):
    state=torch.load(path,map_location=device,weights_only=False)['actor_state_dict']
    if any('normaliz' in k.lower() and ('mean' in k or 'var' in k) for k in state):raise RuntimeError('Unsupported normalized checkpoint')
    ids=sorted({int(k.split('.')[1]) for k in state if k.startswith('mlp.') and k.endswith('.weight')})
    if not ids:raise RuntimeError('Unsupported actor architecture')
    layers=[]
    for n,i in enumerate(ids):
        w,b=state[f'mlp.{i}.weight'],state[f'mlp.{i}.bias'];layer=torch.nn.Linear(w.shape[1],w.shape[0],device=device)
        layer.weight.data.copy_(w);layer.bias.data.copy_(b);layers.append(layer)
        if n<len(ids)-1:layers.append(torch.nn.ELU())
    return torch.nn.Sequential(*layers).eval()

def material_scale(env,original,scale):
    evidence={}
    for name in ('robot','ball'):
        view=env.scene[name].root_view
        before=original[name];wanted=before.clone();wanted[...,:2]*=scale
        ids=torch.arange(env.num_envs,dtype=torch.int32,device='cpu')
        view.set_material_properties(wp.from_torch(wanted.contiguous(),dtype=wp.float32),wp.from_torch(ids,dtype=wp.int32))
        actual=wp.to_torch(view.get_material_properties()).clone()
        if not torch.allclose(actual,wanted,atol=1e-6,rtol=1e-5):raise RuntimeError(f'{name} material readback mismatch')
        evidence[name]={'original':before.cpu().tolist(),'readback':actual.cpu().tolist(),'readback_matches':True}
    return evidence

@torch.inference_mode()
def main():
    cfg=SO101DynamicBalanceEnvCfg();cfg.scene.num_envs=args.num_envs;cfg.seed=args.seed
    cfg.events.reset_scene.params['evaluation']=True;cfg.episode_length_s=max(args.seconds+1,cfg.episode_length_s)
    cfg.actions.wrist.class_type=RobustWrist
    observer=OBSERVER;cfg.observations.policy.state.func=delayed_observation
    env=ManagerBasedRLEnv(cfg=cfg);actor=actor_from_checkpoint(args.checkpoint,env.device)
    original={n:wp.to_torch(env.scene[n].root_view.get_material_properties()).clone() for n in ('robot','ball')}
    out=args.output or ROOT/'logs/validation'/f'robustness_{datetime.now():%Y%m%d_%H%M%S}';out.mkdir(parents=True,exist_ok=True)
    summaries=[]
    def values(x):return x.detach().cpu().tolist()
    for profile in args.profiles:
        obs_ms=args.obs_delay_ms if profile in ('delay','combined','obs_only') else 0.
        cmd_ms=args.command_delay_ms if profile in ('delay','combined','command_only') else 0.
        dead=args.deadband_deg if profile in ('deadband','combined') else 0.
        friction={'friction_low':args.friction_low,'friction_high':args.friction_high,'combined':args.friction_scale}.get(profile,1.)
        a=env.action_manager.get_term('wrist');a.delay_steps=math.ceil(cmd_ms/1000/env.physics_dt-1e-9);a.deadband=math.radians(dead);a.queue.clear();a.max_physics_slew=0.;a.max_sent_offset=0.
        observer.steps=math.ceil(obs_ms/1000/env.step_dt-1e-9);observer.clear()
        materials=material_scale(env,original,friction)
        obs,_=env.reset(seed=args.seed);dt=env.step_dt;n=env.num_envs
        alive=torch.ones(n,dtype=torch.bool,device=env.device);failure=torch.full((n,),-1.,device=env.device)
        stable=torch.zeros(n,device=env.device);success=torch.zeros_like(alive);max_speed=0.;velocity_peak=None
        dest=out/profile;dest.mkdir(exist_ok=True)
        with (dest/'frames.jsonl').open('w',encoding='utf-8') as f,torch.inference_mode():
            for k in range(round(args.seconds/dt)):
                input_obs=obs['policy'].clone();raw=observer.raw.clone();received=observer.received.clone();action=actor(input_obs)
                obs,reward,term,trunc,_=env.step(action)
                newly=alive&(term|trunc);failure[newly]=(k+1)*dt;alive &= ~(term|trunc)
                pos=mdp.ball_position(env);vel=mdp.ball_velocity(env)
                if not all(torch.isfinite(x).all() for x in (pos,vel,obs['policy'],reward,a.sent)):raise RuntimeError('Nonfinite audit state')
                good=(pos[:,:2].norm(dim=1)<=.01)&(vel[:,:2].norm(dim=1)<=.015)&alive
                stable=torch.where(good,stable+dt,torch.zeros_like(stable));success|=stable>=1.
                joint_velocity=torch.rad2deg(t(env.scene['robot'].data.joint_vel))
                current_speed=float(t(env.scene['robot'].data.joint_vel).abs().max())
                if current_speed>max_speed:
                    max_speed=current_speed
                    flat=int(joint_velocity.abs().argmax());eid,jid=divmod(flat,joint_velocity.shape[1])
                    target=a.ref.clone();target[:,a.ids]+=a.sent
                    velocity_peak={'time_s':(k+1)*dt,'env_id':eid,'joint_id':jid,'joint_name':a.robot.joint_names[jid],'velocity_deg_s':float(joint_velocity[eid,jid]),'position_deg':float(torch.rad2deg(t(a.robot.data.joint_pos))[eid,jid]),'target_deg':float(torch.rad2deg(target)[eid,jid]),'alive_first_episode':bool(alive[eid]),'post_auto_reset':bool((term|trunc)[eid])}
                row={'joint_velocity_deg_s':values(joint_velocity),'time_s':(k+1)*dt,'observation_time_s':k*dt,'raw_observation':values(raw),'received_observation':values(received),'policy_input_history':values(input_obs),'policy_action':values(action),'ball_position_m':values(pos),'ball_velocity_m_s':values(vel),'alive_first_episode':values(alive),'terminated':values(term),'truncated':values(trunc),'post_auto_reset':values(term|trunc),'requested_wrist_offset_deg':values(torch.rad2deg(a.processed_actions)),'delayed_wrist_offset_deg':values(torch.rad2deg(a.delayed)),'accepted_wrist_offset_deg':values(torch.rad2deg(a.accepted)),'sent_wrist_offset_deg':values(torch.rad2deg(a.sent)),'applied_offset_deg':values(torch.rad2deg(a.sent)),'joint_deg':values(torch.rad2deg(t(env.scene['robot'].data.joint_pos))),'joint_names':a.robot.joint_names,'joint_target_deg':values(torch.rad2deg(a.ref+torch.nn.functional.one_hot(torch.tensor(a.ids,device=env.device),num_classes=a.ref.shape[1]).to(a.sent.dtype).T.matmul(a.sent.T).T)),'failure_reason':['ball_lost' if bool(term[i]) else ('timeout' if bool(trunc[i]) else None) for i in range(n)]}
                f.write(json.dumps(row)+'\n')
        result={'profile':profile,'checkpoint':str(args.checkpoint.resolve()),'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'seed':args.seed,'num_envs':n,'seconds':args.seconds,'control_dt':dt,'physics_dt':env.physics_dt,'obs_delay_ms_requested':obs_ms,'obs_delay_ms_effective':observer.steps*dt*1000,'command_delay_ms_requested':cmd_ms,'command_delay_ms_effective':a.delay_steps*env.physics_dt*1000,'deadband_deg':dead,'friction_scale':friction,'materials':materials,'first_episode_lost_fraction':float((~alive).float().mean()),'first_failure_s':values(failure),'ever_stable_one_second_fraction':float(success.float().mean()),'final_stable_one_second_fraction':float((stable>=1).float().mean()),'final_stable_one_second':values(stable>=1),'joint_names':a.robot.joint_names,'max_command_offset_deg':math.degrees(a.max_sent_offset),'max_command_slew_deg_s':math.degrees(a.max_physics_slew),'max_actual_joint_speed_deg_s':math.degrees(max_speed),'actual_velocity_peak_event':velocity_peak,'finite':True,'limits_pass':a.max_sent_offset<=math.radians(5)+1e-5 and a.max_physics_slew<=math.radians(2)+1e-4,'scope':'Synthetic sensitivity audit, not measured servo identification. Coulomb material scaling is not rolling resistance. All robot shapes (including tray) and ball scaled; zero initial velocity paired scenarios. Auto-reset samples excluded from first-episode success.'}
        (dest/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8');summaries.append({k:v for k,v in result.items() if k!='materials'})
        print('ROBUSTNESS',dest,json.dumps(summaries[-1]),flush=True)
    (out/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8');env.close()
    if not all(s['limits_pass'] for s in summaries):raise RuntimeError('Command limits violated')
code=1
try:main();code=0
except Exception:
    import traceback;traceback.print_exc()
finally:app.close(exit_code=code)
