"""Paired dynamic evaluation: nonzero initial velocity, kicks at 8 and 18 s."""
import argparse,json,sys,hashlib,math
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser()
p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--baseline',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--policies',nargs='+',choices=['baseline','candidate','hold','force_update','sampled_gate'],default=['baseline','candidate','hold'])
p.add_argument('--gate-seed',type=int,default=20261218)
p.add_argument('--candidate-mode',choices=['v7','learned-wait','goal-wait','soft-goal-wait'],default='v7')
p.add_argument('--profiles',nargs='+',choices=['nominal','stress'],default=['nominal','stress'])
AppLauncher.add_app_launcher_args(p);args=p.parse_args();app=AppLauncher(args).app
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'source'));sys.path.insert(0,str(ROOT/'real'))
import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from rebot_lab.compat import t,write_root_state
from rebot_lab.tasks.so101_dynamic_balance_real_response.dynamic_recovery import SO101DynamicRecoveryEnvCfg
from rebot_lab.tasks.so101_dynamic_balance_real_response.learned_wait import SO101LearnedWaitEnvCfg
from rebot_lab.tasks.so101_dynamic_balance_real_response.learned_goal_wait import SO101LearnedGoalWaitEnvCfg
from rebot_lab.tasks.so101_dynamic_balance_real_response.soft_recovery import SO101SoftRecoveryEnvCfg
from rebot_lab.tasks.so101_dynamic_balance import mdp
from so101_dynamic_shadow_inference import actor_from_checkpoint

def wait_actor(path,input_dim):
    # Offline-only 3-output actor. Hardware loader deliberately remains strict at two.
    state=torch.load(path,map_location='cpu',weights_only=False)['actor_state_dict']
    if any('normaliz' in k.lower() for k in state):raise ValueError('Unsupported normalization')
    ids=sorted(int(k.split('.')[1]) for k in state if k.startswith('mlp.') and k.endswith('.weight'))
    layers=[]
    for n,i in enumerate(ids):
        w,b=state[f'mlp.{i}.weight'],state[f'mlp.{i}.bias']
        layer=torch.nn.Linear(w.shape[1],w.shape[0]);layer.load_state_dict({'weight':w,'bias':b});layers.append(layer)
        if n<len(ids)-1:layers.append(torch.nn.ELU())
    assert layers[0].in_features==input_dim and layers[-1].out_features==3
    return torch.nn.Sequential(*layers).eval()

@torch.inference_mode()
def run(policy,path,profile):
    gated=args.candidate_mode!='v7' and policy in ('candidate','force_update','sampled_gate')
    remembered=gated and args.candidate_mode in ('goal-wait','soft-goal-wait')
    cfg=SO101SoftRecoveryEnvCfg() if gated and args.candidate_mode=='soft-goal-wait' else SO101LearnedGoalWaitEnvCfg() if remembered else SO101LearnedWaitEnvCfg() if gated else SO101DynamicRecoveryEnvCfg()
    cfg.scene.num_envs=22;cfg.seed=20261217
    # Isaac's seed-derived temporary name can collide for simultaneous starts.
    cfg.scene.robot.spawn.usd_dir=str((args.output/'_usd'/profile/policy).resolve())
    cfg.scene.robot.spawn.force_usd_conversion=True
    cfg.events.ball_impulse=None;cfg.events.reset_scene.params['evaluation']=True
    cfg.episode_length_s=31.;cfg.randomize_held_history=False
    cfg.response_scale_choices=(1.2 if profile=='stress' else 1.,)
    cfg.j5_response_blends=(1. if profile=='stress' else 0.,)
    cfg.robust_obs_delay_ms=(100. if profile=='stress' else 50.,)
    cfg.robust_friction_scales=(1.5 if profile=='stress' else 1.,)
    env=ManagerBasedRLEnv(cfg=cfg)
    try:
        obs,_=env.reset(seed=20261217);a=env.action_manager.get_term('wrist')
        assert torch.allclose(t(env.scene['robot'].data.joint_pos),a.ref,atol=1e-6)
        actor=None if path is None else (wait_actor(path,56 if remembered else 48) if gated else actor_from_checkpoint(path)).to(env.device)
        if policy=='sampled_gate':
            gate_std=float(torch.load(path,map_location='cpu',weights_only=False)['actor_state_dict']['distribution.std_param'][2])
            generator=torch.Generator(device=env.device).manual_seed(args.gate_seed)
        b=env.scene['ball'];state=t(b.data.root_state_w).clone()
        ids=torch.arange(22,device=env.device)
        direction=torch.where(ids<11,1.,-1.)
        local=torch.zeros((22,3),device=env.device)
        local[:,0]=.04*direction;local[:,1]=.025*torch.where(ids%2==0,1.,-1.)
        rotation=torch.tensor(cfg.reference_tray_rotation,device=env.device)
        state[:,7:10]=local@rotation.T;write_root_state(b,state)
        # Refresh initial policy observation after injecting velocity; no hidden old zero-speed history.
        a.sensor.reset(slice(None));env.observation_manager.reset()
        obs=env.observation_manager.compute()
        initial=dict(position=mdp.ball_position(env).cpu().tolist(),velocity=mdp.ball_velocity(env).cpu().tolist(),joint_deg=torch.rad2deg(t(env.scene['robot'].data.joint_pos)).cpu().tolist())
        out=args.output/policy/profile;out.mkdir(parents=True,exist_ok=True)
        alive=torch.ones(22,dtype=torch.bool,device=env.device);records=[]
        for k in range(600):
            if k in (160,360):
                state=t(b.data.root_state_w).clone();delta=torch.zeros_like(local)
                delta[:,0]=(.06 if k==160 else -.06)*direction
                delta[:,1]=(.025 if k==160 else -.025)*torch.where(ids%2==0,1.,-1.)
                state[:,7:10]+=delta@rotation.T;write_root_state(b,state)
            action=torch.zeros((22,2),device=env.device) if actor is None else actor(obs['policy'])
            gate_mean=action[:,2].clone() if gated else None
            if policy=='sampled_gate':action[:,2]+=gate_std*torch.randn(22,device=env.device,generator=generator)
            if policy=='force_update':action[:,2]=1.
            before=(a.remembered_goal if remembered else a.processed_actions).clone()
            obs,_,term,trunc,_=env.step(action)
            if gated:
                holding=(action[:,2]<=0)&~(term|trunc)
                after=a.remembered_goal if remembered else a.processed_actions
                assert torch.equal(after[holding],before[holding]),'Learned hold changed target'
            alive &= ~(term|trunc)
            pos=mdp.ball_position(env);vel=mdp.ball_velocity(env)
            assert torch.isfinite(pos).all() and torch.isfinite(vel).all()
            assert float(a.processed_actions.abs().max())<=math.radians(5)+1e-5
            records.append(dict(time_s=(k+1)*.05,ball_position_m=pos.cpu().tolist(),ball_velocity_m_s=vel.cpu().tolist(),joint_deg=torch.rad2deg(t(env.scene['robot'].data.joint_pos)).cpu().tolist(),joint_names=a.robot.joint_names,alive_first_episode=alive.cpu().tolist(),requested_wrist_offset_deg=torch.rad2deg(a.processed_actions).cpu().tolist(),policy_action=action.cpu().tolist(),post_auto_reset=(term|trunc).cpu().tolist()))
            if remembered:records[-1]['remembered_goal_deg']=torch.rad2deg(a.remembered_goal).cpu().tolist()
            if policy=='sampled_gate':records[-1]['gate_mean']=gate_mean.cpu().tolist()
        (out/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        xy=np.array([r['ball_position_m'] for r in records])[:,:,:2];v=np.array([r['ball_velocity_m_s'] for r in records])[:,:,:2]
        valid=np.array([r['alive_first_episode'] for r in records]);dist=np.linalg.norm(xy,axis=2)*1000;speed=np.linalg.norm(v,axis=2)*1000
        u=np.array([r['requested_wrist_offset_deg'] for r in records]);delta=np.diff(u,axis=0)
        scenarios=[]
        for i in range(22):
            mask=valid[:,i];recovery=[]
            for begin,end in ((0,160),(160,360),(360,600)):
                good=(dist[begin:end,i]<30)&(speed[begin:end,i]<40)&valid[begin:end,i]
                recovered=None
                for j in range(9,len(good)):
                    if good[j-9:j+1].all():recovered=(j+1)*.05;break
                recovery.append(recovered)
            du=delta[:,i];sgn=np.where(np.abs(du)>.015,np.sign(du),0.)
            switches=0
            for axis in range(2):
                nz=sgn[:,axis][sgn[:,axis]!=0];switches+=int(np.sum(nz[1:]!=nz[:-1]))
            scenarios.append(dict(id=i,lost=not bool(mask.all()),mean_distance_mm=float(dist[mask,i].mean()) if mask.any() else None,max_distance_mm=float(dist[mask,i].max()) if mask.any() else None,mean_speed_mm_s=float(speed[mask,i].mean()) if mask.any() else None,recovery_s=recovery,command_travel_deg=np.abs(du).sum(axis=0).tolist(),hold_fraction=float(np.mean(np.all(np.abs(du)<.015,axis=1))),target_reversals=switches))
        report=dict(policy=policy,checkpoint=None if path is None else str(path),checkpoint_sha256=None if path is None else hashlib.sha256(path.read_bytes()).hexdigest(),profile=profile,seed=cfg.seed,initial=initial,seconds=30.,kick_times_s=[8,18],initial_local_velocity=local.cpu().tolist(),recovery_definition='Within 30 mm and below 40 mm/s continuously for 0.5 s; measured separately after each kick, not a static precision target.',scenarios=scenarios,pose_sha256=hashlib.sha256((ROOT/'docs/so101_ab/accepted_static_20261216/static_review.json').read_bytes()).hexdigest())
        report['action_model']=args.candidate_mode if gated else 'v7'
        if policy=='sampled_gate':report['gate_sampling']={'std':gate_std,'seed':args.gate_seed,'targets':'mean','gate':'sampled trained Gaussian'}
        report['response_profile']={'scale':list(cfg.response_scale_choices),'j5_blend':list(cfg.j5_response_blends),'observation_delay_ms':list(cfg.robust_obs_delay_ms),'friction_scale':list(cfg.robust_friction_scales),'randomized_held_history':False}
        (out/'summary.json').write_text(json.dumps(report,indent=2))
        print('EVAL_COMPLETE',policy,profile,'lost',sum(s['lost'] for s in scenarios),'mean_mm',np.mean([s['mean_distance_mm'] for s in scenarios if s['mean_distance_mm'] is not None]),flush=True)
    finally:env.close()

code=1
try:
    for profile in args.profiles:
        for policy,path in (('baseline',args.baseline),('candidate',args.candidate),('hold',None),('force_update',args.candidate),('sampled_gate',args.candidate)):
            if policy in args.policies:run(policy,path,profile)
    code=0
except Exception:
    import traceback;traceback.print_exc()
finally:app.close(exit_code=code)
