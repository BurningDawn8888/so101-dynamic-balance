"""Offline smoke/evaluation of the accepted-pose dynamic task, without real IO."""
import argparse
import json
import math
import sys
from pathlib import Path
from datetime import datetime
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--num_envs', type=int, default=16)
parser.add_argument('--seconds', type=float, default=20.)
parser.add_argument('--mode', choices=['hold','sweep','policy'], default='hold')
parser.add_argument('--checkpoint', type=Path)
parser.add_argument('--seed', type=int, default=20261216)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'source'))
import torch
from isaaclab.envs import ManagerBasedRLEnv
from rebot_lab.compat import t
from rebot_lab.tasks.so101_dynamic_balance.env_cfg import SO101DynamicBalanceEnvCfg
from rebot_lab.tasks.so101_dynamic_balance import mdp

def actor_from_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint['actor_state_dict']
    # Fail rather than silently discard learned observation normalization.
    normalized = [k for k in state if 'normaliz' in k.lower() and ('mean' in k or 'var' in k)]
    if normalized:
        raise RuntimeError(f'Use official runner for normalized actor: {normalized}')
    ids = sorted({int(k.split('.')[1]) for k in state if k.startswith('mlp.') and k.endswith('.weight')})
    if not ids: raise RuntimeError('Unsupported actor checkpoint format')
    layers=[]
    for n,i in enumerate(ids):
        w,b=state[f'mlp.{i}.weight'],state[f'mlp.{i}.bias']
        layer=torch.nn.Linear(w.shape[1],w.shape[0],device=device)
        layer.weight.data.copy_(w);layer.bias.data.copy_(b);layers.append(layer)
        if n<len(ids)-1: layers.append(torch.nn.ELU())
    return torch.nn.Sequential(*layers).eval()

def main():
    cfg=SO101DynamicBalanceEnvCfg();cfg.scene.num_envs=args.num_envs;cfg.seed=args.seed
    cfg.events.reset_scene.params['evaluation']=True
    # Avoid timeout during the requested measurement; failures are still recorded.
    cfg.episode_length_s=max(args.seconds+1.,cfg.episode_length_s)
    env=ManagerBasedRLEnv(cfg=cfg)
    out=ROOT/'logs/validation'/f'dynamic_{args.mode}_{datetime.now():%Y%m%d_%H%M%S}'
    out.mkdir(parents=True,exist_ok=True)
    obs,_=env.reset();dt=env.step_dt;n=env.num_envs
    actor=actor_from_checkpoint(args.checkpoint,env.device) if args.mode=='policy' else None
    alive=torch.ones(n,dtype=torch.bool,device=env.device)
    first_failure=torch.full((n,),-1.,device=env.device)
    stable=torch.zeros(n,device=env.device);success=torch.zeros_like(alive)
    max_slew=0.;max_offset=0.;max_joint_speed=0.;last=torch.zeros((n,2),device=env.device)
    rows=[];sample_every=max(1,round(.1/dt))
    with torch.inference_mode():
        for k in range(round(args.seconds/dt)):
            action=torch.zeros((n,2),device=env.device)
            if args.mode=='sweep':
                axis=0 if k*dt<args.seconds/2 else 1
                action[:,axis]=math.sin(2*math.pi*k*dt/10.)
            elif actor is not None: action=actor(obs['policy'])
            obs,reward,term,trunc,_=env.step(action)
            newly=alive & term
            first_failure[newly]=(k+1)*dt
            alive &= ~term
            p=mdp.ball_position(env);v=mdp.ball_velocity(env)
            max_joint_speed=max(max_joint_speed,float(t(env.scene['robot'].data.joint_vel).abs().max()))
            applied=env.action_manager.get_term('wrist').processed_actions.clone()
            # Auto-reset changes offsets discontinuously; exclude those samples from slew check.
            valid=~(term|trunc)
            if valid.any():
                max_slew=max(max_slew,float(((applied-last)[valid].abs()/dt).max()))
            max_offset=max(max_offset,float(applied.abs().max()));last=applied
            if not all(torch.isfinite(x).all() for x in (p,v,obs['policy'],reward)):
                raise RuntimeError('Nonfinite task state')
            good=(p[:,:2].norm(dim=1)<=.01)&(v[:,:2].norm(dim=1)<=.015)&alive
            stable=torch.where(good,stable+dt,torch.zeros_like(stable))
            success |= stable>=1.
            if k%sample_every==0 or k==round(args.seconds/dt)-1:
                rows.append({'time_s':(k+1)*dt,'ball_position_m':p.cpu().tolist(),
                    'ball_velocity_m_s':v.cpu().tolist(),'alive_first_episode':alive.cpu().tolist(),
                    'applied_offset_deg':torch.rad2deg(applied).cpu().tolist(),
                    'joint_deg':torch.rad2deg(t(env.scene['robot'].data.joint_pos)).cpu().tolist()})
    result={'mode':args.mode,'checkpoint':str(args.checkpoint) if args.checkpoint else None,
        'seed':args.seed,'num_envs':n,'seconds':args.seconds,'control_dt':dt,
        'observation_shape':list(obs['policy'].shape),'first_episode_lost_fraction':float((~alive).float().mean()),
        'first_failure_s':first_failure.cpu().tolist(),'ever_stable_one_second_fraction':float(success.float().mean()),
        'final_stable_one_second_fraction':float((stable>=1.).float().mean()),
        'max_command_offset_deg':math.degrees(max_offset),'max_command_slew_deg_s':math.degrees(max_slew),
        'max_actual_joint_speed_deg_s':math.degrees(max_joint_speed),
        'finite':True,'limits_pass':max_offset<=math.radians(5.)+1e-5 and max_slew<=math.radians(2.)+1e-4,
        'scope':'Ideal gravity-compensated simulation baseline; not a deployment qualification.'}
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (out/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    print('DYNAMIC CHECK',out,json.dumps(result,indent=2),flush=True)
    env.close()
    if not result['limits_pass']: raise RuntimeError('Command limits violated')

code=1
try:
    main()
    code=0
except Exception:
    import traceback
    traceback.print_exc()
finally: app.close(exit_code=code)
