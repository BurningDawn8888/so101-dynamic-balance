"""Independent GPU acceptance entrypoint for robust task; no training/hardware."""
import argparse,json,sys,math
from pathlib import Path
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--mode',choices=['ideal','combined','random'],required=True)
parser.add_argument('--checkpoint',type=Path)
parser.add_argument('--reference',type=Path)
parser.add_argument('--output',type=Path,required=True)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'source'))
import torch
import numpy as np
import warp as wp
from isaaclab.envs import ManagerBasedRLEnv
from rebot_lab.tasks.so101_dynamic_balance_robust.env_cfg import SO101DynamicBalanceRobustEnvCfg
from rebot_lab.tasks.so101_dynamic_balance import mdp
from rebot_lab.compat import t

def actor(path,device):
    state=torch.load(path,map_location=device,weights_only=False)['actor_state_dict']
    ids=sorted({int(k.split('.')[1]) for k in state if k.startswith('mlp.') and k.endswith('.weight')})
    layers=[]
    for n,i in enumerate(ids):
        weight,bias=state[f'mlp.{i}.weight'],state[f'mlp.{i}.bias']
        layer=torch.nn.Linear(weight.shape[1],weight.shape[0],device=device)
        layer.weight.data.copy_(weight);layer.bias.data.copy_(bias);layers.append(layer)
        if n<len(ids)-1:layers.append(torch.nn.ELU())
    return torch.nn.Sequential(*layers).eval()

def values(x):return x.detach().cpu().tolist()

def snapshot(env):
    a=env.action_manager.get_term('wrist')
    return {name:values(getattr(a,name)) for name in ['sampled_obs_delay_ms','sampled_command_delay_ms','sampled_deadband_deg','friction_scale','reset_counts']}

def materials(env):
    a=env.action_manager.get_term('wrist');checks={}
    for name in ('robot','ball'):
        actual=wp.to_torch(env.scene[name].root_view.get_material_properties()).clone()
        expected=a.original_materials[name].clone()
        expected[...,:2]*=a.friction_scale.to(expected.device)[:,None,None]
        error=float((actual-expected).abs().max())
        checks[name]={'max_readback_error':error,'shape':list(actual.shape)}
        if error>1e-6:raise AssertionError(f'{name} material mismatch {error}')
    return checks

@torch.inference_mode()
def main():
    cfg=SO101DynamicBalanceRobustEnvCfg();cfg.scene.num_envs=8;cfg.seed=20261216
    cfg.events.reset_scene.params['evaluation']=True;cfg.episode_length_s=21
    if args.mode!='random':
        params=(0.,0.,0.,1.) if args.mode=='ideal' else (100.,75.,.4,2.)
        for name,value in zip(['robust_obs_delay_ms','robust_command_delay_ms','robust_deadband_deg','robust_friction_scales'],params):setattr(cfg,name,(value,))
    env=ManagerBasedRLEnv(cfg=cfg);obs,_=env.reset(seed=20261216)
    a=env.action_manager.get_term('wrist');report={'mode':args.mode,'shape':list(obs['policy'].shape),'initial':snapshot(env)}
    if list(obs['policy'].shape)!=[8,48]:raise AssertionError('observation shape changed')
    if not torch.allclose(t(env.scene['robot'].data.joint_pos),a.ref,atol=1e-6):raise AssertionError('reset pose changed')
    report['materials']=materials(env)
    if args.mode=='random':
        history=[snapshot(env)]
        for trial in range(16):
            obs,_,_,_,_=env.step(torch.zeros((8,2),device=env.device))
            ids=torch.tensor([0,2,4,6] if trial%2==0 else [1,3,5,7],device=env.device)
            keep=torch.tensor([1,3,5,7] if trial%2==0 else [0,2,4,6],device=env.device)
            before=snapshot(env)
            old_history=a.command.history[:,keep].clone()
            env._reset_idx(ids)
            after=snapshot(env)
            for name in before:
                if not np.array_equal(np.asarray(before[name])[values(keep)],np.asarray(after[name])[values(keep)]):raise AssertionError(f'partial reset modified other environment {name}')
            if not torch.equal(old_history,a.command.history[:,keep]):raise AssertionError('partial reset modified other command history')
            if a.command.history[:,ids].count_nonzero():raise AssertionError('reset command history not cleared')
            if not torch.allclose(t(env.scene['robot'].data.joint_pos)[ids],a.ref[ids],atol=1e-6):raise AssertionError('partial reset pose mismatch')
            materials(env);history.append(after)
        choices={'sampled_obs_delay_ms':cfg.robust_obs_delay_ms,'sampled_command_delay_ms':cfg.robust_command_delay_ms,'sampled_deadband_deg':cfg.robust_deadband_deg,'friction_scale':cfg.robust_friction_scales}
        counts={}
        for name,options in choices.items():
            samples=np.array([row[name] for row in history]).ravel()
            if not np.all(np.min(np.abs(samples[:,None]-np.array(options)[None,:]),axis=1)<1e-5):raise AssertionError(f'invalid random choice {name}')
            counts[name]={str(v):int(np.isclose(samples,v).sum()) for v in options}
        report.update(reset_snapshots=history,sample_counts=counts,partial_reset_pass=True)
    else:
        if args.checkpoint is None or args.reference is None:raise ValueError('fixed checks require checkpoint and reference frames.jsonl')
        policy=actor(args.checkpoint,env.device);frames=[]
        for k in range(400):
            obs,reward,term,trunc,_=env.step(policy(obs['policy']))
            if term.any() or trunc.any():raise AssertionError('unexpected episode reset during equivalence check')
            frames.append({'time_s':(k+1)*env.step_dt,'joint_deg':values(torch.rad2deg(t(env.scene['robot'].data.joint_pos))),
              'ball_position_m':values(mdp.ball_position(env)),'ball_velocity_m_s':values(mdp.ball_velocity(env)),
              'sent_wrist_offset_deg':values(torch.rad2deg(a.command.sent)),
              'received_observation':values(a.sensor.received)})
        baseline=[json.loads(x) for x in args.reference.read_text().splitlines()]
        if len(baseline)!=len(frames):raise AssertionError('reference length mismatch')
        diffs={key:float(np.max(np.abs(np.array([x[key] for x in frames])-np.array([x[key] for x in baseline])))) for key in ['joint_deg','ball_position_m','ball_velocity_m_s','sent_wrist_offset_deg']}
        report['max_absolute_differences']=diffs
        report['exact_same_trajectory']=all(v==0 for v in diffs.values())
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.with_suffix('.frames.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in frames))
    env.close();args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
    if args.mode!='random' and not report['exact_same_trajectory']:raise AssertionError('trajectory differences require investigation before acceptance')

code=1
try:main();code=0
except Exception:
    import traceback;traceback.print_exc()
finally:app.close(exit_code=code)
