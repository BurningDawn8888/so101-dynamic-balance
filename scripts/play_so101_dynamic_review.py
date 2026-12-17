"""Visible real-time policy review, without exporter/compiler or real robot IO."""
import argparse
import sys
import time
from pathlib import Path
from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser()
parser.add_argument('--checkpoint',type=Path,required=True)
parser.add_argument('--seed',type=int,default=20261216)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
import torch
from isaaclab.envs import ManagerBasedRLEnv
from rebot_lab.tasks.so101_dynamic_balance.env_cfg import SO101DynamicBalanceEnvCfg
from rebot_lab.tasks.so101_dynamic_balance import mdp


def actor_from_checkpoint(path,device):
    state=torch.load(path,map_location=device,weights_only=False)['actor_state_dict']
    normalized=[k for k in state if 'normaliz' in k.lower() and ('mean' in k or 'var' in k)]
    if normalized: raise RuntimeError(f'Unsupported observation normalization: {normalized}')
    ids=sorted({int(k.split('.')[1]) for k in state if k.startswith('mlp.') and k.endswith('.weight')})
    if not ids: raise RuntimeError('Unsupported actor checkpoint format')
    layers=[]
    for n,i in enumerate(ids):
        w,b=state[f'mlp.{i}.weight'],state[f'mlp.{i}.bias']
        layer=torch.nn.Linear(w.shape[1],w.shape[0],device=device)
        layer.weight.data.copy_(w);layer.bias.data.copy_(b);layers.append(layer)
        if n<len(ids)-1: layers.append(torch.nn.ELU())
    return torch.nn.Sequential(*layers).eval()


def main():
    cfg=SO101DynamicBalanceEnvCfg();cfg.scene.num_envs=1;cfg.seed=args.seed
    cfg.episode_length_s=20.
    # Kit's Fabric display path can leave imported meshes at their spawn pose
    # on this installation; use USD synchronization for visible review.
    cfg.sim.use_fabric=False
    # Existing collision-checked training points with +/-2 mm jitter, fresh
    # random draw at each 20-second timeout; no changes to training code.
    cfg.events.reset_scene.params['evaluation']=False
    env=ManagerBasedRLEnv(cfg=cfg)
    actor=actor_from_checkpoint(args.checkpoint,env.device)
    obs,_=env.reset();dt=env.step_dt
    steps=0;episode=1;episode_steps=0
    print(f'REVIEW READY checkpoint={args.checkpoint} dt={dt} random_reset=20s',flush=True)
    try:
        with torch.inference_mode():
            while app.is_running():
                start=time.perf_counter()
                obs,_,term,trunc,_=env.step(actor(obs['policy']))
                steps+=1;episode_steps+=1
                if steps%max(1,round(1/dt))==0:
                    p=(mdp.ball_position(env)[0]*1000).cpu().tolist()
                    v=(mdp.ball_velocity(env)[0,:2]*1000).cpu().tolist()
                    a=env.action_manager.get_term('wrist').processed_actions[0].rad2deg().cpu().tolist()
                    print(f'REVIEW sim_s={steps*dt:.2f} episode={episode} episode_s={episode_steps*dt:.2f} ball_mm={p} planar_mm_s={v} wrist_deg={a}',flush=True)
                if bool((term|trunc).any()):
                    episode+=1;episode_steps=0
                    print(f'REVIEW RESET episode={episode} lost={bool(term.any())} timeout={bool(trunc.any())}',flush=True)
                time.sleep(max(0.,dt-(time.perf_counter()-start)))
    finally: env.close()


code=1
try:
    main();code=0
except KeyboardInterrupt:
    code=0
except Exception:
    import traceback
    traceback.print_exc()
finally: app.close(exit_code=code)
