"""Replay recorded goals through physical drive, no policy/no hardware."""
import argparse,json,sys,hashlib,math,types
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--mode',choices=['ideal','nominal'],required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--source',type=Path,default=Path('logs/real/so101_neural/live_20261216_130650.jsonl'))
p.add_argument('--fit',type=Path,default=Path('output/real_actuator_fit_20261216/fit.json'))
p.add_argument('--initial-manual-check',type=Path)
p.add_argument('--seven-run-config',action='store_true',help='Validate the response-only V6 environment')
AppLauncher.add_app_launcher_args(p);args=p.parse_args();app=AppLauncher(args).app
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'source'))
import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from rebot_lab.compat import t,write_joint_state,set_joint_position_target
from rebot_lab.tasks.so101_dynamic_balance_real_response.env_cfg import SO101RealResponseEnvCfg

@torch.inference_mode()
def main():
    source=ROOT/args.source
    rows=[json.loads(l) for l in source.read_text(encoding='utf-8-sig').splitlines()];base=rows[0]
    samples=[r for r in rows if r['event']=='inference'];names=('wrist_flex','wrist_roll')
    times=np.array([r['result']['t_s'] for r in samples]);times-=times[0]
    goals=np.array([[r['sent_deg'][n]-base['base_goal_deg'][n] for n in names] for r in samples])
    measured=np.array([[r['measured_deg'][n]-base['measured_reference_deg'][n] for n in names] for r in samples])
    held=base.get('initial_goal_deg',samples[0]['result'].get('actual_command_deg',base['base_goal_deg'])) if args.initial_manual_check is None else json.loads((ROOT/args.initial_manual_check).read_text(encoding='utf-8-sig'))['goal_deg']
    prehistory=np.array([held[n]-base['base_goal_deg'][n] for n in names])
    if args.seven_run_config:
        from rebot_lab.tasks.so101_dynamic_balance_real_response.seven_run_response import SO101SevenRunResponseEnvCfg
        cfg=SO101SevenRunResponseEnvCfg();cfg.j5_response_blends=(0.,)
    else:cfg=SO101RealResponseEnvCfg()
    cfg.scene.num_envs=1;cfg.seed=20261216
    cfg.response_fit_path=str((ROOT/args.fit).resolve())
    cfg.response_enabled=args.mode=='nominal';cfg.response_scale_choices=(1.,)
    cfg.robust_obs_delay_ms=(0.,);cfg.robust_friction_scales=(1.,)
    cfg.events.reset_scene.params['evaluation']=True;cfg.episode_length_s=float(times[-1])+5.
    cfg.terminations.ball_lost=None;cfg.decimation=1;cfg.sim.render_interval=1
    env=ManagerBasedRLEnv(cfg=cfg);env.reset(seed=20261216)
    action=env.action_manager.get_term('wrist')
    if not torch.allclose(t(env.scene['robot'].data.joint_pos),action.ref,atol=1e-6):raise AssertionError('Reference changed')
    initial=action.ref.clone();records=[]
    # Initialize this diagnostic's first measured wrist offsets once; frozen
    # reference/geometry files and other joint coordinates are never changed.
    offset=torch.as_tensor(np.deg2rad(measured[0]),device=env.device)
    q=initial.clone();q[:,action.ids]+=offset
    write_joint_state(action.robot,q,torch.zeros_like(q));set_joint_position_target(action.robot,q)
    action.response.history[:]=torch.as_tensor(np.deg2rad(prehistory),device=env.device)
    action.response.play[:]=offset;action.response.sent[:]=offset
    # Bypass policy slew only: the input is already the actual sent, rate-limited goal.
    # No joint-state override after reset; actual physical actuators perform tracking.
    action.process_actions=types.MethodType(lambda self,unused:None,action)
    records.append(dict(time_s=0.,joint_offset_deg=measured[0].tolist(),buffer_offset_deg=measured[0].tolist()))
    for k in range(math.ceil(times[-1]/env.physics_dt)+1):
        clock=k*env.physics_dt
        idx=np.searchsorted(times,clock,side='right')-1
        command=prehistory if idx<0 else goals[idx]
        action._applied[:]=torch.as_tensor(np.deg2rad(command),device=env.device)
        _,_,term,trunc,_=env.step(torch.zeros((1,2),device=env.device))
        if term.any() or trunc.any():raise AssertionError('Unexpected reset')
        q=torch.rad2deg(t(env.scene['robot'].data.joint_pos)-initial)[0,action.ids].cpu().tolist()
        records.append(dict(time_s=(k+1)*env.physics_dt,joint_offset_deg=q,buffer_offset_deg=torch.rad2deg(action.command.sent)[0].cpu().tolist()))
    tt=np.array([r['time_s'] for r in records]);actual=np.array([r['joint_offset_deg'] for r in records]);buffer=np.array([r['buffer_offset_deg'] for r in records])
    # Measurement timestamp is before same-row write, so evaluate physical state there.
    interp=lambda data:np.stack([np.interp(times,tt,data[:,j]) for j in range(2)],axis=1)
    rmse=lambda data:np.sqrt(np.mean((interp(data)-measured)**2,axis=0)).tolist()
    pose=ROOT/'docs/so101_ab/accepted_static_20261216/static_review.json'
    report=dict(mode=args.mode,joints=list(names),actual_rmse_deg=rmse(actual),buffer_rmse_deg=rmse(buffer),source=str(source),fit_path=cfg.response_fit_path,fit_sha256=hashlib.sha256(Path(cfg.response_fit_path).read_bytes()).hexdigest(),initial_manual_check=str(args.initial_manual_check),initial_command_offset_deg=prehistory.tolist(),initial_measured_offset_deg=measured[0].tolist(),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),pose_sha256=hashlib.sha256(pose.read_bytes()).hexdigest(),real_time_s=times.tolist(),real_measured_offset_deg=measured.tolist(),actual_at_real_times=interp(actual).tolist(),buffer_at_real_times=interp(buffer).tolist(),physics_dt=env.physics_dt,no_joint_state_override_after_initialization=True,timing='Unshifted same-row commands applied after same-row measurement; delay only in ResponseFilter. No extra sample lag. Historical commands initialized to manual held goal; play/output initialized to first measured offset.')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2))
    args.output.with_suffix('.frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    print(json.dumps({k:report[k] for k in ['mode','actual_rmse_deg','buffer_rmse_deg','pose_sha256']},indent=2),flush=True)
    env.close()

code=1
try:main();code=0
except Exception:
    import traceback;traceback.print_exc()
finally:app.close(exit_code=code)
