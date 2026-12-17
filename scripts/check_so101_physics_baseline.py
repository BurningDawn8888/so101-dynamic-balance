"""Simulation-only baseline/FK/hold audit. No policy, training or hardware APIs."""
import argparse, json, sys, math, hashlib, time
from pathlib import Path
from datetime import datetime
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--gravity',choices=['off','on'],default='off')
parser.add_argument('--drive',choices=['baseline','gravity_ff','explicit_pd_ff','budgeted_gravity_ff'],default='baseline')
parser.add_argument('--physics-hz',type=int,choices=[120,240],default=120)
parser.add_argument('--keep-open',action='store_true')
parser.add_argument('--output',type=Path)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
from rebot_lab import so101_spec as spec
from rebot_lab.so101_assets import make_so101_cfg
from rebot_lab.compat import t,to_wxyz,write_joint_state,set_joint_position_target
from rebot_lab.urdf_fk import UrdfChain
from rebot_lab.so101_sim_drive import apply_gravity_feedforward,configure_explicit_pd,apply_explicit_pd_feedforward,apply_budgeted_gravity_feedforward,HOLD_JOINTS,POLICY_JOINTS

def rotation(q):
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def angle(a,b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T@b)-1)/2,-1,1))))

def main():
    baseline=ROOT/'docs/so101_ab/accepted_static_20261216'
    review=json.loads((baseline/'static_review.json').read_text(encoding='utf-8'))
    hashes=json.loads((baseline/'source_hashes.json').read_text(encoding='utf-8-sig'))
    for h in hashes:
        if h['path'].endswith(('.urdf','so101_spec.py')):
            if hashlib.sha256((ROOT/h['path']).read_bytes()).hexdigest().lower()!=h['sha256'].lower():
                raise RuntimeError('Frozen source changed: '+h['path'])
    out=args.output or ROOT/'logs/validation'/('so101_physics_'+args.gravity+'_'+args.drive+'_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=True)
    dt=1/args.physics_hz
    sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt,device=args.device))
    cfg=make_so101_cfg(spec.PADDLE_PROTO_URDF)
    if args.drive=='explicit_pd_ff':configure_explicit_pd(cfg)
    cfg.prim_path='/World/SO101'
    cfg.spawn.rigid_props.disable_gravity=args.gravity=='off'
    ref={n:math.radians(v) for n,v in review['sim_reference_deg'].items()}
    ref['gripper']=spec.PADDLE_GRIPPER_CLOSED
    cfg.init_state.joint_pos=ref
    robot=Articulation(cfg)
    light=sim_utils.DomeLightCfg(intensity=1800)
    light.func('/World/Light',light)
    sim.set_camera_view(eye=(.16,.8,.2),target=(.16,0,.16))
    sim.reset()
    target=torch.tensor([[ref[n] for n in robot.joint_names]],device=sim.device,dtype=torch.float32)
    write_joint_state(robot,target,torch.zeros_like(target))
    robot.reset()
    names=robot.joint_names
    root_id=robot.body_names.index(spec.BASE_LINK)
    chains={n:UrdfChain(spec.PADDLE_PROTO_URDF,n) for n in robot.body_names}
    reference_fk={n:c.fk([ref[j] for j in c.joint_names]) for n,c in chains.items()}
    # Absolute target offsets, piecewise linear: 1 degree/s, no state teleport after start.
    phases=[('hold',None,0,2.),('j4_plus','wrist_flex',1,1.),('j4_return','wrist_flex',0,1.),
            ('j4_minus','wrist_flex',-1,1.),('j4_return2','wrist_flex',0,1.),
            ('j5_plus','wrist_roll',1,1.),('j5_return','wrist_roll',0,1.),
            ('j5_minus','wrist_roll',-1,1.),('j5_return2','wrist_roll',0,1.),('final_hold',None,0,2.)]
    rows=[]; elapsed=0.; current=target.clone(); root_reference=None
    saturated_steps=0
    all_step_max_velocity=0.; settled_hold_max_velocity=0.; hold_states=[]
    with (out/'frames.jsonl').open('w',encoding='utf-8') as stream:
        for phase,joint,offset,duration in phases:
            begin=current.clone(); end=target.clone()
            if joint: end[0,names.index(joint)]+=math.radians(offset)
            steps=round(duration/dt)
            for k in range(steps):
                if not app.is_running(): raise RuntimeError('Viewer closed before audit completion')
                current=begin+(end-begin)*((k+1)/steps)
                set_joint_position_target(robot,current)
                ff=torch.zeros_like(current)
                raw_total=torch.zeros_like(current)
                budget=None
                if args.drive=='gravity_ff':
                    ff,saturated=apply_gravity_feedforward(robot)
                    saturated_steps+=int(saturated.any().item())
                elif args.drive=='explicit_pd_ff':
                    raw_total,ff,saturated=apply_explicit_pd_feedforward(robot,current)
                    saturated_steps+=int(saturated.any().item())
                elif args.drive=='budgeted_gravity_ff':
                    ff,saturated,budget=apply_budgeted_gravity_feedforward(robot)
                    saturated_steps+=int(saturated.any().item())
                robot.write_data_to_sim();sim.step(render=not getattr(args,'headless',False));robot.update(dt)
                elapsed+=dt
                step_speed=float(torch.rad2deg(t(robot.data.joint_vel)).abs().max().item())
                all_step_max_velocity=max(all_step_max_velocity,step_speed)
                if phase in ('hold','final_hold') and (k+1)*dt>=1:
                    settled_hold_max_velocity=max(settled_hold_max_velocity,step_speed)
                    hold_states.append((phase,t(robot.data.joint_pos)[0].detach().cpu().numpy().copy()))
                if k%12 and k!=steps-1: continue
                q=t(robot.data.joint_pos)[0].detach().cpu().numpy()
                vel=t(robot.data.joint_vel)[0].detach().cpu().numpy()
                positions=t(robot.data.body_pos_w)[0].detach().cpu().numpy()
                quats=to_wxyz(t(robot.data.body_quat_w)[0]).detach().cpu().numpy()
                if not all(np.isfinite(x).all() for x in (q,vel,positions,quats)):
                    raise RuntimeError('Nonfinite physics state')
                byname=dict(zip(names,q));rr=rotation(quats[root_id]); bodies={}
                if root_reference is None: root_reference=(positions[root_id].copy(),rr.copy())
                for n,c in chains.items():
                    i=robot.body_names.index(n)
                    p=rr.T@(positions[i]-positions[root_id]); r=rr.T@rotation(quats[i])
                    fk=c.fk([byname[j] for j in c.joint_names]); rf=reference_fk[n]
                    bodies[n]={'fk_mm':float(np.linalg.norm(p-fk[:3,3])*1000),'fk_deg':angle(r,fk[:3,:3]),
                               'reference_mm':float(np.linalg.norm(p-rf[:3,3])*1000),'reference_deg':angle(r,rf[:3,:3]),
                               'position_root_m':p.tolist(),'rotation_root':r.tolist()}
                row={'time_s':elapsed,'phase':phase,'q_deg':dict(zip(names,np.rad2deg(q).tolist())),
                     'gravity_ff_nm':dict(zip(names,ff[0].detach().cpu().tolist())) if args.drive!='explicit_pd_ff' else None,
                     'clipped_total_pd_ff_nm':dict(zip(names,ff[0].detach().cpu().tolist())) if args.drive=='explicit_pd_ff' else None,
                     'effort_semantics':'clipped total PD+FF' if args.drive=='explicit_pd_ff' else 'gravity FF only',
                     'raw_total_pd_ff_nm':dict(zip(names,raw_total[0].detach().cpu().tolist())) if args.drive=='explicit_pd_ff' else None,
                     'implicit_drive_budget_nm':dict(zip(names,budget[0].detach().cpu().tolist())) if budget is not None else None,
                     'base_position_world_m':positions[root_id].tolist(),'base_rotation_world':rr.tolist(),
                     'base_drift_mm':float(np.linalg.norm(positions[root_id]-root_reference[0])*1000),
                     'base_drift_deg':angle(root_reference[1],rr),
                     'target_deg':dict(zip(names,np.rad2deg(current[0].cpu().numpy()).tolist())),
                     'reference_error_deg':dict(zip(names,np.rad2deg(q-target[0].cpu().numpy()).tolist())),
                     'max_velocity_deg_s':float(np.max(np.abs(np.rad2deg(vel)))),'bodies':bodies}
                stream.write(json.dumps(row)+'\n');stream.flush();rows.append(row)
    worst_mm=max(b['fk_mm'] for row in rows for b in row['bodies'].values())
    worst_deg=max(b['fk_deg'] for row in rows for b in row['bodies'].values())
    hold=[r for r in rows if r['phase']=='hold' and r['time_s']>=1.]
    drift=max(abs(v) for row in hold for v in row['reference_error_deg'].values())
    hold_span=max(float(np.rad2deg(np.ptp(np.array([q for p,q in hold_states if p==phase]),axis=0)).max()) for phase in ('hold','final_hold'))
    stable=settled_hold_max_velocity<=1 and all_step_max_velocity<=5 and hold_span<=.5
    report={'gravity':args.gravity,'drive':args.drive,'reference_saved_at':review['saved_at'],'joint_names':names,
            'physics_hz':args.physics_hz,'solver_pd_disabled':args.drive=='explicit_pd_ff',
            'all_physics_step_max_velocity_deg_s':all_step_max_velocity,
            'settled_hold_max_velocity_deg_s':settled_hold_max_velocity,
            'settled_hold_max_span_deg':hold_span,'stability_pass':stable,
            'stability_thresholds_note':'Diagnostic limits for this 1 deg/s trajectory: hold speed <=1 deg/s; all-step speed <=5 deg/s; each settled hold span <=0.5 deg. Not hardware accuracy.',
            'hold_joints':HOLD_JOINTS,'policy_joints':POLICY_JOINTS,
            'feedforward_saturated_steps':saturated_steps,
            'max_base_world_drift_mm':max(r['base_drift_mm'] for r in rows),
            'max_base_world_drift_deg':max(r['base_drift_deg'] for r in rows),
            'worst_actual_q_fk_mm':worst_mm,'worst_actual_q_fk_deg':worst_deg,
            'hold_reference_max_joint_error_deg':drift,'fk_pass':worst_mm<=2 and worst_deg<=1,
            'hold_within_2deg':drift<=2,'frames':len(rows),'completed_sim_seconds':elapsed,
            'self_collision_enabled':False,'contact_clearance_verified':False,
            'limitations':['Gravity feedforward is ideal simulation-model compensation, not measured real-servo behavior.',
                          'No ball in this arm/attachment audit.','Fixed tray mounting; no grasp-slip validation.',
                          'Self collision disabled by existing asset; stability does not certify penetration-free contact.',
                          'PD gains are existing placeholders; not an identified motor model.'],
            'configuration':{'stiffness':spec.IMPORT_TEST_STIFFNESS,'damping':spec.IMPORT_TEST_DAMPING,
                             'effort':spec.IMPORT_TEST_EFFORT,'urdf':str(spec.PADDLE_PROTO_URDF)}}
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('PHYSICS AUDIT',out,json.dumps(report,indent=2),flush=True)
    while args.keep_open and app.is_running():sim.render();time.sleep(1/30)
    return 0 if report['fk_pass'] and report['hold_within_2deg'] and stable else 2

code=1
try: code=main()
finally: app.close(exit_code=code)
