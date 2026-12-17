"""PhysX ball/accepted-arm contact probes, no policy or real hardware.

Collision response is measured from displacement in zero gravity, not inferred
from visual overlap. It is not a force-sensor or full contact-manifold audit.
"""
import argparse,json,sys,math
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser();p.add_argument('--urdf',type=Path,required=True)
p.add_argument('--extended-starts',action='store_true',help='Also probe V5 far starts without changing geometry')
p.add_argument('--output',type=Path,required=True);AppLauncher.add_app_launcher_args(p)
args=p.parse_args();app=AppLauncher(args).app
try:
    import numpy as np,torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation,RigidObject,RigidObjectCfg
    ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'source'))
    from rebot_lab.so101_assets import make_so101_cfg
    from rebot_lab import so101_spec as spec
    from rebot_lab.compat import t,write_joint_state,write_root_state,set_joint_position_target,QUAT_XYZW
    from rebot_lab.urdf_fk import UrdfChain
    ref=json.loads((ROOT/'docs/so101_ab/accepted_static_20261216/static_review.json').read_text())
    q={n:math.radians(v) for n,v in ref['sim_reference_deg'].items()};q['gripper']=spec.PADDLE_GRIPPER_CLOSED
    dt=1/240;sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt,device=args.device))
    cfg=make_so101_cfg(args.urdf.resolve());cfg.prim_path='/World/Robot'
    cfg.init_state.joint_pos=q;cfg.spawn.rigid_props.disable_gravity=True
    robot=Articulation(cfg)
    ball=RigidObject(RigidObjectCfg(prim_path='/World/Ball',spawn=sim_utils.SphereCfg(radius=.02,
      rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True,max_depenetration_velocity=.5),
      mass_props=sim_utils.MassPropertiesCfg(mass=.0027),
      collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0),
      physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.2,dynamic_friction=.2,restitution=0)),
      init_state=RigidObjectCfg.InitialStateCfg(pos=(0,0,1))))
    sim.reset();target=torch.tensor([[q[n] for n in robot.joint_names]],device=sim.device,dtype=torch.float32)
    c=UrdfChain(args.urdf,'paddle');T=c.fk([q[n] for n in c.joint_names])
    cases=[('free_center',[0,0,21]),('free_display',[35,0,21]),('near_finger_tip',[-8,0,21]),
           ('under_finger',[-24,0,21]),('clamp_region',[-40,0,21]),
           ('far_rim_overlap',[76,0,21]),('side_rim_overlap',[35,76,21]),('base_overlap',[35,0,19])]
    cases += [(f'free_reset_{i}',[x,y,21]) for i,(x,y) in enumerate(
        [(0,0),(35,0),(5,40),(5,-40),(30,30),(30,-30),(55,0),(55,40)])]
    if args.extended_starts:
        cases += [(f'extended_reset_{i}',[x,y,21]) for i,(x,y) in enumerate([(62,62),(62,-62),(62,0)],start=8)]
    rows=[]
    for label,local_mm in cases:
        write_joint_state(robot,target,torch.zeros_like(target));robot.reset()
        state=torch.zeros((1,13),device=sim.device,dtype=torch.float32)
        state[:,6 if QUAT_XYZW else 3]=1
        world=T[:3,3]+T[:3,:3]@(np.array(local_mm)/1000)
        state[:,:3]=torch.tensor(world,device=sim.device);state[:,7:]=0
        write_root_state(ball,state);ball.reset();maxspeed=0
        for k in range(120):
            # Keep the test geometry fixed; no gravity/drift or policy can move it.
            write_joint_state(robot,target,torch.zeros_like(target));set_joint_position_target(robot,target)
            robot.write_data_to_sim();sim.step(render=False);robot.update(dt);ball.update(dt)
            maxspeed=max(maxspeed,float(torch.linalg.norm(t(ball.data.root_lin_vel_w)[0]).item()))
        end=t(ball.data.root_pos_w)[0].detach().cpu().numpy()
        local=T[:3,:3].T@(end-T[:3,3])*1000
        rows.append({'case':label,'initial_paddle_mm':local_mm,'final_paddle_mm':local.tolist(),
         'displacement_mm':float(np.linalg.norm(local-np.array(local_mm))),
         'max_speed_m_s':maxspeed,'collision_response_detected':bool(np.linalg.norm(local-np.array(local_mm))>.2)})
    report={'urdf':str(args.urdf.resolve()),'gravity':False,'radius_mm':20,'steps_per_case':120,'dt':dt,
      'reference':ref['saved_at'],'cases':rows,
      'scope':'Actual PhysX separation response in static-pose test; no pairwise force/manifold measurement. Finger cases can be true physical occupancy. Compare original and derivative before judging defects.'}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
finally:app.close()
