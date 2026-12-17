"""Replay logged evaluation trajectories as pure USD; no physics/policy/real IO."""
import argparse,json,sys,time
from pathlib import Path
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser()
parser.add_argument('--frames',type=Path,required=True)
parser.add_argument('--media-dir',type=Path,required=True)
parser.add_argument('--scene-index',type=int,default=1)
parser.add_argument('--view',choices=['side','top','perspective'],default='perspective')
parser.add_argument('--label',default='model_299 evaluation')
parser.add_argument('--samples-only',action='store_true',help='Show recorded samples without interpolation')
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app
import numpy as np
import trimesh
import xml.etree.ElementTree as ET
import omni.usd
import omni.ui as ui
from pxr import UsdGeom,UsdLux,UsdShade,Gf,Vt,Sdf
from omni.kit.viewport.utility import get_active_viewport
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
from rebot_lab import so101_spec as spec
from rebot_lab.urdf_fk import UrdfChain,_rpy_to_mat

rows=[json.loads(line) for line in args.frames.read_text().splitlines() if line.strip()]
times=np.array([r['time_s'] for r in rows])
joint_deg=np.array([r['joint_deg'] for r in rows],dtype=float)
ball_local=np.array([r['ball_position_m'] for r in rows],dtype=float)
ball_velocity=np.array([r.get('ball_velocity_m_s',np.zeros_like(r['ball_position_m']).tolist()) for r in rows])
alive=np.array([r.get('alive_first_episode',[True]*len(r['joint_deg'])) for r in rows])
policy_actions=np.array([r['policy_action'] for r in rows]) if all('policy_action' in r for r in rows) else None
if not np.isfinite(joint_deg).all() or not np.isfinite(ball_local).all(): raise ValueError('Nonfinite replay data')
if np.any(np.diff(times)<=0): raise ValueError('Nonmonotonic frame times')
names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
if joint_deg.shape[-1]!=6: raise ValueError('Expected recorded six-joint order from check_so101_dynamic_task.py')
duration=float(times[-1]);scenes=joint_deg.shape[1]
omni.usd.get_context().new_stage()
stage=omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.)
world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())

def material(name,color):
    m=UsdShade.Material.Define(stage,'/World/Materials/'+name)
    shader=UsdShade.Shader.Define(stage,m.GetPath().AppendChild('Shader'))
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.8)
    m.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return m

robot_mat=material('Robot',(.65,.67,.70));tray_mat=material('Tray',(.42,.22,.08))
ball_mat=material('Ball',(1.,.25,.01))
links={}
for link in ET.parse(spec.PADDLE_PROTO_URDF).getroot().findall('link'):
    name=link.get('name');chain=UrdfChain(spec.PADDLE_PROTO_URDF,name)
    parent=UsdGeom.Xform.Define(stage,f'/World/Robot/{name}')
    links[name]=(chain,parent.AddTransformOp())
    for i,vis in enumerate(link.findall('visual')):
        origin=vis.find('origin');V=np.eye(4)
        if origin is not None:
            V[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            V[:3,:3]=_rpy_to_mat(*np.fromstring(origin.get('rpy','0 0 0'),sep=' '))
        geom=vis.find('geometry');m=geom.find('mesh');box=geom.find('box')
        if m is not None:
            mesh=trimesh.load(spec.ASSET_ROOT/m.get('filename'),force='mesh')
            mesh.apply_scale(np.fromstring(m.get('scale','1 1 1'),sep=' '))
        elif box is not None: mesh=trimesh.creation.box(extents=np.fromstring(box.get('size'),sep=' '))
        else: continue
        # Visual origin baked once. FK updates only the parent link transform.
        mesh.apply_transform(V)
        prim=UsdGeom.Mesh.Define(stage,f'/World/Robot/{name}/visual_{i}')
        prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices,dtype=np.float32)))
        prim.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces),3,dtype=np.int32)))
        prim.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(mesh.faces,dtype=np.int32).ravel()))
        prim.CreateSubdivisionSchemeAttr('none');prim.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(tray_mat if name=='paddle' else robot_mat)
ball=UsdGeom.Sphere.Define(stage,'/World/Ball');ball.CreateRadiusAttr(.02)
ball_op=ball.AddTranslateOp();UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(ball_mat)
trail=UsdGeom.BasisCurves.Define(stage,'/World/Trail')
trail.CreateTypeAttr('linear');trail.CreateWrapAttr('nonperiodic')
trail.CreateWidthsAttr([.001]);trail.SetWidthsInterpolation('constant')
trail.CreateDisplayColorAttr([Gf.Vec3f(.05,.35,1.)])
UsdLux.DomeLight.Define(stage,'/World/Light').CreateIntensityAttr(900)
camera=UsdGeom.Camera.Define(stage,'/World/Camera');camera_op=camera.AddTransformOp()
camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100));camera.CreateFocalLengthAttr(23)
target=Gf.Vec3d(.16,0,.16)

def set_view(view):
    eye={'side':(.16,.80,.18),'top':(.24,0,1.60),'perspective':(.60,.65,.46)}[view]
    up=Gf.Vec3d(1,0,0) if view=='top' else Gf.Vec3d(0,0,1)
    look_target=Gf.Vec3d(.24,0,.16) if view=='top' else target
    camera_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),look_target,up).GetInverse())
    get_active_viewport().camera_path='/World/Camera'

panel=ui.Window('Recorded policy evaluation - USD replay',width=540,height=160)
with panel.frame:
    with ui.VStack():
        ui.Label('EVALUATION RECORD REPLAY | '+args.label+' | not live physics')
        status=ui.Label('Loading recorded trajectory...')
        decision=ui.Label('')
        ui.Label(('Recorded samples, NO interpolation' if args.samples_only else 'Linear interpolation')+f' | log {1/np.median(np.diff(times)):.0f} Hz | {scenes} scenes')
        with ui.HStack():
            ui.Button('Side',clicked_fn=lambda:set_view('side'))
            ui.Button('Top',clicked_fn=lambda:set_view('top'))
            ui.Button('Perspective',clicked_fn=lambda:set_view('perspective'))
set_view(args.view)

# Offline renders of exact archived evaluation samples. No policy or physics steps.
import asyncio, hashlib
from omni.kit.viewport.utility import capture_viewport_to_file
args.media_dir.mkdir(parents=True,exist_ok=True)
viewport=get_active_viewport();viewport.set_texture_resolution((1280,720))
scene=args.scene_index
trail.GetPrim().SetActive(False)
panel.visible=False
assert 0<=scene<scenes
manifest=[]
for frame_number,scene in enumerate(range(16)):
    lo=int(np.searchsorted(times,0.5))
    angles=joint_deg[lo,scene];local=ball_local[lo,scene]
    q=dict(zip(names,np.deg2rad(angles)));tray=None
    for name,(chain,op) in links.items():
        T=chain.fk([q[n] for n in chain.joint_names]);op.Set(Gf.Matrix4d(T.T.tolist()))
        if name=='paddle':tray=T
    ball_op.Set(Gf.Vec3d(*(tray[:3,3]+tray[:3,:3]@local)))
    path=ball_local[:lo+1,scene].copy();path[:,2]=.002
    if len(path)<2:path=np.repeat(path,2,axis=0)
    points=path@tray[:3,:3].T+tray[:3,3]
    trail.CreateCurveVertexCountsAttr([len(points)]);trail.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    for _ in range(90 if frame_number==0 else 15):app.update()
    dest=args.media_dir/f'frame_{frame_number:04d}.png'
    capture=capture_viewport_to_file(viewport,str(dest))
    future=asyncio.ensure_future(capture.wait_for_result())
    started=time.perf_counter()
    while not future.done():
        app.update()
        if time.perf_counter()-started>20:raise RuntimeError('capture timed out')
    future.result()
    for _ in range(15):app.update()
    deadline=time.perf_counter()+15
    while not dest.exists() or dest.stat().st_size==0:
        app.update()
        if time.perf_counter()>deadline:raise RuntimeError(f"Image not written: {dest}")
    manifest.append(dict(file=dest.name,time_s=float(times[lo]),scene_index=scene,ball_xy_mm=(local[:2]*1000).tolist(),speed_mm_s=float(np.linalg.norm(ball_velocity[lo,scene,:2])*1000),hold=bool(policy_actions[lo,scene,2]<=0),alive=bool(alive[lo,scene])))
    if frame_number%50==0:print('CAPTURE',frame_number,flush=True)
(args.media_dir/'manifest.json').write_text(json.dumps(dict(source=str(args.frames),source_sha256=hashlib.sha256(args.frames.read_bytes()).hexdigest(),note='Isaac Lab USD replay of archived samples, 16 different scenes at t=0.5 s, no interpolation, no retraining',frames=manifest),indent=2),encoding='utf-8')
for _ in range(60):app.update()
app.close()
