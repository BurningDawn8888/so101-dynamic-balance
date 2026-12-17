"""Author the FK-transformed meshes as static USD. No physics or robot connection."""
import argparse,json,sys,time
from pathlib import Path
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser()
parser.add_argument('--view',choices=['side','top','perspective'],default='side')
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app
import numpy as np
import trimesh
import xml.etree.ElementTree as ET
import omni.usd
from pxr import UsdGeom,UsdLux,UsdShade,Gf,Vt,Sdf
from omni.kit.viewport.utility import get_active_viewport
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
from rebot_lab import so101_spec as spec
from rebot_lab.urdf_fk import UrdfChain,_rpy_to_mat
data=json.loads((ROOT/'logs/calib/so101_static_side_review.json').read_text())
saved=json.loads((ROOT/'logs/calib/so101_manual_level_reference.json').read_text())
if data['saved_at']!=saved['saved_at'] or data['max_error_px']>20:
    raise RuntimeError('Stale or failed static review fit')
q={n:np.deg2rad(v) for n,v in data['sim_reference_deg'].items()}
q['gripper']=spec.PADDLE_GRIPPER_CLOSED
omni.usd.get_context().new_stage()
stage=omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage,1.)
world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
def material(name,color):
    m=UsdShade.Material.Define(stage,'/World/Materials/'+name)
    s=UsdShade.Shader.Define(stage,m.GetPath().AppendChild('Shader'))
    s.CreateIdAttr('UsdPreviewSurface')
    s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.8)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    return m
robot_mat=material('Robot',(.45,.47,.50))
tray_mat=material('Tray',(.42,.22,.08))
ball_mat=material('Ball',(1,.25,.01))
body_report={}
for link in ET.parse(spec.PADDLE_PROTO_URDF).getroot().findall('link'):
    name=link.get('name');chain=UrdfChain(spec.PADDLE_PROTO_URDF,name)
    T=chain.fk([q[n] for n in chain.joint_names]);body_report[name]=T.tolist()
    for i,vis in enumerate(link.findall('visual')):
        o=vis.find('origin');V=np.eye(4)
        if o is not None:
            V[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
            V[:3,:3]=_rpy_to_mat(*np.fromstring(o.get('rpy','0 0 0'),sep=' '))
        g=vis.find('geometry');m=g.find('mesh');b=g.find('box')
        if m is not None:
            mesh=trimesh.load(spec.ASSET_ROOT/m.get('filename'),force='mesh')
            mesh.apply_scale(np.fromstring(m.get('scale','1 1 1'),sep=' '))
        elif b is not None: mesh=trimesh.creation.box(extents=np.fromstring(b.get('size'),sep=' '))
        else: continue
        mesh.apply_transform(T@V)
        prim=UsdGeom.Mesh.Define(stage,f'/World/Robot/{name}/visual_{i}')
        prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices,dtype=np.float32)))
        prim.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces),3,dtype=np.int32)))
        prim.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(mesh.faces,dtype=np.int32).ravel()))
        prim.CreateSubdivisionSchemeAttr('none')
        prim.CreateDoubleSidedAttr(True)
        color=(.55,.32,.12) if name=='paddle' else (.85,.86,.88)
        mat=vis.find('material/color')
        if mat is not None: color=tuple(np.fromstring(mat.get('rgba'),sep=' ')[:3])
        prim.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(tray_mat if name=='paddle' else robot_mat)
tray=np.array(body_report['paddle'])
ballpos=tray[:3,3]+tray[:3,:3]@np.array([.035,0,.021])
ball=UsdGeom.Sphere.Define(stage,'/World/Ball');ball.CreateRadiusAttr(.02)
ball.AddTranslateOp().Set(Gf.Vec3d(*ballpos));ball.CreateDisplayColorAttr([Gf.Vec3f(1,.35,.02)])
UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(ball_mat)
light=UsdLux.DomeLight.Define(stage,'/World/Light');light.CreateIntensityAttr(650)
camera=UsdGeom.Camera.Define(stage,'/World/Camera')
target=Gf.Vec3d(.16,0,.16)
eye={'side':(.16,.80,.18),'top':(.16,0,1.25),'perspective':(.60,.65,.46)}[args.view]
up=Gf.Vec3d(1,0,0) if args.view=='top' else Gf.Vec3d(0,0,1)
camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),target,up).GetInverse())
camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
camera.CreateFocalLengthAttr(23)
get_active_viewport().camera_path='/World/Camera'
import omni.ui as ui
def set_view(view):
    eyes={'side':(.16,.80,.18),'top':(.16,0,1.25),'perspective':(.60,.65,.46)}
    up=Gf.Vec3d(1,0,0) if view=='top' else Gf.Vec3d(0,0,1)
    UsdGeom.Xformable(camera).GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eyes[view]),target,up).GetInverse())
panel=ui.Window('Static review - no physics / no policy',width=330,height=100)
panel.position_x=1040
panel.position_y=520
with panel.frame:
    with ui.VStack():
        ui.Label('Visual-fit candidate; motor directions unverified')
        with ui.HStack():
            ui.Button('Side',clicked_fn=lambda:set_view('side'))
            ui.Button('Top',clicked_fn=lambda:set_view('top'))
            ui.Button('Perspective',clicked_fn=lambda:set_view('perspective'))
out=ROOT/'output/static_model';out.mkdir(parents=True,exist_ok=True)
stage.GetRootLayer().Export(str(out/'so101_static_review.usda'))
(out/'static_fk_transforms.json').write_text(json.dumps(body_report,indent=2))
print('STATIC USD READY: authored FK mesh coordinates, no articulation, no physics, no policy',flush=True)
while app.is_running():
    app.update();time.sleep(1/60)
app.close()
