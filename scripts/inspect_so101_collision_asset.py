"""Inspect imported collision primitives. No simulation stepping or hardware.

isaaclab.bat -p scripts/inspect_so101_collision_asset.py --visualizer none
Use --usd <cached asset> to inspect an existing import instead of converting.
"""
import argparse,json,sys
from pathlib import Path
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser()
parser.add_argument('--usd',type=Path)
parser.add_argument('--output',type=Path,default=Path('logs/validation/so101_collision_asset.json'))
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app
try:
    from pxr import Usd,UsdGeom,UsdPhysics
    ROOT=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(ROOT/'source'))
    settings=None
    if args.usd:
        usd_path=args.usd.resolve()
    else:
        from rebot_lab.so101_assets import SO101_PADDLE_CFG
        from isaaclab.sim.converters import UrdfConverter
        cfg=SO101_PADDLE_CFG.spawn.copy()
        settings={key:getattr(cfg,key,None) for key in
                  ['asset_path','collision_type','collision_from_visuals','merge_fixed_joints','merge_mesh','self_collision']}
        converter=UrdfConverter(cfg)
        usd_path=Path(converter.usd_path)
    stage=Usd.Stage.Open(str(usd_path))
    if stage is None: raise RuntimeError(f'Cannot open {usd_path}')
    targets=['paddle','gripper_link','moving_jaw_so101_v1_link']
    records=[]
    for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim): continue
        names=str(prim.GetPath()).split('/')
        # Imported geometry is hierarchical: moving jaw and paddle are descendants
        # of gripper_link. Attribute to the closest link, not the first target.
        body=next((n for n in reversed(names) if n in targets),None)
        if body is None: continue
        ancestor=prim
        collision_owner=None
        while ancestor and not ancestor.IsPseudoRoot():
            if ancestor.HasAPI(UsdPhysics.CollisionAPI):
                collision_owner=ancestor;break
            ancestor=ancestor.GetParent()
        if collision_owner is None: continue
        api=UsdPhysics.CollisionAPI(collision_owner)
        approximation=UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else None
        attrs={}
        for attr in prim.GetAttributes():
            n=attr.GetName()
            if any(s in n.lower() for s in ['collision','contactoffset','restoffset','approximation']):
                value=attr.Get()
                attrs[n]=value if isinstance(value,(str,int,float,bool,type(None))) else str(value)
        mesh=UsdGeom.Mesh(prim) if prim.IsA(UsdGeom.Mesh) else None
        points=mesh.GetPointsAttr().Get() if mesh else None
        bound=UsdGeom.Boundable(prim)
        extent=bound.GetExtentAttr().Get() if bound else None
        matrix=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        records.append({'body':body,'path':str(prim.GetPath()),'type':prim.GetTypeName(),
                        'collision_owner':str(collision_owner.GetPath()),
                        'collision_enabled':api.GetCollisionEnabledAttr().Get(),
                        'approximation':approximation,'point_count':len(points) if points is not None else None,
                        'extent_local':[[float(v) for v in p] for p in extent] if extent is not None else None,
                        'local_to_asset_transform':[[float(v) for v in row] for row in matrix],
                        'attributes':attrs,'instance_proxy':prim.IsInstanceProxy()})
    counts={n:sum(r['body']==n and r['collision_enabled'] is not False for r in records) for n in targets}
    result={'usd_path':str(usd_path),'import_settings':settings,'collision_geometry_counts':counts,
            'paddle_has_five_collision_primitives':counts['paddle']==5,
            'primitives':records,
            'scope':'Authored/imported USD collision shapes only, no PhysX cooked-hull penetration or dynamic contact validation.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
finally:
    app.close()
