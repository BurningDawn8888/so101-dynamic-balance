"""Create collision-only decomposition derivative; never alter accepted asset."""
import copy,hashlib,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh,coacd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'source'))
from rebot_lab import so101_spec as spec
out=ROOT/'assets/so101/contact_v1';out.mkdir(parents=True,exist_ok=True)
tree=ET.parse(spec.PADDLE_PROTO_URDF);records=[]
for link in tree.getroot().findall('link'):
    if link.get('name') not in ['gripper_link','moving_jaw_so101_v1_link']:continue
    for i,col in enumerate(list(link.findall('collision'))):
        meshnode=col.find('geometry/mesh')
        if meshnode is None:continue
        source=spec.ASSET_ROOT/meshnode.get('filename')
        if source.stem!='wrist_roll_follower_so101_v1':continue
        mesh=trimesh.load(source,force='mesh')
        # Original tri-mesh vs single hull at deterministic random interior-hull samples.
        rng=np.random.default_rng(1);p=rng.uniform(mesh.bounds[0],mesh.bounds[1],(12000,3))
        h=mesh.convex_hull.contains(p);actual=mesh.contains(p)
        parts=coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices),np.asarray(mesh.faces)),
            threshold=.05,max_convex_hull=-1,resolution=1000,mcts_iterations=20,merge=False,seed=0)
        link.remove(col);paths=[]
        for k,(v,f) in enumerate(parts):
            part=trimesh.Trimesh(v,f,process=False)
            path=out/f'{link.get("name")}_{i}_{k}.stl';part.export(path)
            new=copy.deepcopy(col);new.set('name',f'contact_{i}_{k}')
            new.find('geometry/mesh').set('filename',str(path).replace('\\','/'))
            link.append(new);paths.append(str(path.relative_to(ROOT)))
        records.append({'body':link.get('name'),'source':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
          'watertight':bool(mesh.is_watertight),'hull_inside_samples':int(h.sum()),
          'hull_false_fill_samples':int((h&~actual).sum()),'sample_count':len(p),
          'hull_false_fill_estimate_mm3':float(np.prod(mesh.extents)*1e9*np.mean(h&~actual)),
          'convex_parts':len(parts),'part_files':paths})
        print(records[-1],flush=True)
for m in tree.getroot().findall('.//mesh'):
    p=Path(m.get('filename'))
    if not p.is_absolute():m.set('filename',str(spec.ASSET_ROOT/p).replace('\\','/'))
asset=out/'so101_contact_v1.urdf';ET.indent(tree);tree.write(asset,encoding='utf-8',xml_declaration=True)
report={'source':str(spec.PADDLE_PROTO_URDF),'source_sha256':hashlib.sha256(spec.PADDLE_PROTO_URDF.read_bytes()).hexdigest(),
 'derivative':str(asset),'visuals_unchanged_except_absolute_paths':True,'joints_inertials_tray_unchanged':True,
 'coacd_settings':{'threshold':.05,'max_convex_hull':-1,'resolution':1000,'mcts_iterations':20,'merge':False,'seed':0},
 'scope':'Only fixed finger housing decomposed; motor and moving finger retain original collision meshes.',
 'limitations':'Triangle mesh contains requires closed manifold; random sample counts are approximate. CoACD approximation still requires PhysX contact verification.',
 'meshes':records}
(out/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(asset)
