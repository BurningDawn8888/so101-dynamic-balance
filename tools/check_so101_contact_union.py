"""CPU sampled comparison of fixed-shell decomposition with true triangles."""
import json, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'source'))
from rebot_lab import so101_spec as spec
from rebot_lab.urdf_fk import UrdfChain, _rpy_to_mat
manifest = json.loads((ROOT/'assets/so101/contact_v1/manifest.json').read_text())
record = manifest['meshes'][0]
mesh = trimesh.load(record['source'], force='mesh')
parts = [trimesh.load(ROOT/p, force='mesh') for p in record['part_files']]
equations = [ConvexHull(p.vertices).equations for p in parts]
def union_inside(points):
    result = np.zeros(len(points), dtype=bool)
    for eq in equations:
        result |= np.all(points @ eq[:, :3].T + eq[:, 3] < -1e-7, axis=1)
    return result
rng = np.random.default_rng(1)
p = rng.uniform(mesh.bounds[0], mesh.bounds[1], (12000, 3))
old = mesh.convex_hull.contains(p)
actual = mesh.contains(p)
new = union_inside(p)
ref = json.loads((ROOT/'docs/so101_ab/accepted_static_20261216/static_review.json').read_text())
q = {n:np.deg2rad(v) for n,v in ref['sim_reference_deg'].items()}
q['gripper'] = spec.PADDLE_GRIPPER_CLOSED
def fk(body):
    c = UrdfChain(spec.PADDLE_PROTO_URDF, body)
    return c.fk([q[n] for n in c.joint_names])
col = ET.parse(spec.PADDLE_PROTO_URDF).find(".//link[@name='gripper_link']/collision[2]")
origin = col.find('origin'); local = np.eye(4)
if origin is not None:
    local[:3,3] = np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
    local[:3,:3] = _rpy_to_mat(*np.fromstring(origin.get('rpy','0 0 0'),sep=' '))
scale = np.fromstring(col.find('geometry/mesh').get('scale','1 1 1'),sep=' ')
transform = np.linalg.inv(fk('paddle')) @ fk('gripper_link') @ local
grid = np.array(np.meshgrid(np.arange(-84,85,2),np.arange(-84,85,2),[0],indexing='ij')).reshape(3,-1).T
sample = trimesh.transform_points(grid/1000, np.linalg.inv(transform))/scale
eq = ConvexHull(mesh.vertices).equations
old_base = np.all(sample@eq[:,:3].T+eq[:,3]<-1e-7,axis=1)
base = sample[old_base]
base_new = union_inside(base)
base_actual = mesh.contains(base)
report = {'method':'CPU union of scipy convex hulls; not PhysX cooked geometry; finite sampling only',
 'parts':len(parts),'random_samples':len(p),
 'random_old_false_fill':int((old&~actual).sum()),
 'random_new_false_fill':int((new&~actual).sum()),
 'random_true_material_samples':int(actual.sum()),
 'random_true_material_missing_from_union':int((actual&~new).sum()),
 'base_old_hull_inside':len(base),'base_true_triangle_inside':int(base_actual.sum()),
 'base_union_inside':int(base_new.sum()),
 'base_false_fill_removed':int((~base_actual&~base_new).sum())}
out=ROOT/'logs/validation/so101_contact_union.json'
out.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
