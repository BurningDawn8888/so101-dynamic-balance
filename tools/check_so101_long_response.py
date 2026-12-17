"""CPU validation of V5 filter state and reset clearance; no hardware/GPU."""
import importlib.util
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'source'))
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m

pkg = ROOT/'source/rebot_lab/tasks/so101_dynamic_balance_real_response'
data = load('long_data', pkg/'long_response_data.py')
filter_mod = load('response', pkg/'tensor_response.py')
old = json.loads((ROOT/'output/real_actuator_fit_20261216/fit.json').read_text())
new = json.loads((ROOT/'output/long_real_actuator_fit_20261216/fit.json').read_text())
f = filter_mod.ResponseFilter(3, 'cpu', 1/120)
f.width_pos[:] = .03
f.width_neg[:] = .01
f.delay_steps[:] = 5
f.tau[:] = .05
before = [x[:, 0].clone() for x in (f.width_pos, f.width_neg, f.tau, f.delay_steps)]
ids = torch.arange(3)
data.assign_j5(f, ids, old['joints']['wrist_roll'], new['joints']['wrist_roll'],
               torch.tensor([0., .5, 1.]), torch.ones(3), 1/120)
assert all(torch.equal(a, b[:, 0]) for a, b in zip(before, (f.width_pos, f.width_neg, f.tau, f.delay_steps)))
assert abs(float(torch.rad2deg(f.width_pos[0, 1]))-old['joints']['wrist_roll']['positive_width_deg']) < 1e-6
assert abs(float(torch.rad2deg(f.width_pos[2, 1]))-new['joints']['wrist_roll']['positive_width_deg']) < 1e-6
data.initialize_zero_consistent_history(f, ids, torch.tensor([[0., 1.], [.5, .5], [1., 0.]]))
for _ in range(100):
    assert torch.equal(f.apply(torch.zeros((3, 2))), torch.zeros((3, 2))), 'Initial history moved zero pose'
# Partial reset must not overwrite another live environment.
f.history[:, 2] = .123
data.initialize_zero_consistent_history(f, torch.tensor([0, 1]), torch.full((2, 2), .5))
assert torch.all(f.history[:, 2] == .123)

from rebot_lab import so101_spec as spec
from rebot_lab.urdf_fk import UrdfChain, _rpy_to_mat
ref = json.loads((ROOT/'docs/so101_ab/accepted_static_20261216/static_review.json').read_text())
q = {n:np.deg2rad(v) for n,v in ref['sim_reference_deg'].items()}
q['gripper'] = spec.PADDLE_GRIPPER_CLOSED
urdf = ROOT/'assets/so101/contact_v1/so101_contact_v1.urdf'
def fk(link):
    chain = UrdfChain(urdf, link)
    return chain.fk([q[n] for n in chain.joint_names])
inv = np.linalg.inv(fk('paddle'))
centres = np.array([[x,y,.0215] for x,y in data.EXTENDED_STARTS])
records = []
for link in ET.parse(urdf).getroot().findall('link'):
    name = link.get('name')
    if name not in ('gripper_link', 'moving_jaw_so101_v1_link', 'paddle'):
        continue
    T = inv @ fk(name)
    for index, col in enumerate(link.findall('collision')):
        # The bottom is the intended supporting contact, not an obstacle.
        if name == 'paddle' and col.get('name') == 'tray_part_0':
            continue
        origin = col.find('origin')
        V = np.eye(4)
        if origin is not None:
            V[:3,3] = np.fromstring(origin.get('xyz','0 0 0'), sep=' ')
            V[:3,:3] = _rpy_to_mat(*np.fromstring(origin.get('rpy','0 0 0'), sep=' '))
        mesh_el = col.find('geometry/mesh')
        box = col.find('geometry/box')
        if mesh_el is not None:
            path = Path(mesh_el.get('filename'))
            if not path.is_absolute(): path = spec.ASSET_ROOT/path
            mesh = trimesh.load(path, force='mesh')
            mesh.apply_scale(np.fromstring(mesh_el.get('scale','1 1 1'), sep=' '))
        elif box is not None:
            mesh = trimesh.creation.box(extents=np.fromstring(box.get('size'), sep=' '))
        else:
            raise ValueError(f'Unvalidated geometry in {name}/{index}')
        mesh.apply_transform(T @ V)
        _, distances, _ = trimesh.proximity.closest_point(mesh, centres)
        inside = mesh.contains(centres)
        clearances = distances-.02
        assert not inside.any() and clearances.min() >= -1e-6, (name, index, clearances.tolist())
        records.append({'body':name, 'collision':index, 'clearance_mm':(clearances*1000).tolist()})
report = {'filter_checks':'pass: endpoint interpolation, J4 unchanged, zero output with randomized prehistory, partial reset isolation',
          'method':'Exact closest point to imported collision triangles plus inside test; NOT PhysX cooked-hull validation',
          'starts_m':data.EXTENDED_STARTS, 'max_radius_mm':float(np.linalg.norm(centres[:,:2],axis=1).max()*1000),
          'minimum_obstacle_clearance_mm':min(min(r['clearance_mm']) for r in records),
          'records':records}
out = ROOT/'output/long_real_actuator_fit_20261216/v5_cpu_validation.json'
out.write_text(json.dumps(report, indent=2))
print(json.dumps({k:v for k,v in report.items() if k != 'records'}, indent=2))
