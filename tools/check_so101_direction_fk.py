import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'source'))
from rebot_lab.urdf_fk import UrdfChain
from rebot_lab import so101_spec as spec
r=json.loads((ROOT/'docs/so101_ab/accepted_static_20261216/static_review.json').read_text())
c=UrdfChain(spec.PADDLE_PROTO_URDF,'paddle');q=np.deg2rad([r['sim_reference_deg'][n] for n in c.joint_names])
for name in ['wrist_flex','wrist_roll']:
 a=q.copy();b=q.copy();i=c.joint_names.index(name);a[i]+=np.deg2rad(1);b[i]-=np.deg2rad(1)
 # gravity projected into tray coordinates, normalized by g
 ga=c.fk(a)[:3,:3].T@np.array([0,0,-1]);gb=c.fk(b)[:3,:3].T@np.array([0,0,-1])
 print(name,'gravity_xy derivative per deg',(ga[:2]-gb[:2])/2)
