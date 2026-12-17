"""Render full actual URDF meshes at the static review candidate pose."""
import json,sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
from rebot_lab import so101_spec as spec
from rebot_lab.urdf_fk import UrdfChain,_rpy_to_mat
data=json.loads((ROOT/'logs/calib/so101_static_side_review.json').read_text())
q={n:np.deg2rad(v) for n,v in data['sim_reference_deg'].items()}
q['gripper']=spec.PADDLE_GRIPPER_CLOSED
meshes=[]
for link in ET.parse(spec.PADDLE_PROTO_URDF).getroot().findall('link'):
    name=link.get('name');chain=UrdfChain(spec.PADDLE_PROTO_URDF,name)
    T=chain.fk([q[n] for n in chain.joint_names])
    for vis in link.findall('visual'):
        o=vis.find('origin');V=np.eye(4)
        if o is not None:
            V[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
            V[:3,:3]=_rpy_to_mat(*np.fromstring(o.get('rpy','0 0 0'),sep=' '))
        g=vis.find('geometry');m=g.find('mesh');b=g.find('box')
        if m is not None: mesh=trimesh.load(spec.ASSET_ROOT/m.get('filename'),force='mesh')
        elif b is not None: mesh=trimesh.creation.box(extents=np.fromstring(b.get('size'),sep=' '))
        else: continue
        mesh.apply_transform(T@V);meshes.append((name,mesh))
out=ROOT/'output/static_model';out.mkdir(parents=True,exist_ok=True)
for name,elev,azim in [('full_side',0,90),('full_top',90,0),('full_perspective',22,55)]:
    fig=plt.figure(figsize=(12,8));ax=fig.add_subplot(projection='3d',proj_type='ortho')
    for link,m in meshes:
        p=Poly3DCollection(m.triangles,linewidths=0,rasterized=True)
        base=np.array([.62,.40,.20]) if link=='paddle' else np.array([.83,.84,.86])
        shade=.45+.55*np.abs(m.face_normals@np.array([.25,.4,.88]))
        p.set_facecolor(np.clip(base[None,:]*shade[:,None],0,1));ax.add_collection3d(p)
    ax.set(xlim=(-.10,.43),ylim=(-.265,.265),zlim=(-.04,.33))
    ax.set_box_aspect((.53,.53,.37));ax.view_init(elev,azim);ax.set_axis_off()
    ax.set_title('Static geometry review - '+name.replace('full_','')+'\nPhoto-fit candidate; no policy, no motor commands')
    fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=160);plt.close(fig)
print(out)
