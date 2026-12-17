"""Render actual URDF geometry at fixed joint angles; no policy or physics."""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'source'))
from rebot_lab import so101_spec as spec
from rebot_lab.urdf_fk import UrdfChain, _rpy_to_mat
q = dict(zip(spec.JOINT_NAMES, np.deg2rad([3.25,-47,46,14,88.7,-10])))
q['gripper']=spec.PADDLE_GRIPPER_CLOSED
tree = ET.parse(spec.PADDLE_PROTO_URDF)
meshes=[]
ref=UrdfChain(spec.PADDLE_PROTO_URDF, 'gripper_frame_link')
Tref=ref.fk([q[n] for n in ref.joint_names])
for link in tree.getroot().findall('link'):
    name=link.get('name')
    chain=UrdfChain(spec.PADDLE_PROTO_URDF,name)
    T=chain.fk([q[n] for n in chain.joint_names])
    for vis in link.findall('visual'):
        o=vis.find('origin'); V=np.eye(4)
        if o is not None:
            V[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
            V[:3,:3]=_rpy_to_mat(*np.fromstring(o.get('rpy','0 0 0'),sep=' '))
        g=vis.find('geometry'); m=g.find('mesh'); b=g.find('box')
        if m is not None: mesh=trimesh.load(spec.ASSET_ROOT/m.get('filename'),force='mesh')
        elif b is not None: mesh=trimesh.creation.box(extents=np.fromstring(b.get('size'),sep=' '))
        else: continue
        mesh.apply_transform(np.linalg.inv(Tref)@T@V)
        # Display coordinates: outward = frame Z, lateral = frame Y, up = -frame X.
        mesh.vertices=mesh.vertices[:,[2,1,0]]*np.array([1,1,-1])*1000
        meshes.append((name,mesh))
out=ROOT/'output'/'static_model'; out.mkdir(parents=True,exist_ok=True)
for view,elev,azim in [('side',0,-90),('top',90,-90)]:
    fig=plt.figure(figsize=(12,8)); ax=fig.add_subplot(projection='3d',proj_type='ortho')
    for name,m in meshes:
        if name not in ['gripper_link','moving_jaw_so101_v1_link','paddle']: continue
        col=Poly3DCollection(m.triangles,linewidths=0,rasterized=True)
        base=np.array([0.74,0.52,0.33]) if name=='paddle' else np.array([0.85,0.86,0.88])
        shade=0.55+0.45*np.abs(m.face_normals@np.array([0.3,0.4,0.866]))
        col.set_facecolor(np.clip(base[None,:]*shade[:,None],0,1)); ax.add_collection3d(col)
    ax.set(xlim=(-105,110),ylim=(-100,100),zlim=(-75,75),xlabel='Outward (mm)',ylabel='Lateral (mm)',zlabel='Jaw normal (mm)')
    ax.set_box_aspect((215,200,150)); ax.view_init(elev,azim)
    ax.set_title('URDF static geometry: '+view+' view (gripper-local axes)')
    if view=='side':
        ax.plot([-61.077,108.923],[-90,-90],[1,1],color='red',linewidth=2,label='Base plate centre section')
        ax.legend()
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out/(view+'.png'),dpi=150); plt.close(fig)
print(out)
fig,ax=plt.subplots(figsize=(12,5))
for name,m in meshes:
    if name not in ['gripper_link','moving_jaw_so101_v1_link']: continue
    section=m.section(plane_origin=[0,0,0],plane_normal=[0,1,0])
    if section is not None:
        for line in section.discrete: ax.plot(line[:,0],line[:,2],color='#444444',lw=1)
ax.add_patch(plt.Rectangle((-61.077,0.000010205371),170,2,color='#bc8553'))
ax.set(xlim=(-75,30),ylim=(-12,24),xlabel='Outward (mm)',ylabel='Height (mm)',title='Centre section: closed jaws around 2 mm base (rim omitted from section)')
ax.set_aspect('equal'); ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(out/'contact_section.png',dpi=170)
