"""Offline mesh contact measurements in millimetres, no hardware access."""
exec(open(__file__.replace('check_so101_grip_contact.py','render_so101_static.py'),encoding='utf-8').read().split('out=ROOT')[0])
from scipy.optimize import brentq
from rebot_lab.urdf_fk import _axis_angle
moving=next(m for n,m in meshes if n=='moving_jaw_so101_v1_link')
chain=UrdfChain(spec.PADDLE_PROTO_URDF,'moving_jaw_so101_v1_link')
old=chain.fk([q[n] for n in chain.joint_names])
D=np.eye(4); D[:3,:3]=np.array([[0,0,1],[0,1,0],[-1,0,0]])*1000
local=trimesh.transform_points(moving.vertices,np.linalg.inv(D@np.linalg.inv(Tref)@old))
def upper_height(angle):
    pose=chain.fk([angle if n=='gripper' else q[n] for n in chain.joint_names])
    v=trimesh.transform_points(local,D@np.linalg.inv(Tref)@pose)
    return v[v[:,0]>-61.077,2].min()
angle=brentq(lambda a:upper_height(a)-2.000010205371,-0.174533,0.2)
print('FITTED J6 radians/degrees',angle,np.rad2deg(angle),'upper contact',upper_height(angle))
for name,m in meshes:
    if name in ['gripper_link','moving_jaw_so101_v1_link']:
        v=m.vertices
        if name=='gripper_link':
            for height in [0.1,1,2]:
                sec=m.section(plane_origin=[0,0,height],plane_normal=[0,0,1])
                if sec is not None: print('PLANE',height,'xmax',sec.vertices[:,0].max())
        s=v[(v[:,0]>=-65)&(v[:,0]<=105)&(abs(v[:,1])<=85)]
        if len(s):
            print('FULL footprint',name,s[s[:,2].argmin()],s[s[:,2].argmax()])
        for a,b in [(-65,-45),(-45,-25),(-25,-5),(-5,5)]:
            s=v[(v[:,0]>=a)&(v[:,0]<=b)&(abs(v[:,1])<10)]
            print(name,a,b, 'z range', (s[:,2].min(),s[:,2].max()) if len(s) else None)
