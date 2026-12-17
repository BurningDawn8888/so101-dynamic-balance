"""Offline scipy convex-hull occupancy, NOT PhysX cooked collision validation."""
import json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'source'))
from rebot_lab import so101_spec as spec
from rebot_lab.urdf_fk import UrdfChain,_rpy_to_mat
reference=json.loads((ROOT/'docs/so101_ab/accepted_static_20261216/static_review.json').read_text())
q={n:np.deg2rad(v) for n,v in reference['sim_reference_deg'].items()}
q['gripper']=spec.PADDLE_GRIPPER_CLOSED
chain=UrdfChain(spec.PADDLE_PROTO_URDF,'paddle');inv=np.linalg.inv(chain.fk([q[n] for n in chain.joint_names]))
def grid(xs,ys,zs): return np.array(np.meshgrid(xs,ys,zs,indexing='ij')).reshape(3,-1).T
def summary(p):
    return {'count':len(p),'bounds_mm':np.array([p.min(0),p.max(0)]).tolist() if len(p) else None}
samples={
 'base_midplane':grid(np.arange(-84,85,2),np.arange(-84,85,2),[0]),
 'near_rim':grid([-84.5,-83.5,-82.5],np.arange(-80,81,2),np.arange(2,11,2)),
 'above_tray':grid(np.arange(-80,81,2),np.arange(-80,81,2),np.arange(2,42,2)),
 'central_patch_above_tray':grid(np.arange(-10,11,2),np.arange(-10,11,2),np.arange(2,42,2)),
}
centers=grid(np.arange(-60,61,4),np.arange(-60,61,4),[21])
# Finite sphere surface points: positive detections prove sampled intersection;
# negative detections are not an exhaustive sphere-vs-polytope clearance result.
k=np.arange(128);z=1-2*(k+.5)/128;phi=k*np.pi*(3-np.sqrt(5))
dirs=np.c_[np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z]
records=[]
for link in ET.parse(spec.PADDLE_PROTO_URDF).getroot().findall('link'):
    if link.get('name') not in ['gripper_link','moving_jaw_so101_v1_link']:continue
    chain=UrdfChain(spec.PADDLE_PROTO_URDF,link.get('name'));T=chain.fk([q[n] for n in chain.joint_names])
    for index,col in enumerate(link.findall('collision')):
        m=col.find('geometry/mesh')
        if m is None:continue
        mesh=trimesh.load(spec.ASSET_ROOT/m.get('filename'),force='mesh')
        mesh.apply_scale(np.fromstring(m.get('scale','1 1 1'),sep=' '))
        o=col.find('origin');V=np.eye(4)
        if o is not None:
            V[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
            V[:3,:3]=_rpy_to_mat(*np.fromstring(o.get('rpy','0 0 0'),sep=' '))
        pts=trimesh.transform_points(mesh.vertices,inv@T@V)*1000
        hull=ConvexHull(pts);eq=hull.equations
        def inside(p):
            return np.concatenate([np.all(chunk@eq[:,:3].T+eq[:,3]<=-1e-4,axis=1) for chunk in np.array_split(p,max(1,len(p)//1000))])
        zones={n:summary(p[inside(p)]) for n,p in samples.items()}
        sphere_points=(centers[:,None,:]+20*dirs[None,:,:]).reshape(-1,3)
        hit=inside(sphere_points).reshape(len(centers),128).any(1)
        physical_mesh=mesh.copy();physical_mesh.apply_transform(inv@T@V);physical_mesh.apply_scale(1000)
        probes={}
        for cx in [0,35,-8,-24,-40]:
            sp=np.array([cx,0,21])+20*dirs
            h=inside(sp);tri=physical_mesh.contains(sp)
            probes[str(cx)]={'hull_inside':int(h.sum()),'triangle_inside':int(tri.sum()),
                             'false_fill_samples':int((h&~tri).sum())}
        basepoints=samples['base_midplane'];baseh=inside(basepoints)
        actual_base=physical_mesh.contains(basepoints[baseh])
        reset_xy=[(0,0),(35,0),(5,40),(5,-40),(30,30),(30,-30),(55,0),(55,40)]
        reset_points=np.array([[x+dx,y+dy,21] for x,y in reset_xy for dx,dy in [(0,0),(-2,-2),(-2,2),(2,-2),(2,2)]])
        _,distance,_=trimesh.proximity.closest_point(physical_mesh,reset_points)
        reset_inside=physical_mesh.contains(reset_points)
        reset_checks=[{'center_mm':p.tolist(),'triangle_surface_clearance_mm':float(d-20),
                       'sphere_intersects_triangle':bool(d<20 or ins)} for p,d,ins in zip(reset_points,distance,reset_inside)]
        records.append({'body':link.get('name'),'mesh':m.get('filename'),'hull_bounds_mm':summary(pts)['bounds_mm'],
          'triangle_mesh_watertight':bool(physical_mesh.is_watertight),
          'ball_probe_hull_vs_triangle':probes,
          'base_hull_overlap_actual_triangle_inside_count':int(actual_base.sum()),
          'reset_position_triangle_checks':reset_checks,
          'hull_volume_mm3':float(hull.volume),'sampled_overlap':zones,
          'sphere_surface_intersection_centers':summary(centers[hit]),
          'center_ball_intersects_sampled_surface':bool(inside(np.array([0,0,21])+20*dirs).any()),
          'display_ball_intersects_sampled_surface':bool(inside(np.array([35,0,21])+20*dirs).any())})
report={'method':'scipy.spatial.ConvexHull on URDF collision mesh vertices in accepted-pose paddle coordinates; not PhysX cooked hulls',
 'axes':'paddle +X outward, +Z above base; base top z=1 mm; near rim x=-83.5 mm',
 'sampling':'2 mm volume grid; near rim 1 mm X grid; ball centers 4 mm XY grid at z=21 mm, radius20 mm with128 surface samples',
 'interpretation':'Positive occupancy is overlap for this ideal hull; negative sampled result does not prove clearance. Fixed clamp overlap need not cause dynamics when self collisions are disabled. Above-tray overlap can be intended physical jaw occupancy; this test does not isolate extra hull volume from real mesh material.',
 'records':records}
out=ROOT/'logs/validation/so101_collision_hulls.json';out.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
