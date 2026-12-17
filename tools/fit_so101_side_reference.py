"""Fit a static review pose to the paired side photo. Not a motor calibration."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
from rebot_lab import so101_spec as spec
from rebot_lab.urdf_fk import UrdfChain
source=ROOT/'logs/calib/so101_manual_level_reference.json'
saved=json.loads(source.read_text(encoding='utf-8'))
real=dict(zip(saved['joint_names'],saved['measured_arm_deg']))
chain=UrdfChain(spec.PADDLE_PROTO_URDF,'paddle')
# Approximate axis centres and base endpoints from the supplied side photo.
obs=np.array([[609,702],[698,626],[569,585],[279,586],[465,594]],float)
def model(x):
    q=np.deg2rad([0,*x[:4]])
    frames=chain.fk_all(q); T=frames['paddle']
    p=np.vstack([frames[n][:3,3] for n in ['upper_arm_link','lower_arm_link','wrist_link']]+
                [T[:3,3]+T[:3,:3]@np.array([s*.085,-.085,0]) for s in [1,-1]])
    points=p[:,[0,2]]*[-1,-1]
    a=np.deg2rad(x[4]);R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return points@R.T*x[5]+x[6:8],T
def residual(x):
    uv,T=model(x)
    return np.r_[((uv-obs)/5).ravel(),(T[:3,2]-[0,0,1])*100,
                 (x[0]-real['shoulder_lift'])/40,(x[1]-real['elbow_flex'])/40]
fit=least_squares(residual,[-60,46,14,2.789,2,1100,675,825],
 bounds=([-90,0,-60,-20,-10,700,400,600],[-20,90,60,20,10,1700,1000,1100]))
uv,T=model(fit.x)
sim=dict(zip(saved['joint_names'],[real['shoulder_pan'],*fit.x[:4]]))
report={'status':'static_review_only','source_reference':str(source),'saved_at':saved['saved_at'],
 'real_reference_deg':real,'sim_reference_deg':sim,
 'offset_candidate_deg':{n:sim[n]-real[n] for n in real},
 'direction_verified':False,'eligible_for_training':False,
 'method':'Side-photo XZ similarity fit, level-tray constraint; top photo used to check jaw orientation.',
 'limitations':'Manual landmarks and approximate side projection; offsets are visual-fit candidates, not motor calibration. Direction cannot be identified from a static pose.',
 'observed_px':obs.tolist(),'projected_px':uv.tolist(),
 'max_error_px':float(np.max(np.linalg.norm(uv-obs,axis=1))),
 'tray_normal':T[:3,2].tolist()}
out=ROOT/'logs/calib/so101_static_side_review.json'
out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
