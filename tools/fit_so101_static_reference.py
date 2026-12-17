"""Single-photo geometric fit for static review ONLY, not a deployment calibration."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
from rebot_lab.urdf_fk import UrdfChain
from rebot_lab import so101_spec as spec
ref_path=ROOT/'logs/calib/so101_manual_level_reference.json'
ref=json.loads(ref_path.read_text(encoding='utf-8'))
saved=dict(zip(ref['joint_names'],ref['measured_arm_deg']))
chain=UrdfChain(spec.PADDLE_PROTO_URDF,'paddle')
# Manually identified image features, in the supplied 1280x960 j6.png.
# Occlusion, lens distortion and the cardboard shape limit absolute accuracy.
pixels=np.array([[942,660],[1132,488],[811,426],
                 [346,490],[622,477],[676,430],[454,444]],dtype=float)
labels=['J2 axis','J3 axis','J4 axis','tray outer near','tray inner near',
        'tray inner far','tray outer far']
local=np.array([[.085,-.085,0],[-.085,-.085,0],[-.085,.085,0],[.085,.085,0]])

def geometry(x):
    q=np.deg2rad([saved['shoulder_pan'],x[0],x[1],x[2],x[3]])
    frames=chain.fk_all(q)
    T=frames['paddle']
    points=np.vstack([frames[n][:3,3] for n in ['upper_arm_link','lower_arm_link','wrist_link']]
                     +[(local@T[:3,:3].T+T[:3,3])])
    return points,T

def project(x):
    pts,T=geometry(x)
    yaw,elev,roll=np.deg2rad(x[4:7])
    eye_dir=np.array([np.cos(elev)*np.cos(yaw),np.cos(elev)*np.sin(yaw),np.sin(elev)])
    right=np.array([-np.sin(yaw),np.cos(yaw),0])
    up=np.cross(eye_dir,right)
    camera=np.stack([right,up,-eye_dir])
    cr,sr=np.cos(roll),np.sin(roll)
    camera[:2]=np.array([[cr,-sr],[sr,cr]])@camera[:2]
    p=(pts-np.array([.15,0,.15]))@camera.T
    z=x[7]+p[:,2]
    uv=p[:,:2]/z[:,None]*x[8]
    uv[:,1]*=-1
    return uv+np.array(x[9:11]),T

def residual(x):
    uv,T=project(x)
    return np.r_[((uv-pixels)/np.array([12,12,12,6,6,14,14])[:,None]).ravel(),
                 (T[:3,2]-[0,0,1])*200,
                 (x[:2]-[saved['shoulder_lift'],saved['elbow_flex']])/40,
                 (x[7]-.8)/.5,(x[8]-1100)/700]

x0=[-58,48,10,2.789,60,12,0,.8,1100,850,520]
lo=[-90,0,-80,-30,15,0,-12,.35,500,300,100]
hi=[-20,90,80,30,115,45,12,2.,2400,1400,1000]
fit=least_squares(residual,x0,bounds=(lo,hi),max_nfev=1800)
uv,T=project(fit.x)
sim=dict(zip(ref['joint_names'],[saved['shoulder_pan'],*fit.x[:4]]))
max_error=float(np.max(np.linalg.norm(uv-pixels,axis=1)))
accepted=max_error <= 20
data={'status':('static_review_candidate_not_physical_calibration' if accepted else 'rejected_photo_fit'),
      'eligible_for_static_review':accepted,
      'max_landmark_error_px':max_error,
      'rejection_reason':None if accepted else 'Projection error exceeds 20 px; do not load this pose as a corrected model.',
      'source_reference':str(ref_path),'saved_at':ref['saved_at'],
      'photo':'C:/Users/ted88/OneDrive/Pictures/Screenshots/j6.png',
      'photo_reference_pair_confirmed_by_user':True,
      'real_reference_deg':saved,'sim_reference_deg':sim,
      'offset_candidate_deg':{n:sim[n]-saved[n] for n in saved},
      'direction_verified':False,
      'warning':'One static pose cannot determine direction. Do not use these offsets to command motors or train.',
      'assumptions':['Tray reference approximately level','Manual image landmarks with 6-14 px uncertainty',
                     'Pinhole camera fitted jointly; tray dimensions and mounting from existing model'],
      'landmarks':[{'name':n,'observed_px':p.tolist(),'projected_px':u.tolist(),
                    'error_px':float(np.linalg.norm(u-p))} for n,p,u in zip(labels,pixels,uv)],
      'camera_parameters':fit.x[4:].tolist(),
      'tray_normal':T[:3,2].tolist(),
      'rms_pixel_error':float(np.sqrt(np.mean((uv-pixels)**2)))}
out=ROOT/'logs/calib/so101_static_review_candidate.json'
out.write_text(json.dumps(data,indent=2),encoding='utf-8')
print(json.dumps(data,indent=2))
