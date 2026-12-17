"""Approximate photo preview only, NOT a motor calibration or deployment map."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
from rebot_lab.urdf_fk import UrdfChain
from rebot_lab.so101_spec import URDF_PATH
chain=UrdfChain(URDF_PATH,'gripper_frame_link')
# Approximate image-plane link slopes in supplied j6.png, treated as a side view.
# Perspective uncertainty prevents using these as physical encoder offsets.
q=np.deg2rad([3.252747,-58,48,0,0])
def error(w):
    trial=q.copy();trial[3:]=w
    normal=chain.fk(trial)[:3,:3]@np.array([-1.,0,0])
    return normal-np.array([0,0,1.])
fit=least_squares(error,[0,0],bounds=([-1.6,-1.0],[1.6,1.0]))
q[3:]=fit.x
data={'status':'approximate_photo_preview_not_motor_calibration',
      'joint_deg':dict(zip(chain.joint_names,np.rad2deg(q).tolist())),
      'method':'J2/J3 estimated from photo side-view link slopes; J4/J5 fitted to upward tray normal. Perspective and photo timestamp unverified.',
      'tray_normal':(chain.fk(q)[:3,:3]@np.array([-1.,0,0])).tolist()}
path=ROOT/'logs/calib/so101_photo_preview.json'
path.write_text(json.dumps(data,indent=2),encoding='utf-8')
print(json.dumps(data,indent=2))
