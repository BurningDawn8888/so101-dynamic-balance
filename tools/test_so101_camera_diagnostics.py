"""Offline camera diagnostics contract. Never opens hardware."""
import sys, json, tempfile, threading, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'real'))
import so101_wrist_control as w
class TestCamera(unittest.TestCase):
 def run_case(self,mode='ok',telemetry=True):
  stop=threading.Event(); events=[]; frames=[]
  corners={i:np.zeros((4,2),np.float32) for i in range(4)}
  class Cap:
   n=0; released=False
   def read(self):
    self.n+=1
    return not(mode=='read' and self.n>15),np.zeros((8,8,3),np.uint8)
   def release(self): self.released=True
  cap=Cap()
  cv=NS(aruco=NS(DetectorParameters=NS,CORNER_REFINE_SUBPIX=1,DICT_4X4_50=1,getPredefinedDictionary=lambda x:x,ArucoDetector=lambda *a:None),findHomography=lambda *a:(np.eye(3),None),warpPerspective=lambda f,*a:f)
  vision=NS(open_camera=lambda *a:cap,marker_map=lambda *a:{i:v for i,v in corners.items() if mode!='markers' or i<2},orange_ball=lambda *a:(None if mode=='ball' else {'x_px':339.5,'y_px':339.5},None))
  def publish(f): frames.append(f); stop.set()
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp)/'logs/camera/so101_tray_ball_tracker'; folder.mkdir(parents=True)
   (folder/'marker_to_tray.json').write_text(json.dumps({'marker_corners_tray_px':{str(i):v.tolist() for i,v in corners.items()}}))
   with patch.object(w,'ROOT',Path(tmp)),patch.dict(sys.modules,cv2=cv,so101_tray_ball_tracker=vision):
    if mode=='ok': w.camera(stop,publish,diagnostics=events.append if telemetry else None)
    else:
     with self.assertRaises(ValueError): w.camera(stop,publish,diagnostics=events.append)
  self.assertTrue(cap.released)
  return events,frames
 def test_legacy(self):
  events,frames=self.run_case(telemetry=False)
  self.assertFalse(events); self.assertEqual(frames[0][1:],(0.,0.,4))
 def test_timing(self):
  events,frames=self.run_case(); last=events[-1]
  self.assertEqual((last['stage'],last['status']),('publish','completed'))
  self.assertEqual(last['capture_started_s'],frames[0][0]); self.assertEqual(last['missing_ids'],[])
  self.assertGreaterEqual(last['processing_ms'],0); self.assertGreaterEqual(last['total_elapsed_ms'],last['acquisition_ms'])
  self.assertTrue(any(e['stage']=='acquisition' and e['status']=='started' for e in events))
 def test_errors(self):
  for mode,stage in [('read','acquisition'),('markers','markers'),('ball','ball')]:
   with self.subTest(mode=mode):
    events,frames=self.run_case(mode); self.assertFalse(frames)
    self.assertEqual((events[-1]['stage'],events[-1]['status']),(stage,'error'))
    if mode=='markers': self.assertEqual(events[-1]['missing_ids'],[2,3])
if __name__=='__main__': unittest.main()
