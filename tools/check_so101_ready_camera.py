"""Short camera-only observation; no motor connection or command."""
import json,sys,threading,time
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'real'))
from so101_wrist_control import camera
folder=ROOT/'logs/camera/diagnostics'/('ready_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
folder.mkdir(parents=True,exist_ok=True)
stop=threading.Event();samples=[];images=[];diagnostics=[];errors=[]
def raw(frame):
    if not images:cv2.imwrite(str(folder/'first.jpg'),frame)
    images[:]=[frame.copy()]
timer=threading.Timer(7.,stop.set);timer.start()
try:camera(stop,lambda f:samples.append(list(f)),raw_display=raw,diagnostics=diagnostics.append)
except Exception as e:errors.append(str(e))
finally:timer.cancel();stop.set()
if images:cv2.imwrite(str(folder/'last.jpg'),images[-1])
summary={'no_motor_io':True,'samples':len(samples),'errors':errors}
if samples:
    a=np.array(samples);xy=a[:,1:3]
    summary.update(span_s=float(a[-1,0]-a[0,0]),markers_min=int(a[:,3].min()),
        camera_xy_start_mm=xy[0].tolist(),camera_xy_end_mm=xy[-1].tolist(),
        position_range_mm=np.ptp(xy,axis=0).tolist(),
        displacement_mm=float(np.linalg.norm(xy[-1]-xy[0])),
        max_displacement_from_start_mm=float(np.linalg.norm(xy-xy[0],axis=1).max()))
(folder/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
(folder/'diagnostics.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in diagnostics),encoding='utf-8')
print(folder);print(json.dumps(summary,ensure_ascii=True))
