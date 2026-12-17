"""Read-only camera timing probe. No serial imports, motors, or automatic retries."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import queue
import sys
import threading
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'real'))
from so101_wrist_control import camera


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--conditions',default='')
    args=parser.parse_args()
    if not 0<args.seconds<=60: parser.error('seconds must be >0 and <=60')
    root=Path(__file__).resolve().parents[1]
    folder=root/'logs/camera/diagnostics'; folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'probe_{datetime.now():%Y%m%d_%H%M%S}.jsonl'
    events=queue.SimpleQueue(); stop=threading.Event(); errors=[]
    start=time.monotonic(); rows=[]
    def capture():
        try:
            camera(stop,lambda f:events.put(dict(event='validated_frame',monotonic_s=time.monotonic(),capture_started_s=f[0],x_mm=float(f[1]),y_mm=float(f[2]),markers=int(f[3]))),
                raw_display=lambda f:events.put(dict(event='raw_frame',monotonic_s=time.monotonic(),shape=list(f.shape))),diagnostics=events.put)
        except Exception as exc:
            errors.append(str(exc))
            events.put(dict(event='probe_error',monotonic_s=time.monotonic(),error=str(exc)))
    worker=threading.Thread(target=capture,daemon=True)
    with path.open('x',encoding='utf-8',buffering=1) as log:
        def write(row):
            rows.append(row)
            log.write(json.dumps(row,ensure_ascii=False)+'\n')
        write(dict(event='probe_start',monotonic_s=start,duration_s=args.seconds,conditions=args.conditions,no_serial=True))
        worker.start()
        while worker.is_alive() and time.monotonic()-start<args.seconds:
            try: write(events.get(timeout=.05))
            except queue.Empty: pass
        stop.set(); worker.join(timeout=3)
        while not events.empty(): write(events.get())
        stages=Counter(); failures=Counter()
        for row in rows:
            if row.get('event')!='camera_diagnostic': continue
            if row.get('status')=='error': failures[row['stage']]+=1
            if row.get('status')=='completed' and row.get('stage_ms',0)>150: stages[row['stage']]+=1
        completed=[r for r in rows if r.get('stage')=='publish' and r.get('status')=='completed']
        summary=dict(event='probe_summary',elapsed_s=time.monotonic()-start,validated_frames=len(completed),raw_frames=sum(r['event']=='raw_frame' for r in rows),
            failure_stages=dict(failures),stage_over_150ms=dict(stages),frames_over_150ms=sum(r.get('frame_age_ms',0)>150 for r in completed),
            max_frame_age_ms=max((r.get('frame_age_ms',0) for r in completed),default=None),
            worker_still_blocked=worker.is_alive(),errors=errors,conditions=args.conditions)
        write(summary)
    path.with_suffix('.summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(str(path)); print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__': main()
