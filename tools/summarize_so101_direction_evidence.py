"""Offline evidence inventory; no device imports."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
out=[]
for p in sorted((ROOT/'logs/real/so101_wrist_frames').glob('j*.jsonl')):
 rows=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
 start=rows[0];joint='wrist_flex' if p.name.startswith('j4') else 'wrist_roll'
 cam=[r for r in rows if r.get('event')=='camera' and r.get('x_mm') is not None]
 controls=[r for r in rows if r.get('event')=='control']
 m0=start['measured_deg'][joint];b0=start['base_deg'][joint]
 def span(key):
  vs=[r[key][joint] for r in controls if joint in r.get(key,{})]
  return [min(vs),max(vs)] if vs else None
 sent=[r['sent_deg'][joint+'.pos'] for r in controls if joint+'.pos' in r.get('sent_deg',{})]
 out.append(dict(file=str(p.relative_to(ROOT)),base=start['base_deg'],measured_start=start['measured_deg'],
 command_span=span('command_deg'),measured_span=span('measured_deg'),sent_span=[min(sent),max(sent)] if sent else None,
 camera_count=len(cam),camera_start=cam[0] if cam else None,camera_end=cam[-1] if cam else None,
 delta_xy=[cam[-1][k]-cam[0][k] for k in ['x_mm','y_mm']] if cam else None,end=rows[-1]))
dest=ROOT/'docs/so101_ab/direction_inventory_20261216.json'
dest.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
for r in out:
 print(Path(r['file']).name,'sent',r['sent_span'],'meas',r['measured_span'],'n',r['camera_count'],'dxy',r['delta_xy'])
