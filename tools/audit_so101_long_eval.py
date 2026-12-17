"""Independent CPU audit of V5 paired traces, grouping original/far starts."""
import json,hashlib
from pathlib import Path
import numpy as np
from compare_so101_response_policies import PAIRED_FIELDS
ROOT=Path(__file__).resolve().parents[1]
EVAL=ROOT/'logs/validation/long_v5_eval_20261216'
START=np.array([[0,0],[35,0],[5,40],[5,-40],[30,30],[30,-30],[55,0],[55,40],[62,62],[62,-62],[62,0]])

def run(path):
 s=json.loads((path/'summary.json').read_text());r=[json.loads(l) for l in (path/'frames.jsonl').read_text().splitlines()]
 t=np.array([x['time_s'] for x in r]);p=np.array([x['ball_position_m'] for x in r])*1000;v=np.array([x['ball_velocity_m_s'] for x in r])*1000
 alive=np.array([x['alive_first_episode'] for x in r]);dist=np.linalg.norm(p[:,:,:2],axis=2);speed=np.linalg.norm(v[:,:,:2],axis=2)
 good=(dist<=10)&(speed<=15)&alive
 stable=good[-20:].all(0);complete=alive.all(0)&(t[-1]>=30-1e-6)
 checks={'starts_correct':np.allclose(s['start_xy_mm'],START,atol=.01,rtol=0),'600_frames':len(t)==600,'timing':len(t)==600 and np.allclose(t,np.arange(1,601)*.05,atol=1e-7),'stable_agrees':stable.tolist()==s['final_stable_one_second'],'checkpoint_hash':hashlib.sha256(Path(s['checkpoint']).read_bytes()).hexdigest()==s['checkpoint_sha256'],'fit_hash':hashlib.sha256(Path(s['response_fit_path']).read_bytes()).hexdigest()==s['response_fit_sha256']}
 groups={}
 for label,ids in [('original8',range(8)),('far3',range(8,11))]:
  ids=list(ids);overs=[]
  for i in ids:
   n=np.linalg.norm(START[i]);valid=alive[:,i]
   if n and valid.any():overs.append(max(0.,float(-(p[valid,i,:2]@(START[i]/n)).min())))
  full=[i for i in ids if complete[i]]
  groups[label]={'stable':int(stable[ids].sum()),'total':len(ids),'complete':len(full),'mean_final_distance_mm':float(dist[-1,full].mean()) if full else None,'mean_final_speed_mm_s':float(speed[-1,full].mean()) if full else None,'mean_radial_overshoot_mm':float(np.mean(overs)) if overs else None,'max_radial_overshoot_mm':max(overs) if overs else None}
 return s,{'checks':{k:bool(x) for k,x in checks.items()},'groups':groups,'final_distance_mm':dist[-1].tolist(),'final_speed_mm_s':speed[-1].tolist(),'stable':stable.tolist()}

result={}
for name in ('old_nominal','long_j5_nominal','long_j5_high','long_j5_combined'):
 paths=[EVAL/x/name for x in ('baseline','candidate')]
 if not all((p/'summary.json').exists() for p in paths):continue
 b,br=run(paths[0]);c,cr=run(paths[1]);paired={k:b.get(k)==c.get(k) for k in PAIRED_FIELDS}
 paired['materials']=b['materials']==c['materials'];paired['starts']=np.allclose(b['start_xy_mm'],c['start_xy_mm'],atol=1e-6)
 result[name]={'paired':{k:bool(v) for k,v in paired.items()},'baseline':br,'candidate':cr}
out=ROOT/'output/long_v5_independent_audit';out.mkdir(parents=True,exist_ok=True)
(out/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
