"""Finite identifiability audit: never substitutes desired values for sent targets."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'logs/real/so101_wrist_frames'
paths=[folder/'preview_20261216_101957_394066.jsonl',folder/'j4_positive_20261215_204452_828610.jsonl']
paths+=sorted(folder.glob('j5_negative_20261215_153[369]*.jsonl'))
paths+=sorted(folder.glob('j5_positive_20261215_16*.jsonl'))
names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll']
out=[]
for path in paths:
    rows=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    controls=[r for r in rows if r.get('event')=='control']
    sent={};pairs={n:[] for n in names};writes={n:0 for n in names}
    for r in controls:
        for k,v in r.get('sent_deg',{}).items():
            n=k.removesuffix('.pos')
            if n in writes:sent[n]=(float(v),r['t_s']);writes[n]+=1
        for n,v in r.get('measured_deg',{}).items():
            if n in sent:pairs[n].append([r['t_s'],sent[n][0],v,r['t_s']-sent[n][1]])
    run={'file':str(path),'control_frames':len(controls),'writes':writes,'joints':{},
         'start':rows[0],'end':rows[-1]}
    for n,items in pairs.items():
        if not items:run['joints'][n]={'actual_sent_pair_available':False};continue
        a=np.array(items); tail=a[a[:,0]>=a[-1,0]-1]
        settled=tail[tail[:,3]>=1.0]
        run['joints'][n]={'actual_sent_pair_available':True,'pair_count':len(a),
            'last_sent_deg':float(a[-1,1]),'last_measured_deg':float(a[-1,2]),
            'last_target_age_s':float(a[-1,3]),'last_feedback_minus_sent_deg':float(a[-1,2]-a[-1,1]),
            'tail_1s_feedback_span_deg':float(np.ptp(tail[:,2])),
            'tail_samples_target_unchanged_at_least_1s':len(settled),
            'tail_bias_range_deg': [float(np.min(settled[:,2]-settled[:,1])),float(np.max(settled[:,2]-settled[:,1]))] if len(settled) else None}
    out.append(run)
dest=ROOT/'output/so101_physics_review_20261216/actuator_reference_audit.json'
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
for r in out:
    print(Path(r['file']).name,'controls',r['control_frames'],'writes',r['writes'])
    for n,v in r['joints'].items():
        if v.get('actual_sent_pair_available'):print(n,v)
