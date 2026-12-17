"""Aggregate predefined gate seeds; same 22 physical starts, not 66 independent starts."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
results=[]
for profile in ('nominal','stress'):
    baseline=json.loads((a.root/'baseline'/profile/'summary.json').read_text())
    per_seed=[]
    for seed in (20261218,20261219,20261220):
        root=a.root if seed==20261218 else a.root/'replicates'/f'seed{seed}'
        folder=root/'sampled_gate'/profile;report=json.loads((folder/'summary.json').read_text())
        assert report['gate_sampling']['seed']==seed
        assert report['pose_sha256']==baseline['pose_sha256']
        for key in ('position','velocity','joint_deg'):assert np.allclose(report['initial'][key],baseline['initial'][key],atol=1e-6,rtol=0)
        rows=[json.loads(line) for line in (folder/'frames.jsonl').read_text().splitlines()]
        assert len(rows)==600
        actions=np.array([r['policy_action'] for r in rows]);valid=np.array([r['alive_first_episode'] for r in rows])
        longest=[]
        for i in range(22):
            mask=(actions[:,i,2]<=0)&valid[:,i];edge=np.diff(np.r_[False,mask,False].astype(int))
            lengths=(np.flatnonzero(edge==-1)-np.flatnonzero(edge==1))*.05
            longest.append(float(max(lengths,default=0.)))
        cases=report['scenarios'];complete=[s for s in cases if not s['lost']]
        names=rows[0]['joint_names'];wrist_ids=[names.index(n) for n in ('wrist_flex','wrist_roll')]
        q=np.array([r['joint_deg'] for r in rows])[:,:,wrist_ids]
        qtravel=np.abs(np.diff(q,axis=0)).sum(axis=(0,2))
        per_seed.append(dict(seed=seed,lost=sum(s['lost'] for s in cases),all_three_recoveries=sum(not s['lost'] and all(x is not None for x in s['recovery_s']) for s in cases),mean_distance_mm=float(np.mean([s['mean_distance_mm'] for s in complete])),mean_reversals=float(np.mean([s['target_reversals'] for s in complete])),mean_travel_deg=float(np.mean([sum(s['command_travel_deg']) for s in complete])),network_hold_fraction=float(np.sum((actions[:,:,2]<=0)&valid)/np.sum(valid)),mean_longest_network_hold_s=float(np.mean(longest))))
        per_seed[-1]['mean_measured_travel_20hz_deg']=float(np.mean([qtravel[s['id']] for s in complete]))
        per_seed[-1]['recovery_counts']=[sum(not s['lost'] and s['recovery_s'][i] is not None for s in cases) for i in range(3)]
    fields=('mean_distance_mm','mean_reversals','mean_travel_deg','mean_measured_travel_20hz_deg','network_hold_fraction','mean_longest_network_hold_s')
    results.append(dict(profile=profile,starts=22,seeds=3,rollouts=66,lost=sum(s['lost'] for s in per_seed),all_three_recoveries=sum(s['all_three_recoveries'] for s in per_seed),means={k:float(np.mean([s[k] for s in per_seed])) for k in fields},per_seed=per_seed))
(a.root/'seed_comparison.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
