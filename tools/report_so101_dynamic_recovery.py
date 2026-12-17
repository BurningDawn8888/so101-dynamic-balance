"""Compare paired dynamic recovery runs; exclude post-reset samples."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
p.add_argument('--policies',nargs='+',default=['baseline','candidate','hold']);a=p.parse_args()
def bouts(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return (np.flatnonzero(edges==-1)-np.flatnonzero(edges==1))*.05
reports={};summary=[]
for condition in ('nominal','stress'):
    initial=None
    for policy in a.policies:
        d=json.loads((a.root/policy/condition/'summary.json').read_text())
        assert d['pose_sha256']=='7d11130af91da932f8ae18e028c69b429bd0175ef7b283434cf1070908eec62c'
        if initial is None:initial=d['initial']
        for key in ('position','velocity','joint_deg'):
            assert np.allclose(initial[key],d['initial'][key],rtol=0,atol=1e-6),(condition,policy,key)
        cases=d['scenarios'];complete=[s for s in cases if not s['lost']]
        row=dict(condition=condition,policy=policy,lost=sum(s['lost'] for s in cases),scenarios=len(cases),mean_distance_complete_mm=float(np.mean([s['mean_distance_mm'] for s in complete])) if complete else None,
                 recovery_counts=[sum(s['recovery_s'][i] is not None for s in cases) for i in range(3)],
                 all_three_recoveries=sum(all(x is not None for x in s['recovery_s']) and not s['lost'] for s in cases),
                 mean_travel_deg=float(np.mean([sum(s['command_travel_deg']) for s in complete])) if complete else None,
                 mean_hold_fraction=float(np.mean([s['hold_fraction'] for s in complete])) if complete else None,
                 mean_target_reversals=float(np.mean([s['target_reversals'] for s in complete])) if complete else None)
        reports[(condition,policy)]=d;summary.append(row)
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,layout='constrained')
    for policy in a.policies:
        rows=[json.loads(l) for l in (a.root/policy/condition/'frames.jsonl').read_text().splitlines()]
        times=np.array([r['time_s'] for r in rows]);pos=np.array([r['ball_position_m'] for r in rows])[:,:,:2]
        valid=np.array([r['alive_first_episode'] for r in rows]);distance=np.linalg.norm(pos,axis=2)*1000
        assert len(rows)==600 and np.allclose(times,np.arange(1,601)*.05)
        # No reset-as-recovery: draw only first-episode values; lost count is shown separately.
        distance[~valid]=np.nan
        axes[0].plot(times,np.nanmean(distance,axis=1),label=policy)
        u=np.array([r['requested_wrist_offset_deg'] for r in rows]);du=np.abs(np.diff(u,axis=0)).sum(axis=2)
        axes[1].plot(times[1:],du.mean(axis=1)/.05,label=policy)
        held=np.all(np.abs(np.diff(u,axis=0))<.015,axis=2)&valid[1:]
        lengths=[bouts(held[:,i]) for i in range(held.shape[1])]
        row=next(s for s in summary if s['condition']==condition and s['policy']==policy)
        row['mean_longest_target_hold_s']=float(np.mean([max(v,default=0.) for v in lengths]))
        row['mean_hold_bouts_at_least_250ms']=float(np.mean([np.sum(v>=.25) for v in lengths]))
        actions=np.array([r['policy_action'] for r in rows])
        if actions.shape[2]==3:
            selected=(actions[:,:,2]<=0)&valid
            row['network_hold_fraction']=float(np.sum(selected)/np.sum(valid))
            row['mean_longest_network_hold_s']=float(np.mean([max(bouts(selected[:,i]),default=0.) for i in range(selected.shape[1])]))
    for ax in axes:
        for kick in (8,18):ax.axvline(kick,color='gray',linestyle='--')
        ax.grid(alpha=.25);ax.legend()
    axes[0].set_ylabel('Mean radial distance (mm)');axes[1].set_ylabel('Target travel rate (deg/s)');axes[1].set_xlabel('Seconds; dashed lines = velocity disturbances')
    fig.suptitle(f'{condition}: 22 paired moving-ball starts, repeated disturbances')
    fig.savefig(a.root/f'{condition}_comparison.png',dpi=140);plt.close(fig)
(a.root/'comparison.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
