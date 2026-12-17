"""Compare the same predefined three gate seeds, including actual joint travel."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);a=p.parse_args()
b=json.loads((a.baseline/'seed_comparison.json').read_text());c=json.loads((a.candidate/'seed_comparison.json').read_text())
rows=[];paired=[]
for old,new in zip(b,c):
    assert old['profile']==new['profile'] and old['rollouts']==new['rollouts']==66
    profile=new['profile']
    metrics={'recovery_percent':(old['all_three_recoveries']/66*100,new['all_three_recoveries']/66*100)}
    for key in old['means']:metrics[key]=(old['means'][key],new['means'][key])
    rows.append(dict(profile=profile,old_recoveries=old['all_three_recoveries'],new_recoveries=new['all_three_recoveries'],old_lost=old['lost'],new_lost=new['lost'],metrics=metrics))
    improved=[];regressed=[]
    for seed in (20261218,20261219,20261220):
        suffix=Path('') if seed==20261218 else Path('replicates')/f'seed{seed}'
        op=a.baseline/suffix/'sampled_gate'/profile/'summary.json';np=a.candidate/suffix/'sampled_gate'/profile/'summary.json'
        os=json.loads(op.read_text());ns=json.loads(np.read_text())
        assert os['pose_sha256']==ns['pose_sha256'] and os['initial']==ns['initial']
        for x,y in zip(os['scenarios'],ns['scenarios']):
            ok=lambda s:not s['lost'] and all(v is not None for v in s['recovery_s'])
            if ok(y) and not ok(x):improved.append([seed,y['id']])
            if ok(x) and not ok(y):regressed.append([seed,y['id']])
    paired.append(dict(profile=profile,improved=improved,regressed=regressed))
result=dict(baseline=str(a.baseline),candidate=str(a.candidate),rows=rows,paired_recovery=paired)
(a.candidate/'versus_v10.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,3,figsize=(12,6.5),constrained_layout=True)
fields=[('recovery_percent','All 3 recoveries (%)'),('mean_travel_deg','Command travel (deg / 30 s)'),('mean_measured_travel_20hz_deg','Joint travel, sampled 20 Hz (deg)'),('network_hold_fraction','Network retains goal (fraction)'),('mean_reversals','Target reversals / 30 s'),('mean_distance_mm','Mean ball radius (mm)')]
for ax,(key,title) in zip(axes.flat,fields):
    old=[r['metrics'][key][0] for r in rows];new=[r['metrics'][key][1] for r in rows]
    ax.bar([-.18,.82],old,width=.36,label='V10',color='#98a4b3')
    ax.bar([.18,1.18],new,width=.36,label='Candidate',color='#187c91')
    ax.set_xticks([0,1],['Nominal','Stress']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
    if key=='recovery_percent':ax.set_ylim(0,105)
    for i,(x,y) in enumerate(zip(old,new)):
        ax.text(i-.18,x,f'{x:.2f}',ha='center',va='bottom',fontsize=8)
        ax.text(i+.18,y,f'{y:.2f}',ha='center',va='bottom',fontsize=8)
axes[0,0].legend(loc='lower left')
fig.suptitle('Same 22 starts x 3 gate seeds; initial motion + disturbances at 8 s and 18 s')
fig.savefig(a.candidate/'versus_v10.png',dpi=150);plt.close(fig)
