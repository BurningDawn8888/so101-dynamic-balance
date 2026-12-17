"""Offline summary of frozen-reference physics audit logs; no Isaac imports."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/so101_physics_review_20261216'
OUT.mkdir(parents=True,exist_ok=True)
names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
result={'note':'Simulation-only, placeholder actuator model. Numerical thresholds are not hardware accuracy.',
        'base_world_drift':'Not recorded: frame positions are root-relative. Fixed-base configuration is not independent evidence of zero root drift.',
        'runs':{}}
fig,axes=plt.subplots(3,2,figsize=(13,11),sharex=True)
for col,gravity in enumerate(['off','on']):
    folder=sorted((ROOT/'logs/validation').glob('so101_physics_'+gravity+'_*'))[-1]
    rows=[json.loads(s) for s in (folder/'frames.jsonl').read_text().splitlines()]
    times=np.array([r['time_s'] for r in rows])
    q=np.array([[r['q_deg'][n] for n in names] for r in rows])
    target=np.array([[r['target_deg'][n] for n in names] for r in rows])
    relative=np.array([[r['reference_error_deg'][n] for n in names] for r in rows])
    tilt=np.array([np.degrees(np.arccos(np.clip(r['bodies']['paddle']['rotation_root'][2][2],-1,1))) for r in rows])
    data={'source':str(folder),'phases':{},'stationary_joint_max_abs_reference_deviation_deg':
          {names[j]:float(np.max(np.abs(relative[:,j]))) for j in [0,1,2,5]},
          'wrist_reference_deviation_range_deg':{names[j]:[float(relative[:,j].min()),float(relative[:,j].max())] for j in [3,4]},
          'final_reference_error_deg':dict(zip(names,relative[-1].tolist())),
          'max_paddle_tilt_from_base_z_deg':float(tilt.max()),
          'final_paddle_tilt_from_base_z_deg':float(tilt[-1]),
          'max_actual_q_fk_mm':max(b['fk_mm'] for r in rows for b in r['bodies'].values()),
          'max_actual_q_fk_deg':max(b['fk_deg'] for r in rows for b in r['bodies'].values())}
    for phase in dict.fromkeys(r['phase'] for r in rows):
        ids=np.array([i for i,r in enumerate(rows) if r['phase']==phase])
        err=q[ids]-target[ids]
        data['phases'][phase]={'sampled_start_s':float(times[ids[0]]),'sampled_end_s':float(times[ids[-1]]),
           'tracking_rmse_deg':dict(zip(names,np.sqrt(np.mean(err**2,axis=0)).tolist())),
           'tracking_max_abs_deg':dict(zip(names,np.max(np.abs(err),axis=0).tolist())),
           'end_reference_error_deg':dict(zip(names,relative[ids[-1]].tolist())),
           'paddle_tilt_min_max_deg':[float(tilt[ids].min()),float(tilt[ids].max())]}
    result['runs'][gravity]=data
    for j,color in [(3,'tab:blue'),(4,'tab:orange')]:
        axes[0,col].plot(times,relative[:,j],color=color,label=names[j]+' actual')
        baseline=q[0,j]-relative[0,j]
        axes[0,col].plot(times,target[:,j]-baseline,color=color,ls='--',label=names[j]+' target')
    for j in [0,1,2,5]: axes[1,col].plot(times,relative[:,j],label=names[j])
    axes[2,col].plot(times,tilt,label='normal vs base Z')
    axes[0,col].set_title('Gravity '+gravity)
    for ax in axes[:,col]: ax.grid(alpha=.25);ax.legend(fontsize=8)
    axes[0,col].set_ylabel('Wrist offset (deg)')
    axes[1,col].set_ylabel('Held joint deviation (deg)')
    axes[2,col].set_ylabel('Tray tilt (deg)');axes[2,col].set_xlabel('Simulation time (s)')
fig.suptitle('Physics audit: actual state, not policy output; placeholder PD gains')
fig.tight_layout();fig.savefig(OUT/'physics_comparison.png',dpi=150);plt.close(fig)
(OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(OUT)
for gravity,data in result['runs'].items():
    print(gravity, data['stationary_joint_max_abs_reference_deviation_deg'], 'final',data['final_reference_error_deg'])
