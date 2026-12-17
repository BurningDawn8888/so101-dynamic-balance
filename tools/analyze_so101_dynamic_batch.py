"""Offline analysis of unified GUI trials; no hardware imports."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/dynamic_batch_20261216'
OUT.mkdir(parents=True,exist_ok=True)
summary=[]
for path in sorted((ROOT/'logs/real/so101_neural').glob('live_20261216_154*.jsonl')):
    rows=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    samples=[r for r in rows if r['event']=='inference']
    if not samples:continue
    t=np.array([r['result']['t_s'] for r in samples]);t-=t[0]
    obs=np.array([r['result']['observation'][-12:] for r in samples])
    p=obs[:,:2]*1000;v=obs[:,2:4]*1000;r=np.linalg.norm(p,axis=1);speed=np.linalg.norm(v,axis=1)
    u=np.array([[s['sent_deg'][j] for j in ('wrist_flex','wrist_roll')] for s in samples])
    q=np.array([[s['measured_deg'][j] for j in ('wrist_flex','wrist_roll')] for s in samples])
    raw=np.array([s['result']['raw_action'] for s in samples])
    dt=np.diff(t);du=np.diff(u,axis=0);rate=du/dt[:,None]
    # Coarse 0.5 s differences separate sustained reversals from tiny target jitter.
    grid=np.arange(0,t[-1],.5);ug=np.column_stack([np.interp(grid,t,u[:,j]) for j in range(2)])
    reversals=[]
    for j in range(2):
        d=np.diff(ug[:,j]);sign=np.sign(d[np.abs(d)>.05]);reversals.append(int(np.sum(sign[1:]!=sign[:-1])))
    segments=[]
    for a in np.arange(0,t[-1],5):
        ix=(t>=a)&(t< a+5);idx=np.where(ix)[0]
        if not len(idx):continue
        segments.append(dict(start_s=float(a),end_s=float(t[idx[-1]]),start_xy_mm=p[idx[0]].tolist(),end_xy_mm=p[idx[-1]].tolist(),mean_radius_mm=float(r[ix].mean()),mean_speed_mm_s=float(speed[ix].mean()),command_travel_deg=np.abs(np.diff(u[ix],axis=0)).sum(axis=0).tolist(),encoder_span_deg=np.ptp(q[ix],axis=0).tolist()))
    item=dict(file=path.name,samples=len(samples),control_span_s=float(t[-1]),termination=[x for x in rows if x['event'] in ('end','fault','camera_timeout')],start_xy_mm=p[0].tolist(),end_xy_mm=p[-1].tolist(),start_radius_mm=float(r[0]),end_radius_mm=float(r[-1]),minimum_radius_mm=float(r.min()),minimum_at_s=float(t[r.argmin()]),max_radius_mm=float(r.max()),mean_radius_mm=float(r.mean()),rms_radius_mm=float(np.sqrt(np.mean(r*r))),mean_speed_mm_s=float(speed.mean()),final_speed_mm_s=float(speed[-1]),fraction_within20mm=float(np.mean(r<20)),command_total_travel_deg=np.abs(du).sum(axis=0).tolist(),encoder_span_deg=np.ptp(q,axis=0).tolist(),command_span_deg=np.ptp(u,axis=0).tolist(),coarse_reversals=reversals,fraction_rate_over1_5_deg_s=np.mean(np.abs(rate)>1.5,axis=0).tolist(),fraction_actor_saturated=np.mean(np.abs(raw)>=1,axis=0).tolist(),segments=segments)
    summary.append(item)
    item['closest_pass_speed_mm_s']=float(speed[r.argmin()])
    item['encoder_exact_hold_fraction']=np.mean(np.abs(np.diff(q,axis=0))<.01,axis=0).tolist()
    item['near_center_speed_median_mm_s']=float(np.median(speed[r<20])) if np.any(r<20) else None
    item['camera_ball_errors']=[{k:x.get(k) for k in ('t_s','stage','status','error','reason')} for x in rows if x['event']=='camera_diagnostic' and x.get('status')=='error']
    fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True,layout='constrained')
    axes[0].plot(t,p[:,0],label='ball x');axes[0].plot(t,p[:,1],label='ball y');axes[0].plot(t,r,'k--',label='distance to center');axes[0].set_ylabel('mm');axes[0].legend(ncol=3)
    axes[1].plot(t,v[:,0],label='vx');axes[1].plot(t,v[:,1],label='vy');axes[1].set_ylabel('mm/s');axes[1].legend()
    for j in range(2):
        axes[j+2].plot(t,u[:,j],label=f'J{j+4} sent target');axes[j+2].plot(t,q[:,j],label=f'J{j+4} encoder');axes[j+2].set_ylabel('degrees');axes[j+2].legend()
    for ax in axes:ax.grid(alpha=.3)
    axes[-1].set_xlabel('seconds from first motor command');fig.suptitle(path.stem)
    fig.savefig(OUT/f'{path.stem}.png',dpi=140);plt.close(fig)
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
for s in summary:
    print(json.dumps({k:v for k,v in s.items() if k not in ('segments','termination')},ensure_ascii=False))
    print('termination:',json.dumps(s['termination'],ensure_ascii=False))
print('LAST SEGMENTS:',json.dumps(summary[-1]['segments'],ensure_ascii=False))
