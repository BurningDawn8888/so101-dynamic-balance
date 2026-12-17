"""Read-only V12 56D inference and 15-second tail analysis; no hardware imports."""
import json,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--glob',default='live_20261216_19*.jsonl');a=p.parse_args()
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/v12_real_20261216';OUT.mkdir(exist_ok=True,parents=True)
matrix=np.array(json.loads((ROOT/'docs/so101_ab/local_mapping_20261216.json').read_text())['rectified_camera_mm_to_tray_m'])
joints=('wrist_flex','wrist_roll')
def bouts(mask,t,extend_to_next=True):
    result=[];start=None
    for i,yes in enumerate(mask):
        if yes and start is None:start=i
        if start is not None and (not yes or i==len(mask)-1):
            end=i if yes or extend_to_next else i-1
            result.append({'start_s':float(t[start]),'end_s':float(t[end]),'duration_s':float(t[end]-t[start])});start=None
    return result
def analyze(path):
    rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()];meta=rows[0]
    inf=[r for r in rows if r['event']=='inference'];tail=[r for r in rows if r['event']=='post_observation' and r['valid_ball']]
    if not inf:return None
    width=14 if meta.get('policy_version')=='V12' else 12
    obs=np.array([r['result']['observation'][-width:] for r in inf]);assert obs.shape[1]==width
    origin=inf[0]['result']['t_s'];t=np.array([r['result']['t_s']-origin for r in inf]);dt=np.diff(t,append=30.)
    if not any(r.get('control_complete') for r in rows):dt[-1]=0.
    dt=np.clip(dt,0,.2);xy=obs[:,:2]*1000;speed=np.linalg.norm(obs[:,2:4],axis=1)*1000;rad=np.linalg.norm(xy,axis=1)
    u=np.array([[r['sent_deg'][j] for j in joints] for r in inf]);q=np.array([[r['measured_deg'][j] for j in joints] for r in inf])
    initial=np.array([meta['initial_goal_deg'][j] for j in joints]);du=np.diff(np.vstack((initial,u)),axis=0)
    hold=np.array([not r['result'].get('update_target',True) for r in inf]);wait=bouts(hold,t)
    good=(rad<30)&(speed<40);recovered=[x for x in bouts(good,t,False) if x['duration_s']>=.5]
    excursions=[];armed=None;outside=None;goodstart=None
    for k in range(len(t)):
        if armed is None:
            if rad[k]>35:
                if outside is None:outside=t[k]
                if t[k]-outside>=.2:armed=outside
            else:outside=None
        if armed is not None:
            if good[k]:
                if goodstart is None:goodstart=t[k]
                if t[k]-goodstart>=.5:
                    excursions.append(dict(start_s=float(armed),recovery_s=float(t[k]),elapsed_s=float(t[k]-armed)));armed=None;outside=None;goodstart=None
            else:goodstart=None
    if armed is not None:excursions.append(dict(start_s=float(armed),recovery_s=None,elapsed_s=None))
    coarse=np.arange(0,t[-1],.5);uq=np.column_stack([np.interp(coarse,t,u[:,j]) for j in range(2)])
    qq=np.column_stack([np.interp(coarse,t,q[:,j]) for j in range(2)])
    reversals=[]
    for j in range(2):
        d=np.diff(uq[:,j]);sign=np.sign(d[np.abs(d)>.05]);reversals.append(int(np.count_nonzero(sign[1:]!=sign[:-1])))
    s=dict(file=path.name,policy=meta.get('policy_version'),samples=len(inf),complete=any(r.get('control_complete') for r in rows),
        faults=[r for r in rows if r['event'] in ('fault','post_observe_fault')],
        observed_span_s=float(t[-1]),effective_inference_hz=(len(t)-1)/t[-1],max_interval_ms=float(np.diff(t).max()*1000),
        start_xy_mm=xy[0].tolist(),end_xy_mm=xy[-1].tolist(),start_radius_mm=float(rad[0]),end_radius_mm=float(rad[-1]),
        min_radius_mm=float(rad.min()),min_at_s=float(t[rad.argmin()]),speed_at_closest_mm_s=float(speed[rad.argmin()]),
        mean_radius_mm=float(np.average(rad,weights=dt)),max_radius_mm=float(rad.max()),mean_speed_mm_s=float(np.average(speed,weights=dt)),
        final_speed_mm_s=float(speed[-1]),time_in_recovery_region_s=float(dt[good].sum()),recovery_segments=recovered,observed_excursions=excursions,
        network_wait_s=float(dt[hold].sum()),network_wait_fraction=float(dt[hold].sum()/dt.sum()),longest_wait_s=max((b['duration_s'] for b in wait),default=0),
        wait_bouts_ge_250ms=sum(b['duration_s']>=.25 for b in wait),command_travel_deg=np.abs(du).sum(axis=0).tolist(),
        encoder_travel_sampled_deg=np.abs(np.diff(q,axis=0)).sum(axis=0).tolist(),encoder_travel_500ms_deg=np.abs(np.diff(qq,axis=0)).sum(axis=0).tolist(),
        command_span_deg=np.ptp(u,axis=0).tolist(),encoder_span_deg=np.ptp(q,axis=0).tolist(),coarse_reversals=reversals,
        target_nearly_unchanged_s=float(dt[np.all(np.abs(du)<.015,axis=1)].sum()),
        action_saturated_fraction=np.mean(np.abs(np.array([r['result']['raw_action'][:2] for r in inf]))>=1,axis=0).tolist(),
        max_camera_age_ms=max(r['result']['camera_age_s'] for r in inf)*1000,
        camera_errors=sum(r['event']=='camera_diagnostic' and r.get('status')=='error' for r in rows),segments=[])
    for begin in range(0,30,5):
        ix=np.flatnonzero((t>=begin)&(t<begin+5))
        if len(ix)<2:continue
        s['segments'].append(dict(start_s=begin,start_radius_mm=float(rad[ix[0]]),end_radius_mm=float(rad[ix[-1]]),mean_radius_mm=float(rad[ix].mean()),max_radius_mm=float(rad[ix].max()),mean_speed_mm_s=float(speed[ix].mean()),wait_fraction=float(np.average(hold[ix],weights=dt[ix])),command_travel_deg=np.abs(du[ix]).sum(axis=0).tolist()))
    tt=np.array([]);tx=np.empty((0,2));tr=np.array([])
    if tail:
        # Position from latest valid unique camera frame, not the old 12D slicing.
        unique={r['camera_frame_s']:r for r in tail};tail_unique=[unique[k] for k in sorted(unique)]
        tt=np.array([r['camera_frame_s']-origin for r in tail_unique]);tx=np.array([matrix@np.array(r['camera_xy_mm'])*1000 for r in tail_unique]);tr=np.linalg.norm(tx,axis=1)
        tq=np.array([[r['measured_deg'][j] for j in joints] for r in tail]);tv=[]
        for i in range(len(tt)):
            lo=max(0,i-7);ts=tt[lo:i+1];ts=ts-ts.mean()
            tv.append(float(np.linalg.norm(ts@tx[lo:i+1]/(ts@ts))) if ts@ts>0 else 0.)
        s['tail']=dict(valid_samples=len(tail),unique_frames=len(tt),complete=any(r['event']=='post_observe_end' and r.get('complete') for r in rows),
            start_radius_mm=float(tr[0]),end_radius_mm=float(tr[-1]),min_radius_mm=float(tr.min()),min_at_active_s=float(tt[tr.argmin()]),mean_radius_mm=float(tr.mean()),
            start_xy_mm=tx[0].tolist(),end_xy_mm=tx[-1].tolist(),final_5s_mean_radius_mm=float(tr[tt>=tt[-1]-5].mean()),
            final_estimated_speed_mm_s=tv[-1],encoder_travel_sampled_deg=np.abs(np.diff(tq,axis=0)).sum(axis=0).tolist(),encoder_span_deg=np.ptp(tq,axis=0).tolist(),
            all_sent_empty=all(not r['sent_deg'] for r in tail),held_goal_constant=all(r['held_goal_deg']==tail[0]['held_goal_deg'] for r in tail))
    fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True,layout='constrained')
    axes[0].plot(t,rad,label='Active radius');axes[0].plot(t,speed,alpha=.4,label='Active speed (mm/s)',color='purple')
    if len(tt):axes[0].plot(tt,tr,label='Read-only tail radius',color='green')
    axes[0].axhline(30,color='gray',ls=':');axes[0].set_ylabel('mm / mm/s');axes[0].legend()
    axes[1].step(t,hold.astype(float),where='post',label='Network retains goal');axes[1].set_ylim(-.1,1.2);axes[1].legend()
    for j in range(2):
        axes[2+j].plot(t,u[:,j]-meta['base_goal_deg'][joints[j]],label=f'J{j+4} sent offset')
        axes[2+j].step(t,q[:,j]-meta['measured_reference_deg'][joints[j]],where='post',label='Encoder offset')
        if tail:
            tailtime=np.array([r['t_s']-origin for r in tail])
            axes[2+j].plot(tailtime,[r['held_goal_deg'][joints[j]]-meta['base_goal_deg'][joints[j]] for r in tail],ls='--',color='steelblue',label='Held goal; no writes')
            axes[2+j].step(tailtime,[r['measured_deg'][joints[j]]-meta['measured_reference_deg'][joints[j]] for r in tail],color='orange',where='post')
        axes[2+j].set_ylabel('deg');axes[2+j].legend()
    for ax in axes:
        ax.axvline(30,color='black',ls='--');ax.grid(alpha=.2)
        if len(tt):ax.axvspan(30,45,color='orange',alpha=.08)
    axes[-1].set_xlabel('Seconds from first control');fig.suptitle(path.stem+' | dynamic recovery, not exact static centering')
    fig.savefig(OUT/(path.stem+'.png'),dpi=140);plt.close(fig)
    (OUT/(path.stem+'.json')).write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
    return s
results=[s for f in sorted((ROOT/'logs/real/so101_neural').glob(a.glob)) if (s:=analyze(f))]
(OUT/'batch.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
for s in results:print(json.dumps({k:v for k,v in s.items() if k not in ('segments','recovery_segments')},ensure_ascii=False))
