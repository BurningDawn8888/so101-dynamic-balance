"""Read-only report of the actual neural runner JSONL."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('log',type=Path);a=p.parse_args()
rows=[json.loads(l) for l in a.log.read_text(encoding='utf-8').splitlines()]
s=[r for r in rows if r['event']=='inference'];base=rows[0]
t=np.array([r['result']['t_s'] for r in s]);t-=t[0]
o=np.array([r['result']['observation'][-12:] for r in s])
xy=o[:,:2]*1000;speed=np.linalg.norm(o[:,2:4],axis=1)*1000;d=np.linalg.norm(xy,axis=1)
good=(d<=10)&(speed<=15)
intervals=np.diff(t,prepend=t[0]);stable=0.;longest=0.
for ok,dt in zip(good,intervals):
    stable=stable+dt if ok and dt<=.15 else 0.
    longest=max(longest,stable)
out=Path('output')/a.log.stem;out.mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
ax[0,0].plot(xy[:,0],xy[:,1],color='steelblue');ax[0,0].scatter(*xy[0],label='Start',color='green');ax[0,0].scatter(*xy[-1],label='End',color='red');ax[0,0].scatter(0,0,marker='+',color='black',label='Center')
ax[0,0].set(xlabel='Tray X (mm)',ylabel='Tray Y (mm)',title='Observed ball path',aspect='equal');ax[0,0].legend()
ax[0,1].plot(t,d,label='Distance (mm)');ax[0,1].plot(t,speed,label='Estimated speed (mm/s)');ax[0,1].set(xlabel='Active time (s)',title='Recorded distance and estimated speed');ax[0,1].legend()
stats={}
for panel,n,label in [(ax[1,0],'wrist_flex','J4'),(ax[1,1],'wrist_roll','J5')]:
    target=np.array([r['sent_deg'][n] for r in s])-base['base_goal_deg'][n]
    measured=np.array([r['measured_deg'][n] for r in s])-base['measured_reference_deg'][n]
    panel.plot(t,target,label='Sent goal offset');panel.step(t,measured,where='post',label='Measured offset');panel.set(xlabel='Active time (s)',ylabel='Offset (deg)',title=label+' (separate goal/measured baselines)');panel.legend()
    stats[n]={'target_min_max_deg':[float(target.min()),float(target.max())],'measured_min_max_deg':[float(measured.min()),float(measured.max())],'final_target_offset_deg':float(target[-1]),'final_measured_offset_deg':float(measured[-1]),'max_relative_tracking_gap_deg':float(np.max(abs(target-measured)))}
    absolute_gap=np.array([r['sent_deg'][n]-r['measured_deg'][n] for r in s])
    stats[n].update(final_absolute_goal_error_deg=float(absolute_gap[-1]),max_absolute_goal_error_deg=float(abs(absolute_gap).max()))
for panel in ax.flat:panel.grid(alpha=.3)
fig.savefig(out/'trajectory.png',dpi=150);plt.close(fig)
summary=dict(source=str(a.log),samples=len(s),duration_s=float(t[-1]),start_distance_mm=float(d[0]),closest_distance_mm=float(d.min()),closest_time_s=float(t[d.argmin()]),largest_distance_mm=float(d.max()),final_distance_mm=float(d[-1]),final_estimated_speed_mm_s=float(speed[-1]),max_interval_s=float(np.diff(t).max()),mean_interval_s=float(np.diff(t).mean()),joints=stats,ending=rows[-1],fault_events=[r for r in rows if r['event']=='fault'])
summary.update(requested_duration_s=base.get('duration_s'),first_control_log_time_s=s[0]['result']['t_s'],
    final_stable_s=stable,longest_stable_s=longest,start_xy_mm=xy[0].tolist(),final_xy_mm=xy[-1].tolist(),
    final_5s_mean_distance_mm=float(d[t>=t[-1]-5].mean()),final_5s_max_speed_mm_s=float(speed[t>=t[-1]-5].max()),
    time_within_10mm_s=float(intervals[d<=10].sum()),
    max_camera_age_ms=1000*max(r['result']['camera_age_s'] for r in s),
    raw_action_clipped_fraction=np.mean(np.abs(np.array([r['result']['raw_action'] for r in s]))>1,axis=0).tolist(),
    max_observed_position_step_mm=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).max()),
    camera_note='Positions and velocities are processed camera estimates; raw images are not in this log.',
    separate_baselines_note='Relative tracking gap includes the difference between saved goal and measured references; it is not absolute servo target error.')
segments=[];begin=None
for i,ok in enumerate(good):
    if ok and begin is None:begin=i
    if begin is not None and (not ok or i==len(good)-1):
        end=i if ok else i-1
        segments.append(dict(start_s=float(t[begin]),end_s=float(t[end]),duration_s=float(t[end]-t[begin])))
        begin=None
summary['stable_segments']=segments
summary['longest_stable_s']=max((v['duration_s'] for v in segments),default=0.)
summary['final_stable_s']=segments[-1]['duration_s'] if segments and good[-1] else 0.
(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
