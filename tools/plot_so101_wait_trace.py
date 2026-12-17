"""Fixed scene 2: decision holds, actual command ramp, ball motion and disturbances."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--policy',default='sampled_gate');a=p.parse_args()
scene=1
for condition in ('nominal','stress'):
    data={policy:[json.loads(line) for line in (a.root/(a.policy if policy=='candidate' else policy)/condition/'frames.jsonl').read_text().splitlines()] for policy in ('baseline','candidate')}
    rows=data['candidate'];times=np.array([r['time_s'] for r in rows]);actions=np.array([r['policy_action'][scene] for r in rows])
    hold=actions[:,2]<=0;edge=np.diff(np.r_[False,hold,False].astype(int))
    starts=np.flatnonzero(edge==1);ends=np.flatnonzero(edge==-1)
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True,layout='constrained')
    for policy in ('baseline','candidate'):
        rows=data[policy];valid=np.array([r['alive_first_episode'][scene] for r in rows])
        position=np.array([r['ball_position_m'][scene] for r in rows]);velocity=np.array([r['ball_velocity_m_s'][scene] for r in rows])
        radius=np.linalg.norm(position[:,:2],axis=1)*1000;speed=np.linalg.norm(velocity[:,:2],axis=1)*1000
        radius[~valid]=np.nan;speed[~valid]=np.nan
        axes[0].plot(times,radius,label=policy);axes[1].plot(times,speed,label=policy)
    rows=data['candidate'];command=np.array([r['requested_wrist_offset_deg'][scene] for r in rows]);goal=np.array([r['remembered_goal_deg'][scene] for r in rows])
    for j,name in enumerate(('J4','J5')):
        axes[2].plot(times,command[:,j],label=f'{name} rate-limited command')
        axes[2].plot(times,goal[:,j],linestyle=':',alpha=.65,label=f'{name} retained goal')
    for ax in axes:
        for start,end in zip(starts,ends):ax.axvspan(times[start]-.05,times[min(end-1,len(times)-1)],color='green',alpha=.10)
        for kick in (8,18):ax.axvline(kick,color='black',linestyle='--',alpha=.6)
        ax.grid(alpha=.2);ax.legend(loc='upper right')
    axes[0].set_ylabel('Radius (mm)');axes[1].set_ylabel('Ball speed (mm/s)');axes[2].set_ylabel('Wrist offset (deg)');axes[2].set_xlabel('Time (s)')
    fig.suptitle(f'{condition}, {a.policy}, fixed scene 2: green = keeps previous goal; dashed = disturbances')
    fig.savefig(a.root/f'{condition}_wait_trace_scene2.png',dpi=140);plt.close(fig)
