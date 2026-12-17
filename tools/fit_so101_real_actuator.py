"""Offline identification, never imports hardware drivers."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/real/so101_neural/live_20261216_130650.jsonl'
OUT=ROOT/'output/real_actuator_fit_20261216'

def response(t,u,p):
    positive,negative,delay,tau=p
    state=0.; y=0.; out=[]
    for i,ti in enumerate(t):
        idx=np.searchsorted(t,ti-delay,side='right')-1
        target=0. if idx<0 else u[idx]
        state=np.clip(state,target-positive,target+negative)
        dt=.05 if i==0 else ti-t[i-1]
        y+=(state-y)*(1-np.exp(-dt/max(tau,1e-5)))
        out.append(y)
    return np.array(out)

def fit(t,u,y,n):
    bounds=[(0,3),(0,2),(.0,.25),(.001,.3)]
    loss=lambda p:np.mean((response(t,u,p)[:n]-y[:n])**2)
    return differential_evolution(loss,bounds,seed=20261216,popsize=12,maxiter=100,tol=1e-7).x

def main():
    rows=[json.loads(l) for l in SOURCE.read_text().splitlines()]
    s=[r for r in rows if r['event']=='inference'];base=rows[0]
    t=np.array([r['result']['t_s'] for r in s]);t-=t[0]
    OUT.mkdir(parents=True,exist_ok=True)
    result={'source':str(SOURCE.relative_to(ROOT)),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'model':'asymmetric_play_then_first_order','units':'degrees and seconds',
        'reset':'play_state=0; filtered_offset=0; delayed command history=0',
        'equation':'play=clip(previous_play, delayed_goal-positive_width_deg, delayed_goal+negative_width_deg); filtered += (play-filtered)*(1-exp(-dt/tau_s))',
        'limitations':'One 5s closed-loop trace, descriptive effective response; not unique mechanical deadband identification. Heldout is temporal, same trajectory.', 'joints':{}}
    curves={'t_s':t.tolist()}
    for j in ('wrist_flex','wrist_roll'):
        u=np.array([r['sent_deg'][j] for r in s])-base['base_goal_deg'][j]
        y=np.array([r['measured_deg'][j] for r in s])-base['measured_reference_deg'][j]
        # Measurement precedes the write in each row: predict from previous goal.
        u=np.r_[0,u[:-1]]
        n=int(len(t)*.6); train=fit(t,u,y,n); full=fit(t,u,y,len(t))
        pred=response(t,u,full); held=response(t,u,train)
        old=[];accepted=0.
        for v in u:
            if abs(v-accepted)>.4:accepted=v
            old.append(accepted)
        rmse=lambda v,sl:slice_rmse(np.asarray(v),y,sl)
        result['joints'][j]=dict(zip(('positive_width_deg','negative_width_deg','delay_s','tau_s'),map(float,full)))
        result['joints'][j].update(full_rmse_deg=rmse(pred,slice(None)),ideal_rmse_deg=rmse(u,slice(None)),old_threshold_04_rmse_deg=rmse(old,slice(None)),
            temporal_fit_parameters=train.tolist(),heldout_start_s=float(t[n]),heldout_fit_rmse_deg=rmse(held,slice(n,None)),heldout_ideal_rmse_deg=rmse(u,slice(n,None)))
        curves[j]={'command':u.tolist(),'measured':y.tolist(),'fitted':pred.tolist(),'heldout_prediction':held.tolist()}
    (OUT/'fit.json').write_text(json.dumps(result,indent=2))
    (OUT/'curves.json').write_text(json.dumps(curves))
    print(json.dumps(result,indent=2))

def slice_rmse(a,b,sl):return float(np.sqrt(np.mean((a[sl]-b[sl])**2)))
if __name__=='__main__':main()
