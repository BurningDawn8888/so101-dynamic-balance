"""Offline-only long-trace response fitting; preserves old fit and pose files."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/long_real_actuator_fit_20261216'
NAMES=('wrist_flex','wrist_roll')
KEYS=('positive_width_deg','negative_width_deg','delay_s','tau_s')

def read(name,manual=None):
    path=ROOT/'logs/real/so101_neural'/name
    rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
    s=[r for r in rows if r['event']=='inference'];b=rows[0]
    t=np.array([r['result']['t_s'] for r in s]);t-=t[0]
    initial=b['base_goal_deg'] if manual is None else json.loads((ROOT/'logs/real/so101_neural'/manual).read_text())['goal_deg']
    return dict(path=path,t=t,base=b,u=np.array([[r['sent_deg'][j]-b['base_goal_deg'][j] for j in NAMES] for r in s]),y=np.array([[r['measured_deg'][j]-b['measured_reference_deg'][j] for j in NAMES] for r in s]),initial=np.array([initial[j]-b['base_goal_deg'][j] for j in NAMES]))

def response(d,j,p):
    pos,neg,delay,tau=p;t=d['t'];u=d['u'][:,j]
    # Same-row encoder is read before the write. side=left respects that.
    indices=np.searchsorted(t,t-delay,side='left')-1
    targets=np.where(indices<0,d['initial'][j],u[np.maximum(indices,0)])
    y=float(d['y'][0,j]);play=y;out=np.empty(len(t));out[0]=y
    for i in range(1,len(t)):
        play=max(targets[i]-pos,min(play,targets[i]+neg))
        y+=(play-y)*(1-np.exp(-(t[i]-t[i-1])/max(tau,1e-5)))
        out[i]=y
    return out

def fit(d,j,n):
    def loss(p):return np.mean((response(d,j,p)[:n]-d['y'][:n,j])**2)
    return differential_evolution(loss,[(0,3),(0,2),(0,.25),(.001,.3)],seed=20261216,popsize=10,maxiter=80,tol=1e-6).x

def main():
    d=read('live_20261216_143641.jsonl','manual_check_20261216_143613_161919.json')
    short=read('live_20261216_130650.jsonl');old=json.loads((ROOT/'output/real_actuator_fit_20261216/fit.json').read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    result=dict(source=str(d['path'].relative_to(ROOT)),source_sha256=hashlib.sha256(d['path'].read_bytes()).hexdigest(),model='asymmetric_play_then_first_order',units='degrees and seconds',reset='play_state=0; filtered_offset=0; delayed command history=0 for reference starts. Fitting uses measured initial output and pre-run held goal.',limitations='One long closed-loop trajectory; temporal split is not independent hardware validation. Effective delays include sampling and downstream physics must be checked separately. Initial command offset must be reproduced for replay.',initial_command_offset_deg=d['initial'].tolist(),joints={})
    curves={'t_s':d['t'].tolist()};n=int(len(d['t'])*.6)
    for j,name in enumerate(NAMES):
        full=fit(d,j,len(d['t']));train=fit(d,j,n);previous=[old['joints'][name][k] for k in KEYS]
        rmse=lambda pred,y:float(np.sqrt(np.mean((pred-y)**2)))
        pred=response(d,j,full);held=response(d,j,train);oldpred=response(d,j,previous)
        result['joints'][name]=dict(zip(KEYS,map(float,full)))
        result['joints'][name].update(full_rmse_deg=rmse(pred,d['y'][:,j]),old_fit_long_rmse_deg=rmse(oldpred,d['y'][:,j]),heldout_start_s=float(d['t'][n]),heldout_fit_rmse_deg=rmse(held[n:],d['y'][n:,j]),heldout_old_rmse_deg=rmse(oldpred[n:],d['y'][n:,j]),temporal_fit_parameters=train.tolist(),short_log_new_rmse_deg=rmse(response(short,j,full),short['y'][:,j]),short_log_old_rmse_deg=rmse(response(short,j,previous),short['y'][:,j]))
        curves[name]=dict(command=d['u'][:,j].tolist(),measured=d['y'][:,j].tolist(),fitted=pred.tolist(),old_fit=oldpred.tolist(),heldout_prediction=held.tolist())
    (OUT/'fit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');(OUT/'curves.json').write_text(json.dumps(curves),encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
