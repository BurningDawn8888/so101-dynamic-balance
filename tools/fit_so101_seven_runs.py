"""Whole-run held-out actuator identification. Offline; frozen pose references."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution
from fit_so101_long_response import response,KEYS,NAMES

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/seven_run_response_20261216'
FILES=['154238','154348','154444','154551','154643','154744','154852']
HELD={'154348','154852'} # Fixed before fitting; two complete runs excluded from optimization.

def read(stamp):
    path=ROOT/f'logs/real/so101_neural/live_20261216_{stamp}.jsonl'
    rows=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    samples=[r for r in rows if r['event']=='inference'];base=rows[0]
    times=np.array([r['result']['t_s'] for r in samples]);times-=times[0]
    initial=base.get('initial_goal_deg',samples[0]['result']['actual_command_deg'])
    return dict(name=path.name,path=path,t=times,
        u=np.array([[r['sent_deg'][j]-base['base_goal_deg'][j] for j in NAMES] for r in samples]),
        y=np.array([[r['measured_deg'][j]-base['measured_reference_deg'][j] for j in NAMES] for r in samples]),
        initial=np.array([initial[j]-base['base_goal_deg'][j] for j in NAMES]))

def main():
    OUT.mkdir(parents=True,exist_ok=True);data={s:read(s) for s in FILES}
    old=json.loads((ROOT/'output/real_actuator_fit_20261216/fit.json').read_text())
    v5=json.loads((ROOT/'output/long_real_actuator_fit_20261216/fit.json').read_text())
    result=dict(model='asymmetric_play_then_first_order',units='degrees and seconds',
        training_runs=[data[s]['name'] for s in FILES if s not in HELD],
        heldout_runs=[data[s]['name'] for s in FILES if s in HELD],
        source_hashes={str(d['path'].relative_to(ROOT)):hashlib.sha256(d['path'].read_bytes()).hexdigest() for d in data.values()},
        limitations='Effective encoder response only; ball friction not identified by this fit. Closed-loop correlated data; fits do not prove causal delay. Initial hidden play state approximated by first encoder sample. Legacy first-row command may already include first write (up to 0.1 degree uncertainty). References never changed. Held-out runs never used for optimizer; selection on held-out results is not a third independent validation.',joints={})
    curves={s:dict(t_s=d['t'].tolist(),command=d['u'].tolist(),measured=d['y'].tolist()) for s,d in data.items()}
    for j,name in enumerate(NAMES):
        def loss(p):
            return np.mean([np.mean((response(d,j,p)-d['y'][:,j])**2) for s,d in data.items() if s not in HELD])
        fit=differential_evolution(loss,[(0,3),(0,2),(0,.25),(.001,.3)],seed=20261216,popsize=8,maxiter=55,tol=1e-6)
        p=fit.x;previous=[(v5 if j==1 else old)['joints'][name][k] for k in KEYS]
        result['joints'][name]=dict(zip(KEYS,map(float,p)))
        metrics={}
        for s,d in data.items():
            pred=response(d,j,p);prior=response(d,j,previous)
            metrics[s]=dict(split='heldout' if s in HELD else 'train',new_rmse_deg=float(np.sqrt(np.mean((pred-d['y'][:,j])**2))),v5_rmse_deg=float(np.sqrt(np.mean((prior-d['y'][:,j])**2))))
            curves[s][name]=dict(new=pred.tolist(),v5=prior.tolist())
        result['joints'][name]['per_run']=metrics
        print(name,json.dumps(result['joints'][name]),flush=True)
    (OUT/'fit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    selected=dict(result)
    selected['joints']={NAMES[0]:result['joints'][NAMES[0]],NAMES[1]:v5['joints'][NAMES[1]]}
    selected['selection']='J4 batch fit improves both held-out runs; J5 retained V5 long fit because batch candidate worsens both held-out runs. Candidate J5 used only as uncertainty endpoint.'
    (OUT/'simulation_fit.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
    (OUT/'curves.json').write_text(json.dumps(curves),encoding='utf-8')
    print('Saved',OUT,flush=True)

if __name__=='__main__':main()
