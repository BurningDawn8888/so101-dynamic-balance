"""Expand V7 actor with learned update gate, resetting incompatible optimizer state."""
import argparse,torch
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--goal-memory',action='store_true');a=p.parse_args()
d=torch.load(a.source,map_location='cpu',weights_only=False);s=d['actor_state_dict']
last=max(int(k.split('.')[1]) for k in s if k.startswith('mlp.') and k.endswith('.weight'))
w=s[f'mlp.{last}.weight'];b=s[f'mlp.{last}.bias'];assert w.shape[0]==2
s[f'mlp.{last}.weight']=torch.cat((w,torch.zeros_like(w[:1])),0)
s[f'mlp.{last}.bias']=torch.cat((b,torch.tensor([.2])))
s['distribution.std_param']=torch.tensor([.2,.2,.5])
if a.goal_memory:
    for key in ('actor_state_dict','critic_state_dict'):
        old=d[key]['mlp.0.weight'];assert old.shape[1]==48
        expanded=torch.zeros((old.shape[0],56),dtype=old.dtype)
        for frame in range(4):expanded[:,frame*14:frame*14+12]=old[:,frame*12:frame*12+12]
        d[key]['mlp.0.weight']=expanded
for key in d:
    if 'optimizer' in key and isinstance(d[key],dict) and 'state' in d[key]:d[key]['state']={}
d['iter']=0;d['infos']={'source':str(a.source),'action_contract':'two absolute targets plus learned gate > 0 update; otherwise hold','goal_memory':a.goal_memory,'simulation_only':True}
a.output.parent.mkdir(parents=True,exist_ok=True);torch.save(d,a.output)
print(a.output)
