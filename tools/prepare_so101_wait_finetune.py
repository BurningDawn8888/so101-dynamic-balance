import argparse,torch
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
d=torch.load(a.source,map_location='cpu',weights_only=False)
assert d['actor_state_dict']['mlp.0.weight'].shape[1]==56
d['actor_state_dict']['distribution.std_param']=torch.tensor([.04,.04,.3])
d['optimizer_state_dict']['state']={};d['iter']=0
d['infos']={'source':str(a.source),'phase':'recovery-priority fine-tune','simulation_only':True,'gate_inference':'sample learned Gaussian; target means'}
a.output.parent.mkdir(parents=True,exist_ok=True);torch.save(d,a.output);print(a.output)
