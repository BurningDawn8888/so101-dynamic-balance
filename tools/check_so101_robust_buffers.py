"""CPU-only buffer equivalence/partial reset checks; no Isaac or GPU startup."""
import importlib.util,math,json
from pathlib import Path
from collections import deque
import torch
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'source/rebot_lab/tasks/so101_dynamic_balance_robust/tensor_buffers.py'
spec=importlib.util.spec_from_file_location('buffers',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
torch.manual_seed(20261216)
n=12;dt=1/120
c=module.CommandBuffer(n,'cpu',dt,9);delays=torch.tensor([0,3,6,9]*3);dead=torch.tensor([0,.2,.4]*4)[:,None]*math.pi/180
c.delay_steps.copy_(delays);c.deadband.copy_(dead)
queues=[deque() for _ in range(n)];accepted=torch.zeros(n,2);sent=accepted.clone();requested=accepted.clone();max_error=0.
for step in range(1200):
    if step%6==0:
        goal=torch.rand(n,2)*math.radians(10)-math.radians(5)
        requested+=(goal-requested).clamp(-math.radians(.1),math.radians(.1))
    if step==437:
        ids=torch.tensor([1,5,8]);c.reset(ids)
        for i in ids.tolist():
            for item in queues[i]:item.zero_()
            accepted[i]=0;sent[i]=0;requested[i]=0
    actual=c.apply(requested)
    for i in range(n):
        queues[i].append(requested[i].clone())
        while len(queues[i])>int(delays[i])+1:queues[i].popleft()
        lag=queues[i][0] if len(queues[i])>int(delays[i]) else torch.zeros(2)
        accepted[i]=torch.where((lag-accepted[i]).abs()>dead[i],lag,accepted[i])
        sent[i]+=(accepted[i]-sent[i]).clamp(-math.radians(2)*dt,math.radians(2)*dt)
        if delays[i]==0 and dead[i]==0:sent[i]=requested[i]
    max_error=max(max_error,float((actual-sent).abs().max()))
assert max_error==0.,max_error
b=module.ObservationBuffer(n,'cpu',2);b.delay_steps.copy_(torch.tensor([0,1,2]*4))
history=[];error=0.
for tick in range(50):
    raw=torch.arange(n*12,dtype=torch.float32).reshape(n,12)+tick*1000
    reset=torch.zeros(n,dtype=torch.bool)
    if tick==0:reset[:]=True
    if tick==23:reset[[1,7]]=True;b.reset(torch.tensor([1,7]))
    history.append(raw[:,:4].clone())
    for previous in history:previous[reset]=raw[reset,:4]
    got=b.apply(raw,tick,reset)
    duplicate=b.apply(raw,tick,reset)
    assert torch.equal(got,duplicate)
    expected=raw.clone()
    for i in range(n):expected[i,:4]=history[max(0,tick-int(b.delay_steps[i]))][i]
    error=max(error,float((got-expected).abs().max()))
assert error==0.,error
print(json.dumps({'command_equivalence_max_error_rad':max_error,'observation_equivalence_max_error':error,'command_physics_steps':1200,'num_envs':n,'partial_reset_checked':True,'duplicate_observation_tick_checked':True,'pass':True}))
