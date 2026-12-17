import importlib.util,torch,math
p='source/rebot_lab/tasks/so101_dynamic_balance_real_response/tensor_response.py'
s=importlib.util.spec_from_file_location('response',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
f=m.ResponseFilter(2,'cpu',.01)
f.width_pos[:]=1.;f.width_neg[:]=.5
u=torch.tensor([[2.,-2.],[1.,-1.]])
a=f.apply(u);assert torch.allclose(a,torch.tensor([[1.,-1.5],[0.,-.5]]))
a=f.apply(torch.tensor([[1.5,-1.6],[1.,-1.]]));assert torch.allclose(a,torch.tensor([[1.,-1.5],[0.,-.5]]))
old=f.sent[1].clone();f.reset(torch.tensor([0]));assert torch.equal(f.sent[0],torch.zeros(2));assert torch.equal(f.sent[1],old)
g=m.ResponseFilter(1,'cpu',.01);g.delay_steps[:]=2
for i in range(2):assert torch.equal(g.apply(torch.ones(1,2)),torch.zeros(1,2))
assert torch.equal(g.apply(torch.ones(1,2)),torch.ones(1,2))
g.reset(slice(None));g.delay_steps[:]=0;g.tau[:]=.1
assert torch.allclose(g.apply(torch.ones(1,2)),torch.full((1,2),1-math.exp(-.1)))
print('PASS play reversal, asymmetric widths, per-env reset, delay and lag')
