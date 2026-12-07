"""Independent torch expressions for the saved hand-derived gradients."""
from pathlib import Path
import json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
d=json.loads((ROOT/'outputs/results.json').read_text(encoding='utf-8'))
s=d['single_neuron']
x=torch.tensor(s['x'],dtype=torch.float64)
t=torch.tensor(s['w']+[s['b']],dtype=torch.float64,requires_grad=True)
z=t[:2]@x+t[2];p=torch.sigmoid(z)
loss=(p-s['target'])**2
g=torch.autograd.grad(loss,t,retain_graph=True)[0]
bce=torch.nn.functional.binary_cross_entropy_with_logits(z,torch.tensor(s['target'],dtype=torch.float64))
gb=torch.autograd.grad(bce,t)[0]
q=d['xor_gradient'];par={k:torch.tensor(v,dtype=torch.float64,requires_grad=True)for k,v in q['parameters'].items()}
X=torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]],dtype=torch.float64)
y=torch.tensor([0.,1.,1.,0.],dtype=torch.float64)
h=torch.sigmoid(X@par['W1'].T+par['b1'])
logits=h@par['w2']+par['b2'][0]
L=torch.nn.functional.binary_cross_entropy_with_logits(logits,y)
gg=torch.autograd.grad(L,tuple(par.values()))
rows=[]
for (key,value),grad in zip(par.items(),gg):
    expected=np.array(q['gradient'][key]);got=grad.detach().numpy()
    rows.append(dict(parameter=key,shape=list(got.shape),autograd=got.tolist(),manual=expected.tolist(),maximum_error=float(np.abs(got-expected).max())))
out=dict(status='passed',torch=torch.__version__,dtype='float64',
    single_squared=dict(autograd=g.detach().numpy().tolist(),manual=s['gradient'],maximum_error=float(np.abs(g.detach().numpy()-np.array(s['gradient'])).max())),
    single_bce=dict(autograd=gb.detach().numpy().tolist(),manual=s['bce_logit_gradient'],maximum_error=float(np.abs(gb.detach().numpy()-np.array(s['bce_logit_gradient'])).max())),
    xor=dict(parameters=9,loss=float(L.detach()),manual_loss=q['loss'],checks=rows,maximum_error=max(r['maximum_error']for r in rows)))
assert out['single_squared']['maximum_error']<1e-12
assert out['single_bce']['maximum_error']<1e-12
assert out['xor']['maximum_error']<1e-12
(ROOT/'outputs/autograd-check.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
