"""Addition, concatenation, and gradients in a two-dimensional teaching example."""
from pathlib import Path
import json, torch
torch.set_num_threads(1)
W=torch.tensor([[2.,0.],[0.,3.]],dtype=torch.float64)
x=torch.tensor([1.,2.],dtype=torch.float64,requires_grad=True)
p=torch.tensor([3.,4.],dtype=torch.float64)
y=W@(x+p)
loss=y.square().sum()/2
loss.backward()
fixed={"x":x.detach().tolist(),"p":p.tolist(),"W":W.tolist(),"sum":(x+p).detach().tolist(),"output":y.detach().tolist(),"loss":loss.item(),"x_gradient":x.grad.tolist(),"p_requires_grad":p.requires_grad,"p_gradient":None if p.grad is None else p.grad.tolist()}
x2=x.detach().clone().requires_grad_();p2=p.clone().requires_grad_();y2=W@(x2+p2);(y2.square().sum()/2).backward()
learned={"output":y2.detach().tolist(),"x_gradient":x2.grad.tolist(),"p_gradient":p2.grad.tolist()}
cat_W=torch.cat([W,W],dim=1)
cat=torch.cat([x.detach(),p])
concat_output=cat_W@cat
A=torch.eye(2,dtype=torch.float64);B=2*A
pairs=[(torch.tensor([1.,0.],dtype=torch.float64),torch.tensor([0.,1.],dtype=torch.float64)),(torch.tensor([0.,1.],dtype=torch.float64),torch.tensor([1.,0.],dtype=torch.float64))]
separate=[{"x":a.tolist(),"p":b.tolist(),"sum":(a+b).tolist(),"Ax_plus_Bp":(A@a+B@b).tolist()} for a,b in pairs]
r={"torch":torch.__version__,"dtype":"float64","threads":1,"fixed_position":fixed,"learned_position":learned,"concat_tied_blocks":{"matrix":cat_W.tolist(),"input":cat.tolist(),"output":concat_output.tolist(),"max_abs_difference":float((concat_output-y.detach()).abs().max())},"concat_separate_blocks":{"A":A.tolist(),"B":B.tolist(),"pairs":separate},"interpretation":"Arithmetic example for additive absolute positional encoding; the main lesson's Llama uses RoPE on queries and keys."}
out=Path(__file__).resolve().parents[1]/"sources/notes/inside-live2025-position-addition-results.json"
out.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(r,ensure_ascii=False))
