"""把一階近似、clone 的連結、五步 AdaGrad 算成能核對的小數。"""
from pathlib import Path
import json
import numpy as np
import torch
torch.set_default_dtype(torch.float64)

def scalar(first_order=False):
    theta=torch.tensor(1.,requires_grad=True)
    support=.5*(theta-3).square()
    g=torch.autograd.grad(support,theta,create_graph=not first_order)[0]
    fast=theta-.1*g;query=.5*(fast+1).square()
    grad=torch.autograd.grad(query,theta)[0]
    return {'fast_weight':float(fast.detach()),'query_loss':float(query.detach()),'meta_gradient':float(grad)}
def objective(t):
    t1=t-.1*(t-3)
    return .5*(t1+1)**2
def clone_paths():
    parent=torch.nn.Parameter(torch.tensor(2.))
    clone=parent.clone();(clone.square()).backward();linked=float(parent.grad)
    parent.grad=None
    new_leaf=torch.nn.Parameter(parent.clone());new_leaf.square().backward()
    return {'clone_parent_gradient':linked,'new_parameter_parent_gradient':None if parent.grad is None else float(parent.grad),'new_parameter_own_gradient':float(new_leaf.grad)}
def adagrad(theta,detach_accumulator=False,keep_trace=False):
    A=torch.tensor([[3.,.4],[.4,1.6]])
    center=torch.tensor([1.,-1.]);target=torch.tensor([-.5,.8])
    fast=theta;acc=torch.zeros_like(theta);trace=[]
    for t in range(5):
        d=fast-center;loss=.5*d@A@d
        g=torch.autograd.grad(loss,fast,create_graph=True)[0]
        acc=acc+g.square()
        if detach_accumulator:acc=acc.detach()
        fast=fast-.4*g/(acc+1e-8).sqrt()
        trace.append({'step':t+1,'support_gradient':g.detach().tolist(),'sum_squared_gradients':acc.detach().tolist(),'fast_weights':fast.detach().tolist()})
    query=.5*(fast-target).square().sum()
    return query,trace
def main():
    out=Path(__file__).parent/'results';out.mkdir(exist_ok=True)
    full=scalar(False);fo=scalar(True);h=1e-5
    scalar_fd=(objective(1+h)-objective(1-h))/(2*h)
    init=torch.tensor([.5,-.4],requires_grad=True)
    query,trace=adagrad(init);meta=torch.autograd.grad(query,init)[0]
    bad,unused=adagrad(init,True);badgrad=torch.autograd.grad(bad,init)[0]
    fd=[]
    for j in range(2):
        plus=init.detach().clone();minus=init.detach().clone();plus[j]+=h;minus[j]-=h
        fp=adagrad(plus.requires_grad_())[0];fm=adagrad(minus.requires_grad_())[0]
        fd.append(float((fp-fm).detach()/(2*h)))
    assert abs(full['meta_gradient']-scalar_fd)<1e-8
    assert np.max(np.abs(meta.detach().numpy()-fd))<1e-7
    assert np.max(np.abs(badgrad.detach().numpy()-fd))>1e-3
    record={'scalar':{'full_maml':full,'first_order_maml':fo,'finite_difference':scalar_fd,'step':h},'clone':clone_paths(),'adagrad5':{'initial':[.5,-.4],'learning_rate':.4,'epsilon_inside_sqrt':1e-8,'support_hessian':[[3,.4],[.4,1.6]],'support_center':[1,-1],'query_target':[-.5,.8],'trace':trace,'query_loss':float(query.detach()),'full_meta_gradient':meta.detach().tolist(),'finite_difference':fd,'detached_accumulator_gradient':badgrad.detach().tolist(),'max_absolute_gradient_error':float(np.max(np.abs(meta.detach().numpy()-fd)))},'status':'passed'}
    (out/'mechanisms.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record,indent=2))
if __name__=='__main__':main()
