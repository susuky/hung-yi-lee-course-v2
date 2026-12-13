"""Numerical companion for normalization.json.

Run from repository root:
    .qa/torch-env/Scripts/python.exe experiments/math_normalization_examples.py

All neural calculations use CPU float64. Algebraic eps=0 examples use explicit
formulas; installed PyTorch 2.15 requires eps>0 for training BatchNorm.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
torch.manual_seed(113)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/math-normalization"
OUT.mkdir(parents=True, exist_ok=True)
checks = []
groups = {}

def plain(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x

def close(name, actual, expected, atol=1e-10, rtol=1e-10):
    a, b = np.asarray(plain(actual), dtype=float), np.asarray(plain(expected), dtype=float)
    err = float(np.max(np.abs(a-b))) if a.size else 0.
    ok = bool(np.allclose(a, b, atol=atol, rtol=rtol))
    checks.append({"name": name, "passed": ok, "max_absolute_error": err})
    return ok

def truth(name, condition):
    checks.append({"name": name, "passed": bool(condition)})

def norm1(x, gamma=1., beta=0., eps=0.):
    u = x - x.mean()
    return gamma*u/torch.sqrt(u.square().mean()+eps)+beta

def gd(X, y, rate, steps):
    w = torch.zeros(X.shape[1])
    rows = []
    for t in range(steps+1):
        residual = X@w-y
        rows.append({"step": t, "weights": plain(w),
                     "loss": float(residual.square().mean()/2)})
        if t < steps:
            w -= rate*(X.T@residual)/len(y)
    return rows

# 1. Exact reparameterization of the same least-squares model.
X = torch.tensor([[-1.,-100.],[-1.,100.],[1.,-100.],[1.,100.]])
wstar = torch.tensor([2.,-.03])
y = X@wstar
scale = torch.sqrt(X.square().mean(0))
Z = X/scale
beta_star = scale*wstar
H, Hs = X.T@X/4, Z.T@Z/4
raw_path, scaled_path = gd(X,y,.0001,100), gd(Z,y,1.,3)
close("same predictions after feature rescaling", Z@beta_star, y)
close("raw Hessian", H, [[1,0],[0,10000]])
close("rescaled Hessian", Hs, torch.eye(2))
close("initial objective", raw_path[0]["loss"], 6.5)
close("rescaled one step solves this quadratic", scaled_path[1]["loss"], 0)
close("raw first step", raw_path[1]["weights"], [.0002,-.03])
groups["conditioning"] = dict(X=X,y=y,raw_optimum=wstar,scale=scale,
    rescaled_optimum=beta_star,H=H,rescaled_H=Hs,
    raw_learning_rate=.0001,rescaled_learning_rate=1.,
    raw_path=raw_path,scaled_path=scaled_path,
    raw_condition_number=10000.,rescaled_condition_number=1.)

# 2. Forward normalization, affine parameters, epsilon, and constant inputs.
x = torch.tensor([1.,2.,3.])
mu, v = x.mean(), x.var(correction=0)
hat = norm1(x)
gamma, beta = 2.,3.
affine = norm1(x,gamma,beta)
eps = .5
hat_eps = norm1(x,eps=eps)
close("mean and biased variance", [mu,v], [2,2/3])
close("ideal standardized values", hat, [-np.sqrt(1.5),0,np.sqrt(1.5)])
close("epsilon changes output variance", hat_eps.var(correction=0), 4/7)
close("affine mean and variance", [affine.mean(),affine.var(correction=0)], [3,4])
close("constant values normalize to beta", norm1(torch.full((3,),5.),2,3,1e-5), [3,3,3])
groups["forward"] = dict(input=x,mean=mu,biased_variance=v,
    ideal_hat=hat,gamma=gamma,beta=beta,affine=affine,eps=eps,
    epsilon_hat=hat_eps,epsilon_variance=hat_eps.var(correction=0),
    ideal_std=torch.sqrt(v),epsilon_denominator=torch.sqrt(v+eps))

# 3. Another example changes through the shared statistics.
changed = torch.tensor([1.,2.,30.])
changed_hat = norm1(changed)
close("changed batch mean and variance",
      [changed.mean(),changed.var(correction=0)], [11,542/3])
truth("unchanged first input gets a changed output", abs(float(hat[0]-changed_hat[0]))>.4)
groups["batch_coupling"] = dict(original=x,changed=changed,
    original_hat=hat,changed_hat=changed_hat,
    changed_mean=changed.mean(),changed_variance=changed.var(correction=0),
    changed_std=changed.std(correction=0))

# 4. Full backward with direct, mean and variance paths.
upstream = torch.tensor([1.,2.,0.])
def manual_backward(x,g,gamma,eps):
    u=x-x.mean()
    r=torch.sqrt(u.square().mean()+eps)
    h=u/r
    dv=-gamma*torch.sum(g*u)/(2*r**3)
    dmu=-gamma*torch.sum(g)/r
    direct=gamma*g/r
    via_variance=dv*2*u/len(x)
    via_mean=torch.ones_like(x)*dmu/len(x)
    return dict(dx=direct+via_variance+via_mean,
        compact=gamma/r*(g-g.mean()-h*(g*h).mean()),
        dgamma=torch.sum(g*h),dbeta=torch.sum(g),
        direct=direct,via_variance=via_variance,via_mean=via_mean,
        dvariance=dv,dmean=dmu,hat=h,denominator=r)
ideal_backward=manual_backward(x,upstream,2.,0.)
back=manual_backward(x,upstream,2.,.5)
xx=x.clone().requires_grad_()
gg=torch.tensor([2.],requires_grad=True)
bb=torch.tensor([3.],requires_grad=True)
yy=F.batch_norm(xx[:,None],None,None,gg,bb,training=True,eps=.5).squeeze(1)
actual=torch.autograd.grad((yy*upstream).sum(),(xx,gg,bb))
fd=[]
for i in range(3):
    delta=torch.zeros(3);delta[i]=1e-6
    fd.append(float(((norm1(x+delta,2,3,.5)-norm1(x-delta,2,3,.5))*upstream).sum()/2e-6))
close("backward three paths equal compact formula", back["dx"], back["compact"])
close("backward matches torch BatchNorm input", actual[0], back["dx"])
close("backward matches torch gamma beta", [actual[1].item(),actual[2].item()],
      [back["dgamma"],back["dbeta"]])
close("backward central finite differences", fd, back["dx"],atol=2e-9)
close("ideal backward hand example", ideal_backward["dx"],
      [-np.sqrt(1.5),2*np.sqrt(1.5),-np.sqrt(1.5)])
close("shift invariance means input gradients sum to zero", back["dx"].sum(),0)
groups["backward"] = dict(input=x,upstream=upstream,ideal_eps_zero=ideal_backward,
    eps_positive=.5,manual=back,torch_gradients=actual,finite_difference=fd,
    frozen_statistics_gradient=2*upstream/torch.sqrt(v))

# 5. The complete Jacobian shows exactly how examples are coupled.
def formula_jacobian(x,gamma,eps):
    m=len(x);u=x-x.mean();r=torch.sqrt(u.square().mean()+eps)
    return gamma/r*(torch.eye(m)-torch.ones(m,m)/m-torch.outer(u,u)/(m*r*r))
J0=formula_jacobian(x,2,0.)
Je=formula_jacobian(x,2,.5)
Jauto=torch.autograd.functional.jacobian(lambda a:norm1(a,2,3,.5),x)
r=torch.sqrt(v+.5)
close("Jacobian matches autograd", Je,Jauto)
close("Jacobian kills constant shift", Je@torch.ones(3),torch.zeros(3))
close("ideal Jacobian kills radial direction", J0@(x-x.mean()),torch.zeros(3))
close("epsilon Jacobian eigenvalues", torch.linalg.eigvalsh(Je),
      [0,float(2*.5/r**3),float(2/r)])
truth("ideal rank is M minus two", int(torch.linalg.matrix_rank(J0))==1)
truth("positive epsilon rank is M minus one", int(torch.linalg.matrix_rank(Je))==2)
groups["jacobian"] = dict(input=x,gamma=2,eps=.5,ideal=J0,positive_eps=Je,
    eigenvalues=torch.linalg.eigvalsh(Je),ideal_rank=int(torch.linalg.matrix_rank(J0)),
    positive_eps_rank=int(torch.linalg.matrix_rank(Je)),
    frozen_statistics=torch.eye(3)*(2/torch.sqrt(v)))

# 6. CNN statistics span batch, height and width, separately per channel.
base=torch.arange(1.,9.).reshape(2,1,2,2)
images=torch.cat([base,10*base],dim=1)
means=images.mean((0,2,3));variances=images.var((0,2,3),correction=0)
g=torch.tensor([2.,-.5]);b=torch.tensor([3.,1.])
manual=(images-means[None,:,None,None])/torch.sqrt(variances[None,:,None,None]+1e-5)
manual=manual*g[None,:,None,None]+b[None,:,None,None]
cnn=nn.BatchNorm2d(2,eps=1e-5,track_running_stats=False)
with torch.no_grad(): cnn.weight.copy_(g);cnn.bias.copy_(b)
cnn_result=cnn(images)
close("CNN manual axes match BatchNorm2d",cnn_result,manual)
close("CNN channel statistics",means,[4.5,45])
close("CNN channel variances",variances,[5.25,525])
close("CNN learned parameter count",sum(p.numel() for p in cnn.parameters()),4)
groups["cnn_axes"]=dict(shape=list(images.shape),input=images,means=means,
    variances=variances,values_per_channel=8,output=cnn_result,learned_parameters=4)

# 7. Dense singleton and image singleton use different statistic counts.
singletons=[]
for shape,kind in [((1,2),"dense"),((1,2,2,2),"image"),((1,2,1,1),"one_pixel")]:
    layer=nn.BatchNorm1d(2) if len(shape)==2 else nn.BatchNorm2d(2)
    try:
        result=layer(torch.arange(np.prod(shape),dtype=torch.float64).reshape(shape))
        singletons.append(dict(shape=shape,kind=kind,accepted=True,output=plain(result)))
    except ValueError as exc:
        singletons.append(dict(shape=shape,kind=kind,accepted=False,error=str(exc)))
truth("dense singleton rejected",not singletons[0]["accepted"])
truth("one image with four pixels accepted",singletons[1]["accepted"])
truth("one value per channel rejected",not singletons[2]["accepted"])
groups["singleton"]=singletons

# 8. Correct loss weights preserve a fixed function, but BN changes that function.
bx=torch.tensor([-3.,-1.,1.,3.])
targets=torch.tensor([-1.,1.,-1.,1.])
def batch_objective(split,use_batch_stats):
    inp=bx.clone().requires_grad_()
    gain=torch.tensor([2.],requires_grad=True)
    offset=torch.tensor([.5],requires_grad=True)
    chunks=[range(4)] if not split else [range(2),range(2,4)]
    losses=[];outs=[]
    for ids in chunks:
        ids=list(ids)
        yi=F.batch_norm(inp[ids,None],
            None if use_batch_stats else torch.tensor([0.]),
            None if use_batch_stats else torch.tensor([5.]),
            gain,offset,training=use_batch_stats,eps=.5).squeeze(1)
        outs.append(yi)
        losses.append(len(ids)/4*(yi-targets[ids]).square().mean())
    loss=sum(losses)
    dx,dg,db=torch.autograd.grad(loss,(inp,gain,offset))
    return dict(output=torch.cat(outs),loss=loss,dx=dx,dgamma=dg,dbeta=db)
train_full=batch_objective(False,True);train_micro=batch_objective(True,True)
eval_full=batch_objective(False,False);eval_micro=batch_objective(True,False)
truth("training microbatches change normalized output",not torch.allclose(train_full["output"],train_micro["output"]))
truth("training microbatches change gamma gradient",not torch.allclose(train_full["dgamma"],train_micro["dgamma"]))
for key in ["output","loss","dx","dgamma","dbeta"]:
    close("fixed statistics accumulation matches "+key,eval_full[key],eval_micro[key])
groups["microbatch"]=dict(input=bx,target=targets,eps=.5,gamma=2,beta=.5,
    train_full=train_full,train_micro=train_micro,eval_full=eval_full,eval_micro=eval_micro)

# 9. Training uses biased variance; running_var receives the unbiased estimator.
bn=nn.BatchNorm1d(1,eps=.5,momentum=.1)
with torch.no_grad():bn.weight.fill_(2);bn.bias.fill_(3)
states=[]
for values in [[1.,2.,3.],[2.,4.,6.]]:
    batch=torch.tensor(values)[:,None]
    train_out=bn(batch)
    states.append(dict(batch=values,mean=batch.mean(),
        biased_var=batch.var(correction=0),unbiased_var=batch.var(correction=1),
        running_mean=bn.running_mean.clone(),running_var=bn.running_var.clone(),
        num_batches=int(bn.num_batches_tracked),train_output=train_out.squeeze(1)))
bn.eval()
eval_out=bn(torch.tensor([[2.]]))
close("running mean after two batches",bn.running_mean,[.58])
close("running variance after two batches",bn.running_var,[1.3])
close("eval output from buffers",eval_out.item(),2*(2-.58)/np.sqrt(1.3+.5)+3)
small=nn.BatchNorm1d(1,eps=.5,momentum=1,affine=False)
same_train=small(x[:,None])
small.eval();same_eval=small(x[:,None])
close("running var stores sample variance",small.running_var,[1.])
truth("same batch train eval use different variance estimators",not torch.allclose(same_train,same_eval))
groups["running_statistics"]=dict(momentum=.1,eps=.5,states=states,
    eval_input=2,eval_output=eval_out.item(),momentum_one_train=same_train.squeeze(1),
    momentum_one_eval=same_eval.squeeze(1),momentum_one_running_var=small.running_var)

# 10. momentum=None averages batches equally, not individual examples equally.
cma=nn.BatchNorm1d(1,momentum=None,affine=False)
batches=[torch.tensor([0.,2.]),torch.tensor([8.,10.,12.,14.])]
for arr in batches:cma(arr[:,None])
pooled=torch.cat(batches)
close("cumulative batch means",cma.running_mean,[6])
close("pooled example mean",pooled.mean(),46/6)
close("cumulative unbiased within batch variances",cma.running_var,[13/3])
ordered=[]
for means_order in [[2.,4.],[4.,2.]]:
    value=0.
    for m in means_order:value=.9*value+.1*m
    ordered.append(value)
close("EMA order matters",ordered,[.58,.56])
groups["moving_average"]=dict(batch_sizes=[2,4],batch_means=[1,11],
    cumulative_running_mean=cma.running_mean,cumulative_running_var=cma.running_var,
    pooled_mean=pooled.mean(),pooled_biased_var=pooled.var(correction=0),
    pooled_unbiased_var=pooled.var(correction=1),
    ema_orders=[[2,4],[4,2]],ema_running_means=ordered,
    lecture_p_old=.9,torch_m_new=.1)

# 11. Module mode, gradient tracking, affine freezing, and statistics tracking.
mode=nn.BatchNorm1d(1)
with torch.no_grad():mode(torch.tensor([[1.],[2.],[3.]]))
truth("no_grad still updates training running mean",float(mode.running_mean)>0)
nograd_mean=mode.running_mean.clone()
mode.eval()
z=mode(torch.tensor([[2.]],requires_grad=True))
z.sum().backward()
truth("eval allows affine gradients",mode.weight.grad is not None)
eval_mean=mode.running_mean.clone()
close("eval does not update buffers",nograd_mean,eval_mean)
frozen=nn.BatchNorm1d(1).requires_grad_(False)
frozen(torch.tensor([[1.],[2.],[3.]]))
truth("freezing affine still updates training buffers",float(frozen.running_mean)>0)
untracked=nn.BatchNorm1d(1,track_running_stats=False,affine=False,eps=.5).eval()
u1=untracked(torch.tensor([[1.],[2.],[3.]]))[0]
u2=untracked(torch.tensor([[1.],[2.],[30.]]))[0]
truth("untracked eval depends on companions",not torch.allclose(u1,u2))
groups["modes"]=dict(no_grad_running_mean=nograd_mean,eval_running_mean=eval_mean,
    eval_gamma_gradient=mode.weight.grad,eval_beta_gradient=mode.bias.grad,
    frozen_affine_running_mean=frozen.running_mean,
    untracked_eval_first_original=u1,untracked_eval_first_changed=u2)

# 12. Fixed evaluation statistics can be folded into the preceding affine map.
linear=nn.Linear(2,2)
fold_bn=nn.BatchNorm1d(2,eps=0)
with torch.no_grad():
    linear.weight.copy_(torch.tensor([[1.,2.],[-1.,1.]]))
    linear.bias.copy_(torch.tensor([.5,-.5]))
    fold_bn.running_mean.copy_(torch.tensor([1.,2.]))
    fold_bn.running_var.copy_(torch.tensor([4.,9.]))
    fold_bn.weight.copy_(torch.tensor([2.,-3.]))
    fold_bn.bias.copy_(torch.tensor([1.,4.]))
linear.eval();fold_bn.eval()
a=fold_bn.weight/torch.sqrt(fold_bn.running_var+fold_bn.eps)
fW=a[:,None]*linear.weight
fb=a*(linear.bias-fold_bn.running_mean)+fold_bn.bias
probe=torch.tensor([[1.,2.],[-2.,3.],[0.,0.]])
separate=fold_bn(linear(probe));folded=F.linear(probe,fW,fb)
close("folded weights",fW,[[1,2],[1,-1]])
close("folded bias",fb,[.5,6.5])
close("folded eval outputs",folded,separate)
restored=nn.BatchNorm1d(2,eps=0).eval()
restored.load_state_dict(fold_bn.state_dict())
params_only=nn.BatchNorm1d(2,eps=0).eval()
with torch.no_grad():
    params_only.weight.copy_(fold_bn.weight)
    params_only.bias.copy_(fold_bn.bias)
close("full state_dict restores evaluation output",restored(linear(probe)),separate)
truth("parameters alone leave different running buffers",not torch.allclose(params_only(linear(probe)),separate))
groups["folding_and_state"]=dict(W=linear.weight,b=linear.bias,
    running_mean=fold_bn.running_mean,running_var=fold_bn.running_var,
    gamma=fold_bn.weight,beta=fold_bn.bias,scale=a,folded_W=fW,folded_b=fb,
    input=probe,output=separate,parameters_only_output=params_only(linear(probe)),
    state_keys=list(fold_bn.state_dict().keys()),eps=0)

# 13. BN and LN on exactly the same rows.
table=torch.tensor([[1.,10.],[2.,20.],[3.,30.]])
bn_ideal=(table-table.mean(0))/torch.sqrt(table.var(0,correction=0))
ln_ideal=(table-table.mean(1,keepdim=True))/torch.sqrt(table.var(1,correction=0,keepdim=True))
ln=nn.LayerNorm(2,eps=1e-5,elementwise_affine=False)
ln_actual=ln(table)
ln_manual=(table-table.mean(1,keepdim=True))/torch.sqrt(table.var(1,correction=0,keepdim=True)+1e-5)
close("table ideal LN rows",ln_ideal,[[-1,1]]*3)
close("LayerNorm manual forward",ln_actual,ln_manual)
close("LayerNorm one feature output is beta",nn.LayerNorm(1)(torch.tensor([[3.],[10.]])),[[0],[0]])
groups["batch_vs_layer"]=dict(input=table,ideal_BN=bn_ideal,ideal_LN=ln_ideal,
    LN_positive_eps=ln_actual,eps=1e-5)

# 14. Per-token LayerNorm statistics exclude other tokens and other examples.
tokens=torch.arange(24.).reshape(2,3,4)/3
token_ln=nn.LayerNorm(4,eps=.5,elementwise_affine=False)
token_out=token_ln(tokens)
manual_token=(tokens-tokens.mean(-1,keepdim=True))/torch.sqrt(tokens.var(-1,correction=0,keepdim=True)+.5)
changed_tokens=tokens.clone();changed_tokens[1]=1000;changed_tokens[0,2]=-20
changed_out=token_ln(changed_tokens)
close("per token LayerNorm axes",token_out,manual_token)
close("other sample and padded token do not change first token LN",changed_out[0,0],token_out[0,0])
whole_ln=nn.LayerNorm((3,4),eps=.5,elementwise_affine=False)
truth("normalizing time and features depends on other tokens",
    not torch.allclose(whole_ln(tokens)[0,0],whole_ln(changed_tokens)[0,0]))
groups["token_layernorm"]=dict(shape=list(tokens.shape),input=tokens,output=token_out,
    modified_input=changed_tokens,modified_output=changed_out,
    normalize_time_and_features_original=whole_ln(tokens)[0,0],
    normalize_time_and_features_modified=whole_ln(changed_tokens)[0,0],
    normalized_shape=[4],eps=.5)

# 15. GroupNorm and InstanceNorm share particular statistic sets.
gx=torch.arange(16.).reshape(2,4,1,2)
grouped=gx.reshape(2,2,-1)
gm=grouped.mean(-1,keepdim=True);gv=grouped.var(-1,correction=0,keepdim=True)
gmanual=((grouped-gm)/torch.sqrt(gv+.5)).reshape_as(gx)
gn2=nn.GroupNorm(2,4,eps=.5,affine=False)(gx)
gn1=nn.GroupNorm(1,4,eps=.5,affine=False)(gx)
gn4=nn.GroupNorm(4,4,eps=.5,affine=False)(gx)
ln_all=nn.LayerNorm((4,1,2),eps=.5,elementwise_affine=False)(gx)
instance=nn.InstanceNorm2d(4,eps=.5,affine=False,track_running_stats=False)(gx)
close("GroupNorm manual reshape",gn2,gmanual)
close("G=1 and full spatial LayerNorm statistic equivalence",gn1,ln_all)
close("G=C and InstanceNorm statistic equivalence",gn4,instance)
close("GroupNorm affine parameter count",sum(p.numel() for p in nn.GroupNorm(1,4).parameters()),8)
close("LayerNorm spatial affine parameter count",sum(p.numel() for p in nn.LayerNorm((4,1,2)).parameters()),16)
groups["groupnorm"]=dict(shape=list(gx.shape),input=gx,groups=2,
    grouped_means=gm.squeeze(-1),grouped_variances=gv.squeeze(-1),GN2=gn2,
    GN1=gn1,GN4=gn4,GN1_affine_parameters=8,spatial_LN_affine_parameters=16,eps=.5)

# 16. Positive weight rescaling changes the effective SGD step geometrically.
sx=torch.tensor([[1.,2.],[-1.,.5],[2.,-1.],[0.,3.]])
sw=torch.tensor([.7,-.4])
st=torch.tensor([.2,-1.,1.,.3])
def weight_loss(weight,epsilon=0.):
    output=norm1(sx@weight,1.3,-.2,epsilon)
    return (output-st).square().mean()/2,output
w=sw.clone().requires_grad_();cw=(3*sw).requires_grad_()
lw,ow=weight_loss(w);lc,oc=weight_loss(cw)
grad=torch.autograd.grad(lw,w)[0];grad_c=torch.autograd.grad(lc,cw)[0]
rate=.2
_,step_from_c=weight_loss(cw.detach()-rate*grad_c)
_,step_equiv=weight_loss(sw-rate/9*grad)
_,step_same=weight_loss(sw-rate*grad)
close("positive scaling leaves ideal normalized output",ow,oc)
close("positive scaling divides weight gradient",grad_c,grad/3)
close("weight gradient is orthogonal to weights",torch.dot(sw,grad),0)
close("rescaling by three gives effective lr divided by nine",step_from_c,step_equiv)
truth("same numerical SGD rate follows different normalized trajectory",
      not torch.allclose(step_from_c,step_same))
_,positive_original=weight_loss(sw,.5);_,positive_scaled=weight_loss(3*sw,.5)
truth("positive epsilon changes exact scale invariance",
      not torch.allclose(positive_original,positive_scaled))
groups["weight_scale"]=dict(X=sx,w=sw,target=st,c=3,gamma=1.3,beta=-.2,
    loss=lw,scaled_loss=lc,gradient=grad,scaled_gradient=grad_c,
    output=ow,scaled_output=oc,learning_rate=rate,effective_learning_rate=rate/9,
    step_from_scaled=step_from_c,step_with_adjusted_lr=step_equiv,
    step_with_same_lr=step_same,eps_positive_original=positive_original,
    eps_positive_scaled=positive_scaled)

# 17. Activation placement is an observable computation choice.
ax=torch.tensor([-2.,-1.,1.,2.])
before=torch.relu(norm1(ax))
after=norm1(torch.relu(ax))
truth("ReLU and normalization do not commute",not torch.allclose(before,after))
truth("centering after ReLU can yield negative values",float(after.min())<0)
sig=torch.sigmoid(torch.tensor([0.,10.]))
groups["activation_order"]=dict(input=ax,normalize_then_relu=before,
    relu_then_normalize=after,sigmoid_inputs=[0,10],sigmoid_values=sig,
    sigmoid_derivatives=sig*(1-sig),eps_ideal=0)

# 18. Keep the original paper's speed threshold separate from its best score.
paper=[
    dict(model="Inception",steps_to_72_2_million=31.0,max_top1=72.2),
    dict(model="BN baseline",steps_to_72_2_million=13.3,max_top1=72.7),
    dict(model="BN x5",steps_to_72_2_million=2.1,max_top1=73.0),
    dict(model="BN x30",steps_to_72_2_million=2.7,max_top1=74.8),
    dict(model="BN x5 sigmoid",steps_to_72_2_million=None,max_top1=69.8)]
close("reported x5 threshold speed ratio",31/2.1,14.761904761904761)
truth("x5 threshold reached before x30",2.1<2.7)
truth("x30 final best higher than x5",74.8>73)
groups["paper_metrics"]=dict(source="https://arxiv.org/html/1502.03167v3",
    table=paper,x5_speed_ratio=31/2.1,baseline_speed_ratio=31/13.3,
    changes_in_x5_x30=["learning rate","dropout removal","L2 penalty","decay schedule","LRN removal","shuffle","augmentation"])

result=plain(dict(
    schema_version=1,
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    torch_version=torch.__version__,dtype="float64",threads=2,seed=113,
    source="BABPWOkSbLE",groups=groups,checks=checks,
    counts={"groups":len(groups),"checks":len(checks),
            "passed":sum(c["passed"] for c in checks)}))
path=OUT/"results.json"
path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"output":str(path.relative_to(ROOT)),
    "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
    "counts":result["counts"],"failed":[c for c in checks if not c["passed"]]},ensure_ascii=False))
assert all(c["passed"] for c in checks)
