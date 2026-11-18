"""Regularization/dropout mechanisms: exact enumerations and real PyTorch updates.

All datasets and numerical examples are constructed for this handout.
Loss reductions, masks, optimizer state and parameter groups are explicit.
"""
from pathlib import Path
import hashlib, itertools, json, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
torch.manual_seed(223)
OUT=Path("experiments/output/regularization-dropout")
OUT.mkdir(parents=True,exist_ok=True)
groups,checks={},[]

def plain(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,(np.floating,np.integer)):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x

def scalar(x):return float(x.detach()) if isinstance(x,torch.Tensor) else float(x)
def record(name,**x):groups[name]=plain(x)
def check(name,actual,expected,atol=1e-11,rtol=1e-10):
    a,b=np.asarray(plain(actual),float),np.asarray(plain(expected),float)
    ok=bool(np.allclose(a,b,atol=atol,rtol=rtol))
    checks.append(dict(name=name,passed=ok,max_abs_error=float(np.max(np.abs(a-b))) if a.size else 0))
    assert ok,(name,a,b)

def fd(f,x,h=1e-6):
    x=np.asarray(x,float);out=np.zeros_like(x)
    for i in np.ndindex(x.shape):
        a,b=x.copy(),x.copy();a[i]+=h;b[i]-=h;out[i]=(f(a)-f(b))/(2*h)
    return out

# 1. L2 objective, stationarity and data fit versus total objective.
X=np.array([[1.,0.],[0.,2.]]);y=np.array([2.,4.]);n=len(y);lam=.5
H=X.T@X/n;rhs=X.T@y/n
ols=np.linalg.solve(H,rhs);ridge=np.linalg.solve(H+lam*np.eye(2),rhs)
data_loss=.5*np.mean((X@ridge-y)**2)
penalty=.5*lam*(ridge@ridge)
check("ridge_solution",ridge,[1.,1.6])
check("ridge_stationarity",H@ridge-rhs+lam*ridge,[0.,0.])
check("ridge_data_loss",data_loss,.41)
check("ridge_penalty",penalty,.89)
check("ridge_objective",data_loss+penalty,1.3)
record("ridge_objective",X=X,y=y,definition="||Xw-y||^2/(2n) + lambda*||w||^2/2",
       lambda_=lam,H=H,rhs=rhs,ols=ols,ridge=ridge,prediction=X@ridge,
       data_loss=data_loss,penalty=penalty,total=data_loss+penalty)

# 2. A feature change of units changes an unweighted L2 preference.
scales=np.array([1.,10.]);Xs=X*scales
rs=np.linalg.solve(Xs.T@Xs/n+lam*np.eye(2),Xs.T@y/n)
check("rescaled_same_prediction",Xs@(ols/scales),X@ols)
check("rescaled_ridge_effective",rs*scales,[1.,400/200.5])
check("equal_function_squared_norm_before",ols@ols,8.)
check("equal_function_squared_norm_after",(ols/scales)@(ols/scales),4.04)
record("feature_units_and_l2",feature_scales=scales,same_function_original_weights=ols,
       same_function_scaled_weights=ols/scales,squared_norms=[ols@ols,(ols/scales)@(ols/scales)],
       ridge_in_scaled_coordinates=rs,ridge_effective_original_coordinates=rs*scales,
       ridge_prediction=Xs@rs)

# 3. L1 proximal update yields exact zeros; a fixed sign step can cross zero repeatedly.
target=np.array([3.,.2,-2.]);lam=.5
soft=np.sign(target)*np.maximum(np.abs(target)-lam,0.)
ridge_identity=target/(1+lam)
check("l1_identity_solution",soft,[2.5,0.,-1.5])
check("l2_identity_solution",ridge_identity,[2.,2/15,-4/3])
sign_path=[.03];prox_path=[.03]
for _ in range(6):
    v=sign_path[-1];sign_path.append(v-.1*.5*np.sign(v))
    v=prox_path[-1];prox_path.append(float(np.sign(v)*max(abs(v)-.1*.5,0)))
check("sign_oscillation",sign_path,[.03,-.02,.03,-.02,.03,-.02,.03])
check("prox_zeros",prox_path,[.03,0.,0.,0.,0.,0.,0.])
# Subgradient optimality for the zero coordinate: target .2 lies in [-lambda,lambda].
check("l1_nonzero_stationarity",soft[[0,2]]-target[[0,2]]+lam*np.sign(soft[[0,2]]),[0.,0.])
record("l1_and_soft_threshold",identity_loss="||w-target||^2/2",
       target=target,lambda_=lam,l1_optimum=soft,l2_optimum=ridge_identity,
       sign_only_penalty_path=sign_path,prox_only_penalty_path=prox_path,step_threshold=.05)

# 4. With ordinary SGD, coupled L2 equals a per-step factor (1-lr*lambda).
w1=np.array([2.,-3.]);w2=w1.copy();lam=.5
history=[]
for lr,g in zip([.1,.05,.2],[np.array([1.,-2.]),np.array([-.5,.5]),np.array([0.,1.])]):
    old=w1.copy()
    w1=w1-lr*(g+lam*w1);w2=(1-lr*lam)*w2-lr*g
    check(f"plain_sgd_equivalence_{len(history)}",w1,w2)
    history.append(dict(lr=lr,data_gradient=g,old_w=old,new_w=w1.copy()))
check("original_scalar_no_data",2*(1-.1*.5),1.9)
check("original_scalar_balance",2*(1-.1*.5)-.1*(-1),2.)
record("plain_sgd_l2_decay",lambda_=lam,history=history)

# 5. Momentum stores the penalty gradient in coupled SGD.
coupled=2.;decoupled=2.;vc=0.;vd=0.;history=[]
for step in range(1,3):
    vc=.9*vc+1.+.5*coupled
    vd=.9*vd+1.
    coupled=coupled-.1*vc
    decoupled=.95*decoupled-.1*vd
    history.append(dict(step=step,coupled_buffer=vc,data_buffer=vd,coupled_w=coupled,decoupled_w=decoupled))
check("momentum_first_step",[history[0]["coupled_w"],history[0]["decoupled_w"]],[1.8,1.8])
check("momentum_second_step",[coupled,decoupled],[1.43,1.52])
p=nn.Parameter(torch.tensor(2.))
opt=torch.optim.SGD([p],lr=.1,momentum=.9,weight_decay=.5)
torch_hist=[]
for _ in range(2):
    p.grad=torch.tensor(1.);opt.step();torch_hist.append(scalar(p))
check("torch_sgd_coupled_momentum",torch_hist,[1.8,1.43])
record("momentum_and_decay",initial_w=2.,data_gradients=[1.,1.],lr=.1,lambda_=.5,beta=.9,
       initial_buffers=0.,history=history,torch_coupled=torch_hist)

# 6. A fixed diagonal preconditioner scales an L2 penalty coordinate by coordinate.
w=np.array([2.,2.]);D=np.diag([1.,.1]);lr=.1;lam=.5
coupled=w-lr*D@(lam*w)
decoupled=(1-lr*lam)*w
check("preconditioned_l2",coupled,[1.9,1.99])
check("uniform_decay",decoupled,[1.9,1.9])
record("preconditioner",w=w,data_gradient=[0.,0.],D=D,lr=lr,lambda_=lam,
       coupled_l2=coupled,decoupled_decay=decoupled)

# 7. The first Adam step already exposes the difference, with explicit zero gradients.
zero_case={}
for name,cls in [("Adam_L2",torch.optim.Adam),("AdamW",torch.optim.AdamW)]:
    p=nn.Parameter(torch.tensor([1.,10.]))
    opt=cls([p],lr=.1,betas=(.9,.99),eps=1e-8,weight_decay=.1)
    p.grad=torch.zeros_like(p);opt.step()
    state=opt.state[p]
    zero_case[name]=dict(w=p,first_moment=state["exp_avg"],second_moment=state["exp_avg_sq"])
check("adam_l2_zero_data",zero_case["Adam_L2"]["w"],[1-.1*.1/(.1+1e-8),10-.1*1/(1+1e-8)])
check("adamw_zero_data",zero_case["AdamW"]["w"],[.99,9.9])
check("adamw_clean_moments",zero_case["AdamW"]["first_moment"],[0.,0.])
check("adam_l2_moments",zero_case["Adam_L2"]["first_moment"],[.01,.1])
record("adam_first_step",initial_w=[1.,10.],data_gradient=[0.,0.],lr=.1,
       betas=[.9,.99],eps=1e-8,lambda_=.1,runs=zero_case)

# 8. Compare three complete steps and their optimizer states with a NumPy derivation.
gs=[np.array([.2,-.4]),np.array([-.1,.3]),np.array([0.,0.])]
lrs=[.1,.05,.1];beta1,beta2=.9,.99;eps=1e-8;lam=.1
multi={}
for name,cls,decay in [("Adam_L2",torch.optim.Adam,False),("AdamW",torch.optim.AdamW,True)]:
    w=np.array([1.,2.]);m=np.zeros(2);v=np.zeros(2)
    p=nn.Parameter(torch.tensor(w.copy()))
    opt=cls([p],lr=lrs[0],betas=(beta1,beta2),eps=eps,weight_decay=lam)
    rows=[]
    for t,(g,lr) in enumerate(zip(gs,lrs),1):
        old=w.copy();gt=g if decay else g+lam*w
        m=beta1*m+(1-beta1)*gt;v=beta2*v+(1-beta2)*gt*gt
        mh=m/(1-beta1**t);vh=v/(1-beta2**t)
        w=(1-lr*lam)*w-lr*mh/(np.sqrt(vh)+eps) if decay else w-lr*mh/(np.sqrt(vh)+eps)
        opt.param_groups[0]["lr"]=lr;p.grad=torch.tensor(g);opt.step()
        check(f"{name}_step_{t}",p,w)
        check(f"{name}_m_{t}",opt.state[p]["exp_avg"],m)
        check(f"{name}_v_{t}",opt.state[p]["exp_avg_sq"],v)
        rows.append(dict(step=t,lr=lr,old_w=old,data_gradient=g,effective_gradient=gt,
                         m=m.copy(),v=v.copy(),mhat=mh,vhat=vh,w=w.copy()))
    multi[name]=rows
# Manually adding lambda*w to the loss gradient matches Adam(weight_decay=lambda).
p=nn.Parameter(torch.tensor([1.,2.]))
opt=torch.optim.Adam([p],lr=.1,betas=(beta1,beta2),eps=eps,weight_decay=0.)
for i,(g,lr) in enumerate(zip(gs,lrs)):
    opt.param_groups[0]["lr"]=lr
    p.grad=torch.tensor(g)+lam*p.detach();opt.step()
    check(f"explicit_L2_matches_weight_decay_{i}",p,multi["Adam_L2"][i]["w"])
record("adam_three_steps",initial_w=[1.,2.],lambda_=lam,betas=[beta1,beta2],eps=eps,runs=multi)

# 9. Decay is tied to optimizer.step calls, and None differs from a zero gradient.
p_none=nn.Parameter(torch.tensor([1.,10.]))
o_none=torch.optim.AdamW([p_none],lr=.1,weight_decay=.1)
o_none.step()
p_zero=nn.Parameter(torch.tensor([1.,10.]))
o_zero=torch.optim.AdamW([p_zero],lr=.1,weight_decay=.1)
p_zero.grad=torch.zeros_like(p_zero);o_zero.step()
check("none_grad_skips_decay",p_none,[1.,10.])
check("zero_grad_applies_decay",p_zero,[.99,9.9])
schedule=[.1,.1,.01];lam=.1;w0=10.
factors=[1-lr*lam for lr in schedule]
path=[w0]
for factor in factors:path.append(path[-1]*factor)
check("two_decay_steps",path[2],9.801)
check("scheduled_decay_product",path[-1],w0*np.prod(factors))
record("decay_clock_and_none",none_gradient_result=p_none,zero_gradient_result=p_zero,
       initial_w=w0,lrs=schedule,lambda_=lam,decay_factors=factors,path=path,
       one_step_for_same_data=9.9,two_steps_for_same_data=9.801)

# 10. Parameter groups make the exclusion of bias explicit.
linear=nn.Linear(2,1)
with torch.no_grad():linear.weight.copy_(torch.tensor([[1.,2.]]));linear.bias.fill_(3.)
opt=torch.optim.AdamW([{"params":[linear.weight],"weight_decay":.5},
                      {"params":[linear.bias],"weight_decay":0.}],lr=.1)
linear.weight.grad=torch.zeros_like(linear.weight);linear.bias.grad=torch.zeros_like(linear.bias)
opt.step()
check("weight_group_decay",linear.weight,[[.95,1.9]])
check("bias_group_excluded",linear.bias,[3.])
record("parameter_groups",initial_weight=[[1.,2.]],initial_bias=[3.],lr=.1,
       weight_decay=.5,bias_decay=0.,new_weight=linear.weight,new_bias=linear.bias)

# 11. A homogeneous ReLU network can represent the same function with unequal L2 penalties.
xx=np.array([-2.,0.,1.,3.])
f1=4*np.maximum(xx,0);f2=2*np.maximum(2*xx,0)
check("relu_rescaling_same_function",f1,f2)
check("relu_rescaling_squared_norms",[1**2+4**2,2**2+2**2],[17.,8.])
record("parameterization_preference",x=xx,weights_a=[1.,4.],weights_b=[2.,2.],
       output=f1,squared_norms=[17.,8.])

# 12. Inverted dropout's first two moments and local backward factor.
pdrop=.25;q=1-pdrop;a=4.
values=np.array([0.,a/q]);probs=np.array([pdrop,q])
mean=probs@values;variance=probs@((values-mean)**2)
check("inverted_dropout_mean",mean,a)
check("inverted_dropout_variance",variance,a*a*pdrop/q)
upstream=2.;grad_values=np.array([0.,upstream/q])
check("fixed_upstream_mean_gradient",probs@grad_values,upstream)
record("single_dropout",drop_probability=pdrop,keep_probability=q,activation=a,
       train_values=values,probabilities=probs,mean=mean,variance=variance,
       eval_output=a,fixed_upstream=upstream,train_gradient_values=grad_values,
       expected_gradient=probs@grad_values)

# 13. Enumerate all four masks and retain the unmasked bias.
masks=np.array(list(itertools.product([0.,1.],repeat=2)))
contrib=np.array([2.,-1.]);q=.5;bias=3.
traditional=masks@contrib;inverted=traditional/q
check("four_mask_pre_activations",inverted,[0.,-2.,4.,2.])
check("traditional_mean",traditional.mean(),.5)
check("inverted_mean",inverted.mean(),1.)
check("bias_not_scaled",(inverted+bias).mean(),4.)
record("four_mask_linear",masks=masks,contributions=contrib,keep_probability=q,
       traditional_outputs=traditional,traditional_mean=traditional.mean(),
       inverted_outputs=inverted,inverted_mean=inverted.mean(),
       unmasked_bias=bias,with_bias=inverted+bias,eval_with_bias=4.)

# 14. Arithmetic mean after ReLU and after sigmoid; normalized geometric mean for softmax.
relu=np.maximum(inverted,0)
sigmoid=1/(1+np.exp(-inverted))
two_class=np.column_stack([sigmoid,1-sigmoid])
geometric=np.exp(np.log(two_class).mean(axis=0));geometric/=geometric.sum()
eval_probs=np.array([1/(1+np.exp(-inverted.mean())),1/(1+np.exp(inverted.mean()))])
check("relu_average",relu.mean(),1.5)
check("relu_of_average",max(inverted.mean(),0),1.)
check("geometric_softmax_exact",geometric,eval_probs)
record("nonlinear_averages",mask_logits=inverted,relu_outputs=relu,
       arithmetic_relu_mean=relu.mean(),relu_of_mean=max(inverted.mean(),0),
       mask_class_probabilities=two_class,arithmetic_probability_mean=two_class.mean(axis=0),
       normalized_geometric_mean=geometric,softmax_mean_logits=eval_probs)

# 15. Sharing masks changes covariance and hence the noise of a batch mean.
q=.75;a=4.
indep_masks=np.array(list(itertools.product([0.,1.],repeat=2)))
pr=np.array([q**int(m.sum())*(1-q)**int(2-m.sum()) for m in indep_masks])
batchmeans=(a*indep_masks/q).mean(axis=1)
mean=pr@batchmeans;indepvar=pr@((batchmeans-mean)**2)
sharedvalues=np.array([0.,a/q]);sharedpr=np.array([1-q,q])
sharedvar=sharedpr@((sharedvalues-a)**2)
check("independent_batch_mean_variance",indepvar,8/3)
check("shared_batch_mean_variance",sharedvar,16/3)
# Sharing across features also creates cross terms.
c=np.array([2.,-1.]);q2=.5
indepvar_features=(c@c)*(1-q2)/q2
sharedvar_features=c.sum()**2*(1-q2)/q2
check("independent_feature_noise_variance",indepvar_features,5.)
check("shared_feature_noise_variance",sharedvar_features,1.)
record("mask_sharing",identical_batch_activations=[a,a],keep_probability=q,
       independent_masks=indep_masks,probabilities=pr,batch_mean_values=batchmeans,
       independent_batch_mean_variance=indepvar,shared_batch_mean_variance=sharedvar,
       feature_contributions=c,feature_keep_probability=q2,
       independent_feature_variance=indepvar_features,shared_feature_variance=sharedvar_features)

# 16. Exact 16-mask expected half-MSE equals a data-dependent diagonal L2 penalty.
X=torch.tensor([[1.,2.],[2.,-1.]])
y=torch.tensor([1.,1.]);w=torch.tensor([1.,-.5],requires_grad=True)
q=.75;pdrop=1-q;n=2
mask4=torch.tensor(list(itertools.product([0.,1.],repeat=4))).reshape(16,2,2)
ones=mask4.sum(dim=(1,2));pr=(q**ones)*((1-q)**(4-ones))
pred=(mask4*X[None]/q)@w
losses=.5*(pred-y[None]).square().mean(dim=1)
expected=(pr*losses).sum()
clean=.5*(X@w-y).square().mean()
penalty=pdrop/(2*q*n)*(X.square()*w.square()).sum()
explicit=clean+penalty
ge=torch.autograd.grad(expected,w,retain_graph=True)[0]
ga=torch.autograd.grad(explicit,w)[0]
check("dropout_enum_probability_sum",pr.sum(),1.)
check("dropout_exact_expected_loss",expected,4/3)
check("dropout_clean_half_mse",clean,.8125)
check("dropout_adaptive_penalty",penalty,25/48)
check("dropout_loss_identity",expected,explicit)
check("dropout_gradient_identity",ge,ga)
check("dropout_expected_gradient",ge,[11/6,-13/6])
def marginalized_loss(v):
    Xn=X.numpy();yn=y.numpy()
    return .5*np.mean((Xn@v-yn)**2)+(1-q)/(2*q*n)*np.sum(Xn**2*v**2)
fdg=fd(marginalized_loss,plain(w))
check("dropout_gradient_fd",ge,fdg,atol=1e-8)
H=X.T@X/n;diag=torch.diag(torch.diag(H));rhs=X.T@y/n
clean_opt=torch.linalg.solve(H,rhs)
drop_opt=torch.linalg.solve(H+(1-q)/q*diag,rhs)
check("dropout_clean_optimum",clean_opt,[.6,.2])
check("dropout_marginal_optimum",drop_opt,[.45,.15])
scale=torch.tensor([1.,10.])
same_scaled_penalty=pdrop/(2*q*n)*((X*scale).square()*(w.detach()/scale).square()).sum()
check("dropout_penalty_units_invariant",same_scaled_penalty,penalty)
record("dropout_marginalized_regression",X=X,y=y,w=w,q=q,pdrop=pdrop,
       loss_definition="mean squared error divided by 2",masks=mask4,probabilities=pr,
       mask_losses=losses,clean_loss=clean,penalty=penalty,expected_loss=expected,
       expected_gradient=ge,finite_difference_gradient=fdg,clean_optimum=clean_opt,
       dropout_optimum=drop_opt,scaled_feature_penalty=same_scaled_penalty)

# 17. Train the exact expected dropout objective; no Monte Carlo convergence tolerance.
train_w=nn.Parameter(torch.zeros(2))
opt=torch.optim.SGD([train_w],lr=.1)
history=[]
for step in range(101):
    predictions=(mask4*X[None]/q)@train_w
    L=(pr*(.5*(predictions-y[None]).square().mean(dim=1))).sum()
    if step in [0,1,2,5,10,20,50,100]:history.append(dict(step=step,w=plain(train_w),loss=scalar(L)))
    if step==100:break
    opt.zero_grad();L.backward();opt.step()
check("exact_expected_dropout_training",train_w,drop_opt,atol=1e-11)
record("marginalized_training",steps=100,lr=.1,initial_w=[0.,0.],history=history,
       final_w=train_w,closed_form=drop_opt,objective="all 16 masks with their exact Bernoulli probabilities")

# 18. Real nn.Dropout and nn.Dropout2d: shape, backward, train/eval and no_grad.
torch.manual_seed(223)
inp=torch.arange(1.,25.).reshape(2,3,2,2).requires_grad_()
drop=nn.Dropout(.5)
train_out=drop(inp);ratio=train_out/inp
dx=torch.autograd.grad(train_out.sum(),inp)[0]
check("dropout_masked_backward",dx,ratio)
check("dropout_values_are_zero_or_two",((ratio==0)|(ratio==2)).all(),True)
drop.eval();eval_out=drop(inp)
check("dropout_eval_identity",eval_out,inp)
drop.train()
with torch.no_grad():no_grad_out=drop(inp)
assert not torch.equal(no_grad_out,inp)
checks.append(dict(name="no_grad_keeps_training_dropout",passed=True,max_abs_error=0.))
torch.manual_seed(223)
drop2=nn.Dropout2d(.5)
channel_out=drop2(inp.detach())
channel_ratio=channel_out/inp.detach()
expanded=channel_ratio[:,:,0,0][:,:,None,None].expand_as(channel_ratio)
check("dropout2d_spatial_shared_mask",channel_ratio,expanded)
all_drop=nn.Dropout(1.)
check("dropout_p1_zero",all_drop(inp),torch.zeros_like(inp))
record("torch_dropout_modes",input_shape=list(inp.shape),input=inp,element_mask_times_two=ratio,
       train_output=train_out,backward_gradient=dx,eval_output=eval_out,no_grad_train_output=no_grad_out,
       channel_mask_times_two=channel_ratio[:,:,0,0],channel_output=channel_out,
       channel_mask_shape=[2,3,1,1],p1_behavior="all zeros")

# 19. Early stopping acts differently in eigendirections with different curvature.
curv=np.array([1.,4.]);target=np.array([2.,2.]);eta=.1;steps=2
shrink=1-(1-eta*curv)**steps
early=shrink*target
effective_lam=curv*(1-shrink)/shrink
check("early_shrink",shrink,[.19,.64])
check("early_parameters",early,[.38,1.28])
check("early_directional_lambdas",effective_lam,[81/19,2.25])
iter_w=np.zeros(2)
for _ in range(steps):iter_w-=eta*curv*(iter_w-target)
check("early_direct_updates",iter_w,early)
record("early_stopping_spectrum",curvature=curv,target=target,initial_w=[0.,0.],lr=eta,steps=steps,
       shrink=shrink,early_w=early,ridge_lambda_matching_each_direction=effective_lam,
       loss="sum_i curvature_i*(w_i-target_i)^2/2")

# 20. A dropout mask is reused by backward; independently re-sampling breaks the derivative.
x=torch.tensor([2.,3.],requires_grad=True);mask=torch.tensor([1.,0.]);q=.5
out=mask*x/q;loss=.5*(out.sum()-1).square()
actual=torch.autograd.grad(loss,x)[0]
manual=(out.sum()-1)*mask/q
wrong=(out.sum()-1)*torch.tensor([0.,1.])/q
check("same_mask_backward",actual,[6.,0.])
check("same_mask_chain_rule",actual,manual)
record("same_mask_forward_backward",x=x,mask=mask,q=q,output=out,target=1.,
       loss=loss,correct_gradient=actual,resampled_mask_wrong_gradient=wrong)

result=dict(schema_version=1,script=Path(__file__).as_posix(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            torch_version=torch.__version__,dtype="float64",device="cpu",threads=2,seed=223,
            group_count=len(groups),check_count=len(checks),passed=all(c["passed"] for c in checks),
            groups=groups,checks=checks)
path=OUT/"results.json"
path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(dict(result_path=path.as_posix(),groups=len(groups),checks=len(checks),
                     passed=result["passed"],sha256=hashlib.sha256(path.read_bytes()).hexdigest()),ensure_ascii=False))
