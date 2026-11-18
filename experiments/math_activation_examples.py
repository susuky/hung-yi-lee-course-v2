"""Exact, executable examples for activation-functions (CPU float64, seed 211).

The tiny networks and data below are newly constructed teaching examples.
The two-layer Maxout forward values reproduce the lecture's 5,7,-1,1 -> 7,1
and 1,2,4,3 -> 2,4 using explicitly chosen weights, not recovered source weights.
"""
from pathlib import Path
import hashlib, json, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
torch.manual_seed(211)
OUT = Path("experiments/output/activation-functions")
OUT.mkdir(parents=True, exist_ok=True)
groups, checks = {}, []

def plain(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.floating, np.integer)): return x.item()
    if isinstance(x, dict): return {k: plain(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return x

def check(name, actual, expected, atol=1e-11, rtol=1e-10):
    a,b=np.asarray(plain(actual),dtype=float),np.asarray(plain(expected),dtype=float)
    passed=bool(np.allclose(a,b,atol=atol,rtol=rtol))
    checks.append(dict(name=name,passed=passed,max_abs_error=float(np.max(np.abs(a-b))) if a.size else 0))
    assert passed, (name,a,b)

def record(name, **kwargs): groups[name]=plain(kwargs)

def fd(f,x,h=1e-6):
    x=np.asarray(x,dtype=float)
    out=np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp,xm=x.copy(),x.copy();xp[idx]+=h;xm[idx]-=h
        out[idx]=(f(xp)-f(xm))/(2*h)
    return out

# 1. Elementwise values/derivatives and PyTorch's explicit convention at zero.
z=torch.tensor([-4.,-1.,0.,1.,4.],requires_grad=True)
functions={
    "sigmoid": (torch.sigmoid, lambda x: torch.sigmoid(x)*(1-torch.sigmoid(x))),
    "tanh": (torch.tanh, lambda x: 1-torch.tanh(x)**2),
    "relu": (torch.relu, lambda x: (x>0).to(x.dtype)),
    "leaky_relu_0.1": (lambda x:F.leaky_relu(x,.1),lambda x:torch.where(x>0,1.,.1)),
}
values={}
for name,(fun,deriv) in functions.items():
    y=fun(z);g=torch.autograd.grad(y.sum(),z)[0]
    check(name+"_derivative",g,deriv(z))
    values[name]={"output":y,"derivative":g}
record("activation_values",z=z,functions=values)

# 2. Center every sigmoid layer at zero; no incidental saturation is needed.
chain=[]
for depth in [1,2,5,10,20]:
    x=torch.tensor(.5,requires_grad=True)
    w=torch.ones(depth,requires_grad=True)
    h=x
    for j in range(depth): h=torch.sigmoid(w[j]*h-.5)
    gx,gw=torch.autograd.grad(h,(x,w))
    expected_w=[.5*(.25**(depth-j)) for j in range(depth)]
    check(f"sigmoid_input_depth_{depth}",gx,.25**depth,atol=1e-25)
    check(f"sigmoid_weights_depth_{depth}",gw,expected_w,atol=1e-25)
    chain.append(dict(depth=depth,output=h,input_gradient=gx,weight_gradients=gw))
record("centered_sigmoid_chain",rows=chain,weight=1.,bias=-.5,input=.5)

# 3. The weight matrices still multiply the gradient on active ReLU paths.
paths=[]
for scale in [.5,1.,2.]:
    x=torch.tensor(1.,requires_grad=True);h=x
    for _ in range(10): h=torch.relu(scale*h)
    g=torch.autograd.grad(h,x)[0]
    check(f"active_relu_scale_{scale}",g,scale**10)
    paths.append(dict(weight=scale,depth=10,output=h,input_gradient=g))
x=torch.tensor(0.,requires_grad=True);h=x
for _ in range(10): h=torch.tanh(h)
check("centered_tanh_depth10",torch.autograd.grad(h,x)[0],1.)
record("active_path_weight_products",relu=paths,tanh_at_zero_gradient=1.)

# 4. Stacking affine layers gives a single affine map.
W1=np.array([[1.,2.],[-1.,1.]])
b1=np.array([.5,-.5])
W2=np.array([[2.,-1.]])
b2=np.array([1.])
X=np.array([[1.,2.],[-1.,3.],[0.,0.]])
stack=(X@W1.T+b1)@W2.T+b2
collapsed=X@(W2@W1).T+(W2@b1+b2)
check("affine_collapse",stack,collapsed)
check("collapsed_W",W2@W1,[[3.,3.]])
check("collapsed_bias",W2@b1+b2,[2.5])
record("affine_collapse",X=X,W1=W1,b1=b1,W2=W2,b2=b2,
       combined_W=W2@W1,combined_b=W2@b1+b2,output=stack)

# 5. Changing activation regions creates a triangular piecewise affine function.
x=torch.tensor([-1.,.5,1.5,3.],requires_grad=True)
components=torch.stack([torch.relu(x),torch.relu(x-1),torch.relu(x-2)],dim=-1)
tri=components@torch.tensor([1.,-2.,1.])
g=torch.autograd.grad(tri.sum(),x)[0]
check("triangle_outputs",tri,[0.,.5,.5,0.])
check("triangle_slopes",g,[0.,1.,-1.,0.])
record("piecewise_affine_regions",x=x,components=components,output=tri,slope=g,
       breakpoints=[0.,1.,2.],at_0_1_2=[0.,1.,0.],midpoint_convex_inequality_fails=True)

# 6. One complete two-layer ReLU forward/backward with all weights shown.
x=torch.tensor([1.,-1.],requires_grad=True)
W1=torch.tensor([[1.,2.],[-1.,1.],[2.,-1.]],requires_grad=True)
b1=torch.tensor([0.,3.,-.5],requires_grad=True)
W2=torch.tensor([[1.,-2.,.5]],requires_grad=True)
b2=torch.tensor([.25],requires_grad=True)
z1=W1@x+b1;a1=torch.relu(z1);y=W2@a1+b2
loss=.5*(y-1).square().sum()
gx,gW1,gb1,gW2,gb2=torch.autograd.grad(loss,(x,W1,b1,W2,b2))
delta=(W2.T@(y-1))*(z1>0)
manual_J=W2@torch.diag((z1>0).to(torch.float64))@W1
check("relu_forward_z",z1,[-1.,1.,2.5])
check("relu_forward_y",y,[-.5])
check("relu_loss",loss,1.125)
check("relu_hidden_delta",delta,[0.,3.,-.75])
check("relu_input_gradient",gx,[-4.5,3.75])
check("relu_W1_gradient",gW1,torch.outer(delta,x))
check("relu_b1_gradient",gb1,delta)
check("relu_W2_gradient",gW2,[[-0.,-1.5,-3.75]])
check("relu_b2_gradient",gb2,[-1.5])
check("relu_output_Jacobian",manual_J,[[3.,-2.5]])
def loss_from_x(xx):
    zz=W1.detach().numpy()@xx+b1.detach().numpy()
    yy=W2.detach().numpy()@np.maximum(zz,0)+b2.detach().numpy()
    return float(.5*((yy-1)**2).sum())
fd_x=fd(loss_from_x,x.detach().numpy())
check("relu_input_finite_difference",gx,fd_x,atol=1e-8)
def loss_from_w(ww):
    zz=ww@x.detach().numpy()+b1.detach().numpy()
    yy=W2.detach().numpy()@np.maximum(zz,0)+b2.detach().numpy()
    return float(.5*((yy-1)**2).sum())
fd_W=fd(loss_from_w,W1.detach().numpy())
check("relu_weights_finite_difference",gW1,fd_W,atol=1e-8)
record("relu_full_backward",x=x,W1=W1,b1=b1,W2=W2,b2=b2,z=z1,a=a1,
       y=y,target=1.,loss=loss,delta=delta,dx=gx,dW1=gW1,db1=gb1,dW2=gW2,db2=gb2,
       output_jacobian=manual_J,finite_difference_dx=fd_x,finite_difference_dW1=fd_W)

# 7. At a kink, the implementation chooses a valid subgradient.
x0=torch.tensor(0.,requires_grad=True)
g0=torch.autograd.grad(torch.relu(x0),x0)[0]
tie={}
for name,fun in [("max_dim",lambda x:x.max(dim=0).values),
                 ("amax",lambda x:x.amax()),
                 ("maximum",lambda x:torch.maximum(x[0],x[1]))]:
    t=torch.tensor([2.,2.],requires_grad=True)
    tie[name]=torch.autograd.grad(fun(t),t)[0]
check("relu_zero_autograd",g0,0.)
check("max_dim_first_tie",tie["max_dim"],[1.,0.])
check("amax_split_tie",tie["amax"],[.5,.5])
check("maximum_split_tie",tie["maximum"],[.5,.5])
record("kink_conventions",relu_zero_gradient=g0,relu_centered_difference=.5,tie_gradients=tie,
       explanation="Centered differences at a kink average one-sided slopes; they do not select the operator's backward convention.")

# 8. On a fixed dataset a fully inactive ReLU receives zero data gradient.
xx=torch.tensor([1.,2.,3.]);target=xx.clone()
runs={}
for name,fun in [("relu",torch.relu),("leaky_relu_0.1",lambda z:F.leaky_relu(z,.1))]:
    w=nn.Parameter(torch.tensor(-1.));b=nn.Parameter(torch.tensor(-.1))
    opt=torch.optim.SGD([w,b],lr=.1)
    hist=[];first=None
    for step in range(201):
        pred=fun(w*xx+b);L=.5*(pred-target).square().mean()
        if step%10==0 or step==1:
            hist.append(dict(step=step,w=float(w.detach()),b=float(b.detach()),loss=float(L.detach()),prediction=plain(pred)))
        if step==200:break
        opt.zero_grad();L.backward()
        if step==0:first=dict(dw=float(w.grad),db=float(b.grad))
        opt.step()
    runs[name]=dict(first_gradient=first,history=hist,final_w=w,final_b=b,final_loss=L)
check("inactive_relu_w",runs["relu"]["final_w"],-1.)
check("inactive_relu_b",runs["relu"]["final_b"],-.1)
check("inactive_relu_gradient",[runs["relu"]["first_gradient"]["dw"],runs["relu"]["first_gradient"]["db"]],[0.,0.])
check("leaky_first_gradient",[runs["leaky_relu_0.1"]["first_gradient"]["dw"],runs["leaky_relu_0.1"]["first_gradient"]["db"]],[-.5153333333333333,-.221])
assert float(runs["leaky_relu_0.1"]["final_loss"].detach()) < .001
checks.append(dict(name="leaky_small_training_recovers",passed=True,max_abs_error=0.))
record("inactive_unit_training",x=xx,target=target,initial_w=-1.,initial_b=-.1,steps=200,lr=.1,
       optimizer="SGD, no momentum or decay",runs=runs)

# 9. PReLU's negative slope is a parameter with its own accumulated gradient.
xx=torch.tensor([-2.,-1.,1.,3.],requires_grad=True)
alpha=torch.tensor([.2],requires_grad=True)
up=torch.tensor([1.,3.,-2.,4.])
yy=F.prelu(xx,alpha)
dx,da=torch.autograd.grad((yy*up).sum(),(xx,alpha))
check("prelu_dx",dx,[.2,.6,-2.,4.])
check("prelu_dalpha",da,[-5.])
check("prelu_updated_alpha",alpha-.05*da,[.45])
xc=torch.tensor([[-2.,1.],[-1.,-3.]],requires_grad=True)
ac=torch.tensor([.1,.2],requires_grad=True)
gc=torch.tensor([[1.,2.],[3.,4.]])
dxc,dac=torch.autograd.grad((F.prelu(xc,ac)*gc).sum(),(xc,ac))
check("prelu_per_channel_dalpha",dac,[-5.,-12.])
check("prelu_per_channel_dx",dxc,[[.1,2.],[.3,.8]])
record("prelu_learned_slope",x=xx,alpha=alpha,upstream=up,output=yy,dx=dx,dalpha=da,
       lr=.05,next_alpha=alpha-.05*da,channel_x=xc,channel_alpha=ac,channel_upstream=gc,
       channel_dx=dxc,channel_dalpha=dac)

# 10. A max of three affine functions; not every pairwise intersection is a kink.
slopes=torch.tensor([-2.,1.,3.],requires_grad=True)
biases=torch.tensor([-1.,0.,-2.],requires_grad=True)
xx=torch.tensor([-1.,0.,.5,2.],requires_grad=True)
branches=xx[:,None]*slopes+biases
yy,win=branches.max(dim=1)
dy=torch.autograd.grad(yy.sum(),xx,retain_graph=True)[0]
check("maxout_envelope",yy,[1.,0.,.5,4.])
check("maxout_winners",win,[0,1,1,2])
check("maxout_slopes",dy,[-2.,1.,1.,3.])
hidden_x=(biases.detach()[2]-biases.detach()[0])/(slopes.detach()[0]-slopes.detach()[2])
hidden_values=hidden_x*slopes.detach()+biases.detach()
check("hidden_pair_intersection_x",hidden_x,.2)
check("hidden_pair_intersection_equal",hidden_values[[0,2]],[-1.4,-1.4])
check("hidden_pair_below_middle",hidden_values[1]-hidden_values[0],1.6)
grid=torch.linspace(-3.,3.,101)
fg=(grid[:,None]*slopes.detach()+biases.detach()).max(dim=1).values
mid=((grid[:-1]+grid[1:])/2)[:,None]
fm=(mid*slopes.detach()+biases.detach()).max(dim=1).values
assert bool((fm <= (fg[:-1]+fg[1:])/2+1e-12).all())
checks.append(dict(name="single_maxout_convexity_midpoints",passed=True,max_abs_error=0.))
record("maxout_envelope",x=xx,slopes=slopes,biases=biases,branch_values=branches,
       output=yy,winner=win,derivative=dy,actual_kinks=[-1/3,1.],
       hidden_intersection=hidden_x,hidden_intersection_values=hidden_values)

# 11. Winner-only gradient, a complete SGD step, and independent finite differences.
target=torch.tensor([0.,1.,1.,3.])
L=.5*(yy-target).square().mean()
dW,db=torch.autograd.grad(L,(slopes,biases))
check("maxout_loss",L,.40625)
check("maxout_dW",dW,[-.25,-.0625,.5])
check("maxout_db",db,[.25,-.375,.25])
newW=slopes.detach()-.2*dW;newb=biases.detach()-.2*db
newy=(xx.detach()[:,None]*newW+newb).max(dim=1).values
newL=.5*(newy-target).square().mean()
p0=np.concatenate([plain(slopes),plain(biases)])
def maxout_loss(p):
    yp=np.max(np.outer(plain(xx),p[:3])+p[3:],axis=1)
    return float(.5*np.mean((yp-plain(target))**2))
fdp=fd(maxout_loss,p0)
check("maxout_fd",torch.cat([dW,db]),fdp,atol=1e-8)
check("maxout_next_output",newy,[.9,.075,.58125,3.75])
assert float(newL)<float(L.detach())
checks.append(dict(name="maxout_one_step_improves",passed=True,max_abs_error=0.))
record("maxout_sgd",target=target,loss=L,dW=dW,db=db,fd=fdp,lr=.2,
       next_W=newW,next_b=newb,next_output=newy,next_loss=newL)

# 12. Lecture forward numbers, using one fully specified compatible network.
xx=torch.tensor([1.,2.],requires_grad=True)
A=torch.tensor([[1.,2.],[3.,2.],[-1.,0.],[1.,0.]],requires_grad=True)
B=torch.tensor([[0.,1.],[0.,2.],[.5,.5],[.5,-.5]],requires_grad=True)
za=A@xx;ha,wa=za.reshape(2,2).max(dim=1)
zb=B@ha;out,wb=zb.reshape(2,2).max(dim=1)
gx,gA,gB=torch.autograd.grad(out.sum(),(xx,A,B))
check("source_first_affine_values",za,[5.,7.,-1.,1.])
check("source_first_maxout",ha,[7.,1.])
check("source_second_affine_values",zb,[1.,2.,4.,3.])
check("source_second_maxout",out,[2.,4.])
check("source_constructed_dx",gx,[4.,1.])
check("source_constructed_dA",gA,[[0.,0.],[.5,1.],[0.,0.],[2.5,5.]])
check("source_constructed_dB",gB,[[0.,0.],[7.,1.],[7.,1.],[0.,0.]])
record("lecture_two_layer_maxout",x=xx,A=A,B=B,first_z=za,first_h=ha,first_winners=wa,
       second_z=zb,output=out,second_winners=wb,objective="sum of the two outputs",
       dx=gx,dA=gA,dB=gB,weights_provenance="new explicit weights reproducing the lecture's forward values")

# 13. A branch that loses on every training input receives no data gradient.
xx=torch.tensor([-1.,0.,1.])
w=torch.tensor([1.,1.],requires_grad=True);b=torch.tensor([0.,-100.],requires_grad=True)
branches=xx[:,None]*w+b
pred,idx=branches.max(dim=1)
loss=.5*(pred-2).square().mean()
gw,gb=torch.autograd.grad(loss,(w,b))
check("inactive_maxout_branch_grad",[gw[1],gb[1]],[0.,0.])
check("inactive_maxout_winner",idx,[0,0,0])
record("inactive_maxout_branch",x=xx,w=w,b=b,winners=idx,prediction=pred,dW=gw,db=gb,
       all_data_seen=True)

# 14. Output width stays m; k affine candidates cost k times the first-layer parameters.
d,m,k=3,2,3
layer=nn.Linear(d,m*k)
X=torch.arange(12,dtype=torch.float64).reshape(4,3)/10
z=layer(X).reshape(4,m,k)
h=z.max(dim=-1).values
params=sum(p.numel() for p in layer.parameters())
check("maxout_parameter_count",params,k*m*(d+1))
check("maxout_output_shape",list(h.shape),[4,2])
relu_params=sum(p.numel() for p in nn.Linear(d,m).parameters())
check("same_output_relu_parameters",relu_params,m*(d+1))
# A negative output weight can turn the convex |x| into the concave -|x|.
nonconvex=-torch.tensor([[-1.,1.],[0.,0.],[1.,-1.]]).max(dim=1).values
check("maxout_network_nonconvex_values",nonconvex,[-1.,0.,-1.])
record("maxout_shape_and_composition",input_shape=list(X.shape),candidate_shape=list(z.shape),
       output_shape=list(h.shape),d=d,m=m,k=k,maxout_parameters=params,relu_parameters=relu_params,
       negative_absolute_value_at_minus1_0_1=nonconvex)

# 15. He initialization targets a second moment under a symmetric preactivation model.
fan_in=4;alpha=.1;var_z=2.
relu_second=var_z/2
relu_mean=math.sqrt(var_z)/math.sqrt(2*math.pi)
relu_variance=relu_second-relu_mean**2
gain_relu=nn.init.calculate_gain("relu")
gain_leaky=nn.init.calculate_gain("leaky_relu",alpha)
check("relu_gain",gain_relu,math.sqrt(2.))
check("leaky_gain",gain_leaky,math.sqrt(2/(1+alpha**2)))
check("relu_normal_second_moment",relu_second,1.)
check("relu_normal_variance",relu_variance,1-1/math.pi)
# Antithetic samples verify the (1+a^2)/2 second-moment factor exactly.
pairs=torch.tensor([-3.,-2.,-1.,1.,2.,3.])
ratio=F.leaky_relu(pairs,alpha).square().mean()/pairs.square().mean()
check("leaky_symmetric_second_moment_factor",ratio,(1+alpha**2)/2)
record("initialization_second_moments",fan_in=fan_in,preactivation_variance=var_z,
       relu_mean=relu_mean,relu_second_moment=relu_second,relu_variance=relu_variance,
       relu_weight_std=gain_relu/math.sqrt(fan_in),leaky_slope=alpha,
       leaky_weight_std=gain_leaky/math.sqrt(fan_in),leaky_second_moment_factor=ratio,
       assumptions="Independent zero-mean weights; symmetric preactivation; Gaussian for the displayed mean and variance.")

# 16. Sigmoid plus binary cross-entropy has logit gradient sigmoid(z)-target.
z=torch.tensor([-10.,0.,10.],requires_grad=True)
t=torch.tensor([1.,1.,0.])
bce=F.binary_cross_entropy_with_logits(z,t,reduction="none")
grad=torch.autograd.grad(bce.sum(),z,retain_graph=True)[0]
manual=torch.clamp(z,min=0)-z*t+torch.log1p(torch.exp(-z.abs()))
check("stable_bce",bce,manual)
check("bce_logit_gradient",grad,torch.sigmoid(z)-t)
mse=.5*(torch.sigmoid(z)-t).square()
msegrad=torch.autograd.grad(mse.sum(),z)[0]
check("sigmoid_mse_gradient",msegrad,(torch.sigmoid(z)-t)*torch.sigmoid(z)*(1-torch.sigmoid(z)))
record("output_sigmoid_and_loss",logits=z,targets=t,bce=bce,bce_logit_gradient=grad,
       half_squared_probability_error=mse,mse_logit_gradient=msegrad)

result=dict(schema_version=1,script=Path(__file__).as_posix(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            torch_version=torch.__version__,dtype="float64",device="cpu",threads=2,seed=211,
            group_count=len(groups),check_count=len(checks),passed=all(x["passed"] for x in checks),
            groups=groups,checks=checks)
path=OUT/"results.json"
path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"result_path":path.as_posix(),"groups":len(groups),"checks":len(checks),
                  "passed":result["passed"],"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                  "dead_relu_final":groups["inactive_unit_training"]["runs"]["relu"]["final_loss"],
                  "leaky_final":groups["inactive_unit_training"]["runs"]["leaky_relu_0.1"]["final_loss"]},ensure_ascii=False))
