"""BatchNorm 2017 follow-along experiments.
Run: python batchnorm_2017_mechanics.py --output output/batchnorm-2017
Dependencies: numpy, torch, matplotlib. All data are generated locally.
"""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(1)
DT=torch.float64
EPS=1e-5
BLUE="#2166ac"
TEAL="#16867b"
RED="#c75345"
plt.rcParams.update({"font.size":11,"axes.spines.top":False,
 "axes.spines.right":False,"figure.dpi":120,"savefig.dpi":160})

def numbers(x):
    if isinstance(x,torch.Tensor): return x.detach().cpu().tolist()
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    return x

def norm(x,eps=EPS):
    return (x-x.mean(dim=0))/torch.sqrt(x.var(dim=0,unbiased=False)+eps)

def savefig(fig,out,name):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/(name+".png"),bbox_inches="tight",facecolor="white")
    plt.close(fig)

def conditioning(out):
    X=np.array([[-1,-100],[-1,100],[1,-100],[1,100]],dtype=float)
    y=X@np.array([2.,.03])
    Xs=X/np.array([1.,100.])
    H=X.T@X/len(X);Hs=Xs.T@Xs/len(Xs)
    def descent(A,lr):
        w=np.zeros(2);loss=[];ws=[]
        for step in range(201):
            loss.append(float(np.mean((A@w-y)**2)/2));ws.append(w.copy())
            if step<200:w-=lr*(A.T@(A@w-y)/len(A))
        return np.array(loss),np.array(ws)
    raw,wr=descent(X,.0001);scaled,ws=descent(Xs,.5)
    fig,ax=plt.subplots(1,3,figsize=(13,3.8))
    a,b=np.meshgrid(np.linspace(-1,3,250),np.linspace(-.01,.07,250))
    l=.5*((a-2)**2+10000*(b-.03)**2)
    ax[0].contour(a,b,l,levels=[.1,.5,1,2,4,8],colors=BLUE)
    ax[0].plot(wr[:,0],wr[:,1],color=RED,lw=2)
    ax[0].set(xlabel="w1",ylabel="w2",title="Raw features: condition number 10,000")
    a,b=np.meshgrid(np.linspace(-1,4,250),np.linspace(-1,5,250))
    ax[1].contour(a,b,.5*((a-2)**2+(b-3)**2),levels=[.1,.5,1,2,4,8],colors=TEAL)
    ax[1].plot(ws[:,0],ws[:,1],color=RED,lw=2)
    ax[1].set(xlabel="scaled w1",ylabel="scaled w2",title="Standardized: condition number 1")
    ax[1].set_aspect("equal",adjustable="box")
    ax[2].semilogy(np.maximum(raw,1e-15),label="raw; lr=0.0001",color=BLUE)
    ax[2].semilogy(np.maximum(scaled,1e-15),label="scaled; lr=0.5",color=TEAL)
    ax[2].set(xlabel="SGD updates (full batch)",ylabel="Half mean squared error",title="Same target, two coordinate scales")
    ax[2].legend(fontsize=9);fig.tight_layout();savefig(fig,out,"01-conditioning")
    return {"X":numbers(X),"y":numbers(y),"raw_hessian":numbers(H),
     "scaled_hessian":numbers(Hs),"raw_condition":float(np.linalg.cond(H)),
     "scaled_condition":float(np.linalg.cond(Hs)),
     "raw_lr":.0001,"scaled_lr":.5,"raw_loss_200":float(raw[-1]),
     "scaled_loss_200":float(scaled[-1]),"raw_weights_200":numbers(wr[-1]),
     "scaled_weights_200":numbers(ws[-1]),"raw_losses":numbers(raw),"scaled_losses":numbers(scaled)}

def forward_affine(out):
    z=torch.tensor([[1.,10.],[2.,20.],[3.,40.]],dtype=DT)
    gamma=torch.tensor([2.,.5],dtype=DT);beta=torch.tensor([-1.,3.],dtype=DT)
    mu=z.mean(0);var=z.var(0,unbiased=False);zh=norm(z);y=gamma*zh+beta
    layer=nn.BatchNorm1d(2,eps=EPS,momentum=.1).to(DT)
    with torch.no_grad():layer.weight.copy_(gamma);layer.bias.copy_(beta)
    yt=layer(z)
    identity=torch.sqrt(var+EPS)*zh+mu
    fig,ax=plt.subplots(1,3,figsize=(10,3.6))
    for a,m,title in zip(ax,[z,zh,y],["Input z","Normalize each feature","Affine: gamma * zhat + beta"]):
        a.imshow(numbers(m),cmap="YlGnBu",aspect="auto")
        for row in range(3):
            for col in range(2):a.text(col,row,f"{float(m[row,col]):.3f}",ha="center",va="center",color="black",
             bbox={"facecolor":"white","alpha":.75,"edgecolor":"none","pad":2})
        a.set(xticks=[0,1],xticklabels=["feature 1","feature 2"],yticks=[0,1,2],
         yticklabels=["sample 1","sample 2","sample 3"],title=title)
    fig.tight_layout();savefig(fig,out,"02-forward-affine")
    return {"z":numbers(z),"mean":numbers(mu),"variance_biased":numbers(var),
     "zhat":numbers(zh),"gamma":numbers(gamma),"beta":numbers(beta),"output":numbers(y),
     "output_mean":numbers(y.mean(0)),"output_variance":numbers(y.var(0,unbiased=False)),
     "pytorch_max_error":float((y-yt).detach().abs().max()),"identity_max_error":float((identity-z).abs().max())}

def backward_coupling(out,upstream=None):
    z=torch.tensor([1.,2.,4.],dtype=DT,requires_grad=True)
    gamma=torch.tensor(1.5,dtype=DT,requires_grad=True)
    beta=torch.tensor(-.2,dtype=DT,requires_grad=True)
    g=torch.tensor([.3,-.4,.8] if upstream is None else upstream,dtype=DT)
    zh=norm(z);y=gamma*zh+beta
    grad_z,grad_gamma,grad_beta=torch.autograd.grad((y*g).sum(),(z,gamma,beta))
    inv=torch.rsqrt(z.detach().var(unbiased=False)+EPS);h=zh.detach()
    J=gamma.detach()*inv*(torch.eye(3,dtype=DT)-torch.ones((3,3),dtype=DT)/3-torch.outer(h,h)/3)
    formula=gamma.detach()*inv*(g-g.mean()-h*(g*h).mean())
    auto_J=torch.autograd.functional.jacobian(lambda q:1.5*norm(q)-.2,z.detach())
    step=1e-5;finite=torch.zeros((3,3),dtype=DT)
    for j in range(3):
        plus=z.detach().clone();minus=z.detach().clone();plus[j]+=step;minus[j]-=step
        finite[:,j]=(1.5*norm(plus)-1.5*norm(minus))/(2*step)
    detached_J=1.5*inv*torch.eye(3,dtype=DT)
    wrong_grad=detached_J.T@g
    fig,ax=plt.subplots(1,3,figsize=(11,3.5))
    lim=float(max(J.abs().max(),detached_J.abs().max()))
    for a,m,title in zip(ax[:2],[J,detached_J],["Full batch Jacobian","If mean / variance are detached"]):
        a.imshow(numbers(m),cmap="RdBu_r",vmin=-lim,vmax=lim)
        for i in range(3):
            for j in range(3):a.text(j,i,f"{float(m[i,j]):.3f}",ha="center",va="center",
              bbox={"facecolor":"white","alpha":.8,"edgecolor":"none","pad":1})
        a.set(xticks=[0,1,2],yticks=[0,1,2],xlabel="input sample j",ylabel="output sample i",title=title)
    xs=np.arange(3);ax[2].bar(xs-.18,numbers(grad_z),.36,color=BLUE,label="full gradient")
    ax[2].bar(xs+.18,numbers(wrong_grad),.36,color=RED,label="detached statistics")
    ax[2].set(xticks=xs,xticklabels=["z1","z2","z3"],title="Same upstream gradient")
    ax[2].axhline(0,color="gray",lw=.7);ax[2].legend(fontsize=8)
    fig.tight_layout();savefig(fig,out,"03-backward-coupling")
    return {"z":numbers(z),"upstream_gradient":numbers(g),"zhat":numbers(h),
     "jacobian":numbers(J),"autograd_jacobian":numbers(auto_J),"finite_difference_jacobian":numbers(finite),
     "input_gradient":numbers(grad_z),"formula_gradient":numbers(formula),
     "detached_statistics_gradient":numbers(wrong_grad),
     "gamma_gradient":float(grad_gamma),"beta_gradient":float(grad_beta),
     "formula_autograd_max_error":float((formula-grad_z).abs().max()),
     "jacobian_autograd_max_error":float((J-auto_J).abs().max()),
     "jacobian_finite_difference_max_error":float((J-finite).abs().max()),
     "jacobian_row_sums":numbers(J.sum(1))}

def running_train_eval(out,momentum=.1):
    batches=[torch.tensor([[1.,10.],[2.,20.],[3.,40.]],dtype=DT),
             torch.tensor([[3.,30.],[4.,40.],[5.,60.]],dtype=DT)]
    layer=nn.BatchNorm1d(2,eps=EPS,momentum=momentum).to(DT)
    with torch.no_grad():layer.weight.copy_(torch.tensor([2.,.5]));layer.bias.copy_(torch.tensor([-1.,3.]))
    history=[{"mean":numbers(layer.running_mean),"variance":numbers(layer.running_var)}]
    for b in batches:
        layer.train();layer(b)
        history.append({"batch_mean":numbers(b.mean(0)),"batch_variance_biased":numbers(b.var(0,unbiased=False)),
         "batch_variance_unbiased":numbers(b.var(0,unbiased=True)),
         "mean":numbers(layer.running_mean),"variance":numbers(layer.running_var)})
    layer.eval()
    anchor=torch.tensor([[4.,40.]],dtype=DT)
    A=torch.tensor([[4.,40.],[5.,50.],[6.,60.]],dtype=DT)
    B=torch.tensor([[4.,40.],[-1.,-10.],[9.,90.]],dtype=DT)
    with torch.no_grad():
        singleton=layer(anchor);eval_a=layer(A)[0];eval_b=layer(B)[0]
    train_a=norm(A)[0]*layer.weight.detach()+layer.bias.detach()
    train_b=norm(B)[0]*layer.weight.detach()+layer.bias.detach()
    expected_mean=torch.zeros(2,dtype=DT);expected_var=torch.ones(2,dtype=DT)
    for b in batches:
        expected_mean=(1-momentum)*expected_mean+momentum*b.mean(0)
        expected_var=(1-momentum)*expected_var+momentum*b.var(0,unbiased=True)
    fig,ax=plt.subplots(1,3,figsize=(12,3.7))
    means=np.array([h["mean"] for h in history]);variances=np.array([h["variance"] for h in history])
    for j,c in enumerate([BLUE,TEAL]):
        ax[0].plot(range(3),means[:,j],"o-",color=c,label=f"feature {j+1}")
        ax[1].plot(range(3),variances[:,j],"o-",color=c,label=f"feature {j+1}")
    ax[0].set(title=f"Running mean; momentum={momentum:g}",xlabel="Batches processed",xticks=[0,1,2]);ax[0].legend()
    ax[1].set(title="Running variance",xlabel="Batches processed",xticks=[0,1,2]);ax[1].legend()
    vals=torch.stack([train_a,train_b,eval_a,eval_b])
    xx=np.arange(4)
    ax[2].bar(xx-.17,numbers(vals[:,0]),.34,label="feature 1",color=BLUE)
    ax[2].bar(xx+.17,numbers(vals[:,1]),.34,label="feature 2",color=TEAL)
    ax[2].set(xticks=xx,xticklabels=["train A","train B","eval A","eval B"],title="Same anchor [4, 40]")
    ax[2].axhline(0,color="gray",lw=.7);ax[2].legend()
    fig.tight_layout();savefig(fig,out,"04-running-train-eval")
    return {"momentum":momentum,"history":history,"anchor":numbers(anchor),"batch_A":numbers(A),"batch_B":numbers(B),
     "anchor_train_A":numbers(train_a),"anchor_train_B":numbers(train_b),
     "anchor_eval_A":numbers(eval_a),"anchor_eval_B":numbers(eval_b),"anchor_eval_singleton":numbers(singleton),
     "running_mean_manual_max_error":float((expected_mean-layer.running_mean).abs().max()),
     "running_variance_manual_max_error":float((expected_var-layer.running_var).abs().max()),
     "average_standard_deviation_example":{"sigmas":[1,3],"square_of_mean_sigma":4,"mean_variance":5}}

def scale_shift_bias(out):
    z=torch.tensor([1.,2.,3.],dtype=DT)
    variants=[]
    for eps in [0.,EPS]:
        for scale in [1.,10.,-2.,1e-4]:
            y=norm(scale*z,eps)
            variants.append({"eps":eps,"scale":scale,"output":numbers(y),
             "max_difference_from_base":float((y-norm(z,eps)).abs().max())})
    offset=100.
    training=norm(z);shifted=norm(z+offset)
    eval_shifted=(z+offset-z.mean())/torch.sqrt(z.var(unbiased=False)+EPS)
    b=torch.tensor(5.,dtype=DT,requires_grad=True)
    w=torch.tensor([.3,-.4,.8],dtype=DT)
    bias_gradient=torch.autograd.grad((norm(z+b)*w).sum(),b)[0]
    fig,ax=plt.subplots(1,2,figsize=(10,3.8))
    for scale,c in [(1.,BLUE),(10.,TEAL),(-2.,RED),(1e-4,"#8862a8")]:
        ax[0].plot([1,2,3],numbers(norm(scale*z)),marker="o",color=c,label=f"k={scale:g}")
    ax[0].set(title="Scale effect with eps=1e-5",xlabel="Sample",ylabel="Normalized output",xticks=[1,2,3])
    ax[0].legend()
    for values,label,c in [(training,"original; train",BLUE),(shifted,"+100; train",TEAL),(eval_shifted,"+100; frozen eval statistics",RED)]:
        ax[1].plot([1,2,3],numbers(values),"o-",label=label,color=c)
    ax[1].set(title="A shared shift: current vs frozen statistics",xlabel="Sample",ylabel="Normalized output",xticks=[1,2,3])
    ax[1].legend(fontsize=8);fig.tight_layout();savefig(fig,out,"05-scale-shift-bias")
    return {"variants":variants,"train_original":numbers(training),"train_plus100":numbers(shifted),
     "eval_plus100_with_original_statistics":numbers(eval_shifted),
     "train_shift_max_error":float((training-shifted).abs().max()),
     "preceding_bias_gradient":float(bias_gradient)}

def small_batch_conv(out):
    rng=np.random.default_rng(20261120);trials=20000;rows=[]
    for m in [2,4,8,32,128]:
        a=rng.normal(size=(trials,m))
        rows.append({"batch_size":m,"mean_standard_deviation":float(a.mean(1).std()),
         "theoretical_mean_standard_deviation":float(1/np.sqrt(m)),
         "mean_biased_variance":float(a.var(1).mean()),"expected_biased_variance":(m-1)/m})
    single=torch.tensor([[3.]],dtype=DT,requires_grad=True)
    manual=norm(single);gradient=torch.autograd.grad(manual.sum(),single)[0]
    try:
        nn.BatchNorm1d(1).to(DT)(single)
        dense_result="accepted"
    except ValueError as exc:dense_result=str(exc)
    image=torch.tensor([[[[1.,2.],[3.,4.]]]],dtype=DT)
    conv=nn.BatchNorm2d(1,affine=False).to(DT)
    result=conv(image)
    manual_image=(image-image.mean())/torch.sqrt(image.var(unbiased=False)+EPS)
    fig,ax=plt.subplots(1,2,figsize=(9.5,3.7))
    sizes=[r["batch_size"] for r in rows]
    ax[0].plot(sizes,[r["mean_standard_deviation"] for r in rows],"o-",label="20,000 sampled batches",color=BLUE)
    ax[0].plot(sizes,[r["theoretical_mean_standard_deviation"] for r in rows],"--",label="1 / sqrt(m)",color=RED)
    ax[0].set(xscale="log",xlabel="Values per feature",ylabel="SD of batch mean",title="Small batches have noisy statistics")
    ax[0].legend(fontsize=8)
    ax[1].imshow(numbers(result[0,0]),cmap="RdBu_r",vmin=-1.5,vmax=1.5)
    for i in range(2):
        for j in range(2):ax[1].text(j,i,f"{float(result[0,0,i,j]):.4f}",ha="center",va="center",
          bbox={"facecolor":"white","alpha":.85,"edgecolor":"none","pad":3})
    ax[1].set(xticks=[0,1],yticks=[0,1],title="N=1, C=1, H=W=2: four values")
    fig.tight_layout();savefig(fig,out,"06-small-batch-conv")
    return {"trials":trials,"sampling":rows,"dense_one_manual_output":numbers(manual),
     "dense_one_input_gradient":numbers(gradient),"pytorch_dense_one_result":dense_result,
     "conv_input":numbers(image),"conv_values_per_channel":4,"conv_output":numbers(result),
     "conv_manual_max_error":float((result-manual_image).abs().max()),
     "conv_running_variance":numbers(conv.running_var)}

def sigmoid_derivatives(out):
    z=torch.tensor([-20.,-10.,0.,10.,20.],dtype=DT)
    h=norm(z)
    def derivative(q):s=torch.sigmoid(q);return s*(1-s)
    original=derivative(z);normalized=derivative(h);large_gamma=derivative(5*h)
    dense=torch.linspace(-20,20,500,dtype=DT)
    fig,ax=plt.subplots(1,2,figsize=(10,3.8))
    ax[0].plot(numbers(dense),numbers(torch.sigmoid(dense)),color=BLUE)
    ax[0].scatter(numbers(z),numbers(torch.sigmoid(z)),color=RED,label="raw inputs",zorder=3)
    ax[0].scatter(numbers(h),numbers(torch.sigmoid(h)),color=TEAL,label="normalized inputs",zorder=4)
    ax[0].set(xlabel="Input to sigmoid",ylabel="Sigmoid output",title="Moving away from saturated tails")
    ax[0].legend(fontsize=9)
    xs=np.arange(5)
    for shift,vals,label,c in [(-.25,original,"raw",RED),(0,normalized,"normalized",TEAL),(.25,large_gamma,"gamma=5",BLUE)]:
        ax[1].bar(xs+shift,numbers(vals),.25,label=label,color=c)
    ax[1].set(xticks=xs,xticklabels=["-20","-10","0","10","20"],xlabel="Original z",ylabel="Local sigmoid derivative",
     title="Derivative of the activation only")
    ax[1].legend(fontsize=9);fig.tight_layout();savefig(fig,out,"07-sigmoid-derivatives")
    return {"z":numbers(z),"zhat":numbers(h),"raw_local_derivative":numbers(original),
     "normalized_local_derivative":numbers(normalized),"gamma5_local_derivative":numbers(large_gamma),
     "scope":"These are local sigmoid derivatives; the full input gradient also multiplies the BatchNorm Jacobian."}

def toy_training(out,steps=500):
    generator=torch.Generator().manual_seed(20261120)
    X=6*torch.rand((1152,2),generator=generator)-3
    y=(torch.sin(2*X[:,0])+torch.cos(3*X[:,1])>0).to(torch.float32).unsqueeze(1)
    xt,yt=X[:768],y[:768];xv,yv=X[768:],y[768:]
    order=torch.randint(0,768,(steps,64),generator=torch.Generator().manual_seed(99))
    class Model(nn.Module):
        def __init__(self,use_bn):
            super().__init__()
            pieces=[];last=2
            for _ in range(3):
                pieces.append(nn.Linear(last,32))
                if use_bn:pieces.append(nn.BatchNorm1d(32))
                pieces.append(nn.Sigmoid());last=32
            pieces.append(nn.Linear(last,1));self.layers=nn.Sequential(*pieces)
            init=torch.Generator().manual_seed(137)
            for m in self.modules():
                if isinstance(m,nn.Linear):
                    with torch.no_grad():m.weight.normal_(0,1,generator=init);m.bias.zero_()
        def forward(self,x):return self.layers(x)
    loss_fn=nn.BCEWithLogitsLoss();runs=[]
    for use_bn in [False,True]:
        for lr in [.05,.5,2.]:
            model=Model(use_bn);optimizer=torch.optim.SGD(model.parameters(),lr=lr)
            history=[]
            for step in range(steps+1):
                if step%10==0 or step==steps:
                    model.eval()
                    with torch.no_grad():
                        train_logits=model(xt);test_logits=model(xv)
                        history.append({"step":step,"train_bce_eval":float(loss_fn(train_logits,yt)),
                         "test_bce_eval":float(loss_fn(test_logits,yv)),
                         "test_accuracy":float(((test_logits>0)==(yv>0)).float().mean())})
                    model.train()
                if step==steps:break
                idx=order[step];optimizer.zero_grad()
                loss=loss_fn(model(xt[idx]),yt[idx]);loss.backward();optimizer.step()
            runs.append({"batchnorm":use_bn,"learning_rate":lr,"history":history,"final":history[-1]})
    fig,ax=plt.subplots(1,2,figsize=(11,4.3))
    palette={.05:BLUE,.5:TEAL,2.:RED}
    for r in runs:
        h=r["history"];label=f"{'BN' if r['batchnorm'] else 'plain'}, lr={r['learning_rate']:g}"
        style="-" if r["batchnorm"] else "--";c=palette[r["learning_rate"]]
        ax[0].plot([a["step"] for a in h],[a["train_bce_eval"] for a in h],style,color=c,label=label)
        ax[1].plot([a["step"] for a in h],[a["test_accuracy"] for a in h],style,color=c,label=label)
    ax[0].set(yscale="log",xlabel="Updates",ylabel="BCE, evaluated in eval mode",title="Same data, weights and batch order")
    ax[1].set(xlabel="Updates",ylabel="Held-out accuracy",title="Three-layer sigmoid network",ylim=(.35,1.))
    handles,labels=ax[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=3,fontsize=9)
    fig.tight_layout(rect=(0,.13,1,1));savefig(fig,out,"08-toy-training")
    return {"seed_data":20261120,"seed_weights":137,"seed_batch_order":99,
     "train_examples":768,"test_examples":384,"steps":steps,"batch_size":64,
     "architecture":"2 -> 32 sigmoid -> 32 sigmoid -> 32 sigmoid -> 1; optional BN before each sigmoid",
     "target":"sin(2*x1) + cos(3*x2) > 0","optimizer":"SGD, no momentum or weight decay",
     "runs":runs,"scope":"Locally generated two-feature classification task; all six planned settings reported."}

EXPERIMENTS=[conditioning,forward_affine,backward_coupling,running_train_eval,
 scale_shift_bias,small_batch_conv,sigmoid_derivatives,toy_training]

def run_all(out):
    result={"environment":{"torch":torch.__version__,"numpy":np.__version__,"dtype_mechanics":"float64",
      "dtype_training":"float32","threads":1},"experiments":{}}
    for f in EXPERIMENTS:
        result["experiments"][f.__name__]=f(out)
        print(f.__name__+" complete",flush=True)
    Path(out,"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",default="output/batchnorm-2017")
    run_all(Path(parser.parse_args().output))
