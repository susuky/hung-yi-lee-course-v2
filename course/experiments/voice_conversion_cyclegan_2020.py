"""DLHLP2020 VC2: small CycleGAN, residual-patcher gradients, conditional flow.

Run: python experiments/voice_conversion_cyclegan_2020.py
CPU only. All data are generated here. Real speech models and their original
settings are discussed separately in the lesson.
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/voice-conversion-cyclegan-2020"
FIG=ROOT/"assets/figures/voice-conversion-cyclegan-2020"
torch.set_num_threads(2)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":140})
COL={"plus":"#146c94","minus":"#ce5c37","true":"#273844","base":"#9b9b9b","green":"#397b64"}

def scalar(t):
    return float(t.detach().cpu()) if isinstance(t,torch.Tensor) else float(t)

def savefig(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/name,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def exact_cycles():
    # Five equally weighted content values. Training below uses continuous uniforms.
    x=np.array([-1,-.5,0,.5,1.],dtype=np.float64)
    target=2*x+3
    rows={}
    for name,sign in [("preserve",1),("reverse",-1)]:
        y=sign*2*x+3
        back=sign*(y-3)/2
        rows[name]={"output":y.tolist(),"back":back.tolist(),
          "cycle_mse":float(np.mean((back-x)**2)),
          "sorted_target_mse":float(np.mean((np.sort(y)-np.sort(target))**2)),
          "paired_content_mse":float(np.mean((y-target)**2)),
          "decoded_content_mse":float(np.mean(((y-3)/2-x)**2))}
    # Identity can be met too when domains are disjoint: keep the target-domain
    # branch unchanged while using a reversed bijection on the other domain.
    xs=np.array([-3,-2.5,-2.,-1.5,-1.])
    ys=np.array([1.,1.5,2.,2.5,3.])
    g=lambda v:np.where(v<0,-v,v)
    f=lambda v:np.where(v>0,-v,v)
    rows["piecewise_identity"]={
       "source":xs.tolist(),"target":ys.tolist(),
       "g_source":g(xs).tolist(),
       "cycle_mse":float(np.mean((f(g(xs))-xs)**2)+np.mean((g(f(ys))-ys)**2)),
       "identity_mse":float(np.mean((g(ys)-ys)**2)+np.mean((f(xs)-xs)**2)),
       "sorted_target_mse":float(np.mean((np.sort(g(xs))-np.sort(ys))**2)),
       "paired_content_mse":float(np.mean((g(xs)-(xs+4))**2))}
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,(name,sign) in zip(axes,[("preserve",1),("reverse",-1)]):
        y=sign*2*x+3
        for xx,yy,color in zip(x,y,plt.cm.viridis(np.linspace(.1,.9,len(x)))):
            ax.plot([0,1],[xx,yy],"-o",color=color,lw=2)
        ax.set_xticks([0,1],["Source x","Converted y"])
        ax.set_title("Keep content order" if sign==1 else "Reverse content order")
        ax.set_xlim(-.18,1.18);ax.set_ylabel("Scalar acoustic feature")
        ax.text(.5,.04,f"Cycle MSE = 0 | Sorted MSE = 0\nPaired MSE = {rows[name]['paired_content_mse']:g}",ha="center",transform=ax.transAxes,
                bbox={"facecolor":"white","alpha":.95,"edgecolor":"none"})
    fig.suptitle("Same target values, different input-output pairing",y=1.02)
    fig.tight_layout();savefig(fig,"01-two-bijections.png")
    return rows

class AffinePair(nn.Module):
    def __init__(self,orientation=1):
        super().__init__()
        self.a=nn.Parameter(torch.tensor(orientation*.8))
        self.b=nn.Parameter(torch.tensor(1.))
        self.c=nn.Parameter(torch.tensor(orientation/.8))
        self.d=nn.Parameter(torch.tensor(-orientation/.8))
    def forward_xy(self,x):return self.a*x+self.b
    def forward_yx(self,y):return self.c*y+self.d

def make_discriminator():
    return nn.Sequential(nn.Linear(1,16),nn.LeakyReLU(.2),
                         nn.Linear(16,16),nn.LeakyReLU(.2),nn.Linear(16,1))

@torch.no_grad()
def cycle_metrics(g):
    x=torch.linspace(-1,1,257)[:,None]
    target=2*x+3
    converted=g.forward_xy(x)
    cycle_x=(g.forward_yx(converted)-x).square().mean()
    cycle_y=(g.forward_xy(g.forward_yx(target))-target).square().mean()
    return {"cycle_x_mse":scalar(cycle_x),"cycle_y_mse":scalar(cycle_y),
       "sorted_target_mse":scalar((converted.sort(dim=0).values-target.sort(dim=0).values).square().mean()),
       "paired_content_mse":scalar((converted-target).square().mean()),
       "decoded_content_mse":scalar(((converted-3)/2-x).square().mean()),
       "parameters":{k:scalar(v) for k,v in g.named_parameters()}}

def train_cycle(orientation,steps=2000):
    torch.manual_seed(2020)
    g=AffinePair(orientation)
    dx,dy=make_discriminator(),make_discriminator()
    og=torch.optim.Adam(g.parameters(),lr=.003)
    dparams=list(dx.parameters())+list(dy.parameters())
    od=torch.optim.Adam(dparams,lr=.001)
    history=[{"step":0,**cycle_metrics(g)}]
    for k in range(steps):
        # Independent source/target draws: no paired target is supplied to training.
        x=torch.rand(128,1)*2-1
        y=torch.rand(128,1)*4+1
        fx,fy=g.forward_yx(y),g.forward_xy(x)
        loss_d=.5*((dx(x)-1).square().mean()+dx(fx.detach()).square().mean()
                  +(dy(y)-1).square().mean()+dy(fy.detach()).square().mean())
        od.zero_grad();loss_d.backward();od.step()
        # Freeze critic weights while retaining the derivative w.r.t. fake inputs.
        for p in dparams:p.requires_grad_(False)
        adv=.5*((dx(fx)-1).square().mean()+(dy(fy)-1).square().mean())
        cyc=(g.forward_yx(fy)-x).square().mean()+(g.forward_xy(fx)-y).square().mean()
        loss_g=adv+5*cyc
        og.zero_grad();loss_g.backward();og.step()
        for p in dparams:p.requires_grad_(True)
        if (k+1)%50==0 or k+1==steps:
            history.append({"step":k+1,"g_loss":scalar(loss_g),"d_loss":scalar(loss_d),**cycle_metrics(g)})
    name="positive" if orientation>0 else "negative"
    torch.save({"generator":g.state_dict(),"dx":dx.state_dict(),"dy":dy.state_dict()},OUT/f"cycle-{name}.pt")
    return {"orientation":orientation,"steps":steps,"seed":2020,
       "generator_parameters":sum(p.numel() for p in g.parameters()),
       "discriminator_parameters_each":sum(p.numel() for p in dx.parameters()),
       "metrics":cycle_metrics(g),"history":history}

def plot_cycles(runs):
    fig,axes=plt.subplots(1,3,figsize=(15,4.3))
    for row in runs:
        sign=row["orientation"];name="Positive init" if sign>0 else "Negative init"
        color=COL["plus" if sign>0 else "minus"]
        h=row["history"]
        axes[0].semilogy([v["step"] for v in h],[max(v["cycle_x_mse"],1e-12) for v in h],color=color,label=name)
        axes[1].semilogy([v["step"] for v in h],[max(v["sorted_target_mse"],1e-12) for v in h],color=color,label=name)
        x=np.linspace(-1,1,257);p=row["metrics"]["parameters"]
        axes[2].plot(x,p["a"]*x+p["b"],color=color,label=name,lw=2)
    axes[0].set(title="Return to source",xlabel="Training step",ylabel="Cycle MSE")
    axes[1].set(title="Match target distribution",xlabel="Training step",ylabel="Sorted target MSE")
    x=np.linspace(-1,1,257);axes[2].plot(x,2*x+3,"--",color=COL["true"],label="Desired pairing")
    axes[2].set(title="Content pairing after training",xlabel="Source x",ylabel="Converted y")
    for ax in axes:ax.legend(fontsize=9);ax.grid(alpha=.2)
    fig.tight_layout();savefig(fig,"02-trained-cyclegan.png")

def patcher_step():
    torch.manual_seed(7)
    encoder=nn.Linear(2,2,bias=False)
    decoder=nn.Linear(4,2)
    patcher=nn.Linear(4,2)
    critic=nn.Linear(2,1)
    classifier=nn.Linear(2,2)
    with torch.no_grad():
        encoder.weight.copy_(torch.eye(2))
        decoder.weight.copy_(torch.tensor([[.6,0,0,0],[0,.6,0,0]]));decoder.bias.zero_()
        patcher.weight.zero_();patcher.bias.zero_()
        critic.weight.copy_(torch.tensor([[.25,.5]]));critic.bias.zero_()
        classifier.weight.copy_(torch.eye(2));classifier.bias.zero_()
    for net in (encoder,decoder,critic,classifier):
        for p in net.parameters():p.requires_grad_(False)
    x=torch.tensor([[1.,2.],[-1.,1.],[2.,-1.]])
    condition=torch.tensor([[0.,1.]]).expand(len(x),-1)
    inp=torch.cat([encoder(x),condition],dim=1)
    base=decoder(inp);before={k:p.detach().clone() for k,p in decoder.named_parameters()}
    opt=torch.optim.SGD(patcher.parameters(),lr=.1)
    def objective(output):
        return .5*(critic(output)-1).square().mean()+nn.functional.cross_entropy(classifier(output),torch.ones(len(x),dtype=torch.long))
    fake=base+patcher(inp);loss0=objective(fake)
    opt.zero_grad();loss0.backward()
    gradnorm=math.sqrt(sum(scalar(p.grad.square().sum()) for p in patcher.parameters()))
    weight_grad=patcher.weight.grad.detach().tolist();bias_grad=patcher.bias.grad.detach().tolist()
    opt.step()
    with torch.no_grad():
        correction=patcher(inp);after=base+correction;loss1=objective(after)
    result={"input":x.tolist(),"base":base.tolist(),"correction_after_step":correction.tolist(),"output_after_step":after.tolist(),
       "loss_before":scalar(loss0),"loss_after":scalar(loss1),"patcher_gradient_norm":gradnorm,
       "patcher_weight_gradient":weight_grad,"patcher_bias_gradient":bias_grad,
       "decoder_max_parameter_change":max(scalar((p-before[k]).abs().max()) for k,p in decoder.named_parameters()),
       "encoder_gradients_none":all(p.grad is None for p in encoder.parameters()),
       "decoder_gradients_none":all(p.grad is None for p in decoder.parameters()),
       "critic_parameter_gradients_none":all(p.grad is None for p in critic.parameters()),
       "classifier_parameter_gradients_none":all(p.grad is None for p in classifier.parameters()),
       "patcher_parameters":sum(p.numel() for p in patcher.parameters())}
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    pos=np.arange(6);axes[0].bar(pos-.16,base.numpy().reshape(-1),.32,label="Frozen decoder",color=COL["base"])
    axes[0].bar(pos+.16,after.numpy().reshape(-1),.32,label="Decoder + patch",color=COL["green"])
    axes[0].set(xticks=pos,xticklabels=["1a","1b","2a","2b","3a","3b"],title="One patcher update",xlabel="Example / feature",ylabel="Feature value")
    axes[0].axhline(0,color="#666",lw=.6);axes[0].legend()
    axes[1].bar(["Before","After"],[scalar(loss0),scalar(loss1)],color=[COL["base"],COL["green"]])
    axes[1].set(title="Adversarial + target class loss",ylabel="Loss")
    fig.tight_layout();savefig(fig,"03-frozen-patcher.png")
    return result

def source_target_condition():
    real=np.array([-1.,-1.,1.,1.])
    source_a=np.full(4,-1.)
    source_b=np.full(4,1.)
    pooled=np.r_[source_a,source_b]
    target=np.repeat(real,2)
    mse=lambda a,b:float(np.mean((np.sort(a)-np.sort(b))**2))
    result={"real_target":real.tolist(),"fake_from_a":source_a.tolist(),"fake_from_b":source_b.tolist(),
       "pooled_sorted_mse":mse(pooled,target),
       "a_sorted_mse":mse(source_a,real),"b_sorted_mse":mse(source_b,real),
       "source_sampling_probabilities":[.5,.5],
       "network_counts":[{"speakers":n,"ordered_pairs":n*(n-1),"separate_cyclegan_pairs":n*(n-1)//2,"shared_generators":1} for n in [2,4,8,100]]}
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,title,fake in zip(axes,["Fake from A","Fake from B","Pooled fake"],[[1,0],[0,1],[.5,.5]]):
        x=np.arange(2);ax.bar(x-.17,[.5,.5],.34,label="Real target",color=COL["plus"]);ax.bar(x+.17,fake,.34,label=title,color=COL["minus"])
        ax.set(xticks=x,xticklabels=["-1","+1"],title=title,xlabel="Target feature",ylim=(0,1.12))
        ax.set_ylabel("Probability mass")
    axes[-1].legend(loc="upper right",fontsize=8)
    fig.suptitle("Pooling can hide a source-specific mismatch",y=1.03)
    fig.tight_layout();savefig(fig,"04-source-target-conditioning.png")
    return result

class ConditionalFlow(nn.Module):
    """Two-dimensional invertible affine coupling, five parameters per speaker."""
    def __init__(self,n_speakers=4):
        super().__init__()
        self.params=nn.Parameter(torch.zeros(n_speakers,5,dtype=torch.float64))
    def encode(self,x,labels):
        mu,a,b,c,d=self.params[labels].unbind(-1)
        z1=x[:,0]-mu
        logscale=a*z1+b
        z2=(x[:,1]-c*z1-d)*torch.exp(-logscale)
        return torch.stack([z1,z2],dim=-1),-logscale
    def decode(self,z,labels):
        mu,a,b,c,d=self.params[labels].unbind(-1)
        logscale=a*z[:,0]+b
        return torch.stack([z[:,0]+mu,z[:,1]*torch.exp(logscale)+c*z[:,0]+d],dim=-1)
    def nll(self,x,labels):
        z,logdet=self.encode(x,labels)
        return (.5*(z.square()+math.log(2*math.pi)).sum(-1)-logdet).mean()

def train_flow(steps=1200):
    torch.manual_seed(42)
    truth=ConditionalFlow()
    values=[[-2.,.2,-.2,.5,-1.],[0.,-.15,.3,-.3,1.],[1.5,.1,0.,.2,.5],[3.,-.25,.1,.8,-.5]]
    with torch.no_grad():truth.params.copy_(torch.tensor(values,dtype=torch.float64))
    labels=torch.arange(4).repeat_interleave(4096)
    latent=torch.randn(len(labels),2,dtype=torch.float64)
    with torch.no_grad():data=truth.decode(latent,labels)
    model=ConditionalFlow()
    opt=torch.optim.Adam(model.parameters(),lr=.025)
    history=[]
    for k in range(steps):
        idx=torch.randint(0,len(labels),(512,))
        loss=model.nll(data[idx],labels[idx])
        opt.zero_grad();loss.backward();opt.step()
        if k==0 or (k+1)%50==0 or k+1==steps:
            with torch.no_grad():full=model.nll(data,labels)
            history.append({"step":k+1,"nll":scalar(full)})
    torch.manual_seed(733)
    z=torch.randn(1024,2,dtype=torch.float64)
    source_labels=torch.zeros(len(z),dtype=torch.long)
    target_labels=torch.full((len(z),),3,dtype=torch.long)
    with torch.no_grad():
        source=truth.decode(z,source_labels);target=truth.decode(z,target_labels)
        recovered,ld=model.encode(source,source_labels)
        converted=model.decode(recovered,target_labels)
        target_code,_=model.encode(converted,target_labels)
        roundtrip=model.decode(target_code,source_labels)
        same=model.decode(recovered,source_labels)
        validation_labels=torch.arange(4).repeat_interleave(1024)
        validation_data=truth.decode(torch.randn(len(validation_labels),2,dtype=torch.float64),validation_labels)
        nll_true=truth.nll(validation_data,validation_labels)
        nll_model=model.nll(validation_data,validation_labels)
    # The hand example has log scale 0.2 + log(2) at z1=1.
    hand=ConditionalFlow(1)
    with torch.no_grad():hand.params.copy_(torch.tensor([[1.,.2,math.log(2),.5,-1.]],dtype=torch.float64))
    zhand=torch.tensor([[1.,-.5]],dtype=torch.float64);lab=torch.tensor([0])
    xhand=hand.decode(zhand,lab).detach()
    zback,logdet=hand.encode(xhand,lab)
    jac=torch.autograd.functional.jacobian(lambda v:hand.encode(v[None,:],lab)[0][0],xhand[0])
    logdet_numeric=torch.linalg.slogdet(jac)[1]
    logpz=-.5*(zhand.square()+math.log(2*math.pi)).sum()
    hand_result={"z":zhand.tolist(),"x":xhand.tolist(),"recovered_z":zback.detach().tolist(),
       "logdet_analytic":scalar(logdet[0]),"logdet_autograd":scalar(logdet_numeric),
       "density_z":scalar(logpz.exp()),"density_x":scalar((logpz+logdet[0]).exp()),
       "scale":2*math.exp(.2)}
    result={"steps":steps,"seed":42,"speakers":4,"training_examples_per_speaker":4096,
        "parameters":sum(p.numel() for p in model.parameters()),"true_parameters":values,
        "learned_parameters":model.params.detach().tolist(),"history":history,
        "validation_nll_true":scalar(nll_true),"validation_nll_learned":scalar(nll_model),
        "test_source":0,"test_target":3,"test_examples":len(z),
        "paired_conversion_mse":scalar((converted-target).square().mean()),
        "copy_source_mse":scalar((source-target).square().mean()),
        "latent_mse":scalar((recovered-z).square().mean()),
        "same_condition_roundtrip_max":scalar((same-source).abs().max()),
        "conversion_roundtrip_max":scalar((roundtrip-source).abs().max()),
        "hand_example":hand_result}
    torch.save(model.state_dict(),OUT/"conditional-flow.pt")
    np.savez(OUT/"flow-examples.npz",source=source.numpy(),target=target.numpy(),converted=converted.numpy(),latent=z.numpy(),recovered=recovered.numpy())
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout="constrained")
    color=z[:,0].numpy()
    for ax,arr,title in zip(axes,[source,target,converted],["Source speaker 0","Desired speaker 3","Learned conversion 0 to 3"]):
        arr=arr.numpy();sc=ax.scatter(arr[:350,0],arr[:350,1],c=color[:350],cmap="viridis",s=13,alpha=.65)
        ax.set(title=title,xlabel="Feature 1",ylabel="Feature 2")
    fig.colorbar(sc,ax=axes.ravel().tolist(),label="Underlying content z1",shrink=.8)
    savefig(fig,"05-conditional-flow-conversion.png")
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    axes[0].plot([h["step"] for h in history],[h["nll"] for h in history],color=COL["plus"])
    axes[0].axhline(scalar(truth.nll(data,labels)),ls="--",color=COL["true"],label="True model on training data")
    axes[0].set(title="Conditional likelihood training",xlabel="Training step",ylabel="NLL per 2D sample");axes[0].legend(fontsize=9)
    errors=model.params.detach().cpu().numpy()-np.array(values)
    im=axes[1].imshow(errors,cmap="coolwarm",vmin=-.15,vmax=.15,aspect="auto")
    axes[1].set(xticks=range(5),xticklabels=["mu","a","b","c","d"],yticks=range(4),yticklabels=["0","1","2","3"],title="Learned minus true parameter",ylabel="Speaker")
    for i in range(4):
        for j in range(5):axes[1].text(j,i,f"{errors[i,j]:+.3f}",ha="center",va="center",fontsize=9)
    fig.colorbar(im,ax=axes[1]);fig.tight_layout();savefig(fig,"06-flow-training.png")
    return result

def run(cycle_steps=2000,flow_steps=1200):
    started=time.time();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    result={"experiment":"voice-conversion-cyclegan-2020","runtime":{"torch":torch.__version__,"numpy":np.__version__,"device":"cpu"},
       "exact_cycles":exact_cycles()}
    result["trained_cycles"]=[train_cycle(1,cycle_steps),train_cycle(-1,cycle_steps)]
    plot_cycles(result["trained_cycles"])
    result["patcher"]=patcher_step()
    result["conditioning"]=source_target_condition()
    result["flow"]=train_flow(flow_steps)
    result["elapsed_seconds"]=time.time()-started
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cycle-steps",type=int,default=2000);p.add_argument("--flow-steps",type=int,default=1200)
    a=p.parse_args();r=run(a.cycle_steps,a.flow_steps)
    print(json.dumps({"cycles":[x["metrics"] for x in r["trained_cycles"]],
       "patcher":r["patcher"],"flow":{k:v for k,v in r["flow"].items() if k not in ("history","true_parameters","learned_parameters")},"elapsed_seconds":r["elapsed_seconds"]},indent=2),flush=True)
