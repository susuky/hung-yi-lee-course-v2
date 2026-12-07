"""Executed CPU experiments for MLDS 2017 Improved GAN.
The fixed-generator study isolates parameter clipping versus gradient penalty.
The joint 8-Gaussian study follows the official toy data and loss, at width 64.
"""
from pathlib import Path
import argparse, copy, json, math, time
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)
CENTERS=torch.tensor([[1,0],[-1,0],[0,1],[0,-1],[1/math.sqrt(2),1/math.sqrt(2)],[1/math.sqrt(2),-1/math.sqrt(2)],[-1/math.sqrt(2),1/math.sqrt(2)],[-1/math.sqrt(2),-1/math.sqrt(2)]],dtype=torch.float32)*(2/1.414)
def real_batch(n,rng):
    return CENTERS[torch.randint(8,(n,),generator=rng)]+torch.randn(n,2,generator=rng)*(.02/1.414)
class MLP(nn.Module):
    def __init__(self,nout=1,width=64):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(2,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,nout))
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.kaiming_normal_(m.weight,nonlinearity="relu")
                nn.init.zeros_(m.bias)
        nn.init.xavier_normal_(self.layers[-1].weight)
    def forward(self,x):
        y=self.layers(x)
        return y[:,0] if y.shape[1]==1 else y
def gradient_penalty(d,real,fake,rng):
    alpha=torch.rand(len(real),1,generator=rng)
    mixed=(alpha*real+(1-alpha)*fake).requires_grad_(True)
    scores=d(mixed)
    grad=torch.autograd.grad(scores.sum(),mixed,create_graph=True)[0]
    norms=grad.norm(2,dim=1)
    return ((norms-1)**2).mean(),norms
def gradient_norms(d,x):
    x=x.detach().requires_grad_(True)
    return torch.autograd.grad(d(x).sum(),x)[0].norm(2,dim=1).detach()
def np_save(path,**arrays):
    np.savez_compressed(path,**{k:v.detach().numpy() if torch.is_tensor(v) else v for k,v in arrays.items()})
def fixed_study(steps=6000):
    torch.manual_seed(1731)
    initial=copy.deepcopy(MLP().state_dict())
    axis=np.linspace(-3,3,121,dtype=np.float32)
    xx,yy=np.meshgrid(axis,axis)
    grid=torch.from_numpy(np.c_[xx.ravel(),yy.ravel()].astype(np.float32))
    eval_rng=torch.Generator().manual_seed(6418)
    real=real_batch(4096,eval_rng)
    fake=real+torch.randn(4096,2,generator=eval_rng)
    alpha=torch.rand(4096,1,generator=eval_rng)
    interp=alpha*real+(1-alpha)*fake
    records={}
    plot_data={}
    for name,clip in [("clip_001",.01),("clip_01",.1),("gp_10",None)]:
        begin=time.perf_counter()
        d=MLP();d.load_state_dict(initial)
        opt=torch.optim.RMSprop(d.parameters(),lr=1e-4)
        batches=torch.Generator().manual_seed(9281)
        penalties=torch.Generator().manual_seed(1928)
        history=[]
        for step in range(1,steps+1):
            xr=real_batch(256,batches)
            xf=xr+torch.randn(256,2,generator=batches)
            opt.zero_grad(set_to_none=True)
            gap=d(xr).mean()-d(xf).mean()
            gp=gradient_penalty(d,xr,xf,penalties)[0] if clip is None else gap.new_zeros(())
            loss=-gap+10*gp
            loss.backward()
            opt.step()
            if clip is not None:
                with torch.no_grad():
                    for param in d.parameters():param.clamp_(-clip,clip)
            if step%250==0:
                history.append({"step":step,"gap":float(gap.detach()),"penalty":float(gp.detach()),"critic_loss":float(loss.detach())})
        with torch.no_grad():
            score_grid=d(grid).reshape(121,121).numpy()
            gap=float(d(real).mean()-d(fake).mean())
        norms=gradient_norms(d,interp).numpy()
        weights=torch.cat([p.detach().flatten() for p in d.parameters()]).numpy()
        record={"steps":steps,"batch_size":256,"optimizer":"RMSprop","learning_rate":1e-4,"clip":clip,"lambda_gp":10 if clip is None else 0,"eval_gap":gap,"gradient_norm_mean":float(norms.mean()),"gradient_norm_quantiles":np.quantile(norms,[0,.1,.5,.9,1]).tolist(),"fraction_parameters_at_clip":float(np.mean(np.isclose(np.abs(weights),clip,atol=1e-8))) if clip is not None else None,"parameter_count":sum(p.numel() for p in d.parameters()),"elapsed_seconds":time.perf_counter()-begin,"history":history}
        records[name]=record
        plot_data[name]={"surface":score_grid,"weights":weights,"norms":norms}
        torch.save(d.state_dict(),OUT/(name+"-critic.pt"))
        print(json.dumps({name:{k:v for k,v in record.items() if k!="history"}}),flush=True)
    fig,axs=plt.subplots(3,3,figsize=(14,12),constrained_layout=True)
    for j,(name,data) in enumerate(plot_data.items()):
        surface=data["surface"]
        axs[0,j].contour(xx,yy,surface-surface.mean(),levels=14,linewidths=.8)
        axs[0,j].scatter(fake[:700,0],fake[:700,1],s=3,c="#df7b43",alpha=.3,label="Fixed fake")
        axs[0,j].scatter(real[:400,0],real[:400,1],s=3,c="#17665b",alpha=.65,label="Real")
        axs[0,j].set(xlim=(-3,3),ylim=(-3,3),aspect="equal",title=name.replace("_"," "))
        axs[1,j].hist(data["weights"],bins=60,color="#365e91")
        axs[1,j].set(xlabel="Parameter value",ylabel="Count")
        axs[2,j].hist(data["norms"],bins=50,color="#9e5a32")
        axs[2,j].axvline(1,color="#222",ls="--")
        axs[2,j].set(xlabel="Input gradient norm on held-out segments",ylabel="Count")
    axs[0,0].legend(fontsize=8)
    fig.suptitle("Same fixed generator, initialization, data batches and optimizer")
    fig.savefig(OUT/"fixed-critic-comparison.png",dpi=150);plt.close(fig)
    arrays={"axis":axis,"real":real,"fake":fake,"interpolates":interp}
    for n,v in plot_data.items():
        for k,val in v.items():arrays[n+"_"+k]=val
    np_save(OUT/"fixed-study.npz",**arrays)
    return records
def joint_study(steps=5000):
    begin=time.perf_counter()
    torch.manual_seed(4817)
    g=MLP(nout=2);d=MLP()
    og=torch.optim.Adam(g.parameters(),lr=1e-4,betas=(.5,.9))
    od=torch.optim.Adam(d.parameters(),lr=1e-4,betas=(.5,.9))
    batches=torch.Generator().manual_seed(3518)
    penalties=torch.Generator().manual_seed(9812)
    zrng=torch.Generator().manual_seed(8132)
    fixed_z=torch.randn(4096,2,generator=torch.Generator().manual_seed(9231))
    saves={};history=[]
    for step in range(1,steps+1):
        for p in d.parameters():p.requires_grad_(True)
        for _ in range(5):
            real=real_batch(256,batches)
            with torch.no_grad():fake=g(torch.randn(256,2,generator=zrng))
            od.zero_grad(set_to_none=True)
            gap=d(real).mean()-d(fake).mean()
            gp,_=gradient_penalty(d,real,fake,penalties)
            loss_d=-gap+.1*gp
            loss_d.backward();od.step()
        for p in d.parameters():p.requires_grad_(False)
        og.zero_grad(set_to_none=True)
        fake=g(torch.randn(256,2,generator=zrng))
        loss_g=-d(fake).mean()
        loss_g.backward();og.step()
        if step%250==0:
            row={"g_updates":step,"d_updates":step*5,"gap":float(gap.detach()),"gp":float(gp.detach()),"loss_d":float(loss_d.detach()),"loss_g":float(loss_g.detach())}
            history.append(row)
            print(json.dumps({"joint":row}),flush=True)
        if step in [0,500,1500,3000,5000] or step==steps:
            with torch.no_grad():saves[str(step)]=g(fixed_z).numpy()
    for p in d.parameters():p.requires_grad_(True)
    with torch.no_grad():
        generated=g(fixed_z)
        distances=torch.linalg.vector_norm(generated.double()[:,None,:]-CENTERS.double()[None,:,:],dim=2)
        nearest=distances.argmin(1)
        counts=torch.bincount(nearest,minlength=8)
        radius=distances.min(1).values
        within=radius<(.02/1.414*3)
        covered=torch.unique(nearest[within]).numel()
    fig,axs=plt.subplots(1,len(saves),figsize=(4*len(saves),4),constrained_layout=True)
    for ax,(step,samples) in zip(np.atleast_1d(axs),saves.items()):
        ax.scatter(samples[:,0],samples[:,1],s=3,alpha=.4,c="#c77931")
        ax.scatter(CENTERS[:,0],CENTERS[:,1],s=22,c="#126258",marker="x")
        ax.set(title=f"G updates: {step}",xlim=(-2.4,2.4),ylim=(-2.4,2.4),aspect="equal")
    fig.suptitle("Joint WGAN-GP: 8 Gaussian modes, width 64, lambda=0.1")
    fig.savefig(OUT/"joint-eight-gaussians.png",dpi=150);plt.close(fig)
    torch.save({"generator":g.state_dict(),"critic":d.state_dict()},OUT/"joint-models.pt")
    np_save(OUT/"joint-study.npz",centers=CENTERS,z=fixed_z,nearest=nearest,nearest_distance=radius,**{"samples_"+k:v for k,v in saves.items()})
    result={"g_updates":steps,"d_updates":steps*5,"width":64,"hidden_layers":3,"batch_size":256,"lambda_gp":.1,"adam_lr":.0001,"adam_betas":[.5,.9],"noise_dim":2,"training_seeds":[4817,3518,9812,8132],"source_data":"official gan_toy.py: centers radius 2, sigma .02, both divided by 1.414","evaluation_count":len(fixed_z),"nearest_mode_counts":counts.tolist(),"mode_coverage_within_3sigma":covered,"fraction_within_3sigma":float(within.float().mean()),"median_distance_to_nearest_center":float(torch.quantile(radius, .5)),"elapsed_seconds":time.perf_counter()-begin,"history":history}
    print(json.dumps({"joint_result":{k:v for k,v in result.items() if k!="history"}}),flush=True)
    return result
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fixed-steps",type=int,default=6000)
    parser.add_argument("--joint-steps",type=int,default=5000)
    args=parser.parse_args()
    result={"framework":{"torch":torch.__version__,"numpy":np.__version__,"device":"cpu","threads":2},"fixed":fixed_study(args.fixed_steps)}
    (OUT/"training-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    result["joint"]=joint_study(args.joint_steps)
    (OUT/"training-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__":main()
