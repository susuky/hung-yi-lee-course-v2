"""A DCGAN-style 28x28 MNIST companion with explicit G/D updates."""
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mlds2017_gan_mnist import image_grid

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.ConvTranspose2d(100,128,7,1,0,bias=False),nn.BatchNorm2d(128),nn.ReLU(),
            nn.ConvTranspose2d(128,64,4,2,1,bias=False),nn.BatchNorm2d(64),nn.ReLU(),
            nn.ConvTranspose2d(64,1,4,2,1,bias=False),nn.Tanh())
    def forward(self,z):return self.net(z)
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,64,4,2,1,bias=False),nn.LeakyReLU(.2),
            nn.Conv2d(64,128,4,2,1,bias=False),nn.BatchNorm2d(128),nn.LeakyReLU(.2),
            nn.Conv2d(128,1,7,1,0,bias=False))
    def forward(self,x):return self.net(x).flatten()
def initialize(module):
    if isinstance(module,(nn.Conv2d,nn.ConvTranspose2d)):nn.init.normal_(module.weight,0,.02)
    elif isinstance(module,nn.BatchNorm2d):
        nn.init.normal_(module.weight,1,.02);nn.init.zeros_(module.bias)
def train(data_path,out,steps=2400,seed=20170421,threads=2):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(threads);torch.manual_seed(seed)
    raw=np.load(data_path);idx=np.random.default_rng(seed).permutation(len(raw["x_train"]))[:8000]
    data=torch.from_numpy(raw["x_train"][idx].copy()).unsqueeze(1).float()/127.5-1
    g,d=Generator(),Discriminator();g.apply(initialize);d.apply(initialize)
    og=torch.optim.Adam(g.parameters(),lr=.0002,betas=(.5,.999))
    od=torch.optim.Adam(d.parameters(),lr=.0002,betas=(.5,.999))
    fixed=torch.randn(64,100,1,1);np.save(out/"fixed-latents.npy",fixed.numpy())
    g.eval()
    with torch.no_grad():snaps=[(0,(g(fixed).clone()+1)/2)]
    g.train();history=[];start=time.perf_counter();freeze=None
    for step in range(1,steps+1):
        for p in d.parameters():p.requires_grad_(True)
        od.zero_grad(set_to_none=True)
        real=data[torch.randint(len(data),(64,))]
        fake=g(torch.randn(64,100,1,1))
        dr=d(real);df=d(fake.detach())
        ld=F.softplus(-dr).mean()+F.softplus(df).mean()
        ld.backward();od.step()
        for p in d.parameters():p.requires_grad_(False)
        d_before=[p.detach().clone() for p in d.parameters()] if step==1 else None
        og.zero_grad(set_to_none=True);a=d(fake);lg=F.softplus(-a).mean()
        lg.backward();grad=float(sum(p.grad.square().sum() for p in g.parameters()).sqrt());og.step()
        if step==1:freeze={"d_weight_change":max(float((p-b).abs().max()) for p,b in zip(d.parameters(),d_before)),"g_gradient_l2":grad}
        if step==1 or step%100==0 or step==steps:
            row={"step":step,"d_loss":float(ld.detach()),"g_loss":float(lg.detach()),"g_gradient_l2":grad,
                "d_real":float(dr.detach().sigmoid().mean()),"d_fake_before_g":float(df.detach().sigmoid().mean())}
            history.append(row);print(json.dumps({**row,"seconds":time.perf_counter()-start}),flush=True)
        if step in {100,300,600,1200,steps}:
            g.eval()
            with torch.no_grad():snaps.append((step,(g(fixed).clone()+1)/2))
            g.train()
    g.eval()
    with torch.no_grad():final=(g(fixed)+1)/2
    image_grid(final,out/"dcgan-final.png",f"DCGAN-style MNIST: {steps} updates")
    fig,axes=plt.subplots(len(snaps),8,figsize=(8,len(snaps)*1.25),squeeze=False)
    for ri,(step,x) in enumerate(snaps):
        for ci in range(8):
            axes[ri,ci].imshow(x[ci,0],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
            axes[ri,ci].set_xticks([]);axes[ri,ci].set_yticks([])
            if ci==0:axes[ri,ci].set_ylabel(str(step),rotation=0,labelpad=18)
    fig.suptitle("Same eight Gaussian latent inputs");fig.tight_layout()
    fig.savefig(out/"dcgan-progress.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([x["step"] for x in history],[x["d_loss"] for x in history],label="D")
    axes[0].plot([x["step"] for x in history],[x["g_loss"] for x in history],label="G")
    axes[1].plot([x["step"] for x in history],[x["g_gradient_l2"] for x in history])
    axes[0].set_title("Training objectives");axes[1].set_title("G gradient L2")
    for ax in axes:ax.set_xlabel("Updates");ax.grid(alpha=.2)
    axes[0].legend();fig.tight_layout();fig.savefig(out/"dcgan-curves.png",dpi=160);plt.close(fig)
    result={"seed":seed,"steps":steps,"batch":64,"training_rows":len(data),"training_class_counts":np.bincount(raw["y_train"][idx],minlength=10).tolist(),
        "source":"MNIST x_train; official Keras npz download; first 8000 from fixed permutation",
        "g_parameters":sum(p.numel() for p in g.parameters()),"d_parameters":sum(p.numel() for p in d.parameters()),
        "normalization":"real /127.5-1; G tanh; G and D in train mode during updates; G eval for fixed previews",
        "architecture":"G 100x1x1 ->128x7x7 ->64x14x14 ->1x28x28. D reverses spatial sizes with 64 and128 channels.",
        "training":"Adam .0002 beta1 .5 beta2 .999; non-saturating G; one D and one G update; fresh real and z every step.",
        "freeze_check":freeze,"history":history,"elapsed_seconds":time.perf_counter()-start,
        "fixed64_pixel_variance_mean":float(final.var(dim=0,unbiased=False).mean())}
    torch.save({"generator":g.state_dict(),"discriminator":d.state_dict(),"seed":seed,"steps":steps},out/"dcgan-weights.pt")
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"complete":True,"elapsed_seconds":result["elapsed_seconds"]}),flush=True)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default=".qa/datasets/mlds2017gan/mnist.npz")
    p.add_argument("--out",default="experiments/mlds2017-dcgan-mnist-results");p.add_argument("--steps",type=int,default=2400)
    a=p.parse_args();train(a.data,a.out,a.steps)
