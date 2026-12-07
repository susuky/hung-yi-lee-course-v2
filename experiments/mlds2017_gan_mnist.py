"""Run the 2017 lecture's upsample-and-convolve GAN idea on actual MNIST.
Source architecture: https://github.com/osh/KerasGAN/blob/master/MNIST_CNN_GAN_v2.ipynb
This small CPU companion uses explicit optimizers and three alternative generator losses.
"""
from pathlib import Path
import argparse, copy, json, time, urllib.request
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.Sequential(nn.Linear(100, 32 * 14 * 14), nn.BatchNorm1d(32 * 14 * 14), nn.ReLU())
        self.image = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(32,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),
            nn.Conv2d(16,8,3,padding=1),nn.BatchNorm2d(8),nn.ReLU(),
            nn.Conv2d(8,1,1),nn.Sigmoid())
    def forward(self,z):
        return self.image(self.dense(z).reshape(-1,32,14,14))

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,32,5,stride=2,padding=2),nn.LeakyReLU(.2),nn.Dropout(.25),
            nn.Conv2d(32,64,5,stride=2,padding=2),nn.LeakyReLU(.2),nn.Dropout(.25),
            nn.Flatten(),nn.Linear(64*7*7,128),nn.LeakyReLU(.2),nn.Dropout(.25),nn.Linear(128,1))
    def forward(self,x):
        return self.net(x).flatten()

def image_grid(x,path,title,cols=8):
    a=x.detach().cpu().numpy()[:,0]
    rows=(len(a)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(cols,rows),squeeze=False)
    for i,ax in enumerate(axes.flat):
        ax.axis("off")
        if i<len(a):ax.imshow(a[i],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
    fig.suptitle(title,fontsize=12)
    fig.tight_layout(pad=.15,rect=(0,0,1,.94))
    fig.savefig(path,dpi=160);plt.close(fig)

def train_one(mode,initial_g,initial_d,data,fixed_z,args,out):
    torch.manual_seed(args.seed+1)
    kind = "non_saturating" if mode=="balanced" else mode
    balanced = mode=="balanced"
    g=Generator();d=Discriminator()
    g.load_state_dict(initial_g);d.load_state_dict(initial_d)
    og=torch.optim.Adam(g.parameters(),lr=(.0002 if balanced else .001),betas=(.5,.999))
    od=torch.optim.Adam(d.parameters(),lr=(.0002 if balanced else .0001),betas=(.5,.999))
    rows=[];snapshots=[];start=time.perf_counter()
    g.eval()
    with torch.no_grad():snapshots.append((0,g(fixed_z).clone()))
    freeze_check=None
    for step in range(1,args.steps+1):
        # D learns from an equally-sized real and generated group.
        for p in d.parameters():p.requires_grad_(True)
        d.train();g.train(balanced)
        real=data[torch.randint(len(data),(args.batch,))]
        with torch.no_grad():fake=g(torch.rand(args.batch,100))
        od.zero_grad(set_to_none=True)
        dr,df=d(real),d(fake)
        if kind=="least_squares":
            ld=.5*((dr-1).square().mean()+df.square().mean())
        else:
            ld=F.softplus(-dr).mean()+F.softplus(df).mean()
        ld.backward();od.step()

        # D weights stay fixed, while its input derivative reaches G.
        for p in d.parameters():p.requires_grad_(False)
        d.train(balanced);g.train()
        before=[p.detach().clone() for p in d.parameters()] if step==1 else None
        og.zero_grad(set_to_none=True)
        fake=g(torch.rand(args.batch,100));a=d(fake)
        if kind=="minimax":lg=-F.softplus(a).mean()
        elif kind=="non_saturating":lg=F.softplus(-a).mean()
        else:lg=.5*(a-1).square().mean()
        lg.backward()
        grad_norm=float(sum(p.grad.square().sum() for p in g.parameters() if p.grad is not None).sqrt())
        og.step()
        if step==1:
            freeze_check={"d_max_parameter_change":max(float((p-q).abs().max()) for p,q in zip(d.parameters(),before)),
                          "g_gradient_l2":grad_norm}
        if step==1 or step%50==0 or step==args.steps:
            with torch.no_grad():
                row={"step":step,"d_loss":float(ld),"g_loss":float(lg),"g_gradient_l2":grad_norm,
                     "real_raw_mean":float(dr.mean()),"fake_raw_mean":float(df.mean())}
                if kind!="least_squares":
                    row.update(real_probability=float(dr.sigmoid().mean()),fake_probability=float(df.sigmoid().mean()))
            rows.append(row)
            print(json.dumps({"mode":mode,**row,"elapsed_seconds":time.perf_counter()-start}),flush=True)
        if step in sorted(set([100,300,600,args.steps])):
            g.eval()
            with torch.no_grad():snapshots.append((step,g(fixed_z).clone()))
    g.eval();d.eval()
    with torch.no_grad():
        result=g(fixed_z)
        train_images=data[:64]
        # This is pixel spread, not a semantic quality score.
        pixel_spread=float(result.var(dim=0,unbiased=False).mean())
        mean_intensity=float(result.mean())
        same_source_reference=float(train_images.var(dim=0,unbiased=False).mean())
    image_grid(result,out/f"{mode}-final.png",f"{mode}: {args.steps} updates")
    fig,axes=plt.subplots(len(snapshots),8,figsize=(8,len(snapshots)*1.25),squeeze=False)
    for ri,(step,x) in enumerate(snapshots):
        for ci in range(8):
            axes[ri,ci].imshow(x[ci,0],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
            axes[ri,ci].set_xticks([]);axes[ri,ci].set_yticks([])
            if ci==0:axes[ri,ci].set_ylabel(str(step),rotation=0,labelpad=18)
    fig.suptitle(f"{mode}: same eight latent inputs",fontsize=12)
    fig.tight_layout();fig.savefig(out/f"{mode}-progress.png",dpi=160);plt.close(fig)
    torch.save({"generator":g.state_dict(),"discriminator":d.state_dict(),"mode":mode,
                "seed":args.seed,"steps":args.steps},out/f"{mode}-weights.pt")
    return {"mode":mode,"elapsed_seconds":time.perf_counter()-start,"history":rows,"freeze_check":freeze_check,
            "fixed_64_pixel_variance_mean":pixel_spread,"fixed_64_mean_intensity":mean_intensity,
            "first_64_real_pixel_variance_mean":same_source_reference}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path(".qa/datasets/mlds2017gan/mnist.npz"))
    p.add_argument("--out",type=Path,default=Path("experiments/mlds2017-gan-mnist-results"))
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--modes",nargs="+",choices=["minimax","non_saturating","least_squares","balanced"],default=["minimax","non_saturating","least_squares"])
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,default=20170421)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    if not args.data.exists():
        args.data.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(DATA_URL,timeout=90) as r:args.data.write_bytes(r.read())
    raw=np.load(args.data)
    idx=np.random.default_rng(args.seed).permutation(len(raw["x_train"]))[:8000]
    data=torch.from_numpy(raw["x_train"][idx].copy()).unsqueeze(1).float()/255
    np.savez_compressed(args.out/"training-selection.npz",indices=idx,labels=raw["y_train"][idx])
    torch.manual_seed(args.seed)
    g,d=Generator(),Discriminator()
    initial_g,initial_d=copy.deepcopy(g.state_dict()),copy.deepcopy(d.state_dict())
    fixed_z=torch.rand(64,100)
    np.save(args.out/"fixed-latents.npy",fixed_z.numpy())
    image_grid(data[:64],args.out/"real-training-examples.png","MNIST: first 64 selected training images")
    res={"data_url":DATA_URL,"data_shape":list(data.shape),"training_counts":np.bincount(raw["y_train"][idx],minlength=10).tolist(),
         "seed":args.seed,"updates_per_mode":args.steps,"batch_size":args.batch,"torch_version":torch.__version__,
         "numpy_version":np.__version__,"g_parameters":sum(p.numel() for p in g.parameters()),
         "d_parameters":sum(p.numel() for p in d.parameters()),
         "architecture_note":"G: 100 -> 32x14x14 -> upsample -> conv16 -> conv8 -> 1; D: conv32/64 -> dense128 -> one raw output.",
         "protocol":"Same initial weights, real-image subset, fixed preview latents and per-run RNG seed. G Adam .001; D Adam .0001; beta1 .5. 1 D step then 1 G step. For the first three modes D eval while updating G; G eval while drawing D negatives. balanced uses non-saturating loss, both Adam learning rates .0002, and train mode for both nets during both updates.",
         "runs":[]}
    for mode in args.modes:
        res["runs"].append(train_one(mode,initial_g,initial_d,data,fixed_z,args,args.out))
        (args.out/"results.json").write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8")
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for run in res["runs"]:
        h=run["history"];steps=[r["step"] for r in h]
        axes[0].plot(steps,[r["d_loss"] for r in h],label=run["mode"])
        axes[1].plot(steps,[r["g_loss"] for r in h],label=run["mode"])
        axes[2].plot(steps,[r["g_gradient_l2"] for r in h],label=run["mode"])
    for ax,title in zip(axes,["D objective (different definitions)","G objective (different definitions)","G parameter-gradient L2"]):
        ax.set_title(title);ax.set_xlabel("Updates");ax.grid(alpha=.2)
    axes[2].set_yscale("log");axes[0].legend()
    fig.tight_layout();fig.savefig(args.out/"training-curves.png",dpi=160);plt.close(fig)
    print(json.dumps({"complete":True,"runs":len(res["runs"]),"out":str(args.out)},ensure_ascii=False),flush=True)

if __name__=="__main__":main()
