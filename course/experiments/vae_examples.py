"""VAE examples: exact ELBO, one sampled update, and two MNIST training runs."""
from __future__ import annotations
import gzip, json, math, struct, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/vae"
FIG = ROOT / "assets/experiments/vae"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
SEED, TRAIN_COUNT, VALID_COUNT, EPOCHS, BATCH = 20261111, 12000, 2000, 16, 128

def exact_examples():
    joint = np.array([.48, .08])
    evidence = float(joint.sum())
    posterior = joint / evidence
    prior = np.array([.6, .4])
    conditional = np.array([.8, .2])
    elbo_rows = []
    for qa in [.6, .75, 6/7]:
        q = np.array([qa, 1-qa])
        recon = float((q*np.log(conditional)).sum())
        kl_prior = float((q*np.log(q/prior)).sum())
        elbo = recon-kl_prior
        kl_posterior = float((q*np.log(q/posterior)).sum())
        elbo_rows.append(dict(q_a=qa, reconstruction_log_likelihood=recon,
                              kl_to_prior=kl_prior, elbo=elbo,
                              log_evidence=math.log(evidence), gap=kl_posterior))
    mu = torch.tensor(1., dtype=torch.float64, requires_grad=True)
    logvar = torch.tensor(math.log(.25), dtype=torch.float64, requires_grad=True)
    weight = torch.tensor(.6, dtype=torch.float64, requires_grad=True)
    bias = torch.tensor(-.2, dtype=torch.float64, requires_grad=True)
    epsilon = -.4
    z = mu + torch.exp(.5*logvar)*epsilon
    logit = weight*z+bias
    recon = F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit))
    kl = .5*(mu.square()+logvar.exp()-1-logvar)
    loss = recon+kl
    loss.backward()
    probability = float(torch.sigmoid(logit).detach())
    dz = .6*(probability-1)
    manual = dict(mu=dz+1, logvar=dz*(-.1)-.375,
                  weight=(probability-1)*.8, bias=probability-1)
    autograd = dict(mu=float(mu.grad), logvar=float(logvar.grad),
                    weight=float(weight.grad), bias=float(bias.grad))
    return dict(discrete_elbo=dict(prior=prior.tolist(), joint=joint.tolist(),
                    evidence=evidence, posterior=posterior.tolist(), rows=elbo_rows),
                one_sample=dict(mu=1, variance=.25, logvar=math.log(.25),
                    epsilon=epsilon, z=float(z.detach()), decoder_weight=.6,
                    decoder_bias=-.2, logit=float(logit.detach()),
                    probability=probability, reconstruction_nll=float(recon.detach()),
                    kl=float(kl.detach()), total=float(loss.detach()),
                    manual_gradients=manual, autograd_gradients=autograd,
                    learning_rate=.1,
                    next_parameters={name:value-.1*manual[name] for name,value in
                         dict(mu=1,logvar=math.log(.25),weight=.6,bias=-.2).items()}),
                reduction_example=dict(reconstruction_sum=120, kl_sum=4,
                    proper_total=124, pixel_mean_total=120/784+4,
                    equivalent_beta=784))

def load_mnist(prefix):
    folder=ROOT/"sources/data/mnist"
    image_bytes=gzip.open(folder/(prefix+"-images-idx3-ubyte.gz"),"rb").read()
    label_bytes=gzip.open(folder/(prefix+"-labels-idx1-ubyte.gz"),"rb").read()
    _,count,rows,columns=struct.unpack(">4I",image_bytes[:16])
    pixels=np.frombuffer(image_bytes,dtype=np.uint8,offset=16).copy().reshape(count,rows*columns)
    labels=np.frombuffer(label_bytes,dtype=np.uint8,offset=8).copy()
    return torch.from_numpy((pixels>127).astype(np.float32)), torch.from_numpy(labels.astype(np.int64))

class TinyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(784,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU())
        self.mu=nn.Linear(64,2)
        self.logvar=nn.Linear(64,2)
        self.decoder=nn.Sequential(nn.Linear(2,64),nn.ReLU(),nn.Linear(64,128),nn.ReLU(),nn.Linear(128,784))
    def encode(self,x):
        h=self.encoder(x)
        return self.mu(h),self.logvar(h)
    def forward(self,x):
        mu,logvar=self.encode(x)
        z=mu+torch.exp(.5*logvar)*torch.randn_like(mu)
        return self.decoder(z),mu,logvar

def losses(logits,x,mu,logvar):
    reconstruction=F.binary_cross_entropy_with_logits(logits,x,reduction="none").sum(dim=1)
    kl=.5*(mu.square()+logvar.exp()-1-logvar).sum(dim=1)
    return reconstruction,kl

@torch.inference_mode()
def monitor(model,x):
    model.eval()
    generator=torch.Generator().manual_seed(404)
    reconstruction_sum=0.
    kl_sum=0.
    for batch in x.split(256):
        mu,logvar=model.encode(batch)
        kl=.5*(mu.square()+logvar.exp()-1-logvar).sum(dim=1)
        kl_sum+=float(kl.sum())
        for _ in range(4):
            epsilon=torch.randn(mu.shape,generator=generator)
            logits=model.decoder(mu+(.5*logvar).exp()*epsilon)
            reconstruction_sum+=float(F.binary_cross_entropy_with_logits(logits,batch,reduction="sum"))/4
    return dict(reconstruction_nll=reconstruction_sum/len(x),
                kl=kl_sum/len(x),negative_elbo=(reconstruction_sum+kl_sum)/len(x))

def train_run(beta,train,valid):
    torch.manual_seed(SEED)
    model=TinyVAE()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    history=[dict(epoch=0,step=0,monitor=monitor(model,valid))]
    step=0
    began=time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        model.train()
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(SEED+epoch))
        sum_reconstruction=sum_kl=0.
        for indices in order.split(BATCH):
            x=train[indices]
            logits,mu,logvar=model(x)
            reconstruction,kl=losses(logits,x,mu,logvar)
            loss=(reconstruction+beta*kl).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sum_reconstruction+=float(reconstruction.detach().sum())
            sum_kl+=float(kl.detach().sum())
            step+=1
        row=dict(epoch=epoch,step=step,
                 training_reconstruction_nll=sum_reconstruction/len(train),
                 training_kl=sum_kl/len(train),monitor=monitor(model,valid))
        history.append(row)
        if epoch%4==0:
            print(json.dumps(dict(beta=beta,**row),ensure_ascii=False),flush=True)
    elapsed=time.perf_counter()-began
    checkpoint=OUT/f"beta-{beta}.pt"
    torch.save(dict(state_dict=model.state_dict(),beta=beta,seed=SEED,epochs=EPOCHS),checkpoint)
    return model,dict(beta=beta,parameters=sum(p.numel() for p in model.parameters()),
                      steps=step,elapsed_seconds=elapsed,history=history,
                      checkpoint=checkpoint.relative_to(ROOT).as_posix())

def image_grid(ax,images,rows,columns,title):
    images=np.asarray(images).reshape(rows,columns,28,28)
    grid=images.transpose(0,2,1,3).reshape(rows*28,columns*28)
    ax.imshow(grid,cmap="gray",vmin=0,vmax=1)
    ax.set_title(title,fontsize=12)
    ax.set_xticks([]);ax.set_yticks([])

def make_figures(models,runs,test,test_labels):
    paths=[]
    def save(fig,name):
        path=FIG/name
        fig.savefig(path,dpi=150,bbox_inches="tight",facecolor="white")
        plt.close(fig)
        paths.append(path.relative_to(ROOT).as_posix())
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for beta in [0,1]:
        history=runs[str(beta)]["history"]
        epochs=[r["epoch"] for r in history]
        axes[0].plot(epochs,[r["monitor"]["reconstruction_nll"] for r in history],label=f"beta = {beta}")
        axes[1].plot(epochs,[r["monitor"]["kl"] for r in history],label=f"beta = {beta}")
    for ax in axes:ax.set_xlabel("Epoch");ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel("Nats per image");axes[0].set_title("Held-out reconstruction NLL")
    axes[1].set_ylabel("Nats per image");axes[1].set_title("Held-out KL to the prior")
    fig.tight_layout();save(fig,"training-curves.png")
    chosen=[int((test_labels==digit).nonzero()[0,0]) for digit in range(10)]
    original=test[chosen]
    prior=torch.randn(100,2,generator=torch.Generator().manual_seed(121))
    latent={}
    with torch.inference_mode():
        reconstructions={}
        samples={}
        for beta,model in models.items():
            model.eval()
            mu,logvar=model.encode(test[:1000])
            latent[str(beta)]=dict(mu=mu.numpy(),logvar=logvar.numpy())
            reconstructions[beta]=torch.sigmoid(model.decoder(model.encode(original)[0])).numpy()
            samples[beta]=torch.sigmoid(model.decoder(prior)).numpy()
    fig,axes=plt.subplots(3,1,figsize=(10,4))
    image_grid(axes[0],original,1,10,"Unseen test images, thresholded at 0.5")
    image_grid(axes[1],reconstructions[0],1,10,"beta = 0: decode the posterior mean")
    image_grid(axes[2],reconstructions[1],1,10,"beta = 1: decode the posterior mean")
    fig.tight_layout();save(fig,"heldout-reconstructions.png")
    fig,axes=plt.subplots(1,2,figsize=(8,4.5))
    for ax,beta in zip(axes,[0,1]):image_grid(ax,samples[beta],10,10,f"beta = {beta}: same 100 prior codes")
    fig.tight_layout();save(fig,"prior-samples.png")
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    means=np.concatenate([latent[str(b)]["mu"] for b in [0,1]])
    limits=[float(means.min())-.5,float(means.max())+.5]
    for ax,beta in zip(axes,[0,1]):
        mu=latent[str(beta)]["mu"]
        scatter=ax.scatter(mu[:,0],mu[:,1],c=test_labels[:1000].numpy(),cmap="tab10",vmin=-.5,vmax=9.5,s=8,alpha=.65)
        ax.add_patch(plt.Circle((0,0),2.4477468,fill=False,color="#242a35",linestyle="--",linewidth=1.4,zorder=5))
        ax.set(xlim=limits,ylim=limits,xlabel="Posterior mean: dimension 1",ylabel="Posterior mean: dimension 2",title=f"beta = {beta}")
        ax.set_aspect("equal")
    axes[1].set_ylabel("")
    fig.colorbar(scatter,ax=axes,ticks=range(10),label="Digit")
    save(fig,"latent-means.png")
    with torch.inference_mode():
        values=torch.linspace(-2,2,11)
        codes=torch.tensor([[float(a),float(b)] for b in values.flip(0) for a in values])
        grid=torch.sigmoid(models[1].decoder(codes)).numpy()
        start,end=models[1].encode(original[[3,8]])[0]
        coefficients=torch.linspace(0,1,9).unsqueeze(1)
        interpolation=torch.sigmoid(models[1].decoder((1-coefficients)*start+coefficients*end)).numpy()
        probabilities=torch.sigmoid(models[1].decoder(prior[:8]))
        draws=torch.bernoulli(probabilities,generator=torch.Generator().manual_seed(81))
    fig,ax=plt.subplots(figsize=(5.5,5.5))
    image_grid(ax,grid,11,11,"beta = 1: regular latent grid")
    ax.set_xticks([14,154,294],["-2","0","2"]);ax.set_yticks([14,154,294],["2","0","-2"])
    ax.set_xlabel("z1");ax.set_ylabel("z2")
    fig.tight_layout();save(fig,"latent-grid.png")
    fig,ax=plt.subplots(figsize=(10,2.0))
    image_grid(ax,interpolation,1,9,"beta = 1: decode interpolated posterior means (3 to 8)")
    ax.set_xticks([14,70,126,182,238],["0","0.25","0.5","0.75","1"])
    ax.set_xlabel("t")
    fig.tight_layout();save(fig,"interpolation.png")
    fig,axes=plt.subplots(2,1,figsize=(8,3))
    image_grid(axes[0],probabilities.numpy(),1,8,"Decoder probabilities")
    image_grid(axes[1],draws.numpy(),1,8,"Independent Bernoulli draws from those probabilities")
    fig.tight_layout();save(fig,"probability-and-sample.png")
    return paths,dict(test_indices=chosen,interpolation_digits=[3,8],
                      latent_mean_ranges={b:dict(min=float(v["mu"].min()),max=float(v["mu"].max()),
                        mean_posterior_variance=float(np.exp(v["logvar"]).mean()))
                        for b,v in latent.items()})

def main():
    result=dict(exact=exact_examples(),configuration=dict(seed=SEED,epochs=EPOCHS,batch=BATCH,
          train_count=TRAIN_COUNT,monitor_count=VALID_COUNT,latent_dimensions=2,
          pixel_rule="Original uint8 > 127 becomes 1; all other pixels become 0.",
          optimizer="Adam, learning rate 0.001",torch_version=torch.__version__,
          monitoring="4 fixed Gaussian draws per image, seed 404, pixel sum then image mean"))
    full,labels=load_mnist("train")
    order=np.random.default_rng(SEED).permutation(len(full))
    train=full[order[:TRAIN_COUNT]]
    valid=full[order[TRAIN_COUNT:TRAIN_COUNT+VALID_COUNT]]
    test,test_labels=load_mnist("t10k")
    result["dataset"]=dict(official_train_count=len(full),official_test_count=len(test),
       training_label_counts=np.bincount(labels[order[:TRAIN_COUNT]].numpy(),minlength=10).tolist(),
       split="First 12,000 and next 2,000 of a seed-controlled permutation of the official training split; test images used only after training.")
    models={};runs={}
    for beta in [0,1]:
        model,run=train_run(beta,train,valid)
        models[beta]=model;runs[str(beta)]=run
    result["runs"]=runs
    result["figures"],result["visuals"]=make_figures(models,runs,test,test_labels)
    path=OUT/"results.json"
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"results":path.relative_to(ROOT).as_posix(),"exact":result["exact"],
            "runs":{b:{k:v for k,v in run.items() if k!="history"}|{"final":run["history"][-1]["monitor"]} for b,run in runs.items()},
            "figures":result["figures"],"visuals":result["visuals"]},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":
    main()
