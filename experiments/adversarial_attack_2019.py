"""Companion to Hung-yi Lee's eight 2019 Attack ML Models videos."""
from pathlib import Path
import gzip,struct,json,csv,time,copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/results/adversarial-attack-2019"
FIG=ROOT/"assets/experiments/adversarial-attack-2019"
DATA=ROOT/"sources/data/mnist"
torch.set_num_threads(2)
SEED=2019

def read_images(name):
    with gzip.open(DATA/name,"rb") as f:
        magic,n,h,w=struct.unpack(">IIII",f.read(16))
        return torch.from_numpy(np.frombuffer(f.read(),dtype=np.uint8).copy().reshape(n,1,h,w)).float()/255
def read_labels(name):
    with gzip.open(DATA/name,"rb") as f:
        magic,n=struct.unpack(">II",f.read(8))
        return torch.from_numpy(np.frombuffer(f.read(),dtype=np.uint8).copy()).long()

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(784,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    def forward(self,x):return self.net(x)
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(12,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),
            nn.Linear(24*7*7,64),nn.ReLU(),nn.Linear(64,10))
    def forward(self,x):return self.net(x)
class Smooth(nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,x):return self.model(F.avg_pool2d(x,3,stride=1,padding=1,count_include_pad=False))

def attack(model,x,y,eps=.2,steps=20,alpha=.02,restarts=2,target=None,seed=0):
    """Maximize CE_true, or CE_true - CE_target for the lecture's targeted loss."""
    model.eval()
    rng=torch.Generator().manual_seed(seed)
    def objective(logits):
        loss=F.cross_entropy(logits,y,reduction="none")
        if target is not None:loss=loss-F.cross_entropy(logits,target,reduction="none")
        return loss
    best=x.clone()
    with torch.no_grad():best_loss=objective(model(best))
    for restart in range(restarts):
        delta=(torch.rand(x.shape,generator=rng)*2-1)*eps if steps>1 else torch.zeros_like(x)
        candidate=(x+delta).clamp(0,1)
        for step in range(steps):
            candidate=candidate.detach().requires_grad_(True)
            loss=objective(model(candidate))
            grad=torch.autograd.grad(loss.sum(),candidate)[0]
            candidate=candidate.detach()+alpha*grad.sign()
            candidate=torch.maximum(torch.minimum(candidate,x+eps),x-eps).clamp(0,1)
            with torch.no_grad():
                values=objective(model(candidate));improved=values>best_loss
                best[improved]=candidate[improved];best_loss=torch.maximum(best_loss,values)
    return best.detach()

def fit(model,x,y,epochs,label,adversarial=False,seed=SEED):
    model.train();opt=torch.optim.Adam(model.parameters(),lr=.001)
    gen=torch.Generator().manual_seed(seed)
    history=[]
    for epoch in range(epochs):
        order=torch.randperm(len(x),generator=gen);total=0.;correct=0
        for ids in order.split(128):
            xb,yb=x[ids],y[ids]
            if adversarial:
                adv=attack(model,xb,yb,steps=5,alpha=.05,restarts=1,seed=seed+epoch*1000+int(ids[0]))
                model.train();logits=model(xb)
                loss=.5*F.cross_entropy(logits,yb)+.5*F.cross_entropy(model(adv),yb)
            else:
                logits=model(xb);loss=F.cross_entropy(logits,yb)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            total+=float(loss.detach())*len(ids);correct+=int((logits.argmax(1)==yb).sum())
        row={"epoch":epoch+1,"loss":total/len(x),"training_clean_accuracy":correct/len(x)}
        history.append(row);print(json.dumps({"fit":label,**row}),flush=True)
    model.eval();return history

@torch.no_grad()
def predictions(model,x):
    return torch.cat([model(b).argmax(1) for b in x.split(128)])
def metrics(model,x,y,clean_x=None,target=None):
    pred=predictions(model,x)
    result={"n":len(y),"correct":int((pred==y).sum()),"accuracy":float((pred==y).float().mean())}
    if clean_x is not None:
        was=predictions(model,clean_x)==y
        result.update(clean_correct=int(was.sum()),flipped_among_clean_correct=int((was&(pred!=y)).sum()),
            conditional_attack_success=float((was&(pred!=y)).sum()/was.sum()))
        result["max_Linf"]=float((x-clean_x).abs().amax())
        result["mean_L2"]=float((x-clean_x).flatten(1).norm(dim=1).mean())
    if target is not None:result["target_hits"]=int((pred==target).sum());result["target_hit_rate"]=float((pred==target).float().mean())
    return result

def geometry():
    eps=.2;x0=np.array([.5,.5]);z=np.array([.95,.1]);g=np.array([-3.,2.])
    d=z-x0;ball=x0+d*min(1,eps/np.linalg.norm(d));box=np.clip(z,x0-eps,x0+eps)
    fgsm=x0-eps*np.sign(g)
    a=np.zeros(12);a[0]=np.sqrt(.12);b=np.full(12,.1)
    record={"eps":eps,"x0":x0.tolist(),"outside":z.tolist(),"L2_projection":ball.tolist(),"Linf_projection":box.tolist(),
        "descent_gradient":g.tolist(),"FGSM_minimize_L":fgsm.tolist(),"linear_loss_change":float(g@(fgsm-x0)),
        "same_L2":[{"L2":float(np.linalg.norm(t)),"Linf":float(np.max(abs(t))),"squared_L2":float(t@t)} for t in [a,b]]}
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    t=np.linspace(0,2*np.pi,200);axs[0].plot(x0[0]+eps*np.cos(t),x0[1]+eps*np.sin(t),label="L2 ball")
    axs[0].plot([.3,.7,.7,.3,.3],[.3,.3,.7,.7,.3],label="L-infinity box")
    for p,name in [(x0,"original"),(z,"outside"),(ball,"L2 projection"),(box,"box projection")]:
        axs[0].scatter(*p);axs[0].annotate(name,p,xytext=(4,4),textcoords="offset points",fontsize=8)
    axs[0].set(xlim=(.1,1.1),ylim=(-.1,.9),aspect="equal",xlabel="pixel 1",ylabel="pixel 2");axs[0].legend(fontsize=8)
    axs[1].bar(np.arange(12)-.18,a,.36,label="one channel");axs[1].bar(np.arange(12)+.18,b,.36,label="all 12 channels")
    axs[1].set(xlabel="4 RGB pixels flattened",ylabel="perturbation",title="Equal L2, different maximum change");axs[1].legend()
    fig.savefig(FIG/"norms-and-projection.png",dpi=150);plt.close(fig)
    return record

def universal(model,x,y):
    delta=torch.zeros_like(x[:1]);history=[]
    for epoch in range(10):
        for start in range(0,1024,128):
            d=delta.detach().requires_grad_(True)
            loss=F.cross_entropy(model((x[start:start+128]+d).clamp(0,1)),y[start:start+128])
            grad=torch.autograd.grad(loss,d)[0]
            delta=(d.detach()+.025*grad.sign()).clamp(-.2,.2)
        history.append({"epoch":epoch+1,"training_accuracy":float((predictions(model,(x[:1024]+delta).clamp(0,1))==y[:1024]).float().mean())})
    return delta,history

def quantized_example():
    x=torch.tensor([.6],requires_grad=True)
    def logits(v):
        q=torch.round(4*v)/4
        return torch.stack((.5-q,q-.5),dim=-1)
    y=torch.zeros(1,dtype=torch.long)
    loss=F.cross_entropy(logits(x),y);gradient=torch.autograd.grad(loss,x)[0]
    grid=torch.linspace(.5,.7,41)
    with torch.no_grad():
        grid_loss=F.cross_entropy(logits(grid),y.expand(41),reduction="none");idx=grid_loss.argmax()
    return {"x":.6,"eps":.1,"gradient":float(gradient[0]),"clean_label":int(logits(x).argmax(1)),
        "grid_maximizer":float(grid[idx]),"grid_label":int(logits(grid[idx:idx+1]).argmax(1)),
        "grid_loss":float(grid_loss[idx]),"grid_points":41}

def epsilon_sweep(model,tx,ty):
    rows=[]
    for eps in [.025,.05,.1,.15,.2]:
        fg=attack(model,tx,ty,eps=eps,steps=1,alpha=eps,restarts=1)
        alpha=min(.02,eps/4)
        pg=attack(model,tx,ty,eps=eps,steps=20,alpha=alpha,restarts=2,seed=61)
        rows.append({"epsilon":eps,"PGD_step_size":alpha,
            "FGSM":metrics(model,fg,ty,tx),"PGD":metrics(model,pg,ty,tx)})
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    ax.plot([r["epsilon"] for r in rows],[100*r["FGSM"]["accuracy"] for r in rows],"o-",label="FGSM, one step")
    ax.plot([r["epsilon"] for r in rows],[100*r["PGD"]["accuracy"] for r in rows],"s-",label="PGD, 20 steps x 2 restarts")
    ax.axhline(100*metrics(model,tx,ty)["accuracy"],color="gray",linestyle="--",label="Clean")
    ax.set(xlabel="Maximum raw-pixel change (L-infinity epsilon)",ylabel="Accuracy on the same 512 test images (%)",ylim=(-3,103),title="Same trained MLP, increasing perturbation budget")
    ax.legend()
    fig.savefig(FIG/"epsilon-sweep.png",dpi=150);plt.close(fig)
    return rows

def main():
    start=time.monotonic();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED);np.random.seed(SEED)
    train_x=read_images("train-images-idx3-ubyte.gz");train_y=read_labels("train-labels-idx1-ubyte.gz")
    all_test_x=read_images("t10k-images-idx3-ubyte.gz");all_test_y=read_labels("t10k-labels-idx1-ubyte.gz")
    gen=torch.Generator().manual_seed(SEED);train_idx=torch.randperm(len(train_x),generator=gen)
    test_idx=torch.randperm(len(all_test_x),generator=gen)[:512]
    x,y=train_x[train_idx[:8000]],train_y[train_idx[:8000]]
    calib_x,calib_y=train_x[train_idx[8000:8512]],train_y[train_idx[8000:8512]]
    tx,ty=all_test_x[test_idx],all_test_y[test_idx]
    mlp=MLP();cnn=CNN()
    histories={"mlp":fit(mlp,x,y,6,"mlp"),"cnn":fit(cnn,x,y,6,"cnn")}
    clean_extra=copy.deepcopy(mlp);robust=copy.deepcopy(mlp)
    histories["clean_extra"]=fit(clean_extra,x,y,3,"clean_extra",seed=2020)
    histories["robust"]=fit(robust,x,y,3,"robust",True,seed=2020)
    models={"MLP":mlp,"CNN":cnn,"MLP + 3 clean epochs":clean_extra,"MLP + 3 adversarial epochs":robust}
    epsilon=.2;target=(ty+1)%10
    fg=attack(mlp,tx,ty,steps=1,alpha=epsilon,restarts=1)
    pg=attack(mlp,tx,ty)
    targeted=attack(mlp,tx,ty,steps=30,alpha=.02,restarts=2,target=target)
    random=(tx+(torch.rand(tx.shape,generator=torch.Generator().manual_seed(2021))*2-1)*epsilon).clamp(0,1)
    delta,universal_history=universal(mlp,x,y);ux=(tx+delta).clamp(0,1)
    methods={"Clean":tx,"Random uniform":random,"FGSM":fg,"PGD 20 x 2":pg,"Targeted 30 x 2":targeted,"Shared perturbation":ux}
    attacks={name:metrics(mlp,a,ty,tx,target if name.startswith("Targeted") else None) for name,a in methods.items()}
    transfer={}
    for source,model in [("MLP",mlp),("CNN",cnn)]:
        crafted=pg if source=="MLP" else attack(model,tx,ty,seed=31)
        transfer[source]={dest:metrics(other,crafted,ty,tx) for dest,other in [("MLP",mlp),("CNN",cnn)]}
    defenses={}
    for name,model in models.items():
        adv=attack(model,tx,ty,seed=41)
        defenses[name]={"clean":metrics(model,tx,ty),"adaptive_PGD":metrics(model,adv,ty,tx)}
    smooth=Smooth(mlp).eval()
    adaptive=attack(smooth,tx,ty,seed=51)
    smoothing={"clean":metrics(smooth,tx,ty),"nonadaptive":metrics(smooth,pg,ty,tx),"adaptive":metrics(smooth,adaptive,ty,tx)}
    def squeeze_score(a):
        with torch.no_grad():
            base=mlp(a).softmax(1);rounded=mlp(torch.round(a*7)/7).softmax(1)
            blurred=smooth(a).softmax(1)
            return torch.maximum((base-rounded).abs().sum(1),(base-blurred).abs().sum(1))
    threshold=float(torch.quantile(squeeze_score(calib_x),.95))
    detection={"calibration_n":512,"threshold_quantile":.95,"threshold":threshold,
        "test_false_positives":int((squeeze_score(tx)>threshold).sum()),
        "test_attacked_flagged":int((squeeze_score(pg)>threshold).sum()),"test_n":512}
    record={"seed":SEED,"torch":torch.__version__,"train_n":8000,"calibration_n":512,"test_n":512,
        "test_original_indices":test_idx.tolist(),"test_class_counts":torch.bincount(ty,minlength=10).tolist(),
        "pixel_range":[0,1],"epsilon":epsilon,"PGD":{"steps":20,"step_size":.02,"restarts":2,"best_of_all_iterates":True},
        "histories":histories,"attack_results":attacks,"transfer":transfer,"defenses":defenses,"smoothing":smoothing,
        "feature_squeezing":detection,"universal":{"epochs":10,"batches_per_epoch":8,"train_n":1024,"max_abs":float(delta.abs().max()),
            "history":universal_history,"transfer":{name:metrics(m,ux,ty,tx) for name,m in [("MLP",mlp),("CNN",cnn)]}},
        "geometry":geometry(),"quantization":quantized_example()}
    with open(OUT/"predictions.csv","w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f);writer.writerow(["original_test_index","true_label"]+list(methods))
        preds=[predictions(mlp,a).tolist() for a in methods.values()]
        writer.writerows([int(test_idx[i]),int(ty[i])]+[p[i] for p in preds] for i in range(len(ty)))
    for name,model in [("mlp",mlp),("cnn",cnn),("mlp-clean-extra",clean_extra),("mlp-robust",robust)]:
        torch.save(model.state_dict(),OUT/(name+".pt"))
    torch.save({"delta":delta,"test_indices":test_idx},OUT/"shared-perturbation.pt")
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    names=list(attacks);values=[100*attacks[n]["accuracy"] for n in names]
    bars=ax.bar(names,values,color=["#20639b","#7e909a","#e8a03a","#e85742","#8b5fa6","#299b83"])
    ax.bar_label(bars,fmt="%.1f%%");ax.set(ylabel="Accuracy on 512 test images (%)",ylim=(0,105),title="Same MLP, same epsilon=0.2");ax.tick_params(axis="x",labelsize=8)
    fig.savefig(FIG/"attack-comparison.png",dpi=150);plt.close(fig)
    chosen=torch.where((predictions(mlp,tx)==ty)&(predictions(mlp,pg)!=ty))[0][:6]
    fig,axs=plt.subplots(len(chosen),5,figsize=(8,1.6*len(chosen)),layout="constrained",squeeze=False)
    show=[("Clean",tx),("FGSM",fg),("PGD",pg),("Shared",ux)]
    for row,i in enumerate(chosen):
        for col,(label,a) in enumerate(show):
            axs[row,col].imshow(a[i,0],cmap="gray",vmin=0,vmax=1);axs[row,col].set_title(f"{label}: {int(predictions(mlp,a[i:i+1])[0])}",fontsize=9);axs[row,col].axis("off")
        axs[row,4].imshow((pg[i,0]-tx[i,0]),cmap="RdBu_r",vmin=-epsilon,vmax=epsilon);axs[row,4].set_title("PGD delta [-.2,.2]",fontsize=8);axs[row,4].axis("off")
    fig.savefig(FIG/"attack-examples.png",dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    mat=np.array([[100*transfer[s][d]["accuracy"] for d in ["MLP","CNN"]] for s in ["MLP","CNN"]])
    axs[0].imshow(mat,cmap="Blues",vmin=0,vmax=100);axs[0].set(xticks=[0,1],xticklabels=["MLP","CNN"],yticks=[0,1],yticklabels=["MLP","CNN"],xlabel="Evaluated model",ylabel="Attack source",title="Remaining accuracy (%)")
    for i in range(2):
        for j in range(2):axs[0].text(j,i,f"{mat[i,j]:.1f}%",ha="center",va="center",color="black")
    vals=[100*smoothing[n]["accuracy"] for n in ["clean","nonadaptive","adaptive"]]
    bars=axs[1].bar(["Clean","Attack before filter","Attack through filter"],vals,color=["#20639b","#e8a03a","#e85742"])
    axs[1].bar_label(bars,fmt="%.1f%%");axs[1].set(ylim=(0,105),ylabel="Accuracy (%)",title="3x3 average filter + MLP");axs[1].tick_params(axis="x",labelsize=8)
    fig.savefig(FIG/"transfer-and-adaptive.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    positions=np.arange(4);clean=[100*defenses[n]["clean"]["accuracy"] for n in models];adv=[100*defenses[n]["adaptive_PGD"]["accuracy"] for n in models]
    a=ax.bar(positions-.18,clean,.36,label="Clean");b=ax.bar(positions+.18,adv,.36,label="Model-specific PGD")
    ax.bar_label(a,fmt="%.1f",fontsize=8);ax.bar_label(b,fmt="%.1f",fontsize=8)
    ax.set(xticks=positions,xticklabels=["MLP 6 epochs","CNN 6 epochs","MLP +3 clean","MLP +3 adversarial"],ylim=(0,110),ylabel="Accuracy (%)");ax.legend(loc="upper center",bbox_to_anchor=(.5,1.18),ncol=2)
    fig.savefig(FIG/"adversarial-training.png",dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    im=axs[0].imshow(delta[0,0],cmap="RdBu_r",vmin=-.2,vmax=.2);axs[0].set(title="One learned perturbation for all images");fig.colorbar(im,ax=axs[0],shrink=.75)
    for a,label in [(tx,"Clean test"),(pg,"PGD test")]:axs[1].hist(squeeze_score(a).numpy(),bins=25,alpha=.55,label=label)
    axs[1].axvline(threshold,color="black",linestyle="--",label="Calibration 95th percentile");axs[1].set(xlabel="Max probability L1 difference",ylabel="Test count",title="Feature squeezing score");axs[1].legend(fontsize=8)
    fig.savefig(FIG/"universal-and-detector.png",dpi=150);plt.close(fig)
    record["epsilon_sweep"]=epsilon_sweep(mlp,tx,ty)
    record["elapsed_seconds"]=time.monotonic()-start
    (OUT/"results.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in record.items() if k not in ["histories","test_original_indices"]},ensure_ascii=False),flush=True)
    return record
if __name__=="__main__":main()
