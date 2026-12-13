"""Inspect saved Capsule models and produce the accompanying figures. No training."""
from pathlib import Path
import json, numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train import MiniCaps, load_data, route, squash, SEEDS
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
FIG=ROOT.parents[1]/"assets"/"figures"/"capsule-2017"
FIG.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
plt.rcParams.update({"figure.dpi":140,"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
runs=json.loads((OUT/"runs.json").read_text())
summary={}
for mode in ["uniform","static","dynamic"]:
    rows=[r for r in runs if r["mode"]==mode and r["reconstruction"]]
    acc=np.array([r["test"]["accuracy"]*100 for r in rows])
    summary[mode]={"test_accuracy_percent":acc.tolist(),"mean_accuracy_percent":float(acc.mean()),"sample_sd_pp":float(acc.std(ddof=1)),
                   "mean_seconds":float(np.mean([r["seconds"] for r in rows])),"parameters":rows[0]["parameters"]}
x,y,xd,yd,xt,yt,split=load_data()
pred={}
for r in runs:
    z=np.load(OUT/(r["tag"]+"-predictions.npz"))
    pred[r["tag"]]=z["test_prediction"]
paired=[]
for seed in SEEDS:
    a=pred[f"uniform-seed{seed}"]==yt.numpy()
    b=pred[f"dynamic-seed{seed}"]==yt.numpy()
    paired.append({"seed":seed,"dynamic_correct_uniform_wrong":int((b&~a).sum()),"uniform_correct_dynamic_wrong":int((a&~b).sum()),
                   "both_wrong":int((~a&~b).sum()),"accuracy_gain_pp":float((b.mean()-a.mean())*100)})
def save(fig,name):
    fig.savefig(FIG/(name+".png"),bbox_inches="tight");plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4))
r=np.linspace(0,4,500)
ax.plot(r,r*r/(1+r*r),color="#087e8b",lw=2)
ax.scatter([0,0.5,1,2,3],[0,.2,.5,.8,.9],color="#d85a32")
ax.set(xlabel="Input norm r",ylabel="Output norm r² / (1 + r²)",ylim=(-.03,1.03),title="Squash preserves direction and changes length")
ax.grid(alpha=.18);save(fig,"squash-length")
votes=torch.tensor([[[[1.5,0.],[0.,.2]],[[1.2,.2],[.1,.2]],[[-.4,.1],[0.,1.4]]]],dtype=torch.float64)
vv,hist=route(votes,3,trace=True)
toy=[{k:t[0].detach().tolist() for k,t in h.items()} for h in hist]
fig,axes=plt.subplots(1,3,figsize=(10,3.4),sharey=True)
for n,(ax,h) in enumerate(zip(axes,hist),1):
    c=h["c"][0].numpy()
    ax.imshow(c,vmin=0,vmax=1,cmap="Blues",aspect="auto")
    for i in range(3):
        for j in range(2):ax.text(j,i,f"{c[i,j]:.4f}",ha="center",va="center",color="white" if c[i,j]>.65 else "black")
    ax.set(xticks=[0,1],xticklabels=["Parent A","Parent B"],yticks=[0,1,2],yticklabels=["Child 1","Child 2","Child 3"],title=f"Iteration {n}")
fig.suptitle("Each child divides its routing weight across parents")
fig.tight_layout();save(fig,"routing-toy")
grads=[]
for detach in [False,True]:
    z=votes.clone().requires_grad_()
    v=route(z,3,detach_intermediate=detach)
    obj=(v*torch.tensor([[[1.,-.2],[-.1,.8]]],dtype=z.dtype)).sum()
    obj.backward()
    grads.append({"detach":detach,"output":v.detach().tolist(),"objective":float(obj.detach()),"gradient":z.grad.tolist(),"norm":float(z.grad.norm())})
grad_difference=float(np.linalg.norm(np.array(grads[0]["gradient"])-np.array(grads[1]["gradient"])))
same=route(torch.tensor([[[[1.,0.],[1.,0.]],[[0.,1.],[0.,1.]]]],dtype=torch.float64),20,trace=True)[1][-1]["c"]
colors={"uniform":"#697386","static":"#d89019","dynamic":"#087e8b"}
fig,axes=plt.subplots(1,2,figsize=(11,4))
for mode in colors:
    a=[]
    for seed in SEEDS:
        h=json.loads((OUT/f"{mode}-seed{seed}-history.json").read_text())
        a.append([100*q["dev"]["accuracy"] for q in h])
    a=np.array(a);epochs=np.arange(1,a.shape[1]+1)
    axes[0].plot(epochs,a.mean(0),label=mode,color=colors[mode],lw=2)
    axes[0].fill_between(epochs,a.min(0),a.max(0),alpha=.12,color=colors[mode])
    axes[1].scatter([mode]*3,summary[mode]["test_accuracy_percent"],color=colors[mode],s=45)
    axes[1].plot([mode],[summary[mode]["mean_accuracy_percent"]],"k_",ms=20)
axes[0].set(xlabel="Epoch",ylabel="Development accuracy (%)",title="Mean and min–max across 3 seeds")
axes[1].set(ylabel="Test accuracy (%)",title="Each dot is a completed run")
axes[0].legend();axes[0].grid(alpha=.15);axes[1].grid(axis="y",alpha=.15)
fig.tight_layout();save(fig,"training-results")
fig,axes=plt.subplots(1,2,figsize=(10,4))
modes=list(colors)
axes[0].bar(modes,[summary[m]["mean_seconds"] for m in modes],color=[colors[m] for m in modes])
axes[0].set(ylabel="Wall time (seconds)",title="Mean for 20 epochs on this CPU")
for i,m in enumerate(modes):axes[0].text(i,summary[m]["mean_seconds"]+2,f'{summary[m]["mean_seconds"]:.1f}',ha="center")
axes[1].bar(modes,[summary[m]["parameters"] for m in modes],color=[colors[m] for m in modes])
axes[1].set(ylabel="Parameter count",title="Static logits add 2,880 parameters")
axes[1].ticklabel_format(style="plain",axis="y")
fig.tight_layout();save(fig,"cost")
seed=SEEDS[0]
cp=torch.load(ROOT/"weights"/f"dynamic-seed{seed}.pt",map_location="cpu",weights_only=True)
model=MiniCaps("dynamic");model.load_state_dict(cp["state_dict"]);model.eval()
with torch.no_grad():
    idx=torch.tensor([int((yt==k).nonzero()[0]) for k in range(10)])
    lengths,rt,v=model(xt[idx],yt[idx])
    predicted=lengths.argmax(1);rp=model.decode(v,predicted)
fig,axes=plt.subplots(3,10,figsize=(12,4.4))
for j,k in enumerate(idx.tolist()):
    for i,img in enumerate([xt[k,0],rt[j,0],rp[j,0]]):
        axes[i,j].imshow(img,cmap="gray",vmin=0,vmax=1);axes[i,j].axis("off")
    axes[0,j].set_title(f"y={int(yt[k])}\np={int(predicted[j])}",fontsize=9)
for i,label in enumerate(["Input","True mask","Predicted mask"]):axes[i,0].text(-.22,.5,label,transform=axes[i,0].transAxes,rotation=90,va="center")
fig.suptitle("First test example of each class; dynamic routing, seed 20171116")
fig.tight_layout();save(fig,"reconstruction-examples")
# All test examples share the same classification mechanism; compare mask on actual errors.
wrong=np.flatnonzero(pred[f"dynamic-seed{seed}"]!=yt.numpy())[:8]
with torch.no_grad():
    wl,wr,wv=model(xt[wrong],yt[wrong]);wp=wl.argmax(1);wpr=model.decode(wv,wp)
fig,axes=plt.subplots(3,8,figsize=(11,4.4))
for j,k in enumerate(wrong):
    for i,img in enumerate([xt[k,0],wr[j,0],wpr[j,0]]):
        axes[i,j].imshow(img,cmap="gray",vmin=0,vmax=1);axes[i,j].axis("off")
    axes[0,j].set_title(f"#{k}\ny={int(yt[k])}, p={int(wp[j])}",fontsize=9)
for i,label in enumerate(["Input","True mask","Predicted mask"]):axes[i,0].text(-.22,.5,label,transform=axes[i,0].transAxes,rotation=90,va="center")
fig.suptitle("First eight errors in test order: teacher mask and prediction mask")
fig.tight_layout();save(fig,"reconstruction-errors")
# Actual latent perturbation of the first correctly predicted 7.
correct=pred[f"dynamic-seed{seed}"]==yt.numpy()
idx7=int(np.flatnonzero((yt.numpy()==7)&correct)[0])
with torch.no_grad():
    _,_,base=model(xt[idx7:idx7+1],yt[idx7:idx7+1])
    delta=np.linspace(-.25,.25,7)
    fig,axes=plt.subplots(8,7,figsize=(8,9.6))
    for d in range(8):
        mod=base.repeat(7,1,1)
        mod[:,7,d]+=torch.tensor(delta,dtype=mod.dtype)
        recon=model.decode(mod,torch.full((7,),7,dtype=torch.long))
        for j in range(7):
            axes[d,j].imshow(recon[j,0],cmap="gray",vmin=0,vmax=1);axes[d,j].set(xticks=[],yticks=[])
            if d==0:axes[d,j].set_title(f"{delta[j]:+.3f}",fontsize=9)
            if j==0:axes[d,j].set_ylabel(f"dim {d}",rotation=0,labelpad=22)
    fig.suptitle(f"Change one coordinate of class 7 capsule (test index {idx7})")
    fig.tight_layout();save(fig,"latent-perturbation")
# Trace a real input, using 18 strongest child capsules selected once before routing.
with torch.no_grad():
    h=torch.relu(model.conv1(xt[idx7:idx7+1]))
    u=squash(model.primary(h).permute(0,2,3,1).reshape(1,288,4))
    votes_real=torch.einsum("bid,ijod->bijo",u,model.W)
    vr,hr=route(votes_real,3,trace=True)
    selected=torch.argsort(torch.linalg.vector_norm(u[0],dim=-1),descending=True)[:18]
fig,axes=plt.subplots(1,3,figsize=(12,6),layout="constrained")
for n,(ax,h) in enumerate(zip(axes,hr),1):
    im=ax.imshow(h["c"][0,selected].numpy(),aspect="auto",vmin=0,vmax=.2,cmap="Blues")
    ax.set(xticks=range(10),xlabel="Parent digit capsule",yticks=range(18),yticklabels=selected.tolist(),title=f"Iteration {n}")
    if n==1:ax.set_ylabel("Primary capsule index (largest input norm)")
fig.suptitle(f"Routing for test #{idx7}, true digit 7; rows sum to 1")
fig.colorbar(im,ax=axes,shrink=.7,label="Coupling coefficient");save(fig,"routing-real")
fig,axes=plt.subplots(1,2,figsize=(11,4))
for mode in colors:
    h=json.loads((OUT/f"{mode}-seed{seed}-history.json").read_text())
    axes[0].plot([r["epoch"] for r in h],[r["training_margin"] for r in h],label=mode,color=colors[mode])
    axes[1].plot([r["epoch"] for r in h],[r["dev"]["reconstruction_sse_true_mask"] for r in h],label=mode,color=colors[mode])
axes[0].set(xlabel="Epoch",ylabel="Margin loss",title="Training margin, seed 20171116")
axes[1].set(xlabel="Epoch",ylabel="Pixel SSE per image",title="Development reconstruction with true labels")
axes[0].legend();axes[1].legend();fig.tight_layout();save(fig,"loss-parts")
err={}
for mode in colors:
    pp=pred[f"{mode}-seed{seed}"]
    err[mode]=[float(np.mean(pp[yt.numpy()==k]!=k)*100) for k in range(10)]
fig,ax=plt.subplots(figsize=(10,4))
for n,mode in enumerate(colors):ax.bar(np.arange(10)+(n-1)*.25,err[mode],.24,label=mode,color=colors[mode])
ax.set(xticks=range(10),xlabel="True digit",ylabel="Test error (%)",title="One seed: errors broken down by class")
ax.legend();fig.tight_layout();save(fig,"per-class-errors")
result={"summary":summary,"paired_errors":paired,"toy_votes":votes[0].tolist(),"toy_routing":toy,
        "gradient_comparison":grads,"gradient_difference_l2":grad_difference,
        "symmetric_c_after_20":same[0].tolist(),"squash_1_2":squash(torch.tensor([[1.,2.]],dtype=torch.float64)).tolist(),
        "example_indices":idx.tolist(),"error_indices":wrong.tolist(),"latent_example_index":idx7,
        "latent_deltas":delta.tolist(),"real_routing_final_selected_range":[float(hr[-1]["c"][0,selected].min()),float(hr[-1]["c"][0,selected].max())],"per_class_error_percent_seed20171116":err,
        "reconstruction_evaluation_mask":"true class unless explicitly called predicted mask",
        "figure_files":[p.name for p in sorted(FIG.glob("*.png"))]}
(OUT/"analysis.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(json.dumps({"summary":summary,"paired":paired,"gradient_difference_l2":grad_difference,"toy":toy,"figures":result["figure_files"]},ensure_ascii=False))
