"""Figures for the original 2020 HW7, drawn from saved arrays and literal model operations."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image
import hw7_compression2020 as h
OUT=h.OUT
ASSET=h.ROOT/"assets/computed/hw7-compression2020"
BASE="20261116-thirtysecond-hw7-compression2020"
ASSET.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130,"savefig.dpi":160,"axes.titleweight":"bold"})
C=["#2875a6","#d46a35","#33866a","#8e5b9c","#9b8c31"]
manifest=[]
def read(n):return json.loads((OUT/n).read_text(encoding="utf-8"))
def save(fig,name):
    fig.savefig(ASSET/(name+".png"),bbox_inches="tight",facecolor="white")
    plt.close(fig)
    p=ASSET/(name+".png")
    if name=="10-food-splits":
        q=p.with_suffix(".webp");Image.open(p).save(q,quality=92,method=6);p=q
    w,hh=Image.open(p).size
    manifest.append({"key":name,"kind":"dataset" if name=="10-food-splits" else "computed","src":str(p.relative_to(h.ROOT)).replace("\\","/"),"width":w,"height":hh})
def heat(ax,a,title,cmap="coolwarm",lim=None,numbers=False):
    if lim is None:
        lim=max(float(np.max(np.abs(a))),1e-12)
        vmin,vmax=-lim,lim
    elif isinstance(lim,tuple):vmin,vmax=lim
    else:vmin,vmax=-lim,lim
    im=ax.imshow(a,cmap=cmap,vmin=vmin,vmax=vmax,aspect="auto",interpolation="nearest")
    ax.set_title(title);ax.set_xlabel("Input channel");ax.set_ylabel("Output channel")
    if numbers:
        for i,j in np.ndindex(a.shape):
            rgb=im.cmap(im.norm(a[i,j]))[:3];lum=np.dot(rgb,[.2126,.7152,.0722])
            ax.text(j,i,f"{a[i,j]:g}",ha="center",va="center",color="black" if lum>.55 else "white",fontsize=9)
    return im
def static():
    m=h.original_model();co=h.cost(m)
    blocks=[]
    for i in range(8):
        p=sum(v.numel() for k,v in m.named_parameters() if k.startswith(f"cnn.{i}."))
        mac=sum(r["mac"] for r in co["layers"] if r["name"].startswith(f"cnn.{i}."))
        blocks.append((f"Block {i}",p,mac))
    blocks.append(("Classifier",sum(p.numel() for p in m.fc.parameters()),sum(r["mac"] for r in co["layers"] if r["name"].startswith("fc."))))
    fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    for ax,col,div,title in [(axs[0],1,1000,"Trainable parameters (thousands)"),(axs[1],2,1e6,"Conv / linear MACs (millions)")]:
        vals=[r[col]/div for r in blocks];ax.barh([r[0] for r in blocks],vals,color=C[0]);ax.invert_yaxis();ax.set_title(title)
        ax.set_xlim(0,max(vals)*1.22)
        for j,v in enumerate(vals):ax.text(v+.01*max(vals),j,(f"{v:.6f}" if col==2 and v<.01 else f"{v:.2f}"),va="center",fontsize=10)
    save(fig,"01-student-cost")
    spec=read("mechanisms/small-mechanisms.json")
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    labels=["Ordinary","DW + PW","Group = 3"];w=[648,180,216];b=[6,18,6]
    ax.bar(labels,w,label="Weights",color=C[0]);ax.bar(labels,b,bottom=w,label="Biases",color=C[1]);ax.set_ylabel("Scalars");ax.set_title("12 input channels → 6 outputs; 3 × 3 kernels")
    for i,(ww,bb) in enumerate(zip(w,b)):ax.text(i,ww+bb+10,f"{ww} + {bb}",ha="center")
    ax.set_ylim(0,750);ax.legend()
    save(fig,"02-convolution-count")
    rows=spec["width_formula"]["rows"]
    costs=[h.cost(h.StudentNet(width_mult=r["width"])) for r in rows]
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,key,title,div in [(axs[0],"parameters","Parameters (thousands)",1000),(axs[1],"mac","MACs (millions)",1e6)]:
        ax.plot([r["width"] for r in rows],[c[key]/div for c in costs],"o-",color=C[0]);ax.set(xlabel="width_mult",ylabel=title,xlim=(0,1.03))
        ax.axvline(.1,color=C[1],ls="--",alpha=.8)
        ax.set_title("Only bandwidth[3:7] changes")
    save(fig,"03-width-cost")
    (OUT/"figure-cost-ledger.json").write_text(json.dumps({"blocks":blocks,"widths":costs},indent=2),encoding="utf-8")
    zt=np.array([3.,1.,-2.]);zs=np.array([1.5,.2,-.5]);target=np.array([1.,0.,0.])
    softmax=lambda z:np.exp(z-z.max())/np.exp(z-z.max()).sum()
    fig,axs=plt.subplots(2,3,figsize=(12,6),layout="constrained")
    for j,T in enumerate([1,5,20]):
        q=softmax(zt/T);p=softmax(zs/T)
        axs[0,j].bar(np.arange(3)-.18,q,.36,label="Teacher",color=C[0]);axs[0,j].bar(np.arange(3)+.18,p,.36,label="Student",color=C[1])
        axs[0,j].set(title=f"T = {T}",xticks=range(3),xticklabels=["0","1","2"],ylim=(0,1),ylabel="Probability")
        hard=.5*(softmax(zs)-target);kd=.5*T*(p-q)
        axs[1,j].bar(np.arange(3)-.18,hard,.36,label="Hard CE part",color=C[0]);axs[1,j].bar(np.arange(3)+.18,kd,.36,label="T² KL part",color=C[1])
        axs[1,j].axhline(0,color="#777",lw=.7);axs[1,j].set(xticks=range(3),xticklabels=["0","1","2"],ylabel="Gradient contribution",xlabel="Class")
    for ax in axs[1]:ax.set_ylim(-.23,.31)
    axs[0,0].legend(fontsize=9);axs[1,0].legend(fontsize=9)
    save(fig,"04-kd-temperature")
    state=h.state_arrays(m)
    gs=[state[f"cnn.{i}.1.weight"] for i in range(8)]
    fig,ax=plt.subplots(figsize=(11,4),layout="constrained")
    ax.boxplot(gs,tick_labels=[f"BN {i}\nn={len(g)}" for i,g in enumerate(gs)],showfliers=True,flierprops={"markersize":2})
    ax.axhline(0,color=C[1],ls="--");ax.set(ylabel="Gamma",title="All supplied BN scales are positive")
    save(fig,"05-original-gamma")
    narrow,idx=h.prune(m,.5)
    old=state["cnn.4.3.weight"][:,:,0,0];new=h.state_arrays(narrow)["cnn.4.3.weight"][:,:,0,0];lim=max(abs(old).max(),abs(new).max())
    fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    heat(axs[0],old,f"Original PW4: {old.shape[0]} × {old.shape[1]}",lim=lim)
    im=heat(axs[1],new,f"Transferred PW4: {new.shape[0]} × {new.shape[1]}",lim=lim)
    fig.colorbar(im,ax=axs,shrink=.8,label="Same weight scale")
    save(fig,"06-physical-transfer")
    st=read("mechanisms/stale-optimizer.json")
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ax,key,title in zip(axs.flat,["parameter_l2_change","bn_running_l2_change","gradient_l2","probe_logit_l2_change"],["Parameter change","BN running-statistic change","Accumulated gradient norm","16-image eval-logit change"]):
        for k,c,ls,marker in [("stale",C[0],"-","o"),("bn-only",C[1],"--","s"),("rebound",C[2],":","^")]:
            if key=="gradient_l2" and k=="bn-only":continue
            rr=st["routes"][k]["history"];ax.plot([0]+[r["step"] for r in rr],[0]+[r[key] for r in rr],color=c,ls=ls,marker=marker,label=k)
        ax.set(title=title,xlabel="Repeated batch",ylabel="L2 norm",xticks=range(5));ax.legend(fontsize=9)
    save(fig,"07-stale-optimizer")
    first=np.zeros((12,12),dtype=int);second=np.zeros((12,12),dtype=int)
    for i in range(12):
        first[i,i//4*4:(i//4+1)*4]=1
        second[i,i//3*3:(i//3+1)*3]=1
    perm=np.array([0,4,8,1,5,9,2,6,10,3,7,11])
    no=(second@first)>0;yes=(second@first[perm])>0
    fig,axs=plt.subplots(1,2,figsize=(10,5),layout="constrained")
    for ax,a,title in [(axs[0],no,f"No shuffle: {no.sum()} reachable pairs"),(axs[1],yes,f"Shuffle: {yes.sum()} reachable pairs")]:
        heat(ax,a.astype(int),title,cmap="Blues",lim=(0,1));ax.set(xticks=range(0,12,2),yticks=range(0,12,2))
    save(fig,"08-channel-reachability")
    raw=np.array([-1.2,-.3,0,.8,1.7,2.1]);lo=raw.min();hi=raw.max();codes=np.round((raw-lo)/(hi-lo)*15).astype(np.uint8);rest=lo+(hi-lo)*codes/15
    packed=(codes[::2]<<4)|codes[1::2]
    np.savez(OUT/"mechanisms/packing-example.npz",original=raw,codes=codes,restored=rest,packed=packed)
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    axs[0].plot(range(6),raw,"o-",label="Original",color=C[0]);axs[0].plot(range(6),rest,"s--",label="4-bit restored",color=C[1]);axs[0].set(xlabel="Position",ylabel="Value",xticks=range(6),title="16 levels");axs[0].legend()
    for ax,arr,title in [(axs[1],codes,"Six 4-bit codes"),(axs[2],packed,"Three packed bytes")]:
        ax.set_xlim(-.6,len(arr)-.4);ax.set_ylim(0,1);ax.axis("off");ax.set_title(title)
        for j,v in enumerate(arr):
            ax.add_patch(plt.Rectangle((j-.42,.35),.84,.3,facecolor="#e6f0f7",edgecolor=C[0]))
            ax.text(j,.5,str(v),ha="center",va="center",fontsize=16)
        ax.text((len(arr)-1)/2,.15," ".join(f"{int(v):04b}" if arr is codes else f"{int(v):08b}" for v in arr),ha="center",fontsize=10)
    save(fig,"09-packing")
    p,tx,vx,z=h.data()
    fig,axs=plt.subplots(3,4,figsize=(11,8),layout="constrained")
    for label,ax in enumerate(axs.flat):
        if label<11:
            i=np.flatnonzero(z["train_y"]==label)[0];ax.imshow(np.asarray(tx[i]).transpose(1,2,0));ax.set_title(f"Local class {label}",fontsize=11)
        else:
            ax.text(.05,.65,"Training: 50 / class\nDev: 20 / class\nHeld-out: 50 / class",transform=ax.transAxes,fontsize=13)
        ax.axis("off")
    save(fig,"10-food-splits")
    x=np.linspace(-3,3,301)
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ga,col in zip([-2,.1,.5],C):
        axs[0].plot(x,np.clip(ga*x,0,6),label=f"gamma = {ga}",color=col)
    axs[0].set(xlabel="Normalized activation",ylabel="ReLU6 output",title="Signed and magnitude ranks differ");axs[0].legend()
    axs[1].plot(x,np.clip(0*x+2,0,6),color=C[0],lw=3);axs[1].set(xlabel="Normalized activation",ylabel="ReLU6 output",ylim=(0,6),title="gamma = 0, beta = 2 → constant 2")
    save(fig,"11-gamma-and-beta")
def results():
    runs=[]
    for seed in [17,29,43]:runs.extend(read(f"pruning-results-seed{seed}.json")["runs"])
    if len(runs)!=30:raise ValueError(f"Need 30 completed pruning fits, found {len(runs)}")
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for rate,col in [(.95,C[0]),(.9,C[1])]:
        by=[]
        for seed in [17,29,43]:
            rr=sorted([r for r in runs if r["rate"]==rate and r["seed"]==seed],key=lambda r:r["stage"])
            xx=[256779]+[r["cost"]["parameters"] for r in rr];yy=[.82]+[r["selected_heldout"]["accuracy"] for r in rr]
            axs[0].plot(np.array(xx)/1000,np.array(yy)*100,color=col,alpha=.35,lw=1);by.append(yy)
        axs[0].plot(np.array(xx)/1000,np.mean(by,0)*100,"o-",color=col,lw=2.5,label=f"Retention {rate:.2f}, mean")
        vals=np.array([[r["history"][0]["accuracy"],max(hh["accuracy"] for hh in r["history"])] for r in runs if r["rate"]==rate])
        axs[1].scatter(vals[:,0]*100,vals[:,1]*100,color=col,alpha=.65,label=f"Retention {rate:.2f}")
    axs[0].set(xlabel="Trainable parameters (thousands)",ylabel="550-image held-out accuracy (%)",title="Five physical-pruning stages");axs[0].legend()
    axs[1].plot([50,85],[50,85],"k--",lw=1);axs[1].set(xlabel="Dev accuracy just after pruning (%)",ylabel="Selected dev accuracy (%)",title="Selection includes epoch 0");axs[1].legend()
    save(fig,"12-pruning-curves")
    follow=[]
    for seed in [17,29,43]:follow.extend(read(f"followup-results-seed{seed}.json")["runs"])
    if len(follow)!=15:raise ValueError(f"Need 15 completed follow-up fits, found {len(follow)}")
    routes=["compact-ce","compact-kd","q4-ordinary","q4-depthwise","q4-group"];labels=["Pruned CE","Pruned KD","Ordinary","DW + PW","Group 2"]
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for i,(route,label) in enumerate(zip(routes,labels)):
        rr=[r for r in follow if r["route"]==route];aa=np.array([r["selected_heldout"]["accuracy"] for r in rr])*100
        axs[0].bar(i,aa.mean(),color=C[i],alpha=.6);axs[0].scatter(i+np.array([-.12,0,.12]),aa,color=C[i],edgecolor="white",zorder=3)
        axs[1].bar(i,rr[0]["cost"]["mac"]/1e6,color=C[i],alpha=.75)
    for ax in axs:ax.set_xticks(range(5),labels,rotation=15)
    axs[0].set(ylabel="Held-out accuracy (%)",title="Same 550 images × 4 epochs");axs[1].set(ylabel="Conv / linear MACs (millions)",title="Approximately 17,400 parameters each")
    save(fig,"13-matched-models")
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for route,col in [("compact-ce",C[0]),("compact-kd",C[1])]:
        rr=[r for r in follow if r["route"]==route]
        vals=np.array([[hh["accuracy"] for hh in r["history"]] for r in rr])*100
        for row in vals:axs[0].plot(range(5),row,color=col,alpha=.3)
        axs[0].plot(range(5),vals.mean(0),"o-",color=col,label=route)
        for i,r in enumerate(rr):axs[1].scatter(r["selected_heldout"]["accuracy"]*100,r["selected_heldout"]["ce"],color=col,marker=["o","s","^"][i])
    axs[0].set(xlabel="Epoch",ylabel="Dev accuracy (%)",xticks=range(5),title="Same pruned starting weights");axs[0].legend()
    axs[1].set(xlabel="Held-out accuracy (%)",ylabel="Held-out hard-label CE",title="Top-1 decisions and probability quality")
    save(fig,"14-ce-kd")
    fig,ax=plt.subplots(figsize=(11,4.5),layout="constrained")
    for i,route in enumerate(["q4-ordinary","q4-depthwise","q4-group"]):
        rr=[r for r in follow if r["route"]==route];v=np.array([[q["accuracy"] for q in r["history"]] for r in rr])*100
        for row in v:ax.plot(range(5),row,color=C[i],alpha=.25)
        ax.plot(range(5),v.mean(0),"o-",color=C[i],label=route[3:])
    ax.set(xlabel="Epoch",ylabel="Dev accuracy (%)",xticks=range(5),title="Q4: equal examples, orders and update counts");ax.legend()
    save(fig,"15-q4-learning")
    (OUT/"author-result-summary.json").write_text(json.dumps({"main_runs":len(runs),"followup_runs":len(follow),"updates":sum(r["updates"] for r in runs+follow),"pruning_final":[{"rate":rate,"parameters":[r["cost"]["parameters"] for r in runs if r["rate"]==rate and r["stage"]==5],"heldout_accuracy":[r["selected_heldout"]["accuracy"] for r in runs if r["rate"]==rate and r["stage"]==5]} for rate in [.95,.9]],"followup":[{"route":rt,"parameters":[r["cost"]["parameters"] for r in follow if r["route"]==rt],"dev":[max(v["accuracy"] for v in r["history"]) for r in follow if r["route"]==rt],"heldout_correct":[round(r["selected_heldout"]["accuracy"]*550) for r in follow if r["route"]==rt],"heldout_ce":[r["selected_heldout"]["ce"] for r in follow if r["route"]==rt],"selected_epoch":[r["selected_epoch"] for r in follow if r["route"]==rt]} for rt in routes]},indent=2),encoding="utf-8")
def deployment():
    baseline=read("codec-results-baseline.json")
    if isinstance(baseline,dict):baseline=baseline["formats"]
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    labels=[r["format"] for r in baseline]
    axs[0].bar(range(len(baseline)),[r["file_bytes"] for r in baseline],color=C)
    for threshold,col in [(300000,C[1]),(20000,C[2])]:axs[0].axhline(threshold,color=col,ls="--",label=f"{threshold:,} bytes")
    axs[0].set(ylabel="Actual model.bin bytes",xticks=range(len(labels)),xticklabels=labels,title="One original model, five file formats");axs[0].ticklabel_format(axis="y",style="plain");axs[0].tick_params(axis="x",rotation=20);axs[0].legend()
    axs[1].bar(range(len(baseline)),[r["metrics"]["accuracy"]*100 for r in baseline],color=C)
    axs[1].set(ylabel="Accuracy on all 3,430 validation images (%)",xticks=range(len(labels)),xticklabels=labels,title="Decode → load float32 model → classify");axs[1].tick_params(axis="x",rotation=20)
    save(fig,"16-original-file-formats")
    direct=read("codec-results-direct.json")
    if isinstance(direct,dict):direct=direct["formats"]
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for fmt,col in [("uint8",C[0]),("packed4",C[1])]:
        rr=[r for r in direct if r["format"]==fmt]
        xx=np.array([r["file_bytes"] for r in rr])/1000
        axs[0].plot(xx,[r["heldout"]["accuracy"]*100 for r in rr],"o-",color=col,label=fmt)
        for r,x in zip(rr,xx):
            if (fmt=="uint8" and r["width"]==.5) or (fmt=="packed4" and r["width"]==.25):
                axs[0].annotate(f'width {r["width"]:g}',(x,r["heldout"]["accuracy"]*100),xytext=(4,6),textcoords="offset points",fontsize=8)
        axs[1].plot([r["parameters"]/1000 for r in rr],[r["other_bytes"]/r["file_bytes"]*100 for r in rr],"o-",color=col,label=fmt)
    axs[0].axvline(20,color="#777",ls="--");axs[0].set(xlabel="Actual file bytes (thousands)",ylabel="550-image held-out accuracy (%)",title="Direct pruning; no fine-tuning");axs[0].legend()
    axs[1].set(xlabel="Trainable parameters (thousands)",ylabel="Other bytes / total file (%)",title="Non-payload bytes matter more in tiny files");axs[1].legend()
    save(fig,"17-direct-byte-frontier")
    trained=[]
    for seed in [17,29,43]:
        v=read(f"codec-results-trained-seed{seed}.json")
        if isinstance(v,dict):v=v["formats"]
        trained.extend(v)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for i,route in enumerate(["compact-ce","compact-kd"]):
        for j,fmt in enumerate(["fp16","uint8","uint7-in-byte","packed4"]):
            rr=[r for r in trained if route in r["tag"] and r["format"]==fmt]
            axs[0].scatter([r["file_bytes"]/1000 for r in rr],[r["heldout"]["accuracy"]*100 for r in rr],marker=["o","s","^","D"][j],color=C[i],label=f"{route} / {fmt}")
        for r in [r for r in trained if route in r["tag"] and r["format"]=="packed4"]:
            axs[1].bar(i+([17,29,43].index(int(r["tag"].split("-")[-1]))-1)*.22,r["file_bytes"],width=.2,color=C[i],alpha=.45+.2*[17,29,43].index(int(r["tag"].split("-")[-1])))
    axs[0].axvline(20,color="#777",ls="--");axs[0].set(xlabel="Actual bytes (thousands)",ylabel="Held-out accuracy (%)",title="Fine-tuned 17,412-parameter students");axs[0].legend(fontsize=8,ncol=2)
    axs[1].axhline(20000,color="#777",ls="--");axs[1].set(xticks=[0,1],xticklabels=["CE","KD"],ylabel="Packed4 model.bin bytes",title="Three seeds per route")
    save(fig,"18-trained-byte-frontier")
def write_manifest():
    p=h.ROOT/f"sources/notes/{BASE}-computed-assets.json"
    old=json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    by={r["key"]:r for r in old}
    by.update({r["key"]:r for r in manifest})
    p.write_text(json.dumps(list(by.values()),ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["static","results","deployment"]);a=p.parse_args()
    {"static":static,"results":results,"deployment":deployment}[a.mode]()
    write_manifest();print(json.dumps({"mode":a.mode,"figures":[r["key"] for r in manifest]}))
