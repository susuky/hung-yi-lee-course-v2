"""Plot saved ForDeep experiments; every plotted value comes from the saved runs."""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from deep_network_training2018 import OUT, ROUTES, SEEDS, ALPHA, SCALE, save_json
from deep_network_training2018_mechanisms import gaussian_moments, selu
DEST=Path("assets/figures/deep-network-training-2018")
COLORS=["#1864ab","#e8590c","#087f5b","#9c36b5","#c2255c","#5f3dc4","#2b8a3e","#a66e00","#0b7285"]
LABELS={"relu_he":"ReLU + He","relu_bn":"ReLU + BN","selu_lecun":"SELU + LeCun",
"selu_smallinit":"SELU, std 0.05","selu_dropout":"SELU + Dropout","selu_alphadropout":"SELU + AlphaDropout",
"highway_carry":"Highway, bias -3","highway_neutral":"Highway, bias 0","residual_bn":"Residual + BN"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,
"axes.titleweight":"bold","figure.dpi":110,"savefig.dpi":150,"axes.grid":True,"grid.alpha":.18})
MANIFEST=[]
def save(fig,name,title,source):
    fig.canvas.draw()
    fig.savefig(DEST/(name+".png"),bbox_inches="tight",pad_inches=.12,facecolor="white");plt.close(fig)
    MANIFEST.append({"id":name,"path":(DEST/(name+".png")).as_posix(),"title":title,"source":source})
def color(route):return COLORS[ROUTES.index(route)]
def load(name):return np.load(OUT/"mechanisms"/(name+".npz"))
def heat(ax,a,title,limit=None):
    vmax=max(abs(a).max(),.001) if limit is None else limit
    im=ax.imshow(a,cmap="RdBu_r",vmin=-vmax,vmax=vmax,aspect="auto")
    for index in np.ndindex(a.shape):
        value=a[index];ax.text(index[1],index[0],f"{value:.3f}",ha="center",va="center",
            color="white" if abs(value)>.6*vmax else "#17212b",fontsize=10)
    ax.set_title(title);ax.set(xticks=range(a.shape[1]),yticks=range(a.shape[0]));ax.grid(False);return im
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    results=json.loads((OUT/"results.json").read_text());runs=results["runs"]
    mech=json.loads((OUT/"mechanisms/results.json").read_text())
    a=load("feature-scaling")
    fig,axs=plt.subplots(1,3,figsize=(13,3.8),layout="constrained")
    for ax,name,center,limits in [(axs[0],"raw",[3,.05],[(-4,10),(-4,10)]),(axs[1],"scaled",[3,5],[(-8,16),(-8,16)])]:
        xx=np.linspace(*limits[0],250);yy=np.linspace(*limits[1],1200);xx,yy=np.meshgrid(xx,yy)
        h=a[name+"_hessian"];zz=.5*(h[0,0]*(xx-center[0])**2+h[1,1]*(yy-center[1])**2)
        ax.contour(xx,yy,zz,levels=[1,5,15,35,68,110],colors="#a5b4c5",linewidths=.9)
        w=a[name+"_weights"];ax.plot(w[:21,0],w[:21,1],".-",color="#e8590c",ms=4)
        ax.scatter(*center,marker="*",s=130,color="#087f5b");ax.set_xlabel("first weight")
        ax.set_ylabel("second weight");ax.set_aspect("equal",adjustable="box");ax.set_title("raw: curvature ratio 10,000" if name=="raw" else "scaled: curvature ratio 1")
    axs[2].semilogy(a["raw_loss"],label="raw, lr 0.00015",color="#1864ab")
    axs[2].semilogy(a["scaled_loss"],label="scaled, lr 0.5",color="#e8590c")
    axs[2].set(xlabel="update",ylabel="half mean squared error",title="Same initial predictions");axs[2].legend(fontsize=9)
    save(fig,"feature-scaling","Feature scaling changes the curvature and usable step size","mechanisms/feature-scaling.npz")
    a=load("batch-normalization")
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    pos=np.arange(3);w=.24
    for off,key,label,c in [(-w,"z","input z","#1864ab"),(0,"normalized","normalized","#087f5b"),(w,"output","gamma=1.5, beta=-0.2","#e8590c")]:
        axs[0].bar(pos+off,a[key],w,label=label,color=c)
    axs[0].set(xticks=pos,xticklabels=["example 1","example 2","example 3"],ylabel="value",title="One feature across three examples");axs[0].legend(fontsize=9)
    im=heat(axs[1],a["jacobian"],"Every input can affect every output");axs[1].set(xlabel="input index",ylabel="output index",xticks=pos,yticks=pos)
    fig.colorbar(im,ax=axs[1],label="dy / dz")
    save(fig,"bn-batch-jacobian","Batch normalization couples the examples in a batch","mechanisms/batch-normalization.npz")
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    axs[0].bar(np.arange(3)-.18,a["gradient"],.36,label="through mean + variance",color="#1864ab")
    axs[0].bar(np.arange(3)+.18,a["naive_gradient"],.36,label="mean + variance held fixed",color="#e8590c")
    axs[0].set(xticks=np.arange(3),xticklabels=["z1","z2","z3"],ylabel="loss gradient",title="The two derivatives differ");axs[0].legend(fontsize=9)
    vals=[a["companion_near"][1],a["companion_far"][1],float(a["frozen_output_for_2"][0])]
    axs[1].bar(range(3),vals,color=["#1864ab","#e8590c","#087f5b"])
    axs[1].set(xticks=range(3),xticklabels=["batch\n[1, 2, 4]","batch\n[-100, 2, 100]","frozen\nstatistics"],ylabel="output for input 2",ylim=(-.85,1.35),title="The same input, different companions")
    for i,v in enumerate(vals):axs[1].text(i,v-.05 if v<0 else v+.04,f"{v:.3f}",ha="center",va="top" if v<0 else "bottom")
    save(fig,"bn-gradients-companions","Batch gradients and companion dependence","mechanisms/batch-normalization.npz")
    fig,axs=plt.subplots(1,3,figsize=(13,3.8),layout="constrained")
    rows=mech["batch_normalization"]["weight_scaling_epsilon_zero"]
    for j,(row,c) in enumerate(zip(rows,["#1864ab","#e8590c"])):
        label=f"kappa={row['kappa']:g}"
        axs[0].plot(row["outputs"],"o-",c=c,label=label)
        axs[1].bar(np.arange(2)+(j-.5)*.35,row["gradient"],.35,color=c,label=label)
        change=np.array(row["output_after_same_lr"])-np.array(row["outputs"])
        axs[2].bar(np.arange(4)+(j-.5)*.35,change,.35,color=c,label=label)
    axs[0].set(xlabel="example",ylabel="normalized output",xticks=range(4),title="Before SGD: identical outputs")
    axs[1].set(xlabel="weight component",ylabel="loss gradient",xticks=range(2),title="Gradient shrinks by 1/kappa")
    axs[2].set(xlabel="example",ylabel="output after minus before",xticks=range(4),title="Same SGD lr 0.1: different changes")
    for ax in axs:ax.legend(fontsize=8)
    save(fig,"bn-weight-scaling","Equal outputs can have different SGD dynamics","mechanisms/results.json, epsilon=0 example")
    x=np.linspace(-4,4,801)
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    funcs=[("ReLU",np.maximum(x,0),"#1864ab"),("Leaky ReLU, a=0.1",np.where(x>0,x,.1*x),"#e8590c"),
        ("ELU, alpha=1",np.where(x>0,x,np.expm1(np.minimum(x,0))),"#9c36b5"),("SELU",selu(x),"#087f5b")]
    for name,y,c in funcs:axs[0].plot(x,y,label=name,color=c)
    axs[0].axhline(0,c="#abb3bf",lw=.7);axs[0].axvline(0,c="#abb3bf",lw=.7);axs[0].legend(fontsize=9);axs[0].set(xlabel="input",ylabel="activation",title="Negative values change the mean")
    negative=x[x<0];positive=x[x>0]
    axs[1].plot(negative,SCALE*ALPHA*np.exp(negative),color="#087f5b")
    axs[1].plot(positive,np.full_like(positive,SCALE),color="#087f5b")
    axs[1].scatter([0,0],[SCALE,SCALE*ALPHA],facecolors="white",edgecolors="#087f5b",zorder=4)
    axs[1].set(xlabel="input",ylabel="one-sided derivative",title="SELU slope: positive side > 1");axs[1].axhline(1,color="#adb5bd",ls="--")
    save(fig,"activation-family","Activation functions and SELU slopes","analytic definitions")
    a=load("selu-moments")
    fig,axs=plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    for i in range(6):
        q=a[f"trajectory_{i}"];axs[0].plot(q[:,0],q[:,1],".-",ms=3,label=f"start variance {q[0,1]:g}")
    axs[0].scatter([0],[1],marker="*",s=150,c="black");axs[0].set(xlabel="mean",ylabel="variance",yscale="log",title="Gaussian moment map, omega=0, tau=1");axs[0].legend(fontsize=8)
    v=a["variance_grid"];axs[1].loglog(v,a["mapped_moments"][:,1],label="next variance",color="#087f5b")
    axs[1].loglog(v,v,"--",c="#929aa5",label="unchanged");axs[1].set(xlabel="input variance",ylabel="output variance",title="Crossing at variance 1");axs[1].legend()
    save(fig,"selu-fixed-point","The idealized SELU moment map approaches its fixed point","mechanisms/selu-moments.npz")
    a=load("random-propagation");fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for route,c in [("selu_lecun","#087f5b"),("selu_smallinit","#9c36b5"),("relu_he","#1864ab"),("relu_lecun","#e8590c")]:
        label=LABELS.get(route,"ReLU + LeCun");axs[0].semilogy(range(1,51),a[route+"_pooled"][:,1],label=label,c=c)
        axs[1].semilogy(range(1,51),a[route+"_unit_variance"].mean(1),label=label,c=c)
    for ax in axs:ax.set(xlabel="hidden layer",ylabel="variance");ax.legend(fontsize=9);ax.axhline(1,c="#acb4be",ls=":")
    axs[0].set_title("All examples and units pooled");axs[1].set_title("Variance across examples, then average units")
    save(fig,"random-propagation","Finite-width signal propagation through 50 random layers","mechanisms/random-propagation.npz")
    a=load("alpha-dropout");fig,axs=plt.subplots(1,2,figsize=(11,3.8),layout="constrained")
    for key,label,c in [("inputs","input","#888888"),("ordinary_p10","ordinary dropout","#e8590c"),("alpha_p10","alpha dropout","#087f5b")]:
        axs[0].hist(a[key],bins=np.linspace(-4,4,101),density=True,histtype="step",label=label,color=c,lw=1.3)
    axs[0].set(xlabel="value",ylabel="density",title="p=0.1; first 10,000 saved draws");axs[0].legend(fontsize=9)
    rows=mech["alpha_dropout"]["rows"];p=[r["p"] for r in rows]
    axs[1].plot(p,[r["ordinary_sample_variance"] for r in rows],"o-",c="#e8590c",label="ordinary: observed")
    axs[1].plot(p,[r["alpha_sample_variance"] for r in rows],"o-",c="#087f5b",label="alpha: observed")
    axs[1].plot(p,[r["ordinary_expected_variance"] for r in rows],":",c="#e8590c",label="ordinary: 1/(1-p)")
    axs[1].axhline(1,c="#087f5b",ls=":",label="alpha: expected 1");axs[1].set(xlabel="drop probability",ylabel="variance",title="1,000,000 Gaussian inputs");axs[1].legend(fontsize=9)
    save(fig,"dropout-moments","Alpha Dropout preserves the target moments in the Gaussian example","mechanisms/alpha-dropout.npz and results.json")
    a=load("highway");fig,axs=plt.subplots(2,4,figsize=(12,5.8),layout="constrained")
    for row,label in enumerate(["carry","neutral"]):
        for col,(key,title) in enumerate([("transform_term","T times H derivative"),("carry_term","direct carry"),("gate_term","gate derivative"),("jacobian","sum")]):
            heat(axs[row,col],a[label+"_"+key],title if row==0 else "",limit=1)
        axs[row,0].set_ylabel("gate bias -3" if row==0 else "gate bias 0")
    save(fig,"highway-jacobian","Three terms of the Highway Jacobian","mechanisms/highway.npz")
    a=load("grid-lstm");fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    limit=abs(a["grid_memory"][:,:,:,0]).max()
    for axis,ax in enumerate(axs):
        values=a["grid_memory"][:,:,axis,0].T
        im=heat(ax,values,["time memory, component 0","depth memory, component 0"][axis],limit=limit)
        ax.set(xlabel="time index",ylabel="depth index",xticks=range(4),yticks=range(3))
    fig.colorbar(im,ax=axs,label="memory value",shrink=.8)
    save(fig,"grid-memory","A Grid LSTM carries separate memory along time and depth","mechanisms/grid-lstm.npz")
    fig,ax=plt.subplots(figsize=(11,6),layout="constrained")
    for i,route in enumerate(ROUTES):
        rr=[r for r in runs if r["route"]==route]
        vals=[100*r["selected"]["test"]["accuracy"] for r in rr]
        ax.scatter(vals,[i-.12,i,i+.12],color=color(route),s=55)
        ax.plot([min(vals),max(vals)],[i,i],c=color(route),alpha=.4)
        ax.text(101,i,f"{np.mean(vals):.2f}%",va="center",fontsize=9)
    ax.set(yticks=range(len(ROUTES)),yticklabels=[LABELS[r] for r in ROUTES],xlabel="test accuracy (%)",xlim=(0,113),
        title="31 hidden affine layers, width 48: each dot is one seed");ax.invert_yaxis();ax.text(101,-.7,"mean",fontsize=9)
    save(fig,"training-results","27 actual runs selected by validation cross-entropy","results.json")
    groups=[["relu_he","relu_bn","residual_bn"],["selu_lecun","selu_smallinit","selu_dropout","selu_alphadropout"],["highway_carry","highway_neutral"]]
    for group,groupname in zip(groups,["normalization","selu","highway"]):
        fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
        for route in group:
            allval=[];allstep=[]
            for seed in SEEDS:
                folder=OUT/f"{route}-s{seed}";h=json.loads((folder/"history.json").read_text())
                v=np.array([t["validation"]["ce"] for t in h])
                step=np.load(folder/"steps.npz")["loss"]
                smooth=np.convolve(step,np.ones(20)/20,mode="valid")
                axs[0].plot(np.arange(20,len(step)+1),smooth,c=color(route),alpha=.25,lw=.8)
                axs[1].semilogy(range(9),v,c=color(route),alpha=.25,lw=.8)
                allval.append(v);allstep.append(smooth)
            axs[0].plot(np.arange(20,len(step)+1),np.mean(allstep,0),c=color(route),lw=2,label=LABELS[route])
            axs[1].semilogy(range(9),np.mean(allval,0),c=color(route),lw=2,label=LABELS[route])
        axs[0].set(xlabel="actual optimizer update",ylabel="train-mode minibatch CE",title="20-update moving mean")
        axs[1].set(xlabel="epoch",ylabel="validation CE (eval mode)",title="Thin: seeds 17 / 29 / 43; thick: mean")
        for ax in axs:ax.legend(fontsize=8)
        save(fig,"training-"+groupname,"Actual training and validation trajectories: "+groupname,"all route steps.npz and history.json")
    diag=json.loads((OUT/"fixed-weight-diagnostics/results.json").read_text())["runs"]
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for ax,route in zip(axs,["relu_bn","residual_bn"]):
        for seed in SEEDS:
            r=next(r for r in runs if r["route"]==route and r["seed"]==seed)
            d=next(d for d in diag if d["route"]==route and d["seed"]==seed)
            vals=[r["selected"]["train"]["accuracy"],d["fixed_weight_train_mode"]["accuracy"],
                r["selected"]["test"]["accuracy"],d["population_calibrated"]["test"]["accuracy"]]
            ax.plot(range(4),np.array(vals)*100,"o-",label=f"seed {seed}",alpha=.8)
        ax.set(xticks=range(4),xticklabels=["train:\neval","train:\nbatch stats","test:\noriginal","test:\ncalibrated"],
            ylabel="accuracy (%)",ylim=(0,100),title=LABELS[route]);ax.legend(fontsize=9)
    save(fig,"bn-fixed-weight-diagnosis","Training mode and population-statistics calibration at fixed selected weights","fixed-weight-diagnostics/results.json")
    for group,groupname in zip(groups,["normalization","selu","highway"]):
        fig,axs=plt.subplots(1,2,figsize=(12,4.4))
        fig.subplots_adjust(left=.10,right=.98,bottom=.16,top=.86,wspace=.32)
        for route in group:
            initials=[];selected=[]
            for seed in SEEDS:
                f=np.load(OUT/f"{route}-s{seed}/first-step.npz");d=np.load(OUT/f"{route}-s{seed}/selected-diagnostics.npz")
                # CE is batch-averaged. RMS is per element; cross-batch comparisons also require the batch-size factor.
                initials.append([np.sqrt(np.mean(f[f"trace_gradient_a_{j:02}"].astype(float)**2)) for j in range(31)])
                selected.append([np.sqrt(np.mean(d[f"a_{j:02}_gradient"].astype(float)**2)) for j in range(31)])
            for ax,values in zip(axs,[initials,selected]):
                values=np.array(values);ax.semilogy(range(1,32),np.maximum(values.mean(0),1e-30),c=color(route),label=LABELS[route])
                ax.fill_between(range(1,32),np.maximum(values.min(0),1e-30),np.maximum(values.max(0),1e-30),color=color(route),alpha=.1)
        axs[0].set_title("Initial model: train mode, batch 64",fontsize=12);axs[1].set_title("Selected model: eval mode, probe 256",fontsize=12)
        for ax in axs:ax.set(xlabel="hidden affine layer",ylabel="RMS activation gradient");ax.legend(fontsize=8)
        save(fig,"gradients-"+groupname,"Depth profiles of actual activation gradients: "+groupname,"first-step.npz and selected-diagnostics.npz")
    for group,groupname in zip(groups,["normalization","selu","highway"]):
        fig,axs=plt.subplots(1,3,figsize=(14,4),layout="constrained")
        for route in group:
            means=[];pooled=[];var=[]
            for seed in SEEDS:
                d=np.load(OUT/f"{route}-s{seed}/selected-diagnostics.npz")
                means.append([float(d[f"a_{j:02}"].astype(float).mean()) for j in range(31)])
                pooled.append([float(d[f"a_{j:02}"].astype(float).var()) for j in range(31)])
                var.append([float(d[f"a_{j:02}_variance"].mean()) for j in range(31)])
            for ax,values in zip(axs,[means,pooled,var]):
                values=np.array(values);ax.plot(range(1,32),values.mean(0),c=color(route),label=LABELS[route])
                ax.fill_between(range(1,32),values.min(0),values.max(0),color=color(route),alpha=.1)
        axs[0].set_title("Pooled mean");axs[1].set_title("Pooled variance");axs[2].set_title("Mean per-unit variance")
        axs[1].set_yscale("log");axs[2].set_yscale("log")
        for ax in axs:ax.set(xlabel="hidden affine layer",ylabel="activation statistic");ax.legend(fontsize=8)
        save(fig,"moments-"+groupname,"Selected-model activation moments: "+groupname,"selected-diagnostics.npz, fixed 256 training examples")
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,route in zip(axs,["highway_carry","highway_neutral"]):
        for seed in SEEDS:
            d=np.load(OUT/f"{route}-s{seed}/selected-diagnostics.npz")
            means=[float(d[f"gate_{j:02}"].mean()) for j in range(1,31)]
            line,=ax.plot(range(1,31),means,".-",label=f"seed {seed}: mean")
            quantiles=np.array([np.quantile(d[f"gate_{j:02}"],[.1,.9]) for j in range(1,31)])
            ax.fill_between(range(1,31),quantiles[:,0],quantiles[:,1],color=line.get_color(),alpha=.1)
        ax.set(xlabel="Highway block",ylabel="mean transform gate T",ylim=(0,1),title=LABELS[route]);ax.legend(fontsize=9)
    save(fig,"highway-gates","Learned transform gates on 256 training examples","selected-diagnostics.npz")
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,route in zip(axs,["highway_carry","highway_neutral"]):
        for seed in SEEDS:
            rr=json.loads((OUT/f"{route}-s{seed}/lesions-validation.json").read_text())
            ax.plot([r["layer"] for r in rr],[r["ce_difference"] for r in rr],".-",label=f"seed {seed}")
        ax.axhline(0,c="#adb5bd",lw=.8);ax.set(xlabel="block forced to T=0",ylabel="change in validation CE",title=LABELS[route]);ax.legend(fontsize=9)
    save(fig,"highway-lesions","Force one whole transform gate to zero after training","lesions-validation.json, all 1000 validation examples")
    raw=np.load(OUT/"inputs.npz");fig,axs=plt.subplots(2,8,figsize=(10,3),layout="constrained")
    for i,ax in enumerate(axs.ravel()):
        idx=int(raw["probe_indices"][i]);ax.imshow(raw["train_images"][idx],cmap="gray_r",vmin=0,vmax=255)
        ax.set_title(str(raw["train_labels"][idx]),fontsize=11);ax.axis("off")
    save(fig,"mnist-examples","Examples from the actual training split","inputs.npz, first 16 fixed probe indices")
    summary=[]
    for route in ROUTES:
        rr=[r for r in runs if r["route"]==route]
        acc=[r["selected"]["test"]["accuracy"] for r in rr]
        summary.append({"route":route,"label":LABELS[route],"parameters":rr[0]["parameters"],
          "selected_test_accuracy_mean":float(np.mean(acc)),"selected_test_accuracy_min":min(acc),"selected_test_accuracy_max":max(acc),
          "selected_epochs":[r["selected_epoch"] for r in rr],"test_accuracy_by_seed":acc,
          "final_test_accuracy_by_seed":[r["final"]["test"]["accuracy"] for r in rr]})
    save_json(OUT/"table-summary.json",summary)
    save_json("sources/notes/20261115-twentysecond-fordeep2018-computed-assets.json",MANIFEST)
    print(json.dumps({"figures":len(MANIFEST),"summary":summary}),flush=True)
if __name__=="__main__":main()
