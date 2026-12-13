"""Figures from saved Basic Structures I measurements."""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from PIL import Image
from fully_connected_rnn2017 import ROOT, save_json
OUT=ROOT/"experiments/output/fully-connected-rnn-2017"
DEST=ROOT/"assets/diagrams/fully-connected-rnn-2017"
PNG=OUT/"figures"
COLORS=["#1976A3","#C55A17","#3C8D65","#A4437A","#8065A8","#B18113"]
ADD=["rnn16","rnn33","lstm16-b0","lstm16-b1","gru16","gru19"]
TAG=["frame-mlp16","window7-mlp16","rnn-delay0","rnn-delay3","birnn11"]
LABEL={"rnn16":"RNN 16","rnn33":"RNN 33","lstm16-b0":"LSTM 16, b_f=0","lstm16-b1":"LSTM 16, b_f=1","gru16":"GRU 16","gru19":"GRU 19","frame-mlp16":"Frame MLP","window7-mlp16":"Window-7 MLP","rnn-delay0":"RNN, delay 0","rnn-delay3":"RNN, delay 3","birnn11":"BiRNN 11+11"}
plt.rcParams.update({"font.size":11,"axes.titlesize":13,"axes.labelsize":11,"figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white","font.family":"DejaVu Sans"})
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def finish(fig,name,index):
    if fig.get_layout_engine() is None: fig.tight_layout(pad=1.3)
    path=PNG/f"{name}.png";fig.savefig(path,dpi=150,bbox_inches="tight");plt.close(fig)
    im=Image.open(path).convert("RGB");web=DEST/f"{name}.webp";im.save(web,quality=94)
    index.append({"id":name,"kind":"computed","path":str(web.relative_to(ROOT)).replace("\\","/"),"png":str(path.relative_to(ROOT)).replace("\\","/"),"width":im.width,"height":im.height})
def annotate_matrix(ax,a,title,rowlabels=None,collabels=None,vmin=None,vmax=None,cmap="RdBu_r",fmt=".2f"):
    a=np.array(a);vmax=vmax if vmax is not None else max(float(np.abs(a).max()),1e-6);vmin=vmin if vmin is not None else -vmax
    ax.imshow(a,cmap=cmap,vmin=vmin,vmax=vmax,aspect="auto")
    ax.set_title(title)
    if rowlabels is not None:ax.set_yticks(range(len(rowlabels)),rowlabels)
    if collabels is not None:ax.set_xticks(range(len(collabels)),collabels)
    for j in range(a.shape[0]):
        for k in range(a.shape[1]):
            normalized=(a[j,k]-vmin)/(vmax-vmin)
            color="white" if abs(normalized-.5)>.31 else "#111111"
            ax.text(k,j,format(float(a[j,k]),fmt),ha="center",va="center",color=color,fontsize=12)
def run():
    DEST.mkdir(parents=True,exist_ok=True);PNG.mkdir(exist_ok=True)
    allruns=read(OUT/"results.json");m=read(OUT/"mechanisms.json");s=read(OUT/"summary.json")
    runs={(q["config"]["task"],q["config"]["code"],q["seed"]):q for q in allruns}
    idx=[]
    fig,axes=plt.subplots(1,4,figsize=(12,3),gridspec_kw={"width_ratios":[3,3,1,2]})
    annotate_matrix(axes[0],m["fully_connected"]["X"],"Two examples X",["example 1","example 2"],["x1","x2","x3"])
    annotate_matrix(axes[1],m["fully_connected"]["W"],"W: output rows",["neuron 1","neuron 2"],["input 1","input 2","input 3"])
    annotate_matrix(axes[2],np.array(m["fully_connected"]["b"])[:,None],"Bias",["1","2"],["b"])
    annotate_matrix(axes[3],m["fully_connected"]["z"],"X W.T + b",["example 1","example 2"],["z1","z2"])
    finish(fig,"fc-affine",idx)
    fig,ax=plt.subplots(figsize=(8,4.5))
    table=np.array([m["lstm_step"][k] for k in ["previous_c","f","i","g","o","c","h"]])
    annotate_matrix(ax,table,"One LSTM update",["previous c","forget f","input i","candidate g","output o","new c","new h"],["coordinate 1","coordinate 2"],fmt=".4f")
    finish(fig,"lstm-step",idx)
    fig,axes=plt.subplots(1,3,figsize=(10,3.3))
    annotate_matrix(axes[0],m["gru_step"]["U"],"Recurrent matrix U",["row 1","row 2"],["col 1","col 2"],fmt=".1f")
    annotate_matrix(axes[1],np.array([m["gru_step"]["previous_h"],m["gru_step"]["r"]]),"Input and reset",["previous h","reset r"],["1","2"],fmt=".2f")
    annotate_matrix(axes[2],np.array([m["gru_step"]["U_reset_h"],m["gru_step"]["reset_U_h"]]),"Order changes the result",["U (r * h)","r * (U h)"],["1","2"],fmt=".2f")
    finish(fig,"gru-reset-order",idx)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for k,bias in enumerate(m["direct_memory"]["bias"]):
        axes[0].semilogy(m["direct_memory"]["horizons"],m["direct_memory"]["direct_path"][k],"o-",color=COLORS[k],label=f"b_f={bias:g}, f={m['direct_memory']['initial_forget'][k]:.3f}")
    axes[0].set(xlabel="Number of steps",ylabel="Direct cell-path derivative",title="Holding each forget gate fixed");axes[0].legend()
    fb=m["direct_memory"]["feedback_example"]
    axes[1].bar(["Explicit cell path","Total derivative"],[fb["explicit_path"],fb["total_derivative"]],color=COLORS[:2])
    axes[1].set(ylabel="Derivative w.r.t. initial cell",title="When f also depends on c")
    for i,v in enumerate([fb["explicit_path"],fb["total_derivative"]]):axes[1].text(i,v,f"{v:.6f}",ha="center",va="bottom")
    finish(fig,"forget-paths",idx)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for k,(name,q) in enumerate(m["rnn_chains"].items()):
        axes[0].plot(range(1,65),q["hidden"],label=name.replace("_"," "),color=COLORS[k])
        axes[1].semilogy(range(1,65),np.abs(q["derivative"]),color=COLORS[k])
    axes[0].set(xlabel="Step",ylabel="Hidden value",title="Scalar tanh recurrence");axes[0].legend(fontsize=9)
    axes[1].set(xlabel="Step",ylabel="Absolute derivative",title="Product of w (1 - h_t^2)")
    finish(fig,"rnn-gradient-chains",idx)
    fig,ax=plt.subplots(figsize=(10,4.8));ax.set(xlim=(-.5,7.8),ylim=(-.5,4.1));ax.axis("off")
    for lev,groups in enumerate(m["pyramid"]["levels"]):
        width=8/len(groups)
        for j,vals in enumerate(groups):
            x=j*width;y=3-lev
            rect=plt.Rectangle((x,y),width-.15,.6,facecolor=COLORS[lev],alpha=.2,edgecolor=COLORS[lev],lw=1.5);ax.add_patch(rect)
            ax.text(x+(width-.15)/2,y+.3,"["+", ".join(str(int(v)) for v in vals)+"]",ha="center",va="center",fontsize=10)
        ax.text(-.3,y+.3,f"{len(groups)}",ha="right",va="center",fontweight="bold")
    ax.set_title("Adjacent pairs are concatenated; lengths 8 -> 4 -> 2 -> 1")
    finish(fig,"pyramid-concatenation",idx)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for ax,task,codes in zip(axes,["addition","tagging"],[ADD,TAG]):
        counts=[s["routes"][task+"/"+c]["parameters"] for c in codes]
        ax.barh(range(len(codes)),counts,color=COLORS[:len(codes)])
        ax.set_yticks(range(len(codes)),[LABEL[c] for c in codes]);ax.invert_yaxis()
        for i,n in enumerate(counts):ax.text(n+8,i,str(n),va="center")
        ax.set(xlabel="Trainable parameters",xlim=(0,max(counts)*1.19),title=task.capitalize())
    finish(fig,"parameter-counts",idx)
    fig,ax=plt.subplots(figsize=(11,3));ax.axis("off")
    labels=[["input"]+[f"x{i}" for i in range(1,9)]+["0","0","0"],["target at output"]+["--"]*3+[f"y{i}" for i in range(1,9)]]
    tab=ax.table(cellText=labels,loc="center",cellLoc="center",colWidths=[.14]+[.075]*11);tab.auto_set_font_size(False);tab.set_fontsize(12);tab.scale(1,2.4)
    for (r,c),cell in tab.get_celld().items():
        if c==0:cell.set_facecolor("#E7EDF2")
        elif r==0 and c>=9:cell.set_facecolor("#EEEEEE")
        elif r==1 and c>=4:cell.set_facecolor("#DCEEDF")
    ax.set_title("Delay 3: y_t is scored at network step t + 3",pad=22)
    finish(fig,"target-delay-alignment",idx)
    data=np.load(OUT/"addition/inputs.npz")
    fig,axes=plt.subplots(2,1,figsize=(11,5),sharex=True)
    for j,ax in enumerate(axes):
        x=data["test__x"][j];mask=x[:,1].astype(bool)
        ax.bar(np.arange(1,33),x[:,0],color=np.where(mask,"#C55A17","#BDD0DA"))
        ax.scatter(np.flatnonzero(mask)+1,x[mask,0],color="#8C3010",marker="*",s=100,zorder=3)
        ax.axhline(0,color="#555555",lw=.7);ax.set(ylabel="Value",title=f"Example {j}: marked sum = {data['test__y'][j,0]:.4f}")
    axes[-1].set_xlabel("Step");finish(fig,"addition-data",idx)
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    for ax,code in zip(axes.flat,ADD):
        for k,seed in enumerate([17,29,43]):
            q=runs[("addition",code,seed)];hist=q["history"]
            ax.semilogy([v["epoch"] for v in hist],[v["validation"]["mse"] for v in hist],color=COLORS[k],linestyle=["-","--",":"][k],label=f"seed {seed}")
            ax.scatter(q["selected_epoch"],hist[q["selected_epoch"]]["validation"]["mse"],marker="o",s=23,color=COLORS[k])
        ax.set(title=LABEL[code],xlabel="Epoch",ylabel="Validation MSE");ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=9);finish(fig,"addition-learning",idx)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharey=True)
    for ax,codes,title in zip(axes,[["rnn16","lstm16-b0","lstm16-b1","gru16"],["rnn33","lstm16-b0","gru19"]],["Same hidden width 16","About 1,200 parameters"]):
        for code in codes:
            k=ADD.index(code);v=s["routes"]["addition/"+code]
            values=np.array([v["selected"][split]["mse"] for split in ["test","test-2x","test-3x"]])
            ax.semilogy([32,64,96],values.mean(axis=1),marker=["o","s","^","v","D","P"][k],linestyle=["-","--","-.",":","--","-."][k],color=COLORS[k],label=LABEL[code])
            for seedidx,marker in enumerate(["x","+","s"]):ax.scatter([32,64,96],values[:,seedidx],marker=marker,color=COLORS[k],s=25,alpha=.7)
        base=read(OUT/"addition/baseline.json");ax.semilogy([32,64,96],[base[k]["mse"] for k in ["test","test-2x","test-3x"]],"k--",lw=1,label="Training-mean baseline")
        ax.set(xlabel="Test length (training length: 32)",ylabel="Selected-checkpoint test MSE",title=title);ax.legend(fontsize=8);ax.grid(alpha=.2)
    finish(fig,"addition-length",idx)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for code in ADD:
        k=ADD.index(code);q=s["routes"]["addition/"+code];n=q["parameters"]
        for ax,split in zip(axes,["test","test-3x"]):
            ax.scatter([n]*3,q["selected"][split]["mse"],color=COLORS[k],marker=["o","s","^","v","D","P"][k],label=LABEL[code])
            ax.set(xlabel="Trainable parameters",ylabel="MSE",yscale="log",title=f"Test length {32 if split=='test' else 96}")
    axes[1].legend(fontsize=8);finish(fig,"addition-budget",idx)
    fig,axes=plt.subplots(2,3,figsize=(11,7))
    for j,code in enumerate(["rnn33","lstm16-b0","gru19"]):
        p=np.load(OUT/"addition"/f"{code}-seed-17"/"predictions.npz")
        for i,split in enumerate(["test","test-3x"]):
            ax=axes[i,j];truth=data[split+"__y"][:,0];pred=p["selected__"+split][:,0]
            ax.scatter(truth,pred,s=5,alpha=.3,color=COLORS[ADD.index(code)])
            lo=min(-2,float(pred.min()));hi=max(2,float(pred.max()))
            ax.plot([lo,hi],[lo,hi],"k--",lw=.8)
            ax.set(xlabel="True sum",ylabel="Prediction",title=f"{LABEL[code]}, T={32 if i==0 else 96}",xlim=(-2,2),ylim=(lo,hi))
    finish(fig,"addition-predictions",idx)
    fig,axes=plt.subplots(2,1,figsize=(11,5.6),sharex=True,layout="constrained",gridspec_kw={"height_ratios":[1,3]})
    x=data["test__x"][0];axes[0].bar(range(32),x[:,0],color=np.where(x[:,1]>0,"#C55A17","#BDD0DA"));axes[0].set_ylabel("Value")
    grads=np.stack([np.load(OUT/"addition"/f"{code}-seed-17"/"probes.npz")["input_gradient"][0,:,0] for code in ADD])
    limit=max(1,float(np.abs(grads).max()));im=axes[1].imshow(grads,cmap="RdBu_r",vmin=-limit,vmax=limit,aspect="auto")
    axes[1].set_yticks(range(6),[LABEL[c] for c in ADD]);axes[1].set(xlabel="Input step (zero based)",title="Derivative of predicted sum w.r.t. value; seed 17, example 0")
    for ax in axes:
        for t in np.flatnonzero(x[:,1]):ax.axvline(t,color="#555555",ls=":",lw=.8)
    for ax in axes: ax.set_xlim(-.5,31.5)
    fig.colorbar(im,ax=axes.tolist(),label="Derivative",fraction=.035,pad=.02);finish(fig,"addition-input-gradients",idx)
    p=np.load(OUT/"addition/lstm16-b0-seed-17/probes.npz")
    fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True,layout="constrained")
    for ax,key in zip(axes,["i","f","o"]):
        im=ax.imshow(p[key][0].T,aspect="auto",vmin=0,vmax=1,cmap="viridis");ax.set(ylabel="Cell",title={"i":"Input gate","f":"Forget gate","o":"Output gate"}[key])
        for t in np.flatnonzero(p["x"][0,:,1]):ax.axvline(t,color="white",ls=":",lw=.9)
    axes[-1].set_xlabel("Step (zero based)");fig.colorbar(im,ax=axes.tolist(),label="Gate value",fraction=.025,pad=.02);finish(fig,"lstm-trained-gates",idx)
    fig,axes=plt.subplots(2,1,figsize=(11,5.5),sharex=True)
    for ax,key in zip(axes,["c","h"]):
        im=ax.imshow(p[key][0].T,aspect="auto",cmap="RdBu_r",vmin=-max(1,float(np.abs(p[key][0]).max())),vmax=max(1,float(np.abs(p[key][0]).max())));ax.set(ylabel="Cell",title=f"{key}: seed 17, first test example")
        fig.colorbar(im,ax=ax)
        for t in np.flatnonzero(p["x"][0,:,1]):ax.axvline(t,color="black",ls=":",lw=.7)
    axes[-1].set_xlabel("Step (zero based)");finish(fig,"lstm-trained-states",idx)
    fig,axes=plt.subplots(2,3,figsize=(11,7),sharex=True,sharey=True)
    for ax,code in zip(axes.flat,ADD):
        for k,seed in enumerate([17,29,43]):
            p=np.load(OUT/"addition"/f"{code}-seed-{seed}"/"probes.npz")
            dy=(p["y"]-p["first_value_zeroed_target"])[:,0];dp=(p["prediction"]-p["first_value_zeroed_prediction"])[:,0]
            ax.scatter(dy,dp,color=COLORS[k],marker=["o","s","^"][k],s=18,alpha=.75,label=f"seed {seed}")
        ax.plot([-1,1],[-1,1],"k--",lw=.8);ax.set(title=LABEL[code],xlabel="Removed marked value",ylabel="Change in prediction");ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8);finish(fig,"addition-counterfactual",idx)
    tag=np.load(OUT/"tagging/inputs.npz");x=tag["test__x"][0];y=tag["test__y"][0]
    fig,axes=plt.subplots(2,1,figsize=(11,4.6),sharex=True)
    axes[0].bar(np.arange(32)+1,x[:,4],color=np.where(np.arange(32)%4==3,"#C55A17","#BDD0DA"));axes[0].set(ylabel="Signal",title="The fourth step reveals each independent block label")
    axes[1].step(np.arange(32)+1,y,where="mid",color="#1976A3");axes[1].set(ylabel="Target",xlabel="Step",yticks=[0,1])
    for ax in axes:
        for t in range(4,32,4):ax.axvline(t+.5,color="#888888",lw=.7,ls=":")
    finish(fig,"tagging-data",idx)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for k,code in enumerate(TAG):
        a=np.array([[h["validation"]["cross_entropy"] for h in runs[("tagging",code,seed)]["history"]] for seed in [17,29,43]])
        b=np.array([[h["validation"]["accuracy"] for h in runs[("tagging",code,seed)]["history"]] for seed in [17,29,43]])
        for ax,v in zip(axes,[a,b]):
            ax.plot(range(11),v.mean(axis=0),color=COLORS[k],linestyle=["-","--","-.",":",(0,(3,1,1,1))][k],marker=["o","s","^","v","D"][k],markersize=3,label=LABEL[code]);ax.fill_between(range(11),v.min(axis=0),v.max(axis=0),color=COLORS[k],alpha=.12)
    axes[0].set(yscale="log",xlabel="Epoch",ylabel="Validation cross-entropy",title="Mean and min-max of three seeds");axes[0].axhline(.75*math.log(2),ls=":",color="black",lw=1)
    axes[1].set(xlabel="Epoch",ylabel="Validation accuracy",ylim=(.45,1.02));axes[1].axhline(.625,ls=":",color="black",lw=1);axes[1].legend(fontsize=8)
    finish(fig,"tagging-learning",idx)
    fig,ax=plt.subplots(figsize=(10,4.7));width=.14
    for k,code in enumerate(TAG):
        vals=np.array(s["routes"]["tagging/"+code]["selected"]["test"]["phase_accuracy"])
        ax.bar(np.arange(4)+(k-2)*width,vals.mean(axis=0),width,color=COLORS[k],hatch=["","//","\\\\","xx",".."][k],label=LABEL[code])
    ax.axhline(.5,color="#444444",ls=":",lw=1);ax.set(xticks=range(4),xticklabels=["phase 1","phase 2","phase 3","phase 4: reveal"],ylabel="Test accuracy",ylim=(0,1.1),title="Selected checkpoints; three-seed mean");ax.legend(ncol=3,fontsize=9,loc="lower center",bbox_to_anchor=(.5,1.02));ax.set_title("Selected checkpoints; three-seed mean",pad=65)
    finish(fig,"tagging-phase-accuracy",idx)
    jac=np.load(OUT/"causality-jacobians.npz")
    fig,axes=plt.subplots(2,3,figsize=(12,8.3))
    vmax=max(float(np.abs(jac[code+"__signal_jacobian"]).max()) for code in TAG)
    for ax,code in zip(axes.flat,TAG):
        a=np.log10(np.maximum(np.abs(jac[code+"__signal_jacobian"]),1e-8))
        im=ax.imshow(a,origin="upper",aspect="equal",cmap="magma",vmin=-8,vmax=math.log10(vmax))
        ax.plot([0,31],[0,31],color="cyan",lw=.6)
        ax.set(title=LABEL[code],xlabel="Input step (zero based)",ylabel="Output target step")
    axes.flat[-1].axis("off");fig.colorbar(im,ax=axes.flat[-1],location="left",label="log10 |d P(class 1) / d signal|");finish(fig,"tagging-causality",idx)
    fig,ax=plt.subplots(figsize=(11,4.5))
    ax.step(np.arange(32),jac["y"],where="mid",color="black",lw=2,label="True label")
    for k,code in enumerate(TAG):ax.plot(range(32),jac[code+"__probability"],color=COLORS[k],ls=["-","--",":","-.","-"][k],label=LABEL[code],alpha=.85)
    ax.set(xlabel="Target step (zero based)",ylabel="P(class 1)",title="Same 32-step test example, seed 17",ylim=(-.04,1.06));ax.legend(ncol=3,fontsize=9,loc="lower center",bbox_to_anchor=(.5,1.02));ax.set_title("Same 32-step test example, seed 17",pad=65);finish(fig,"tagging-probabilities",idx)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    for k,code in enumerate(TAG):
        q=s["routes"]["tagging/"+code]
        for j,(ax,metric) in enumerate(zip(axes,["accuracy","cross_entropy"])):
            vals=np.array([q["selected"][split][metric] for split in ["test","test-2x"]])
            ax.plot([32,64],vals.mean(axis=1),marker=["o","s","^","v","D"][k],linestyle=["-","--","-.",":","--"][k],color=COLORS[k],label=LABEL[code])
            for n in range(3):ax.scatter([32,64],vals[:,n],s=16,color=COLORS[k],alpha=.5)
            ax.set(xlabel="Test length",ylabel=metric.replace("_"," "),title="Train length 32; saved selected weights")
    axes[0].set_ylim(.60,1.02);axes[1].set_yscale("log");axes[1].legend(fontsize=8);finish(fig,"tagging-length",idx)
    save_json(OUT/"figure-index.json",idx)
    print(json.dumps({"figures":len(idx),"images":idx},ensure_ascii=False),flush=True)
    return idx
if __name__=="__main__":run()
