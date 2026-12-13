"""Figures from the actual saved FSDD run and hand calculations."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from dlhlp_course_guide2020 import ROOT,OUT,KNOWN,load,read_wave
from dlhlp_course_guide2020_mechanisms import softmax
DEST=ROOT/"assets/experiments/dlhlp-course-guide-2020"
BLUE="#3155c8";ORANGE="#c78221";RED="#c14945";GREEN="#218573"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.titlesize":13,"savefig.facecolor":"white"})
def save(fig,name,manifest):
    path=DEST/(name+".png");fig.savefig(path,dpi=150);plt.close(fig);w,h=Image.open(path).size
    manifest.append(dict(path=path.relative_to(ROOT).as_posix(),width=w,height=h,source="Saved real experiment outputs; no invented measurements"))
def run():
    DEST.mkdir(parents=True,exist_ok=True);m=load("mechanisms.json");r=load("results.json");a=np.load(OUT/"features.npz");manifest=[]
    s=m["same_recording"];x=read_wave(ROOT/s["path"]);i=s["global_index"]
    fig,axs=plt.subplots(2,1,figsize=(10.5,6.5),layout="constrained")
    axs[0].plot(np.arange(len(x))/8000,x,color=BLUE,lw=.8);axs[0].set(xlabel="Seconds",ylabel="PCM amplitude",title=f'{s["file"]}: one recording, two targets')
    axs[0].text(.99,.96,"Digit = 7    |    Speaker = george",ha="right",va="top",transform=axs[0].transAxes,bbox=dict(facecolor="white",edgecolor="none",alpha=.9))
    im=axs[1].imshow(a["raw"][i],origin="lower",aspect="auto",cmap="magma",extent=[0,s["duration"],0,32]);axs[1].set(xlabel="Seconds (resized to 64 positions)",ylabel="Mel channel",title="32 mel channels; log(1 + power)")
    fig.colorbar(im,ax=axs[1],label="Log mel power");save(fig,"01-one-recording",manifest)
    fig,axs=plt.subplots(3,1,figsize=(10.5,7),layout="constrained")
    center=int(np.argmax(abs(x)));lo=max(0,center-40);hi=min(len(x),lo+100);t=np.arange(lo,hi)/8000
    for ax,bits in zip(axs,[4,8,16]):
        step=2./2**bits;q=np.clip(np.rint(x/step)*step,-1,1-step)
        ax.plot(t,x[lo:hi],color="0.5",lw=1,label="Original 16-bit PCM")
        ax.step(t,q[lo:hi],where="mid",color=BLUE if bits==16 else ORANGE,lw=1.4,label=f"{bits}-bit levels")
        item=next(z for z in m["quantization"]if z["bits"]==bits)
        text=f'SNR = {item["snr_db"]:.2f} dB'if item["snr_db"]is not None else"Exact original PCM values"
        ax.set(ylabel="Amplitude",title=f'{bits} bits: {2**bits:,} levels; {text}');ax.legend(loc="upper right",fontsize=9)
    axs[-1].set_xlabel("Seconds");save(fig,"02-quantization",manifest)
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    axs[0].bar(np.arange(10),s["digit_probabilities"],color=[BLUE if n==7 else"#b8c2e3"for n in range(10)]);axs[0].set(xticks=np.arange(10),xlabel="Digit",ylabel="Probability",ylim=(0,1.08),title="Digit-trained model")
    axs[1].bar(KNOWN,s["speaker_probabilities"],color=[GREEN if n==0 else"#b7d9cf"for n in range(4)]);axs[1].set(xlabel="Known speaker",ylabel="Probability",ylim=(0,1.08),title="Speaker-trained model")
    axs[0].text(7,1.01,f'{100*s["digit_probabilities"][7]:.3f}%',ha="center");axs[1].text(0,1.01,f'{100*s["speaker_probabilities"][0]:.3f}%',ha="center")
    fig.suptitle(s["file"]);save(fig,"03-two-targets",manifest)
    fig,axs=plt.subplots(2,1,figsize=(10.5,6.8),layout="constrained")
    for target,color in[("digit",BLUE),("speaker",GREEN)]:
        hist=load(target+"-history.json");steps=[v["step"]for v in hist]
        axs[0].plot(steps,[100*v["dev"][target]["accuracy"]for v in hist],"o-",color=color,label=target)
        axs[1].plot(steps,[v["train_batch_loss"]for v in hist],"o-",color=color,label=target)
    axs[0].set(ylabel="Development accuracy (%)",ylim=(0,105),title="Same initial weights and 600 minibatches; one target per route");axs[0].legend()
    axs[1].set(xlabel="Optimizer update",ylabel="Current minibatch cross-entropy");axs[1].legend();save(fig,"04-learning",manifest)
    values=[];labels=[];denoms=[];colors=[]
    for target,split,noise,label,color in[("digit","known_test",False,"Digits\nknown voices",BLUE),("digit","unseen_test",False,"Digits\nnew voices",BLUE),("digit","known_test",True,"Digits known\n10 dB noise",ORANGE),("digit","unseen_test",True,"Digits new\n10 dB noise",ORANGE),("speaker","known_test",False,"Speakers\nclean",GREEN),("speaker","known_test",True,"Speakers\n10 dB noise",ORANGE)]:
        v=r["routes"][target]["noise10"if noise else"metrics"][split][target];values.append(100*v["accuracy"]);denoms.append(f'{v["correct"]}/{v["scored"]}');labels.append(label);colors.append(color)
    fig,ax=plt.subplots(figsize=(11.5,5.3),layout="constrained");bars=ax.bar(labels,values,color=colors)
    for bar,v,n in zip(bars,values,denoms):ax.text(bar.get_x()+bar.get_width()/2,v+1.5,f"{v:g}%\n{n}",ha="center",fontsize=10)
    ax.set(ylabel="Correct predictions (%)",ylim=(0,112),title="Clean and noisy tests after development-set model selection");save(fig,"05-domain-shift",manifest)
    fig,axs=plt.subplots(1,2,figsize=(11,5.4),layout="constrained")
    for ax,split,label in zip(axs,["known_test","unseen_test"],["Known voices: 20 recordings per digit","New voices: 100 recordings per digit"]):
        matrix=np.array(r["routes"]["digit"]["metrics"][split]["digit"]["confusion"]);ratios=matrix/matrix.sum(1,keepdims=True)*100
        im=ax.imshow(ratios,vmin=0,vmax=100,cmap="Blues")
        for rr in range(10):
            for cc in range(10):
                if matrix[rr,cc]:ax.text(cc,rr,str(matrix[rr,cc]),ha="center",va="center",color="white"if ratios[rr,cc]>55 else"black",fontsize=8)
        ax.set(xticks=range(10),yticks=range(10),xlabel="Predicted digit",ylabel="Actual digit",title=label)
    fig.colorbar(im,ax=axs,label="Within-row percentage");save(fig,"06-digit-confusions",manifest)
    fig,axs=plt.subplots(1,2,figsize=(10.5,5),layout="constrained")
    for ax,noise,title in zip(axs,[False,True],["Clean: 194 / 200","10 dB noise: 154 / 200"]):
        matrix=np.array(r["routes"]["speaker"]["noise10"if noise else"metrics"]["known_test"]["speaker"]["confusion"])
        im=ax.imshow(matrix,vmin=0,vmax=50,cmap="Greens")
        for rr in range(4):
            for cc in range(4):ax.text(cc,rr,str(matrix[rr,cc]),ha="center",va="center",color="white"if matrix[rr,cc]>28 else"black")
        ax.set(xticks=range(4),xticklabels=KNOWN,yticks=range(4),yticklabels=KNOWN,xlabel="Predicted speaker",ylabel="Actual speaker",title=title)
    fig.colorbar(im,ax=axs,label="Recordings (50 per row)");save(fig,"07-speaker-confusions",manifest)
    fig,axs=plt.subplots(1,2,figsize=(11.5,5),layout="constrained");route_names=["initial","digit","speaker"];cols=["#aab1c2",BLUE,GREEN]
    for ax,cond,title in zip(axs,["different_speaker","different_digit"],["Search only other speakers:\nnearest recording says the same digit","Search only other digits:\nnearest recording has the same speaker"]):
        vals=[m["neighbors"][route][cond]["matched"]for route in route_names];bars=ax.bar(["Untrained","Digit-trained","Speaker-trained"],np.array(vals)/2,color=cols)
        for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,v/2+2,f"{v}/200",ha="center")
        ax.set(ylabel="Matched labels (%)",ylim=(0,105),title=title)
    save(fig,"08-neighbor-restrictions",manifest)
    fig,axs=plt.subplots(1,2,figsize=(11.5,5),layout="constrained");f=m["unseen_failure"];n=m["noise_example"]
    axs[0].bar(range(10),f["probabilities"],color=[RED if k==f["predicted_digit"]else"#cad1df"for k in range(10)])
    axs[0].set(xticks=range(10),xlabel="Predicted digit",ylabel="Probability",ylim=(0,1.08),title=f'{f["file"]}\nActual 2; predicted 0')
    xx=np.arange(10);axs[1].bar(xx-.18,n["clean_probabilities"],width=.36,color=BLUE,label="Clean");axs[1].bar(xx+.18,n["noisy_probabilities"],width=.36,color=ORANGE,label="10 dB noise")
    axs[1].set(xticks=range(10),xlabel="Predicted digit",ylabel="Probability",ylim=(0,1.08),title=f'{n["file"]}\nActual 8; clean 8; noisy 6');axs[1].legend();save(fig,"09-real-errors",manifest)
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.7),layout="constrained");man=m["manual"];xx=np.arange(3)
    axs[0].bar(xx,man["probabilities"],color=BLUE);axs[0].set(xticks=xx,xlabel="Class",ylabel="Probability",ylim=(0,1),title="Fixed logits [2, 1, 0]")
    for offset,key,color in[(-.18,"0",BLUE),(.18,"2",ORANGE)]:
        axs[1].bar(xx+offset,man["labels"][key]["gradient"],width=.36,color=color,label=f'Target {key}; loss {man["labels"][key]["loss"]:.3f}')
    axs[1].axhline(0,color="black",lw=.8);axs[1].set(xticks=xx,xlabel="Logit index",ylabel="Cross-entropy gradient",title="The target changes the update direction");axs[1].legend(fontsize=9);save(fig,"10-label-and-gradient",manifest)
    fig,ax=plt.subplots(figsize=(10.5,4.8),layout="constrained");names=list(m["per_speaker"]);vals=[m["per_speaker"][name]for name in names];bars=ax.bar(names,[100*v["accuracy"]for v in vals],color=[BLUE if v["split"]=="known_test"else ORANGE for v in vals])
    for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,100*v["accuracy"]+1.5,f'{100*v["accuracy"]:g}%\n{v["correct"]}/{v["total"]}',ha="center")
    ax.set(ylabel="Digit accuracy (%)",ylim=(0,114),title="Four known speakers and two held-out speakers");save(fig,"11-by-speaker",manifest)
    (OUT/"figures.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(manifest,ensure_ascii=False),flush=True);return manifest
if __name__=="__main__":run()
