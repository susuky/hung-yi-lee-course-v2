"""Eight figures drawn from the official question CSV and measured media metadata."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from root_genai2024_hw1 import ROOT,run
AI="#c96236";NON="#315f8c";GRAY="#8793a0"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","figure.facecolor":"white"})
NAMES={"speech":"Speech Q1-6","singing":"Singing Q7-9","image":"Images Q10-20",
       "text":"Text Q21-33","video":"Videos Q34-40"}

def plot_all(result,out_dir):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True);files=[]
    def save(fig,name,dpi=145):
        path=out/(name+".png");fig.savefig(path,dpi=dpi,bbox_inches="tight",facecolor="white")
        plt.close(fig);files.append(path);return path
    groups=result["modality_summary"];labels=list(groups);y=np.arange(len(labels))
    ai=np.array([groups[k]["ai"] for k in labels]);non=np.array([groups[k]["n"]-groups[k]["ai"] for k in labels])
    fig,ax=plt.subplots(figsize=(10,4.3))
    ax.barh(y,non,color=NON,label="Official: non-AI");ax.barh(y,ai,left=non,color=AI,label="Official: AI")
    for k,(a,n) in enumerate(zip(ai,non)):
        if n:ax.text(n/2,k,str(n),ha="center",va="center",color="white",fontweight="bold")
        if a:ax.text(n+a/2,k,str(a),ha="center",va="center",color="white",fontweight="bold")
    ax.set_yticks(y,[NAMES[k] for k in labels]);ax.invert_yaxis();ax.set_xlim(0,16)
    ax.set_xlabel("Number of questions");ax.set_title("The answer set contains 29 AI and 11 non-AI items")
    ax.legend(loc="lower right");fig.tight_layout();save(fig,"01-answer-composition")

    fig,axes=plt.subplots(1,2,figsize=(12,9),sharex=True)
    for part,ax in enumerate(axes):
        selected=result["rows"][part*20:(part+1)*20];yy=np.arange(len(selected))
        rates=[100*r["student_correct_ratio"] for r in selected]
        ax.barh(yy,rates,color=[AI if r["ai"] else NON for r in selected],height=.7)
        ax.set_yticks(yy,[f"Q{r['question']}" for r in selected]);ax.invert_yaxis()
        for i,value in enumerate(rates):ax.text(value+1,i,f"{value:.1f}%",va="center",fontsize=9)
        ax.set_xlim(0,112);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel("Official per-item correct ratio (%)")
        ax.axvline(50,color=GRAY,linestyle=":",linewidth=1)
    fig.suptitle("Forty question-level ratios, each with its own denominator",fontsize=16,fontweight="bold")
    fig.tight_layout();save(fig,"02-forty-item-ratios")

    fig,ax=plt.subplots(figsize=(11,4.7));x=np.arange(5)
    student=[100*groups[k]["item_mean"] for k in labels]
    always=[100*groups[k]["ai"]/groups[k]["n"] for k in labels]
    b1=ax.bar(x-.19,student,.36,color=NON,label="Equal-item mean of student correct ratios")
    b2=ax.bar(x+.19,always,.36,color=AI,label="Always predict AI")
    ax.bar_label(b1,fmt="%.1f%%",fontsize=9,padding=3);ax.bar_label(b2,fmt="%.1f%%",fontsize=9,padding=3)
    ax.set_ylim(0,116);ax.set_yticks([0,25,50,75,100]);ax.set_xticks(x,[NAMES[k].replace(" ","\n",1) for k in labels])
    ax.set_ylabel("Accuracy under equal question weights (%)")
    ax.set_title("Question mix changes the always-AI baseline")
    ax.legend(loc="upper left",bbox_to_anchor=(0,1.02),fontsize=9,frameon=False)
    fig.tight_layout();save(fig,"03-modality-and-baseline")

    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4.4),gridspec_kw={"width_ratios":[1,1.2]})
    matrix=np.array([[0,11],[0,29]])
    ax.imshow(matrix,cmap="Blues",vmin=0,vmax=29)
    for i in range(2):
        for j in range(2):ax.text(j,i,str(matrix[i,j]),ha="center",va="center",fontsize=24,color="white" if matrix[i,j]>15 else "#142333")
    ax.set_xticks([0,1],["non-AI","AI"]);ax.set_yticks([0,1],["non-AI (11)","AI (29)"])
    ax.set_xlabel("Prediction");ax.set_ylabel("Official label");ax.set_title("Always predict AI")
    values=[100*result["always_ai"]["accuracy"],100*result["always_ai"]["balanced_accuracy"]]
    bars=bx.bar(["Accuracy","Balanced\naccuracy"],values,color=[AI,NON],width=.55);bx.bar_label(bars,fmt="%.1f%%",padding=4)
    bx.set_ylim(0,105);bx.set_ylabel("Score (%)");bx.set_title("29/40 versus (1 + 0)/2")
    fig.tight_layout();save(fig,"04-always-ai-two-scores")

    fig,ax=plt.subplots(figsize=(10,4.5));a=result["audio_files"];yy=np.arange(6)
    ax.scatter([r["original_rate"]/1000 for r in a],yy,s=120,c=[AI if r["ai"] else NON for r in a],label="Original file",marker="o")
    ax.scatter([r["normalized_rate"]/1000 for r in a],yy+.16,s=90,c="#152c3e",label="Converted WAV",marker="x")
    for k,r in enumerate(a):
        ax.plot([r["original_rate"]/1000,r["normalized_rate"]/1000],[k,k+.16],color=GRAY,lw=1,zorder=0)
    ax.axvline(result["config"]["sample_rate_threshold"]/1000,color=GRAY,linestyle="--",label="Rule threshold")
    ax.set_yticks(yy,[f"Q{r['question']}  {'AI' if r['ai'] else 'non-AI'}" for r in a]);ax.invert_yaxis()
    ax.set_xlim(min(12,min(r["normalized_rate"] for r in a)/1000-2),max(28,max(r["normalized_rate"] for r in a)/1000+2))
    ax.set_xlabel("Sample rate (kHz)");ax.set_title("Same six source labels, measured file rates before and after")
    ax.legend(loc="lower right",fontsize=9);fig.tight_layout();save(fig,"05-audio-sample-rates")

    fig,ax=plt.subplots(figsize=(9,4.6));xx=np.arange(2)
    rules=result["metadata_rules"]
    before=[100*rules[k]["original"]["accuracy"] for k in ["audio","images"]]
    after=[100*rules[k]["normalized"]["accuracy"] for k in ["audio","images"]]
    b1=ax.bar(xx-.19,before,.36,color=NON,label="Original files");b2=ax.bar(xx+.19,after,.36,color=AI,label="Normalized copies")
    ax.bar_label(b1,fmt="%.1f%%",padding=3);ax.bar_label(b2,fmt="%.1f%%",padding=3)
    ax.set_xticks(xx,["Audio: sample-rate rule\n6 questions","Images: exact-size rule\n11 questions"])
    ax.set_ylim(0,118);ax.set_ylabel("In-set accuracy (%)")
    ax.set_title("Two metadata rules after actual file conversion")
    ax.legend(loc="upper right",fontsize=9);fig.tight_layout();save(fig,"06-normalization-scores")

    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for i,q in enumerate([12,13]):
        row=next(r for r in result["image_files"] if r["question"]==q)
        for j,stage in enumerate(["source","normalized"]):
            im=Image.open(ROOT/row[stage+"_path"])
            axes[i,j].imshow(im);axes[i,j].axis("off")
            prediction=row["original_prediction" if j==0 else "normalized_prediction"]
            title=f"Q{q}: {'original' if j==0 else 'normalized'} {im.width} x {im.height}\nRule predicts {'AI' if prediction else 'non-AI'}; official {'AI' if row['ai'] else 'non-AI'}"
            axes[i,j].set_title(title,fontsize=11)
    fig.suptitle("Resizing changes the rule output while the source label stays fixed",fontsize=13,fontweight="bold")
    fig.tight_layout();save(fig,"07-image-size-change",110)

    truth=np.array([r["ai"] for r in result["rows"]],dtype=float);p=np.linspace(0,1,201)
    loss=np.mean((p[:,None]-truth[None,:])**2,axis=1)
    fig,ax=plt.subplots(figsize=(9.5,4.8));ax.plot(p,loss,color=NON,lw=2.5)
    for value,offset in [(.51,(-55,20)),(.725,(-35,28)),(.99,(-145,30))]:
        score=float(np.mean((value-truth)**2));ax.scatter([value],[score],color=AI,zorder=3)
        ax.annotate(f"p = {value:g}\nBrier = {score:.6f}",(value,score),xytext=offset,textcoords="offset points",fontsize=10)
    ax.axvline(.5,color=GRAY,ls=":",lw=1);ax.set_xlim(0,1.02);ax.set_ylim(.12,.8)
    ax.set_xlabel("One constant probability of AI, assigned to every question")
    ax.set_ylabel("Mean squared probability error (Brier)")
    ax.set_title("p = .51, .725 and .99 all predict AI: accuracy stays 72.5%")
    fig.tight_layout();save(fig,"08-probability-versus-label")
    return files

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--results",default="experiments/output/root-genai2024-hw1/results.json")
    parser.add_argument("--out",default="experiments/output/root-genai2024-hw1");args=parser.parse_args()
    result=json.loads(Path(args.results).read_text(encoding="utf-8"))
    print(json.dumps([p.as_posix() for p in plot_all(result,args.out)],indent=2))
