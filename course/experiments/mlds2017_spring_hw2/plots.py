from pathlib import Path
import json,re,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
COLORS={"s2vt":"#2764a0","attention":"#de6b35"}
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"white","axes.titlesize":15,"savefig.facecolor":"white"})

def make_figures(destination=None):
    dest=Path(destination) if destination else ROOT/"figures"
    dest.mkdir(parents=True,exist_ok=True)
    data=json.loads((ROOT/"data/dataset.json").read_text(encoding="utf-8"))
    evaluation=json.loads((ROOT/"outputs/evaluation.json").read_text(encoding="utf-8"))
    figures=[]
    def save(fig,name):
        fig.savefig(dest/name,dpi=150,bbox_inches="tight")
        plt.close(fig);figures.append(str(dest/name))
    fig,axes=plt.subplots(2,1,figsize=(11,8),layout="constrained")
    for name in ["s2vt","attention"]:
        training=json.loads((ROOT/"outputs"/(name+"-training.json")).read_text(encoding="utf-8"))
        h=training["history"];color=COLORS[name]
        axes[0].plot([x["epoch"] for x in h],[x["train_token_cross_entropy"] for x in h],label=name,color=color)
        dev=[x for x in h if "dev_caption_average" in x]
        axes[1].plot([x["epoch"] for x in dev],[x["dev_caption_average"] for x in dev],"o-",label=name,color=color,markersize=4)
        axes[1].scatter([training["best_epoch"]],[training["best_dev_caption_average"]],marker="*",s=240,color=color,edgecolor="black",zorder=5)
    axes[0].set(title="Training on 64 original videos",ylabel="Token cross-entropy",ylim=(0,7))
    axes[1].set(title="Select weights using 16 validation videos",xlabel="Epoch (one reference draw per video)",ylabel="Caption-average BLEU-1",ylim=(0,.3))
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    save(fig,"01-training.png")

    methods=[("Constant caption",evaluation["controls"]["constant_training_caption"]),("S2VT greedy",evaluation["models"]["s2vt"]),
      ("Attention greedy",evaluation["models"]["attention"]),("Attention beam 3",evaluation["models"]["attention_beam3_alpha0.0"]),
      ("Beam 3, length alpha=.6",evaluation["models"]["attention_beam3_alpha0.6"])]
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout="constrained",sharey=True)
    for ax,key,title in zip(axes,["caption_average","joint_multireference"],["Average of single-reference scores","Joint multi-reference score"]):
        values=[x[1][key] for x in methods];y=np.arange(len(methods))
        ax.barh(y,values,color=["#8190a7","#2764a0","#de6b35","#e89d55","#e3bd77"])
        ax.set_yticks(y,[x[0] for x in methods]);ax.set(xlim=(0,1),title=title,xlabel="BLEU-1")
        for i,v in enumerate(values):ax.text(v+.015,i,f"{v:.4f}",va="center")
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    save(fig,"02-metric-aggregation.png")

    vocab=set(data["vocab"]);coverage=[]
    for split,ids in data["splits"].items():
        words=[w for i in ids for s in data["references"][i] for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?",s.lower())]
        coverage.append({"split":split,"unknown":sum(w not in vocab for w in words),"tokens":len(words)})
    fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
    values=[100*x["unknown"]/x["tokens"] for x in coverage]
    ax.bar([x["split"] for x in coverage],values,color=["#2764a0","#7fa6c9","#de6b35"])
    for i,v in enumerate(values):ax.text(i,v+.5,f"{v:.2f}%",ha="center")
    ax.set(title="Words absent from the 527-token vocabulary",ylabel="Unknown token rate (%)",ylim=(0,35))
    save(fig,"03-vocabulary-coverage.png")

    scores=np.array([1.,2.,0.]);weights=np.exp(scores-scores.max());weights/=weights.sum()
    memory=np.array([[1.,0.],[0.,2.],[2.,1.]])
    context=weights@memory
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    axes[0].bar(["state 1","state 2","state 3"],weights,color="#2764a0")
    for i,v in enumerate(weights):axes[0].text(i,v+.015,f"{v:.6f}",ha="center")
    axes[0].set(title="softmax([1, 2, 0])",ylabel="Attention weight",ylim=(0,.8))
    axes[1].bar(["context[0]","context[1]"],context,color="#de6b35")
    for i,v in enumerate(context):axes[1].text(i,v+.03,f"{v:.6f}",ha="center")
    axes[1].set(title="Weighted sum of [1,0], [0,2], [2,1]",ylim=(0,1.8))
    save(fig,"04-attention-arithmetic.png")

    fig,ax=plt.subplots(figsize=(11,5),layout="constrained");ax.set_xlim(0,10);ax.set_ylim(-.2,3.2);ax.axis("off")
    nodes=[(5,3,"BOS"),(2.5,1.8,"A"),(7.5,1.8,"B"),(1,.4,"Aa\n0.306"),(3.5,.4,"Ab\n0.294"),(6.5,.4,"Ba\n0.004"),(9,.4,"Bb\n0.396")]
    for x,y,label in nodes:
        ax.text(x,y,label,ha="center",va="center",fontsize=14,bbox=dict(boxstyle="round,pad=.5",fc="#eef4fa" if label!="Bb\n0.396" else "#fff0df",ec="#66758a"))
    for a,b,label in [(nodes[0],nodes[1],"0.60"),(nodes[0],nodes[2],"0.40"),(nodes[1],nodes[3],"0.51"),(nodes[1],nodes[4],"0.49"),(nodes[2],nodes[5],"0.01"),(nodes[2],nodes[6],"0.99")]:
        ax.annotate("",xy=(b[0],b[1]+.25),xytext=(a[0],a[1]-.2),arrowprops=dict(arrowstyle="->",color="#5c6c83"))
        ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.05,label,ha="center",bbox=dict(fc="white",ec="none",pad=1))
    ax.set_title("Greedy selects Aa; beam width 2 keeps B and finds Bb\nEach leaf is followed by EOS with probability 1.",pad=15)
    save(fig,"05-beam-arithmetic.png")

    saved=np.load(ROOT/"outputs/attention_weights.npz")
    for number,video in enumerate(data["illustration_videos"],start=6):
        ix=list(saved["ids"]).index(video);tokens=list(saved["tokens"][ix]);end=tokens.index(2)+1 if 2 in tokens else len(tokens)
        words=[data["vocab"][int(i)] for i in tokens[:end]];alpha=saved["weights"][ix,:end,:]
        fig,ax=plt.subplots(figsize=(12,max(3.5,.5*end)),layout="constrained")
        im=ax.imshow(alpha,aspect="auto",cmap="YlGnBu",vmin=0,vmax=float(alpha.max()))
        ax.set_yticks(np.arange(end),words);ax.set(title=video+" | attention model, selected epoch 65",xlabel="Recurrent frame-state index (0–79)",ylabel="Predicted token")
        fig.colorbar(im,ax=ax,label="Weight (each row sums to 1)")
        save(fig,f"{number:02}-attention-{video[:-4]}.png")

    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    x=np.arange(2);width=.32
    for offset,control,color,label in [(-width/2,"shuffled_videos","#2764a0","Replace the entire video"),(width/2,"reversed_frames","#de6b35","Reverse the 80 positions")]:
        values=[evaluation["controls"][n+"_"+control]["changed_caption_count"] for n in ["s2vt","attention"]]
        ax.bar(x+offset,values,width,color=color,label=label)
        for i,v in enumerate(values):ax.text(i+offset,v+.6,str(v),ha="center")
    ax.set_xticks(x,["S2VT","Attention"]);ax.set(ylim=(0,50),ylabel="Changed captions out of 50",title="How often does changing the visual input change the output?")
    ax.legend();save(fig,"09-input-controls.png")
    numbers={"toy_attention":{"scores":scores.tolist(),"weights":weights.tolist(),"memory":memory.tolist(),"context":context.tolist()},
      "toy_lstm":{"forget":.8,"previous_cell":.5,"input":.25,"candidate":.4,"output":.6,"cell":.5,"hidden":.6*math.tanh(.5)},
      "vocabulary_coverage":coverage,"figures":figures}
    (ROOT/"outputs/plots-numbers.json").write_text(json.dumps(numbers,indent=2),encoding="utf-8")
    return figures

if __name__=="__main__":
    print(json.dumps(make_figures(),ensure_ascii=False))
