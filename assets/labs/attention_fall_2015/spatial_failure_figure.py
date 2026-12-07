"""Draw matched spatial failures from saved best-checkpoint probes."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import training_notebook_tools as T

def draw(training_dir,output_dir):
    t=T.load(training_dir)
    labels=t["metadata"]["spatial"]["labels"]
    cases=[("test",1),("shifted",1),("test",3),("low_contrast",3)]
    fig,axes=plt.subplots(4,3,figsize=(13.5,15),gridspec_kw={"width_ratios":[1,1,1.3]})
    records=[]
    for row,(split,index) in enumerate(cases):
        d=T.data(t,"spatial",split)
        p=T.probe(t,"spatial-attention","best",split,index)
        im=d["images"][index,0]
        side=im.shape[0]
        target=int(d["targets"][index]);prob=T.softmax(p["logits"][0]);pred=T.choose(p["logits"][0])
        ax=axes[row,0];ax.imshow(im,cmap="gray",vmin=0,vmax=1)
        grid=p["grid"][0]
        corners=grid[[0,0,-1,-1],[0,-1,-1,0]]
        ax.add_patch(Polygon((corners+1)*(side-1)/2,closed=True,fill=False,edgecolor="#f5b833",linewidth=2))
        ax.set_xlim(-.5,side-.5);ax.set_ylim(side-.5,-.5)
        ax.set_title(f"{split} / sample {index}",fontsize=12)
        ax=axes[row,1];ax.imshow(p["crop"][0,0],cmap="gray",vmin=0,vmax=1)
        ax.set_title(f"Learned crop: gold {labels[target]}, predicted {labels[pred]}",fontsize=11)
        for ax in axes[row,:2]:ax.set_xticks([]);ax.set_yticks([])
        ax=axes[row,2]
        bars=ax.bar(range(len(labels)),prob,color=["#d18b27" if k==target else "#367c9c" for k in range(len(labels))])
        ax.set_xticks(range(len(labels)),labels);ax.set_ylim(0,1.18)
        ax.set_ylabel("Class probability");ax.set_title(f"p(gold) = {prob[target]:.7g}",fontsize=12)
        ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
        for k,b in enumerate(bars):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.025,f"{prob[k]:.4g}",ha="center",va="bottom",fontsize=10)
        records.append(dict(split=split,index=index,target=labels[target],predicted=labels[pred],probabilities=prob.tolist(),gold_probability=float(prob[target]),translation=p["translation"][0].tolist(),theta=p["theta"][0].tolist()))
    fig.suptitle("Matched pairs at the same selected checkpoint",fontsize=15)
    fig.tight_layout(rect=[0,0,1,.98],h_pad=2.1)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    path=out/"129-spatial-matched-failures.png"
    fig.savefig(path,dpi=150,bbox_inches="tight");plt.close(fig)
    record=dict(model="spatial-attention",stage="best",step=T.stage_step(t,"spatial-attention","best"),source_training=str(Path(training_dir).as_posix()),figure=path.as_posix(),cases=records)
    (out/"129-spatial-matched-failures.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n","utf-8")
    return record

if __name__=="__main__":
    lab=Path(__file__).resolve().parent
    print(json.dumps(draw(lab/"training",lab/"figures"),ensure_ascii=False,indent=2))
