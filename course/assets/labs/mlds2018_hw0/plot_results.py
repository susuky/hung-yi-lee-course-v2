from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def draw_toy(result, target):
    labels=result["vocabulary"];p=result["conditional_probabilities"]
    fig,ax=plt.subplots(figsize=(7,4));ys=list(range(len(labels)))
    ax.barh([y-.18 for y in ys],[p[0][w] for w in labels],height=.36,label="class 0",color="#c85c36")
    ax.barh([y+.18 for y in ys],[p[1][w] for w in labels],height=.36,label="class 1",color="#008b8b")
    ax.set_yticks(ys);ax.set_yticklabels(labels);ax.invert_yaxis();ax.set_xlabel("Smoothed conditional probability")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False);ax.grid(axis="x",alpha=.15);fig.tight_layout();fig.savefig(target,dpi=180);plt.close(fig)

def draw_full(report, directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    rows=report["candidates"];fig,ax=plt.subplots(figsize=(7,4))
    values=[r["validation"]["accuracy"] for r in rows]
    bars=ax.bar(["unigram","unigram + bigram"],values,color=["#496d96","#008b8b"])
    for bar,row in zip(bars,rows):
        c=row["validation"]["confusion_true_rows_predicted_columns"];good=c[0][0]+c[1][1]
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.025,f"{good:,} / {row['validation']['rows']:,}\n{bar.get_height():.4%}",ha="center",va="bottom")
    ax.set(ylim=(0,1),ylabel="Validation accuracy");ax.grid(axis="y",alpha=.15)
    fig.tight_layout();fig.savefig(directory/"validation-comparison.png",dpi=180);plt.close(fig)
    c=report["heldout"]["confusion_true_rows_predicted_columns"]
    fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(c,cmap="Blues",vmin=0)
    ax.set_xticks([0,1]);ax.set_yticks([0,1]);ax.set_xticklabels(["negative 0","positive 1"]);ax.set_yticklabels(["negative 0","positive 1"])
    ax.set(xlabel="Predicted label",ylabel="True label")
    for i in range(2):
        for j in range(2):ax.text(j,i,f"{c[i][j]:,}",ha="center",va="center",fontsize=18,color="white" if c[i][j]>max(map(max,c))*.55 else "#172b36")
    fig.colorbar(im,ax=ax,label="Examples");fig.tight_layout();fig.savefig(directory/"heldout-confusion.png",dpi=180);plt.close(fig)
    row=report["heldout_errors_first_twelve"][1];items=list(reversed(row["explanation"]["contributions"][:10]))
    fig,ax=plt.subplots(figsize=(7,4));v=[x["log_odds_contribution"] for x in items]
    ax.barh([x["feature"] for x in items],v,color=["#008b8b" if x>=0 else "#c85c36" for x in v])
    ax.axvline(0,color="#172b36",lw=.8);ax.set_xlabel("Contribution to log[P(class 1) / P(class 0)]")
    fig.tight_layout();fig.savefig(directory/"error-contributions.png",dpi=180);plt.close(fig)
