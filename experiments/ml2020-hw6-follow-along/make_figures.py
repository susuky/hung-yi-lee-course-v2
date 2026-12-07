"""Plot saved, post-PNG measurements from the 200-image HW6 experiment."""
from pathlib import Path
import argparse, json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path("results.json"))
    p.add_argument("--png",type=Path,default=Path("examples"))
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--output",type=Path,default=Path("figures"))
    args=p.parse_args()
    r=json.loads(args.results.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        path=args.output/(name+".png")
        fig.savefig(path,dpi=150,facecolor="white",bbox_inches="tight")
        plt.close(fig)
        Image.open(path).convert("RGB").save(args.output/(name+".webp"),quality=92)
        print(name)
    eps=[2,6,8]
    fig,ax=plt.subplots(figsize=(9,5.1))
    for model,color,label in [("vgg16","#1d4ed8","VGG16 (gradient source)"),("densenet121","#c2410c","DenseNet121 (transfer)")]:
        vals=[100*r["methods"][f"vgg16-fgsm-{e}"]["png"][model]["error_rate_all"] for e in eps]
        ax.plot(eps,vals,"o-",color=color,label=label,lw=2.3)
        for e,v in zip(eps,vals):
            row=r["methods"][f"vgg16-fgsm-{e}"]["png"][model]
            ax.annotate(f'{row["error_count"]}/200 ({v:.1f}%)',(e,v),xytext=(0,-22 if model=="vgg16" else 10),textcoords="offset points",ha="center",fontsize=10)
    ax.set(xlabel="FGSM budget (0–255 pixel levels)",ylabel="All-image error rate after PNG (%)",xticks=eps,ylim=(0,108),xlim=(1.1,8.9),title="One gradient source, two evaluation models")
    ax.grid(axis="y",alpha=.2)
    ax.legend(loc="lower right")
    save(fig,"epsilon-transfer")

    keys=["vgg16-fgsm-8","vgg16-ifgsm-8","densenet121-fgsm-8"]
    names=["VGG16 / FGSM 8","VGG16 / I-FGSM 8 (4 x 2)","DenseNet121 / FGSM 8"]
    mat=np.array([[r["methods"][k]["png"][m]["error_rate_all"]*100 for m in ["vgg16","densenet121"]] for k in keys])
    fig,ax=plt.subplots(figsize=(9,4.8))
    im=ax.imshow(mat,cmap="Blues",vmin=0,vmax=100,aspect="auto")
    ax.set_xticks([0,1],["VGG16","DenseNet121"])
    ax.set_yticks(range(3),names)
    ax.set_xlabel("Evaluation model")
    ax.set_title("Transfer at the same 8-level budget (all-image error)")
    for i,k in enumerate(keys):
        for j,m in enumerate(["vgg16","densenet121"]):
            s=r["methods"][k]["png"][m]
            ax.text(j,i,f'{100*s["error_rate_all"]:.1f}%\n{s["error_count"]}/200',ha="center",va="center",color="white" if mat[i,j]>55 else "#10243a",fontsize=13,fontweight="bold")
    fig.colorbar(im,ax=ax,label="Error rate (%)",shrink=.9)
    save(fig,"transfer-matrix")

    for row in r["top3"]:
        fig,axs=plt.subplots(2,2,figsize=(11,7.6),gridspec_kw={"height_ratios":[1.5,1]})
        for j,(stage,folder,title,color) in enumerate([
            ("clean",args.data/"images","Original","#1d4ed8"),
            ("adversarial",args.png,"I-FGSM: 8 levels, 4 x 2","#c2410c")]):
            axs[0,j].imshow(Image.open(folder/row["name"]))
            axs[0,j].set_title(title);axs[0,j].axis("off")
            top=row[stage]
            vals=[x["probability"]*100 for x in top]
            labels=[x["label"] for x in top]
            ax=axs[1,j]
            ax.barh(range(3),vals,color=color)
            ax.set_yticks(range(3),labels)
            ax.invert_yaxis();ax.set_xlim(0,105)
            ax.set_xlabel("Probability across all 1000 classes (%)")
            for i,v in enumerate(vals):
                ax.text(v+1 if v<88 else v-1,i,f"{v:.6g}%",ha="left" if v<88 else "right",va="center",color="black" if v<88 else "white",fontsize=11)
        fig.suptitle(row["name"]+" — true label: "+row["true_name"]+"; VGG16",fontsize=14)
        fig.tight_layout(rect=(0,0,1,.97))
        save(fig,"top3-"+Path(row["name"]).stem)

    fig,axs=plt.subplots(1,2,figsize=(12,5.2),sharey=True)
    for ax,model in zip(axs,["vgg16","densenet121"]):
        clean=[r["clean"][model]["accuracy"]*100]+[r["defense"][f]["models"][model]["clean_filtered"]["accuracy"]*100 for f in ["median","gaussian"]]
        adv=[r["methods"]["vgg16-ifgsm-8"]["png"][model]["accuracy"]*100]+[r["defense"][f]["models"][model]["adversarial_filtered"]["accuracy"]*100 for f in ["median","gaussian"]]
        x=np.arange(3)
        for pos,vals,color,label in [(x-.18,clean,"#1d4ed8","Clean input"),(x+.18,adv,"#c2410c","Adversarial input")]:
            bars=ax.bar(pos,vals,.34,color=color,label=label)
            ax.bar_label(bars,labels=[f"{v:.1f}" for v in vals],padding=3,fontsize=10)
        ax.set(title=model.upper(),xticks=x,xticklabels=["No filter","Median 3x3","Gaussian sigma=1"],ylim=(0,110),ylabel="Accuracy on 200 images (%)")
        ax.grid(axis="y",alpha=.2)
    axs[0].legend(loc="upper left",bbox_to_anchor=(0,-.15),ncol=2)
    fig.suptitle("Smoothing the same clean images and saved I-FGSM images",fontsize=14)
    fig.tight_layout()
    save(fig,"defense-results")

if __name__=="__main__":
    main()
