"""Figures from the saved real features and executable calculations."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
import ml2023_hw11_train as m

plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],
                     "axes.unicode_minus":False,"font.size":11})
COLORS=plt.get_cmap("tab10")
ARM_COLORS={"mixed_zero":"#3b73a4","dann":"#d25b35"}
NAMES=["horse","bed","clock","apple","cat","plane","television","dog","dolphin","spider"]

def save(fig,path):
    fig.savefig(path,dpi=150,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return Path(path).as_posix()

def clean_map(ax):
    ax.set(xlim=(-.04,1.04),ylim=(-.04,1.04),xticks=[0,.5,1],yticks=[0,.5,1])
    ax.set_aspect("equal")
    ax.grid(alpha=.12)

def class_points(ax,coords,labels,size=7):
    for label in range(10):
        take=labels==label
        ax.scatter(coords[take,0],coords[take,1],s=size,color=COLORS(label),alpha=.75,linewidths=0)

def class_legend(fig,y):
    handles=[Line2D([],[],marker="o",linestyle="",color=COLORS(i),label=f"{i} {NAMES[i]}")
             for i in range(10)]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,y),ncol=5,fontsize=9)

def sample_images(result,out):
    rows,_,_=m.load_data()
    fig,axes=plt.subplots(3,10,figsize=(15,5.8))
    for c in range(10):
        source=next(r for r in rows["train"] if r["label"]==c)
        target=rows["target"][c]
        with Image.open(m.ROOT/source["path"]) as im:
            axes[0,c].imshow(im.convert("RGB"))
        axes[0,c].set_title(f"{c} {NAMES[c]}\nID {source['id']}",fontsize=9)
        axes[1,c].imshow(m.core.image_tensor(source)[0],cmap="gray",vmin=0,vmax=1)
        axes[2,c].imshow(m.core.image_tensor(target)[0],cmap="gray",vmin=0,vmax=1)
        axes[2,c].set_title(f"target {target['id']}",fontsize=9)
        for row in range(3): axes[row,c].axis("off")
    fig.suptitle("固定影像：來源照片 → 同張照片的 Canny；下排為獨立目標樣本",fontsize=15)
    fig.tight_layout()
    return save(fig,out/"01-fixed-images.png")

def affinity_plots(math_result,out):
    data=math_result["tsne"]
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,key,title in zip(axes,["conditional","joint_p","joint_q"],
                            ["逐點條件機率（每列和為 1）","對稱 P（整張和為 1）","二維 Q（整張和為 1）"]):
        a=np.array(data[key]);im=ax.imshow(a,cmap="Blues",vmin=0,vmax=a.max())
        for i in range(4):
            for j in range(4):
                ax.text(j,i,f"{a[i,j]:.3f}",ha="center",va="center",
                        color="white" if a[i,j]>.55*a.max() else "#16324d")
        ax.set(xticks=range(4),yticks=range(4),xlabel="鄰居 j",ylabel="中心 i",title=title)
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
    fig.suptitle(f"四點 [0, 1, 3, 10]，perplexity = {data['perplexity']:g}",fontsize=15)
    fig.tight_layout()
    first=save(fig,out/"02-affinities.png")
    fig,ax=plt.subplots(figsize=(9,4.5))
    for k,row in enumerate(data["perplexity_probes"]):
        ax.bar(np.arange(3)+(k-1)*.25,row["point0_probabilities"][1:],width=.25,
               label=f"perplexity {row['perplexity']:g}；σ={row['sigma0']:.3f}")
    ax.set(xticks=range(3),xticklabels=["x=1","x=3","x=10"],ylabel="p(j | 中心 x=0)",
           ylim=(0,1),title="提高 perplexity，讓同一中心分配機率給較遠的點")
    ax.legend(fontsize=10);ax.grid(axis="y",alpha=.2);fig.tight_layout()
    return [first,save(fig,out/"03-perplexity.png")]

def source_stages(result,out):
    stages=result["config"]["stages"]
    fig,axes=plt.subplots(2,len(stages),figsize=(4.3*len(stages),8.7))
    for row,(name,arm) in enumerate(result["arms"].items()):
        for col,snap in enumerate(arm["snapshots"]):
            a=np.load(m.ROOT/snap["features_file"])
            ax=axes[row,col]
            class_points(ax,m.normalized_for_display(a["source_map"]),a["source_labels"])
            clean_map(ax)
            ax.set_title(f"λ={arm['lambda']:g}，完成 {snap['completed_epochs']} 輪\n"
                         f"來源訓練 {snap['train']['accuracy']:.1%}；驗證 {snap['valid']['accuracy']:.1%}",fontsize=11)
    fig.suptitle("Q1：每階段以同一批來源特徵重新擬合 t-SNE",fontsize=16)
    class_legend(fig,.01)
    fig.tight_layout(rect=(0,.09,1,.96))
    return save(fig,out/"04-source-stages.png")

def joint_pair(result,out,arm_name="dann"):
    arm=result["arms"][arm_name]
    fig,axes=plt.subplots(2,len(arm["snapshots"]),figsize=(13,9))
    ns=result["data"]["counts"]["train"]
    for col,snap in enumerate(arm["snapshots"]):
        a=np.load(m.ROOT/snap["features_file"]);z=m.normalized_for_display(a["joint_map"])
        upper,lower=axes[0,col],axes[1,col]
        upper.scatter(z[ns:,0],z[ns:,1],s=10,marker="x",color="#aab1b8",alpha=.35,linewidths=.5)
        class_points(upper,z[:ns],a["source_labels"],9)
        lower.scatter(z[:ns,0],z[:ns,1],s=9,color="#306c9f",alpha=.65,label="source = 1")
        lower.scatter(z[ns:,0],z[ns:,1],s=10,marker="x",color="#d37527",alpha=.65,
                      linewidths=.6,label="target = 0")
        for ax in [upper,lower]: clean_map(ax)
        upper.set_title(f"完成 {snap['completed_epochs']} 輪：來源按類別上色",fontsize=11)
        lower.set_title(f"同座標改看 domain；高維跨域近鄰 {snap['original_space']['cross_domain_fraction']:.2%}",fontsize=11)
    axes[1,0].legend(loc="upper right",fontsize=9)
    fig.suptitle(f"λ={arm['lambda']:g}：每欄上下共用一次 t-SNE，灰叉是類別未知的目標",fontsize=15)
    class_legend(fig,.01);fig.tight_layout(rect=(0,.09,1,.96))
    return save(fig,out/("05-joint-dann.png" if arm_name=="dann" else "06-joint-control.png"))

def metric_curves(result,out):
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for name,arm in result["arms"].items():
        color=ARM_COLORS[name];rows=arm["snapshots"];x=[s["completed_epochs"] for s in rows]
        label=f"λ={arm['lambda']:g}"
        axes[0,0].plot(x,[s["train"]["accuracy"] for s in rows],"o-",color=color,label=label+" train")
        axes[0,0].plot(x,[s["valid"]["accuracy"] for s in rows],"s--",color=color,label=label+" valid")
        axes[0,1].plot(x,[s["original_space"]["source_class_purity"] for s in rows],"o-",color=color,label=label)
        axes[1,0].plot(x,[s["original_space"]["cross_domain_fraction"] for s in rows],"o-",color=color,label=label+" 512D")
        axes[1,0].plot(x,[s["tsne"]["joint_2d_neighbors"]["cross_domain_fraction"] for s in rows],
                       "s--",color=color,label=label+" 2D")
        axes[1,1].plot(x,[s["target"]["mean_entropy_nats"] for s in rows],"o-",color=color,label=label)
    first=result["arms"]["dann"]["snapshots"][0]["original_space"]
    axes[0,1].axhline(first["class_random_neighbor_expectation"],color="#777",ls=":",label="隨機鄰居期望")
    axes[1,0].axhline(first["domain_random_neighbor_expectation"],color="#777",ls=":",label="隨機鄰居期望")
    axes[1,1].axhline(np.log(10),color="#777",ls=":",label="十類均勻分布")
    titles=["分類器：來源訓練／驗證","512 維：來源同類近鄰比例","跨域近鄰比例：高維與圖上","目標預測平均熵"]
    for ax,title in zip(axes.flat,titles):
        ax.set(title=title,xlabel="已完成訓練輪數")
        ax.grid(alpha=.2);ax.legend(fontsize=9)
    for ax in [axes[0,0],axes[0,1],axes[1,0]]:ax.set_ylim(0,1)
    axes[1,1].set_ylabel("nats")
    fig.suptitle(f"同一批影像；近鄰 k={result['config']['neighbors']}，計算使用未縮放的座標",fontsize=15)
    fig.tight_layout()
    return save(fig,out/"07-metrics.png")

def sensitivity(result,out):
    final=result["arms"]["dann"]["snapshots"][-1]
    a=np.load(m.ROOT/final["features_file"])
    fig,axes=plt.subplots(1,3,figsize=(13,4.8))
    for ax,row in zip(axes,result["sensitivity"]):
        z=m.normalized_for_display(a["sensitivity_"+row["name"]])
        class_points(ax,z,a["source_labels"]);clean_map(ax)
        ax.set_title(f"seed={row['seed']}，perplexity={row['perplexity']:g}\n"
                     f"trustworthiness={row['trustworthiness']:.4f}",fontsize=11)
    fig.suptitle("固定最後一個 checkpoint 與來源影像，只改降維設定",fontsize=15)
    class_legend(fig,-.01);fig.tight_layout(rect=(0,.12,1,.93))
    return save(fig,out/"08-sensitivity.png")

def normalization(math_result,out):
    data=math_result["normalization"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,key,title in zip(axes,["original","normalized"],
                           [f"原座標：AB / AC = {data['original_ratio']:g}",
                            f"各軸 min–max：AB / AC = {data['normalized_ratio']:g}"]):
        a=np.array(data[key]);ax.scatter(a[:,0],a[:,1],s=75,color="#3b73a4")
        for p,label in zip(a,["A","B","C"]):
            ax.annotate(label,p,xytext=(6,7),textcoords="offset points")
        ax.plot(a[[1,0,2],0],a[[1,0,2],1],color="#d25b35")
        ax.set_aspect("equal");ax.margins(.18);ax.grid(alpha=.2);ax.set_title(title)
    fig.suptitle("顯示正規化改變長寬比例；幾何指標保留原座標",fontsize=15)
    fig.tight_layout()
    return save(fig,out/"09-normalization.png")

def semantic_alignment(math_result,out):
    d=math_result["alignment"]
    fig,ax=plt.subplots(figsize=(11,4))
    for y,domain in [(1,"source"),(0,"target")]:
        coords=np.array(d[domain+"_features"]);labels=np.array(d[domain+"_labels"])
        ax.scatter(coords,np.full(4,y),c=[COLORS(i) for i in labels],s=230,
                   edgecolor="white",linewidth=1.5)
        for x,label,pred in zip(coords,labels,d[domain+"_predictions"]):
            ax.text(x,y+.15,f"真類別 {label} / 預測 {pred}",ha="center",fontsize=10)
    ax.axvline(0,color="#777",ls="--")
    ax.set(yticks=[0,1],yticklabels=["target","source"],xticks=[-2,-1,0,1,2],
           xlabel="一維特徵值",ylim=(-.35,1.5),title="兩域的特徵分布相同，類別對應交換")
    ax.text(.02,.02,f"來源正確率 {d['source_accuracy']:.0%}；目標正確率 {d['target_accuracy']:.0%}；"
            f"最佳 domain accuracy {d['best_balanced_domain_accuracy']:.0%}",
            transform=ax.transAxes,fontsize=11)
    ax.grid(axis="x",alpha=.15);fig.tight_layout()
    return save(fig,out/"10-class-alignment.png")

def all_figures(result,math_result,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=[sample_images(result,out)]
    paths.extend(affinity_plots(math_result,out))
    paths.extend([source_stages(result,out),joint_pair(result,out),joint_pair(result,out,"mixed_zero"),
                  metric_curves(result,out),sensitivity(result,out),
                  normalization(math_result,out),semantic_alignment(math_result,out)])
    return paths

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--results",default="experiments/output/ml2023-hw11/default/results.json")
    parser.add_argument("--out",default="assets/experiments/ml2023-hw11")
    args=parser.parse_args()
    result=json.loads((m.ROOT/args.results).read_text(encoding="utf-8"))
    math_result=json.loads((m.ROOT/"experiments/output/ml2023-hw11/math.json").read_text(encoding="utf-8"))
    print(json.dumps(all_figures(result,math_result,m.ROOT/args.out),ensure_ascii=False))
