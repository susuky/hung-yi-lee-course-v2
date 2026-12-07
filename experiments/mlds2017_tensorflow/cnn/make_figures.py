"""Figures drawn from the companion's saved arrays and measured outputs."""
from pathlib import Path
import argparse,json,shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter

BASE=Path(__file__).resolve().parent
font_path=Path("C:/Windows/Fonts/msjh.ttc")
if font_path.exists():
    font_manager.fontManager.addfont(str(font_path))
    chinese_font=font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["font.family"]=[chinese_font,"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":15,"axes.labelsize":12,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.unicode_minus":False,"figure.dpi":120})
BLUE="#245b87"; ORANGE="#c76b28"; GREEN="#23745a"; RED="#ab3c46"

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def matrix(ax,a,title,cmap="Blues",fmt=".1f"):
    a=np.asarray(a)
    if cmap=="RdBu_r":
        lim=max(float(np.abs(a).max()),1e-9)
        ax.imshow(a,cmap=cmap,vmin=-lim,vmax=lim)
    else:
        ax.imshow(a,cmap=cmap,vmin=min(0,float(a.min())),vmax=max(float(a.max()),1e-9))
    for (r,c),v in np.ndenumerate(a):
        if cmap=="RdBu_r": dark=abs(float(v))/lim>.55
        else:
            lo=min(0,float(a.min())); hi=max(float(a.max()),1e-9)
            dark=(float(v)-lo)/(hi-lo)>.55
        ax.text(c,r,format(float(v),fmt),ha="center",va="center",
                color="white" if dark else "#182b39",
                fontsize=12 if a.shape[0]<8 else 9)
    ax.set_xticks(np.arange(-.5,a.shape[1],1),minor=True)
    ax.set_yticks(np.arange(-.5,a.shape[0],1),minor=True)
    ax.grid(which="minor",color="white",linewidth=1.2)
    ax.tick_params(which="both",bottom=False,left=False,labelbottom=False,labelleft=False)
    ax.set_title(title,pad=12)
    return ax

def plain_log_ticks(fig):
    for ax in fig.axes:
        if ax.get_yscale() == "log":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        if ax.get_xscale() == "log":
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
def save(fig,folder,name):
    plain_log_ticks(fig)
    fig.savefig(folder/name,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    print(name,flush=True)

def micro_figures(out):
    folder=out/"figures";folder.mkdir(exist_ok=True)
    m=read(out/"micro-results.json")
    with np.load(out/"micro-arrays.npz") as a:
        rgb=a["rgb"][0]; kernel=a["kernel"][:,:,:,0]; truncated=a["truncated"]
    fig,axes=plt.subplots(2,4,figsize=(14,7))
    for c,name in enumerate(["R","G","B"]):
        matrix(axes[0,c],rgb[:,:,c],name+"：輸入",fmt=".0f")
        axes[0,c].add_patch(Rectangle((-.5,-.5),2,2,fill=False,ec=ORANGE,lw=3))
        matrix(axes[1,c],kernel[:,:,c],name+"：同一個 filter 的權重",cmap="RdBu_r")
    matrix(axes[0,3],m["rgb_output"],"三個 channel 相加，再加 0.5",cmap="RdBu_r")
    axes[1,3].axis("off")
    axes[1,3].text(.05,.8,"左上角一次算完",fontsize=15,color=BLUE)
    axes[1,3].text(.05,.58,"R：1 − 5 = −4\nG：10 × 0.1 + 10 × 0.1 = 2\nB：1 + 1 = 2\n再加 bias：−4 + 2 + 2 + 0.5 = 0.5",
                    va="top",linespacing=1.8,fontsize=11)
    fig.suptitle("一個 filter 同時讀三個 channel",fontsize=20)
    plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"rgb-dot-products.png")

    fig,axes=plt.subplots(1,2,figsize=(11,5))
    grid=np.arange(1,50).reshape(7,7)
    matrix(axes[0],grid,"7×7 輸入，3×3 filter，stride 3",fmt=".0f")
    for y in [0,3]:
        for x in [0,3]:
            axes[0].add_patch(Rectangle((x-.5,y-.5),3,3,fill=False,ec=ORANGE,lw=2.5))
    axes[0].add_patch(Rectangle((-.5,5.5),7,1,fc="#999999",alpha=.25))
    axes[0].add_patch(Rectangle((5.5,-.5),1,7,fc="#999999",alpha=.25))
    matrix(axes[1],m["valid_stride3"],"TensorFlow VALID：2×2 輸出",fmt=".0f")
    fig.suptitle("起點只有 0、3；最後一列與一欄沒有進入視窗",fontsize=18)
    plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"valid-stride-three.png")

    fig,axes=plt.subplots(1,2,figsize=(12,6))
    for ax,n,pad,title in [(axes[0],7,((1,1),(1,1)),"7 → 4：上、下各補 1"),
                           (axes[1],8,((0,1),(0,1)),"8 → 4：上補 0，下補 1")]:
        a=np.pad(np.arange(1,n*n+1).reshape(n,n),pad)
        matrix(ax,a,title,fmt=".0f")
        off=pad[0][0]
        ax.add_patch(Rectangle((off-.5,off-.5),n,n,fill=False,ec=BLUE,lw=3))
        for start,color in [(0,ORANGE),(6,GREEN)]:
            ax.add_patch(Rectangle((start-.5,start-.5),3,3,fill=False,ec=color,lw=3))
    fig.suptitle("SAME + stride 2：兩個例子都得到 4×4，補邊位置不同",fontsize=18)
    plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"same-padding-odd-even.png")

    fig,axes=plt.subplots(1,3,figsize=(12,4))
    matrix(axes[0],m["pool_input"],"原課 4×4 輸入",fmt=".0f")
    for y in [0,2]:
        for x in [0,2]:axes[0].add_patch(Rectangle((x-.5,y-.5),2,2,fill=False,ec=ORANGE,lw=2))
    matrix(axes[1],m["pool_output"],"2×2 Max Pooling",fmt=".0f")
    matrix(axes[2],m["pool_gradient"],"四個輸出相加：對輸入的梯度",fmt=".0f")
    fig.suptitle("每組只把梯度送回最大值的位置",fontsize=18)
    plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"pool-forward-backward.png")

    fig,axes=plt.subplots(1,3,figsize=(12,4))
    negative=-np.arange(1,10).reshape(3,3)
    matrix(axes[0],negative,"全為負值的 3×3 輸入",cmap="RdBu_r",fmt=".0f")
    matrix(axes[1],m["negative_pool"],"SAME max pool：保留有效最大值",cmap="RdBu_r",fmt=".0f")
    zero=np.pad(negative,((0,1),(0,1)))
    wrong=np.array([[zero[y:y+2,x:x+2].max() for x in [0,2]] for y in [0,2]])
    matrix(axes[2],wrong,"把外圈當成 0，就會讓 0 勝出",cmap="RdBu_r",fmt=".0f")
    plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"pool-negative-boundaries.png")

    fig,axes=plt.subplots(1,3,figsize=(12,4))
    matrix(axes[0],[[1,2],[3,4],[5,6],[7,8]],"原矩陣 [4,2]",fmt=".0f")
    matrix(axes[1],m["reshape"],"reshape [-1,4]：照原順序排",fmt=".0f")
    matrix(axes[2],m["transpose"],"transpose：交換兩條軸",fmt=".0f")
    plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"reshape-and-transpose.png")

    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.hist(truncated,bins=60,density=True,color=BLUE,alpha=.8,label="實際抽樣 100,000 個權重")
    xs=np.linspace(-.3,.3,600)
    normal=np.exp(-.5*(xs/.1)**2)/(.1*np.sqrt(2*np.pi))
    ax.plot(xs,normal,color=ORANGE,lw=2,label="尚未截斷的 N(0, 0.1²)")
    ax.axvline(-.2,color=RED,ls="--");ax.axvline(.2,color=RED,ls="--")
    ax.set(xlabel="權重值",ylabel="機率密度",
           title=f"超出 ±0.2 便重抽；樣本標準差 {m['truncated_std']:.5f}")
    ax.legend(frameon=False)
    plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"truncated-normal.png")

    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    x=np.arange(4)
    axes[0].bar(x-.18,m["dropout_input"],.36,color=BLUE,label="輸入")
    axes[0].bar(x+.18,m["dropout_keep05"],.36,color=ORANGE,label="keep_prob = 0.5")
    axes[0].set(xticks=x,xticklabels=["h₁","h₂","h₃","h₄"],ylabel="值",title="一次抽樣：留下的值乘上 2")
    axes[0].legend(frameon=False)
    vals=[m["keep08_nonzero"],m["rate08_nonzero"]]
    axes[1].bar([0,1],vals,color=[GREEN,RED])
    for i,v in enumerate(vals):axes[1].text(i,v+180,f"{v:,} / 10,000",ha="center")
    axes[1].set(xticks=[0,1],xticklabels=["keep_prob = 0.8","rate = 0.8"],
                ylim=(0,10800),ylabel="非零輸出數",title="參數名稱決定「保留」或「丟棄」")
    plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"dropout-keep-and-rate.png")

    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    p=np.array(m["softmax"]);g=np.array(m["cross_entropy_gradient"])
    axes[0].bar(range(3),p,color=[GREEN,BLUE,BLUE])
    axes[1].bar(range(3),g,color=[GREEN,ORANGE,ORANGE])
    for i,v in enumerate(p):axes[0].text(i,v+.02,f"{v:.4f}",ha="center")
    for i,v in enumerate(g):axes[1].text(i,v+(.018 if v>=0 else -.018),f"{v:.4f}",ha="center",va="bottom" if v>=0 else "top")
    for ax in axes:ax.set_xticks([0,1,2],["類別 0","類別 1","類別 2"])
    axes[0].set(ylim=(0,.82),ylabel="機率",title="logits [2,1,0] → softmax")
    axes[1].set(ylim=(-.46,.36),ylabel="對 logit 的梯度",title="正解為 0：梯度是 p − y")
    axes[1].axhline(0,color="#888888",lw=.8)
    fig.suptitle(f"交叉熵 −log p₀ = {m['cross_entropy']:.6f}",fontsize=18)
    plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"softmax-cross-entropy.png")

    with np.load(BASE/"data/mnist.npz") as z:
        images=z["x_train"][:5000]; labels=z["y_train"][:5000]
        fig,axes=plt.subplots(2,10,figsize=(13,3.4))
        for digit in range(10):
            ids=np.flatnonzero(labels==digit)[:2]
            for row,idx in enumerate(ids):
                ax=axes[row,digit];ax.imshow(images[idx],cmap="gray",vmin=0,vmax=255);ax.axis("off")
                ax.set_title(f"{digit} · #{idx}",fontsize=10)
        fig.suptitle("驗證集：每一類最先出現的兩張圖",fontsize=18)
        plain_log_ticks(fig);fig.tight_layout()
        save(fig,folder,"mnist-examples.png")


def training_figures(out):
    folder=out/"figures";folder.mkdir(exist_ok=True)
    r=read(out/"results.json")
    history=r["history"];steps=np.array([v["updates"] for v in history])
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    for key,label,color in [("train_fixed1000","固定 1,000 張訓練圖",BLUE),
                            ("validation5000","完整 5,000 張驗證圖",ORANGE)]:
        axes[0].plot(steps,[v[key]["cross_entropy"] for v in history],marker="o",color=color,label=label)
        axes[1].plot(steps,[v[key]["accuracy"]*100 for v in history],marker="o",color=color,label=label)
    axes[0].set(xlabel="已完成的參數更新",ylabel="平均交叉熵（log 軸）",yscale="log")
    axes[1].set(xlabel="已完成的參數更新",ylabel="正確率（%）",ylim=(0,103))
    for ax in axes:ax.grid(axis="y",alpha=.2);ax.legend(frameon=False)
    fig.suptitle("用 keep_prob = 1 評估兩組資料的學習進度",fontsize=18)
    plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"training-curves.png")

    fig,ax=plt.subplots(figsize=(10,4))
    h=r["training_batch_loss"]
    ax.plot([v["updates"] for v in h],[v["loss"] for v in h],color=BLUE,lw=1)
    ax.set(xlabel="第幾次參數更新",ylabel="該批交叉熵（log 軸）",yscale="log",
           title="每 100 步記錄一批：50 張訓練圖，keep_prob = 0.5")
    ax.grid(axis="y",alpha=.2)
    plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"minibatch-loss.png")

    parts=r["parameters"]
    counts=[sum(p["count"] for p in parts if p["name"] in names)
            for names in [("W1","b1"),("W2","b2"),("Wf","bf"),("Wo","bo")]]
    labels=["Conv1：5×5×1 → 32","Conv2：5×5×32 → 64","Dense：3,136 → 1,024","Readout：1,024 → 10"]
    fig,ax=plt.subplots(figsize=(10,4.3))
    bars=ax.barh(labels,counts,color=[BLUE,BLUE,ORANGE,BLUE])
    for bar,n in zip(bars,counts):
        ax.text(n*1.1,bar.get_y()+bar.get_height()/2,f"{n:,}",va="center",fontsize=12)
    ax.set_xscale("log");ax.set_xlim(400,9e6)
    ax.set(xlabel="參數數量（log 軸）",
           title=f"{r['parameter_count']:,} 個參數；Dense 隱藏層占 {counts[2]/r['parameter_count']*100:.2f}%")
    ax.invert_yaxis();plain_log_ticks(fig);fig.tight_layout()
    save(fig,folder,"parameter-counts.png")

    first=read(out/"first-update.json")
    names=list(first["parameters"]);count_map={p["name"]:p["count"] for p in parts}
    gradient=[first["parameters"][n]["gradient_l2"]/np.sqrt(count_map[n]) for n in names]
    delta=[first["parameters"][n]["change_l2"]/np.sqrt(count_map[n]) for n in names]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    axes[0].bar(names,gradient,color=BLUE);axes[1].bar(names,delta,color=ORANGE)
    axes[0].set(ylabel="梯度 RMS（log 軸）",yscale="log",title="第一批的梯度，沿每一層回傳")
    axes[1].set(ylabel="參數變動 RMS",ylim=(0,max(delta)*1.12),title="Adam 實際改了多少")
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:.5f}"))
    for ax in axes:ax.grid(axis="y",alpha=.2)
    plain_log_ticks(fig);fig.tight_layout();save(fig,folder,"first-update.png")

    with np.load(BASE/"data/mnist.npz") as z:
        test_images=z["x_test"];test_labels=z["y_test"]
    with np.load(out/"model-final.npz") as z:
        filters=z["W1"][:,:,0,:].copy()
    final=np.load(out/f"layers-{r['updates_completed']:05d}.npz")
    fig,axes=plt.subplots(4,8,figsize=(12,6.5))
    lim=np.abs(filters).max()
    for k,ax in enumerate(axes.flat):
        im=ax.imshow(filters[:,:,k],cmap="RdBu_r",vmin=-lim,vmax=lim,interpolation="nearest")
        ax.set_title(f"filter {k}",fontsize=10);ax.axis("off")
    fig.suptitle("第一層學到的 32 個 5×5 filter：全圖共用色階",fontsize=18)
    fig.subplots_adjust(top=.88,wspace=.15,hspace=.35)
    cax=fig.add_axes([.26,.03,.48,.02]);fig.colorbar(im,cax=cax,orientation="horizontal",label="權重")
    save(fig,folder,"learned-filters.png")

    for layer,rows,cols in [("conv1",4,8),("conv2",8,8)]:
        maps=final[layer][0]
        fig,axes=plt.subplots(rows,cols,figsize=(12,rows*1.65))
        for k,ax in enumerate(axes.flat):
            im=ax.imshow(maps[:,:,k],cmap="magma",vmin=0,vmax=float(maps.max()),interpolation="nearest")
            ax.set_title(f"channel {k}",fontsize=9);ax.axis("off")
        fig.suptitle(f"測試圖 #0，正解 {test_labels[0]}：{layer} 的全部 {maps.shape[-1]} 張反應圖",fontsize=18)
        bottom=.09 if rows==4 else .05
        fig.tight_layout(rect=(0,bottom,1,.96))
        cax=fig.add_axes([.3,.035 if rows==4 else .02,.4,.018 if rows==4 else .009])
        fig.colorbar(im,cax=cax,orientation="horizontal",label="ReLU 後的值（同一層共用色階）")
        save(fig,folder,layer+"-feature-maps.png")

    channel=int(final["conv1"][0].mean(axis=(0,1)).argmax())
    conv_map=final["conv1"][0,:,:,channel];pool_map=final["pool1"][0,:,:,channel]
    fig,axes=plt.subplots(1,3,figsize=(11,4))
    axes[0].imshow(test_images[0],cmap="gray",vmin=0,vmax=255)
    axes[0].set_title(f"輸入：28×28，正解 {test_labels[0]}")
    for ax,a,title in [(axes[1],conv_map,f"Conv1 channel {channel}：28×28"),
                       (axes[2],pool_map,f"同一 channel 的 Pool1：14×14")]:
        im=ax.imshow(a,cmap="magma",vmin=0,vmax=float(conv_map.max()),interpolation="nearest")
        ax.set_title(title)
    for ax in axes:ax.axis("off")
    fig.suptitle("選取平均反應最大的 channel，沿同一張圖追下去",fontsize=17)
    fig.tight_layout(rect=(0,.13,1,.95))
    cax=fig.add_axes([.42,.07,.45,.025])
    fig.colorbar(im,cax=cax,orientation="horizontal",label="Conv1 與 Pool1 共用色階")
    save(fig,folder,"one-channel-through-pooling.png")

    with np.load(out/"predictions.npz") as z:
        confusion=z["confusion_matrix"];pred=z["test_predictions"];prob=z["test_probabilities"]
    fig,ax=plt.subplots(figsize=(8,7))
    ax.imshow(confusion,cmap="Blues")
    for (i,j),v in np.ndenumerate(confusion):
        ax.text(j,i,str(v),ha="center",va="center",fontsize=10,
                color="white" if v>confusion.max()*.55 else "#172f41")
    ax.set(xticks=range(10),yticks=range(10),xlabel="模型預測",ylabel="資料正解",
           title=f"完整 10,000 張測試圖：{r['test10000']['accuracy']*100:.2f}% 正確，{r['test_errors']} 張錯誤")
    plain_log_ticks(fig);fig.tight_layout();save(fig,folder,"test-confusion.png")

    indices=np.flatnonzero(pred!=test_labels)[:16]
    fig,axes=plt.subplots(4,4,figsize=(10,11))
    for ax,idx in zip(axes.flat,indices):
        ax.imshow(test_images[idx],cmap="gray",vmin=0,vmax=255)
        ax.set_title(f"#{idx}  正解 {test_labels[idx]} → 預測 {pred[idx]}\np(預測類別) = {prob[idx,pred[idx]]:.3f}",fontsize=11)
        ax.axis("off")
    for ax in list(axes.flat)[len(indices):]:ax.axis("off")
    fig.suptitle("按測試資料順序，取最先出現的 16 張錯誤",fontsize=18)
    fig.tight_layout(rect=(0,0,1,.96))
    save(fig,folder,"first-sixteen-errors.png")

    before=np.load(out/"layers-00000.npz")["logits"][0]
    after=final["logits"][0]
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for col,(a,title) in enumerate([(before,"初始化"),(after,f"更新 {r['updates_completed']:,} 次後")]):
        p=np.exp(a-a.max());p/=p.sum()
        colors=[GREEN if k==test_labels[0] else BLUE for k in range(10)]
        axes[0,col].bar(range(10),a,color=colors)
        axes[1,col].bar(range(10),p,color=colors)
        axes[0,col].set(title=title,ylabel="logit",xticks=range(10))
        axes[1,col].set(ylabel="softmax 機率",xlabel="類別",xticks=range(10),ylim=(0,1.05))
        axes[1,col].text(.98,.92,f"正解 {test_labels[0]} 的機率：{p[test_labels[0]]:.6f}",
                         transform=axes[1,col].transAxes,ha="right",fontsize=11)
    fig.suptitle("同一張測試圖 #0：從 10 個分數讀出一次預測",fontsize=18)
    plain_log_ticks(fig);fig.tight_layout();save(fig,folder,"logits-before-after.png")

    write={"feature_view_channel":channel,
           "feature_selection_rule":"maximum mean conv1 activation for fixed test image0",
           "figure_count":len(list(folder.glob("*.png"))),
           "figure_paths":[p.name for p in sorted(folder.glob("*.png"))]}
    (out/"figure-data.json").write_text(json.dumps(write,ensure_ascii=False,indent=2),encoding="utf-8")
    final.close()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=BASE/"outputs")
    parser.add_argument("--micro-only",action="store_true")
    args=parser.parse_args()
    micro_figures(args.out)
    if not args.micro_only:training_figures(args.out)

if __name__=="__main__":
    main()
