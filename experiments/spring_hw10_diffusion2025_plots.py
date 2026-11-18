"""Plot the saved HW10 CPU traces. All labels follow the supplied results."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/spring-hw10-diffusion2025"
FIGURES=ROOT/"assets/figures/spring-hw10-diffusion2025"
for f in (r"C:\Windows\Fonts\msjh.ttc",r"C:\Windows\Fonts\msjhbd.ttc"):
    if Path(f).exists():font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,
                     "font.size":11,"axes.titlesize":14,"axes.labelsize":11,
                     "figure.facecolor":"#faf9f5","axes.facecolor":"#faf9f5",
                     "axes.spines.top":False,"axes.spines.right":False,
                     "savefig.facecolor":"#faf9f5"})
BLUE,ORANGE,GREEN,RED="#2b6078","#b46b30","#27745c","#a83b44"

def save(fig,name):
    FIGURES.mkdir(parents=True,exist_ok=True)
    path=FIGURES/(name+".png")
    fig.savefig(path,dpi=150,bbox_inches="tight")
    plt.close(fig)
    return path

def preprocess_figure(r):
    p=r["preprocessors"]
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout="constrained")
    paths=[p["source"],p["dino"]["image"],p["clip"]["image"]]
    titles=["原始參考圖 512 × 512","DINOv2：縮成 256，再中央裁到 224","CLIP：縮成 336，保留整張方圖"]
    for ax,path,title in zip(axes,paths,titles):
        ax.imshow(Image.open(ROOT/path));ax.set_title(title,fontsize=12);ax.axis("off")
    from matplotlib.patches import Rectangle
    x0,y0,x1,y1=p["dino_source_crop_box"]
    axes[0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec=RED,lw=2))
    fig.suptitle("同一張照片，兩個特徵模型收到的範圍",fontsize=17)
    fig.text(.5,-.04,"紅框對應 DINOv2 預處理保留的原圖範圍；右兩圖由實際輸入張量反正規化顯示。",ha="center",fontsize=11)
    return save(fig,"metric-preprocessing")

def cosine_figure(r):
    d=r["metrics"]["dino_fixture"];a=np.array(d["pairwise_cosine"])
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4.4),layout="constrained",gridspec_kw={"width_ratios":[1.5,1]})
    im=ax.imshow(a,vmin=-1,vmax=1,cmap="RdYlGn",aspect="auto")
    ax.set_xticks(range(a.shape[1]),[f"生成向量 {i+1}" for i in range(a.shape[1])])
    ax.set_yticks(range(a.shape[0]),[f"參考向量 {i+1}" for i in range(a.shape[0])])
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):ax.text(j,i,f"{a[i,j]:.2f}",ha="center",va="center",fontsize=18)
    ax.set_title(f"{a.size} 個等權配對 → 平均 {a.mean():.2f}")
    vals=d["per_generated_mean"]
    bx.bar(range(len(vals)),vals,color=[BLUE,ORANGE,GREEN],width=.6)
    bx.axhline(a.mean(),color=RED,ls="--",label=f"全部配對平均 {a.mean():.2f}")
    bx.set_xticks(range(len(vals)),[f"生成 {i+1}" for i in range(len(vals))]);bx.set_ylim(0,1.05)
    for j,v in enumerate(vals):bx.text(j,v+.03,f"{v:.2f}",ha="center")
    bx.set_ylabel("平均 cosine");bx.set_title("先對每張生成圖平均，再對三張平均");bx.legend(loc="upper right",fontsize=10)
    fig.suptitle("三維手算向量：每一個平均都有明確的分母",fontsize=17)
    return save(fig,"cosine-pairs")

def gates_figure(r):
    met=r["metrics"]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    rows=met["threshold_fixture"]
    grouped={}
    for q in rows:
        x=q["dino"]-q["dino_threshold"];y=q["clip_t"]-q["clip_threshold"]
        key=(round(x,6),round(y,6),q["point"])
        grouped.setdefault(key,[]).append(q["object"])
    for (x,y,passed),objects in grouped.items():
        ax.scatter(x,y,s=75,c=GREEN if passed else RED)
        label="、".join(objects)
        if len(objects)>1:
            ax.annotate(label,(x,y),xytext=(x+.25,y+.1),fontsize=10,
                        arrowprops={"arrowstyle":"-","color":"#777","lw":.8})
        elif abs(x)<1e-8:
            ax.annotate(label,(x,y),xytext=(x+.04,y+.3),fontsize=10,
                        arrowprops={"arrowstyle":"-","color":"#777","lw":.8})
        else:
            ax.annotate(label,(x,y),xytext=(x+.04,y+.05),fontsize=10)
    ax.axvline(0,color="#777",lw=1);ax.axhline(0,color="#777",lw=1)
    ax.set_xlim(-.25,2.5);ax.set_ylim(-.35,1.35)
    ax.fill_between([0,2.5],0,1.35,color=GREEN,alpha=.06)
    ax.set_xlabel("DINO - 該物件門檻");ax.set_ylabel("CLIP-T - 該物件門檻")
    ax.set_title(f"六個物件的教學分數：{met['fixture_points']} 個同時超過門檻")
    bx.axvline(60,color="#777",lw=1);bx.axhline(19,color="#777",lw=1)
    bx.fill_between([60,67],19,22,color=GREEN,alpha=.06)
    for q in met["object5_tradeoff"]:
        ok=q["dino"]>60 and q["clip_t"]>19
        bx.scatter(q["dino"],q["clip_t"],s=90,c=GREEN if ok else RED)
        bx.annotate(f"{q['label']} ({q['dino']:g}, {q['clip_t']:g})",(q["dino"],q["clip_t"]),
                    xytext=(5,7),textcoords="offset points",fontsize=11)
    bx.set_xlim(58,68);bx.set_ylim(17.4,22);bx.set_xlabel("DINO");bx.set_ylabel("CLIP-T")
    bx.set_title("object-5：B 同時保住物件與文字條件")
    fig.suptitle("兩項都要嚴格超過門檻；落在線上也尚未通過",fontsize=17)
    return save(fig,"two-score-gates")

def batches_figure(r):
    rows=[q for q in r["batch_budget"] if q["object"] in ("object-5","object-6")]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    for q,color in zip(rows,[BLUE,ORANGE]):
        sizes=np.array(q["batch_sizes"]);x=np.arange(1,len(sizes)+1)
        ax.plot(x,np.cumsum(sizes),c=color,label=f"{q['object']}：{sizes.sum()} 張呈現")
        first=q["first_epoch_batch_sizes"]
        bx.plot(np.arange(1,len(first)+1),first,"o-",c=color,label=f"{q['object']}：{q['references']} 張參考")
    q=rows[0];steps=q["updates"];batch=q["batch_size_setting"]
    ax.plot([0,steps],[0,steps*batch],"--",c="#999",label=f"每批都滿 {batch} 張時")
    ax.set_xlabel("完成更新次數");ax.set_ylabel("累積圖片呈現次數");ax.legend(loc="upper left")
    ax.set_title(f"相同 {steps} 次更新，尾 batch 改變了張數")
    bx.set_xlabel("一輪資料中的 batch 編號");bx.set_ylabel("這個 batch 的圖片數")
    bx.set_yticks(range(1,batch+1));bx.set_ylim(.7,batch+.35);bx.legend(loc="lower left")
    bx.set_title("DataLoader 保留每一輪的最後小批次")
    return save(fig,"batch-presentations")

def parameters_figure(r):
    p=r["parameters"]
    values=[p["kv_adapter"],p["qkvo_adapter"]]
    fig,ax=plt.subplots(figsize=(9,4.3),layout="constrained")
    bars=ax.barh(["K、V","Q、K、V、O"],np.array(values)/1e6,color=[BLUE,ORANGE],height=.55)
    for bar,n in zip(bars,values):ax.text(bar.get_width()+.4,bar.get_y()+bar.get_height()/2,f"{n:,}",va="center",fontsize=12)
    ax.set_xlim(0,max(values)/1e6*1.24);ax.set_xlabel("可訓練 attention processor 參數（百萬）")
    ax.invert_yaxis();ax.set_title(f"SD 1.4 的 {p['cross_attention_layers']} 層 cross-attention")
    fig.text(.5,-.04,f"兩條路線都另學 {p['new_embedding_parameters']:,} 維新詞；原 optimizer 接收整張 {p['entire_embedding_table']:,} 參數的 embedding 表。",ha="center",fontsize=11)
    return save(fig,"parameter-ranges")

def decay_figure(r):
    d=r["adamw"];fig,ax=plt.subplots(figsize=(9,4.4),layout="constrained")
    for row,color in zip(d["rows"],[BLUE,ORANGE]):
        h=row["history"];start=h[0]["old_row_coordinate"]
        ax.plot([x["step"] for x in h],[(start-x["old_row_coordinate"])*1e6 for x in h],"o-",c=color,
                label=row["dtype"].replace("torch.",""))
    ax.set_xlabel("AdamW 更新次數");ax.set_ylabel("原值 4.0 的縮小量（百萬分之一）")
    ax.set_title(f"舊列梯度為 0；lr={d['effective_lr']:g}、weight decay={d['weight_decay']:g}")
    ax.legend();ax.grid(alpha=.15)
    return save(fig,"old-token-decay")

def calls_figure(r):
    s=r["scheduler"];b=s["blip"]["calls_per_image"];c=s["custom"]["calls_per_image"]
    n=s["images_per_object"];k=s["custom_objects"];objects=s["objects"]
    base=[objects*n*b,(objects-k)*n*b,objects*n*b]
    extra=[0,k*n*c,k*n*c]
    labels=["全部用 BLIP","最後採用的混合路線","先全做 BLIP，再覆寫 Custom"]
    fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
    x=np.arange(3);ax.bar(x,base,color=BLUE,label=f"BLIP 每張 {b} 次")
    ax.bar(x,extra,bottom=base,color=ORANGE,label=f"Custom 每張 {c} 次")
    for j,(a,e) in enumerate(zip(base,extra)):ax.text(j,a+e+max(np.array(base)+extra)*.02,f"{a+e:,}",ha="center",fontsize=14)
    ax.set_xticks(x,labels);ax.set_ylabel("U-Net 呼叫次數")
    ax.set_ylim(0,max(np.array(base)+extra)*1.22)
    ax.set_title(f"{objects} 個物件 × {n} 張；其中 {k} 個物件選 Custom")
    ax.legend(loc="upper left",fontsize=10)
    fig.text(.5,-.035,"原設定每次呼叫以 batch 同時計算兩個 CFG 分支；各模型的單次算量與耗時另計。",ha="center",fontsize=11)
    return save(fig,"sampling-call-budget")

def main(results=None):
    r=results if results is not None else json.loads((OUT/"results.json").read_text(encoding="utf-8"))
    paths=[f(r) for f in (preprocess_figure,cosine_figure,gates_figure,batches_figure,
                         parameters_figure,decay_figure,calls_figure)]
    print(json.dumps([str(p) for p in paths],ensure_ascii=False),flush=True)
    return paths

if __name__=="__main__":main()
