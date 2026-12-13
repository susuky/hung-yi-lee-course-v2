"""Figures for frozen-Qwen kNN results; all labels read the current result."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.font_manager import fontManager
FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():fontManager.addfont(str(FONT))
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":10,
                     "axes.unicode_minus":False,"figure.facecolor":"white"})
BLUE,ORANGE,GREEN,GRAY="#2766a2","#c26a24","#187f66","#66717f"
def readable_log_axes(fig):
    for ax in fig.axes:
        if ax.get_xscale()=="log": ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos: f"{v:g}"))
        if ax.get_yscale()=="log": ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos: f"{v:g}"))

def save(fig,folder,name):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);p=folder/(name+".png")
    readable_log_axes(fig)
    fig.savefig(p,dpi=145,bbox_inches="tight",facecolor="white");plt.close(fig);return p
def toy_weights(r,folder):
    a=r["toy"];x=np.arange(len(a["distances"]));fig,axes=plt.subplots(1,2,figsize=(10.5,4.6))
    axes[0].bar(x,a["distances"],color=GRAY);axes[0].set_ylabel("給定的距離")
    axes[1].bar(x,a["weights"],color=[BLUE,ORANGE,BLUE]);axes[1].set_ylabel("exp(−距離) 正規化後的權重")
    for i,w in enumerate(a["weights"]):axes[1].text(i,w+.02,f"{w:.4f}",ha="center")
    for ax in axes:ax.set_xticks(x,["Hawaii #1","Illinois","Hawaii #2"]);ax.set_xlabel("取出的三筆鄰居")
    axes[1].set_ylim(0,1);fig.suptitle("先算每筆鄰居的權重，再依下一詞加總",fontsize=16)
    readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.92));return save(fig,folder,"01-neighbor-weights")
def mixture(r,folder):
    a=r["toy"];x=np.arange(len(a["labels"]));fig,ax=plt.subplots(figsize=(9,4.5))
    for off,key,label,color in [(-.25,"lm","LM",GRAY),(0,"knn","kNN",BLUE),(.25,"mixture",f"混合 λ={a['lambda']:g}",ORANGE)]:
        v=a[key];ax.bar(x+off,v,.25,label=label,color=color)
        for i,z in enumerate(v):ax.text(i+off,z+.015,f"{z:.3f}",ha="center",fontsize=9)
    ax.set_xticks(x,a["labels"]);ax.set_ylim(0,1);ax.set_ylabel("下一詞機率");ax.legend()
    ax.set_title("同一個詞的鄰居先相加，兩個完整分布再混合",fontsize=15)
    readable_log_axes(fig);fig.tight_layout();return save(fig,folder,"02-mixture-distribution")
def tune_grid(r,folder):
    e=r["evaluation"];ts=r["config"]["temperatures"];ls=r["config"]["lambdas"]
    vals=np.array([[next(c["mean_nll"] for c in e["tune_candidates"] if c["temperature"]==t and c["lambda"]==l) for l in ls] for t in ts])
    fig,ax=plt.subplots(figsize=(8.5,5.3));im=ax.imshow(vals,cmap="YlOrBr")
    for i in range(len(ts)):
        for j in range(len(ls)):
            selected=ts[i]==e["chosen"]["temperature"] and ls[j]==e["chosen"]["lambda"]
            ax.text(j,i,f"{vals[i,j]:.3f}"+(" ★" if selected else ""),ha="center",va="center",color="white" if vals[i,j]>(vals.min()+vals.max())/2 else "#342215")
    ax.set_xticks(range(len(ls)),ls);ax.set_yticks(range(len(ts)),ts)
    ax.set_xlabel("kNN 混合比例 λ");ax.set_ylabel("距離溫度 T")
    ax.set_title(f"只用 12 個 tune 前綴選參數｜k={r['config']['k']}｜格內為平均 NLL",fontsize=13)
    fig.colorbar(im,ax=ax,label="平均 NLL（nats）");readable_log_axes(fig);fig.tight_layout()
    return save(fig,folder,"03-tune-selection")
def retrieval_matrix(r,folder):
    names=[f["box"] for f in r["corpus"]["facts"]];n=len(names);fig,axes=plt.subplots(1,2,figsize=(13,6.4))
    for ax,split,title in [(axes[0],"tune","Tune 句型"),(axes[1],"test","保留的 Test 句型")]:
        mat=np.zeros((n,n))
        for row in r["evaluation"]["splits"][split]["details"]:
            for nei in row["neighbors"]:mat[row["id"],nei["fact_id"]]+=nei["weight"]
        im=ax.imshow(mat,vmin=0,vmax=1,cmap="Blues")
        ax.set_xticks(range(n),names,rotation=70,ha="right");ax.set_yticks(range(n),names)
        ax.set_xlabel("鄰居原本是哪一箱");ax.set_ylabel("這次問哪一箱");ax.set_title(title)
        for i in range(n):
            for j in range(n):
                if mat[i,j]>=.15:ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",fontsize=8,color="white" if mat[i,j]>.5 else "#18364f")
    
    fig.suptitle("資料表裡有每箱答案；查詢向量仍可能靠近別箱",fontsize=16)
    fig.subplots_adjust(left=.07,right=.85,bottom=.19,top=.88,wspace=.30)
    cax=fig.add_axes([.90,.24,.016,.50])
    fig.colorbar(im,cax=cax,label="kNN 權重（同箱的不同前綴已加總）")
    return save(fig,folder,"04-retrieved-fact-matrix")
def gold_probabilities(r,folder):
    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    for ax,split in zip(axes,["tune","test"]):
        a=r["evaluation"]["splits"][split];rows=a["details"];x=np.arange(len(rows))
        ax.semilogy(x,[z["lm_gold_probability"] for z in rows],"o-",color=GRAY,label="原 LM")
        ax.semilogy(x,[z["mixed_gold_probability"] for z in rows],"o-",color=ORANGE,label="加 kNN")
        ax.set_xticks(x,[z["box"] for z in rows],rotation=60,ha="right");ax.set_ylim(1e-5,1.1);ax.grid(alpha=.2)
        ax.set_ylabel("真正下一詞的機率");ax.legend()
        ax.set_title(f"{split}: PPL {a['lm']['perplexity']:.3f} → {a['mixture']['perplexity']:.3f}",fontsize=12)
    fig.suptitle("逐題查看：把平均值與每題正解機率一起讀",fontsize=16)
    readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.92));return save(fig,folder,"05-gold-probabilities")
def neighbor_details(r,folder):
    rows=r["evaluation"]["splits"]["test"]["details"];chosen=[rows[0],rows[5]]
    fig,axes=plt.subplots(1,2,figsize=(12.4,5))
    for ax,row in zip(axes,chosen):
        ns=row["neighbors"];labels=[f"{n['prefix'].split(' box')[0].split()[-1]} → {n['value'].strip()}" for n in ns]
        y=np.arange(len(ns));v=[n["squared_distance"] for n in ns]
        ax.barh(y,v,color=BLUE);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,max(v)*1.4)
        for i,n in enumerate(ns):ax.text(n["squared_distance"]+max(v)*.02,i,f"d²={n['squared_distance']:.1f}\nw={n['weight']:.3f}",va="center",fontsize=9)
        ax.set_xlabel(f"原 {r['runtime']['dimension']} 維向量的平方距離");ax.set_title(f"問 {row['box']}；正解 {row['answer'].strip()}\n混合輸出 {row['mixed_argmax'].strip()}",fontsize=12)
    fig.suptitle("兩個 test 問題，實際找到的鄰居與核權重",fontsize=16)
    readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.90));return save(fig,folder,"06-test-neighbors")
def predictions(r,folder):
    rows=r["evaluation"]["splits"]["test"]["details"]
    golds=list(dict.fromkeys(z["answer"].strip() for z in rows))
    preds=list(dict.fromkeys([z["lm_argmax"].strip() for z in rows]+[z["mixed_argmax"].strip() for z in rows]+golds))
    fig,axes=plt.subplots(1,2,figsize=(12,5.3))
    for ax,field,title in [(axes[0],"lm_argmax","原 LM 的第一名"),(axes[1],"mixed_argmax","混合分布的第一名")]:
        mat=np.zeros((len(golds),len(preds)),int)
        for z in rows:mat[golds.index(z["answer"].strip()),preds.index(z[field].strip())]+=1
        ax.imshow(mat,cmap="Blues",vmin=0,vmax=max(1,mat.max()))
        for i in range(len(golds)):
            for j in range(len(preds)):
                if mat[i,j]:ax.text(j,i,str(mat[i,j]),ha="center",va="center",color="white" if mat[i,j]>=mat.max()/2 else "#243749",fontsize=15)
        ax.set_xticks(range(len(preds)),preds,rotation=35,ha="right");ax.set_yticks(range(len(golds)),golds)
        ax.set_ylabel("正確顏色");ax.set_xlabel("argmax token");ax.set_title(title)
    fig.suptitle("12 題的實際首選詞：把 PPL 和答對數一起讀",fontsize=16)
    readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.93));return save(fig,folder,"07-test-predictions")
def memory(r,folder):
    m=np.logspace(4,9,100);dim=r["runtime"]["dimension"]
    fig,ax=plt.subplots(figsize=(9.7,4.8))
    for d,b,label,color in [(dim,4,f"{dim} 維 float32 keys",BLUE),(1024,2,"1024 維 float16 keys",ORANGE)]:
        gb=m*(d*b+4)/1e9;ax.loglog(m,gb,label=label+"；value 假設 int32",color=color,lw=2)
    ax.scatter(1e8,1e8*(1024*2+4)/1e9,color=ORANGE)
    ax.annotate("1 億筆約 205.2 GB\n尚未加檢索索引",(1e8,205.2),xytext=(-135,8),textcoords="offset points",arrowprops={"arrowstyle":"->","color":GRAY})
    ax.set(xlabel="資料表筆數",ylabel="keys＋values 的十進位 GB",title="資料表容量算例：key 維度乘儲存 bytes，再加 value")
    ax.grid(alpha=.2,which="both");ax.legend();readable_log_axes(fig);fig.tight_layout()
    return save(fig,folder,"08-datastore-memory")
PLOTS=[toy_weights,mixture,tune_grid,retrieval_matrix,gold_probabilities,neighbor_details,predictions,memory]
def all_plots(r,folder):return [f(r,folder) for f in PLOTS]
