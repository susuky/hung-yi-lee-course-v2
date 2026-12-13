"""Figures for the 2016 Keras lesson; consumes saved models and computations."""
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/keras-mini-batch-2016"
FIG=ROOT/"assets/diagrams/keras-mini-batch-2016";FIG.mkdir(parents=True,exist_ok=True)
font=Path("C:/Windows/Fonts/msjh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({"axes.unicode_minus":False,"font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.dpi":120,"savefig.dpi":150})
A=json.loads((OUT/"analysis.json").read_text("utf-8"));M=json.loads((OUT/"mechanisms.json").read_text("utf-8"))
R=json.loads((OUT/"results.json").read_text("utf-8"));D=np.load(OUT/"mnist-data.npz")
F=np.load(OUT/"first-layer-analysis.npz");T=np.load(OUT/"representations.npz")
labels={"sorted":"按類別排序","fixed_random":"固定隨機順序","reshuffle":"每輪重新打亂","linear":"線性 softmax","hidden64":"64 單元 ReLU"}
colors={"sorted":"#c44242","fixed_random":"#277ba8","reshuffle":"#258267","linear":"#277ba8","hidden64":"#985ab3"}
styles=["-","--",":"]
manifest=[]
def save(name,fig):
    fig.savefig(FIG/f"{name}.png",bbox_inches="tight",facecolor="white")
    plt.close(fig)
    from PIL import Image
    im=Image.open(FIG/f"{name}.png")
    manifest.append({"name":name,"path":(FIG/f"{name}.png").relative_to(ROOT).as_posix(),"width":im.width,"height":im.height})
def heat(ax,a,title,fmt=".1f"):
    a=np.array(a);m=max(abs(a).max(),1e-8)
    ax.imshow(a,cmap="RdBu_r",vmin=-m,vmax=m)
    for (i,j),v in np.ndenumerate(a):ax.text(j,i,format(v,fmt),ha="center",va="center",color="white" if abs(v)>m*.55 else "#18202b",fontsize=12)
    ax.set(title=title,xticks=[],yticks=[])
# 1
fig,axs=plt.subplots(1,4,figsize=(10,3),gridspec_kw={"width_ratios":[2,3,1,3]})
heat(axs[0],M["matrix"]["X"],"輸入 X：3×2")
heat(axs[1],M["matrix"]["kernel"],"kernel K：2×3")
heat(axs[2],np.array(M["matrix"]["bias"])[:,None],"bias b")
heat(axs[3],M["matrix"]["Z"],"XK+b：3×3")
fig.suptitle("一列一筆資料，每列得到三個輸出",y=1.04);fig.tight_layout();save("01-batch-matrix",fig)
# 2
fig,ax=plt.subplots(figsize=(7,4))
toy=M["toy_order"]
for i,r in enumerate(toy["sequential"]):
    vals=[0]+[q["w_after"] for q in r["steps"]]
    ax.plot(range(3),vals,"o-",label="先看 "+("A 再 B" if i==0 else "B 再 A"),color=["#277ba8","#985ab3"][i])
    ax.annotate(f'{vals[-1]:.2f}',(2,vals[-1]),xytext=(8,0),textcoords="offset points")
ax.plot([0,1],[0,toy["batch_mean_w"]],"s--",color="#258267",label="A、B 合成一批，取平均")
ax.set(xlabel="已執行的參數更新",ylabel="w",xticks=[0,1,2],xlim=(-.05,2.25),ylim=(-.01,.12))
ax.legend(loc="upper left");ax.grid(alpha=.18);fig.tight_layout();save("02-order-handcalculation",fig)
# 3
fig,ax=plt.subplots(figsize=(7,4))
rows=M["batch_timing"]["rows"];bs=[r["batch"] for r in rows];med=[r["median_ms"] for r in rows]
ax.plot(bs,med,"o-",color="#277ba8")
ax.fill_between(bs,[1000*min(r["seconds"]) for r in rows],[1000*max(r["seconds"]) for r in rows],alpha=.15)
for x,y in zip(bs,med):ax.annotate(f"{y:.2f}",(x,y),xytext=(0,7),textcoords="offset points",ha="center",fontsize=9)
ax.set_xscale("log",base=2);ax.set(xticks=bs,xticklabels=bs,xlabel="一次送入的資料列數",ylabel="完整 2,048 筆前向運算耗時（ms）",title="同一份 X、K、b；CPU 單執行緒，七次計時")
ax.grid(alpha=.18);fig.tight_layout();save("03-cpu-batching",fig)
# 4
fig,ax=plt.subplots(figsize=(9,3.7))
orders=[];names=[]
for key,label in [("False","不打亂"),("True","每輪打亂")]:
    for e,batches in enumerate(M["array_adapter"][key]):
        orders.append([int(v) for b in batches for v in b["ids"]]);names.append(f"{label}，第 {e+1} 輪")
ax.imshow(orders,cmap="tab20",vmin=0,vmax=19,aspect="auto")
for i,row in enumerate(orders):
    for j,v in enumerate(row):ax.text(j,i,str(v),ha="center",va="center",color="#111",fontsize=12)
for edge in [3.5,7.5]:ax.axvline(edge,color="#222",linewidth=2)
ax.set(yticks=range(4),yticklabels=names,xticks=range(11),xticklabels=range(1,12),xlabel="讀取位置；數字是資料 ID，標籤與同一 ID 一起移動",title="實際 ArrayDataAdapter：11 筆、batch 4，最後一批保留 3 筆")
fig.tight_layout();save("04-shuffle-pairs",fig)
# 5
fig,axs=plt.subplots(1,3,figsize=(9,3.5),sharey=True)
for ax,mode in zip(axs,["sorted","fixed_random","reshuffle"]):
    v=A["order_analysis"][0]["modes"][mode]["first_batch_label_counts"]
    ax.bar(range(10),v,color=colors[mode]);ax.set(title=labels[mode],xticks=range(10),xlabel="數字類別",ylim=(0,105))
axs[0].set_ylabel("第一批 100 張內的數量");fig.suptitle("同一初始化：固定隨機與每輪重排的第一批完全相同")
fig.tight_layout();save("05-first-batch",fig)
# 6 curves
fig,axs=plt.subplots(1,2,figsize=(10,4))
for mode in ["sorted","fixed_random","reshuffle"]:
    rr=[r for r in R if r["dataset"]=="mnist" and r["mode"]==mode]
    for ax,split in zip(axs,["train","val"]):
        curves=[]
        for i,r in enumerate(rr):
            h=json.loads((ROOT/r["path"]/"history.json").read_text("utf-8"))
            v=[q[split]["ce"] for q in h];curves.append(v)
            ax.plot(range(1,16),v,color=colors[mode],alpha=.35,linestyle=styles[i],linewidth=1)
        ax.plot(range(1,16),np.mean(curves,axis=0),color=colors[mode],linewidth=2.4,label=labels[mode])
        ax.set(title={"train":"固定權重的訓練 CE","val":"固定權重的驗證 CE"}[split],xlabel="epoch",ylabel="交叉熵")
        ax.grid(alpha=.18)
axs[1].legend();fig.tight_layout();save("06-mnist-curves",fig)
# 7
fig,ax=plt.subplots(figsize=(7,4.2))
for j,mode in enumerate(["sorted","fixed_random","reshuffle"]):
    v=np.array(A["groups"]["mnist-"+mode]["selected"]["test"]["accuracy"]["values"])*100
    ax.scatter(j+np.array([-.1,0,.1]),v,s=60,color=colors[mode])
    ax.hlines(v.mean(),j-.22,j+.22,color=colors[mode],linewidth=3)
    for i,y in enumerate(v):ax.annotate(f"{y:.2f}",(j+(i-1)*.1,y),xytext=(0,(-18 if i==2 else 8) if mode=="sorted" else (8 if i!=1 else -15)),textcoords="offset points",ha="center",fontsize=9)
ax.set(xticks=range(3),xticklabels=[labels[m] for m in ["sorted","fixed_random","reshuffle"]],ylabel="測試 accuracy（%）",ylim=(35,100),title="以 validation CE 選模；三點是 seeds 17／31／59")
ax.grid(axis="y",alpha=.18);fig.tight_layout();save("07-mnist-results",fig)
# 8
fig,ax=plt.subplots(figsize=(8,4))
for mode in ["sorted","fixed_random","reshuffle"]:
    v=np.array([r["selected"]["test"]["per_class_recall"] for r in R if r["dataset"]=="mnist" and r["mode"]==mode])
    ax.plot(range(10),100*v.mean(0),"o-",label=labels[mode],color=colors[mode])
ax.set(xticks=range(10),xlabel="真實數字",ylabel="每類召回率（%，三 seed 平均）",ylim=(-2,102))
ax.legend();ax.grid(alpha=.18);fig.tight_layout();save("08-mnist-recall",fig)
# 9 gallery
fig,axs=plt.subplots(8,8,figsize=(8,8))
w=F["first_kernel"];limit=np.max(np.abs(w))
for u,ax in enumerate(axs.flat):
    ax.imshow(w[:,u].reshape(28,28),cmap="RdBu_r",vmin=-limit,vmax=limit);ax.set_title(str(u),fontsize=8);ax.axis("off")
fig.suptitle("第一層 64 個單元：紅色權重為正、藍色為負；全圖共用色階",fontsize=13)
fig.tight_layout(rect=[0,0,1,.96]);save("09-first-weight-gallery",fig)
# 10-12 chosen units
for no,u in enumerate(F["units"],10):
    u=int(u);fig,axs=plt.subplots(2,5,figsize=(10,4))
    axs[0,0].imshow(w[:,u].reshape(28,28),cmap="RdBu_r",vmin=-limit,vmax=limit)
    axs[0,0].set_title(f"單元 {u} 的權重")
    axs[1,0].imshow(F[f"unit{u}_box"],cmap="gray",vmin=0,vmax=1);axs[1,0].set_title("使線性加總最大的輸入")
    imgs=F[f"unit{u}_top_images"];ys=F[f"unit{u}_top_labels"];vals=F[f"unit{u}_top_activation"]
    for k,ax in enumerate([*axs[0,1:],*axs[1,1:]]):
        ax.imshow(imgs[k],cmap="gray",vmin=0,vmax=1);ax.set_title(f"標籤 {ys[k]} · {vals[k]:.2f}")
    for ax in axs.flat:ax.axis("off")
    fig.suptitle(f"固定 selected 模型：測試集對單元 {u} 反應最高的八張圖",fontsize=14)
    fig.tight_layout(rect=[0,0,1,.94]);save(f"{no:02d}-unit{u}-preference",fig)
# 13 contribution
u=int(F["units"][0]);rec=A["first_layer"]["units"][0]
fig,axs=plt.subplots(1,3,figsize=(10,3.5))
axs[0].imshow(F[f"unit{u}_example"],cmap="gray",vmin=0,vmax=1);axs[0].set_title(f"測試影像 #{rec['example_test_index']}")
axs[1].imshow(w[:,u].reshape(28,28),cmap="RdBu_r",vmin=-limit,vmax=limit);axs[1].set_title(f"第一層單元 {u} 的權重")
c=F[f"unit{u}_contribution"];lim=abs(c).max()
axs[2].imshow(c,cmap="RdBu_r",vmin=-lim,vmax=lim);axs[2].set_title("逐像素貢獻 x[i] × w[i]")
for ax in axs:ax.axis("off")
fig.suptitle(f"正項 {rec['example_positive_sum']:.4f}  + 負項 {rec['example_negative_sum']:.4f}  + bias {rec['bias']:.4f}  = {rec['example_z']:.4f}")
fig.tight_layout(rect=[0,0,1,.9]);save("13-pixel-contributions",fig)
# 14 box max
fig,ax=plt.subplots(figsize=(7,4.4))
v=[r["top_activation"][0] for r in A["first_layer"]["units"]];v2=[r["box_z"] for r in A["first_layer"]["units"]]
xx=np.arange(3);ax.bar(xx-.18,v,.36,label="測試集最高 activation",color="#277ba8")
ax.bar(xx+.18,v2,.36,label="像素介於 0 與 1 的理論最大值",color="#c58b32")
ax.set(xticks=xx,xticklabels=[f"單元 {int(u)}" for u in F["units"]],ylabel="ReLU activation",ylim=(0,24))
for xpos,val in zip(xx-.18,v):ax.text(xpos,val+.25,f"{val:.2f}",ha="center",fontsize=10)
for xpos,val in zip(xx+.18,v2):ax.text(xpos,val+.25,f"{val:.2f}",ha="center",fontsize=10)
ax.legend(loc="upper center",bbox_to_anchor=(.5,1.22),frameon=False);ax.grid(axis="y",alpha=.15)
fig.tight_layout();save("14-box-maximum",fig)

# 15-17 tSNE
cmap=plt.get_cmap("tab10")
for j,name in enumerate(["h1","h2","h3"],15):
    fig,ax=plt.subplots(figsize=(6.2,5.4));xy=T[name+"_p30"];y=T["labels"]
    for c in range(10):ax.scatter(xy[y==c,0],xy[y==c,1],s=12,alpha=.8,color=cmap(c),label=str(c))
    ax.set(title=f"第 {name[-1]} 隱藏層的 64 維表徵 → t-SNE\n1,000 張固定測試影像，perplexity 30",xticks=[],yticks=[])
    ax.legend(ncol=5,loc="lower center",bbox_to_anchor=(.5,-.16),markerscale=1.5)
    fig.tight_layout();save(f"{j:02d}-tsne-{name}",fig)
# 18 perplexity
fig,axs=plt.subplots(1,3,figsize=(11,3.6));y=T["labels"]
for ax,p in zip(axs,[5,30,50]):
    xy=T[f"h1_p{p}"];ax.scatter(xy[:,0],xy[:,1],c=y,cmap="tab10",s=6,alpha=.8,vmin=0,vmax=9)
    ax.set(title=f"perplexity {p}",xticks=[],yticks=[])
fig.suptitle("相同第一層表徵、相同初始二維點，改變鄰域尺度")
fig.tight_layout();save("18-tsne-perplexity",fig)
# 19 neighbors
fig,axs=plt.subplots(1,2,figsize=(10,4),gridspec_kw={"width_ratios":[1,1.5]})
rr=A["representations"]["neighbors"];names=["原像素","第1層","第2層","第3層"]
vals=[r["mean_same_label_fraction"]*100 for r in rr]
axs[0].bar(names,vals,color=["#999","#277ba8","#258267","#985ab3"])
for j,v in enumerate(vals):axs[0].text(j,v+.5,f"{v:.2f}",ha="center")
axs[0].set(ylabel="十個鄰居中同標籤的比例（%）",ylim=(0,100))
for r,name,ls in zip(rr,names,["-","--",":","-."]):axs[1].plot(range(10),100*np.array(r["per_class"]),"o",linestyle=ls,label=name)
axs[1].set(xticks=range(10),xlabel="真實數字",ylim=(50,100));axs[1].legend(ncol=2);axs[1].grid(alpha=.15)
fig.suptitle("直接在原像素／64維表徵找鄰居：每個點排除自己")
fig.tight_layout();save("19-original-space-neighbors",fig)
# 20 word bags
fig,axs=plt.subplots(1,2,figsize=(9,3.5))
for ax,key,title in zip(axs,["counts","binary"],["字詞次數","只記有沒有出現"]):
    v=np.array(M["bag_of_words"][key]);ax.imshow(v,cmap="Blues",vmin=0,vmax=2,aspect="auto")
    for (i,j),num in np.ndenumerate(v):ax.text(j,i,str(num),ha="center",va="center",fontsize=13,color="white" if num==2 else "#13243e")
    ax.set(xticks=range(4),xticklabels=M["bag_of_words"]["vocabulary"],yticks=range(3),yticklabels=["stock rises president wins","president wins stock rises","stock stock rises"],title=title)
    ax.tick_params(axis="x",rotation=25)
fig.tight_layout();save("20-bag-of-words",fig)
# Reuters
desc=json.loads((OUT/"reuters-description.json").read_text("utf-8"));cnt=np.array(desc["label_counts_train"])
fig,ax=plt.subplots(figsize=(11,4));idx=np.argsort(-cnt)
ax.bar(range(46),cnt[idx],color=["#c58b32" if c in [3,4] else "#277ba8" for c in idx])
ax.set_yscale("log");ax.set(xticks=range(46),xticklabels=[desc["classes"][c] for c in idx],ylabel="訓練文章數（log 軸）",title="Reuters：7,185 篇訓練文章分布在 46 類")
ax.tick_params(axis="x",rotation=90,labelsize=8);fig.tight_layout();save("21-reuters-class-counts",fig)
fig,axs=plt.subplots(1,2,figsize=(10,4))
for mode in ["linear","hidden64"]:
    rr=[r for r in R if r["dataset"]=="reuters" and r["mode"]==mode]
    for ax,split in zip(axs,["train","val"]):
        vs=[]
        for i,r in enumerate(rr):
            h=json.loads((ROOT/r["path"]/"history.json").read_text("utf-8"));v=[q[split]["ce"] for q in h];vs.append(v)
            ax.plot(range(1,21),v,linestyle=styles[i],color=colors[mode],alpha=.35,linewidth=1)
        ax.plot(range(1,21),np.mean(vs,0),color=colors[mode],label=labels[mode],linewidth=2.5)
        ax.set(xlabel="epoch",ylabel="交叉熵",title="訓練" if split=="train" else "驗證");ax.grid(alpha=.18)
axs[1].legend();fig.tight_layout();save("22-reuters-curves",fig)
fig,ax=plt.subplots(figsize=(8,4.5))
for i,mode in enumerate(["linear","hidden64"]):
    vs=A["groups"]["reuters-"+mode]["selected"]["test"]
    for j,key in enumerate(["accuracy","macro_recall","macro_f1"]):
        v=np.array(vs[key]["values"])*100;x=j+(i-.5)*.22
        ax.scatter(x+np.array([-.035,0,.035]),v,color=colors[mode],s=45,label=labels[mode] if j==0 else None)
        ax.hlines(v.mean(),x-.09,x+.09,color=colors[mode],linewidth=3)
ax.set(xticks=range(3),xticklabels=["accuracy","macro recall","macro F1"],ylabel="百分比（每點一個 seed）",ylim=(0,85),title="文章平均約75%；每個主題等權時約25–28%")
ax.legend();ax.grid(axis="y",alpha=.18);fig.tight_layout();save("23-reuters-metrics",fig)
fig,ax=plt.subplots(figsize=(8,4.5))
for mode,marker in [("linear","o"),("hidden64","s")]:
    v=np.mean([r["selected"]["test"]["per_class_recall"] for r in R if r["dataset"]=="reuters" and r["mode"]==mode],0)
    ax.scatter(cnt,100*v,color=colors[mode],marker=marker,label=labels[mode],s=45,alpha=.8)
    for c in [3,4,16,20]:ax.annotate(desc["classes"][c],(cnt[c],100*v[c]),xytext=(3,4),textcoords="offset points",fontsize=8)
ax.set_xscale("log");ax.set(xlabel="該類訓練文章數（log 軸）",ylabel="測試召回率（%，三 seed 平均）",ylim=(-3,103),title="每個點是一個主題；少量類別中有多個召回率為0")
ax.legend();ax.grid(alpha=.15);fig.tight_layout();save("24-reuters-recall",fig)
(OUT/"figure-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"figures":len(manifest),"paths":manifest},ensure_ascii=False),flush=True)
