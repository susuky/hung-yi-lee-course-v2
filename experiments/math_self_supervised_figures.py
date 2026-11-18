"""Draw exact figures from the saved self-supervised results."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments"/"output"/"self-supervised"
FIG=ROOT/"assets"/"experiments"/"self-supervised";FIG.mkdir(parents=True,exist_ok=True)
SOURCE=OUT/"results.json";R=json.loads(SOURCE.read_text(encoding="utf-8"))["mechanisms"]
font=Path(r"C:\Windows\Fonts\msjh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=[font_manager.FontProperties(fname=str(font)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":17,"axes.labelsize":12,
 "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,
 "figure.facecolor":"white","axes.facecolor":"white","svg.fonttype":"none"})
BLUE="#2865ad";ORANGE="#d2772f";GREEN="#23866f";RED="#b74449";GRAY="#626e7a"
manifest=[]
def save(fig,name,caption):
    for ext in ["png","svg"]:
        p=FIG/(name+"."+ext);fig.savefig(p,dpi=120,bbox_inches="tight")
        manifest.append({"path":p.relative_to(ROOT).as_posix(),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
                         "bytes":p.stat().st_size,"caption":caption})
    plt.close(fig)
def bars(ax,values,labels,colors,fmt=".3f"):
    x=np.arange(len(values));ax.bar(x,values,color=colors,width=.65)
    ax.set_xticks(x,labels)
    for i,v in enumerate(values): ax.annotate(format(v,fmt),(i,v),xytext=(0,5 if v>=0 else -17),
                        textcoords="offset points",ha="center",fontsize=12)
def matrix(ax,values,title,labels=None,vmin=0,vmax=1,mask=None):
    m=np.asarray(values)
    image=ax.imshow(np.ma.array(m,mask=mask),cmap="Blues",vmin=vmin,vmax=vmax)
    ax.set_title(title)
    labels=labels or [str(i+1) for i in range(m.shape[0])]
    ax.set_xticks(np.arange(m.shape[1]),labels);ax.set_yticks(np.arange(m.shape[0]),labels)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if mask is not None and mask[i,j]:
                ax.add_patch(Rectangle((j-.5,i-.5),1,1,fc="#e6e9ed",ec="white"))
                ax.text(j,i,"無效",ha="center",va="center",color=GRAY,fontsize=11)
            else: ax.text(j,i,f"{m[i,j]:.3f}",ha="center",va="center",
                           color="white" if m[i,j]>(vmin+vmax)*.58 else "#182534",fontsize=12)
    return image
r=R["cross_entropy_step"]
fig,ax=plt.subplots(figsize=(8.5,4.6),layout="constrained")
x=np.arange(4);ax.bar(x-.18,r["probabilities"],.34,label="更新前",color=BLUE)
ax.bar(x+.18,r["new_probabilities"],.34,label="一次 SGD 後",color=GREEN)
for i,(p,q) in enumerate(zip(r["probabilities"],r["new_probabilities"])):
    ax.text(i-.18,p+.015,f"{p:.3f}",ha="center",fontsize=11)
    ax.text(i+.18,q+.015,f"{q:.3f}",ha="center",fontsize=11)
ax.set_xticks(x,r["tokens"]);ax.set_ylim(0,.86);ax.set_ylabel("預測機率")
ax.set_title("正確答案「灣」：0.700 → 0.740");ax.legend(loc="upper left")
ax.text(.98,.91,f"loss  {r['loss']:.4f} → {r['new_loss']:.4f}",transform=ax.transAxes,ha="right",fontsize=13)
save(fig,"ce-update","同一組四類 logits 做一次 SGD，正確類別機率由 .700 升到 .740，交叉熵由 .3567 降到 .3008。")
r=R["reduction_and_context_gradient"]
fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
for ax,key,title in zip(axes,["token_weights","sentence_weights"],["每個被選 token 同權重","每句先平均，再讓兩句同權重"]):
    bars(ax,r[key],["句A唯一","句B第1","句B第2","句B第3"],[ORANGE,BLUE,BLUE,BLUE])
    ax.set_ylim(0,.61);ax.set_ylabel("該 token 的 loss 權重");ax.set_title(title)
axes[0].text(.5,.9,f"loss = {r['token_mean']:.6f}",transform=axes[0].transAxes,ha="center")
axes[1].text(.5,.9,f"loss = {r['sentence_mean']:.6f}",transform=axes[1].transAxes,ha="center")
save(fig,"loss-weighting","四個 NLL 不變，token mean 與 sentence mean 會給出不同的梯度權重與平均值。")
r=r["context"]
fig,axes=plt.subplots(1,2,figsize=(9,4.2),layout="constrained")
bars(axes[0],r["weights"],["內容1：v=2","內容2：v=0"],[BLUE,GREEN])
axes[0].set_ylim(0,1);axes[0].set_ylabel("注意力權重");axes[0].set_title("單一預測 h = 0.5")
bars(axes[1],r["value_gradient"],["∂L / ∂v₁","∂L / ∂v₂"],[BLUE,GREEN])
axes[1].set_ylim(-.48,.05);axes[1].axhline(0,color=GRAY,lw=.8);axes[1].set_title("兩個上下文都收到梯度")
save(fig,"context-gradient","h=.25×2+.75×0，目標1，L=.125；即使只在一個輸出位置計分，兩個可見 value 的梯度為−.125與−.375。")
r=R["causal_and_shift"]
fig,axes=plt.subplots(1,2,figsize=(9,4.7),layout="constrained")
for ax,key,title in zip(axes,["full_attention","causal_attention"],["雙向：每列讀取全部位置","因果：右上方權重為 0"]):
    matrix(ax,r[key],title);ax.set_xlabel("被讀取的位置 j");ax.set_ylabel("目前位置 i")
fig.suptitle("同一組 Q、K，改變可見範圍",fontsize=18)
save(fig,"causal-mask","雙向與因果注意力共用 Q、K；因果版在 softmax 前將未來位置設成負無限大。")
r=R["qa_spans"]
fig,ax=plt.subplots(figsize=(6.7,5.3),layout="constrained")
m=np.asarray(r["span_products"]);mask=np.tril(np.ones_like(m,dtype=bool),-1)
matrix(ax,m,"只在 s ≤ e 的格子選答案",vmax=.1,mask=mask)
ax.set_xlabel("結束位置 e");ax.set_ylabel("起始位置 s")
ax.add_patch(Rectangle((1.5,1.5),1,1,fill=False,ec=ORANGE,lw=3))
ax.text(.5,-.18,"獨立最大值 (3,1) 的分數 .56；合法最大值 (3,3) 是 .08",
        transform=ax.transAxes,ha="center",fontsize=11)
save(fig,"qa-valid-spans","把起點與終點機率相乘，排除 e<s 後，合法答案為(3,3)，分數 .08。")
r=R["language_shift"]
fig,axes=plt.subplots(1,3,figsize=(12,4.2),layout="constrained")
target=np.asarray(r["target"])
for ax,key,title,metric in zip(axes,["source","moved","biased_points"],
        ["移動前","兩語料語意組成相同","目標語料多放三筆第4類"],
        [r["before"],r["after"],r["biased_metrics"]]):
    points=np.asarray(r[key])
    ax.scatter(target[:,0],target[:,1],marker="x",s=110,lw=2.5,c=ORANGE,label="目標語言")
    ax.scatter(points[:,0],points[:,1],s=50,facecolors="none",edgecolors=BLUE,lw=2,label="來源語言 / 移動後")
    for i,(x,y) in enumerate(points): ax.annotate(str(i+1),(x,y),xytext=(4,6),textcoords="offset points",color=BLUE)
    ax.set_title(title,fontsize=14);ax.set_xlabel("表示第1維");ax.set_ylabel("表示第2維")
    ax.set_ylim(-2.25,1.85);ax.grid(alpha=.17);ax.text(.02,.98,
        f"Top-1 {metric['top1_accuracy']:.2f}\nMRR {metric['mrr']:.3f}",transform=ax.transAxes,va="top",fontsize=11)
    ax.set_xlim((-4.1,4.9) if key=="source" else (-4.1,.6))
axes[0].legend(loc="lower right",fontsize=9)
save(fig,"language-mean-shift","構造的 h=語意+語言偏移：平衡語料算出(−5,−2)，四點完全對齊；目標語料偏向第4類時，平均值多帶入語意偏差。")
r=R["miniature_mlm"];history=r["history"]
fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
axes[0].plot([h["step"] for h in history],[h["validation_loss"] for h in history],c=BLUE,lw=2)
axes[0].scatter([0,600],[r["initial_validation"]["loss"],r["final_validation"]["loss"]],c=ORANGE,zorder=3)
axes[0].set_xlabel("更新次數");axes[0].set_ylabel("固定遮罩驗證 CE");axes[0].set_title("同一模型，固定 600 次更新")
axes[0].grid(alpha=.2);axes[0].text(.98,.96,f"3.2463 → {r['final_validation']['loss']:.4f}",
 transform=axes[0].transAxes,ha="right",va="top",fontsize=14)
bars(axes[1],r["final_validation"]["loss_by_position"],["時間","動作","對象","屬性"],[GRAY,BLUE,GREEN,ORANGE])
axes[1].set_ylim(0,1.75);axes[1].set_ylabel("每個位置的驗證 CE");axes[1].set_title("時間有四選項，其餘各有兩選項")
save(fig,"mini-mlm-training","546 個參數的小模型在48筆訓練模板、16筆保留模板上固定更新600次；驗證時逐一遮住四個內容位置。")
apple=r["apple"];xy=np.asarray(apple["pca_coordinates"]);labels=np.asarray(apple["categories"])
data=np.load(OUT/"mini-mlm-data.npz");heldout=data["validation_mask"][np.asarray(apple["row_indices"])]
fig,ax=plt.subplots(figsize=(8.4,4.6),layout="constrained")
for cat,name,color in [(0,"吃 / 切 的蘋果",GREEN),(1,"買 / 更新 的蘋果",BLUE)]:
    for val,marker in [(False,"o"),(True,"s")]:
        take=(labels==cat)&(heldout==val)
        ax.scatter(xy[take,0],xy[take,1],s=55,marker=marker,c=color,alpha=.7,
                   label=name+("・保留組合" if val else "・訓練組合"))
ax.set_xlabel("PCA 第1軸（由這32個向量計算）");ax.set_ylabel("PCA 第2軸")
ax.set_title("輸入都是同一個「蘋果」token，上下文改變輸出向量")
ax.grid(alpha=.18);ax.legend(fontsize=10,loc="center")
ax.set_xlim(-5.3,5.3);ax.set_ylim(-.64,.64)
save(fig,"mini-mlm-context","32個蘋果位置的8維向量投影至同一組PCA軸；顏色由資料模板標籤標示，方形表示未參與訓練的保留組合。")
r=R["contrastive_and_byol"];fig,axes=plt.subplots(1,2,figsize=(9,4.4),layout="constrained")
for ax,case in zip(axes,r["temperature_cases"]):
    matrix(ax,case["probabilities"],f"τ={case['temperature']}: loss={case['symmetric_loss']:.4f}")
    ax.set_xlabel("候選 view");ax.set_ylabel("anchor view")
    for i,j in enumerate(r["positive_indices"]): ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,ec=ORANGE,lw=2))
save(fig,"contrastive-probabilities","四個單位向量形成兩組正例；移除自己這格，正例仍在分母中。降低溫度讓這組已分開的正例機率更集中。")
target=OUT/"figures.json"
target.write_text(json.dumps({"source_results_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
 "helper_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"figures":manifest},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"path":target.relative_to(ROOT).as_posix(),"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
                  "files":len(manifest)},ensure_ascii=False),flush=True)
