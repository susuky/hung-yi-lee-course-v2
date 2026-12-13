"""Small numerical examples for the speech/image self-supervised lesson."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/morning_sslimage2022"
FIG = ROOT / "assets/experiments/morning-sslimage2022"
OUT.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Microsoft JhengHei", "axes.unicode_minus": False,
                     "font.size": 13, "figure.dpi": 140})
result = {"origin": "Constructed numerical examples. No pretrained speech/image model is run.",
          "software": {"numpy": np.__version__, "matplotlib": matplotlib.__version__}}

# One scalar acoustic-feature trajectory: interpolate only from unmasked samples.
signal = np.array([1,1.1,1.2,1.7,2.4,3,2.4,1.7,1.2,1.1,1.])
time = np.arange(len(signal))
mask_rows = []
fig, axes = plt.subplots(1,2,figsize=(12,4.1),sharey=True)
for ax, (name, masked) in zip(axes, [("遮一個時間點", [3]), ("連續遮五個時間點", [3,4,5,6,7])]):
    observed = np.setdiff1d(time,masked)
    prediction = np.interp(masked,observed,signal[observed])
    mae = np.abs(prediction-signal[masked]).mean()
    mask_rows.append({"name":name,"masked_indices":masked,"target":signal[masked].tolist(),
                      "interpolation":prediction.tolist(),"mean_absolute_error":float(mae)})
    ax.plot(time,signal,"o-",color="#387cb0",label="原始特徵")
    ax.plot(masked,prediction,"s--",color="#c05d24",label="用兩邊內插")
    ax.axvspan(min(masked)-.3,max(masked)+.3,color="#bbb",alpha=.2)
    ax.set(title=name+f"\n遮罩位置平均絕對誤差 {mae:.2f}",xlabel="時間點",xticks=[0,2,4,6,8,10])
    ax.grid(alpha=.2)
axes[0].set_ylabel("一個聲學特徵維度的值")
axes[1].legend(loc="upper right")
fig.suptitle("相鄰的值很接近時，填單一空格可以只靠內插",fontsize=17)
fig.tight_layout()
fig.savefig(FIG/"masking_interpolation.png",bbox_inches="tight")
plt.close(fig)
result["interpolation"]={"signal":signal.tolist(),"cases":mask_rows}

# One anchor, one positive and two negatives, with cosine scores.
contrastive_rows=[]
tau=.5
for name, scores in [
    ("容易的負例",[.8,0.,-.6]),
    ("接近的負例",[.8,.7,-.6]),
    ("同類卻被列為負例",[.8,.95,-.6]),
    ("全部特徵重合",[1.,1.,1.])]:
    logits=np.array(scores)/tau
    prob=np.exp(logits-logits.max()); prob/=prob.sum()
    gradients=prob.copy(); gradients[0]-=1; gradients/=tau
    contrastive_rows.append({"case":name,"cosine_scores":scores,"temperature":tau,
      "candidate_probabilities":prob.tolist(),"positive_probability":float(prob[0]),
      "loss":float(-np.log(prob[0])),"d_loss_d_cosine_scores":gradients.tolist()})
fig,axes=plt.subplots(1,2,figsize=(12,4.7))
labels=[r["case"].replace("同類卻被列為負例","同類卻被\n列為負例") for r in contrastive_rows]
xx=np.arange(4)
for ax,key,title,col in [(axes[0],"positive_probability","正例分到的機率","#387cb0"),
                         (axes[1],"loss","這一個 anchor 的對比 loss","#c05d24")]:
    vals=[r[key] for r in contrastive_rows]
    ax.bar(xx,vals,color=col,width=.65)
    ax.set_xticks(xx,labels,fontsize=11)
    ax.set_title(title)
    ax.set_ylim(0,max(vals)*1.3)
    for x,y in zip(xx,vals):ax.text(x,y+.025,f"{y:.3f}",ha="center")
    ax.grid(axis="y",alpha=.2)
fig.suptitle("負例選法與特徵重合，會改變對比學習的 loss",fontsize=17)
fig.tight_layout()
fig.savefig(FIG/"contrastive_candidates.png",bbox_inches="tight")
plt.close(fig)
result["contrastive"]={"tau":tau,"candidate_count":3,"rows":contrastive_rows,
 "collapsed_loss_formula":"ln(3)","collapsed_loss":float(np.log(3))}

# Variance is measured across samples for each feature dimension.
spread=np.array([[-1,-1],[-1,1],[1,-1],[1,1.]],dtype=float)
duplicate=np.array([[-1.5,-1.5],[-.5,-.5],[.5,.5],[1.5,1.5]])
collapsed=np.full((4,2),2.)
def vicreg(a,b):
    n,d=a.shape
    ca=np.cov(a,rowvar=False,ddof=1);cb=np.cov(b,rowvar=False,ddof=1)
    sa=np.sqrt(a.var(axis=0,ddof=1)+1e-4)
    sb=np.sqrt(b.var(axis=0,ddof=1)+1e-4)
    invariant=float(np.square(a-b).sum(axis=1).mean())
    variance_a=float(np.maximum(0,1-sa).mean())
    variance_b=float(np.maximum(0,1-sb).mean())
    covariance_a=float(np.square(ca-np.diag(np.diag(ca))).sum()/d)
    covariance_b=float(np.square(cb-np.diag(np.diag(cb))).sum()/d)
    return {"view_a":a.tolist(),"view_b":b.tolist(),"std_a":sa.tolist(),"covariance_a":ca.tolist(),
      "invariance":invariant,"variance_a":variance_a,"variance_b":variance_b,
      "covariance_a_loss":covariance_a,"covariance_b_loss":covariance_b,
      "weighted_loss":25*invariant+25*(variance_a+variance_b)+covariance_a+covariance_b}
cases=[]
for name,a,b in [("所有輸入重合",collapsed,collapsed),("兩維存同一份資訊",duplicate,duplicate),
                 ("兩維都有變化",spread,spread),("同筆資料配錯",spread,-spread)]:
    row=vicreg(a,b);row["case"]=name;cases.append(row)
fig,axes=plt.subplots(1,3,figsize=(12,5.5),sharex=True,sharey=True)
for ax,row in zip(axes,cases[:3]):
    a=np.array(row["view_a"])
    ax.scatter(a[:,0],a[:,1],s=95,color="#387cb0")
    if row["case"]=="所有輸入重合": ax.annotate("4 筆重合",(2,2),xytext=(-.2,1.55),arrowprops={"arrowstyle":"->"},fontsize=12)
    ax.axhline(0,color="#aaa",lw=.7);ax.axvline(0,color="#aaa",lw=.7)
    ax.set(xlim=(-2.2,2.6),ylim=(-2.2,2.6),xlabel="特徵第 1 維",
      title=row["case"]+f'\n單側變化懲罰 {row["variance_a"]:.2f}\n單側共變異懲罰 {row["covariance_a_loss"]:.3f}')
    ax.grid(alpha=.15);ax.set_aspect("equal")
axes[0].set_ylabel("特徵第 2 維")
fig.suptitle("同樣讓兩個版本完全相同，特徵還可能長成三種樣子",fontsize=17,y=.98)
fig.tight_layout(rect=[0,0,1,.88])
fig.savefig(FIG/"variance_covariance.png",bbox_inches="tight")
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(13,4.6))
names=["重合","兩維重複","有變化","配對錯"]
for ax,title,vals in [
 (axes[0],"配對距離：同一筆的兩版本要接近",[r["invariance"] for r in cases]),
 (axes[1],"標準差：每一維都要有變化",[r["variance_a"]+r["variance_b"] for r in cases]),
 (axes[2],"共變異數：兩維別存同一份資訊",[r["covariance_a_loss"]+r["covariance_b_loss"] for r in cases])]:
    ax.bar(names,vals,color=["#c05d24","#a26baf","#387cb0","#5b8d5c"])
    ax.set_title(title,fontsize=12)
    ax.set_ylim(0,max(vals)*1.35)
    for x,y in enumerate(vals):ax.text(x,y+max(vals)*.025,f"{y:.3f}",ha="center")
    ax.grid(axis="y",alpha=.2)
fig.suptitle("VICReg 的三項條件，各自抓到不同的問題",fontsize=17)
fig.tight_layout()
fig.savefig(FIG/"vicreg_terms.png",bbox_inches="tight")
plt.close(fig)
result["vicreg"]={"definition":"Paper equations (1)-(6): squared Euclidean distance averaged over samples, sample covariance with n-1, gamma=1, epsilon=1e-4, weights=(25,25,1).",
                 "cases":cases}
# Barlow cross-correlations for nonconstant, centered columns.
def cross_corr(a,b):
    a=a-a.mean(0);b=b-b.mean(0)
    return a.T@b/np.sqrt((a*a).sum(0)[:,None]*(b*b).sum(0)[None,:])
result["barlow_twins"]=[]
for name,a,b in [("duplicate",duplicate,duplicate),("spread",spread,spread),("wrong_pair",spread,-spread)]:
    c=cross_corr(a,b)
    loss=np.square(1-np.diag(c)).sum()+.005*np.square(c-np.diag(np.diag(c))).sum()
    result["barlow_twins"].append({"case":name,"cross_correlation":c.tolist(),"lambda":.005,"loss":float(loss)})

# One component of student and teacher parameters.
student=np.array([0,2,-1,3,1,4.])
teacher=[0.]
for value in student[1:]: teacher.append(.9*teacher[-1]+.1*value)
fig,ax=plt.subplots(figsize=(10,4))
ax.plot(student,"o-",label="學生參數",color="#c05d24")
ax.plot(teacher,"s-",label="老師參數：0.9 × 舊老師 + 0.1 × 新學生",color="#387cb0")
ax.set(xlabel="更新次數",ylabel="同一個參數的數值",xticks=range(len(student)))
ax.grid(alpha=.2);ax.legend(loc="upper left",fontsize=11)
ax.annotate(f"{teacher[-1]:.5f}",(5,teacher[-1]),xytext=(4.45,-.3),arrowprops={"arrowstyle":"->"})
ax.set_title("移動平均讓目標隨學生更新，又保留前幾輪的狀態",fontsize=16)
fig.tight_layout()
fig.savefig(FIG/"teacher_ema.png",bbox_inches="tight")
plt.close(fig)
result["ema"]={"coefficient":.9,"student":student.tolist(),"teacher":teacher}
path=OUT/"results.json"
path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"result":path.relative_to(ROOT).as_posix(),
 "interpolation":[r["mean_absolute_error"] for r in mask_rows],
 "contrastive":[{"case":r["case"],"prob":r["positive_probability"],"loss":r["loss"]} for r in contrastive_rows],
 "vicreg":[{"case":r["case"],"loss":r["weighted_loss"]} for r in cases],
 "ema":teacher,"figures":[p.relative_to(ROOT).as_posix() for p in FIG.glob("*.png")]},ensure_ascii=False))
