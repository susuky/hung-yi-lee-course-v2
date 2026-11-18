"""Read saved outputs and draw the MyGO experiment; no model calls."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/morning-imageclass2025"
FIG=ROOT/"assets/experiments/morning-imageclass2025"
FIG.mkdir(parents=True,exist_ok=True)
DATA=ROOT/"sources/data/morning-imageclass2025"
font=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":font.get_name(),"axes.unicode_minus":False,
                     "font.size":12,"axes.spines.top":False,"axes.spines.right":False})
def load(p): return json.loads(p.read_text(encoding="utf-8"))
def save(p,d): p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
labels=["anon","mutsumi","nyamuchi","rana","sakiko","soyo","taki","tomori","uika","umiri"]
result=load(OUT/"results.json")
rows={n:load(OUT/n/"best-valid.json")["rows"] for n in ["fixed","hflip"]}
initial=result["initial_valid"]
fig,ax=plt.subplots(1,2,figsize=(11.8,4.6),layout="constrained")
for name,title,color in [("fixed","固定縮圖","#285c97"),("hflip","訓練時水平翻轉","#ca6a28")]:
 hist=result["history"][name]; epochs=[0]+[r["epoch"] for r in hist]
 ax[0].plot(epochs,[initial["correct"]]+[r["valid"]["correct"] for r in hist],"-o",label=title,color=color)
 ax[1].plot(epochs,[initial["loss"]]+[r["valid"]["loss"] for r in hist],"-o",label=title,color=color)
 best=result["summaries"][name]
 ax[0].scatter([best["best_epoch"]],[best["best_valid"]["correct"]],s=150,facecolors="none",edgecolors=color,linewidth=2)
for a in ax:
 a.set_xlabel("完成的 epoch"); a.set_xticks(range(12)); a.grid(alpha=.2); a.legend(fontsize=10)
ax[0].set_ylabel("驗證答對張數 / 300");ax[0].set_title("同一批 300 張、固定視角")
ax[1].set_ylabel("逐張自然對數 CE 的平均");ax[1].set_title("Loss 持續下降，答對數會波動")
fig.savefig(FIG/"learning-curves.webp",dpi=160);plt.close(fig)
cm=np.array(result["summaries"]["fixed"]["confusion"])
norm=cm/cm.sum(axis=1,keepdims=True)
fig,ax=plt.subplots(figsize=(9.1,7.5),layout="constrained")
im=ax.imshow(norm,vmin=0,vmax=1,cmap="Blues")
ax.set_xticks(range(10),labels,rotation=40,ha="right")
ax.set_yticks(range(10),[f"{x} (n={int(n)})" for x,n in zip(labels,cm.sum(1))])
for i in range(10):
 for j in range(10):
  ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if norm[i,j]>.55 else "#18304b",fontsize=11)
ax.set_xlabel("預測角色");ax.set_ylabel("真實角色");ax.set_title("固定縮圖 CNN，第 11 輪：146 / 300")
fig.colorbar(im,ax=ax,label="該真實類別中的比例",shrink=.8)
fig.savefig(FIG/"confusion-fixed.webp",dpi=155);plt.close(fig)
per_class={}
for name in rows:
 c=np.array(result["summaries"][name]["confusion"])
 per_class[name]=[dict(label=labels[i],correct=int(c[i,i]),n=int(c[i].sum()),
                       recall=float(c[i,i]/c[i].sum())) for i in range(10)]
fig,ax=plt.subplots(figsize=(10.8,4.9),layout="constrained")
x=np.arange(10)
for off,name,title,color in [(-.19,"fixed","固定縮圖","#285c97"),(.19,"hflip","水平翻轉","#ca6a28")]:
 values=[r["recall"]*100 for r in per_class[name]]
 bars=ax.bar(x+off,values,width=.37,label=title,color=color)
 for b,r in zip(bars,per_class[name]):
  ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.5,str(r["correct"]),ha="center",fontsize=9)
ax.set_xticks(x,labels,rotation=30,ha="right");ax.set_ylim(0,100)
ax.set_ylabel("該角色召回率 (%)");ax.set_title("柱頂是答對張數；兩組總數都為 146")
ax.legend();ax.grid(axis="y",alpha=.2)
fig.savefig(FIG/"class-recall.webp",dpi=160);plt.close(fig)
z={n:np.array([r["logits"] for r in rows[n]]) for n in rows}
y=np.array([r["label"] for r in rows["fixed"]])
def probs(a):
 b=np.exp(a-a.max(1,keepdims=True));return b/b.sum(1,keepdims=True)
pr={n:probs(z[n]) for n in z}
ok={n:z[n].argmax(1)==y for n in z}
groups={"both_correct":np.flatnonzero(ok["fixed"]&ok["hflip"]).tolist(),
        "fixed_only":np.flatnonzero(ok["fixed"]&~ok["hflip"]).tolist(),
        "hflip_only":np.flatnonzero(~ok["fixed"]&ok["hflip"]).tolist(),
        "both_wrong":np.flatnonzero(~ok["fixed"]&~ok["hflip"]).tolist()}
cases=[]
for kind,indices in groups.items():
 i=indices[0] if kind!="both_wrong" else max(indices,key=lambda j:pr["fixed"][j].max())
 cases.append(dict(kind=kind,id=rows["fixed"][i]["id"],label=int(y[i]),true_label=labels[y[i]],
                  fixed=dict(pred=int(z["fixed"][i].argmax()),confidence=float(pr["fixed"][i].max())),
                  hflip=dict(pred=int(z["hflip"][i].argmax()),confidence=float(pr["hflip"][i].max()))))
canvas=Image.new("RGB",(1160,850),"#f7f9fc")
draw=ImageDraw.Draw(canvas)
ft=ImageFont.truetype("C:/Windows/Fonts/msjh.ttc",24)
small=ImageFont.truetype("C:/Windows/Fonts/msjh.ttc",21)
kind_titles={"both_correct":"兩組都答對","fixed_only":"固定組答對，翻轉組答錯",
             "hflip_only":"固定組答錯，翻轉組答對","both_wrong":"兩組都答錯"}
for k,c in enumerate(cases):
 x=(k%2)*580;y0=(k//2)*425
 draw.text((x+20,y0+15),kind_titles[c["kind"]],font=ft,fill="#14243b")
 draw.text((x+20,y0+50),f"ID {c['id']} · 真實 {c['true_label']}",font=small,fill="#14243b")
 with Image.open(DATA/"valid"/f"{c['id']}.png") as image:
  image=image.convert("RGB").resize((250,250),Image.Resampling.NEAREST)
 canvas.paste(image,(x+20,y0+90))
 for a,(key,title) in enumerate([("fixed","固定"),("hflip","翻轉")]):
  r=c[key];draw.text((x+290,y0+115+a*95),f"{title}: {labels[r['pred']]}\n機率 {r['confidence']:.3f}",font=small,fill="#14243b")
canvas.save(FIG/"prediction-cases.webp",quality=92)
ensembles={}
for name,p in [("mean_logits",probs((z["fixed"]+z["hflip"])/2)),
               ("mean_probabilities",(pr["fixed"]+pr["hflip"])/2)]:
 pred=p.argmax(1)
 ensembles[name]=dict(correct=int((pred==y).sum()),n=len(y),
                     accuracy=float((pred==y).mean()),
                     paired_vs_fixed=dict(rescued=int(((pred==y)&~ok["fixed"]).sum()),
                                          lost=int(((pred!=y)&ok["fixed"]).sum())),
                     loss=float(-np.log(p[np.arange(len(y)),y]).mean()),
                     rows=[dict(id=r["id"],label=r["label"],pred=int(k),probabilities=q.tolist())
                           for r,k,q in zip(rows["fixed"],pred,p)])
paired=dict(both_correct=len(groups["both_correct"]),fixed_only=len(groups["fixed_only"]),
            hflip_only=len(groups["hflip_only"]),both_wrong=len(groups["both_wrong"]))
train0={n:load(OUT/n/"best-train.json")["rows"][0] for n in rows}
batch={n:load(OUT/n/"first-update.json") for n in rows}
batch_summary={n:{k:v for k,v in batch[n].items() if k!="logits"} for n in rows}
prediction_preview={n:load(OUT/n/"predictions.json")[:3]+load(OUT/n/"predictions.json")[-2:] for n in rows}
report=dict(per_class=per_class,paired=paired,cases=cases,
 case_rule="first ID in each correctness group; both-wrong chooses largest fixed-model confidence",
 ensembles=ensembles,train_id0=train0,first_update=batch_summary,
 prediction_preview=prediction_preview,
 ensemble_disagree_ids=[a["id"] for a,b in zip(ensembles["mean_logits"]["rows"],
                         ensembles["mean_probabilities"]["rows"]) if a["pred"]!=b["pred"]])
save(OUT/"analysis.json",report)
print(json.dumps({k:v for k,v in report.items() if k not in ["ensembles","first_update"]},ensure_ascii=False),flush=True)
print(json.dumps({"ensembles":{n:{k:v for k,v in d.items() if k!="rows"} for n,d in ensembles.items()}},ensure_ascii=False),flush=True)
