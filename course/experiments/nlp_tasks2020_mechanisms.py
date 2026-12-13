"""Small, explicit calculations for the NLP-task lesson."""
import json,math
from collections import Counter
from datetime import date,timedelta
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/nlp-tasks-2020"
FIG=ROOT/"assets/diagrams/nlp-tasks-2020"
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def softmax(x):
 a=np.asarray(x,dtype=float);a=np.exp(a-a.max());return a/a.sum()
def span_example():
 tokens=["訂單","記錄","：","入住","9月9日","，","退房","9月11日","。"]
 start=np.array([-1.4,-1.2,-2.,-.6,1.9,-2.,-.4,2.4,-2.])
 end=np.array([-1.6,-1.2,-2.,-.8,2.6,-2.,-.5,1.3,-2.])
 ps,pe=softmax(start),softmax(end)
 raw=ps[:,None]*pe[None,:];allowed=np.triu(np.ones((9,9),bool))
 joint=np.where(allowed,raw,0.);mass=float(joint.sum());normalized=joint/mass
 best=tuple(map(int,np.unravel_index(joint.argmax(),joint.shape)))
 top=sorted([(float(joint[i,j]),i,j) for i in range(9) for j in range(i,9)],reverse=True)[:5]
 return dict(tokens=tokens,start_logits=start.tolist(),end_logits=end.tolist(),start_probabilities=ps.tolist(),end_probabilities=pe.tolist(),
  independent=[int(ps.argmax()),int(pe.argmax())],constrained=list(best),answer="".join(tokens[best[0]:best[1]+1]),
  allowed_mass=mass,joint=joint.tolist(),conditional_joint=normalized.tolist(),top5=[dict(start=i,end=j,product=p) for p,i,j in top])
def copy_example():
 gamma=.2;lam=.3
 sources={"vocabulary":(["詢問","預訂","完成"],[.1,.2,.7],gamma),
          "context":(["9月9日","雙人房","9月9日","兩晚"],[.2,.4,.3,.1],(1-gamma)*lam),
          "question":(["詢問","預訂"],[.25,.75],(1-gamma)*(1-lam))}
 vocab=["9月9日","雙人房","兩晚","詢問","預訂","完成"]
 components={};total=np.zeros(len(vocab))
 for name,(tokens,prob,gate) in sources.items():
  out=np.zeros(len(vocab))
  for token,p in zip(tokens,prob):out[vocab.index(token)]+=gate*p
  components[name]=out.tolist();total+=out
 return dict(gamma=gamma,lambda_=lam,sources={k:dict(tokens=t,probabilities=p,gate=g) for k,(t,p,g) in sources.items()},
             vocabulary=vocab,components=components,distribution=total.tolist(),sum=float(total.sum()),answer=vocab[int(total.argmax())])
def state_example():
 events=[
  dict(text="先查9月9日的雙人房。",intent="ask",updates=dict(checkin="2026-09-09",room="雙人房")),
  dict(text="住兩晚。",intent="inform",updates=dict(nights=2)),
  dict(text="日期改成9月12日。",intent="change",updates=dict(checkin="2026-09-12")),
  dict(text="那改回9月9日，請幫我訂。",intent="book",updates=dict(checkin="2026-09-09"))]
 state=dict(checkin=None,nights=None,room=None,checkout=None);rows=[]
 for ev in events:
  state.update(ev["updates"])
  state["checkout"]=(date.fromisoformat(state["checkin"])+timedelta(days=state["nights"])).isoformat() if state["checkin"] and state["nights"] else None
  missing=[k for k in ["checkin","nights","room"] if state[k] is None]
  available=None
  if missing:action="ask_"+missing[0];reply={"ask_nights":"想住幾晚？","ask_checkin":"哪一天入住？","ask_room":"想找哪種房型？"}[action]
  else:
   available={("2026-09-09","雙人房"):2,("2026-09-12","雙人房"):0}.get((state["checkin"],state["room"]),0)
   if not available:action="offer_alternative";reply="9月12日的雙人房已滿，要查別的日期嗎？"
   elif ev["intent"]=="book":action="confirm_details";reply="確認9月9日入住、9月11日退房，雙人房一間，對嗎？"
   else:action="report_availability";reply="9月9日入住、9月11日退房，雙人房還有空房。"
  rows.append(dict(text=ev["text"],intent=ev["intent"],updates=ev["updates"],state=dict(state),available_rooms=available,action=action,reply=reply))
 return dict(provenance="Authored rule-based state/policy calculation with a two-entry room fixture.",rows=rows)
def metric_examples():
 ranks=[1,4,2,None];rr=[1/r if r else 0. for r in ranks]
 gold=np.array([0.,1.,2.,3.,4.,5.]);pred=np.array([.5,1.3,2.1,2.9,3.7,4.5])
 p=np.array([.1,.6,.2,.1]);target=1;loss=-math.log(p[target]);grad=p.copy();grad[target]-=1
 # QA token overlap follows the paper's removal of a/an/the and punctuation.
 norm=lambda s:[w.lower().strip(".,!?") for w in s.split() if w.lower().strip(".,!?") not in ["a","an","the"]]
 gp=norm("within a cloud");pp=norm("a cloud")
 overlap=sum((Counter(gp)&Counter(pp)).values());precision=overlap/len(pp);recall=overlap/len(gp)
 return dict(retrieval=dict(ranks=ranks,reciprocal_ranks=rr,mrr=float(np.mean(rr))),
  similarity=dict(gold=gold.tolist(),predictions=pred.tolist(),pearson=float(np.corrcoef(gold,pred)[0,1]),rmse=float(np.sqrt(np.mean((gold-pred)**2)))),
  classification=dict(probabilities=p.tolist(),target=target,cross_entropy=loss,logit_gradient=grad.tolist()),
  qa=dict(gold="within a cloud",prediction="a cloud",normalized_gold=gp,normalized_prediction=pp,overlap=overlap,
          precision=precision,recall=recall,f1=2*precision*recall/(precision+recall),exact_match=int(gp==pp)))
def segmentation_example():
 text="臺灣大學學生很多";boundaries=[4,6,8];start=0;words=[]
 for end in boundaries:words.append(text[start:end]);start=end
 return dict(text=text,end_positions_one_based=boundaries,labels=["Y" if i+1 in boundaries else "N" for i in range(len(text))],words=words,
             alternate_words=["臺灣","大學","學生","很多"],alternate_end_positions_one_based=[2,4,6,8])
def edits_example():
 tokens=["I","are","very","very","happy"];edits=[["COPY",None],["REPLACE","am"],["DELETE",None],["COPY",None],["APPEND","today"]]
 output=[]
 for token,(op,value) in zip(tokens,edits):
  if op in ["COPY","APPEND"]:output.append(token)
  if op in ["REPLACE","APPEND"]:output.append(value)
 return dict(input=tokens,edits=[dict(operation=op,value=value) for op,value in edits],output=output,
             provenance="Authored parallel edit arithmetic; no learned edit model.")
def figures(r):
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 from matplotlib.patches import Rectangle
 plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,"font.size":11})
 FIG.mkdir(parents=True,exist_ok=True)
 q=r["span"];n=len(q["tokens"])
 fig,ax=plt.subplots(figsize=(8.8,6.8));a=np.array(q["conditional_joint"]);shown=np.ma.masked_where(np.tril(np.ones_like(a),-1)>0,a)
 cmap=plt.get_cmap("Blues").copy();cmap.set_bad("#eeeeee")
 im=ax.imshow(shown,cmap=cmap,vmin=0,vmax=a.max())
 labels=[f"{i} {w}" for i,w in enumerate(q["tokens"])]
 ax.set(xticks=range(n),xticklabels=labels,yticks=range(n),yticklabels=labels,xlabel="End index",ylabel="Start index",title="Only start <= end is allowed")
 ax.tick_params(axis="x",rotation=45)
 for i in range(n):
  for j in range(i,n):
   if a[i,j]>.025:ax.text(j,i,f"{a[i,j]:.3f}",ha="center",va="center",color="white" if a[i,j]>a.max()*.55 else "#183040",fontsize=9)
 i,j=q["constrained"];ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,color="#da783b",linewidth=3))
 fig.colorbar(im,ax=ax,label="Probability conditioned on valid spans",shrink=.8)
 fig.savefig(FIG/"06-span-decoding.png",dpi=150,bbox_inches="tight",facecolor="white");plt.close(fig)
 c=r["copy"];fig,ax=plt.subplots(figsize=(9.5,4.5));bottom=np.zeros(len(c["vocabulary"]))
 for name,color in [("vocabulary","#737ea6"),("context","#3b8b81"),("question","#ce8c45")]:
  vals=np.array(c["components"][name]);ax.bar(c["vocabulary"],vals,bottom=bottom,label=name,color=color);bottom+=vals
 for i,v in enumerate(bottom):ax.text(i,v+.008,f"{v:.3f}",ha="center")
 ax.set(ylim=(0,.55),ylabel="Probability",title="One word can receive mass from more than one source")
 ax.legend();ax.grid(axis="y",alpha=.2);fig.savefig(FIG/"07-copy-distribution.png",dpi=150,bbox_inches="tight",facecolor="white");plt.close(fig)
 rows=r["dialogue"]["rows"];fig,ax=plt.subplots(figsize=(12,4.5));ax.axis("off")
 cells=[[str(i+1),x["text"],(x["state"]["checkin"] or "—")[5:],str(x["state"]["nights"] or "—"),(x["state"]["checkout"] or "—")[5:] if x["state"]["checkout"] else "—",x["action"]] for i,x in enumerate(rows)]
 table=ax.table(cellText=cells,colLabels=["輪","本輪句子","入住","晚數","退房","下一步"],cellLoc="left",colLoc="left",loc="center",colWidths=[.05,.37,.10,.07,.10,.25])
 table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2.7)
 for (i,j),cell in table.get_celld().items():
  cell.set_edgecolor("#d2dce4");cell.set_facecolor("#dcecf4" if i==0 else ("#f5f8fa" if i%2 else "white"))
  if i==0:cell.set_text_props(weight="bold")
 ax.set_title("收到更正後，入住日與推算的退房日一起更新",pad=15)
 fig.savefig(FIG/"08-dialogue-state.png",dpi=150,bbox_inches="tight",facecolor="white");plt.close(fig)
 m=r["metrics"];fig,axes=plt.subplots(1,2,figsize=(10.5,4.4))
 rr=m["retrieval"]["reciprocal_ranks"];bars=axes[0].bar(["Rank 1","Rank 4","Rank 2","Not found"],rr,color="#326fa8")
 axes[0].bar_label(bars,labels=[f"{v:.2f}" for v in rr]);axes[0].axhline(m["retrieval"]["mrr"],color="#cc7042",label="MRR = 0.4375")
 axes[0].set(ylim=(0,1.15),ylabel="Reciprocal rank",title="Ranking rewards early relevant results");axes[0].legend()
 g=np.array(m["similarity"]["gold"]);p=np.array(m["similarity"]["predictions"]);axes[1].plot([0,5],[0,5],color="#999999",linestyle="--",label="Exact score")
 axes[1].scatter(g,p,color="#326fa8");axes[1].plot(g,p,color="#326fa8",alpha=.5,label="Predicted = 0.8 × gold + 0.5")
 axes[1].set(xlim=(-.2,5.2),ylim=(-.2,5.2),xlabel="Gold similarity",ylabel="Predicted similarity",title=f"Pearson = {m['similarity']['pearson']:.1f}; RMSE = {m['similarity']['rmse']:.3f}")
 axes[1].legend(fontsize=9);fig.tight_layout()
 fig.savefig(FIG/"09-task-metrics.png",dpi=150,bbox_inches="tight",facecolor="white");plt.close(fig)
def run():
 r=dict(provenance="Author calculations based on the lecture's task interfaces.",span=span_example(),copy=copy_example(),dialogue=state_example(),
        metrics=metric_examples(),segmentation=segmentation_example(),edits=edits_example())
 save(OUT/"mechanisms.json",r);figures(r)
 print(json.dumps({k:v for k,v in r.items() if k not in ["span"]},ensure_ascii=False),flush=True)
 print(json.dumps({k:v for k,v in r["span"].items() if k not in ["joint","conditional_joint"]},ensure_ascii=False),flush=True)
 return r
if __name__=="__main__":run()
