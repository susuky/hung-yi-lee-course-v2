"""Tables, editable experiments, and figures for Structured SVM + Hidden."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from IPython.display import display, Markdown
from hidden_core import (jsonable, boxes, integral_image, rectangle_sums, branch_bound,
                         all_iou, solve_qp, latent_qp, forced_alignment,
                         hmm_expectation, hmm_m_step)
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":10,
 "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130})
COLORS=["#2563eb","#e76f51","#159588","#9b5de5","#d69b16","#52657c"]
def read_json(path):
 return json.loads(Path(path).read_text(encoding="utf-8"))
def write_json(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(jsonable(value),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def cell_value(x):
 return json.dumps(jsonable(x),ensure_ascii=False) if isinstance(x,(dict,list,tuple,np.ndarray)) else x
def export_tables(tree,out,prefix):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);files=[]
 def walk(v,path):
  if isinstance(v,dict):
   scalars={k:x for k,x in v.items() if not isinstance(x,(dict,list))}
   if scalars:
    p=out/(path+"-scalars.csv");pd.DataFrame([scalars]).to_csv(p,index=False,encoding="utf-8-sig");files.append(p.name)
   for k,x in v.items():
    if isinstance(x,(dict,list)):walk(x,path+"-"+str(k))
  elif isinstance(v,list) and v:
   if all(isinstance(x,dict) for x in v):df=pd.DataFrame([{k:cell_value(y) for k,y in x.items()} for x in v])
   elif all(isinstance(x,list) for x in v):df=pd.DataFrame(v).map(cell_value)
   else:df=pd.DataFrame({"value":[cell_value(x) for x in v]})
   p=out/(path+".csv");df.to_csv(p,index=False,encoding="utf-8-sig");files.append(p.name)
 walk(jsonable(tree),prefix)
 return files
def show_group(q,out):
 q=jsonable(q)
 display(Markdown(f"### {q['number']:02d} · {q['title']}\n\n{q['scope']}。原投影片頁：{', '.join(map(str,q['lecture_pdf_pages'])) or '補充推算'}。"))
 for side,label in [("inputs","輸入"),("outputs","結果")]:
  rows=[]
  for k,v in q[side].items():
   if isinstance(v,(list,dict)):
    if isinstance(v,list) and len(v)<=20 and all(not isinstance(x,dict) for x in v):
     rows.append({"項目":k,"值":cell_value(v)})
    else:
     rows.append({"項目":k,"值":f"{len(v)} 筆；完整內容見下方 CSV／JSON"})
   else:rows.append({"項目":k,"值":v})
  display(Markdown("**"+label+"**"));display(pd.DataFrame(rows))
 files=export_tables(q,Path(out)/"tables",f"{q['number']:02d}-{q['id']}")
 if files:
  display(Markdown("全部中間值："+ " · ".join(f"[{x}](../runs/{Path(out).name}/tables/{x})" for x in files)))
 return files
def matrix(ax,A,rows,cols,title,fmt=".2f",cmap="Blues",annotate=True,vmin=None,vmax=None):
 A=np.asarray(A,float);masked=np.ma.masked_invalid(A)
 im=ax.imshow(masked,aspect="auto",cmap=cmap,vmin=vmin,vmax=vmax)
 ax.set_yticks(range(A.shape[0]),rows);ax.set_xticks(range(A.shape[1]),cols)
 ax.set_title(title)
 if annotate:
  finite=A[np.isfinite(A)];lo=finite.min() if len(finite) else 0;hi=finite.max() if len(finite) else 1
  for i in range(A.shape[0]):
   for j in range(A.shape[1]):
    val=A[i,j]
    shown=0. if np.isfinite(val) and fmt.endswith("f") and abs(val)<.5*10**(-int(fmt[1:-1])) else val
    text=format(shown,fmt) if np.isfinite(shown) else "−∞"
    ax.text(j,i,text,ha="center",va="center",fontsize=8,
      color="white" if np.isfinite(val) and np.dot(im.cmap(im.norm(val))[:3],[.2126,.7152,.0722])<.5 else "#172438")
 return im
def draw_box(ax,b,color,label=None,linestyle="-",lw=2,pixel_centers=True):
 l,t,r,bot=np.asarray(b,float);offset=.5 if pixel_centers else 0.;ax.add_patch(Rectangle((l-offset,t-offset),r-l,bot-t,fill=False,
   edgecolor=color,lw=lw,linestyle=linestyle,label=label))
def save_figure(fig,out,name,title,manifest,groups):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);p=out/name
 fig.savefig(p,dpi=140,bbox_inches="tight",facecolor="white");plt.close(fig)
 with Image.open(p) as image:w,h=image.size
 manifest.append({"file":name,"title":title,"width":w,"height":h,"groups":groups})
def changed_localization(groups,parameters):
 g={x["id"]:x for x in groups}
 p=np.asarray(g["enumerate_pixel_scores"]["inputs"]["pixel_scores"])*float(parameters["pixel_scale"])
 p=p.copy();row,col=map(int,parameters["changed_pixel"]);p[row,col]+=float(parameters["pixel_delta"])
 domain=boxes(*p.shape);scores=rectangle_sums(integral_image(p),domain)
 gold=np.array(g["branch_bound_loss_augmented"]["inputs"]["gold"])
 augmented=scores+1-all_iou(domain,gold)
 q=g["full_box_qp"];o=q["outputs"]
 qp=solve_qp(np.array(o["A"]),np.array(o["b"]),np.array(o["owners"]),2,C=float(parameters["qp_C"]))
 return jsonable({"parameters":parameters,"pixels":p,"boxes":domain,"scores":scores,
   "augmented":augmented,"ordinary_search":branch_bound(p),"augmented_search":branch_bound(p,gold),"gold":gold,"qp":qp})
def changed_hidden(groups,parameters):
 g={x["id"]:x for x in groups};q=g["latent_completion_trace"]["inputs"]
 start=np.asarray(parameters["initial_w"],float)
 run=latent_qp(np.asarray(q["block_features"]),np.asarray(q["gold"]),np.asarray(q["losses"]),
               float(parameters["latent_C"]),start)
 q=g["distance_transform"]["inputs"];positions=np.asarray(q["positions"]);disp=positions[None,:]-positions[:,None]
 candidates=np.asarray(q["responses"])[None,:]-float(parameters["deformation_quadratic"])*disp**2-float(q["linear"])*disp
 q=g["phoneme_alignment"]["inputs"];sigma=float(parameters["phoneme_sigma"])
 scores=-.5*((np.asarray(q["frame_values"])[:,None]-np.asarray(q["state_means"])[None,:])/sigma)**2+np.asarray(q["state_bias"])[None,:]
 alignment=forced_alignment(scores)
 q=g["unlabeled_hmm_em"]["inputs"];pi=np.asarray(q["pi"]);A=np.asarray(q["A"]);B=np.asarray(q["B"]);trace=[]
 for i in range(int(parameters["hmm_rounds"])):
  e=hmm_expectation(pi,A,B,q["sequences"]);update=hmm_m_step(e);pi,A,B=update["pi"],update["A"],update["B"]
  after=hmm_expectation(pi,A,B,q["sequences"])
  trace.append({"iteration":i,"before_log_likelihood":e["log_likelihood"],"after_log_likelihood":after["log_likelihood"],"pi":pi,"A":A,"B":B,"expectation":e})
 return jsonable({"parameters":parameters,"latent":run,"distance":{"displacements":disp,
   "candidate_scores":candidates,"messages":candidates.max(1),"argmax":candidates.argmax(1)},
   "phoneme_scores":scores,"alignment":alignment,"hmm":trace})
def load_training(lab,out,retrain,config):
 from hidden_training import run_training
 folder=Path(out)/"training" if retrain else Path(lab)/"training"
 summary=run_training(folder,config) if retrain else read_json(folder/"summary.json")
 return folder,summary
def training_tables(folder,summary,out):
 rows=[];traces=[];predictions=[]
 for m in summary["models"]:
  for stage,v in m["stages"].items():
   for split,metrics in v["metrics"].items():
    rows.append({"model":m["id"],"mode":m["mode"],"C":m["C"],"latent_seed":m["latent_seed"],
      "stage":stage,"split":split,**metrics})
  trace=read_json(Path(folder)/m["path"])
  for z in trace["trace"]:
   traces.append({"model":m["id"],"step":z["step"],"outer":z["outer"],"inner":z["inner"],
    "constraints":z["constraint_count"],"primal":z["primal"],"dual":z["dual"],"gap":z["duality_gap"],
    "max_violation":z["max_violation"],"SLSQP_success":z.get("SLSQP_success"),
    "final_KKT_accepted":z.get("final_KKT_accepted"),"train_mean_iou":z["train"]["mean_iou"],"valid_mean_iou":z["valid"]["mean_iou"]})
  stage=Path(folder)/Path(m["path"]).parent/m["stages"]["best"]["file"]
  with np.load(stage) as z:
   for split in summary["data_files"]:
    with np.load(Path(folder)/summary["data_files"][split]) as d:
     for i,(idx,head,overlap) in enumerate(zip(z[split+"_box_indices"],z[split+"_heads"],z[split+"_iou"])):
      predictions.append({"model":m["id"],"split":split,"example":i,"gold":cell_value(d["gold_boxes"][i]),
       "prediction":cell_value(d["boxes"][idx]),"head":int(head),"iou":float(overlap)})
 tables={"metrics":pd.DataFrame(rows),"steps":pd.DataFrame(traces),"predictions":pd.DataFrame(predictions)}
 for name,df in tables.items():df.to_csv(Path(out)/("training-"+name+".csv"),index=False,encoding="utf-8-sig")
 return tables
