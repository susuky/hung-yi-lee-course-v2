"""Display and export the values calculated in the current Notebook run."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from segmental_examples import plain

plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":10,
 "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130})
COLORS=["#2563eb","#e76f51","#159588","#9b5de5"]
NAMES={"crf3":"CRF / 3 features","crf4":"CRF / 4 features","perceptron3":"Perceptron / 3 features"}
def path_text(path,text=None):
 return " / ".join(((text[b-1:e] if text else f"{b}:{e}")+" "+y) for b,e,y in path)
def dataframe(rows):
 return pd.json_normalize(rows) if isinstance(rows,list) else pd.DataFrame(rows)
def csv_value(v):
 return json.dumps(plain(v),ensure_ascii=False) if isinstance(v,(dict,list,tuple,np.ndarray)) else v
def export_tables(tree,out,prefix):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);files=[]
 def walk(value,path):
  if isinstance(value,dict):
   scalar={k:v for k,v in value.items() if not isinstance(v,(dict,list))}
   if scalar:
    p=out/(path+"-scalars.csv");pd.DataFrame([scalar]).to_csv(p,index=False,encoding="utf-8-sig");files.append(p.name)
   for k,v in value.items():
    if isinstance(v,(dict,list)):walk(v,path+"-"+k)
  elif isinstance(value,list) and value:
   if isinstance(value[0],dict):df=pd.DataFrame([{k:csv_value(v) for k,v in r.items()} for r in value])
   elif isinstance(value[0],list):df=pd.DataFrame(value).map(csv_value)
   else:df=pd.DataFrame({"value":value})
   p=out/(path+".csv");df.to_csv(p,index=False,encoding="utf-8-sig");files.append(p.name)
 walk(plain(tree),prefix)
 return files

def make_figures(R,T,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=[]
 def save(fig,name,title):
  fig.savefig(out/name,dpi=140,bbox_inches="tight",facecolor="white")
  plt.close(fig);w,h=Image.open(out/name).size
  manifest.append({"file":name,"title":title,"width":w,"height":h})
 def matrix(ax,A,rows,cols,title,vmin=None,vmax=None,cmap="Blues",fmt=".3f"):
  A=np.asarray(A,float);im=ax.imshow(A,aspect="auto",cmap=cmap,vmin=vmin,vmax=vmax)
  ax.set_xticks(range(A.shape[1]),cols);ax.set_yticks(range(A.shape[0]),rows);ax.set_title(title)
  lo=A.min() if vmin is None else vmin;hi=A.max() if vmax is None else vmax
  for i in range(A.shape[0]):
   for j in range(A.shape[1]):
    t=0. if abs(A[i,j])<.5*10**(-int(fmt[1:-1])) else A[i,j]
    ax.text(j,i,format(t,fmt),ha="center",va="center",color="white" if (A[i,j]-lo)/(hi-lo+1e-15)>.6 else "#172438",fontsize=9)
  return im
 # 1. Original paths and branch scores.
 f,a=plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
 F=np.array([q["features"] for q in R["course_features"]]);bottom=np.zeros(2)
 for j in range(3):a[0].bar(["課堂正確切法","課堂競爭切法"],F[:,j],bottom=bottom,color=COLORS[j],label=f"E{j+1}");bottom+=F[:,j]
 a[0].set_ylabel("Event count");a[0].set_title("同一句的事件計數");a[0].legend(ncol=3,loc="upper right")
 B=R["branch_scores"];a[1].barh(["李宏毅[O]／先生[O]","李宏毅[O]／先生[X]","李宏毅[O]／先[O]／生[O]"],[q["score"] for q in B],color=COLORS[:3])
 a[1].set_xlabel("Score");a[1].set_title("同一組權重下的三個分支")
 save(f,"01-features-and-branches.png","事件計數與分支分數")
 # 2. Exponential paths.
 f,a=plt.subplots(figsize=(8,4),layout="constrained");P=R["path_counts"];xs=[z["length"] for z in P]
 for key,label,c in [("segmentations","只切段",COLORS[0]),("labeled_paths","切段並標 O/X",COLORS[1])]:
  yy=[z[key] for z in P];a.plot(xs,yy,"o-",label=label,color=c)
  for x,y in zip(xs,yy):a.annotate(str(y),(x,y),xytext=(0,6 if key=="labeled_paths" else -14),textcoords="offset points",ha="center",fontsize=8)
 a.set_yscale("log");a.set_xticks(xs);a.set_xlabel("Characters");a.set_ylabel("Number of paths (log scale)");a.set_title(f"每段最多 {R['config']['max_length']} 字");a.legend()
 save(f,"02-path-counts.png","切法數與標記路徑數")
 # 3. Viterbi scores.
 x=R["config"]["text"];n=len(x);A=np.array([[next(z["score"] for z in R["viterbi"]["states"] if z["end"]==t and z["label"]==l) for l in ("O","X")] for t in range(1,n+1)]).T
 f,a=plt.subplots(figsize=(max(7,n),3.3),layout="constrained");im=matrix(a,A,["結尾 O","結尾 X"],[f"{i+1}\n{ch}" for i,ch in enumerate(x)],"每個前綴的最佳分數",fmt=".2f")
 f.colorbar(im,ax=a,label="Best prefix score",shrink=.8);f.suptitle("終點路徑："+path_text(R["viterbi"]["path"],x),fontsize=11)
 save(f,"03-viterbi-states.png","Viterbi 前綴狀態")
 # 4. Necessary memory.
 q=R["length_history"];f,a=plt.subplots(figsize=(9,4.3),layout="constrained")
 values=[q["insufficient_state"]["score"],q["augmented_state"]["score"],q["enumerated_max"]]
 a.barh(["只保留 (t,標籤)","保留 (t,標籤,長度)","完整枚舉"],values,color=[COLORS[1],COLORS[0],COLORS[2]])
 for i,v in enumerate(values):a.text(v,i,f"  {v:g}",va="center")
 a.set_xlim(min(0,min(values)),max(values)+max(1,.12*abs(max(values))));a.set_xlabel("Score")
 a.set_title("稱謂事件額外要求：前段 O 的長度為 3")
 f.text(.02,-.05,"兩種狀態的結果會隨 length_weights 改變；完整路徑與轉移表另存 CSV。",fontsize=10)
 save(f,"04-required-history.png","前段長度與狀態選擇")
 # 5. Candidate probabilities and position marginals.
 C=sorted(R["enumeration"]["candidates"],key=lambda z:z["probability"],reverse=True)[:8]
 f,a=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
 a[0].barh(range(len(C)),[z["probability"] for z in C],color=COLORS[0]);a[0].set_yticks(range(len(C)),[path_text(z["path"]) for z in C],fontsize=8);a[0].invert_yaxis();a[0].set_xlabel("Path probability");a[0].set_title("機率最高的八條完整路徑")
 M=np.array(R["forward_backward"]["position_label_marginals"])
 a[1].bar(range(n),M[:,0],label="O",color=COLORS[0]);a[1].bar(range(n),M[:,1],bottom=M[:,0],label="X",color=COLORS[1])
 a[1].set_xticks(range(n),list(x));a[1].set_ylim(0,1);a[1].legend();a[1].set_title("把所有路徑加總後的逐字機率")
 save(f,"05-path-and-character-probability.png","完整路徑與逐字邊際機率")
 # 6. Alpha beta.
 q=R["forward_backward"];f,a=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
 alpha=np.array(q["log_alpha"]).T;beta=np.array(q["log_beta"]).T
 lo=min(float(alpha.min()),float(beta.min()));hi=max(float(alpha.max()),float(beta.max()))
 im=matrix(a[0],alpha,["O","X"],range(1,n+1),"log α：前綴加總",vmin=lo,vmax=hi)
 matrix(a[1],beta,["O","X"],range(1,n+1),"log β：已知目前標籤的後綴加總",vmin=lo,vmax=hi)
 f.colorbar(im,ax=a,label="Log path-weight sum",shrink=.8)
 f.suptitle(f"log Z = {q['logZ']:.9f}；期望片段數 = {q['expected_segment_count']:.6f}",fontsize=11)
 save(f,"06-forward-backward.png","前後向計算的全部狀態")
 # 7. Regularized gradient.
 q=R["crf_update"];f,a=plt.subplots(1,3,figsize=(11,3.6),layout="constrained");ii=np.arange(3)
 a[0].bar(ii-.16,q["before"]["gold_features"],.32,label="gold",color=COLORS[1]);a[0].bar(ii+.16,q["before"]["expected_features"],.32,label="期望",color=COLORS[0]);a[0].set_xticks(ii,["E1","E2","E3"]);a[0].legend();a[0].set_title("正確值與模型期望")
 a[1].bar(ii,q["before"]["gradient"],color=COLORS[:3]);a[1].axhline(0,c="gray",lw=.8);a[1].set_xticks(ii,["w1","w2","w3"]);a[1].set_title(f"梯度（λ={q['l2']:g}）")
 a[2].bar(["更新前","更新後"],[q["before"]["loss"],q["after"]["loss"]],color=COLORS[:2]);a[2].set_title(f"正則化 loss；η={q['eta']:g}")
 save(f,"07-crf-update.png","期望特徵與 CRF 一步更新")
 # 8. Perceptron and hinge.
 p=R["perceptron"];q=R["loss_augmented"];f,a=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
 W=np.array([[0,0,0]]+[z["weights_after"] for z in p["trace"]])
 for j in range(3):a[0].plot(range(len(W)),W[:,j],"o-",ms=3,label=f"w{j+1}",color=COLORS[j])
 a[0].set_xlabel("Sentence presentations");a[0].set_ylabel("Weight");a[0].legend();a[0].set_title("兩句例子的 perceptron")
 a[1].bar(["更新前","更新後"],[q["hinge"],q["hinge_after"]],color=COLORS[:2]);a[1].set_ylabel("Structured hinge")
 a[1].set_title("Loss-augmented 推論的一步更新")
 save(f,"08-perceptron-and-hinge.png","Perceptron 與 hinge 更新")
 # 9. Speech.
 q=R["speech_example"];f,a=plt.subplots(2,1,figsize=(10,5),layout="constrained",height_ratios=[1.4,1])
 im=matrix(a[0],np.array(q["emissions"]).T,q["labels"],range(1,9),"八個影格對三種音素的分數",fmt=".1f")
 labs=q["labels"];frame=[labs.index(v) for v in q["framewise_labels"]];seg=np.empty(8)
 for b,e,y in q["segmental_path"]:seg[b-1:e]=labs.index(y)
 A=np.array([frame,seg]);a[1].imshow(A,aspect="auto",vmin=0,vmax=2,cmap=matplotlib.colors.ListedColormap(COLORS[:3]));a[1].set_yticks([0,1],["逐影格","加長度分數"]);a[1].set_xticks(range(8),range(1,9))
 for i in range(2):
  for j in range(8):a[1].text(j,i,labs[int(A[i,j])],ha="center",va="center",color="white")
 a[1].set_xlabel("Frame");a[1].set_title("比較逐影格與加入段長分數的最佳邊界")
 save(f,"09-speech-boundaries.png","音素片段與長度偏好")
 # 10. Paper features.
 q=R["paper_features"];f,a=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
 a[0].bar(q["lengths"],q["length_probabilities"],color=COLORS[0]);a[0].set_xticks(q["lengths"]);a[0].set_xlabel("Segment length");a[0].set_ylabel("Normalized probability");a[0].set_title(f"平均長度 {q['mean_length']:.6f}")
 a[1].bar(q["dictionary"],q["jaccard"],color=COLORS[:3]);a[1].set_ylim(0,1.1);a[1].set_title(f"「{q['query']}」的字集合 Jaccard")
 save(f,"10-segment-features.png","長度與詞典相似度")
 # 11. Real training.
 f,a=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
 for key,c in [("crf3",COLORS[0]),("crf4",COLORS[1])]:
  q=T[key];xs=[z["step"] for z in q["checkpoints"]]
  a[0].plot(xs,[z["train"]["mean_nll"] for z in q["checkpoints"]],label=NAMES[key],color=c)
  a[1].plot(xs,[z["validation"]["mean_nll"] for z in q["checkpoints"]],label=NAMES[key],color=c)
  a[2].plot(xs,[z["validation"]["exact_accuracy"] for z in q["checkpoints"]],"o-",ms=3,label=NAMES[key],color=c)
 for ax,title in zip(a,["Training mean NLL","Validation mean NLL","Validation exact accuracy"]):
  ax.set_xlabel("Gradient updates");ax.set_title(title);ax.grid(alpha=.15)
 a[0].legend(fontsize=8);a[2].set_ylim(-.04,1.04)
 save(f,"11-corpus-learning-curves.png","22 句實驗的訓練曲線")
 # 12. Full output metrics and perceptron cycle.
 f,a=plt.subplots(1,2,figsize=(11,4),layout="constrained")
 keys=["crf3","crf4","perceptron3"];vals=[T[k].get("selected_validation",T[k].get("validation")) for k in keys]
 for j,(field,label) in enumerate([("exact_accuracy","整句"),("character_accuracy","逐字"),("name_f1","人名 F1")]):
  a[0].bar(np.arange(3)+(j-1)*.24,[v[field] for v in vals],.24,label=label,color=COLORS[j])
 a[0].set_xticks(range(3),["CRF 3","CRF 4","Perceptron 3"]);a[0].set_ylim(0,1.18);a[0].legend(ncol=3,fontsize=8);a[0].set_title("驗證集的三種評分")
 q=T["perceptron3"];ep=q["epochs"];a[1].plot([z["epoch"] for z in ep],[z["mistakes"] for z in ep],"o-",color=COLORS[1])
 a[1].set_xlabel("Epoch");a[1].set_ylabel("Mistakes");a[1].set_title("三特徵 perceptron：每輪錯誤預測次數")
 save(f,"12-corpus-comparison.png","驗證結果與錯誤預測次數")
 (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 return manifest
