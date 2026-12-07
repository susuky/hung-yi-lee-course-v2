"""Plots built from the current NLP2015 numerical results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.family":"Microsoft JhengHei","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"figure.dpi":110,"savefig.dpi":140})
BLUE="#2365A9";ORANGE="#D97520";GREEN="#21866B";RED="#AD3D46";INK="#203047"
def a(x): return np.asarray(x,dtype=float)
def matrix(ax,x,rows=None,cols=None,title="",signed=False,fmt=".3f",limit=None):
 x=a(x)
 bound=limit if limit is not None else float(np.max(np.abs(x)))
 im=ax.imshow(x,aspect="auto",cmap="RdBu_r" if signed else "Blues",vmin=-bound if signed else 0,vmax=bound if bound else 1)
 ax.set_title(title,pad=10)
 ax.set_xticks(range(x.shape[1]),cols if cols is not None else range(x.shape[1]))
 ax.set_yticks(range(x.shape[0]),rows if rows is not None else range(x.shape[0]))
 for (i,j),v in np.ndenumerate(x):
  dark=(abs(v)>bound*.65) if signed else (v>bound*.6)
  ax.text(j,i,format(float(v),fmt),ha="center",va="center",color="white" if dark else INK,fontsize=8)
 return im

def lookup_windows(r):
 rows=r["windows"];tokens=r["tokens"]
 fig,ax=plt.subplots(2,2,figsize=(12,7.3),layout="constrained")
 matrix(ax[0,0],r["parameters"]["E"],tokens,["E[0]","E[1]"],"One shared input table E",True)
 z=[q["z"] for q in rows]
 names=[" + ".join(tokens[i] for i in q["context"]) for q in rows]
 matrix(ax[0,1],z,names,["z[0]","z[1]"],"Each window adds two selected rows",True)
 ps=a([q["p"] for q in rows])
 matrix(ax[1,0],ps,names,tokens,"Five candidate probabilities")
 for i,q in enumerate(rows):
  ax[1,0].add_patch(Rectangle((q["target"]-.5,i-.5),1,1,fill=False,edgecolor=ORANGE,lw=3))
 before=np.array([q["ce"] for q in rows]);idx=np.arange(len(rows))
 ax[1,1].bar(idx,before,color=BLUE)
 ax[1,1].set_xticks(idx,[str(i) for i in idx]);ax[1,1].set_xlabel("window");ax[1,1].set_ylabel("cross entropy")
 ax[1,1].set_title("Each window contributes to the mean loss")
 for i,v in enumerate(before):ax[1,1].text(i,v+.02,f"{v:.6f}",ha="center",fontsize=9)
 ax[1,1].set_ylim(0,float(before.max())*1.18)
 fig.suptitle(f"Shared lookup: mean CE {r['mean_ce']:.6f} → {r['updated_mean_ce']:.6f}   (η={r['eta']:g})",fontsize=14)
 return fig

def lookup_gradients(r):
 fig,ax=plt.subplots(1,3,figsize=(11.7,4.7),layout="constrained")
 matrix(ax[0],r["gradients"]["E"],r["tokens"],["0","1"],"Input-table gradient",True,fmt=".5f")
 matrix(ax[1],r["gradients"]["U"],r["tokens"],["0","1"],"Output-table gradient",True,fmt=".5f")
 matrix(ax[2],a(r["gradients"]["b"])[:,None],r["tokens"],["b"],"Output-bias gradient",True,fmt=".5f")
 fig.suptitle("One update after adding all three window contributions",fontsize=13)
 return fig

def trigram_counts(r):
 fig,ax=plt.subplots(2,1,figsize=(12,6.5),layout="constrained")
 words=list(r["plain"])
 for axes,key,title in zip(ax,["plain","boundary"],["Letter trigrams inside each word","Add # at both word boundaries"]):
  grams=sorted(set(g for w in words for g in r[key][w]))
  vals=[[r[key][w].get(g,0) for g in grams] for w in words]
  matrix(axes,vals,words,grams,title,fmt=".0f")
 fig.suptitle("Character overlap as explicit counts",fontsize=14)
 return fig

def word_classes(r):
 fig,ax=plt.subplots(1,2,figsize=(11.5,4.5),layout="constrained")
 pc=a(r["class_probabilities"]);pw=a(r["word_probabilities"])
 ax[0].bar(r["classes"],pc,color=[BLUE,GREEN]);ax[0].set_ylim(0,1);ax[0].set_ylabel("P(class | context)");ax[0].set_title("Choose a class")
 for i,v in enumerate(pc):ax[0].text(i,v+.025,f"{v:.3f}",ha="center")
 colors=[BLUE if c==0 else GREEN for c in r["class_of_word"]]
 ax[1].bar(r["words"],pw,color=colors);ax[1].set_ylim(0,1);ax[1].set_ylabel("P(word | context)");ax[1].set_title("Class probability × probability within class")
 for i,v in enumerate(pw):ax[1].text(i,v+.025,f"{v:.3f}",ha="center")
 fig.suptitle(f"The leaf probabilities sum to {float(pw.sum()):.6f}",fontsize=14)
 return fig

def bow_rankings(r):
 fig,ax=plt.subplots(2,2,figsize=(12,7.4),layout="constrained")
 names=[f"D{i}" for i in range(len(r["documents"]))]
 matrix(ax[0,0],r["counts"],names,r["vocabulary"],"Raw term counts",fmt=".0f")
 matrix(ax[0,1],r["weighted_documents"],names,r["vocabulary"],"Counts × ln(N / df)")
 x=np.arange(len(names));w=.34
 for axes,values,title in [(ax[1,0],r["raw_cosine"],"Raw-count cosine"),(ax[1,1],r["idf_cosine"],"IDF-weighted cosine")]:
  vals=a(values);axes.bar(x,vals,color=BLUE);axes.set_xticks(x,names);axes.set_ylim(0,1);axes.set_title(title);axes.set_ylabel("cosine to query")
  for i,v in enumerate(vals):axes.text(i,v+.025,f"{v:.6f}",ha="center",fontsize=9)
 query=" + ".join(w for w,n in zip(r["vocabulary"],r["query"]) if n)
 fig.suptitle("Query: "+query+" — same documents, two weighting choices",fontsize=14)
 return fig

def dssm_shared(r):
 s=r["before"];h=a(s["embeddings"]);n=len(r["documents"])
 fig=plt.figure(figsize=(12.8,8),layout="constrained");gs=fig.add_gridspec(2,3,height_ratios=[1,1.15])
 axes=[fig.add_subplot(gs[0,i]) for i in range(3)];bottom=fig.add_subplot(gs[1,:])
 names=["Q"]+[f"D{i}" for i in range(n)]
 for i,(name,v) in enumerate(zip(names,h)):
  color=RED if i==0 else GREEN if i-1==r["target_index"] else BLUE
  axes[0].annotate("",xy=v,xytext=(0,0),arrowprops={"arrowstyle":"->","color":color,"lw":2})
  axes[0].scatter(*v,color=color,s=40)
  axes[0].annotate(name,v,xytext=(6,-16 if i==2 else 6),textcoords="offset points",color=color)
 axes[0].axhline(0,color="#CAD1D8",lw=.7);axes[0].axvline(0,color="#CAD1D8",lw=.7)
 axes[0].set_xlim(min(0,h[:,0].min())-.15,max(0,h[:,0].max())+.2)
 axes[0].set_ylim(min(0,h[:,1].min())-.15,max(0,h[:,1].max())+.2)
 axes[0].set_aspect("equal",adjustable="box");axes[0].set_title("Shared tanh encoder outputs")
 colors=[GREEN if i==r["target_index"] else BLUE for i in range(n)]
 for ax,key,title in [(axes[1],"cosines","Cosine to the query"),(axes[2],"rank_probabilities",f"Softmax probabilities (γ={r['gamma']:g})")]:
  vals=a(s[key]);ax.bar(range(n),vals,color=colors);ax.set_xticks(range(n),names[1:]);ax.set_title(title)
  ax.set_ylim(-1.05 if key=="cosines" else 0,1.16)
  for i,v in enumerate(vals):ax.text(i,v+.03 if v>=0 else v-.09,f"{v:.5f}",ha="center",fontsize=9)
 branches=s["branch_gradients"]
 g=np.array([np.r_[a(b["W"]).ravel(),a(b["b"])] for b in branches])
 total=np.r_[a(r["gradients"]["W"]).ravel(),a(r["gradients"]["b"])]
 shape=a(r["parameters"]["W"]).shape
 cols=[f"W{i}{j}" for i in range(shape[0]) for j in range(shape[1])]+[f"b{i}" for i in range(len(r["parameters"]["b"]))]
 matrix(bottom,np.vstack([g,total]),names+["sum"],cols,"Each use contributes to the same parameter array",True,fmt=".4f")
 fig.suptitle(f"Clicked document D{r['target_index']}: CE {r['loss']:.6f} → {r['updated_loss']:.6f}",fontsize=14)
 return fig

def clsm_windows(r):
 s=r["state"];h=a(s["conv_tanh"]);n,d=h.shape
 fig,ax=plt.subplots(2,3,figsize=(14.1,7.5),layout="constrained")
 din=a(r["input"]).shape[1];cols=[f"{off}:{j}" for off in ["left","center","right"] for j in range(din)]
 matrix(ax[0,0],s["windows"],[f"t={i}" for i in range(n)],cols,"Three-position windows; zero padding",True)
 ax[0,0].tick_params(axis="x",labelrotation=35)
 matrix(ax[0,1],h,[f"t={i}" for i in range(n)],range(d),"tanh features; one winner per column",True)
 for j,t in enumerate(s["winning_positions"]):
  ax[0,1].add_patch(Rectangle((j-.5,t-.5),1,1,fill=False,edgecolor=ORANGE,lw=3))
 matrix(ax[0,2],a(s["pool_gradient"])[None,:],["dL/dv"],range(d),"Gradient at the pooled vector",True,fmt=".5f")
 matrix(ax[1,0],s["post_max_gradient"],[f"t={i}" for i in range(n)],range(d),"Route each gradient to its winning position",True,fmt=".5f")
 matrix(ax[1,1],s["conv_preactivation_gradient"],[f"t={i}" for i in range(n)],range(d),"Then multiply by 1 - tanh²",True,fmt=".5f")
 vals=[a(s["pool"]),a(s["semantic_vector"]),a(r["target"])]
 for j,(v,label,c) in enumerate(zip(vals,["pooled v","output y","target"],[BLUE,ORANGE,GREEN])):
  ax[1,2].bar(np.arange(len(v))+(j-1)*.25,v,width=.25,label=label,color=c)
 ax[1,2].set_xticks(range(len(vals[0])));ax[1,2].axhline(0,color="#88939E",lw=.7)
 ax[1,2].set_title("Pooled features and semantic output");ax[1,2].legend(fontsize=8)
 fig.suptitle(f"Encoder toy: half squared error {r['loss']:.6f} → {r['updated_loss']:.6f}   (η={r['eta']:g})",fontsize=14)
 return fig

def recursive_tensor(r):
 s=r["state"];h=a(s["representations"]);p=a(s["probabilities"]);labels=np.asarray(s["labels"],int)
 fig=plt.figure(figsize=(13,8),layout="constrained");gs=fig.add_gridspec(2,2,width_ratios=[1.2,1])
 tree=fig.add_subplot(gs[:,0]);bars=fig.add_subplot(gs[0,1]);sub=gs[1,1].subgridspec(1,2)
 ga=fig.add_subplot(sub[0,0]);gr=fig.add_subplot(sub[0,1])
 pos={0:(.18,.12),1:(.5,.12),2:(.82,.12),3:(.66,.50),4:(.40,.86)}
 for parent,kids in r["children"].items():
  parent=int(parent)
  for child in kids:
   x,y=pos[child];u,v=pos[parent]
   tree.annotate("",xy=(u,v-.07),xytext=(x,y+.07),arrowprops={"arrowstyle":"->","color":"#8B98A7","lw":1.6})
 for i,(x,y) in pos.items():
  name=r["node_names"][i]
  text=f"{i}: {name}\nh=[{h[i,0]:.3f}, {h[i,1]:.3f}]\ntarget={labels[i]}, p(target)={p[i,labels[i]]:.3f}"
  tree.text(x,y,text,ha="center",va="center",fontsize=8.8,bbox={"boxstyle":"round,pad=.5","fc":"#F0F5FA" if i<3 else "#E1EFE9","ec":"#A9BAC8"})
 tree.set(xlim=(-.03,1.03),ylim=(-.05,1));tree.axis("off");tree.set_title("Shared composition at branches; shared classifier at all nodes",pad=10)
 losses=a(s["node_losses"]);x=np.arange(len(losses))
 bars.bar(x,losses,color=BLUE,label="all-node loss")
 root=np.zeros_like(losses);root[-1]=losses[-1]
 bars.bar(x,root,width=.35,color=ORANGE,label="root-only loss")
 bars.set_xticks(x,[str(i) for i in x]);bars.set_xlabel("node ID");bars.set_ylabel("cross entropy");bars.legend(fontsize=8)
 bars.set_title("Which nodes supply a training target?")
 bound=max(float(np.max(np.abs(a(r["gradients"]["E"])))),float(np.max(np.abs(a(r["root_only"]["gradients"]["E"])))))
 matrix(ga,r["gradients"]["E"],r["words"],["0","1"],"Leaf gradients: all nodes",True,fmt=".4f",limit=bound)
 matrix(gr,r["root_only"]["gradients"]["E"],r["words"],["0","1"],"Leaf gradients: root only",True,fmt=".4f",limit=bound)
 fig.suptitle(f"Tensor tree: summed CE {r['loss']:.6f} → {r['updated_loss']:.6f}   (η={r['eta']:g})",fontsize=14)
 return fig

def paragraph_training(r):
 history=r["history"];t=np.array([v["step"] for v in history]);loss=np.array([v["loss"] for v in history]);prob=a([v["p_correct"] for v in history]);distance=np.array([v["document_distance"] for v in history])
 fig,ax=plt.subplots(2,2,figsize=(12,7.6),layout="constrained")
 ax[0,0].semilogy(t,loss,color=BLUE);ax[0,0].set(title="Mean cross entropy on the two observed targets",xlabel="gradient update",ylabel="mean CE (log scale)")
 ax[0,0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value,_: f"{value:g}"))
 ax[0,0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
 for j,col in enumerate([BLUE,ORANGE]):ax[0,1].plot(t,prob[:,j],label=f"document {j}",color=col)
 ax[0,1].set(title="Probability assigned to each observed target",xlabel="gradient update",ylabel="p(correct target)",ylim=(0,1.04));ax[0,1].legend()
 ax[1,0].plot(t,distance,color=GREEN);ax[1,0].set(title="The two document vectors separate",xlabel="gradient update",ylabel="Euclidean distance")
 steps=sorted(map(int,r["snapshots"]));path=np.array([r["snapshots"][str(k)]["parameters"]["D"] if str(k) in r["snapshots"] else r["snapshots"][k]["parameters"]["D"] for k in steps])
 for j,color in enumerate([BLUE,ORANGE]):
  xy=path[:,j,:];ax[1,1].plot(xy[:,0],xy[:,1],"-o",color=color,label=f"document {j}")
  ax[1,1].annotate(f"D{j}: step {steps[0]}",xy[0],xytext=(9,-23) if j==0 else (-66,15),textcoords="offset points",fontsize=8)
  ax[1,1].annotate(f"D{j}: step {steps[-1]}",xy[-1],xytext=(7,6 if j==0 else -17),textcoords="offset points",fontsize=8)
 ax[1,1].margins(.25);ax[1,1].set(title="Saved checkpoints in the learned document plane",xlabel="D[0]",ylabel="D[1]");ax[1,1].legend(fontsize=8,loc="upper left")
 fig.suptitle(f"Two documents, one shared word context: {r['steps']} updates, η={r['eta']:g}",fontsize=14)
 return fig

def paragraph_inference(r):
 fig,ax=plt.subplots(2,2,figsize=(12,7.7),layout="constrained");trained=a(r["final_parameters"]["D"])
 for j,rec in enumerate(r["new_document_inference"]):
  rows=rec["rows"];t=np.array([v["step"] for v in rows]);xy=a([v["document"] for v in rows]);loss=a([v["loss"] for v in rows]);probs=a([v["probabilities"] for v in rows]);target=rec["observed_target"];label=f"observe {r['tokens'][target]}";color=[BLUE,ORANGE][j]
  ax[0,0].plot(t,loss,color=color,label=label)
  ax[0,1].plot(t,probs[:,target],color=color,label=label)
  ax[1,0].plot(xy[:,0],xy[:,1],color=color,label=label)
  ax[1,0].scatter(*xy[-1],s=65,color=color)
  ax[1,0].annotate(f"new {j}",xy[-1],xytext=(6,5 if j==0 else -16),textcoords="offset points")
  dist=np.linalg.norm(trained-xy[-1],axis=1)
  ax[1,1].bar(np.arange(len(trained))+(j-.5)*.32,dist,width=.32,color=color,label=f"new {j}")
 ax[0,0].set(title="Optimize only the new document vector",xlabel="inference update",ylabel="cross entropy");ax[0,0].legend(fontsize=9)
 ax[0,1].set(title="Probability of the observed word",xlabel="inference update",ylabel="p(observed word)",ylim=(0,1.04));ax[0,1].legend(fontsize=9)
 ax[1,0].scatter(trained[:,0],trained[:,1],marker="x",s=110,color=GREEN,lw=2,label="learned document vectors")
 for j,v in enumerate(trained):ax[1,0].annotate(f"D{j}",v,xytext=(6,5 if j==0 else -16),textcoords="offset points")
 ax[1,0].scatter(0,0,s=30,color=INK);ax[1,0].margins(.2);ax[1,0].set(title="Both new vectors start at (0, 0)",xlabel="document coordinate 0",ylabel="document coordinate 1");ax[1,0].legend(fontsize=8)
 ax[1,1].set_xticks(range(len(trained)),[f"D{i}" for i in range(len(trained))]);ax[1,1].set_title("Final distance to the learned documents");ax[1,1].set_ylabel("Euclidean distance");ax[1,1].legend()
 fig.suptitle(f"Keep E, U and b fixed; update new d for {r['inference_steps']} steps (η={r['inference_eta']:g})",fontsize=14)
 return fig

FIGURES=[
 ("lookup_trio",lookup_windows,"01-lookup-windows.png"),
 ("trigrams",trigram_counts,"02-trigram-counts.png"),
 ("word_classes",word_classes,"03-word-classes.png"),
 ("bow_cosine",bow_rankings,"04-bow-rankings.png"),
 ("dssm_shared",dssm_shared,"05-dssm-shared.png"),
 ("clsm_windows",clsm_windows,"06-clsm-windows.png"),
 ("recursive_tensor",recursive_tensor,"07-recursive-tensor.png"),
 ("paragraph_training",paragraph_training,"08-paragraph-training.png"),
 ("paragraph_training",paragraph_inference,"09-paragraph-inference.png"),
 ("lookup_trio",lookup_gradients,"10-lookup-gradients.png")
]
def render_all(groups,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);written=[]
 for key,fn,name in FIGURES:
  if key in groups:
   fig=fn(groups[key]);fig.savefig(out/name,bbox_inches="tight",facecolor="white");plt.close(fig);written.append(name)
 return written
if __name__=="__main__":
 base=Path(__file__).resolve().parent
 groups=json.loads((base/"results.json").read_text(encoding="utf-8"))["groups"]
 print(json.dumps({"figures":render_all(groups,base)},ensure_ascii=False))
