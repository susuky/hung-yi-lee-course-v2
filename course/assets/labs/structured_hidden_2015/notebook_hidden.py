"""Figures for latent structure, parts, alignment, and EM."""
import textwrap
import numpy as np
from notebook_tools import *
def hidden_figures(groups,changed,out):
 groups=jsonable(groups);changed=jsonable(changed)
 g={q["id"]:q for q in groups};manifest=[]
 def save(f,name,title,ids):save_figure(f,out,name,title,manifest,ids)
 q=g["independent_head_counterexample"];r=g["head_affine_rescaling"];f,a=plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
 matrix(a[0],q["inputs"]["test_head_scores"],["head 0","head 1"],["gold","box 1","box 2"],"Original head scores",vmin=-.00000002,vmax=1000000)
 matrix(a[1],r["outputs"]["transformed"],["head 0","head 1"],["gold","box 1","box 2"],"Affine transform per head",fmt=".2g",vmin=-.00000002,vmax=1000000)
 save(f,"17-head-calibration.png","每個 head 內的排序不變，跨 head 的勝者卻會換人",[21,22])
 q=g["joint_block_feature"];f,a=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
 matrix(a[0],np.array(q["outputs"]["block_features"]).reshape(4,6),
  ["box 0 / h0","box 0 / h1","box 1 / h0","box 1 / h1"],[f"φ{j+1}" for j in range(6)],"Block features")
 matrix(a[1],q["outputs"]["scores"],["box 0","box 1"],["head 0","head 1"],"Dot products with joint w")
 save(f,"18-block-features.png","把兩組權重接起來，特徵只打開對應的區塊",[23])
 q=g["joint_known_head_qp"];s=q["outputs"]["solution"];f,a=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
 matrix(a[0],np.array(q["outputs"]["scores"]).reshape(2,8),["example 0","example 1"],
  [f"b{b}/h{h}" for b in range(4) for h in range(2)],"Known-head joint QP scores",fmt=".2f")
 a[1].bar(range(6),s["w"],color=[COLORS[0]]*3+[COLORS[1]]*3);a[1].set_xticks(range(6));a[1].set_title(f"Joint weights; J={s['primal']:.6f}")
 save(f,"19-known-head-qp.png","正確類型已知時，其他框的兩種類型一起競爭",[24])
 q=g["latent_nonconvex_hinge"];x=q["inputs"]["w_grid"];o=q["outputs"];f,a=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
 a[0].plot(x,o["hinges"],"o-",color=COLORS[0]);a[0].set_ylabel("Hinge");a[0].set_title("max(0, 1 − |w|)")
 a[1].plot(x,o["objective"],"o-",color=COLORS[1]);a[1].set_ylabel("Objective");a[1].set_title(f"0.5w² + {q['inputs']['C']:g} × hinge")
 for ax in a:ax.set_xlabel("w");ax.axvline(0,c="gray",ls=":",lw=.8)
 save(f,"20-nonconvex-latent.png","把正確框的最佳類型藏起來後，目標函數的形狀",[25])
 q=g["latent_completion_trace"];tr=q["outputs"]["trace"];r=g["latent_initialization"];f,a=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
 js=[tr[0]["objective_before"]]+[z["objective_after"] for z in tr];a[0].plot(range(len(js)),js,"o-",color=COLORS[0]);a[0].set_xticks(range(len(js)));a[0].set_xlabel("Completed QP solves");a[0].set_ylabel("True latent objective");a[0].set_title("Complete gold heads, then fit weights")
 vals=r["outputs"]["objectives"];a[1].bar(["zero","start A","head-swapped A"],vals,color=COLORS[:3]);a[1].set_ylabel("Final objective");a[1].set_title("Three starts on the fixed toy data")
 for i,v in enumerate(vals):a[1].text(i,v,f"{v:.6f}",ha="center",va="bottom",fontsize=9)
 a[1].set_ylim(0,max(vals)*1.18)
 save(f,"21-latent-completion.png","補類型、重解 QP，以及三種起點的結果",[26,27,28])
 q=g["dpm_two_parts"];o=q["outputs"];f,a=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
 matrix(a[0],o["messages"],["part 1","part 2"],["root 0","root 1","root 2"],"Best part score after deformation")
 x=np.arange(3);bottom=np.array(q["inputs"]["root_scores"]);a[1].bar(x,bottom,label="root",color=COLORS[0])
 for j in range(2):
  y=np.array(o["messages"][j]);a[1].bar(x,y,bottom=bottom,label=f"part {j+1}",color=COLORS[j+1]);bottom+=y
 a[1].set_xticks(x);a[1].set_title(f"Best configuration: root {o['best']['root']}, parts {o['best']['parts']}");a[1].legend(fontsize=8)
 save(f,"22-two-part-dpm.png","兩個零件把最佳分數傳回 root",[29])
 q=g["distance_transform"];o=q["outputs"];f,a=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
 matrix(a[0],o["candidate_scores"],range(7),range(7),"Response − deformation cost",fmt=".1f");a[0].set_xlabel("Part position");a[0].set_ylabel("Anchor position")
 a[1].plot(range(7),o["message"],"o-",color=COLORS[0]);a[1].set_xticks(range(7));a[1].set_xlabel("Anchor position");a[1].set_ylabel("Best score");a[1].set_title("Message and maximizing part")
 for i,(v,j) in enumerate(zip(o["message"],o["argmax"])):a[1].annotate(f"part {j}",(i,v),xytext=(0,8),textcoords="offset points",ha="center",fontsize=8)
 a[1].margins(y=.25)
 save(f,"23-distance-transform.png","每個錨點都在七個零件位置中找最佳解",[30])
 q=g["four_part_tree"];o=q["outputs"];f,a=plt.subplots(1,2,figsize=(9,3.7),layout="constrained")
 matrix(a[0],o["messages_to_nose"],["part 0 → nose","part 1 → nose","part 3 → nose"],["nose 0","nose 1","nose 2"],"Min-sum messages")
 a[1].bar(range(3),o["root_energy"],color=COLORS[:3]);a[1].set_xticks(range(3));a[1].set_xlabel("Nose state");a[1].set_ylabel("Total energy");a[1].set_title(f"Best states {o['best']['states']}; energy {o['best']['energy']:.1f}")
 save(f,"24-four-part-tree.png","四個零件的樹如何把 81 組配置縮成訊息",[31])
 q=g["hierarchy_source_numbers"];o=q["outputs"];inp=q["inputs"];f,a=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
 vals=[o["HOG_dimensions"],o["shape_dimensions"]];a[0].barh(["HOG","shape"],vals,color=COLORS[:2]);a[0].set_xlabel("Dimensions");a[0].set_title(f"Total before bias: {o['total_before_extra_bias']:,}")
 for i,v in enumerate(vals):a[0].text(v,i,f"  {v:,}",va="center");a[0].set_xlim(0,max(vals)*1.2)
 xs=np.arange(inp["iterations"]);a[1].plot(xs,inp["start_negatives"]*np.asarray(o["growth_terms"]),"o-",label="incremental",color=COLORS[0]);a[1].axhline(inp["standard_negatives"],label="fixed pool",color=COLORS[1],ls="--");a[1].set_xlabel("Iteration");a[1].set_ylabel("Images searched");a[1].set_title(f"Equal-cost work ratio: {o['work_ratio']:.4f}");a[1].legend()
 save(f,"25-hierarchy-work.png","階層零件的維度，與逐輪增加負例的工作量",[32])
 q=g["phoneme_alignment"];o=q["outputs"];labels=q["inputs"]["lecture_phonemes"];f,a=plt.subplots(2,1,figsize=(11,5.7),layout="constrained",height_ratios=[2.2,1])
 im=matrix(a[0],np.array(o["frame_scores"]).T,labels,range(1,16),"Frame / phoneme scores",annotate=False);f.colorbar(im,ax=a[0],shrink=.8)
 path=np.asarray(o["dp"]["path"]);a[1].imshow(path[None,:],aspect="auto",cmap=matplotlib.colors.ListedColormap(COLORS[:5]),vmin=0,vmax=4)
 for i,k in enumerate(path):a[1].text(i,0,labels[k],ha="center",va="center",color="white")
 a[1].set_xticks(range(15),range(1,16));a[1].set_yticks([]);a[1].set_xlabel("Frame");a[1].set_title(f"Best contiguous alignment; score {o['dp']['score']:.6f}; durations {o['durations']}")
 save(f,"26-phoneme-alignment.png","十五幀、五個音素與最佳連續邊界",[33])
 q=g["sentiment_sentence_selection"];o=q["outputs"];f,a=plt.subplots(1,2,figsize=(10,4),layout="constrained")
 for ax,label in zip(a,["-1","1"]):
  z=o["per_label"][label];ax.bar(range(1,7),z["scores"],color=[COLORS[1] if i in z["selected"] else COLORS[0] for i in range(6)]);ax.axhline(0,c="gray",lw=.8);ax.set_xticks(range(1,7));ax.set_xlabel("Sentence");ax.set_ylabel("Contribution");ax.set_title(f"Label {label}: selected {[int(i)+1 for i in z['selected']]}\nscore {z['score']:.6f}")
 all_scores=[v for z in o["per_label"].values() for v in z["scores"]]
 for ax in a:ax.set_ylim(min(all_scores)-.1,max(all_scores)+.15)
 save(f,"27-sentiment-selection.png","不同情緒標籤會選出不同句子",[34])
 q=g["sentiment_normalization"];f,a=plt.subplots(figsize=(8,3.8),layout="constrained")
 for j,kind in enumerate(["orthogonal","repeated"]):
  rr=[z for z in q["outputs"]["cases"] if z["kind"]==kind];a.plot([z["selected"] for z in rr],[z["norm_squared"] for z in rr],"o-",label=kind,color=COLORS[j])
 a.set_xticks([1,2,3]);a.set_xlabel("Selected sentences");a.set_ylabel("Squared joint-feature norm");a.set_title("The cross terms depend on sentence similarity");a.legend()
 save(f,"28-sentence-normalization.png","句子特徵彼此相似時，交叉項會改變範數",[35])
 q=g["latent_parse"];parses=q["outputs"]["root_parses"]
 f=plt.figure(figsize=(11,7.5),layout="constrained");grid=f.add_gridspec(2,2,height_ratios=[1,1.7])
 a0=f.add_subplot(grid[0,:])
 matrix(a0,[z["feature"] for z in parses],["parse 1","parse 2"],range(11),"Rule counts of the two complete parses",fmt=".0f")
 import re
 def draw_parse(ax,text):
  tokens=re.findall(r"\(|\)|[^\s()]+",text);cursor=0
  def read():
   nonlocal cursor
   if tokens[cursor]!="(":
    word=tokens[cursor];cursor+=1;return word
   cursor+=1;label=tokens[cursor];cursor+=1;children=[]
   while tokens[cursor]!=")":children.append(read())
   cursor+=1;return (label,children)
  tree=read();positions={};edges=[];leaf=0;nodes=[]
  def place(node,depth):
   nonlocal leaf
   idx=len(nodes);nodes.append(None)
   if isinstance(node,str):
    x=leaf;leaf+=1;nodes[idx]=(node,x,0,True);return idx,x,x
   children=[place(child,depth+1) for child in node[1]]
   lo=min(c[1] for c in children);hi=max(c[2] for c in children);nodes[idx]=(node[0],(lo+hi)/2,4-depth,False)
   for child,_,_ in children:edges.append((idx,child))
   return idx,lo,hi
  place(tree,0)
  for u,v in edges:
   x1,y1=nodes[u][1:3];x2,y2=nodes[v][1:3];ax.plot([x1,x2],[y1,y2],color="#8898aa",lw=1.3,zorder=1)
  for label,x,y,is_word in nodes:
   ax.text(x,y,label,ha="center",va="center",fontsize=11,
      bbox=None if is_word else {"boxstyle":"round,pad=.22","facecolor":"white","edgecolor":COLORS[0],"linewidth":1},
      color="#172438",zorder=2)
  ax.set_xlim(-.4,3.4);ax.set_ylim(-.4,4.5);ax.axis("off")
 for i,z in enumerate(parses):
  ax=f.add_subplot(grid[1,i]);draw_parse(ax,z["tree"]);ax.set_title(f"Parse {i+1} · score {z['score']:.1f}")
 save(f,"29-latent-parse.png","同一句話的兩棵合法語法樹如何比大小",[36])
 q=g["hidden_paragraph_boundaries"];o=q["outputs"];f,a=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
 matrix(a[0],[q["inputs"]["sentence_gains"]],["sentence gain"],range(1,10),"Nine sentence gains")
 rows=[o["best_joint"]["sentence_mask"],q["inputs"]["observed_summary_mask"]]
 matrix(a[1],rows,["joint optimum","observed summary"],range(1,10),"Selected sentences",fmt=".0f")
 for boundary in np.cumsum(o["best_joint"]["lengths"])[:-1]:a[1].axvline(boundary-.5,color=COLORS[1],lw=2)
 a[1].set_title(f"Paragraph lengths {o['best_joint']['lengths']}\nscore {o['best_joint']['score']:.3f}")
 save(f,"30-hidden-paragraphs.png","段落邊界與摘要句一起選擇",[37])
 q=g["unlabeled_hmm_em"];tr=q["outputs"]["iterations"];f,a=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
 ll=[tr[0]["expectation"]["log_likelihood"]]+[z["after_log_likelihood"] for z in tr];a[0].plot(range(len(ll)),ll,"o-",color=COLORS[0]);a[0].set_xlabel("EM iterations");a[0].set_ylabel("Observed log likelihood");a[0].set_title("All four sequences")
 for ax,B,title in [(a[1],q["inputs"]["B"],"Initial emissions"),(a[2],tr[-1]["after"]["B"],"After five M-steps")]:
  matrix(ax,B,q["inputs"]["states"],q["inputs"]["vocabulary"],title,fmt=".2f",vmin=0,vmax=1);ax.tick_params(axis="x",rotation=25)
 save(f,"31-unlabeled-hmm.png","沒有詞性答案時，HMM 用期望計數更新參數",[38])
 q=g["precision_at_k_latent"];o=q["outputs"];f,a=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
 a[0].bar(range(5),o["scores"],color=[COLORS[2] if b else COLORS[1] for b in q["inputs"]["relevant"]]);a[0].set_xticks(range(5));a[0].set_xlabel("Document");a[0].set_ylabel("Score");a[0].set_title("Green: relevant; orange: irrelevant")
 selections=[o[k] for k in ["ordinary_topk","gold_completion","augmented_topk"]];A=np.zeros((3,5))
 for i,js in enumerate(selections):A[i,js]=1
 matrix(a[1],A,["ordinary","gold completion","loss augmented"],range(5),"Three top-k searches",fmt=".0f")
 save(f,"32-topk-latent.png","一般排序、補完正確集合與 loss-augmented 搜尋",[39])
 q=changed;tr=q["latent"]["trace"];f,a=plt.subplots(2,2,figsize=(10,7.2),layout="constrained")
 js=[tr[0]["objective_before"]]+[z["objective_after"] for z in tr];a[0,0].plot(range(len(js)),js,"o-",color=COLORS[0]);a[0,0].set_xlabel("QP solves");a[0,0].set_ylabel("True objective");a[0,0].set_title(f"Changed latent C={q['parameters']['latent_C']:g}")
 a[0,1].plot(range(7),q["distance"]["messages"],"o-",color=COLORS[1]);a[0,1].set_xlabel("Anchor");a[0,1].set_ylabel("Message");a[0,1].set_title(f"Deformation coefficient {q['parameters']['deformation_quadratic']:g}")
 path=q["alignment"]["path"];a[1,0].step(range(1,16),path,where="mid",color=COLORS[2]);a[1,0].set_xticks(range(1,16));a[1,0].set_yticks(range(5));a[1,0].set_xlabel("Frame");a[1,0].set_ylabel("Phoneme index");a[1,0].set_title(f"Changed sigma={q['parameters']['phoneme_sigma']:g}; score {q['alignment']['score']:.4f}")
 hh=q["hmm"];ys=[hh[0]["before_log_likelihood"]]+[z["after_log_likelihood"] for z in hh];a[1,1].plot(range(len(ys)),ys,"o-",color=COLORS[3]);a[1,1].set_xlabel("EM iterations");a[1,1].set_ylabel("Log likelihood");a[1,1].set_title("HMM with editable iteration count")
 save(f,"33-editable-hidden.png","改起點、正則化、形變代價、音素尺度與 EM 輪數",["editable"])
 return manifest
