"""Tables and figures generated from the current run's data."""
from pathlib import Path
from html import escape
import csv,json,importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter,LogLocator,NullFormatter
from nlp_fall2015_math import serial

LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]
plt.rcParams.update({"font.family":"Microsoft JhengHei","font.size":10,
 "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,
 "figure.dpi":110,"savefig.dpi":145})
BLUE="#23738b";ORANGE="#d17a2a";GREEN="#27896c";RED="#b74750";INK="#203047"

def matrix(ax,values,rows=None,cols=None,title="",signed=False,fmt=".4f"):
    x=np.asarray(values,float)
    if x.ndim==1:x=x[:,None]
    limit=float(np.max(np.abs(x))) if x.size else 1.
    if limit==0:limit=1.
    ax.imshow(x,aspect="auto",cmap="RdBu_r" if signed else "Blues",
              vmin=-limit if signed else 0,vmax=limit)
    ax.set_xticks(range(x.shape[1]),cols if cols is not None else range(x.shape[1]))
    ax.set_yticks(range(x.shape[0]),rows if rows is not None else range(x.shape[0]))
    ax.set_title(title,pad=12)
    for (i,j),v in np.ndenumerate(x):
        ax.text(j,i,format(float(v),fmt),ha="center",va="center",
                color="white" if abs(v)>.65*limit else INK,fontsize=8)
    return ax

def original_lookup(r):
    p=ROOT/"assets/labs/nlp2015/nlp2015_views.py"
    spec=importlib.util.spec_from_file_location("nlp2015_existing_views",p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.lookup_windows(r)

def projection(r):
    fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    offsets=np.asarray(r["offsets"]);centroids=np.asarray(r["centroids"])
    for k,color in enumerate([BLUE,ORANGE]):
        vals=offsets[np.asarray(r["labels"])==k]
        ax[0].scatter(vals[:,0],vals[:,1],s=160,color=color,label=f"cluster {k+1}: 3 pairs")
        ax[0].annotate("("+", ".join(f"{float(z):g}" for z in centroids[k])+")",centroids[k],xytext=(10,8),textcoords="offset points")
    ax[0].set_xlim(-.4,1.6);ax[0].set_ylim(-.4,2.6);ax[0].set_aspect("equal",adjustable="box")
    ax[0].set_xlabel("offset dimension 1");ax[0].set_ylabel("offset dimension 2")
    ax[0].set_title("Each point is y - x");ax[0].legend(loc="center right",fontsize=8)
    x=np.arange(6);ax[1].bar(x-.16,r["uniform_squared_errors"],.32,label="one matrix",color=BLUE)
    per=((np.asarray(r["piecewise_predictions"])-np.asarray(r["Y"]))**2).sum(1)
    ax[1].bar(x+.16,per,.32,label="matrix per cluster",color=ORANGE)
    ax[1].set_xticks(x,[f"pair {i+1}" for i in x]);ax[1].set_ylabel("squared residual")
    ax[1].set_title(f"Mean residual: {r['uniform_mse']:.6f} → {r['piecewise_mse']:.6f}")
    ax[1].legend(fontsize=9)
    return fig

def child_memory(r):
    q=r["forward"];fig,ax=plt.subplots(1,2,figsize=(10.4,4.4),layout="constrained")
    vals=[q["i"][0],q["f"][0][0],q["f"][1][0],q["o"][0]]
    names=["input","forget child 1","forget child 2","output"]
    ax[0].bar(names,vals,color=[GREEN,BLUE,ORANGE,RED]);ax[0].set_ylim(0,1)
    ax[0].tick_params(axis="x",labelrotation=15);ax[0].set_title("The children have separate forget gates")
    for i,v in enumerate(vals):ax[0].text(i,v+.025,f"{v:.6f}",ha="center",fontsize=9)
    contributions=[q["write"][0],q["retained_children"][0][0],q["retained_children"][1][0],q["c"][0]]
    ax[1].bar(["write","child 1","child 2","new cell"],contributions,color=[GREEN,BLUE,ORANGE,RED])
    ax[1].axhline(0,color="#b9c5cd",lw=.8)
    for i,v in enumerate(contributions):
        ax[1].text(i,v+(.012 if v>=0 else -.035),f"{v:.6f}",ha="center",fontsize=9)
    ax[1].set_ylim(-.24,.45);ax[1].set_title(f"c={q['c'][0]:.6f}; h={q['h'][0]:.6f}")
    return fig

def binary_order(r):
    fig,ax=plt.subplots(1,2,figsize=(9.8,4.2),layout="constrained")
    matrix(ax[0],r["parameters"]["Uf"],["forget left","forget right"],["left h","right h"],
           "Every forget gate can use both children",True)
    vals=[r["forward"]["h"],r["swapped_children_forward"]["h"]]
    ax[1].bar(["original order","swapped children"],vals,color=[BLUE,ORANGE])
    ax[1].set_ylim(min(0,min(vals))-.03,max(vals)+.08);ax[1].set_ylabel("parent hidden state")
    for i,v in enumerate(vals):ax[1].text(i,v+.012,f"{v:.6f}",ha="center")
    ax[1].set_title("Position-specific weights make the order matter")
    return fig

def relatedness(r):
    q=r["forward_backward"];q2=r["updated_forward"]
    fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    x=np.arange(1,6);w=.25
    ax[0].bar(x-w,q["target"],w,label="target",color=GREEN)
    ax[0].bar(x,q["probabilities"],w,label="before",color=BLUE)
    ax[0].bar(x+w,q2["probabilities"],w,label="after",color=ORANGE)
    ax[0].set_xticks(x);ax[0].set_ylim(0,1);ax[0].set_xlabel("rating class")
    ax[0].set_ylabel("probability");ax[0].legend();ax[0].set_title(f"Gold rating {q['gold']:g}")
    matrix(ax[1],[q["left"],q["right"],q["product"],q["absolute_difference"]],
           ["left vector","right vector","elementwise product","absolute difference"],
           ["dimension 1","dimension 2"],"What the prediction head receives",True)
    fig.suptitle(f"Expected rating {q['predicted_rating']:.6f} → {q2['predicted_rating']:.6f}",fontsize=14)
    return fig

def tree_pair(r):
    fig,ax=plt.subplots(1,2,figsize=(11.5,5.4),layout="constrained")
    tr=r["forward_backward"]["trees"]
    hs=[t["h"] for tree in tr for t in tree];labels=[t["name"] for tree in tr for t in tree]
    matrix(ax[0],hs,labels,["h[0]","h[1]"],"Both trees use the same 32 parameters",True,fmt=".6f")
    rows=r["tree_parameter_rows"];before=np.array([p["before"] for p in rows])
    grad=np.array([p["gradient"] for p in rows])
    ax[1].plot(range(len(grad)),grad,marker="o",ms=3,color=BLUE,lw=1)
    ax[1].axhline(0,color="#bac8d1",lw=.8);ax[1].set_xlabel("shared parameter index")
    ax[1].set_ylabel("gradient from both trees");ax[1].set_title("Left contribution + right contribution")
    fig.suptitle(f"Pair KL {r['loss']:.6f} → {r['updated_loss']:.6f}",fontsize=14)
    return fig

def flat_states(r):
    q=r["forward_backward"];cols=[f"h[{j}]" for j in range(r["dimension"])]
    fig,ax=plt.subplots(1,2,figsize=(10.5,6.2),layout="constrained")
    matrix(ax[0],[x["h"] for x in q["encoder"]],
           [str(i+1)+" "+w for i,w in enumerate(q["input_words"])],cols,
           "Encoder: actual input order",True,fmt=".6f")
    matrix(ax[1],[x["state_for_prediction"] for x in q["decoder"]],
           [str(i+1)+" "+w for i,w in enumerate(q["target_words"])],cols,
           "Decoder: state used to predict each token",True,fmt=".6f")
    fig.suptitle(f"One {r['dimension']}D document vector starts the decoder",fontsize=14)
    return fig

def flat_probabilities(r):
    q=r["forward_backward"];fig,ax=plt.subplots(figsize=(11.7,6.8),layout="constrained")
    matrix(ax,[x["probabilities"] for x in q["decoder"]],
           [str(i+1)+" target: "+w for i,w in enumerate(q["target_words"])],
           r["vocabulary"],"Teacher forcing: all eight token probabilities",False,fmt=".4f")
    for t,row in enumerate(q["decoder"]):
        ax.add_patch(Rectangle((row["target"]-.5,t-.5),1,1,fill=False,edgecolor=ORANGE,lw=2))
    return fig

def hierarchical_states(r):
    q=r["forward_backward"];cols=[f"h[{j}]" for j in range(r["dimension"])];fig,ax=plt.subplots(2,2,figsize=(11.5,9),layout="constrained")
    vals=[];names=[]
    for j,we in enumerate(q["word_encoders"]):
        for token,t in zip(we["tokens"],we["trace"]):
            vals.append(t["h"]);names.append(f"input {j+1}: "+r["vocabulary"][token])
    matrix(ax[0,0],vals,names,cols,"Word encoder resets for each sentence",True,fmt=".5f")
    matrix(ax[0,1],[t["h"] for t in q["sentence_encoder"]],
           ["sentence 1","sentence 2","<eod>"],cols,
           "Sentence encoder builds the document vector",True,fmt=".5f")
    vals=[];names=[]
    for j,wd in enumerate(q["word_decoders"]):
        for t in wd:vals.append(t["state_for_prediction"]);names.append(f"output {j+1}: "+t["token"])
    matrix(ax[1,0],vals,names,cols,"Word decoder predicts inside each sentence",True,fmt=".5f")
    stops=q["document_stops"];probs=[t["stop_probability"] for t in stops]
    ax[1,1].bar(["before sentence 1","before sentence 2","after sentence 2"],probs,color=[BLUE,BLUE,ORANGE])
    ax[1,1].scatter(range(3),[t["target"] for t in stops],color=GREEN,label="target",zorder=3,s=60)
    ax[1,1].set_ylim(0,1.08);ax[1,1].tick_params(axis="x",labelrotation=18)
    ax[1,1].set_title("The sentence decoder also learns when to stop");ax[1,1].legend()
    for i,v in enumerate(probs):ax[1,1].text(i,v+.04,f"{v:.5f}",ha="center",fontsize=9)
    return fig

def attention(r):
    q=r["forward_backward"];fig,ax=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    a=q["attention"];ax[0].bar(["sentence 1","sentence 2"],a,color=[BLUE,ORANGE])
    ax[0].set_ylim(0,1);ax[0].set_title("Softmax chooses the mixture")
    for i,v in enumerate(a):ax[0].text(i,v+.025,f"{v:.6f}",ha="center")
    values=np.vstack([q["weighted_sentence_contributions"],q["context"]])
    matrix(ax[1],values,["weighted sentence 1","weighted sentence 2","context sum"],
           ["dimension 1","dimension 2"],"Read the encoder states with those weights",True,fmt=".6f")
    return fig

def training(r):
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.7),layout="constrained")
    history=r["history"];x=[h["step"] for h in history];y=[h["mean_nll"] for h in history]
    ax[0].plot(x,y,color=BLUE,lw=1.6);ax[0].set_yscale("log")
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f"{value:g}"))
    ax[0].yaxis.set_major_locator(LogLocator(base=10,subs=(1,2,5)))
    ax[0].yaxis.set_minor_formatter(NullFormatter())
    ax[0].set_xlabel("parameter updates");ax[0].set_ylabel("mean NLL per prediction decision")
    ax[0].set_title(f"{y[0]:.6f} → {y[-1]:.6f}")
    snapshots=r["snapshots"];sx=[s["step"] for s in snapshots];sy=[s["exact_documents"] for s in snapshots]
    ax[1].plot(sx,sy,marker="o",color=ORANGE,lw=1.6);ax[1].set_ylim(-.15,len(r["documents"])+.4)
    ax[1].set_yticks(range(len(r["documents"])+1));ax[1].set_xlabel("parameter updates")
    ax[1].set_ylabel(f"exact reconstructions / {len(r['documents'])} documents")
    for xx,yy in zip(sx[2:],sy[2:]):ax[1].annotate(str(yy),(xx,yy),xytext=(0,9),textcoords="offset points",ha="center")
    ax[1].set_title("Generate using the model's own previous words")
    fig.suptitle(f"{r['kind'].capitalize()} autoencoder · d={r['dimension']} · seed={r['seed']} · learning rate={r['eta']:g}",fontsize=13)
    return fig

def flatten(value,path=""):
    value=serial(value)
    if isinstance(value,dict):
        for k,v in value.items():yield from flatten(v,(path+"."+str(k)).lstrip("."))
    elif isinstance(value,list):
        for i,v in enumerate(value):yield from flatten(v,path+"["+str(i)+"]")
    else:yield {"field":path,"value":value}

def export_group(group,value,output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    value=serial(value)
    (out/(group+".json")).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    rows=list(flatten(value))
    with (out/(group+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["field","value"]);writer.writeheader();writer.writerows(rows)
    body="".join("<tr><td>"+escape(str(r["field"]))+"</td><td>"+escape(str(r["value"]))+"</td></tr>" for r in rows)
    html="<!doctype html><html lang='zh-Hant'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>"+escape(group)+"</title><style>body{font:16px/1.6 system-ui;margin:24px;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd9df;padding:8px;text-align:left}th{background:#edf4f6}td:first-child{width:65%}h1{font-size:1.4rem}</style><h1>"+escape(group)+"</h1><table><thead><tr><th>計算位置</th><th>本次數值</th></tr></thead><tbody>"+body+"</tbody></table></html>"
    (out/(group+".html")).write_text(html,encoding="utf-8")
    return {"group":group,"rows":len(rows),"json":str(out/(group+".json")),
            "csv":str(out/(group+".csv")),"html":str(out/(group+".html"))}

def save_figure(fig,name,out):
    path=Path(out)/name;path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,facecolor="white");plt.close(fig);return path

def build_figures(math_result,auto_result,out=LAB):
    specs=[
      ("01-fall-lookup.png",original_lookup,math_result["W01_fall_lookup"]),
      ("02-hypernym-projection.png",projection,math_result["W02_projection"]),
      ("03-child-sum-memory.png",child_memory,math_result["T01_child_sum"]),
      ("04-binary-order.png",binary_order,math_result["T02_ordered_binary"]),
      ("05-relatedness-head.png",relatedness,math_result["T03_relatedness_head"]),
      ("06-shared-tree-pair.png",tree_pair,math_result["T04_shared_tree_pair"]),
      ("07-flat-states.png",flat_states,auto_result["A01_flat"]),
      ("08-flat-probabilities.png",flat_probabilities,auto_result["A01_flat"]),
      ("09-hierarchical-states.png",hierarchical_states,auto_result["A02_hierarchical"]),
      ("10-sentence-attention.png",attention,auto_result["A03_sentence_attention"])
    ]
    for kind,n in [("flat",11),("hierarchical",12)]:
        if "training_"+kind in auto_result:specs.append((f"{n:02d}-{kind}-training.png",training,auto_result["training_"+kind]))
    paths=[]
    for name,fn,data in specs:paths.append(str(save_figure(fn(data),name,out)))
    return paths

if __name__=="__main__":
    mr=json.loads((LAB/"math-results.json").read_text(encoding="utf-8"))
    ar=json.loads((LAB/"autoencoder-results.json").read_text(encoding="utf-8"))
    figures=build_figures(mr,ar)
    exports=[export_group(k,v,LAB/"tables") for k,v in {**mr,**ar}.items()]
    print(json.dumps({"figures":figures,"groups":len(exports),"table_rows":sum(x["rows"] for x in exports)},ensure_ascii=False))
