"""Inspect and plot the saved seven-model Attention teaching experiments."""
from pathlib import Path
import json,re,math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from IPython.display import display,Markdown
import notebook_tools as N

ROOT=Path(__file__).resolve().parents[3]
LAB=Path(__file__).resolve().parent
STAGES=["initial","best","last"]
FAMILIES=["sequence","reading","spatial"]
LABELS={"sequence-fixed":"Fixed context","sequence-attention":"Attention",
"reading-mean":"Mean","reading-1hop":"1 hop","reading-2hop":"2 hops",
"spatial-fixed":"Fixed crop","spatial-attention":"Learned crop"}
COLORS=N.COLORS

def arrays(path):
    with np.load(path) as z:return {k:z[k].copy() for k in z.files}

def load(path):
    path=Path(path);r=N.read(path/"results.json")
    return {"path":path,"config":r["config"],"models":r["models"],
            "metadata":N.read(path/"data/metadata.json")}

def data(t,family,split):
    return arrays(t["path"]/"data"/family/(split+".npz"))

def probe(t,model,stage,split,index):
    return arrays(t["path"]/"models"/model/"probes"/stage/split/f"sample-{index:03d}.npz")

def predictions(t,model,stage,split):
    return arrays(t["path"]/"models"/model/"stages"/stage/(split+".npz"))

def model_ids(t,family):return [k for k,v in t["models"].items() if v["family"]==family]

def stage_step(t,model,stage):
    return 0 if stage=="initial" else t["models"][model][stage+"_step"]

def token(t,x):
    return t["metadata"]["sequence"]["vocabulary"][str(int(x))]

def sequence_text(t,x):
    return " ".join(token(t,i) for i in x)

def softmax(x):
    v=np.asarray(x);e=np.exp(v-v.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)

def put(out,name,df,inventory):
    p=N.save_table(out,name,df)
    inventory.append({"name":name,"path":p.relative_to(ROOT).as_posix(),
                      "rows":len(df),"columns":list(df.columns)})
    return df

def metric_rows(t):
    rows=[]
    for mid,m in t["models"].items():
        for stage,splits in m["metrics"].items():
            for split,metrics in splits.items():
                rows.append({"model":mid,"stage":stage,"step":stage_step(t,mid,stage),"split":split,
                    **{k:v for k,v in metrics.items() if not isinstance(v,dict)}})
    return pd.DataFrame(rows)

def prepare_tables(t,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);inv=[]
    model=pd.DataFrame([{"model":k,"family":v["family"],"parameters":v["parameter_count"],
        "updates":v["updates"],"best_step":v["best_step"],"last_step":v["last_step"],
        "best_validation_loss":v["best_validation_loss"]} for k,v in t["models"].items()])
    put(out,"models",model,inv);put(out,"all-stage-split-metrics",metric_rows(t),inv)
    task_rows=[]
    for mid,m in t["models"].items():
        for stage,splits in m["metrics"].items():
            for split,metrics in splits.items():
                for task,v in metrics.get("by_task",{}).items():
                    task_rows.append({"model":mid,"stage":stage,"split":split,"task":task,**v})
    if task_rows:put(out,"sequence-task-metrics",pd.DataFrame(task_rows),inv)
    dataset_rows=[]
    for family in FAMILIES:
        if family not in t["config"]["families"]:continue
        for path in sorted((t["path"]/"data"/family).glob("*.npz")):
            d=arrays(path)
            for key,a in d.items():
                dataset_rows.append({"family":family,"split":path.stem,"array":key,
                    "shape":str(a.shape),"dtype":str(a.dtype),"file":path.relative_to(ROOT).as_posix()})
        batches=arrays(t["path"]/"batches"/(family+".npz"))["indices"]
        put(out,f"{family}-first-batch",pd.DataFrame({"position":np.arange(batches.shape[1]),"training_example":batches[0]}),inv)
    put(out,"dataset-arrays",pd.DataFrame(dataset_rows),inv)
    for mid,m in t["models"].items():
        folder=t["path"]/"models"/mid
        history=N.read(folder/"history.json");rows=[]
        for h in history:
            row={"step":h["step"],"best_step_so_far":h["best_step_so_far"]}
            for split in ["train","valid"]:
                for k,v in h[split].items():row[split+"_"+k]=v
            rows.append(row)
        put(out,mid+"-history",pd.DataFrame(rows),inv)
        layout=N.read(folder/"parameters.json")["layout"]
        put(out,mid+"-parameter-layout",pd.DataFrame(layout),inv)
        u=arrays(folder/"updates.npz");f=arrays(folder/"first20.npz")
        put(out,mid+"-updates",pd.DataFrame({"step":np.arange(len(u["loss"]))+1,
            "loss":u["loss"],"gradient_norm":u["gradient_norm"],"clip_factor":u["clip_factor"]}),inv)
        names=[];coords=[]
        for item in layout:
            for i in range(item["size"]):
                names.append(item["name"]);coords.append(str(tuple(int(x) for x in np.unravel_index(i,tuple(item["shape"])))))
        first=pd.DataFrame({"index":np.arange(len(names)),"parameter":names,"coordinate":coords,
            "theta_before":f["theta_before"][0],"raw_gradient":u["raw_gradient"][0],
            "clipped_gradient":f["gradient_clipped"][0],"m":f["m_after"][0],
            "v":f["v_after"][0],"m_hat":f["m_after"][0]/(1-t["config"]["adam_beta1"]),
            "v_hat":f["v_after"][0]/(1-t["config"]["adam_beta2"]),
            "theta_after":f["theta_after"][0],"delta":f["theta_after"][0]-f["theta_before"][0]})
        put(out,mid+"-first-update",first,inv)
        delta=[]
        ck=arrays(folder/"checkpoints.npz");initial=arrays(folder/"initial.npz")["theta"]
        for step,theta in zip(ck["steps"],ck["theta"]):
            for item in layout:
                sl=slice(item["offset"],item["offset"]+item["size"])
                delta.append({"step":int(step),"parameter":item["name"],
                    "distance_from_initial":float(np.linalg.norm(theta[sl]-initial[sl])),
                    "parameter_norm":float(np.linalg.norm(theta[sl]))})
        put(out,mid+"-parameter-motion",pd.DataFrame(delta),inv)
    probes=[]
    for mid in t["models"]:
        for path in sorted((t["path"]/"models"/mid/"probes").glob("*/*/manifest.json")):
            stage,split=path.parent.parent.name,path.parent.name
            for item in N.read(path):
                probes.append({"model":mid,"stage":stage,"split":split,"sample":item["sample"],
                    "loss":item["loss"],"arrays":len(item["arrays"]),
                    "file":(path.parent/item["file"]).relative_to(ROOT).as_posix()})
    put(out,"saved-probes",pd.DataFrame(probes),inv)
    N.write_json(out/"table-manifest.json",inv)
    return inv

def show_table(out,name,title=None):
    N.show(pd.read_csv(Path(out)/"csv"/(N.table_name(name)+".csv")),title or name)

def show_probe(t,model,stage,split,index,out):
    p=probe(t,model,stage,split,index)
    display(Markdown(f"**{model} / {stage} / {split} / sample {index}**"))
    manifest=[]
    for key,a in p.items():
        a=np.asarray(a)
        if a.ndim==0:df=pd.DataFrame({"value":[a.item()]})
        elif a.ndim==1:df=pd.DataFrame({"index":np.arange(len(a)),"value":a})
        else:
            ix=list(np.ndindex(a.shape));df=pd.DataFrame(ix,columns=[f"axis{i}" for i in range(a.ndim)])
            df["value"]=a.reshape(-1)
        put(out,f"probe-{model}-{stage}-{split}-{index}-{key}",df,manifest)
        N.show(df,key+" "+str(a.shape))
    N.write_json(Path(out)/f"probe-{model}-{stage}-{split}-{index}-tables.json",manifest)
    return manifest

def seq_trace_table(t,mid,stage,split,index):
    d=data(t,"sequence",split);p=probe(t,mid,stage,split,index)
    target=d["targets"][index,:int(d["target_lengths"][index])]
    rows=[]
    for kind,prefix in [("teacher",""),("greedy","greedy/")]:
        count=len(target) if kind=="teacher" else int(p["greedy/caps"][0])
        for step in range(count):
            base=prefix+f"steps/{step}/"
            active=True if kind=="teacher" else bool(p[base+"active"][0])
            probs=softmax(p[base+"logits"][0]);pred=choose(p[base+"logits"][0])
            if kind=="greedy":pred=int(p[base+"predicted"][0])
            a=p[base+"alpha"][0,:int(d["source_lengths"][index])]
            rows.append({"mode":kind,"step":step,"active":active,
                "previous_input":token(t,d["teacher_inputs"][index,step]) if kind=="teacher" else
                  token(t,t["config"]["sequence"]["vocab"]+2) if step==0 else
                  token(t,p["greedy/tokens"][0,step-1]) if active else "",
                "gold":token(t,target[step]) if step<len(target) else "",
                "predicted":token(t,pred) if active else "",
                "p_predicted":float(probs[pred]) if active else np.nan,
                "attention_peak":int(a.argmax()) if mid.endswith("attention") and active else np.nan,
                "attention_peak_mass":float(a.max()) if mid.endswith("attention") and active else np.nan,
                "gold_probability":float(probs[target[step]]) if step<len(target) and active else np.nan})
    return pd.DataFrame(rows)

def save_sequence_tables(t,out,cases):
    inv=[]
    for split,index in cases:
        d=data(t,"sequence",split)
        for mid in model_ids(t,"sequence"):
            for stage in STAGES:
                put(out,f"{mid}-{stage}-{split}-{index}-trace",seq_trace_table(t,mid,stage,split,index),inv)
    N.write_json(Path(out)/"sequence-trace-tables.json",inv)
    return inv

def choose(logits):
    a=np.asarray(logits);return int(np.flatnonzero(a>=a.max()-1e-10)[0])

def save_plot(fig,out,number,slug,family,caption,manifest):
    N.save_fig(fig,out,number,slug,[family],caption,manifest)

def curve_figure(t,family):
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    loss_key="teacher_cross_entropy" if family=="sequence" else "cross_entropy"
    acc_key="teacher_token_accuracy" if family=="sequence" else "accuracy"
    for j,mid in enumerate(model_ids(t,family)):
        h=N.read(t["path"]/"models"/mid/"history.json");x=[r["step"] for r in h]
        for split,style in [("train","-"),("valid","--")]:
            for ax,key in zip(axes,[loss_key,acc_key]):
                ax.plot(x,[r[split][key] for r in h],style,color=COLORS[j],label=LABELS[mid]+" "+split,linewidth=1.6)
        best=t["models"][mid]["best_step"];row=next(r for r in h if r["step"]==best)
        axes[0].scatter([best],[row["valid"][loss_key]],marker="*",s=110,color=COLORS[j],zorder=4)
    axes[0].set_title("Full-dataset cross entropy");axes[0].set_ylabel("Mean negative log likelihood")
    axes[1].set_title("Teacher token accuracy" if family=="sequence" else "Classification accuracy")
    axes[1].set_ylim(-.03,1.03)
    for ax in axes:ax.set_xlabel("Parameter updates");ax.grid(alpha=.15);ax.legend(fontsize=8,frameon=False)
    return fig

def metrics_figure(t,family):
    mids=model_ids(t,family);splits=list(t["models"][mids[0]]["metrics"]["best"])
    keys=["teacher_cross_entropy","greedy_sequence_accuracy","greedy_content_edit_rate"] if family=="sequence" else ["cross_entropy","accuracy"]
    titles=["Teacher cross entropy","Exact generated sequence","Content edit distance / length"] if family=="sequence" else ["Cross entropy","Classification accuracy"]
    fig,axes=plt.subplots(1,len(keys),figsize=(6*len(keys),4.8))
    for ax,key,title in zip(np.atleast_1d(axes),keys,titles):
        rows={LABELS[mid]:[t["models"][mid]["metrics"]["best"][s][key] for s in splits] for mid in mids}
        N.grouped(ax,rows,title,splits);ax.tick_params(axis="x",labelrotation=35,labelsize=9)
        if "accuracy" in key:ax.set_ylim(0,1.28)
        ax.set_ylabel("Fraction" if "accuracy" in key else "Mean")
    return fig

def update_figure(t,family):
    fig,axes=plt.subplots(1,3,figsize=(16,4.5))
    for j,mid in enumerate(model_ids(t,family)):
        d=arrays(t["path"]/"models"/mid/"updates.npz");x=np.arange(len(d["loss"]))+1
        for ax,key in zip(axes,["loss","gradient_norm","clip_factor"]):
            ax.plot(x,d[key],color=COLORS[j],alpha=.8,linewidth=.8,label=LABELS[mid])
    for ax,title in zip(axes,["Training minibatch loss","Raw global gradient norm","Gradient multiplier after clipping"]):
        ax.set_title(title);ax.set_xlabel("Parameter updates");ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=8)
    axes[1].set_yscale("log");axes[2].set_ylim(-.02,1.03)
    return fig

def motion_figure(t,family):
    mids=model_ids(t,family);fig,axes=plt.subplots(1,len(mids),figsize=(6*len(mids),7))
    for ax,mid in zip(np.atleast_1d(axes),mids):
        folder=t["path"]/"models"/mid;layout=N.read(folder/"parameters.json")["layout"]
        ck=arrays(folder/"checkpoints.npz");initial=arrays(folder/"initial.npz")["theta"];rows=[]
        for item in layout:
            sl=slice(item["offset"],item["offset"]+item["size"])
            rows.append(np.linalg.norm(ck["theta"][:,sl]-initial[sl],axis=1))
        values=np.asarray(rows);im=ax.imshow(values,aspect="auto",cmap="Blues",vmin=0,vmax=max(values.max(),1e-12))
        ticks=np.unique(np.linspace(0,len(ck["steps"])-1,min(7,len(ck["steps"]))).astype(int))
        ax.set_xticks(ticks,[str(ck["steps"][i]) for i in ticks],rotation=35,fontsize=8)
        ax.set_yticks(range(len(layout)),[r["name"] for r in layout],fontsize=8)
        ax.set_title(LABELS[mid]);ax.set_xlabel("Parameter updates")
        fig.colorbar(im,ax=ax,shrink=.65,label="L2 distance from initial")
    return fig

def sequence_case_figure(t,split,index):
    mid="sequence-attention";d=data(t,"sequence",split);L=int(d["source_lengths"][index]);T=int(d["target_lengths"][index])
    fig,axes=plt.subplots(2,3,figsize=(17,max(8,T*.46+3)))
    source=[f"{i}:{token(t,x).strip('<>')}" for i,x in enumerate(d["source"][index,:L])]
    for col,stage in enumerate(STAGES):
        p=probe(t,mid,stage,split,index)
        for row,kind in enumerate(["teacher","greedy"]):
            prefix="" if kind=="teacher" else "greedy/"
            steps=list(range(T)) if kind=="teacher" else [k for k in range(int(p["greedy/caps"][0])) if bool(p[f"greedy/steps/{k}/active"][0])]
            alpha=np.array([p[prefix+f"steps/{k}/alpha"][0,:L] for k in steps])
            ax=axes[row,col];ax.imshow(alpha,cmap="Blues",vmin=0,vmax=1,aspect="auto")
            yl=[]
            for k in steps:
                logits=p[prefix+f"steps/{k}/logits"][0]
                pred=choose(logits) if kind=="teacher" else int(p[f"greedy/steps/{k}/predicted"][0])
                gold=token(t,d["targets"][index,k]) if k<T else "-"
                yl.append(f"{k}: {gold} / {token(t,pred)}")
            ax.set_yticks(range(len(steps)),yl,fontsize=8);ax.set_xticks(range(L),source,rotation=60,ha="right",fontsize=8)
            ax.set_title(f"{stage}: step {stage_step(t,mid,stage)} / {kind}",fontsize=11)
            ax.set_ylabel("Step: gold / predicted",fontsize=9)
            if kind=="greedy":
                ax.set_xlabel("Source position (active decoding steps only)",fontsize=9)
                eos=t["config"]["sequence"]["vocab"]+1
                hits=[j for j,k in enumerate(steps) if int(p[f"greedy/steps/{k}/predicted"][0])==eos]
                for j in hits:ax.axhline(j-.5,color=N.ORANGE,linewidth=1.2);ax.axhline(j+.5,color=N.ORANGE,linewidth=1.2)
    return fig

def sequence_gradient_figure(t):
    d=data(t,"sequence","test");L=int(d["source_lengths"][0]);mids=model_ids(t,"sequence")
    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    for ax,mid in zip(axes,mids):
        for j,stage in enumerate(STAGES):
            p=probe(t,mid,stage,"test",0);v=np.linalg.norm(p["gradients/embeddings"][0,:L],axis=1)
            ax.plot(range(L),v,marker="o",color=COLORS[j],label=stage)
        ax.set_title(LABELS[mid]+" / source embedding gradients")
        ax.set_xticks(range(L),[f"{i}:{token(t,x).strip('<>')}" for i,x in enumerate(d["source"][0,:L])],rotation=40,ha="right",fontsize=9)
        ax.set_ylabel("L2 norm per source token");ax.legend(frameon=False);ax.grid(alpha=.15)
    return fig

def reading_case_figure(t,split,index,variants=False):
    d=data(t,"reading",split);vocab=t["metadata"]["reading"]["vocabulary"];E=t["config"]["reading"]["entities"]
    configs=[(mid,"best") for mid in model_ids(t,"reading")] if variants else [("reading-2hop",s) for s in STAGES]
    fig,axes=plt.subplots(2,len(configs),figsize=(6*len(configs),max(8,len(d["keys"][index])*.27+3)),gridspec_kw={"height_ratios":[2,1]})
    facts=[f"{i:02d} {vocab[k]} > {vocab[v]}" for i,(k,v) in enumerate(zip(d["keys"][index],d["values"][index]))]
    for col,(mid,stage) in enumerate(configs):
        p=probe(t,mid,stage,split,index);hops=len([k for k in p if re.fullmatch(r"steps/\d+/alpha",k)])
        weights=np.array([p[f"steps/{k}/alpha"][0] for k in range(hops)]).T
        ax=axes[0,col];im=ax.imshow(weights,aspect="auto",cmap="Blues",vmin=0,vmax=1)
        ax.set_yticks(range(len(facts)),facts if col==0 else [str(i) for i in range(len(facts))],fontsize=8)
        ax.set_xticks(range(hops),["mean"] if mid=="reading-mean" else [f"hop {k+1}" for k in range(hops)])
        ax.set_title(f"{LABELS[mid]} / {stage} / step {stage_step(t,mid,stage)}",fontsize=10)
        for i in range(len(facts)):
            for j in range(hops):ax.text(j,i,format(weights[i,j],".2g"),ha="center",va="center",fontsize=7,color="white" if weights[i,j]>.6 else "#173142")
        probs=softmax(p["logits"][0]);N.bars(axes[1,col],probs,"Answer probabilities",[f"room{k}" for k in range(E)])
        axes[1,col].tick_params(axis="x",labelsize=8,labelrotation=30);axes[1,col].set_ylim(0,1.25)
    return fig

def spatial_case_figure(t,split,index):
    mid="spatial-attention";d=data(t,"spatial",split);labels=t["metadata"]["spatial"]["labels"]
    fig,axes=plt.subplots(2,3,figsize=(13,8.3))
    for j,stage in enumerate(STAGES):
        p=probe(t,mid,stage,split,index);im=d["images"][index,0];side=im.shape[0]
        axes[0,j].imshow(im,cmap="gray",vmin=0,vmax=1)
        grid=p["grid"][0];corners=grid[[0,0,-1,-1],[0,-1,-1,0]]
        coords=(corners+1)*(side-1)/2
        axes[0,j].add_patch(Polygon(coords,closed=True,fill=False,edgecolor="#f5b833",linewidth=2))
        axes[0,j].set_title(f"{stage}: step {stage_step(t,mid,stage)}")
        axes[0,j].set_xlim(-.5,side-.5);axes[0,j].set_ylim(side-.5,-.5)
        axes[1,j].imshow(p["crop"][0,0],cmap="gray",vmin=0,vmax=1)
        prob=softmax(p["logits"][0]);pred=choose(p["logits"][0]);target=int(d["targets"][index])
        axes[1,j].set_title(f"gold {labels[target]} / predicted {labels[pred]}\np(gold)={prob[target]:.4g}",fontsize=11)
        for ax in axes[:,j]:ax.set_xticks([]);ax.set_yticks([])
    return fig

def spatial_examples_figure(t):
    d=data(t,"spatial","test");indices=t["config"]["probe_indices"][:4];labels=t["metadata"]["spatial"]["labels"]
    fig,axes=plt.subplots(len(indices),3,figsize=(10,max(3,2.5*len(indices))),squeeze=False)
    for row,i in enumerate(indices):
        axes[row,0].imshow(d["images"][i,0],cmap="gray",vmin=0,vmax=1)
        axes[row,0].set_title(f"sample {i}: gold {labels[int(d['targets'][i])]}",fontsize=10)
        for col,mid in enumerate(["spatial-fixed","spatial-attention"],1):
            p=probe(t,mid,"best","test",i);axes[row,col].imshow(p["crop"][0,0],cmap="gray",vmin=0,vmax=1)
            pred=choose(p["logits"][0]);axes[row,col].set_title(LABELS[mid]+" > "+labels[pred],fontsize=10)
        for ax in axes[row]:ax.set_xticks([]);ax.set_yticks([])
    return fig

def spatial_gradient_figure(t):
    rows=[]
    for stage in STAGES:
        p=probe(t,"spatial-attention",stage,"test",0)
        rows.append((p["gradients/images"][0,0],p["gradients/crop"][0,0]))
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for row in range(2):
        limit=max(float(np.abs(x[row]).max()) for x in rows)
        for col,stage in enumerate(STAGES):
            ax=axes[row,col];im=ax.imshow(rows[col][row],cmap="RdBu_r",vmin=-limit,vmax=limit)
            ax.set_title(stage+" / "+("image gradient" if row==0 else "crop gradient"));ax.set_xticks([]);ax.set_yticks([])
            fig.colorbar(im,ax=ax,shrink=.7)
    return fig

def spatial_translation_figure(t,out):
    import torch,attention_training as train
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    m,_,_=train.load_saved_model(t["path"],"spatial-attention","best")
    fig,axes=plt.subplots(1,3,figsize=(16,4.6));rows=[]
    for ax,split in zip(axes,["test","shifted","low_contrast"]):
        d=data(t,"spatial",split)
        with torch.no_grad():p=m(train.tensor_batch(d),trace=True)
        shift=p["translation"].numpy();prediction=(p["logits"]>=p["logits"].amax(-1,keepdim=True)-1e-10).to(torch.int64).argmax(-1).numpy()
        for label in range(4):
            ix=d["targets"]==label;ax.scatter(shift[ix,0],shift[ix,1],s=25,alpha=.7,color=COLORS[label],label=t["metadata"]["spatial"]["labels"][label])
        bound=t["config"]["spatial"]["translation_bound"];ax.set_xlim(-bound,bound);ax.set_ylim(-bound,bound);ax.invert_yaxis()
        ax.set_title(split);ax.set_xlabel("Predicted horizontal translation");ax.set_ylabel("Predicted vertical translation");ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.15)
        for i in range(len(shift)):rows.append({"split":split,"sample":i,"target":int(d["targets"][i]),"predicted":int(prediction[i]),"translation_x":shift[i,0],"translation_y":shift[i,1],"center_x":d["centers"][i,0],"center_y":d["centers"][i,1]})
    N.save_table(out,"all-spatial-translations",pd.DataFrame(rows))
    return fig

def reading_matched_figure(t,index=1):
    mid="reading-2hop";vocab=t["metadata"]["reading"]["vocabulary"];E=t["config"]["reading"]["entities"]
    fig,axes=plt.subplots(2,2,figsize=(16,max(9,len(data(t,"reading","distractors")["keys"][index])*.28+3)),gridspec_kw={"height_ratios":[2,1]})
    for col,split in enumerate(["test","distractors"]):
        d=data(t,"reading",split);p=probe(t,mid,"best",split,index)
        keys=d["keys"][index];values=d["values"][index];q=int(d["queries"][index]);obj=int(values[np.flatnonzero(keys==q)[0]])
        weights=np.array([p[f"steps/{k}/alpha"][0] for k in range(2)]).T
        ax=axes[0,col];ax.imshow(weights,aspect="auto",cmap="Blues",vmin=0,vmax=1)
        facts=[f"{i:02d} {vocab[int(k)]} > {vocab[int(v)]}" for i,(k,v) in enumerate(zip(keys,values))]
        ax.set_yticks(range(len(facts)),facts,fontsize=8);ax.set_xticks([0,1],["hop 1","hop 2"])
        ax.set_title(f"{split} / sample {index} / query {vocab[q]} / gold room{int(d['targets'][index])}",fontsize=11)
        for i in range(len(facts)):
            for j in range(2):ax.text(j,i,format(weights[i,j],".3g"),ha="center",va="center",fontsize=7,color="white" if weights[i,j]>.6 else "#173142")
            if int(keys[i]) in [q,obj]:ax.add_patch(N.Rectangle((-.5,i-.5),2,1,fill=False,edgecolor=N.ORANGE,linewidth=1.6))
        probs=softmax(p["logits"][0]);pred=choose(p["logits"][0])
        N.bars(axes[1,col],probs,f"Predicted room{pred}; p(gold)={probs[int(d['targets'][index])]:.6g}",[f"room{k}" for k in range(E)])
        axes[1,col].set_ylim(0,1.25);axes[1,col].tick_params(axis="x",labelrotation=30,labelsize=9)
    return fig

def reading_matched_caption(t,index=1):
    d=data(t,"reading","test");v=t["metadata"]["reading"]["vocabulary"]
    return f"同一筆 sample {index} 問 {v[int(d['queries'][index])]} 對應哪個房間，正解是 room{int(d['targets'][index])}。左側保留原始事實，右側加入干擾事實；兩邊都使用依 validation 選出的兩跳模型。橘框標示問題人物與其物件的兩列事實。上方逐格列出兩跳權重，下方是完整答案機率，標題保留實際預測與正解機率。"

def make_figures(t,out):
    manifest=[];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for j,family in enumerate(FAMILIES):
        if family not in t["config"]["families"]:continue
        save_plot(curve_figure(t,family),out,101+j*3,family+"-learning",family,
            "每個點都重新計算整份 train 與 valid 資料；實線是 train、虛線是 valid，星號是依 valid 平均交叉熵選出的 checkpoint。"+{"sequence":"右圖使用給定正確前文時的逐 token 準確率。","reading":"右圖是房間分類正確率。","spatial":"右圖是四種圖形的分類正確率。"}[family],manifest)
        save_plot(metrics_figure(t,family),out,102+j*3,family+"-evaluation",family,
            {'sequence': '各模型使用自己的最佳 validation checkpoint。所有 split 都列出同一套指標；序列另列完整生成序列的正確率與內容編輯距離，EOS 納入整串是否完全相同的判斷。', 'reading': '三個模型各用自己的最佳 validation checkpoint，比較每份資料的平均交叉熵與房間分類正確率；permuted 保留相同事實並改變順序，distractors 再加入干擾事實。', 'spatial': '兩個模型各用自己的最佳 validation checkpoint，比較平均交叉熵與圖形分類正確率；shifted 改變物件位置，low_contrast 降低同批影像的訊號強度。'}[family],manifest)
        save_plot(update_figure(t,family),out,103+j*3,family+"-updates",family,
            "橫軸逐步顯示實際更新，左圖沿用當步抽到的 minibatch。中圖是裁切前完整梯度的 L2 norm，右圖是乘上的裁切係數；同一家族模型共用保存的 minibatch 順序。",manifest)
        save_plot(motion_figure(t,family),out,110+j,family+"-parameter-motion",family,
            "每列是一組具名參數，顏色是該 checkpoint 距離初始參數的 L2 距離。橫軸只顯示實際保存的 checkpoint；各面板色階分別標出自己的數值範圍。",manifest)
    if "sequence" in t["config"]["families"]:
        longsplit="length"+str(t["config"]["sequence"]["long_lengths"][0])
        cases=[("test",0),("test",1),(longsplit,0),("repeated",0)]
        save_sequence_tables(t,out,cases)
        for i,(split,index) in enumerate(cases):
            save_plot(sequence_case_figure(t,split,index),out,113+i,f"sequence-{split}-{index}","sequence",
                f"{split} 的第 {index} 筆，在 initial、best、last 三個時點使用同一個輸入。上排每步餵正確前文，下排接回自己剛產生的 token；每列標示 gold / predicted。下排只畫 active=true 的步驟，橘線框住實際輸出 EOS 的那列。顏色統一表示 0 到 1 的 attention weight。",manifest)
        save_plot(sequence_gradient_figure(t),out,117,"sequence-source-gradients","sequence",
            "同一筆 test sample 0，各位置的 source embedding 收到多少 loss 梯度，以 L2 norm 顯示。這些梯度來自當筆 teacher-forcing 交叉熵，配合相同時點的 loss 一起讀；CSV 與 probe 另保留每一維原值。",manifest)
    if "reading" in t["config"]["families"]:
        for i,split in enumerate(["test","permuted","distractors"]):
            d=data(t,"reading",split);v=t["metadata"]["reading"]["vocabulary"]
            caption=f"{split} 的 sample 0 問 {v[int(d['queries'][0])]} 最後對應哪個房間，正解是 room{int(d['targets'][0])}。上排每列對應實際保存的 fact，兩欄分別是第一、第二跳；下排列出每個房間各自的機率。"
            save_plot(reading_case_figure(t,split,0),out,118+i,"reading-"+split,"reading",caption,manifest)
        save_plot(reading_case_figure(t,"test",0,variants=True),out,121,"reading-variants","reading",
            "同一份 test sample 0，並排平均讀取、一跳與兩跳模型各自選中的 checkpoint。平均模型的每格權重相同；另兩個模型從 query 計算內容分數。直接對照上方讀到哪一列，再看下方答案分布。",manifest)
    if "reading" in t["config"]["families"]:
        save_plot(reading_matched_figure(t),out,128,"reading-matched-distractors","reading",reading_matched_caption(t),manifest)
    if "spatial" in t["config"]["families"]:
        for i,split in enumerate(["test","shifted","low_contrast"]):
            save_plot(spatial_case_figure(t,split,0),out,122+i,"spatial-"+split,"spatial",
                f"{split} 的 sample 0，在 initial、best、last 依序顯示原圖上的取樣範圍與實際 {t['config']['spatial']['crop']}×{t['config']['spatial']['crop']} crop。黃框由當筆 affine grid 的四角計算，下一排由同一張 grid 做雙線性取樣；圖上直接標出正解、預測與正解機率。",manifest)
        save_plot(spatial_examples_figure(t),out,125,"spatial-matched-examples","spatial",
            "同一批已保存的 test samples，從左到右依序是原圖、固定 crop、可學習 crop。兩個分類器都用各自 validation 選中的 checkpoint；每一列保留原樣本編號與實際預測。",manifest)
        save_plot(spatial_gradient_figure(t),out,126,"spatial-gradients","spatial",
            "同一筆 test sample 0 的 loss，如何回到原始像素與取樣後 crop。每一排三個時點共用色階，紅色是正梯度、藍色是負梯度；這些梯度可以對照當筆分類機率與 theta 的改變。",manifest)
        save_plot(spatial_translation_figure(t,out),out,127,"spatial-translations","spatial",
            "用最佳 checkpoint 對三份完整測試資料重新前向計算，畫出每張圖預測的水平與垂直位移。顏色是原始類別，座標範圍直接採模型的 translation_bound；完整座標、答案與實際物件中心另存 CSV。",manifest)
    N.write_json(out/"figure-manifest.json",manifest)
    return manifest

def show_family_figures(manifest,family,numbers=None):
    for f in manifest:
        if family in f["groups"] and (numbers is None or f["number"] in numbers):
            N.show_figures([f],[f["number"]])

def dataset_examples(t,family,split="test",indices=(0,1,2,3)):
    d=data(t,family,split);rows=[]
    for i in indices:
        if family=="sequence":
            rows.append({"sample":i,"task":"COPY" if int(d["tasks"][i])==0 else "REVERSE",
                "source":sequence_text(t,d["source"][i,:int(d["source_lengths"][i])]),
                "target":sequence_text(t,d["targets"][i,:int(d["target_lengths"][i])])})
        elif family=="reading":
            vocab=t["metadata"][family]["vocabulary"]
            for slot,(k,v) in enumerate(zip(d["keys"][i],d["values"][i])):
                rows.append({"sample":i,"query":vocab[int(d["queries"][i])],"target":f"room{d['targets'][i]}",
                    "slot":slot,"key":vocab[int(k)],"value":vocab[int(v)]})
        else:
            rows.append({"sample":i,"target":t["metadata"][family]["labels"][int(d["targets"][i])],
                "center_x":d["centers"][i,0],"center_y":d["centers"][i,1],
                "angle":d["angles"][i],"scale":d["scales"][i],"contrast":d["contrasts"][i]})
    return pd.DataFrame(rows)

def save_predictions_tables(t,out):
    inventory=[]
    for mid,m in t["models"].items():
        family=m["family"]
        for stage,splits in m["metrics"].items():
            for split in splits:
                d=data(t,family,split);p=predictions(t,mid,stage,split);rows=[]
                for i in range(len(d["targets"])):
                    if family=="sequence":
                        length=int(d["target_lengths"][i]);generated=int(p["greedy_lengths"][i])
                        rows.append({"sample":i,"task":int(d["tasks"][i]),
                            "source":sequence_text(t,d["source"][i,:int(d["source_lengths"][i])]),
                            "target":sequence_text(t,d["targets"][i,:length]),
                            "teacher_prediction":sequence_text(t,p["teacher_predictions"][i,:length]),
                            "greedy_prediction":sequence_text(t,p["greedy_tokens"][i,:generated]),
                            "greedy_length":generated,"eos_found":bool(p["greedy_eos_found"][i]),
                            "exact":bool(p["greedy_exact"][i]),"content_edits":int(p["greedy_content_edits"][i]),
                            "teacher_loss_sum":float(p["token_losses"][i,:length].sum()),"target_tokens":length})
                    else:
                        row={"sample":i,"target":int(d["targets"][i]),"prediction":int(p["predictions"][i]),
                            "loss":float(p["example_losses"][i])}
                        for k,v in enumerate(p["probabilities"][i]):row[f"p_class{k}"]=v
                        rows.append(row)
                put(out,f"{mid}-{stage}-{split}-predictions",pd.DataFrame(rows),inventory)
    N.write_json(Path(out)/"prediction-tables.json",inventory)
    return inventory
