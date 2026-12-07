"""Editable computations and complete tables for the Sequence (1) notebooks."""
from pathlib import Path
from itertools import product
from copy import deepcopy
import csv,html,json
import numpy as np
from IPython.display import display,HTML,Image
import sequence_core as sc

DEFAULT_CHAIN=dict(tokens=[0,1,0],gold=[0,0,1],second_tokens=[1,0,1],second_gold=[1,0,1],
    labels=2,vocabulary=2,weight_scale=1.,transition_bonus=0.,learning_rate=.2,l2=.3,
    C=2.,loss_scale=1.,perceptron_epochs=3,
    initial_weights=[.3,-.2,-.1,.4,.15,-.25,.35,.05,.2,-.1,-.05,.1])
CUSTOM_CHAIN=dict(tokens=[1,0,1,1],gold=[1,0,1,0],second_tokens=[0,1,0],second_gold=[0,1,1],
    labels=2,vocabulary=2,weight_scale=.6,transition_bonus=.2,learning_rate=.1,l2=.15,
    C=.75,loss_scale=.5,perceptron_epochs=4,
    initial_weights=[.3,-.2,-.1,.4,.15,-.25,.35,.05,.2,-.1,-.05,.1])

def run_chain(config):
    c=deepcopy(config);k=c["labels"];f=c["vocabulary"]
    X=sc.onehot(c["tokens"],f);y=np.asarray(c["gold"],int)
    X2=sc.onehot(c["second_tokens"],f);y2=np.asarray(c["second_gold"],int)
    assert len(X)==len(y) and len(X2)==len(y2),"每個輸入位置都要有一個正解標籤"
    w=np.asarray(c["initial_weights"],float)*c["weight_scale"]
    em,tr,st,en=sc.unpack(w,k,f);tr=tr.copy()+c["transition_bonus"]*np.eye(k);w=sc.pack(em,tr,st,en)
    u,a,s,e=sc.scores_from_weights(X,w,k);enumeration=sc.enumerate_chain(u,a,s,e)
    paths=enumeration["paths"];features=np.array([sc.feature_map(X,p,k) for p in paths])
    fg=sc.feature_map(X,y,k);fb=sc.forward_backward(u,a,s,e)
    nll,grad,_=sc.crf_nll_gradient(X,y,w,k)
    expected=sc.expected_features(X,fb);centred=features-expected
    hessian=centred.T@(enumeration["probabilities"][:,None]*centred)
    eta=c["learning_rate"];after=w-eta*(grad+c["l2"]*w)
    after_enum=sc.enumerate_chain(*sc.scores_from_weights(X,after,k))
    after_nll=sc.crf_nll_gradient(X,y,after,k)[0]
    pred=sc.viterbi(u,a,s,e);pd=fg-sc.feature_map(X,pred["path"],k)
    pv=w+eta*pd
    hv,hg,oracle=sc.structured_hinge(X,y,w,k,c["l2"],c["loss_scale"])
    losses=np.array([sc.hamming(y,p)*c["loss_scale"] for p in paths])
    aug=enumeration["scores"]+losses
    hfd=sc.five_point_gradient(lambda q:sc.structured_hinge(X,y,q,k,c["l2"],c["loss_scale"])[0],w)
    examples=[(X,y),(X2,y2)]
    aw=np.zeros_like(w);total=np.zeros_like(w);trace=[];seen=0
    for epoch in range(c["perceptron_epochs"]):
        for index,(xx,yy) in enumerate(examples):
            before=aw.copy();prediction=sc.viterbi(*sc.scores_from_weights(xx,aw,k))
            direction=sc.feature_map(xx,yy,k)-sc.feature_map(xx,prediction["path"],k)
            aw=aw+eta*direction;seen+=1;total+=aw
            trace.append(dict(epoch=epoch+1,example=index+1,prediction=prediction["path"],gold=yy,
                direction=direction,w_before=before,w_after=aw.copy(),average_after=total/seen))
    A,b,records=sc.make_constraints(examples,k,c["loss_scale"]);d=len(w)
    qp=sc.solve_qp(A,b,d,len(examples),c["C"])
    cp=sc.cutting_plane(examples,k,c["C"],loss_scale=c["loss_scale"])
    blocks=[[j for j,r in enumerate(records) if r["example"]==i] for i in range(len(examples))]
    A1=[];b1=[];tuples=[]
    for choice in product(*blocks):
        A1.append(np.r_[A[list(choice),:d].mean(axis=0),1.])
        b1.append(float(b[list(choice)].mean()));tuples.append(list(choice))
    one=sc.solve_qp(A1,b1,d,1,c["C"])
    dynamic=dict(
        chain=dict(X=X,gold=y,w=w,unary=u,transition=a,start=s,end=e,paths=paths,
            features=features,gold_features=fg,scores=enumeration["scores"],
            probabilities=enumeration["probabilities"],logZ=enumeration["logZ"],
            viterbi=pred,greedy=sc.greedy(u,a,s,e)),
        probability=dict(**fb,expected_features=expected,observed_features=fg,
            nll=nll,nll_gradient=grad,log_likelihood_gradient=-grad,
            finite_difference=sc.five_point_gradient(lambda q:sc.crf_nll_gradient(X,y,q,k)[0],w),
            hessian=hessian,eigenvalues=np.linalg.eigvalsh(hessian)),
        crf_step=dict(learning_rate=eta,l2=c["l2"],regularized_gradient=grad+c["l2"]*w,
            w_before=w,w_after=after,nll_before=nll,nll_after=after_nll,
            regularized_objective_before=nll+.5*c["l2"]*float(w@w),
            regularized_objective_after=after_nll+.5*c["l2"]*float(after@after),
            paths=paths,probabilities_before=enumeration["probabilities"],
            probabilities_after=after_enum["probabilities"]),
        perceptron=dict(direction=pd,w_after_one_step=pv,trace=trace,
            last_w=aw,averaged_w=total/seen,presentation_count=seen),
        svm=dict(objective=hv,subgradient=hg,finite_difference=hfd,oracle=oracle,
            candidate_losses=losses,augmented_scores=aug,
            top_two_augmented_gap=float(np.sort(aug)[-1]-np.sort(aug)[-2]),
            w_after=w-eta*hg,ordinary_prediction=pred["path"],gold=y,
            actual_loss=sc.hamming(y,pred["path"])*c["loss_scale"],
            hinge_without_regularizer=float(np.max(aug)-w@fg)),
        quadratic_program=dict(A=A,b=b,constraints=records,full=qp,cutting_plane=cp,
            one_slack_A=A1,one_slack_b=b1,one_slack_tuples=tuples,one_slack=one,
            average_individual_slack=float(qp["xi"].mean())))
    return dict(config=c,groups=dynamic)

def leaf_rows(value,path=""):
    value=sc.jsonable(value)
    if isinstance(value,dict):
        for key,item in value.items():yield from leaf_rows(item,path+"."+key if path else key)
    elif isinstance(value,list):
        for index,item in enumerate(value):yield from leaf_rows(item,f"{path}[{index}]")
    else:yield {"field":path,"value":value}

def pretty(value):
    if isinstance(value,float):return format(value,".12g")
    return str(value)

def table_html(rows,columns=None):
    rows=list(rows)
    if columns is None:columns=list(rows[0]) if rows else []
    head="".join("<th>"+html.escape(str(c))+"</th>" for c in columns)
    body="".join("<tr>"+"".join("<td>"+html.escape(pretty(r.get(c,"")))+"</td>" for c in columns)+"</tr>" for r in rows)
    return '<div style="overflow-x:auto"><table style="border-collapse:collapse;text-align:left"><thead><tr>'+head+"</tr></thead><tbody>"+body+"</tbody></table></div>"

def show_table(rows,title="",columns=None):
    prefix="<h4>"+html.escape(title)+"</h4>" if title else ""
    display(HTML(prefix+table_html(rows,columns)))

def export_table(rows,path,columns=None):
    rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if columns is None:columns=list(rows[0]) if rows else []
    with path.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    return path

def show_complete(value,name,output_dir,opened=False):
    rows=list(leaf_rows(value));path=export_table(rows,Path(output_dir)/(name+".csv"),["field","value"])
    display(HTML("<details"+(" open" if opened else "")+"><summary>"+html.escape(name)+f"：完整 {len(rows)} 項</summary>"+table_html(rows)+"</details>"))
    print("CSV:",path.name)
    return path

def show_group(group,output_dir):
    # Every original and newly calculated field remains in the notebook and CSV.
    rows=[dict(item="原稿頁次",value=", ".join(map(str,group["lecture_pdf_pages"]))),
          dict(item="數例來源",value=group["origin"])]
    show_table(rows)
    show_complete(group["inputs"],group["id"]+"-inputs",output_dir)
    show_complete(group["outputs"],group["id"]+"-outputs",output_dir,opened=True)

def show_figure(path):
    display(Image(filename=str(path)))

def parameter_names(labels,feature_names):
    return ([f"E[{label},{feature}]" for label in labels for feature in feature_names]+
        [f"T[{a},{b}]" for a in labels for b in labels]+
        [f"START[{a}]" for a in labels]+[f"END[{a}]" for a in labels])

def saved_metrics(training_dir):
    p=Path(training_dir);data=json.loads((p/"results.json").read_text(encoding="utf-8"));rows=[]
    for model in data["models"]:
        for split,metrics in model["metrics"]["best"].items():
            rows.append(dict(model=model["name"],dataset=model["dataset"],kind=model["kind"],
                features=model["feature_key"],split=split,
                selected_step=model.get("best_step",""),smoothing=model.get("best_smoothing",""),
                **metrics))
    return data,rows

def saved_probe(training_dir,model_name,test_index=0,stage="best"):
    base=Path(training_dir);summary=json.loads((base/"results.json").read_text(encoding="utf-8"))
    model=next(m for m in summary["models"] if m["name"]==model_name)
    directory=base/model["directory"]
    meta=json.loads((base/f"dataset-{model['dataset']}.json").read_text(encoding="utf-8"))
    with np.load(base/f"dataset-{model['dataset']}.npz") as data:
        length=int(data["test__lengths"][test_index])
        X=data["test__"+model["feature_key"]][test_index,:length].copy()
        gold=data["test__y"][test_index,:length].copy()
        unknown=data["test__unknown"][test_index,:length].copy()
        word_ids=data["test__word_ids"][test_index,:length].copy()
    with np.load(directory/"stages.npz") as data:
        w=data[stage+"__w"].copy()
        saved_path=data[stage+"__test__paths"][test_index,:length].copy()
        saved_score=float(data[stage+"__test__path_scores"][test_index])
        saved_logz=float(data[stage+"__test__logZ"][test_index])
    labels=meta["label_names"];k=len(labels)
    feature_names=meta.get("rich_features" if model["feature_key"]=="X_rich" else "word_features",
        [f"feature {j}" for j in range(X.shape[1])])
    sequences=meta["splits"]["test"].get("sequences")
    tokens=sequences[test_index]["tokens"] if sequences else [str(int(j)) for j in word_ids]
    u,a,s,e=sc.scores_from_weights(X,w,k);v=sc.viterbi(u,a,s,e);fb=sc.forward_backward(u,a,s,e)
    nll,gradient,_=sc.crf_nll_gradient(X,gold,w,k)
    hv,hg,oracle=sc.structured_hinge(X,gold,w,k)
    names=parameter_names(labels,feature_names)
    observed=sc.feature_map(X,gold,k); expected=sc.expected_features(X,fb)
    weights=[dict(coordinate=j,parameter=names[j],weight=float(w[j]),
        observed=float(observed[j]),
        expected=float(expected[j]),
        nll_gradient=float(gradient[j]),hinge_subgradient=float(hg[j])) for j in range(len(w))]
    rows=[dict(position=t+1,token=tokens[t],gold=labels[int(gold[t])],
        prediction=labels[int(v["path"][t])],unknown=bool(unknown[t]),
        gold_marginal=float(fb["node_marginals"][t,gold[t]]),
        predicted_marginal=float(fb["node_marginals"][t,v["path"][t]]))
        for t in range(length)]
    return dict(model=model_name,kind=model["kind"],dataset=model["dataset"],stage=stage,
        index=test_index,length=length,labels=labels,tokens=tokens,feature_names=feature_names,
        tokens_table=rows,weights_table=weights,input_features=X,gold=gold,w=w,
        viterbi=v,forward_backward=fb,unary=u,transition=a,start=s,end=e,
        nll=nll,hinge=hv,loss_augmented=oracle,
        saved_comparison=dict(path_equal=bool(np.array_equal(v["path"],saved_path)),
            score_difference=float(v["score"]-saved_score),
            logZ_difference=float(fb["logZ"]-saved_logz)),
        metrics=model["metrics"][stage]["test"])

def saved_update(training_dir,model_name,step_index=0):
    base=Path(training_dir);summary=json.loads((base/"results.json").read_text(encoding="utf-8"))
    model=next(m for m in summary["models"] if m["name"]==model_name)
    directory=base/model["directory"];meta=json.loads((base/f"dataset-{model['dataset']}.json").read_text(encoding="utf-8"))
    features=meta.get("rich_features" if model["feature_key"]=="X_rich" else "word_features",
        [f"feature {j}" for j in range(model["features"])])
    names=parameter_names(meta["label_names"],features)
    with np.load(directory/"trace.npz") as tr:
        fields=["w_before","gradient","w_after","adam_m","adam_v"]
        values={key:tr[key][step_index].copy() for key in fields}
        info={key:sc.jsonable(tr[key][step_index]) for key in ["batch_ids","objective","data_loss","gradient_norm"]}
    rows=[dict(coordinate=j,parameter=names[j],**{key:float(value[j]) for key,value in values.items()})
        for j in range(len(names))]
    return dict(model=model_name,update=step_index+1,info=info,rows=rows)

def plot_live(run,part,output_dir):
    from sequence_figures import plt,heat,bars,paired,trellis,BLUE,ORANGE,TEAL
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);result=[];g=run["groups"];c=g["chain"];p=g["probability"]
    def save(slug,fig):
        fig.tight_layout(pad=1.4);path=out/(slug+".png");fig.savefig(path,dpi=150,bbox_inches="tight");plt.close(fig);result.append(path)
    labels=["".join(str(int(v)) for v in y) for y in c["paths"]]
    if part=="hmm-crf":
        fig,ax=plt.subplots(2,1,figsize=(11,7));bars(ax[0],labels,c["scores"],"Current configuration: complete path scores","score");bars(ax[1],labels,c["probabilities"],"Current configuration: path probabilities","probability");save("editable-paths",fig)
        fig,ax=plt.subplots(1,3,figsize=(13,4));lo=min(np.min(p["alpha"]),np.min(p["beta"]));hi=max(np.max(p["alpha"]),np.max(p["beta"]))
        heat(ax[0],p["alpha"],"Forward log alpha",vmin=lo,vmax=hi);heat(ax[1],p["beta"],"Backward log beta",vmin=lo,vmax=hi);heat(ax[2],p["node_marginals"],"Node probabilities",vmin=0,vmax=1);save("editable-forward-backward",fig)
        step=g["crf_step"];fig,ax=plt.subplots(2,1,figsize=(11,7));paired(ax[0],[str(j) for j in range(len(c["w"]))],p["observed_features"],p["expected_features"],"Observed and expected features",("gold","expected"));paired(ax[1],labels,step["probabilities_before"],step["probabilities_after"],"One regularized CRF update",("before","after"),"probability");save("editable-crf-update",fig)
    else:
        fig,ax=plt.subplots(2,1,figsize=(11,7));directions=np.array([-g["crf_step"]["regularized_gradient"],g["perceptron"]["direction"],-g["svm"]["subgradient"]]);m=float(np.max(np.abs(directions)));heat(ax[0],directions,"Current update directions",["CRF + L2","Perceptron","SVM + L2"],cmap="RdBu_r",vmin=-m,vmax=m)
        paired(ax[1],labels,c["scores"],g["svm"]["augmented_scores"],"Ordinary and loss-augmented scores",("ordinary","augmented"),"score");save("editable-updates",fig)
        q=g["quadratic_program"];trace=q["cutting_plane"]["trace"];fig,ax=plt.subplots(1,2,figsize=(12,4))
        ax[0].plot([r["step"] for r in trace],[r["solution"]["objective"] for r in trace],"o-",color=BLUE,label="working set")
        ax[0].axhline(q["full"]["objective"],color=ORANGE,ls="--",label="full QP");ax[0].set(xlabel="step",ylabel="objective",title="Add constraints and resolve");ax[0].legend(frameon=False)
        paired(ax[1],[str(j) for j in range(len(c["w"]))],q["full"]["w"],q["one_slack"]["w"],"n-slack and 1-slack",("n-slack","1-slack"),"weight");save("editable-cutting-plane",fig)
        fig,ax=plt.subplots(figsize=(12,5));weights=np.array([r["w_after"] for r in g["perceptron"]["trace"]]);m=float(np.max(np.abs(weights)));heat(ax,weights,"Every post-presentation Perceptron weight",cmap="RdBu_r",vmin=-m,vmax=m,fmt=".2f");save("editable-perceptron",fig)
    return result

def plot_saved(training_dir,probe,output_dir):
    from sequence_figures import plt,heat,bars,BLUE,ORANGE,TEAL
    base=Path(training_dir);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);figures=[]
    summary,metrics=saved_metrics(base)
    def save(slug,fig):
        fig.tight_layout(pad=1.4);path=out/(slug+".png");fig.savefig(path,dpi=150,bbox_inches="tight");plt.close(fig);figures.append(path)
    names=["synthetic-a100","synthetic-a050","synthetic-a000","pos-ewt"]
    active=[name for name in names if any(m["dataset"]==name for m in summary["models"])]
    fig,axs=plt.subplots(1,len(active),figsize=(5*len(active),4),squeeze=False)
    for ax,dataset in zip(axs[0],active):
        selected=[m for m in summary["models"] if m["dataset"]==dataset]
        labels=[m["name"].replace(dataset+"-","").replace("word-","") for m in selected]
        values=[m["metrics"]["best"]["test"]["pooled_token_error"]*100 for m in selected]
        bars(ax,labels,values,dataset,"test token error (%)");ax.tick_params(axis="x",labelrotation=30)
    common_max=max(float(m["metrics"]["best"]["test"]["pooled_token_error"])*100 for m in summary["models"])
    for ax in axs[0]:ax.set_ylim(0,max(1.,common_max*1.22))
    save("training-test-errors",fig)
    model=next(m for m in summary["models"] if m["name"]==probe["model"]);directory=base/model["directory"]
    cp=directory/"checkpoint-metrics.json"
    if cp.exists():
        records=json.loads(cp.read_text(encoding="utf-8"));fig,ax=plt.subplots(figsize=(10,4))
        for split,col in [("train",BLUE),("valid",ORANGE)]:ax.plot([r["step"] for r in records],[r[split]["pooled_token_error"]*100 for r in records],"o-",color=col,label=split)
        ax.set(xlabel="optimizer step",ylabel="pooled token error (%)",title=model["name"]);ax.legend(frameon=False);ax.grid(alpha=.18);save("selected-model-learning",fig)
    fig,ax=plt.subplots(figsize=(14,max(4,.4*probe["length"])))
    im=heat(ax,probe["forward_backward"]["node_marginals"],"Saved model: exact conditional node probabilities",probe["tokens"],probe["labels"],vmin=0,vmax=1)
    fig.colorbar(im,ax=ax,shrink=.8);save("saved-probe-marginals",fig)
    fig,ax=plt.subplots(figsize=(12,max(3,.25*probe["length"])))
    marks=np.array([probe["gold"],probe["viterbi"]["path"],probe["loss_augmented"]["path"]])
    im=heat(ax,marks,"Three complete label sequences",["gold","Viterbi","loss-augmented"],probe["tokens"],cmap="tab20",vmin=0,vmax=len(probe["labels"])-1,fmt=".0f")
    for label in ax.texts:
        x,y=label.get_position();label.set_text(probe["labels"][int(marks[int(round(y)),int(round(x))])])
    ax.tick_params(axis="x",labelrotation=35);save("saved-probe-paths",fig)
    return figures
