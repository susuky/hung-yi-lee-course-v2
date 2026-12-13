"""Editable notebook computations for Structured Introduction2015."""
from pathlib import Path
from copy import deepcopy
import csv,json,math,itertools
import numpy as np
import structuredintro2015_examples as core
import ebm_examples

FIRST_DEFAULT=dict(translation_weights=[2,-1,1.5,.5,.25,-.5],
    summary_weights=[2,2,-.1,1,.5],ranking_weights=[1,.5,2],
    score_shift=100,ap_labels=[1,0,0,0,0,1,1,0],search_max_n=20,
    ebm=deepcopy(ebm_examples.DEFAULT))
SECOND_DEFAULT=dict(geometry_scale=1,geometry_epochs=20,reverse_examples=False,
    retained_scale=1,retained_epochs=20,ramp_eta=.1,
    vote_weights=[10,-1,-1],tag_prediction=["D","N","N","D","N"],
    saved_seed=11,saved_test_index=0,saved_method="exact_perceptron",saved_estimate="averaged")

def ranking_metrics(labels):
    ys=list(labels);P=sum(ys);N=len(ys)-P;hits=0;rows=[]
    for k,y in enumerate(ys,1):
        hits+=y;rows.append(dict(rank=k,relevant=y,relevant_so_far=hits,precision=hits/k,recall=hits/P if P else None))
    wins=sum(i<j for i,a in enumerate(ys) if a for j,b in enumerate(ys) if not b)
    return dict(labels=ys,positives=P,negatives=N,rows=rows,
        average_precision=sum(r["precision"] for r in rows if r["relevant"])/P if P else None,
        positive_negative_wins=wins,positive_negative_pairs=P*N,roc_area=wins/(P*N) if P*N else None)

def run_first(config):
    c=deepcopy(config)
    groups={k:fn() for k,fn in [("score_and_search_counts",core.score_and_search_counts)]}
    a=groups["score_and_search_counts"]
    for row in a["rows"]:
        row["shifted_scores"]=[s+c["score_shift"] for s in row["source_scores"]]
        row["shifted_probabilities"]=core.softmax(row["shifted_scores"])
    a["shift"]=c["score_shift"]
    groups["translation_features"]=core.translation_features(c["translation_weights"])
    groups["summary_subsets"]=core.summary_subsets(c["summary_weights"])
    groups["ranking_orders"]=core.ranking_orders(c["ranking_weights"])
    groups["ap_original_order"]=ranking_metrics(c["ap_labels"])
    groups["ap_reverse_order"]=ranking_metrics(c["ap_labels"][::-1])
    groups["search_growth"]=[dict(n=n,subsets=2**n,permutations=math.factorial(n),
        log10_subsets=n*math.log10(2),log10_permutations=math.lgamma(n+1)/math.log(10)) for n in range(1,c["search_max_n"]+1)]
    groups.update(ebm_examples.run(c["ebm"])["groups"])
    return dict(config=c,groups=groups)

def proof_rows(run,u,delta,r2):
    rows=[]
    for row in run["updates"]:
        k=row["update"];w=row["weight_after"];n2=core.norm2(w)
        rows.append(dict(update=k,weight=w,projection=core.dot(u,w),projection_lower=k*delta,
            squared_norm=n2,squared_norm_upper=k*r2,
            cosine=core.dot(u,w)/math.sqrt(n2) if n2 else None,
            cosine_lower=math.sqrt(k)*delta/math.sqrt(r2)))
    return rows

def current_tags(pred):
    base=core.trigram_feature_update();words=base["words"];gold=base["gold_tags"]
    def counts(tags):
        out={};pad=["NULL","NULL"]+list(tags)
        for i,(word,tag) in enumerate(zip(words,tags)):
            for f in ["T:"+"/".join(pad[i:i+3]),"E:"+tag+"/"+word]:out[f]=out.get(f,0)+1
        return out
    a,b=counts(gold),counts(pred);keys=sorted(set(a)|set(b))
    return dict(origin=base["origin"],words=words,gold_tags=gold,predicted_tags=list(pred),
        rows=[dict(feature=k,gold_count=a.get(k,0),predicted_count=b.get(k,0),update=a.get(k,0)-b.get(k,0)) for k in keys])

def saved_inference(root,c):
    directory=Path(root)/"experiments/output/structured-gibbs-2017"
    allrun=json.loads((directory/"results.json").read_text(encoding="utf-8"))
    summary=next(x for x in allrun["results"] if x["seed"]==c["saved_seed"])
    chosen=next(x for x in summary["runs"] if x["method"]==c["saved_method"])
    estimate=chosen if c["saved_method"]=="conditional_likelihood" else chosen["estimates"][c["saved_estimate"]]
    data=np.load(directory/f"data-s{c['saved_seed']}.npz")
    idx=c["saved_test_index"];xid=int(data["test_xid"][idx]);yid=int(data["test_yid"][idx])
    states=data["states"];edges=data["edges"];x=states[xid]
    f=np.column_stack([states@x,(states[:,edges[:,0]]*states[:,edges[:,1]]).sum(1),states.sum(1)]).astype(float)
    w=np.asarray(estimate["selected_weight"]);scores=f@w;logz=float(np.max(scores)+np.log(np.exp(scores-np.max(scores)).sum()))
    ps=np.exp(scores-logz);pred=int(scores.argmax());marginal=ps@((states+1)/2)
    allmetrics=[]
    for ss in allrun["results"]:
        for run in ss["runs"]:
            ests={"single":run} if run["method"]=="conditional_likelihood" else run["estimates"]
            for name,e in ests.items():
                allmetrics.append(dict(seed=ss["seed"],method=run["method"],estimate=name,
                    selected_epoch=e["selected_epoch"],weight=e["selected_weight"],**e["metrics"]["test"]))
    return dict(origin="Read saved structured-gibbs-2017 experiment; no training rerun",
        source_results=str(directory/"results.json"),source_checkpoint=chosen["file"],
        seed=c["saved_seed"],test_index=idx,method=c["saved_method"],estimate="single" if c["saved_method"]=="conditional_likelihood" else c["saved_estimate"],
        input_id=xid,gold_id=yid,prediction_id=pred,selected_epoch=estimate["selected_epoch"],weight=w.tolist(),
        input=x.tolist(),gold=states[yid].tolist(),prediction=states[pred].tolist(),edges=edges.tolist(),
        marginal_probability=marginal.tolist(),marginal_prediction=np.where(marginal>=.5,1,-1).tolist(),
        score=float(scores[pred]),log_normalizer=logz,nll_for_this_example=float(logz-scores[yid]),
        rows=[dict(state_id=i,state=st.tolist(),features=f[i].tolist(),score=float(scores[i]),probability=float(ps[i])) for i,st in enumerate(states)],
        saved_test_metrics=estimate["metrics"]["test"],all_saved_test_metrics=allmetrics)

def run_second(config,root):
    c=deepcopy(config)
    g=core.geometric_updates();ex=deepcopy(g["examples"])
    if c["reverse_examples"]:ex.reverse()
    sc=c["geometry_scale"];u=g["unit_separator"];delta=g["delta"]*sc;r2=g["within_input_R_squared"]*sc*sc
    run=core.run_perceptron(ex,epochs=c["geometry_epochs"],scale=sc)
    g.update(examples=ex,baseline=run,delta=delta,within_input_R_squared=r2,
        all_points_R_squared=g["all_points_R_squared"]*sc*sc,
        proof_bounds=proof_rows(run,u,delta,r2),
        scaled_by_two=core.run_perceptron(ex,epochs=c["geometry_epochs"],scale=2*sc),
        scaled_delta=2*delta,scaled_R_squared=4*r2)
    g["gold_wrong_differences"]=[]
    for i,e in enumerate(ex):
        for j,f in enumerate(e["features"]):
            if j!=e["gold"]:
                d=core.mul(sc,core.sub(e["features"][e["gold"]],f))
                g["gold_wrong_differences"].append(dict(example_index=i,wrong_index=j,difference=d,squared_norm=core.norm2(d),unit_separator_projection=core.dot(u,d)))
    points=[(i,j,core.mul(sc,f)) for i,e in enumerate(ex) for j,f in enumerate(e["features"])]
    g["all_pairs"]=[dict(left=[i,j],right=[k,l],squared_distance=core.norm2(core.sub(a,b))) for (i,j,a),(k,l,b) in itertools.combinations(points,2)]
    h=core.retained_angle_and_average();hs=c["retained_scale"]
    h["result"]=core.run_perceptron(h["examples"],epochs=c["retained_epochs"],scale=hs)
    h["delta"]=hs;h["R_squared"]=10*hs*hs
    h["angle_rows"]=proof_rows(h["result"],[1,0],hs,10*hs*hs)
    update=h["result"]["updates"]
    h["average_only_mistake_steps"]=[sum(x["weight_after"][j] for x in update)/len(update) for j in range(2)] if update else None
    vs=c["vote_weights"];votes=[1 if w>0 else 0 for w in vs];avg=sum(vs)/len(vs)
    h["separate_voted_example"].update(weights=[[w] for w in vs],votes=votes,vote_counts=[votes.count(0),votes.count(1)],
        voted_prediction=core.first_max([votes.count(0),votes.count(1)]),average_weight=[avg],average_scores=[0,avg],
        average_prediction=core.first_max([0,avg]))
    groups=dict(geometric_updates=g,retained_angle_and_average=h,zero_loss_ties=core.zero_loss_ties(),
        oracle_cross_term=core.oracle_cross_term(),trigram_feature_update=current_tags(c["tag_prediction"]),
        inseparable_first_pass=core.inseparable_first_pass(),multiclass_blocks=core.multiclass_blocks(),
        ramp_losses=core.ramp_losses(c["ramp_eta"]),saved_inference=saved_inference(root,c))
    return dict(config=c,groups=groups)

def to_value(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def export_tree(obj,path=()):
    if isinstance(obj,dict):
        for k,v in obj.items():yield from export_tree(v,path+(str(k),))
    elif isinstance(obj,(list,tuple)):
        for k,v in enumerate(obj):yield from export_tree(v,path+(str(k),))
    else:yield ["/".join(path),type(obj).__name__,"" if obj is None else obj]

def save_run(result,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"run_results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False,default=to_value),encoding="utf-8")
    files=[]
    for name,value in {"config":result["config"],**result["groups"]}.items():
        p=out/f"{name}-all-fields.csv"
        with p.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f);w.writerow(["path","type","value"]);w.writerows(export_tree(value))
        files.append(p.name)
        if isinstance(value,dict) and isinstance(value.get("rows"),list) and value["rows"]:
            p=out/f"{name}-table.csv";keys=list(value["rows"][0])
            with p.open("w",encoding="utf-8-sig",newline="") as f:
                w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
                for row in value["rows"]:
                    w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
            files.append(p.name)
    return files
