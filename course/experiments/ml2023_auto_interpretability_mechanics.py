"""Replay the released GPT-2 XL activations and saved GPT-4 simulations.
No API calls: the language-model inference is the authors' published archive.
New calculations include token-level scoring, sequence splits, lexical hypotheses,
and a fully specified three-token readout intervention.
"""
from pathlib import Path
import argparse, ast, json, re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/ml2023-auto-interpretability"
OFFICIAL = ROOT / "sources/code/ml2023-auto-interpretability/neuron-explainer/neuron_explainer"
NEURONS = [(14, 417), (25, 2602), (18, 3481), (16, 518), (13, 1352)]
LABELS = ["做對事情", "明喻", "錯字後方", "規律中斷", "all 的語境"]
DEFAULT = dict(focus=[14, 417], seed=2023, calibration_per_group=2,
               negation_lookback=4, normalization_max=4.0,
               affine_scale=2.0, affine_offset=2.0, readout_gain=1.0)
VARIANT = dict(focus=[13, 1352], seed=2718, calibration_per_group=1,
               negation_lookback=2, normalization_max=2.0,
               affine_scale=.75, affine_offset=1.0, readout_gain=.5)

def dump(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def correlation(actual, predicted, weights=None):
    x, y = np.asarray(actual, float), np.asarray(predicted, float)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    if np.ptp(x[w>0]) == 0 or np.ptp(y[w>0]) == 0:
        return None
    xc, yc = x - np.sum(w*x), y - np.sum(w*y)
    denominator = np.sqrt(np.sum(w*xc*xc)*np.sum(w*yc*yc))
    return float(np.sum(w*xc*yc)/denominator) if denominator > 0 else None

def metrics(actual, predicted):
    x, y = np.asarray(actual, float), np.asarray(predicted, float)
    error = x-y
    mse = float(np.mean(error**2))
    centered = float(np.mean((x-x.mean())**2))
    zero = float(np.mean(x*x))
    return dict(n=len(x), correlation=correlation(x,y), mse=mse,
                mae=float(np.mean(np.abs(error))),
                centered_r2=1-mse/centered if centered else None,
                official_zero_baseline_r2=1-mse/zero if zero else None)

def linear_fit(x, y):
    x, y = np.asarray(x,float), np.asarray(y,float)
    dx = x-x.mean()
    slope = float(np.dot(dx,y-y.mean())/np.dot(dx,dx)) if np.dot(dx,dx)>0 else 0.
    return slope, float(y.mean()-slope*x.mean())

def normalize(values, maximum):
    x = np.asarray(values,float)
    return np.minimum(10,np.floor(10*np.maximum(0,x)/maximum)).astype(int).tolist() if maximum>0 else [0]*len(x)

def load_neuron(layer, neuron):
    raw = json.loads((DATA/f"collated-activations/{layer}/{neuron}.json").read_text(encoding="utf-8"))
    saved = json.loads((DATA/f"explanations/{layer}/{neuron}.jsonl").read_text(encoding="utf-8"))["scored_explanations"][0]
    records = []
    groups = {"top":"most_positive_activation_records", "random":"random_sample"}
    for i, s in enumerate(saved["scored_simulation"]["scored_sequence_simulations"]):
        sim = s["simulation"]
        matches = [(name,j) for name,key in groups.items() for j,r in enumerate(raw[key])
                   if r["tokens"] == sim["tokens"]]
        group, source_index = matches[0]
        records.append(dict(index=i, group=group, source_index=source_index,
            tokens=sim["tokens"], actual=s["true_activations"], predicted=sim["expected_activations"],
            distribution_values=sim["distribution_values"],
            distribution_probabilities=sim["distribution_probabilities"],
            saved_correlation=s["ev_correlation_score"]))
    return dict(layer=layer, neuron=neuron, id=f"{layer}/{neuron}", raw=raw,
                explanation=saved["explanation"].strip(), saved=saved["scored_simulation"], records=records)

def flatten(records, field):
    return np.asarray([v for r in records for v in r[field]],float)

def archive_summary(bundle):
    records = bundle["records"]
    x,y = flatten(records,"actual"),flatten(records,"predicted")
    slices = {}
    for group in ["top","random"]:
        selected = [r for r in records if r["group"]==group]
        slices[group] = dict(sequences=len(selected), source_indices=[r["source_index"] for r in selected],
                             **metrics(flatten(selected,"actual"),flatten(selected,"predicted")))
    sequence_scores = [metrics(r["actual"],r["predicted"]) for r in records]
    all_distribution = [(v,p,e,t) for r in records for v,p,e,t in zip(
        r["distribution_values"],r["distribution_probabilities"],r["predicted"],r["tokens"])]
    nonempty = [(v,p,e,t) for v,p,e,t in all_distribution if v]
    ev_errors = [abs(float(np.dot(v,p))-e) for v,p,e,t in nonempty]
    probability_errors = [abs(sum(p)-1) for v,p,e,t in nonempty]
    empty = [dict(sequence=r["index"],position=j,token=r["tokens"][j],
                  actual=r["actual"][j],predicted=r["predicted"][j])
             for r in records for j,v in enumerate(r["distribution_values"]) if not v]
    return dict(id=bundle["id"], explanation=bundle["explanation"],
                saved_score=bundle["saved"]["ev_correlation_score"],
                saved_zero_baseline_r2=bundle["saved"]["rsquared_score"],
                combined=metrics(x,y), slices=slices,
                sequence_mean_correlation=float(np.mean([m["correlation"] for m in sequence_scores])),
                sequences=[dict(index=r["index"],group=r["group"],source_index=r["source_index"],**m)
                           for r,m in zip(records,sequence_scores)],
                expected_value_check=dict(nonempty=len(nonempty),empty=len(empty),
                    max_abs_ev_error=max(ev_errors),max_probability_sum_error=max(probability_errors)),
                empty_distribution_tokens=empty)

def token_window(bundle, record_index=0, radius=6):
    r=bundle["records"][record_index]
    peak=int(np.argmax(r["actual"]))
    left,right=max(0,peak-radius),min(len(r["tokens"]),peak+radius+1)
    return dict(neuron=bundle["id"],sequence=record_index,group=r["group"],
                source_index=r["source_index"],peak=peak,
                context="".join(r["tokens"][left:right]),
                rows=[dict(position=j,token=r["tokens"][j],actual=r["actual"][j],
                           predicted=r["predicted"][j]) for j in range(left,right)])

def normalization_example(maximum):
    values=[-.2,0.,.2,1.9,2.,4.,5.]
    return dict(raw=values,maximum=maximum,normalized=normalize(values,maximum))

def expected_value_example(bundle):
    r=bundle["records"][0]
    j=int(np.argmax(r["actual"]))
    values=r["distribution_values"][j]
    probs=r["distribution_probabilities"][j]
    toy_values=[0,5,10]
    unnormalized=[.20,.15,.15]
    mass=sum(unnormalized)
    conditional=[p/mass for p in unnormalized]
    return dict(toy=dict(values=toy_values,raw_mass=unnormalized,retained_mass=mass,
                         conditional=conditional,expected=float(np.dot(toy_values,conditional)),
                         argmax=toy_values[int(np.argmax(conditional))]),
                actual=dict(neuron=bundle["id"],record=0,position=j,token=r["tokens"][j],
                            values=values,probabilities=probs,expected=float(np.dot(values,probs)),
                            saved=r["predicted"][j],
                            argmax=values[int(np.argmax(probs))] if values else None))

def mixture_curve(bundle):
    r=bundle["records"]
    top=[x for x in r if x["group"]=="top"]
    random=[x for x in r if x["group"]=="random"]
    xt,yt=flatten(top,"actual"),flatten(top,"predicted")
    xr,yr=flatten(random,"actual"),flatten(random,"predicted")
    x,y=np.r_[xt,xr],np.r_[yt,yr]
    points=[]
    for wt in np.linspace(0,1,21):
        w=np.r_[np.full(len(xt),wt/len(xt)),np.full(len(xr),(1-wt)/len(xr))]
        points.append(dict(top_weight=float(wt),correlation=correlation(x,y,w)))
    return dict(neuron=bundle["id"],top_tokens=len(xt),random_tokens=len(xr),
                original_top_weight=len(xt)/len(x),original_correlation=correlation(x,y),points=points)

def calibration(bundle, seed, per_group):
    rng=np.random.default_rng(seed)
    fit_indices=[]
    for g in ["top","random"]:
        choices=[r["index"] for r in bundle["records"] if r["group"]==g]
        fit_indices.extend(int(v) for v in rng.permutation(choices)[:per_group])
    fit_indices=sorted(fit_indices)
    fitting=[r for r in bundle["records"] if r["index"] in fit_indices]
    heldout=[r for r in bundle["records"] if r["index"] not in fit_indices]
    xf,yf=flatten(fitting,"predicted"),flatten(fitting,"actual")
    xt,yt=flatten(heldout,"predicted"),flatten(heldout,"actual")
    a,b=linear_fit(xf,yf)
    yp=a*xt+b
    mean=float(yf.mean())
    return dict(neuron=bundle["id"],seed=seed,per_group=per_group,
                fit_indices=fit_indices,heldout_indices=[r["index"] for r in heldout],
                fit_n=len(xf),heldout_n=len(xt),slope=a,intercept=b,fit_mean=mean,
                fit_raw=metrics(yf,xf),fit_calibrated=metrics(yf,a*xf+b),
                heldout_raw=metrics(yt,xt),heldout_calibrated=metrics(yt,yp),
                heldout_mean_baseline=metrics(yt,np.full(len(yt),mean)),
                arrays=dict(actual=yt.tolist(),predicted=xt.tolist(),calibrated=yp.tolist(),
                            source_sequence=[r["index"] for r in heldout for _ in r["tokens"]]))

def lexical_features(tokens, rule, lookback):
    result=[]
    prefix=""
    for token in tokens:
        prefix+=token
        is_all=token.strip().lower()=="all"
        if rule=="all":
            active=is_all
        elif rule=="adjacent":
            active=is_all and bool(re.search(r"(?:\bnot|n't)\s+all$",prefix,re.I))
        elif rule=="nearby":
            previous=re.findall(r"[a-z]+(?:'[a-z]+)?",prefix.lower())[:-1][-lookback:]
            active=is_all and any(w=="not" or w.endswith("n't") for w in previous)
        else:
            raise ValueError(rule)
        result.append(float(active))
    return result

def lexical_hypotheses(bundle, lookback):
    # Original example split: five top records 0,4,8,12,16 for explaining.
    train_indices=list(range(0,20,4))
    train=[bundle["raw"]["most_positive_activation_records"][i] for i in train_indices]
    heldout=bundle["records"]
    ytrain=np.array([a for r in train for a in r["activations"]])
    yvalid=flatten(heldout,"actual")
    used={"top":set(train_indices),"random":set()}
    for r in heldout:
        used[r["group"]].add(r["source_index"])
    diagnostic=[]
    for group,key in [("top","most_positive_activation_records"),("random","random_sample")]:
        for i,r in enumerate(bundle["raw"][key]):
            if i not in used[group]:
                diagnostic.append(dict(group=group,source_index=i,tokens=r["tokens"],actual=r["activations"]))
    ydiagnostic=flatten(diagnostic,"actual")
    results=[]
    for rule in ["all","adjacent","nearby"]:
        ftrain=np.array([a for r in train for a in lexical_features(r["tokens"],rule,lookback)])
        fvalid=np.array([a for r in heldout for a in lexical_features(r["tokens"],rule,lookback)])
        a,b=linear_fit(ftrain,ytrain)
        fdiag=np.array([a for r in diagnostic for a in lexical_features(r["tokens"],rule,lookback)])
        pred=a*fvalid+b
        results.append(dict(rule=rule,slope=a,intercept=b,train_active=int(ftrain.sum()),
                            validation_active=int(fvalid.sum()),train=metrics(ytrain,a*ftrain+b),
                            validation=metrics(yvalid,pred),predicted=pred.tolist(),
                            diagnostic_active=int(fdiag.sum()),
                            diagnostic=metrics(ydiagnostic,a*fdiag+b)))
    # Every 'all' occurrence in the released top50 + random50, kept with source indices.
    cases=[]
    for group,key in [("top","most_positive_activation_records"),("random","random_sample")]:
        for i,r in enumerate(bundle["raw"][key]):
            flags={rule:lexical_features(r["tokens"],rule,lookback) for rule in ["all","adjacent","nearby"]}
            for j,t in enumerate(r["tokens"]):
                if t.strip().lower()=="all":
                    cases.append(dict(group=group,source_index=i,position=j,token=t,
                        actual=r["activations"][j],
                        context="".join(r["tokens"][max(0,j-8):j+5]),
                        active={rule:int(values[j]) for rule,values in flags.items()}))
    return dict(neuron=bundle["id"],lookback=lookback,training_top_indices=train_indices,
                train_tokens=len(ytrain),validation_tokens=len(yvalid),
                diagnostic_tokens=len(ydiagnostic),
                diagnostic_sequences=[dict(group=r["group"],source_index=r["source_index"],n=len(r["tokens"])) for r in diagnostic],
                rules=results,cases=cases)

def correlation_demo():
    true=[[0,1],[10,11]]
    pred=[[10,11],[0,1]]
    x,y=np.ravel(true),np.ravel(pred)
    return dict(actual=true,predicted=pred,
                each=[correlation(a,b) for a,b in zip(true,pred)],
                flattened=correlation(x,y),mean_per_sequence=1.,
                positive_affine=correlation(x,3*x+7),
                negative_affine=correlation(x,-3*x+7),
                constant=correlation(x,np.ones(len(x))))

def softmax(z):
    z=np.asarray(z,float);e=np.exp(z-z.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

def js_divergence(p,q):
    p,q=np.asarray(p,float),np.asarray(q,float);mid=(p+q)/2
    value = .5*np.sum(p*np.log(p/mid),axis=-1)+.5*np.sum(q*np.log(q/mid),axis=-1)
    return np.maximum(0,value)  # Equal distributions can leave tiny negative floating-point residue.

def intervention(scale,offset,gain):
    a=np.arange(0,4.01,.5)
    sim=scale*a+offset
    train=np.arange(0,len(a),2)
    test=np.arange(1,len(a),2)
    slope,intercept=linear_fit(sim[train],a[train])
    original=a[test];mean=float(a[train].mean())
    values=dict(original=original,raw_simulator=sim[test],
                calibrated=slope*sim[test]+intercept,mean_replacement=np.full(len(test),mean))
    def readout(v):
        return softmax(gain*np.c_[v-2,np.zeros(len(v)),1-v])
    probabilities={k:readout(v) for k,v in values.items()}
    divergences={k:js_divergence(probabilities["original"],p) for k,p in probabilities.items()}
    denominator=float(divergences["mean_replacement"].mean())
    scores={k:1-float(d.mean())/denominator for k,d in divergences.items()}
    return dict(scale=scale,offset=offset,gain=gain,train_indices=train.tolist(),test_indices=test.tolist(),
                calibration_slope=slope,calibration_intercept=intercept,mean=mean,
                values={k:v.tolist() for k,v in values.items()},
                probabilities={k:v.tolist() for k,v in probabilities.items()},
                mean_jsd={k:float(v.mean()) for k,v in divergences.items()},ablation_score=scores,
                raw_correlation=correlation(original,sim[test]),
                calibrated_correlation=correlation(original,values["calibrated"]))

def direction_demo():
    signal=np.array([0,1,2,3,4,5.])
    nuisance=np.array([-4,4,-4,4,-4,4.])
    neurons=np.c_[signal+nuisance,signal-nuisance]
    direction=neurons @ np.array([.5,.5])
    return dict(signal=signal.tolist(),nuisance=nuisance.tolist(),neurons=neurons.tolist(),
                direction=direction.tolist(),correlations=[correlation(signal,neurons[:,i]) for i in range(2)],
                direction_correlation=correlation(signal,direction))

def original_functions():
    """Run adopted pure functions from the downloaded source, with their real AST bodies."""
    namespace={"np":np,"math":__import__("math"),"Sequence":list,"OrderedDict":__import__("collections").OrderedDict,
               "VALID_ACTIVATION_TOKENS":set(str(i) for i in range(11))}
    wanted={
        "explanations/scoring.py":["correlation_score"],
        "activations/activation_records.py":["relu","normalize_activations"],
        "explanations/simulator.py":["parse_top_logprobs","compute_expected_value",
                                    "compute_predicted_activation_stats_for_token"],
    }
    ranges=[]
    for rel,names in wanted.items():
        path=OFFICIAL/rel;tree=ast.parse(path.read_text(encoding="utf-8"))
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        module=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0)]+nodes,type_ignores=[])
        exec(compile(ast.fix_missing_locations(module),str(path),"exec"),namespace)
        ranges.extend(dict(file=str(path.relative_to(ROOT)).replace("\\","/"),
                           function=n.name,start=n.lineno,end=n.end_lineno) for n in nodes)
    return namespace,ranges

def run(config=None,output=None):
    cfg=DEFAULT.copy();cfg.update(config or {})
    bundles=[load_neuron(*pair) for pair in NEURONS]
    focus=next(b for b in bundles if [b["layer"],b["neuron"]]==list(cfg["focus"]))
    summaries=[archive_summary(b) for b in bundles]
    original,ranges=original_functions()
    checks=[]
    for b,s in zip(bundles,summaries):
        score=float(original["correlation_score"](flatten(b["records"],"actual"),flatten(b["records"],"predicted")))
        checks.append(dict(neuron=b["id"],official_function_score=score,
                           archived_score=s["saved_score"],our_score=s["combined"]["correlation"]))
    raw_probs={"0":np.log(.2),"5":np.log(.15),"10":np.log(.15),"unknown":np.log(.5)}
    parsed,ev=original["compute_predicted_activation_stats_for_token"](raw_probs)
    result=dict(config=cfg,source_inference="Authors' released GPT-2 XL activations and GPT-4 simulations; no new API inference",
        summaries=summaries,focus_window=token_window(focus),
        missed_peak_window=token_window(focus,1),
        normalization=normalization_example(cfg["normalization_max"]),
        expected_value=expected_value_example(focus),
        mixture=mixture_curve(focus),
        calibration=calibration(focus,cfg["seed"],cfg["calibration_per_group"]),
        lexical=lexical_hypotheses(bundles[-1],cfg["negation_lookback"]),
        correlation=correlation_demo(),
        intervention=intervention(cfg["affine_scale"],cfg["affine_offset"],cfg["readout_gain"]),
        direction=direction_demo(),
        original_code_replay=dict(function_ranges=ranges,correlation=checks,
            normalization=original["normalize_activations"](normalization_example(1)["raw"],cfg["normalization_max"]),
            toy_probabilities=dict(parsed),toy_expected_value=float(ev)))
    if output:
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        dump(result,output/"results.json")
        # CSV-style token records are readable without opening the nested source JSON.
        import csv
        with (output/"scored-tokens.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f);w.writerow(["neuron","sequence","group","source_index","token_index","token","actual","predicted","distribution_present"])
            for b in bundles:
                for r in b["records"]:
                    for j,t in enumerate(r["tokens"]):
                        w.writerow([b["id"],r["index"],r["group"],r["source_index"],j,t,r["actual"][j],
                                    r["predicted"][j],bool(r["distribution_values"][j])])
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--variant",action="store_true")
    p.add_argument("--output",default="experiments/output/ml2023-auto-interpretability/cli-default")
    args=p.parse_args();res=run(VARIANT if args.variant else DEFAULT,ROOT/args.output)
    print(json.dumps({k:res[k] for k in ["config","normalization","correlation","intervention"]},ensure_ascii=False))
