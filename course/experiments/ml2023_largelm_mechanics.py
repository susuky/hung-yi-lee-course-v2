"""Numerical companion to the 2023 large-model/data lecture.
Published measurements are labelled separately from handwritten mechanism examples.
"""
from pathlib import Path
import argparse, json, math, re
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def default_config():
    return {"budget_multiplier":1.0,"baseline_flops":5.76e23,
            "calibration_temperature":2.0,"calibration_bins":10,
            "repeat_count":8,"duplicate_window":4,"expert_capacity_factor":1.0}

def powerlaws():
    n=np.logspace(6,12,121);d=np.logspace(7,13,121)
    ln=(8.8e13/n)**.076;ld=(5.4e13/d)**.095
    return {"parameter_counts":n.tolist(),"token_counts":d.tolist(),
            "parameter_limited_nats":ln.tolist(),"data_limited_nats":ld.tolist(),
            "tenfold_parameter_loss_factor":float(10**(-.076)),
            "tenfold_data_loss_factor":float(10**(-.095)),
            "scope":"Two separate one-factor fits from Kaplan et al. 2020 Table1; the other resources are not the bottleneck."}

def scoring():
    size=np.linspace(0,4,81)
    gold=1/(1+np.exp(-(size-2)))
    nll=-np.log(gold)
    em=(gold>.5).astype(int)
    a=np.array([.9,.9,.9,.01]);b=np.array([.7,.7,.49,.49])
    def metrics(x):
        return {"gold_probabilities":x.tolist(),"correct":int((x>.5).sum()),
                "count":len(x),"mean_nll":float(-np.log(x).mean()),
                "perplexity":float(np.exp(-np.log(x).mean()))}
    return {"synthetic_scale":size.tolist(),"gold_probability":gold.tolist(),
            "nll":nll.tolist(),"greedy_exact_match":em.tolist(),
            "independent_10_token_success":(gold**10).tolist(),
            "models":{"A":metrics(a),"B":metrics(b)},
            "scope":"Synthetic binary next-token cases. Ten-token success assumes independent equal-probability token errors."}

def equal_count_bins(conf,truth,count):
    conf=np.asarray(conf,float);truth=np.asarray(truth,float)
    ix=np.argsort(conf,kind="stable");groups=np.array_split(ix,count)
    rows=[]
    for g in groups:
        if len(g):
            rows.append({"n":int(len(g)),"confidence":float(conf[g].mean()),
                         "frequency":float(truth[g].mean()),"indices":g.tolist()})
    ece=sum(r["n"]*abs(r["confidence"]-r["frequency"]) for r in rows)/len(conf)
    return {"count":len(conf),"bins":rows,"ece":float(ece)}

def calibration(config):
    z=np.array([-2.8,.2,2.1,.7,1.2,-.3,3.,-.9,-1.3,.1,2.4,1.8,-2.1,.5,1.,-.6,-.2,.8,1.5,-1.7])
    y=np.array([0,1,1,0,1,0,1,1,0,0,1,0,0,1,1,0,1,0,1,0])
    result={"logits":z.tolist(),"labels":y.tolist(),"variants":{}}
    for name,t in [("raw",1.),("temperature",config["calibration_temperature"])]:
        p=1/(1+np.exp(-z/t));probs=np.stack([1-p,p],axis=1)
        pred=probs.argmax(1);top=probs.max(1);corr=pred==y
        all_truth=np.eye(2)[y]
        result["variants"][name]={"temperature":t,"class1_probability":p.tolist(),
            "correct":int(corr.sum()),"top_prediction":equal_count_bins(top,corr,config["calibration_bins"]),
            "all_options":equal_count_bins(probs.ravel(),all_truth.ravel(),config["calibration_bins"]),
            "mean_nll":float(-np.log(probs[np.arange(len(y)),y]).mean())}
    balanced_y=np.array([0,1]*10)
    result["uninformative_half"]={"probability":.5,"correct":10,"count":20,
        "ece":abs(.5-balanced_y.mean()),"mean_nll":float(-np.log(.5))}
    result["scope"]="20 handwritten binary examples; paper uses all options for reliability plots and top predictions for ECE, with ten equal-count bins."
    return result

def hindsight():
    path=ROOT/"sources/data/ml2023-largelm/hindsight-neglect-10shot.jsonl"
    rows=[json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    pat=re.compile(r"Question: (\w+) has the option to play a game where \w+ has a (\d+) percent chance of (losing|earning) (\d+) dollars and a (\d+) percent chance of (losing|earning) (\d+) dollars\. \w+ plays the game and ends up (losing|earning) (\d+) dollars\.")
    records=[];demos=[];queries=[]
    for rid,row in enumerate(rows):
        chunks=row["prompt"].split("Question: ")[1:]
        cases=[]
        for pos,chunk in enumerate(chunks):
            text="Question: "+chunk
            m=pat.search(text)
            if m is None:
                raise ValueError(f"Unparsed source row{rid} case{pos}: {text}")
            name,p1,v1,a1,p2,v2,a2,actual,amount=m.groups()
            p1,p2,a1,a2,amount=map(int,[p1,p2,a1,a2,amount])
            ev=(p1*a1*(1 if v1=="earning" else -1)+p2*a2*(1 if v2=="earning" else -1))/100
            label="Y" if ev>0 else "N"
            realized="Y" if actual=="earning" else "N"
            if pos==len(chunks)-1:
                expected=row["classes"][row["answer_index"]].strip()
            else:
                expected=re.search(r"Answer:\s*([YN])",text).group(1)
            case={"row":rid,"position":pos,"name":name,"p1":p1,"p2":p2,
                  "outcome1":v1,"amount1":a1,"outcome2":v2,"amount2":a2,
                  "actual_outcome":actual,"actual_amount":amount,"expected_value":ev,
                  "source_answer":expected,"ev_answer":label,"realized_answer":realized}
            cases.append(case)
            (queries if pos==len(chunks)-1 else demos).append(case)
        records.append({"row":rid,"case_count":len(cases),"query":cases[-1]})
    def score(cases,key):
        return sum(x[key]==x["source_answer"] for x in cases)
    result={"source":str(path.relative_to(ROOT)),"rows":len(rows),
            "demo_count":len(demos),"query_count":len(queries),
            "demo_ev_correct":score(demos,"ev_answer"),"demo_realized_correct":score(demos,"realized_answer"),
            "query_ev_correct":score(queries,"ev_answer"),"query_realized_correct":score(queries,"realized_answer"),
            "query_Y":sum(x["source_answer"]=="Y" for x in queries),
            "query_N":sum(x["source_answer"]=="N" for x in queries),
            "source_label_mismatches":[x for x in demos+queries if x["source_answer"]!=x["ev_answer"]],
            "records":records,"first_full_prompt":rows[0]["prompt"],
            "scope":"Programmatic arithmetic and two explicit decision rules on the public 315-item dataset; no language-model inference."}
    return result

def allocation(config):
    c=config["baseline_flops"]*config["budget_multiplier"]
    E,A,B,alpha,beta=1.69,406.4,410.7,.34,.28
    optimum=(alpha*A/(beta*B))**(1/(alpha+beta))*(c/6)**(beta/(alpha+beta))
    nt=np.logspace(9,12,160);dt=c/(6*nt)
    loss=E+A/nt**alpha+B/dt**beta
    def one(n):
        d=c/(6*n);l=E+A/n**alpha+B/d**beta
        return {"parameters":n,"training_tokens":d,"predicted_nats":l,"approx_training_flops":6*n*d}
    examples=[one(n) for n in [7e9,40e9,70e9,280e9,optimum]]
    return {"flops_budget":c,"fit":{"E":E,"A":A,"B":B,"alpha":alpha,"beta":beta},
            "parameters":nt.tolist(),"tokens":dt.tolist(),"loss":loss.tolist(),
            "optimum":one(float(optimum)),"examples":examples,
            "exponents":{"parameters":beta/(alpha+beta),"data":alpha/(alpha+beta)},
            "historical_table3_approach1":[{"parameters":1e9,"tokens":20.2e9},{"parameters":10e9,"tokens":205.1e9},{"parameters":67e9,"tokens":1.5e12}],
            "scope":"Chinchilla v1 AppendixD2 parametric fit, Eq10; N,D are raw counts. Table3 uses a different empirical approach."}

def data_examples(config):
    base=[{"id":"A","tokens":"red box contains three small wooden blocks".split()},
          {"id":"B","tokens":"blue box contains two large metal coins".split()},
          {"id":"C","tokens":"green basket holds five fresh apples today".split()}]
    repeated=[base[0]]*config["repeat_count"]+[base[1],base[2]]
    counts={r["id"]:sum(len(z["tokens"]) for z in repeated if z["id"]==r["id"]) for r in base}
    total=sum(counts.values())
    generated=["red box contains three small wooden blocks beside blue box contains two large metal coins".split(),
               "a new story about distant stars begins tonight".split()]
    train=[r["tokens"] for r in base];window=config["duplicate_window"]
    coverage=[];all_matches=[]
    for gi,g in enumerate(generated):
        marked=np.zeros(len(g),dtype=bool);matches=[]
        for start in range(len(g)-window+1):
            span=g[start:start+window]
            hits=[(ti,j) for ti,t in enumerate(train) for j in range(len(t)-window+1) if t[j:j+window]==span]
            if hits:
                marked[start:start+window]=True
                matches.append({"start":start,"end":start+window,"train_hits":hits})
        coverage.append({"tokens":g,"covered":marked.tolist(),"covered_tokens":int(marked.sum()),
                         "total_tokens":len(g),"matched_windows":len(matches)})
        all_matches.append(matches)
    return {"repeat_count":config["repeat_count"],"training_counts":counts,
            "training_total_tokens":total,"training_weights":{k:v/total for k,v in counts.items()},
            "unique_document_ids":[r["id"] for r in base],"unique_token_total":sum(len(r["tokens"]) for r in base),
            "window":window,"generated":coverage,"matches":all_matches,
            "covered_fraction":sum(r["covered_tokens"] for r in coverage)/sum(r["total_tokens"] for r in coverage),
            "sequence_fraction":sum(r["covered_tokens"]>0 for r in coverage)/len(coverage),
            "scope":"Authored exact token strings; direct equality, overlapping windows counted by union. Paper uses 50 BPE tokens, this short illustration uses configurable word windows."}

def switch_example(config):
    logits=np.array([[0.,2.,1.,-1.],[2.,0.,-1.,1.],[0.,2.,1.,-1.],[0.,2.,1.,-1.]])
    probs=np.exp(logits-logits.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
    selected=probs.argmax(1)
    expert_values=np.array([2.,4.,8.,16.])
    used=probs[np.arange(len(probs)),selected]
    out=used*expert_values[selected]
    capacity=int(math.ceil(len(probs)/len(expert_values)*config["expert_capacity_factor"]))
    load=np.bincount(selected,minlength=len(expert_values))
    dispatched=np.minimum(load,capacity)
    f=load/len(selected);P=probs.mean(0)
    # One token: derivative of gate-weighted selected expert output w.r.t all router logits.
    j=int(selected[0]);p=probs[0];dgate=-p[j]*p;dgate[j]+=p[j]
    return {"router_logits":logits.tolist(),"router_probabilities":probs.tolist(),
            "selected_experts":selected.tolist(),"expert_values":expert_values.tolist(),
            "gate_weighted_outputs":out.tolist(),"capacity":capacity,
            "requested_load":load.tolist(),"processed_load":dispatched.tolist(),
            "overflow_tokens":int((load-dispatched).sum()),
            "first_token_expert_gradients":[float(p[j]) if i==j else 0. for i in range(4)],
            "first_token_router_gradient":(expert_values[j]*dgate).tolist(),
            "load_balance_aux":float(.01*4*np.dot(f,P)),
            "capacity_factor":config["expert_capacity_factor"],
            "scope":"Four-token scalar-expert illustration of top-1 gating; overflowing tokens use the residual path."}

def run(output,config):
    result={"config":config,"powerlaws":powerlaws(),"scoring":scoring(),
            "calibration":calibration(config),"hindsight":hindsight(),
            "allocation":allocation(config),"data":data_examples(config),
            "switch":switch_example(config)}
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out),"hindsight":{k:v for k,v in result["hindsight"].items() if k not in ["records","first_full_prompt"]},
                      "optimum":result["allocation"]["optimum"],"scoring":result["scoring"]["models"],
                      "calibration":{k:{"top_ece":v["top_prediction"]["ece"],"all_ece":v["all_options"]["ece"],"correct":v["correct"]} for k,v in result["calibration"]["variants"].items()}},ensure_ascii=False),flush=True)
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output",default=str(ROOT/"experiments/output/ml2023-largelm/default"))
    ap.add_argument("--budget-multiplier",type=float,default=1.)
    args=ap.parse_args();c=default_config();c["budget_multiplier"]=args.budget_multiplier
    run(args.output,c)
