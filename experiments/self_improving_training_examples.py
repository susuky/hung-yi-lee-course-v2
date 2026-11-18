"""Exact, runnable finite models for self-generated training data and reward design.

All programs and environments run locally. The learner selects among five Python
programs; an update is the exact categorical maximum-likelihood solution after
accept/reject filtering. It does not query an LLM. Held-out length-5 cases never
enter the weight update or round selection.
"""
from pathlib import Path
from collections import Counter
import itertools
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/self-improving-training"
FIG=ROOT/"assets/figures/self-improving-training"

def stable_unique(xs):
    return list(dict.fromkeys(xs))

def keep_last(xs):
    return list(reversed(stable_unique(list(reversed(xs)))))

PROGRAMS={
    "stable":stable_unique,
    "sorted":lambda xs:sorted(set(xs)),
    "last":keep_last,
    "identity":lambda xs:list(xs),
    "hardcoded":lambda xs:[0,1,2],
}
NAMES=list(PROGRAMS)
INITIAL=np.array([.05,.35,.30,.20,.10],dtype=float)

def make_cases(lengths,alphabet=(0,1,2)):
    return [list(x) for n in lengths for x in itertools.product(alphabet,repeat=n)]

def weak_check(xs,ys):
    return isinstance(ys,list) and len(ys)==len(set(ys)) and set(ys)==set(xs)

def strong_check(xs,ys):
    return ys==stable_unique(xs)

def execute_matrix(cases,checker):
    return np.array([[checker(xs,PROGRAMS[name](xs)) for name in NAMES]
                     for xs in cases],dtype=float)

def filtered_update(prob,acceptance_rates):
    weight=np.asarray(prob)*np.asarray(acceptance_rates)
    mass=float(weight.sum())
    if mass<=0:
        raise ValueError("No accepted data: keep current policy or collect another signal.")
    return weight/mass,mass

def train_mixture(checker,rounds=12):
    train=make_cases(range(4));dev=make_cases([4]);test=make_cases([5])
    splits={"train":train,"dev":dev,"test":test}
    outputs={key:[[PROGRAMS[name](xs) for name in NAMES] for xs in cases]
             for key,cases in splits.items()}
    accepted=np.array([[checker(xs,ys) for ys in row]
                       for xs,row in zip(train,outputs["train"])],dtype=float)
    strong={key:np.array([[strong_check(xs,ys) for ys in row]
                         for xs,row in zip(cases,outputs[key])],dtype=float)
            for key,cases in splits.items()}
    rates=accepted.mean(axis=0)
    p=INITIAL.copy();rows=[]
    for step in range(rounds+1):
        rows.append({"round":step,"probabilities":dict(zip(NAMES,p.tolist())),
                     "train_proxy_acceptance":float(rates@p),
                     **{key+"_true_accuracy":float((matrix@p).mean())
                        for key,matrix in strong.items()}})
        if step<rounds:p,_=filtered_update(p,rates)
    # Round selection consults development accuracy only.
    chosen=max(rows,key=lambda r:(r["dev_true_accuracy"],-r["round"]))
    return {"split":{"train":len(train),"dev":len(dev),"test":len(test),
                     "train_lengths":[0,1,2,3],"dev_lengths":[4],"test_lengths":[5],
                     "alphabet":[0,1,2]},
            "acceptance_rates":dict(zip(NAMES,rates.tolist())),
            "true_rates":{key:dict(zip(NAMES,matrix.mean(axis=0).tolist()))
                          for key,matrix in strong.items()},
            "history":rows,"selected_round_by_dev":chosen["round"],
            "selected_test_accuracy":chosen["test_true_accuracy"],
            "cached_execution_counts":{"train":5*len(train),"dev":5*len(dev),"test":5*len(test)}}

ACTIONS=["approach","touch","turn","wait"]

def door_rollout(actions,touch_weight=0.,potential=False):
    """Finite horizon: state 0 far, 1 handle reached, 2 goal achieved."""
    state=0;total_true=0.;total_proxy=0.;steps=[];H=len(actions)
    def phi(s,t):
        return .5 if s==1 and t<H else 0.
    for t,action in enumerate(actions):
        before=state;real=0.
        if before==0 and action=="approach":state=1
        if before==1 and action=="turn":state=2;real=1.
        touch=float(before==1 and action=="touch")
        shaped=real+(phi(state,t+1)-phi(before,t) if potential else touch_weight*touch)
        total_true+=real;total_proxy+=shaped
        steps.append({"time":t,"action":action,"before":before,"after":state,
                      "true_reward":real,"proxy_reward":shaped})
    return {"actions":list(actions),"true_return":total_true,
            "proxy_return":total_proxy,"steps":steps}

def door_search():
    sequences=list(itertools.product(ACTIONS,repeat=4))
    rows=[]
    for w in [0.,.25,.5,1.,2.]:
        runs=[door_rollout(seq,touch_weight=w) for seq in sequences]
        best=max(x["proxy_return"] for x in runs)
        ties=[x for x in runs if abs(x["proxy_return"]-best)<1e-12]
        rows.append({"touch_weight":w,"best_proxy_return":best,
                     "maximizer_count":len(ties),
                     "true_success_if_uniform_tie":float(np.mean([x["true_return"] for x in ties])),
                     "one_maximizer":ties[0]})
    shaped=[door_rollout(seq,potential=True) for seq in sequences]
    errors=[abs(x["true_return"]-x["proxy_return"]) for x in shaped]
    best=max(x["proxy_return"] for x in shaped)
    ties=[x for x in shaped if abs(x["proxy_return"]-best)<1e-12]
    chosen=max(rows,key=lambda r:(r["true_success_if_uniform_tie"],-r["touch_weight"]))
    return {"horizon":4,"evaluated_sequences_per_candidate":len(sequences),
            "candidates":rows,"selected_weight_by_true_objective":chosen["touch_weight"],
            "potential":{"phi_handle":.5,"phi_at_horizon":0.,
                         "max_telescoping_error":max(errors),
                         "maximizer_count":len(ties),
                         "true_success_if_uniform_tie":float(np.mean([x["true_return"] for x in ties])),
                         "finish_example":door_rollout(["approach","turn","wait","wait"],potential=True),
                         "stall_example":door_rollout(["approach","touch","touch","touch"],potential=True)}}

def az_reward(k,n):
    return 0. if k==0 or k==n else 1.-k/n

def expected_az_reward(p,n):
    return sum(math.comb(n,k)*p**k*(1-p)**(n-k)*az_reward(k,n)
               for k in range(n+1))

def curriculum():
    rows=[]
    for n in [2,4,8,16]:
        optimum=1-n**(-1/(n-1))
        rows.append({"n":n,"optimal_success_probability":optimum,
                     "expected_reward_at_optimum":expected_az_reward(optimum,n),
                     "all_fail_probability_at_optimum":(1-optimum)**n})
    return {"observed_n4":[{"correct":k,"reward":az_reward(k,4)} for k in range(5)],
            "expected_rows":rows,
            "n4_at_p_half":expected_az_reward(.5,4),
            "n4_at_p_quarter":expected_az_reward(.25,4),
            "probability_observe_no_success_if_p_quarter":.75**4,
            "closed_form":"(1-p) - (1-p)**n"}

def rzero_case(answers,truth):
    counts=Counter(answers)
    pseudo=sorted(counts,key=lambda x:(-counts[x],x))[0]
    consistency=counts[pseudo]/len(answers)
    return {"answers":answers,"evaluation_truth":truth,"pseudo_label":pseudo,
            "consistency":consistency,"uncertainty_reward":1-2*abs(consistency-.5),
            "pseudo_rewards":[int(x==pseudo) for x in answers],
            "true_accuracy":sum(x==truth for x in answers)/len(answers)}

def task_triplets():
    # Deduction and abduction use the same executable square program.
    square=lambda x:x*x
    candidates=[-3,-2,-1,0,1,2,3]
    valid=[x for x in candidates if square(x)==4]
    visible=[0,1];hidden=[2,3]
    hypotheses={"square":square,"identity":lambda x:x,
                "lookup":lambda x:{0:0,1:1}.get(x,0)}
    induction=[{"program":name,"visible_predictions":[fn(x) for x in visible],
                "hidden_predictions":[fn(x) for x in hidden],
                "visible_accuracy":sum(fn(x)==square(x) for x in visible)/len(visible),
                "hidden_accuracy":sum(fn(x)==square(x) for x in hidden)/len(hidden)}
               for name,fn in hypotheses.items()]
    return {"deduction":{"input":3,"output":square(3)},
            "abduction":{"target_output":4,"valid_inputs":valid},
            "induction":{"visible_inputs":visible,"hidden_inputs":hidden,"candidates":induction},
            "two_runs_binary_random_agreement":sum(.5*.5 for _ in [0,1])}

def jsonable(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)

def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    weak=train_mixture(weak_check);strong=train_mixture(strong_check)
    door=door_search();az=curriculum();triplets=task_triplets()
    checks=[]
    def check(name,condition):
        checks.append({"name":name,"passed":bool(condition)})
        if not condition:raise AssertionError(name)
    check("disjoint splits contain 40,81,243 cases",
          strong["split"]["train"]==40 and strong["split"]["dev"]==81 and strong["split"]["test"]==243)
    check("stable program passes all splits",all(v["stable"]==1 for v in strong["true_rates"].values()))
    check("weak accepts sorted and last programs",
          weak["acceptance_rates"]["sorted"]==weak["acceptance_rates"]["last"]==1)
    check("order test rejects sorted output for anchor input",
          not strong_check([3,1,3,2],sorted(set([3,1,3,2]))))
    check("last-occurrence order fails ABA",
          not strong_check([0,1,0],keep_last([0,1,0])))
    check("all-accepted self sampling preserves policy",
          np.allclose(filtered_update(INITIAL,np.ones(5))[0],INITIAL))
    r=np.array(list(strong["acceptance_rates"].values()))
    for row in strong["history"]:
        step=row["round"];closed=INITIAL*r**step;closed/=closed.sum()
        check(f"exact repeated-filter solution round {step}",
              np.allclose(list(row["probabilities"].values()),closed,atol=1e-12))
    check("strong feedback improves unseen length-5 first-pass accuracy",
          strong["history"][-1]["test_true_accuracy"]>strong["history"][0]["test_true_accuracy"])
    check("weak objective increases its acceptance",
          weak["history"][-1]["train_proxy_acceptance"]>weak["history"][0]["train_proxy_acceptance"])
    check("touch weight 2 strictly prefers failure",door["candidates"][-1]["true_success_if_uniform_tie"]==0)
    check("touch weight .5 permits optimal completion",door["candidates"][2]["true_success_if_uniform_tie"]==1)
    check("potential telescopes over all 256 action sequences",door["potential"]["max_telescoping_error"]<1e-12)
    check("potential optimum completes objective",door["potential"]["true_success_if_uniform_tie"]==1)
    check("AZ four-trial rewards are 0,.75,.5,.25,0",
          [x["reward"] for x in az["observed_n4"]]==[0.,.75,.5,.25,0.])
    for n in [2,4,8,16]:
        errors=[abs(expected_az_reward(p,n)-((1-p)-(1-p)**n)) for p in np.linspace(0,1,21)]
        check(f"binomial sum equals AZ closed form n{n}",max(errors)<1e-12)
        optimum=1-n**(-1/(n-1))
        check(f"derivative zero at AZ optimum n{n}",abs(-1+n*(1-optimum)**(n-1))<1e-12)
    check("abduction accepts both square roots",triplets["abduction"]["valid_inputs"]==[-2,2])
    check("lookup fits visible examples but fails hidden",triplets["induction"]["candidates"][2]["visible_accuracy"]==1 and triplets["induction"]["candidates"][2]["hidden_accuracy"]==0)
    rz=[rzero_case(["2","2","2","3"],"3"),
        rzero_case(["A","A","B","B"],"C"),
        rzero_case(["4","4","4","4"],"4")]
    check("majority pseudo reward can favor wrong label",rz[0]["consistency"]==.75 and rz[0]["true_accuracy"]==.25)
    check("half consistency can have no correct answer",rz[1]["uncertainty_reward"]==1 and rz[1]["true_accuracy"]==0)
    nofilter_gradient=INITIAL-INITIAL
    budget={"same_batch_size_assumption":8,
            "first_plan":{"examples":200000,"epochs":2,"updates":math.ceil(200000/8)*2},
            "revised_plan":{"examples":20000,"epochs":1,"updates":math.ceil(20000/8)},
            "update_count_ratio":20}
    result={"model":"categorical distribution over five executable Python programs",
            "initial_policy":dict(zip(NAMES,INITIAL.tolist())),
            "weak_verifier":weak,"strong_verifier":strong,
            "same_model_unfiltered_sft_gradient":nofilter_gradient.tolist(),
            "reward_design":door,"absolute_zero_curriculum":az,"program_triplets":triplets,
            "rzero_pseudo_label_cases":rz,"batch_budget_example":budget,
            "checks":checks,"all_passed":all(c["passed"] for c in checks)}
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,default=jsonable),encoding="utf-8")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    x=np.arange(5);width=.25
    for i,(label,p,col) in enumerate([("Initial",INITIAL,"#888888"),
        ("Weak filter",list(weak["history"][-1]["probabilities"].values()),"#cf843e"),
        ("Order-aware filter",list(strong["history"][-1]["probabilities"].values()),"#24769c")]):
        axes[0].bar(x+(i-1)*width,p,width,label=label,color=col)
    axes[0].set(xticks=x,xticklabels=NAMES,ylim=(0,1),ylabel="Program selection probability",title="What the model learns after 12 rounds")
    axes[0].legend(loc="upper right",fontsize=8)
    for run,label,col in [(weak,"Weak filter","#cf843e"),(strong,"Order-aware filter","#24769c")]:
        axes[1].plot([r["round"] for r in run["history"]],[r["test_true_accuracy"] for r in run["history"]],marker="o",label=label,color=col)
    axes[1].set(xlabel="Filter-and-fit round",ylabel="First-pass accuracy on all length-5 inputs",ylim=(0,1),title="Held-out inputs use the original task")
    axes[1].legend()
    for ext in ["svg","png"]:fig.savefig(FIG/f"filtered-program-policy.{ext}",dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
    grid=np.linspace(0,1,401)
    for n,col in [(4,"#24769c"),(8,"#799b57"),(16,"#cf843e")]:
        ys=(1-grid)-(1-grid)**n;opt=1-n**(-1/(n-1))
        ax.plot(grid,ys,label=f"{n} solver trials; optimum p={opt:.3f}",color=col)
        ax.scatter([opt],[expected_az_reward(opt,n)],color=col,s=30)
    ax.set(xlabel="True success probability of the solver",ylabel="Expected proposer reward",title="The preferred difficulty depends on evaluation count",xlim=(0,1),ylim=(0,.85))
    ax.legend(loc="upper right",fontsize=9)
    for ext in ["svg","png"]:fig.savefig(FIG/f"proposer-difficulty.{ext}",dpi=160)
    plt.close(fig)
    print(json.dumps({"checks":len(checks),"passed":result["all_passed"],
                      "weak_test":weak["history"][-1]["test_true_accuracy"],
                      "strong_test":strong["history"][-1]["test_true_accuracy"],
                      "output":str(OUT.relative_to(ROOT)/"results.json")},ensure_ascii=False))

if __name__=="__main__":main()
