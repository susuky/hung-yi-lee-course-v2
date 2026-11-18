"""Exact, small examples for reasoning-scaling. Run from the project root."""
from pathlib import Path
from fractions import Fraction
from math import comb, exp, log
import json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT=Path("experiments/output/reasoning-scaling")
FIG=Path("assets/experiments/reasoning-scaling")

def winning_share(values, correct=0):
    maximum=max(values)
    tied=[i for i,x in enumerate(values) if abs(x-maximum)<1e-12]
    return (1.0/len(tied)) if correct in tied else 0.0

def evaluate_candidates(n, probabilities=(.4,.5,.1), scores=(.8,.6,.95)):
    """Three answer classes, class 0 correct; independent draws and uniform ties."""
    p=np.asarray(probabilities,dtype=float)
    s=np.asarray(scores,dtype=float)
    if n<1 or len(p)!=3 or len(s)!=3 or min(p)<0 or not np.isclose(p.sum(),1):
        raise ValueError("n >= 1, three nonnegative probabilities summing to one")
    total=vote=weighted=highest=coverage=0.0
    for a in range(n+1):
        for b in range(n-a+1):
            counts=np.array([a,b,n-a-b])
            mass=float(comb(n,a)*comb(n-a,b)*np.prod(p**counts))
            total+=mass
            coverage+=mass*(a>0)
            vote+=mass*winning_share(counts)
            weighted+=mass*winning_share(counts*s)
            highest+=mass*winning_share([s[i] if counts[i]>0 else -np.inf for i in range(3)])
    return dict(n=n,probability_mass=total,coverage=coverage,plurality=vote,
                weighted_vote=weighted,highest_individual_score=highest)

def normalize_rational_answer(text):
    """This example accepts exactly one <answer> containing a rational number."""
    chunks=re.findall(r"<answer>(.*?)</answer>",text,re.S)
    if len(chunks)!=1:
        raise ValueError("Exactly one answer field is required")
    a=chunks[0].strip()
    if not re.fullmatch(r"[+-]?(?:\d+/\d+|\d+(?:\.\d+)?)",a):
        raise ValueError("This example accepts integers, fractions and decimals")
    return str(Fraction(a))

def answer_margin(distributions):
    vals=[]
    for distribution in distributions:
        p=np.asarray(distribution,dtype=float)
        if min(p)<0 or not np.isclose(p.sum(),1):
            raise ValueError("Each token distribution must sum to one")
        top=np.sort(p)[-2:]
        vals.append(float(top[-1]-top[-2]))
    return float(np.mean(vals))

def allocations(budget, probabilities):
    """Two problems, >=1 sample each, with an exact final-answer checker."""
    p_a,p_b=probabilities
    return [dict(samples_a=a,samples_b=budget-a,
                 expected_correct=(1-(1-p_a)**a)+(1-(1-p_b)**(budget-a)))
            for a in range(1,budget)]

def finite_difference(f,x,h=1e-6):
    x=np.asarray(x,dtype=float)
    gradient=np.zeros_like(x)
    for i in range(len(x)):
        d=np.zeros_like(x);d[i]=h
        gradient[i]=(f(x+d)-f(x-d))/(2*h)
    return gradient

TREE={
 "root":{"children":["A","B","C"],"score":0},
 "A":{"children":["A1","A2"],"score":.9},
 "B":{"children":["B1","B2"],"score":.8},
 "C":{"children":["C1","C2"],"score":.7},
 "A1":{"children":["A1-end"],"score":.95},
 "A2":{"children":["A2-end"],"score":.94},
 "B1":{"children":["B1-end"],"score":.85},
 "B2":{"children":["B2-end"],"score":.6},
 "C1":{"children":["C1-end"],"score":.75},
 "C2":{"children":["C2-end"],"score":.74},
 "A1-end":{"children":[],"score":.1,"answer":18},
 "A2-end":{"children":[],"score":.2,"answer":19},
 "B1-end":{"children":[],"score":.99,"answer":20},
 "B2-end":{"children":[],"score":.1,"answer":21},
 "C1-end":{"children":[],"score":.1,"answer":22},
 "C2-end":{"children":[],"score":.1,"answer":23},
}

def search_tree(separate_subtrees=False):
    """Same finite candidate tree; count every generated/scored child once."""
    score=lambda node:TREE[node]["score"]
    initial=TREE["root"]["children"]
    active=sorted(initial,key=score,reverse=True)[:2]
    calls=len(initial)
    history=[dict(candidates=initial,retained=active.copy())]
    for _ in range(2):
        candidates=[c for node in active for c in TREE[node]["children"]]
        calls+=len(candidates)
        if separate_subtrees:
            active=[max(TREE[node]["children"],key=score) for node in active]
        else:
            active=sorted(candidates,key=score,reverse=True)[:2]
        history.append(dict(candidates=candidates,retained=active.copy()))
    selected=max(active,key=score)
    return dict(strategy="independent_subtrees" if separate_subtrees else "global_beam",
                history=history,generated_nodes=calls,scored_nodes=calls,
                selected=selected,answer=TREE[selected]["answer"],
                correct=TREE[selected]["answer"]==20)

def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    checks=[]
    def check(name,condition):
        checks.append(dict(name=name,passed=bool(condition)))
        if not condition:raise AssertionError(name)
    sample_sizes=[1,2,4,8,16,32,64]
    curves=[evaluate_candidates(n) for n in sample_sizes]
    for row in curves:
        n=row["n"]
        check("mass_%s"%n,abs(row["probability_mass"]-1)<1e-12)
        check("coverage_%s"%n,abs(row["coverage"]-(1-.6**n))<1e-12)
        check("highest_score_%s"%n,
              abs(row["highest_individual_score"]-(.9**n-.5**n))<1e-12)
    correct_modal=[evaluate_candidates(n,(.4,.35,.25)) for n in sample_sizes]
    check("plurality_below_half_can_improve",correct_modal[-1]["plurality"]>.65)
    check("more_candidates_higher_coverage_lower_selected",
          curves[-1]["coverage"]>curves[2]["coverage"] and
          curves[-1]["highest_individual_score"]<curves[2]["highest_individual_score"])

    raw=["<answer>0.5</answer>","<answer>1/2</answer>","<answer>2/4</answer>",
         "<answer>0.4</answer>","<answer>0.4</answer>"]
    normalized=[normalize_rational_answer(x) for x in raw]
    raw_counts={x:raw.count(x) for x in sorted(set(raw))}
    canonical_counts={x:normalized.count(x) for x in sorted(set(normalized))}
    check("rational_vote_three",canonical_counts["1/2"]==3 and canonical_counts["2/5"]==2)
    invalid_examples=["<answer>1</answer><answer>2</answer>","<answer>1/0</answer>","none"]
    rejected=0
    for x in invalid_examples:
        try:normalize_rational_answer(x)
        except (ValueError,ZeroDivisionError):rejected+=1
    check("invalid_answer_fields_rejected",rejected==3)

    answer_a=[[.6,.35,.05]]*2
    answer_b=[[.55,.1,.1,.1,.1,.05]]*2
    confidence=dict(a={"token_distributions":answer_a,"mean_top1":.6,
                       "answer_probability":.6**2,"margin":answer_margin(answer_a)},
                    b={"token_distributions":answer_b,"mean_top1":.55,
                       "answer_probability":.55**2,"margin":answer_margin(answer_b)})
    check("confidence_margin",np.allclose([confidence["a"]["margin"],confidence["b"]["margin"]],[.25,.45]))

    dev=allocations(6,(.8,.2));evaluation=allocations(6,(.75,.15))
    chosen=max(dev,key=lambda x:x["expected_correct"])
    chosen_index=dev.index(chosen)
    check("dev_allocation",chosen["samples_a"]==2 and chosen["samples_b"]==4)
    check("evaluation_allocation",np.isclose(evaluation[chosen_index]["expected_correct"],1.41549375))
    per_question_p=[.9,.1]
    average_coverage=np.mean([1-(1-p)**2 for p in per_question_p])
    pooled_probability_coverage=1-(1-np.mean(per_question_p))**2
    check("per_question_average",np.allclose([average_coverage,pooled_probability_coverage],[.59,.75]))

    rollout_answers=[[20,20,9],[20,24,24]]
    labels=[dict(answers=a,soft=sum(x==20 for x in a)/len(a),hard=int(20 in a)) for a in rollout_answers]
    targets=np.array([v["soft"] for v in labels])
    def bce(z):
        return float(np.sum(np.logaddexp(0,z)-targets*z))
    z=np.array([0.,0.]);analytic=1/(1+np.exp(-z))-targets
    numeric=finite_difference(bce,z)
    check("soft_label_bce_gradient",np.max(np.abs(analytic-numeric))<1e-9)
    updated_z=z-analytic
    local_vs_value=[
        dict(prefix="2+3=5",local_correct=(2+3==5),
             continuation_answers=[20,9],continuation_probabilities=[.25,.75],
             final_success=.25),
        dict(prefix="2+3=6",local_correct=(2+3==6),
             continuation_answers=[20,24],continuation_probabilities=[.8,.2],
             final_success=.8,repair="Retract 2+3=6; recompute 2+3=5, then 5*4=20")]
    for row in local_vs_value:
        computed=sum(p for a,p in zip(row["continuation_answers"],row["continuation_probabilities"]) if a==20)
        check("value_"+row["prefix"],np.isclose(computed,row["final_success"]))
    reduction_scores={"A":[.9,.9,.6],"B":[.65,.65,.65],"C":[.99,.4,.9]}
    reductions={k:dict(min=min(v),product=float(np.prod(v)),last=v[-1]) for k,v in reduction_scores.items()}
    reduction_winners={method:max(reductions,key=lambda k:reductions[k][method])
                       for method in ["min","product","last"]}
    check("three_reduction_winners",reduction_winners=={"min":"B","product":"A","last":"C"})

    beam=search_tree(False);diverse=search_tree(True)
    check("beam_scoring_budget",beam["scored_nodes"]==diverse["scored_nodes"]==9)
    check("beam_global_pruning",beam["history"][1]["retained"]==["A1","A2"])
    check("subtree_survives",diverse["correct"] and not beam["correct"])

    cost=dict(generator_parameters=1_000_000_000,verifier_parameters=8_000_000_000,
              prompt_tokens=200,new_tokens_per_candidate=500,candidates=16,
              generator_positions=200+16*500,verifier_positions_no_shared_cache=16*(200+500),
              verifier_positions_with_shared_prompt_cache=200+16*500)
    cost["generator_dense_2P_FLOPs"]=2*cost["generator_parameters"]*cost["generator_positions"]
    for name in ["no_shared_cache","with_shared_prompt_cache"]:
        v=2*cost["verifier_parameters"]*cost["verifier_positions_"+name]
        cost["verifier_dense_2P_FLOPs_"+name]=v
        cost["verifier_fraction_"+name]=v/(v+cost["generator_dense_2P_FLOPs"])
    check("verifier_cost",np.isclose(cost["verifier_fraction_no_shared_cache"],89600/97800))

    length_groups=[
        dict(difficulty="easy",short_correct=90,short_total=100,long_correct=19,long_total=20),
        dict(difficulty="hard",short_correct=3,short_total=20,long_correct=20,long_total=100)]
    short=sum(x["short_correct"] for x in length_groups)/sum(x["short_total"] for x in length_groups)
    long=sum(x["long_correct"] for x in length_groups)/sum(x["long_total"] for x in length_groups)
    check("difficulty_mixture",np.allclose([short,long],[.775,.325]) and all(
        x["long_correct"]/x["long_total"]>x["short_correct"]/x["short_total"] for x in length_groups))
    paired={"correct_to_correct":50,"correct_to_wrong":10,"wrong_to_correct":18,"wrong_to_wrong":22}
    pair_summary=dict(counts=paired,initial_accuracy=.6,after_extra_compute_accuracy=.68,
                      additional_tokens_per_question=1000,extra_tokens_total=100000,
                      net_additional_correct=8,extra_tokens_per_net_correct=12500)
    check("paired_change",sum(paired.values())==100 and paired["wrong_to_correct"]-paired["correct_to_wrong"]==8)
    arithmetic=dict(exact=123*456,lower=120*450,invalid_upper=120*460,valid_upper=130*460,
                    decomposition=[123*400,123*50,123*6])
    check("lecture_arithmetic",arithmetic["lower"]==54000 and arithmetic["invalid_upper"]<arithmetic["exact"]<arithmetic["valid_upper"])

    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(figsize=(9,5.4))
    for key,label in [("coverage","At least one correct"),
                      ("highest_individual_score","Highest individual score"),
                      ("plurality","Plurality vote"),("weighted_vote","Weighted vote")]:
        ax.plot(sample_sizes,[r[key] for r in curves],marker="o",label=label)
    ax.set_xscale("log",base=2);ax.set_xticks(sample_sizes,labels=sample_sizes)
    ax.set(ylim=(0,1.03),xlabel="Candidates per question",ylabel="Probability of success",
           title="Correct: 0.40; common error: 0.50; high-score error: 0.10")
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.2)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2,frameon=False)
    fig.subplots_adjust(bottom=.27,top=.88)
    fig.savefig(FIG/"candidate-selection.png",dpi=160);plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,5.1));xs=np.arange(len(dev));w=.36
    ax.bar(xs-w/2,[r["expected_correct"] for r in dev],w,label="Development p=(0.80, 0.20)")
    ax.bar(xs+w/2,[r["expected_correct"] for r in evaluation],w,label="Evaluation p=(0.75, 0.15)")
    ax.set_xticks(xs,labels=[f'A={r["samples_a"]}, B={r["samples_b"]}' for r in dev])
    ax.set(ylim=(0,2),xlabel="Six total candidates split across two problems",
           ylabel="Expected number correct (out of 2)",title="Select the allocation on development probabilities")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=1,frameon=False)
    fig.subplots_adjust(bottom=.29,top=.88)
    fig.savefig(FIG/"budget-allocation.png",dpi=160);plt.close(fig)

    result=dict(settings={"type":"finite analytic examples; no LLM checkpoint","ties":"uniform",
                          "correct_answer_class":0,"probabilities":[.4,.5,.1],"scores":[.8,.6,.95]},
                candidate_curves=curves,correct_modal_curves=correct_modal,
                canonicalization={"raw_counts":raw_counts,"canonical_counts":canonical_counts,"rejected_invalid":rejected},
                cot_confidence=confidence,budget_allocation={"development":dev,"evaluation":evaluation,"chosen_on_development":chosen},
                per_question_average={"probabilities":per_question_p,"mean_coverage":average_coverage,
                                      "coverage_using_mean_probability":pooled_probability_coverage},
                process_labels={"rollouts":labels,"targets":targets.tolist(),"summed_BCE_at_zero":bce(z),
                                "analytic_gradient":analytic.tolist(),"finite_difference":numeric.tolist(),
                                "updated_logits":updated_z.tolist(),"updated_probabilities":(1/(1+np.exp(-updated_z))).tolist()},
                local_correctness_and_completion_value=local_vs_value,
                score_reductions={"step_scores":reduction_scores,"reductions":reductions,"winners":reduction_winners},
                search={"tree":TREE,"beam":beam,"independent_subtrees":diverse},
                parameter_weighted_cost=cost,length_analysis={"groups":length_groups,"pooled_short":short,"pooled_long":long,
                                                            "paired_same_questions":pair_summary},
                lecture_arithmetic=arithmetic,checks=checks,passed=all(c["passed"] for c in checks))
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(OUT/"results.json"),"checks":len(checks),"passed":result["passed"],
                      "figures":[str(FIG/"candidate-selection.png"),str(FIG/"budget-allocation.png")]}))
if __name__=="__main__":
    main()
