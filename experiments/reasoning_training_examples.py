"""Finite, executable examples for reasoning-training; run from the project root."""
from pathlib import Path
from math import exp, log
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path("experiments/output/reasoning-training")
FIG=Path("assets/experiments/reasoning-training")

def softmax(z):
    z=np.asarray(z,dtype=float);e=np.exp(z-z.max())
    return e/e.sum()

def finite_difference(f,x,h=1e-6):
    x=np.asarray(x,dtype=float);g=np.zeros_like(x)
    for i in range(x.size):
        d=np.zeros_like(x);d.flat[i]=h
        g.flat[i]=(f(x+d)-f(x-d))/(2*h)
    return g

def masked_cross_entropy(logits,targets,mask):
    logits=np.asarray(logits,dtype=float);targets=np.asarray(targets,dtype=int)
    mask=np.asarray(mask,dtype=float)
    if mask.sum()<=0:raise ValueError("At least one target position is required")
    shifted=logits-logits.max(axis=1,keepdims=True)
    logp=shifted-np.log(np.exp(shifted).sum(axis=1,keepdims=True))
    p=np.exp(logp)
    loss=float(-np.sum(mask*logp[np.arange(len(targets)),targets])/mask.sum())
    g=p.copy();g[np.arange(len(targets)),targets]-=1
    g*=mask[:,None]/mask.sum()
    return loss,g

def arithmetic(a,b,op):
    if op=="*":return a*b
    if op=="+":return a+b
    if op=="-":return a-b
    if op=="/" and b!=0:return a/b
    raise ValueError(op)

def left_fold_search(numbers=(2,3,4),target=20):
    """A small fixed-order arithmetic search; reduce the first two numbers."""
    events=[];visited=[];expansions=0
    def visit(nums,path):
        nonlocal expansions
        visited.append(list(nums));events.append(dict(kind="state",numbers=list(nums)))
        if len(nums)==1:
            ok=nums[0]==target
            events.append(dict(kind="goal_check",value=nums[0],target=target,success=ok))
            return path if ok else None
        a,b,*rest=nums
        for op in ["*","+","-","/"]:
            if op=="-" and a<=b:continue
            if op=="/" and (b==0 or a%b!=0):continue
            value=int(arithmetic(a,b,op))
            step=dict(a=a,b=b,operator=op,result=value)
            events.append(dict(kind="try",step=step));expansions+=1
            solved=visit((value,*rest),path+[step])
            if solved is not None:return solved
            events.append(dict(kind="backtrack",restored_numbers=list(nums)))
        return None
    path=visit(tuple(numbers),[])
    return dict(problem={"numbers":list(numbers),"target":target},
                operation_order=["*","+","-","integer /"],
                restriction="combine first two remaining numbers, then append remaining numbers",
                events=events,visited_states=visited,generated_children=expansions,
                successful_path=path)

def check_trace(events,target=20):
    """Final answer and currently asserted arithmetic claims are checked separately."""
    claims={};answer=None;retracted=[]
    for e in events:
        if e["kind"]=="claim":claims[e["id"]]=e
        elif e["kind"]=="retract":
            retracted.append(e["id"]);claims.pop(e["id"])
        elif e["kind"]=="answer":answer=e["value"]
    validity={key:bool(np.isclose(arithmetic(e["a"],e["b"],e["operator"]),e["result"]))
              for key,e in claims.items()}
    return dict(final_answer=answer,outcome_correct=answer==target,
                active_claim_validity=validity,active_claims_correct=all(validity.values()),
                retracted_claims=retracted)

def reward_objective(z,rewards,reference,beta=0.0):
    p=softmax(z);r=np.asarray(rewards);ref=np.asarray(reference)
    expected=float(p@r);logratio=np.log(p/ref);kl=float(p@logratio)
    gradient=p*(r-expected)-beta*p*(logratio-kl)
    return expected-beta*kl,gradient,dict(probabilities=p.tolist(),expected_reward=expected,kl_to_reference=kl)

def fit_finite_policy(method,reference=(.05,.15,.5,.3),teacher=(.75,.25,0,0),
                      rewards=(1,1,0,0),beta=.2,steps=5000,learning_rate=.5):
    ref=np.asarray(reference,dtype=float);q=np.asarray(teacher,dtype=float)
    z=np.log(ref);rows=[]
    record={0,1,2,5,10,20,50,100,200,500,1000,2000,steps}
    for step in range(steps+1):
        p=softmax(z)
        if method=="sft":
            loss=float(-np.sum(q*np.log(p)));direction=q-p
            objective=-loss
        else:
            coefficient=beta if method=="reward_with_kl" else 0.
            objective,direction,_=reward_objective(z,rewards,ref,coefficient)
        if step in record:
            _,_,stats=reward_objective(z,rewards,ref,beta)
            rows.append(dict(step=step,objective=float(objective),**stats))
        if step<steps:z+=learning_rate*direction
    return dict(method=method,steps=steps,learning_rate=learning_rate,
                settings="four complete answers, full enumeration at every update",
                trace=rows,final_logits=z.tolist(),final=rows[-1])

def clipped_term(ratio,advantage,epsilon=.2):
    return min(ratio*advantage,np.clip(ratio,1-epsilon,1+epsilon)*advantage)

def ppm_pairwise_loss(scores):
    """First two scores are positive steps, last two negative, all four pairs."""
    s=np.asarray(scores,dtype=float);diff=s[:2,None]-s[None,2:]
    loss=float(np.logaddexp(0,-diff).mean())
    d=-1/(1+np.exp(diff))/4
    grad=np.r_[d.sum(axis=1),-d.sum(axis=0)]
    return loss,grad,diff

def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    checks=[]
    def check(name,value):
        checks.append(dict(name=name,passed=bool(value)))
        if not value:raise AssertionError(name)

    # Independent per-position logits isolate the target mask and its denominator.
    target_probability=np.array([.25,.25,.2,.4,.5,.6,.8,.9])
    probabilities=np.column_stack([target_probability]+[(1-target_probability)/3]*3)
    logits=np.log(probabilities);targets=np.zeros(8,dtype=int)
    roles=["question","question_end","try_multiply","external_fail_feedback",
           "backtrack","try_plus","answer_20","eos"]
    masks={"all_serialized_search":[0,0,1,1,1,1,1,1],
           "external_feedback_as_context":[0,0,1,0,1,1,1,1]}
    mask_results={}
    for name,mask in masks.items():
        loss,gradient=masked_cross_entropy(logits,targets,mask)
        numeric=finite_difference(lambda z:masked_cross_entropy(z,targets,mask)[0],logits)
        error=float(np.max(np.abs(gradient-numeric)))
        mask_results[name]=dict(mask=mask,target_count=sum(mask),loss=loss,
                               gradient=gradient.tolist(),finite_difference_max_error=error)
        check(name+"_gradient",error<1e-9)
    check("external_feedback_zero_direct_gradient",
          np.allclose(mask_results["external_feedback_as_context"]["gradient"][3],0))
    check("different_denominators",masks["all_serialized_search"].count(1)==6 and
          masks["external_feedback_as_context"].count(1)==5)
    search=left_fold_search()
    check("search_reaches_twenty",search["successful_path"][-1]["result"]==20)
    check("search_backtracks",any(e["kind"]=="backtrack" for e in search["events"]))
    check("successful_path",[(s["a"],s["operator"],s["b"],s["result"])
          for s in search["successful_path"]]==[(2,"+",3,5),(5,"*",4,20)])
    check("search_count",search["generated_children"]==6 and len(search["visited_states"])==7)

    bad=dict(kind="claim",id="c1",a=2,b=3,operator="+",result=6)
    good=dict(kind="claim",id="c2",a=2,b=3,operator="+",result=5)
    finish=dict(kind="claim",id="c3",a=5,b=4,operator="*",result=20)
    answer=dict(kind="answer",value=20)
    traces={"clean":[good,finish,answer],
            "unretracted_false_claim":[bad,answer],
            "explicit_recovery":[bad,dict(kind="retract",id="c1"),good,finish,answer]}
    checked={name:dict(events=events,checks=check_trace(events)) for name,events in traces.items()}
    check("outcome_accepts_all",all(x["checks"]["outcome_correct"] for x in checked.values()))
    check("active_claim_check",not checked["unretracted_false_claim"]["checks"]["active_claims_correct"]
          and checked["explicit_recovery"]["checks"]["active_claims_correct"])

    reference=np.array([.05,.15,.5,.3]);teacher=np.array([.75,.25,0,0]);rewards=np.array([1.,1.,0.,0.])
    beta=.2
    z=np.log(reference)+np.array([.3,-.1,.2,-.2])
    objective,gradient,stats=reward_objective(z,rewards,reference,beta)
    numeric=finite_difference(lambda zz:reward_objective(zz,rewards,reference,beta)[0],z)
    check("reward_plus_kl_gradient",np.max(np.abs(gradient-numeric))<1e-9)
    p=softmax(z);sft_gradient=p-teacher
    numeric_sft=finite_difference(lambda zz:-float(teacher@np.log(softmax(zz))),z)
    check("sft_gradient",np.max(np.abs(sft_gradient-numeric_sft))<1e-9)
    initial_objective,initial_gradient,initial_stats=reward_objective(np.log(reference),rewards,reference,0)
    check("initial_reward",np.isclose(initial_objective,.2))
    check("initial_reward_gradient",np.allclose(initial_gradient,[.04,.12,-.10,-.06]))
    optimum=reference*np.exp(rewards/beta);optimum/=optimum.sum()
    runs=[fit_finite_policy(method) for method in ["sft","reward","reward_with_kl"]]
    optimum_error=float(np.max(np.abs(np.array(runs[2]["final"]["probabilities"])-optimum)))
    check("kl_optimum_fit",optimum_error<1e-5)
    check("sft_fit",np.max(np.abs(np.array(runs[0]["final"]["probabilities"])-teacher))<.003)
    check("reward_improves",all(x["final"]["expected_reward"]>.97 for x in runs))
    check("kl_correct_relative_mass",np.isclose(optimum[1]/optimum[0],3))
    check("teacher_correct_relative_mass",teacher[0]/teacher[1]==3)

    group_choices=np.array([0,1,2,2]);group_rewards=rewards[group_choices]
    group_adv=(group_rewards-group_rewards.mean())/group_rewards.std(ddof=0)
    sample_gradient=sum(a*(np.eye(4)[c]-reference)
                        for c,a in zip(group_choices,group_adv))/len(group_choices)
    log_old=np.log(reference)
    surrogate=lambda zz:float(np.mean(group_adv*np.exp(np.log(softmax(zz))[group_choices]-log_old[group_choices])))
    sample_numeric=finite_difference(surrogate,log_old)
    check("grpo_group_advantage",np.allclose(group_adv,[1,1,-1,-1]))
    check("grpo_old_point_gradient",np.allclose(sample_gradient,[.25,.25,-.5,0]) and
          np.max(np.abs(sample_gradient-sample_numeric))<1e-9)
    clip_rows=[]
    for ratio,advantage in [(.7,1.),(1.,1.),(1.4,1.),(.6,-1.),(1.,-1.),(1.4,-1.)]:
        value=float(clipped_term(ratio,advantage))
        derivative=(clipped_term(ratio+1e-6,advantage)-clipped_term(ratio-1e-6,advantage))/2e-6
        clip_rows.append(dict(ratio=ratio,advantage=advantage,value=value,derivative_wrt_ratio=float(derivative)))
    check("clipping_values",np.allclose([x["value"] for x in clip_rows],[.7,1,1.2,-.8,-1,-1.4]))
    check("clipping_gradients",np.allclose([x["derivative_wrt_ratio"] for x in clip_rows],[1,1,0,0,-1,-1]))

    current=np.array([.2,.3,.1,.4]);old=np.array([.4,.1,.2,.3])
    ratio_ref=reference/current
    kappa=ratio_ref-np.log(ratio_ref)-1
    kl=float(current@np.log(current/reference));expect_current=float(current@kappa);expect_old=float(old@kappa)
    check("sample_kl_nonnegative",np.all(kappa>=0))
    check("sample_kl_expectation",np.isclose(kl,expect_current))
    check("old_sampling_changes_expectation",not np.isclose(expect_old,kl))
    sparse=[dict(group_size=g,success_probability=.005,no_success=(1-.005)**g,
                 at_least_one_success=1-(1-.005)**g) for g in [4,16,64,256,1024]]
    identical=np.zeros(4);constant_adv=(identical-identical.mean())/(identical.std(ddof=0)+1e-8)
    check("constant_reward_zero_advantage",np.array_equal(constant_adv,np.zeros(4)))
    check("sparse_no_success",sparse[2]["no_success"]>.72)

    pair_scores=np.array([.8,.6,.2,-.1]);pair_loss,pair_gradient,pair_diff=ppm_pairwise_loss(pair_scores)
    pair_numeric=finite_difference(lambda ss:ppm_pairwise_loss(ss)[0],pair_scores)
    check("ppm_pairwise_gradient",np.max(np.abs(pair_gradient-pair_numeric))<1e-9)
    check("ppm_gradient_signs",np.all(pair_gradient[:2]<0) and np.all(pair_gradient[2:]>0))
    source_numbers=dict(
        journey={"shortcut":[38.6,34.8],"journey":[47.,42.8],"difference_pp":[47-38.6,42.8-34.8]},
        r1_zero_table2={"aime_pass1":71.0,"aime_cons64":86.7},
        r1_32b_table6={"columns":["AIME pass@1","AIME cons@64","MATH500","GPQA Diamond","LiveCodeBench"],
                       "zero":[47.,60.,91.6,55.,40.2],"distill":[72.6,83.3,94.3,62.1,57.2]})
    a=np.array(source_numbers["r1_32b_table6"]["zero"]);b=np.array(source_numbers["r1_32b_table6"]["distill"])
    source_numbers["r1_32b_table6"]["difference_pp"]=(b-a).tolist()
    check("journey_pp",np.allclose(source_numbers["journey"]["difference_pp"],[8.4,8.0]))
    check("distill_pp",np.allclose(b-a,[25.6,23.3,2.7,7.1,17.0]))
    result=dict(settings={"model":"four complete answer logits; no LLM checkpoint",
                          "reference":reference.tolist(),"teacher":teacher.tolist(),"rewards":rewards.tolist(),"beta":beta},
                response_masks={"roles":roles,"targets":targets.tolist(),"probabilities":probabilities.tolist(),"results":mask_results},
                search_serialization=search,trace_checks=checked,
                objective_gradients={"point_logits":z.tolist(),"point_probabilities":p.tolist(),"regularized_objective":objective,
                    "gradient":gradient.tolist(),"finite_difference":numeric.tolist(),"sft_gradient":sft_gradient.tolist(),
                    "sft_finite_difference":numeric_sft.tolist(),"initial_reward":initial_objective,"initial_gradient":initial_gradient.tolist()},
                policy_training={"runs":runs,"kl_optimum":optimum.tolist(),"max_fit_error":optimum_error},
                group_relative={"choices":group_choices.tolist(),"rewards":group_rewards.tolist(),"mean":float(group_rewards.mean()),
                    "population_std":float(group_rewards.std(ddof=0)),"advantages":group_adv.tolist(),
                    "gradient_at_old":sample_gradient.tolist(),"finite_difference":sample_numeric.tolist(),"clip_examples":clip_rows},
                kl_single_sample={"reference":reference.tolist(),"current":current.tolist(),"old":old.tolist(),
                    "kappa":kappa.tolist(),"current_expectation":expect_current,"current_kl":kl,"old_expectation":expect_old},
                sparse_rewards={"groups":sparse,"all_zero_advantages":constant_adv.tolist(),"epsilon":1e-8},
                ppm_pairwise={"scores":pair_scores.tolist(),"pair_differences":pair_diff.tolist(),"mean_loss":pair_loss,
                              "gradient":pair_gradient.tolist(),"finite_difference":pair_numeric.tolist()},
                source_arithmetic=source_numbers,checks=checks,passed=all(c["passed"] for c in checks))
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.8))
    labels={"sft":"Teacher-trace SFT","reward":"Outcome reward","reward_with_kl":"Outcome reward + KL"}
    colors={"sft":"#ff7f0e","reward":"#2ca02c","reward_with_kl":"#d62728"}
    for run in runs:
        left.plot([x["step"] for x in run["trace"]],[x["expected_reward"] for x in run["trace"]],marker=".",color=colors[run["method"]],label=labels[run["method"]])
    left.set(xlabel="Full-enumeration update",ylabel="Probability of a correct answer",ylim=(0,1.04),xscale="symlog")
    left.set_xlim(0,runs[0]["steps"]);left.set_xticks([0,1,10,100,1000,5000],labels=["0","1","10","100","1000","5000"])
    left.grid(alpha=.2)
    xs=np.arange(4);w=.2
    bars=[("Reference",reference)]+[(labels[r["method"]],r["final"]["probabilities"]) for r in runs]
    for i,(label,values) in enumerate(bars):right.bar(xs+(i-1.5)*w,values,w,color=["#1f77b4","#ff7f0e","#2ca02c","#d62728"][i],label=label)
    right.set_xticks(xs,labels=["A correct","B correct","C wrong","D wrong"])
    right.set(ylabel="Final probability",ylim=(0,1.04));right.grid(axis="y",alpha=.2)
    handles,legends=right.get_legend_handles_labels()
    fig.legend(handles,legends,loc="lower center",bbox_to_anchor=(.5,.01),ncol=4,frameon=False)
    fig.suptitle("The same initial distribution, three explicitly different objectives")
    fig.subplots_adjust(bottom=.23,top=.88,wspace=.28)
    fig.savefig(FIG/"policy-objectives.png",dpi=160);plt.close(fig)

    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(OUT/"results.json"),"checks":len(checks),"passed":result["passed"],
                      "figure":str(FIG/"policy-objectives.png"),"kl_optimum_max_error":optimum_error}))
if __name__=="__main__":
    main()
