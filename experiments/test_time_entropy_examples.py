"""Exact small examples for autoregressive entropy and test-time updates.
Run: .qa/torch-env/Scripts/python.exe experiments/test_time_entropy_examples.py
Custom settings: import distribution, gradients, adapt; default checks stay fixed.
"""
from pathlib import Path
import itertools,json,math,hashlib
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/test-time-entropy"
FIG=ROOT/"assets/figures/test-time-entropy"

def sigmoid(x):
    return 1/(1+np.exp(-np.asarray(x,dtype=np.float64)))

def binary_entropy(p):
    return -p*np.log(p)-(1-p)*np.log1p(-p)

def distribution(theta):
    """Two tokens: first A/B, then 0/1. theta=(root,A-child,B-child) logits."""
    a,b,c=sigmoid(theta)
    return np.array([a*b,a*(1-b),(1-a)*c,(1-a)*(1-c)])

def token_cost(theta):
    a,b,c=sigmoid(theta)
    return np.array([binary_entropy(a)+binary_entropy(b)]*2+
                    [binary_entropy(a)+binary_entropy(c)]*2)

def score(theta):
    a,b,c=sigmoid(theta)
    return np.array([[1-a,1-b,0],[1-a,-b,0],[-a,0,1-c],[-a,0,-c]])

def direct_path_gradient(theta):
    a,b,c=sigmoid(theta)
    d=np.array(theta,dtype=float)
    d=-sigmoid(d)*(1-sigmoid(d))*d
    return np.array([[d[0],d[1],0],[d[0],d[1],0],
                     [d[0],0,d[2]],[d[0],0,d[2]]])

def gradients(theta):
    p=distribution(theta); ht=token_cost(theta); s=score(theta)
    local=np.sum(p[:,None]*direct_path_gradient(theta),axis=0)
    selection=np.sum(p[:,None]*ht[:,None]*s,axis=0)
    seq=np.sum(p[:,None]*(-np.log(p))[:,None]*s,axis=0)
    return {"local":local,"selection":selection,"full":local+selection,"sequence":seq}

def entropy(theta):
    p=distribution(theta)
    return float(-np.dot(p,np.log(p)))

def finite_difference(fn,theta,step=1e-5):
    theta=np.asarray(theta,dtype=float)
    ans=[]
    for i in range(len(theta)):
        d=np.zeros_like(theta);d[i]=step
        ans.append((fn(theta+d)-fn(theta-d))/(2*step))
    return np.asarray(ans)

def torch_entropy_gradient(theta):
    z=torch.tensor(theta,dtype=torch.float64,requires_grad=True)
    a,b,c=z.sigmoid().unbind()
    p=torch.stack((a*b,a*(1-b),(1-a)*c,(1-a)*(1-c)))
    h=-(p*p.log()).sum()
    h.backward()
    return float(h.detach()),z.grad.detach().numpy()

def adapt(theta,steps=12,lr=.5,method="full"):
    """Deterministic expectation update; an exact four-answer toy model."""
    z=np.asarray(theta,dtype=float).copy()
    rows=[]
    for k in range(steps+1):
        p=distribution(z)
        rows.append({"step":k,"theta":z.tolist(),"entropy_nats":entropy(z),
                     "prob_A":float(p[:2].sum()),
                     "correct_mass_if_B_is_valid":float(p[2:].sum()),
                     "probabilities":p.tolist()})
        if k<steps:z-=lr*gradients(z)[method]
    return rows

def loo_enumeration(theta,G=2):
    p=distribution(theta);h=token_cost(theta);s=score(theta)
    no_base=np.zeros(3);loo=np.zeros(3);in_batch=np.zeros(3)
    second=np.zeros(3);second_loo=np.zeros(3);total=0.
    for ids in itertools.product(range(4),repeat=G):
        ids=np.asarray(ids);mass=float(np.prod(p[ids]));total+=mass
        costs=h[ids];scores=s[ids]
        raw=(costs[:,None]*scores).mean(0)
        baseline=(costs.sum()-costs)/(G-1)
        lo=((costs-baseline)[:,None]*scores).mean(0)
        biased=((costs-costs.mean())[:,None]*scores).mean(0)
        no_base+=mass*raw;loo+=mass*lo;in_batch+=mass*biased
        second+=mass*raw**2;second_loo+=mass*lo**2
    return {"G":G,"joint_batch_mass":total,"raw_mean":no_base.tolist(),
            "leave_one_out_mean":loo.tolist(),"in_batch_mean":in_batch.tolist(),
            "raw_variance":(second-no_base**2).tolist(),
            "leave_one_out_variance":(second_loo-loo**2).tolist()}

def variable_length_example():
    # Stochastic EOS: root (EOS=.2,A=.8); after A (EOS=.5,B=.5);
    # after AB, EOS probability=1. EOS is counted in sequence length.
    p=np.array([.2,.4,.4]);length=np.array([1,2,3])
    ht=np.array([binary_entropy(.2),
                 binary_entropy(.2)+math.log(2),
                 binary_entropy(.2)+math.log(2)])
    H=float(-np.dot(p,np.log(p)))
    ratio_g2=0
    for i,j in itertools.product(range(3),repeat=2):
        ratio_g2+=p[i]*p[j]*(ht[i]+ht[j])/(length[i]+length[j])
    return {"paths":["EOS","A EOS","A B EOS"],"probabilities":p.tolist(),
            "length_including_EOS":length.tolist(),"token_entropy_sum":ht.tolist(),
            "entropy_nats":H,"expected_token_entropy_sum":float(np.dot(p,ht)),
            "expected_length":float(np.dot(p,length)),
            "population_entropy_per_expected_token":H/float(np.dot(p,length)),
            "expected_per_sequence_normalized_cost":float(np.dot(p,ht/length)),
            "expected_batch_ratio_G2":float(ratio_g2)}

def ctc_example():
    paths=list(itertools.product(["blank","a"],repeat=2))
    # Standard CTC order: merge adjacent repeats, then remove blanks.
    def collapse(tokens):
        merged=[t for i,t in enumerate(tokens) if i==0 or t!=tokens[i-1]]
        return "".join(t for t in merged if t!="blank")
    mass={}
    rows=[]
    for path in paths:
        text=collapse(path);mass[text]=mass.get(text,0)+.25
        rows.append({"frame_path":list(path),"output":text,"probability":.25})
    h=-sum(p*math.log(p) for p in mass.values())
    return {"rows":rows,"transcript_distribution":mass,
            "frame_path_entropy_nats":2*math.log(2),"transcript_entropy_nats":h}

def score_from_beam(theta,k):
    p=distribution(theta);ht=token_cost(theta);s=score(theta)
    ids=np.argsort(-p,kind="stable")[:k]
    # Equally averaged top-k candidates, like a beam candidate batch.
    g=(direct_path_gradient(theta)[ids]+ht[ids,None]*s[ids]).mean(0)
    return {"k":k,"selected_indices":ids.tolist(),"selected_answers":[["A0","A1","B0","B1"][i] for i in ids],
            "mean_surrogate_gradient":g.tolist(),
            "difference_from_exact":(g-gradients(theta)["full"]).tolist()}

def as_json(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    z=np.array([0.,math.log(9),0.])
    p=distribution(z);ht=token_cost(z);g=gradients(z)
    torch_h,torch_g=torch_entropy_gradient(z);fd=finite_difference(entropy,z)
    checks=[]
    def check(name,condition):
        checks.append({"name":name,"passed":bool(condition)})
        if not condition:raise AssertionError(name)
    check("joint probabilities sum to one",np.isclose(p.sum(),1))
    check("four answers are .45 .05 .25 .25",np.allclose(p,[.45,.05,.25,.25]))
    check("chain entropy equals full enumeration",np.isclose(entropy(z),p@ht))
    check("direct plus selection agrees with finite differences",np.allclose(g["full"],fd,atol=1e-9))
    check("independent PyTorch autograd agrees",np.allclose(torch_g,g["full"],atol=1e-12))
    check("sequence estimator gradient agrees",np.allclose(g["sequence"],g["full"],atol=1e-12))
    check("fixed-prefix root gradient is zero",abs(g["local"][0])<1e-12)
    check("selection root gradient is negative",g["selection"][0]<0)
    check("expected score is zero",np.allclose(p@score(z),0,atol=1e-12))
    sampled_nll_direct=-p@score(z)
    check("same-model frozen sampled NLL has zero expected gradient",np.allclose(sampled_nll_direct,0,atol=1e-12))
    same_conditional=np.array([.3,math.log(3),math.log(3)])
    check("equal child entropy cancels selection term",np.allclose(gradients(same_conditional)["selection"],0,atol=1e-12))
    rng=np.random.default_rng(11);random_errors=[]
    for trial in range(7):
        zz=rng.normal(0,1.3,3)
        error=float(np.max(np.abs(gradients(zz)["full"]-finite_difference(entropy,zz))))
        random_errors.append(error)
        check(f"finite difference at independently chosen logits {trial}",error<1e-9)
    b2=loo_enumeration(z,2);b3=loo_enumeration(z,3)
    for b in [b2,b3]:
        n=b["G"]
        check(f"LOO preserves policy-gradient expectation G={n}",np.allclose(b["leave_one_out_mean"],g["selection"],atol=1e-12))
        check(f"self-containing baseline attenuates G={n}",np.allclose(b["in_batch_mean"],(n-1)/n*g["selection"],atol=1e-12))
        check(f"batch enumeration has total probability one G={n}",abs(b["joint_batch_mass"]-1)<1e-12)
    full=adapt(z);local=adapt(z,method="local")
    check("full update lowers entropy after first step",full[1]["entropy_nats"]<full[0]["entropy_nats"])
    check("exact full update increases A mass",full[1]["prob_A"]>full[0]["prob_A"])
    check("local-only symmetric root stays .5",all(abs(r["prob_A"]-.5)<1e-12 for r in local))
    check("if valid answers are B, entropy step decreases success",full[1]["correct_mass_if_B_is_valid"]<.5)
    var=variable_length_example()
    check("EOS path probabilities sum to one",sum(var["probabilities"])==1)
    check("variable-length entropy chain rule",np.isclose(var["entropy_nats"],var["expected_token_entropy_sum"]))
    check("expected length includes sampled EOS",np.isclose(var["expected_length"],2.2))
    check("normalizing each response changes the value",abs(var["expected_per_sequence_normalized_cost"]-var["population_entropy_per_expected_token"])>.01)
    ctc=ctc_example()
    check("CTC collapsed mass is empty .25 and a .75",ctc["transcript_distribution"]=={"":.25,"a":.75})
    check("collapsing reduces entropy in this example",ctc["transcript_entropy_nats"]<ctc["frame_path_entropy_nats"])
    beam=score_from_beam(z,2)
    check("equal top-beam averaging differs from sampling expectation",np.max(np.abs(beam["difference_from_exact"]))>.01)
    wer={"corrupted_librispeech":{"source":22.53,"greedy_em":21.91,"em_tok":20.77,"em_tok_b":19.15},
         "l2_arctic":{"source":19.35,"greedy_em":18.77,"em_tok":17.05,"em_tok_b":16.21},
         "mls":{"source":24.58,"greedy_em":24.08,"em_tok":24.07,"em_tok_b":22.63}}
    for row in wer.values():
        row["em_tok_to_beam_pp"]=row["em_tok"]-row["em_tok_b"]
        row["source_to_beam_relative_error_reduction_pct"]=100*(row["source"]-row["em_tok_b"])/row["source"]
    result={"settings":{"theta":z.tolist(),"a_b_c":sigmoid(z).tolist(),"log_base":"e","sequence_length":2,"adapt_lr":.5,"adapt_steps":12},
            "four_answers":{"names":["A0","A1","B0","B1"],"probabilities":p,"token_entropy_cost":ht,
                           "sequence_nll":-np.log(p),"entropy_nats":entropy(z),"expected_token_entropy":p@ht},
            "gradients":{**g,"finite_difference":fd,"torch_autograd":torch_g,"random_fd_errors":random_errors,
                         "same_model_sampled_nll_direct":sampled_nll_direct},
            "baseline_enumeration":[b2,b3],"adaptation":{"exact_full":full,"local_only":local},
            "variable_length":var,"ctc":ctc,"beam_counterexample":beam,"paper_wer":wer,
            "checks":checks,"all_passed":all(x["passed"] for x in checks)}
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,default=as_json),encoding="utf-8")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    axes[0].bar(["A0","A1","B0","B1"],p,color=["#24769c"]*2+["#dc8740"]*2)
    axes[0].set(ylabel="Probability",ylim=(0,.55),title="Four possible answers")
    for i,v in enumerate(p):axes[0].text(i,v+.01,f"{v:.2f}",ha="center")
    xpos=np.arange(3);w=.24
    for offset,(label,vals,col) in enumerate([("Fixed-prefix",g["local"],"#c3933c"),("Selection",g["selection"],"#799b57"),("Full",g["full"],"#24769c")]):
        axes[1].bar(xpos+(offset-1)*w,vals,w,label=label,color=col)
    axes[1].axhline(0,color="#555",lw=.8)
    axes[1].set(xticks=xpos,xticklabels=["root u","A child v","B child w"],ylabel="Entropy gradient",title="Which parameter moves?")
    axes[1].legend(loc="lower right",fontsize=9)
    fig.savefig(FIG/"four-answer-gradients.svg");fig.savefig(FIG/"four-answer-gradients.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    for rows,label,col in [(full,"Full gradient","#24769c"),(local,"Fixed-prefix only","#dc8740")]:
        axes[0].plot([r["step"] for r in rows],[r["entropy_nats"] for r in rows],marker="o",label=label,color=col)
        axes[1].plot([r["step"] for r in rows],[r["correct_mass_if_B_is_valid"] for r in rows],marker="o",label=label,color=col)
    axes[0].set(xlabel="Update step",ylabel="Sequence entropy (nats)",title="Objective used for adaptation")
    axes[1].set(xlabel="Update step",ylabel="Probability of a valid answer",ylim=(0,1),title="If the two B answers are valid")
    axes[0].legend();axes[1].legend()
    fig.savefig(FIG/"entropy-and-answer-quality.svg");fig.savefig(FIG/"entropy-and-answer-quality.png",dpi=150);plt.close(fig)
    print(json.dumps({"checks":len(checks),"passed":result["all_passed"],"entropy":entropy(z),"gradient":g["full"].tolist(),"first_update":full[1],"output":str(OUT.relative_to(ROOT)/"results.json")},ensure_ascii=False))
if __name__=="__main__":main()
