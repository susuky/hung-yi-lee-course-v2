"""Small, exact experiments for pre-training and alignment.
Run: .qa/torch-env/Scripts/python.exe experiments/pretrain_alignment_examples.py
All numbers use explicit synthetic settings or labelled arithmetic from primary tables.
"""
from __future__ import annotations
import itertools
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/pretrain-alignment"
ASSETS = ROOT / "assets/experiments/pretrain-alignment"
OUT.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)
checks = []

def check(name, condition):
    checks.append({"name": name, "passed": bool(condition)})
    if not condition:
        raise AssertionError(name)

def softmax(z):
    z = np.asarray(z, dtype=float)
    v = np.exp(z - z.max(axis=-1, keepdims=True))
    return v / v.sum(axis=-1, keepdims=True)

def target_loss(z, targets, mask):
    p = softmax(z)
    ids = np.arange(len(targets))
    return float(-(np.log(p[ids, targets]) * mask).sum() / mask.sum())

def finite_difference(fn, x, eps=1e-6):
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        plus, minus = x.copy(), x.copy()
        plus[idx] += eps
        minus[idx] -= eps
        g[idx] = (fn(plus) - fn(minus)) / (2 * eps)
    return g

# 1. Loss mask: context tokens remain available; direct logit losses differ.
z = np.array([[1.0, 0.0, -1.0, .5], [.2, .8, -.4, 0.0],
              [.1, -.2, .9, -.4], [1.2, -.1, .2, -.3],
              [.3, 1.0, -.2, .1], [-.3, .2, -.1, 1.1]])
targets = np.array([0, 1, 2, 0, 1, 3])
mask = np.array([0., 0., 1., 1., 1., 1.])
p = softmax(z)
onehot = np.eye(4)[targets]
grad = (p - onehot) * mask[:, None] / mask.sum()
fd = finite_difference(lambda a: target_loss(a, targets, mask), z)
loss_group = {
    "position_labels": ["prompt-1", "prompt-2", "answer-1", "answer-2", "answer-3", "EOS"],
    "logits": z.tolist(), "target_ids": targets.tolist(), "response_mask": mask.tolist(),
    "probabilities_at_targets": p[np.arange(6), targets].tolist(),
    "all_token_mean_loss": target_loss(z, targets, np.ones(6)),
    "response_token_mean_loss": target_loss(z, targets, mask),
    "response_token_sum_loss": target_loss(z, targets, mask) * 4,
    "response_logit_gradient": grad.tolist(),
    "finite_difference_max_error": float(np.max(np.abs(grad - fd))),
    "flows": {
        "SFT": {"input": "user question + assistant + answer", "loss": "answer + EOS"},
        "RT": {"input": "assistant + answer", "loss": "answer + EOS"},
        "NIFT_example": {"input": "web prefix + teacher continuation", "loss": "teacher continuation + EOS"}
    },
    "scope": "Independent logits check direct loss derivatives; the context embedding graph is not modelled."
}
check("masked direct logit gradients are zero", np.max(np.abs(grad[:2])) == 0)
check("response gradients agree with finite differences", np.max(np.abs(grad-fd)) < 1e-8)
check("mean gradient rows sum to zero", np.max(np.abs(grad.sum(axis=1))) < 1e-15)

# 2. Two autoregressive models: one changed first branch, 19 shared conditionals.
def initial(which):
    return {"A0": .51, "B0": .49} if which == "base" else {"A0": .49, "B0": .51}

def distribution(which, prefix):
    if not prefix:
        return initial(which)
    return {prefix[0][0] + str(len(prefix)): 1.0}

def generate(which, length=20):
    seq = []
    for _ in range(length):
        dist = distribution(which, seq)
        seq.append(max(dist, key=dist.get))
    return seq

base_seq, aligned_seq = generate("base"), generate("aligned")
rank_rows = []
for j, token in enumerate(aligned_seq):
    dist = distribution("base", aligned_seq[:j])
    rank = 1 + sum(v > dist.get(token, 0.0) for v in dist.values())
    rank_rows.append({"position": j + 1, "aligned_token": token,
                      "base_probability_same_prefix": dist.get(token, 0.0), "base_rank": rank})
rank_group = {
    "base_greedy": base_seq, "aligned_greedy": aligned_seq, "common_prefix_rows": rank_rows,
    "rank1_fraction": sum(r["base_rank"] == 1 for r in rank_rows) / 20,
    "free_generation_position_agreement": sum(a == b for a,b in zip(base_seq, aligned_seq))/20,
    "initial_total_variation": sum(abs(initial("base")[k]-initial("aligned")[k]) for k in initial("base"))/2,
    "base_probability_of_A_sequence": .51, "base_probability_of_B_sequence": .49,
    "same_argmax_example": {"p": [.7,.1,.1,.1], "q": [.4,.3,.2,.1], "total_variation": .3}
}
check("common-prefix 19 of 20 unshifted", rank_group["rank1_fraction"] == .95)
check("free paths disagree at all positions", rank_group["free_generation_position_agreement"] == 0)
check("initial total variation 0.02", math.isclose(rank_group["initial_total_variation"], .02))

# 3. Constant EOS probability, sampled decoding; content tokens exclude EOS.
def eos_stats(eos_p, cap=20):
    q = 1-eos_p
    masses = [q**n * eos_p for n in range(cap)] + [q**cap]
    return {
        "eos_probability": eos_p, "cap_content_tokens": cap,
        "mean_content_without_cap": q/eos_p,
        "probability_reaching_cap_without_EOS": q**cap,
        "mean_content_with_cap": sum(n*v for n,v in enumerate(masses)),
        "survival_sum_mean": sum(q**j for j in range(1, cap+1)),
        "distribution_for_min_length_cap": masses,
    }
eos_group = [eos_stats(.02), eos_stats(.2)]
for e in eos_group:
    check(f"EOS mass sums to one p={e['eos_probability']}", math.isclose(sum(e["distribution_for_min_length_cap"]),1))
    check(f"EOS tail sum matches expectation p={e['eos_probability']}", math.isclose(e["mean_content_with_cap"], e["survival_sum_mean"]))
eos_bias = math.log((.2/.8)/(.02/.98))
check("EOS logit bias yields 0.2", math.isclose(softmax([math.log(.98), math.log(.02)+eos_bias])[1], .2))

# 4. A fitted-loss-shaped toy curve. N and D are normalized units, not real parameter counts.
A, B, alpha, beta, E, C = 2., 1., .5, .5, 1., 600.
def compute_optimum(c):
    g = (alpha*A/(beta*B))**(1/(alpha+beta))
    n = g * (c/6)**(beta/(alpha+beta))
    d = (c/6)/n
    return n,d
def fitted_loss(n,d):
    return E+A/n**alpha+B/d**beta
n_star, d_star = compute_optimum(C)
compute_rows = [{"N": n, "D": C/(6*n), "training_FLOPs_units": C,
                 "loss": fitted_loss(n,C/(6*n)), "serving_FLOPs_for_100_tokens": 2*n*100}
                for n in [1.,10.,20.,100.]]
fd_compute = (fitted_loss(n_star+1e-4,100/(n_star+1e-4))-fitted_loss(n_star-1e-4,100/(n_star-1e-4)))/2e-4
compute_group = {"coefficients":{"A":A,"B":B,"alpha":alpha,"beta":beta,"E":E,"C":C},
                 "rows":compute_rows, "optimum":{"N":n_star,"D":d_star,"loss":fitted_loss(n_star,d_star)},
                 "finite_difference_at_optimum":fd_compute,
                 "four_times_compute_optimum":dict(zip(["N","D"],compute_optimum(4*C)))}
check("compute optimum 20 and 5", math.isclose(n_star,20) and math.isclose(d_star,5))
check("compute derivative at optimum", abs(fd_compute)<1e-8)
check("4x budget doubles N and D for equal exponents", np.allclose(compute_optimum(4*C),[40,10]))

# 5. Same example count versus same token budget: auditable counts, no model-score claim.
selection = [
    {"id":"A1","topic":"explain","tokens":100,"verified":True},
    {"id":"A2","topic":"explain","tokens":90,"verified":True},
    {"id":"B1","topic":"extract","tokens":40,"verified":True},
    {"id":"C1","topic":"translate","tokens":35,"verified":True},
    {"id":"D1","topic":"calculate","tokens":25,"verified":True},
    {"id":"E1","topic":"code","tokens":20,"verified":False},
]
longest = sorted(selection,key=lambda r:r["tokens"],reverse=True)[:2]
eligible = [r for r in selection if r["verified"]]
subsets = [list(c) for k in range(len(eligible)+1) for c in itertools.combinations(eligible,k)]
feasible = [c for c in subsets if sum(r["tokens"] for r in c)<=100]
diverse = max(feasible,key=lambda c:(len({r["topic"] for r in c}),sum(r["tokens"] for r in c)))
def describe(rows):
    return {"ids":[r["id"] for r in rows],"examples":len(rows),"tokens":sum(r["tokens"] for r in rows),
            "topics":sorted({r["topic"] for r in rows})}
budget_group = {"data":selection,"two_longest":describe(longest),"100_token_verified_coverage":describe(diverse),
                "objective":"Maximize distinct topic coverage under a 100-token budget; tie-break by used tokens."}
check("two longest cost 190 tokens and cover one topic", describe(longest)["tokens"]==190 and len(describe(longest)["topics"])==1)
check("100-token coverage selects three topics", describe(diverse)["tokens"]==100 and len(describe(diverse)["topics"])==3)

# 6. Finite-sampling knownness. Ten greedy prompts and 16 stochastic draws per prompt.
def classify(greedy_correct, sample_correct):
    if sum(greedy_correct)==10: return "HighlyKnown"
    if sum(greedy_correct)>0: return "MaybeKnown"
    return "WeaklyKnown" if sum(sample_correct)>0 else "Unknown"
known_examples = [
    {"name":"H","greedy":[1]*10,"samples":[1]*160},
    {"name":"M","greedy":[1,0]*5,"samples":[0]*160},
    {"name":"W","greedy":[0]*10,"samples":[1]+[0]*159},
    {"name":"U","greedy":[0]*10,"samples":[0]*160},
]
for row in known_examples:
    row["class"]=classify(row["greedy"],row["samples"])
known_group = {"examples":known_examples,"sampling_zero_probabilities":[
    {"iid_success_probability":p,"draws":160,"probability_zero_success":(1-p)**160} for p in [.005,.01,.02]],
    "zero_of_160_one_sided_95_percent_upper_p":1-.05**(1/160),
    "scope":"Binomial calculations assume independent identical draws; SliCK uses 10 different prompt contexts."}
check("all four knownness categories", [r["class"] for r in known_examples]==["HighlyKnown","MaybeKnown","WeaklyKnown","Unknown"])

# 7. Answer-conditioned accuracy and coverage: SliCK Table 3, early-stop columns.
coverage, acc_answered, acc_all = .587, .618, .43
correct, wrong, abstain = coverage*acc_answered, coverage*(1-acc_answered), 1-coverage
threshold = (acc_all-correct)/((1-acc_all)-wrong)
coverage_group = {"table_source":"2405.05904v3 Table 3; early-stop IDK and D 50/50 rows",
    "answer_coverage":coverage,"accuracy_given_answered":acc_answered,
    "all_question_correct_fraction":correct,"all_question_wrong_fraction":wrong,"abstain_fraction":abstain,
    "answer_all_correct_fraction":acc_all,"answer_all_wrong_fraction":1-acc_all,
    "wrong_answer_cost_break_even":threshold,"utilities":[
        {"wrong_cost":cost,"IDK":correct-cost*wrong,"answer_all":acc_all-cost*(1-acc_all)} for cost in [0,.1,.5,1]]}
check("coverage outcomes sum to one", math.isclose(correct+wrong+abstain,1))
check("utility equal at threshold", math.isclose(correct-threshold*wrong,acc_all-threshold*(1-acc_all)))

# 8. Fixed value vector, changing activation. Neutral vocabulary [A,B].
def gelu(x):
    return .5*x*(1+math.erf(x/math.sqrt(2)))
value = np.array([2.,-1.])
activation_rows = []
for key_dot in [1.,-.5]:
    m=gelu(key_dot)
    logits=m*value
    activation_rows.append({"key_dot":key_dot,"gelu":m,"value":value.tolist(),"logits":logits.tolist(),
                            "probabilities_A_B":softmax(logits).tolist()})
activation_group = {"rows":activation_rows,
    "positive_scaling_regions":[{"x":x,"gelu_positive":gelu(x)>0,"gelu_after_scale_positive":gelu(2*x)>0}
                               for x in [-2.,-.5,0.,.5,2.]],
    "relative_odds_A_B":[math.exp(r["logits"][0]-r["logits"][1]) for r in activation_rows],
    "scope":"Exact GELU toy with fixed values. The real GPT2 DPO model also has small distributed weight changes."}
check("fixed value can change preferred token", np.argmax(activation_rows[0]["probabilities_A_B"])==0 and np.argmax(activation_rows[1]["probabilities_A_B"])==1)
check("positive scaling keeps GELU sign region", all(r["gelu_positive"]==r["gelu_after_scale_positive"] for r in activation_group["positive_scaling_regions"]))

# 9. Arithmetic from source tables, with experimental scopes attached.
source_group = {
    "Physics3_1_Figure3":{"single_percent":9.7,"multi5_permute_percent":96.6,"gain_pp":96.6-9.7,
                         "scope":"bioS 100k people; repeated pretraining; train/test QA split by person"},
    "NIFT_Llama3_8B_instruct":{"original":{"MTBench":7.86,"OLL":66.87},
        "base_adapter_added":{"MTBench":8.21,"OLL":60.10},"delta_MTBench":8.21-7.86,"delta_OLL_pp":60.10-66.87},
    "Long_is_more_Figure1":{"Alpaca_1k_longest_win":46.3,"tie":25.4,"lose":28.3,
        "win_among_decided":46.3/(46.3+28.3),"non_loss_fraction":(46.3+25.4)/100},
    "LIMA":{"examples":1000,"dataset_tokens_approx":750000,"full_15_epoch_token_presentations_approx":750000*15,
            "scope":"Token-product before truncation/packing; final checkpoint selected on dev between epochs 5 and 10"},
}
check("preference percentages sum to 100", math.isclose(46.3+25.4+28.3,100))
check("NIFT metrics move in opposite directions", source_group["NIFT_Llama3_8B_instruct"]["delta_MTBench"]>0 and source_group["NIFT_Llama3_8B_instruct"]["delta_OLL_pp"]<0)

# Three plots use only computed curves/table arithmetic above.
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(9.2,4.8))
ns=np.geomspace(1,100,500)
ax.plot(ns,[fitted_loss(n,100/n) for n in ns],color="#166a8f",lw=2.4)
ax.scatter([20],[fitted_loss(20,5)],color="#b94b2f",s=55,zorder=5)
ax.annotate("N=20, D=5\nloss=1.894427",(20,fitted_loss(20,5)),xytext=(35,2.3),
            arrowprops={"arrowstyle":"->","color":"#555"})
ax.set(xscale="log",xlabel="Model size N (normalized units)",ylabel="Fitted loss",
       title="Fixed training budget: 6ND = 600")
ax.grid(alpha=.2);fig.tight_layout();fig.savefig(ASSETS/"compute-allocation.png",dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11.4,4.4))
for e,color in zip(eos_group,["#166a8f","#b94b2f"]):
    ep=e["eos_probability"]; xs=np.arange(21)
    axes[0].plot(xs,(1-ep)**xs,label=f"P(EOS)={ep}",color=color,lw=2)
    axes[1].bar(xs,e["distribution_for_min_length_cap"],alpha=.55,color=color,label=f"P(EOS)={ep}")
axes[0].set(xlabel="Content tokens n",ylabel="P(L >= n)",title="Survival before EOS")
axes[1].set(xlabel="Content tokens, capped at 20",ylabel="Probability",title="The bar at 20 includes unfinished sequences")
for ax in axes: ax.legend();ax.grid(alpha=.18)
fig.tight_layout();fig.savefig(ASSETS/"eos-length.png",dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(9.2,3.9))
left=np.zeros(2)
for vals,label,color in [([acc_all,correct],"Correct","#2b8b72"),([1-acc_all,wrong],"Wrong","#bc6353"),([0,abstain],"Abstain","#c3ccd2")]:
    ax.barh(["Answer all","IDK training"],vals,left=left,label=label,color=color)
    for j,v in enumerate(vals):
        if v>.02:ax.text(left[j]+v/2,j,f"{100*v:.2f}%",ha="center",va="center",color="white" if label!="Abstain" else "#223")
    left+=np.array(vals)
ax.set(xlim=(0,1),xlabel="Fraction of all test questions",title="SliCK Table 3: coverage and conditional accuracy together")
ax.legend(ncols=3,loc="upper center",bbox_to_anchor=(.5,-.22));fig.tight_layout()
fig.savefig(ASSETS/"coverage-accuracy.png",dpi=160,bbox_inches="tight");plt.close(fig)

result={"loss_mask":loss_group,"common_prefix":rank_group,"EOS":{"rows":eos_group,"logit_bias_002_to_02":eos_bias},
        "compute":compute_group,"selection_budget":budget_group,"knownness":known_group,
        "coverage_accuracy":coverage_group,"activation":activation_group,"source_arithmetic":source_group,
        "checks":checks,"figures":[str(p.relative_to(ROOT)).replace("\\","/") for p in sorted(ASSETS.glob("*.png"))]}
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"groups":9,"checks":len(checks),"all_passed":all(c["passed"] for c in checks),
                  "results":"experiments/output/pretrain-alignment/results.json","figures":result["figures"]},ensure_ascii=False))
