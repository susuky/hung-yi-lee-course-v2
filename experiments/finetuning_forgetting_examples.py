"""Post-training: explicit loss masks, fixed-budget replay and rank-limited updates.
Run from the project root with the project's torch environment. All training data
below are synthetic. The training experiment uses 8-by-8 linear maps; the other
sections use explicit small tensors. Values describe these constructed examples.
"""
from __future__ import annotations

import itertools
import json
import math
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

OUT = Path("experiments/output/finetuning-forgetting")
FIG = Path("assets/figures/finetuning-forgetting")
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
CHECKS = []

def check(name, condition, detail=None):
    CHECKS.append({"name": name, "passed": bool(condition), "detail": detail})
    if not condition:
        raise AssertionError(name)

def scalar(x):
    return float(x.detach()) if torch.is_tensor(x) else float(x)

def half_squared(W, X, Y):
    return 0.5 * ((X @ W.T - Y) ** 2).sum(dim=-1).mean()

def json_metrics():
    labels = ["neutral", "happy", "sad", "angry"]
    early = ['{"answer":"curiosity"}', '{"answer":"happy"}',
             '{"answer":"neutral"}', '{"answer":"angry"}']
    later = ['answer: neutral', '{"answer":"happy"}', 'answer: sad',
             '{"answer":"angry"}']
    def evaluate(outputs):
        rows = []
        for gold, raw in zip(labels, outputs):
            semantic = raw.split(":")[-1].strip(' "{}')
            valid = False
            try:
                value = json.loads(raw)
                valid = isinstance(value, dict) and set(value) == {"answer"} and isinstance(value["answer"], str)
                if valid:
                    semantic = value["answer"]
            except json.JSONDecodeError:
                pass
            rows.append({"gold": gold, "output": raw, "semantic_correct": semantic == gold,
                         "json_schema_valid": valid, "joint_success": valid and semantic == gold})
        return {"rows": rows, "semantic_accuracy": sum(r["semantic_correct"] for r in rows)/4,
                "format_accuracy": sum(r["json_schema_valid"] for r in rows)/4,
                "joint_accuracy": sum(r["joint_success"] for r in rows)/4}
    result = {"scope": "Four deliberately constructed responses; not model-generated benchmark outputs.",
              "early": evaluate(early), "later": evaluate(later)}
    check("semantic_rises_while_joint_stays", result["early"]["semantic_accuracy"] == .5 and
          result["later"]["semantic_accuracy"] == 1 and
          result["early"]["joint_accuracy"] == result["later"]["joint_accuracy"] == .5)
    return result

def scalar_tradeoff():
    rows = []
    for lam in [0, 1, 3, 10]:
        w = 4/(1+lam)
        rows.append({"lambda": lam, "w": w, "old_loss": w*w/2,
                     "new_loss": (w-4)**2/2, "gradient_at_optimum": w-4+lam*w})
    w, eta = 1., .1
    old_grad, new_grad = w, w-4
    next_w = w-eta*new_grad
    first = -eta*old_grad*new_grad
    curvature = .5*(eta*new_grad)**2
    check("weighted_optimum_stationary", max(abs(r["gradient_at_optimum"]) for r in rows) < 1e-12)
    check("old_loss_taylor_exact", math.isclose(next_w**2/2-w*w/2, first+curvature))
    result = {"objective": "L_new + lambda * L_old", "rows": rows,
              "interference": {"w": w, "eta": eta, "old_gradient": old_grad,
                 "new_gradient": new_grad, "gradient_dot_product": old_grad*new_grad,
                 "next_w": next_w, "first_order_change": first,
                 "curvature_change": curvature, "actual_old_loss_change": next_w**2/2-w*w/2},
              "at_old_minimum": {"w": 0, "old_gradient": 0, "next_w": .4, "old_loss_after": .08}}
    check("old_minimum_second_order_cost", math.isclose(.5*(0-.1*(-4))**2,.08))
    return result

def replay_units():
    new_n, old_n, new_len, old_len = 1000, 50, 100, 300
    result = {"new_examples": new_n, "old_examples": old_n,
              "old_to_new_example_ratio": old_n/new_n,
              "old_fraction_of_mixed_examples": old_n/(old_n+new_n),
              "new_target_tokens_each": new_len, "old_target_tokens_each": old_len,
              "old_fraction_of_target_tokens": old_n*old_len/(new_n*new_len+old_n*old_len),
              "lambda_when_each_example_has_equal_weight": old_n/new_n,
              "lambda_when_each_target_token_has_equal_weight": old_n*old_len/(new_n*new_len),
              "lamol": {"gamma": .05, "new_examples": 1000, "old_pseudo_examples": 50,
                        "old_tasks": 5, "pseudo_examples_each_old_task": 10, "lambda_lm": .25}}
    check("replay_example_fraction", math.isclose(result["old_fraction_of_mixed_examples"],1/21))
    check("replay_token_fraction", math.isclose(result["old_fraction_of_target_tokens"],3/23))
    return result

def lora_first_step():
    W0 = torch.eye(3)
    A = torch.tensor([[1., -1., .5], [.2, .3, -.4]], requires_grad=True)
    B = torch.zeros((3, 2), requires_grad=True)
    X = torch.tensor([[1., 2., -1.], [-1., .5, 2.]])
    Y = X + torch.tensor([[.5, -.2, 1.], [-.3, .4, -.5]])
    scaling = 2.
    loss0 = half_squared(W0+scaling*B@A,X,Y)
    loss0.backward()
    first = {"A": A.grad.tolist(), "B": B.grad.tolist(),
             "A_grad_norm": scalar(A.grad.norm()), "B_grad_norm": scalar(B.grad.norm())}
    with torch.no_grad():
        B -= .05*B.grad
        A -= .05*A.grad
    A.grad = None
    B.grad = None
    half_squared(W0+scaling*B@A,X,Y).backward()
    result = {"definition": "Delta W = (alpha/r) B A; A shape (r,din), B shape (dout,r)",
              "rank": 2, "alpha": 4, "scaling": scaling,
              "first_step": first, "second_A_grad_norm": scalar(A.grad.norm()),
              "second_B_grad_norm": scalar(B.grad.norm()),
              "large_layer": {"din": 4096, "dout": 4096, "rank": 16,
                  "full_parameters": 4096**2, "lora_parameters": 16*(4096+4096),
                  "trainable_fraction": 16*(4096+4096)/(4096**2)}}
    check("zero_B_initial_A_gradient", first["A_grad_norm"] == 0)
    check("nonzero_first_B_gradient", first["B_grad_norm"] > 0)
    check("nonzero_second_A_gradient", result["second_A_grad_norm"] > 0)
    check("lora_parameter_fraction", result["large_layer"]["trainable_fraction"] == 1/128)
    return result

def make_tasks(U):
    old = torch.zeros((len(U),8))
    old[:,[0,1,2,3,6,7]] = U
    new = old.clone()
    new[:,4] = U[:,0]
    new[:,5] = U[:,1]
    new_target = new.clone()
    new_target[:,0] += 2*U[:,0]
    new_target[:,1] += U[:,1]
    return old, old.clone(), new, new_target

def linear_training():
    U = torch.tensor(list(itertools.product([-1.,1.],repeat=6)))
    oldX, oldY, newX, newY = make_tasks(U)
    g = torch.Generator().manual_seed(826)
    held = torch.randn((4096,6),generator=g)
    hoX, hoY, hnX, hnY = make_tasks(held)
    W0 = torch.eye(8)
    exact = torch.zeros((8,8)); exact[0,4] = 2; exact[1,5] = 1
    minimum_new = torch.zeros((8,8)); minimum_new[0,0] = minimum_new[0,4] = 1
    minimum_new[1,1] = minimum_new[1,5] = .5
    check("joint_solution_both_zero", scalar(half_squared(W0+exact,oldX,oldY)) == 0 and
          scalar(half_squared(W0+exact,newX,newY)) == 0)
    check("minimum_norm_new_only_old_cost", scalar(half_squared(W0+minimum_new,oldX,oldY)) == .625)
    runs = []
    for rank in [None,1,2]:
        for replay in [False,True]:
            init = torch.Generator().manual_seed(77)
            if rank is None:
                delta = torch.zeros((8,8),requires_grad=True)
                params = [delta]
                def matrix(): return W0+delta
            else:
                A = (torch.randn((rank,8),generator=init)/math.sqrt(8)).requires_grad_()
                B = torch.zeros((8,rank),requires_grad=True)
                params = [A,B]
                def matrix(): return W0+B@A
            optimizer = torch.optim.SGD(params,lr=.15)
            sampler = torch.Generator().manual_seed(112)
            trace = []
            new_rows, old_rows = (48,16) if replay else (64,0)
            for step in range(401):
                if step % 20 == 0:
                    with torch.no_grad():
                        W = matrix()
                        trace.append({"step":step,"old_loss":scalar(half_squared(W,hoX,hoY)),
                                      "new_loss":scalar(half_squared(W,hnX,hnY))})
                if step == 400:
                    break
                ni = torch.randint(64,(new_rows,),generator=sampler)
                if old_rows:
                    oi = torch.randint(64,(old_rows,),generator=sampler)
                    X = torch.cat([newX[ni],oldX[oi]])
                    Y = torch.cat([newY[ni],oldY[oi]])
                else:
                    X,Y = newX[ni],newY[ni]
                optimizer.zero_grad()
                half_squared(matrix(),X,Y).backward()
                optimizer.step()
            W = matrix().detach(); learned = W-W0
            name = "full" if rank is None else "lora_r"+str(rank)
            rec = {"name":name,"replay":replay,"rank_limit":rank,"updates":400,"batch_size":64,
                   "total_presentations":25600,"new_presentations":new_rows*400,
                   "old_presentations":old_rows*400,"trainable_parameters":sum(p.numel() for p in params),
                   "alpha_over_rank":None if rank is None else 1,
                   "final_old_loss":trace[-1]["old_loss"],"final_new_loss":trace[-1]["new_loss"],
                   "delta":learned.tolist(),"singular_values":torch.linalg.svdvals(learned).tolist(),
                   "trace":trace}
            check(name+("_replay" if replay else "_new")+"_finite",
                  math.isfinite(rec["final_old_loss"]) and math.isfinite(rec["final_new_loss"]))
            if rank is not None:
                check(name+("_replay" if replay else "_new")+"_rank_bound",
                      rec["singular_values"][rank] < 1e-10)
            runs.append(rec)
    return {"scope":"Synthetic linear regression; loss is half the summed squared output error per example.",
            "features":"old=(u0,u1,n0,n1,0,0,n2,n3); new=(u0,u1,n0,n1,u0,u1,n2,n3)",
            "targets":"old target=x; new target=x+(2*u0,u1,0,0,0,0,0,0)",
            "train_rows_each_task":64,"train_latents":"all 64 Rademacher combinations in six dimensions",
            "heldout_rows_each_task":4096,"heldout_latents":"independent standard Gaussian, seed 826",
            "optimizer":"SGD, lr=.15, no momentum/weight decay, fixed 400 updates; final checkpoint",
            "seeds":{"initialization":77,"batch_sampling":112,"heldout":826},
            "W0_frozen":True,"joint_rank2_solution":exact.tolist(),
            "new_only_minimum_norm_solution":minimum_new.tolist(),
            "analytical_new_only_old_loss":.625,
            "rank1_minimum_new_loss":.5,"runs":runs}

def token_loss_mask():
    probs = np.array([.8,.05,.7,.4,.1,.9])
    keep = probs >= 1/2.5
    nll = -np.log(probs)
    E = torch.tensor([.1,.2,.3,.4],requires_grad=True)
    V = torch.tensor([.1,-.2,.4,.7],requires_grad=True)
    h = torch.tensor(0.)
    logits = []
    for token in [0,1,2]:  # BOS -> 大, 大 -> 家, 家 -> 好
        h = .5*h+E[token]
        logits.append(h*V)
    stacked = torch.stack(logits); stacked.retain_grad()
    labels = torch.tensor([1,2,3])
    mask = torch.tensor([1.,0.,1.])
    per_token = F.cross_entropy(stacked,labels,reduction="none")
    loss = (mask*per_token).sum()/mask.sum()
    loss.backward()
    full_prefix_h = .5*(.5*.1+.2)+.3
    deleted_prefix_h = .5*.1+.2
    full_p = torch.softmax(torch.tensor(full_prefix_h)*V.detach(),dim=-1)[3]
    deleted_p = torch.softmax(torch.tensor(deleted_prefix_h)*V.detach(),dim=-1)[3]
    ce_grad = np.array([.05,.9,.05])-np.array([1.,0.,0.])
    result = {"reference_target_probabilities":probs.tolist(),"threshold_ppl":2.5,
              "token_ppl":(1/probs).tolist(),"keep":keep.tolist(),"token_nll":nll.tolist(),
              "sequence_ppl":float(np.exp(nll.mean())),"all_token_mean_nll":float(nll.mean()),
              "retained_token_mean_nll":float(nll[keep].mean()),
              "masked_sum_divided_by_original_count":float(nll[keep].sum()/len(probs)),
              "empty_mask_action":"skip optimizer update when retained count is zero",
              "prefix_demo":{"vocabulary":["BOS","大","家","好"],"inputs":[0,1,2],"labels":labels.tolist(),
                   "mask":mask.tolist(),"recurrence":"h_t = .5 h_(t-1) + E[input_t]",
                   "embedding":[.1,.2,.3,.4],"decoder":[.1,-.2,.4,.7],
                   "per_token_nll":per_token.detach().tolist(),"loss":scalar(loss),
                   "logit_gradients":stacked.grad.tolist(),"embedding_gradients":E.grad.tolist(),
                   "p_good_with_full_prefix":scalar(full_p),"p_good_if_house_deleted":scalar(deleted_p)},
              "logit_gradient_counterexample":{"p":[.05,.9,.05],"gold_class":0,
                   "loss":-math.log(.05),"p_minus_onehot":ce_grad.tolist()}}
    check("mask_keeps_threshold_boundary", keep.tolist() == [True,False,True,True,False,True])
    check("masked_target_logit_gradient_zero", torch.equal(stacked.grad[1],torch.zeros(4)))
    check("masked_token_still_prefix_gradient", abs(scalar(E.grad[2])) > 1e-6)
    check("deleting_context_changes_prediction", abs(scalar(full_p-deleted_p)) > .001)
    check("high_nll_gradient_not_inverse_probability", max(abs(ce_grad)) < 1)
    return result

def source_arithmetic():
    return {"sdft_magicoder_to_openfunctions":{"ft":3.6,"sdft":8.0,"difference_pp":8.0-3.6,
                    "paper_printed_arrow_pp":5.4},
            "sdft_magicoder_to_humaneval":{"ft":18.9,"sdft":18.3,"difference_pp":18.3-18.9},
            "ssr_gsm8k":{"base_score":44.7,"sft_relative_change_percent":-31.0,
                        "ssr_relative_change_percent":-5.8,"sft_score_from_rounded_inputs":44.7*(1-.31),
                        "ssr_score_from_rounded_inputs":44.7*(1-.058)},
            "stm_math_training":{"columns":["MBPP","MATH","ARC","GSM8K","BIRD"],
                "base":[59.26,31.40,78.16,72.55,20.53],"ground_truth":[58.73,25.80,48.63,67.93,19.42],
                "self_output":[60.05,34.40,80.12,78.01,19.88],"stm_tau2_5":[61.64,33.40,75.09,75.06,20.27]},
            "teacher_language_mistral":{"columns":["GSM8K","MATH_algebra","ECQA","MBPP","HumanEval","mean_ppl"],
                "gpt4_direct":[.597,.302,.722,.354,.365,3.81],
                "minimal_change":[.562,.314,.699,.354,.409,2.47]},
            "desta2":{"selected_speech_tasks":48,"training_hours":154.95,"trainable_adapter_parameters":22300000,
                "caption_only_all":56.78,"qwen2_audio_all":51.69,"difference_pp":56.78-51.69,
                "caption_only_speaker":42.5,"qwen2_audio_speaker":47.9,"later_in_domain_lora_all":74.45}}

def figures(result):
    rows=result["scalar_tradeoff"]["rows"]
    w=np.linspace(0,4,301)
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.plot(w,.5*w*w,label="Old task: w²/2",color="#327a79")
    ax.plot(w,.5*(w-4)**2,label="New task: (w−4)²/2",color="#b9683c")
    for r in rows:
        ax.axvline(r["w"],alpha=.2,color="#555555")
        ax.text(r["w"],8.25,f'λ={r["lambda"]}',ha="center",fontsize=9)
    ax.set(xlabel="Shared parameter w",ylabel="Loss",ylim=(-.1,8.8))
    ax.legend(frameon=False);ax.grid(alpha=.15);fig.tight_layout()
    fig.savefig(FIG/"weighted-objective.png",dpi=170);plt.close(fig)
    runs=result["linear_training"]["runs"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    colors={"full":"#264f7d","lora_r1":"#ad5d37","lora_r2":"#408a65"}
    for r in runs:
        label=r["name"].replace("_"," ")+(" + replay" if r["replay"] else " new only")
        style="-" if r["replay"] else "--"
        for ax,field in zip(axes,["old_loss","new_loss"]):
            ax.plot([t["step"] for t in r["trace"]],[t[field] for t in r["trace"]],
                    linestyle=style,color=colors[r["name"]],label=label)
    axes[0].set(title="Old task",ylabel="Held-out half-squared error")
    axes[1].set(title="New task")
    axes[0].set_ylim(-.01,.7); axes[1].set_ylim(-.04,2.65)
    for ax in axes:ax.set(xlabel="SGD updates");ax.grid(alpha=.15)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="lower center",frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.14,1,1));fig.savefig(FIG/"replay-rank-training.png",dpi=170);plt.close(fig)
    t=result["token_loss_mask"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.4))
    colors=["#368f80" if k else "#c48067" for k in t["keep"]]
    axes[0].bar(range(1,7),t["token_nll"],color=colors)
    axes[0].axhline(math.log(2.5),color="#555",linestyle="--",label="PPL threshold 2.5")
    axes[0].set(xlabel="Target position",ylabel="−log p_ref(gold token)",title="Keep green, mask brown")
    axes[0].legend(frameon=False,fontsize=9)
    norm=np.linalg.norm(np.array(t["prefix_demo"]["logit_gradients"]),axis=1)
    axes[1].bar(["target 1","target 2\n(masked)","target 3"],norm,color=["#368f80","#c48067","#368f80"])
    axes[1].set(ylabel="Norm of gradient at target logits",title="The middle target contributes zero")
    fig.tight_layout();fig.savefig(FIG/"token-mask-gradients.png",dpi=170);plt.close(fig)
    return [str(FIG/p) for p in ["weighted-objective.png","replay-rank-training.png","token-mask-gradients.png"]]

def main():
    result={"environment":{"python":platform.python_version(),"torch":torch.__version__,
              "dtype":"float64","threads":torch.get_num_threads()},
            "joint_metrics":json_metrics(),"scalar_tradeoff":scalar_tradeoff(),
            "replay_units":replay_units(),"lora_initialization":lora_first_step(),
            "linear_training":linear_training(),"token_loss_mask":token_loss_mask(),
            "source_arithmetic":source_arithmetic()}
    result["figures"]=figures(result)
    result["checks"]=CHECKS
    path=OUT/"results.json";path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps({"path":str(path),"checks":len(CHECKS),"all_passed":all(c["passed"] for c in CHECKS),
                      "runs":[{k:r[k] for k in ["name","replay","final_old_loss","final_new_loss"]} for r in result["linear_training"]["runs"]]},ensure_ascii=False))
if __name__=="__main__":
    main()
