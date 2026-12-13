"""Small, fully reproducible experiments for Hung-yi Lee's GAN Quick Review (2019).
Run from the project root: python experiments/gan_quick_review_2019.py
Requires Python 3.10+, numpy, matplotlib, torch. All data are generated locally.
"""
from pathlib import Path
import itertools, json, math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/gan-quick-review-2019"
FIG = ROOT / "assets/experiments/gan-quick-review-2019"
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})

def js_divergence(p, q):
    p, q = np.asarray(p, float).ravel(), np.asarray(q, float).ravel()
    m = (p + q) / 2
    def kl(a):
        use = a > 0
        return float(np.sum(a[use] * np.log(a[use] / m[use])))
    return (kl(p) + kl(q)) / 2

def mean_image():
    a = np.zeros((8,8)); a[1:7,2:6]=1
    b = np.zeros((8,8)); b[2:6,1:7]=1
    mean = (a+b)/2
    def expected_mse(x):
        return float(((x-a)**2).mean()/2 + ((x-b)**2).mean()/2)
    losses = {"predict_a":expected_mse(a),"predict_b":expected_mse(b),
              "predict_mean":expected_mse(mean),
              "independent_random_a_or_b":(expected_mse(a)+expected_mse(b))/2}
    fig,axs=plt.subplots(1,4,figsize=(13,3.2))
    for ax,x,title in zip(axs,[a,b,mean,a-b],["Valid target A","Valid target B","MSE minimizer: (A+B)/2","Difference A-B"]):
        ax.imshow(x,cmap="RdBu_r" if title.startswith("Difference") else "gray",vmin=-1 if title.startswith("Difference") else 0,vmax=1)
        ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
    fig.tight_layout();fig.savefig(FIG/"mse-mean.png",dpi=160);plt.close(fig)
    return {"shape":[8,8],"differing_pixels":int((a!=b).sum()),"losses":losses}

def freeze_demo():
    theta=torch.tensor(.2,requires_grad=True)
    weight=torch.tensor(1.5,requires_grad=False)
    bias=torch.tensor(-.3,requires_grad=False)
    score=torch.sigmoid(weight*theta+bias)
    loss=F.softplus(-(weight*theta+bias));loss.backward()
    detached_score=torch.sigmoid(weight*theta.detach()+bias)
    return {"theta":theta.item(),"D_weight":weight.item(),"D_bias":bias.item(),
            "D_score":score.item(),"loss":loss.item(),"G_gradient":theta.grad.item(),
            "D_weight_gradient":weight.grad,"detached_score_requires_grad":detached_score.requires_grad}

def fit_joint(conditional=True,steps=800):
    # G's complete categorical table is enumerable here: no sampled token is differentiated.
    logits=torch.nn.Parameter(torch.tensor([[-1.1,1.1],[1.1,-1.1]]))
    dlogits=torch.nn.Parameter(torch.zeros((2,2) if conditional else (2,)))
    optg=torch.optim.Adam([logits],lr=.03)
    optd=torch.optim.Adam([dlogits],lr=.03)
    real=torch.eye(2)/2
    mismatch=(1-torch.eye(2))/2
    history=[]
    initial=F.softmax(logits,dim=1).detach().numpy().tolist()
    for t in range(steps):
        q=F.softmax(logits,dim=1)/2
        dq=dlogits if conditional else dlogits[None,:].expand(2,2)
        # Real matched pair positive; generated and mismatched real pairs each half of negative mass.
        ld=-(real*F.logsigmoid(dq)+(.5*q.detach()+.5*mismatch)*F.logsigmoid(-dq)).sum()
        optd.zero_grad();ld.backward();optd.step()
        dlogits.requires_grad_(False)
        q=F.softmax(logits,dim=1)/2
        dq=dlogits if conditional else dlogits[None,:].expand(2,2)
        lg=-(q*F.logsigmoid(dq)).sum()
        optg.zero_grad();lg.backward();optg.step()
        dlogits.requires_grad_(True)
        if t%20==0 or t==steps-1:
            probs=F.softmax(logits,dim=1).detach()
            history.append({"step":t+1,"match_probability":float(probs.diag().mean()),"D_loss":ld.item(),"G_loss":lg.item()})
    probs=F.softmax(logits,dim=1).detach().numpy()
    return {"initial_conditional":initial,"final_conditional":probs.tolist(),"marginal":probs.mean(0).tolist(),
            "match_probability":float(np.trace(probs)/2),"history":history}

def condition_experiment():
    uncond=fit_joint(False);cond=fit_joint(True)
    fig,axs=plt.subplots(1,3,figsize=(13,3.8))
    for ax,res,title in zip(axs[:2],[uncond,cond],["D sees output only","D sees (condition, output)"]):
        a=np.array(res["final_conditional"]);im=ax.imshow(a,vmin=0,vmax=1,cmap="Blues")
        for i in range(2):
            for j in range(2):ax.text(j,i,f"{a[i,j]:.3f}",ha="center",va="center",color="white" if a[i,j]>.6 else "black")
        ax.set_title(title);ax.set_xlabel("Output");ax.set_ylabel("Condition")
        ax.set_xticks([0,1],["A","B"]);ax.set_yticks([0,1],["A","B"])
    for res,label in [(uncond,"Output-only D"),(cond,"Conditional D")]:
        axs[2].plot([x["step"] for x in res["history"]],[x["match_probability"] for x in res["history"]],label=label)
    axs[2].set(xlabel="Alternating updates",ylabel="Matching probability",ylim=(0,1))
    axs[2].legend();fig.tight_layout();fig.savefig(FIG/"conditions.png",dpi=160);plt.close(fig)
    return {"unconditional":uncond,"conditional":cond,"steps":800,"loss":"BCE D with equal total positive/negative weights; exact expected non-saturating G loss"}

def label_dependencies():
    real=np.array([0,.5,.5,0])
    independent=np.ones(4)/4
    wrong=np.array([.5,0,0,.5])
    values=np.array([[0,0],[0,1],[1,0],[1,1]])
    report={}
    for name,q in [("real",real),("independent",independent),("wrong_cooccurrence",wrong)]:
        report[name]={"joint":q.tolist(),"per_label_probability":(q@values).tolist(),
          "invalid_mass":float(q[[0,3]].sum()),"total_variation":float(np.abs(real-q).sum()/2),
          "JS_to_real":js_divergence(real,q),"optimal_D":np.divide(real,real+q,out=np.full(4,.5),where=(real+q)>0).tolist()}
    fig,axs=plt.subplots(1,2,figsize=(10.5,3.6))
    x=np.arange(4)
    for off,(name,label) in zip([-.24,0,.24],[("real","Real sets"),("independent","Independent labels"),("wrong_cooccurrence","Wrong dependence")]):
        axs[0].bar(x+off,report[name]["joint"],width=.24,label=label)
    axs[0].set_xticks(x,["00","01","10","11"]);axs[0].set(xlabel="Two-label set",ylabel="Probability",ylim=(0,.6));axs[0].legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5,1.21), ncol=3)
    for off,(name,label) in zip([-.24,0,.24],[("real","Real sets"),("independent","Independent labels"),("wrong_cooccurrence","Wrong dependence")]):
        axs[1].bar(np.arange(2)+off,report[name]["per_label_probability"],width=.24,label=label)
    axs[1].set_xticks([0,1],["Label 1","Label 2"]);axs[1].set(ylabel="Marginal probability",ylim=(0,.7),title="The same marginals hide different sets")
    fig.tight_layout();fig.savefig(FIG/"label-dependency.png",dpi=160);plt.close(fig)
    return report

def discrete_gradients(n=120000,seed=2019):
    rng=np.random.default_rng(seed);p=np.array([.2,.5,.3]);r=np.array([0.,1.,.3])
    reward=r*r
    true_mean=float(p@reward)
    exact=p*(reward-true_mean)
    ids=rng.choice(3,size=n,p=p);onehot=np.eye(3)[ids]
    reinforce=(reward[ids]-true_mean)[:,None]*(onehot-p)
    ry=float(p@r)
    continuous_gradient=2*ry*p*(r-ry)
    # Shared Gumbel draws isolate the temperature effect.
    u=np.clip(rng.random((n,3)),1e-12,1-1e-12);g=-np.log(-np.log(u))
    rows=[]
    for tau in [1.,.3,.1,.03]:
        h=(np.log(p)+g)/tau;h-=h.max(axis=1,keepdims=True)
        y=np.exp(h);y/=y.sum(axis=1,keepdims=True)
        v=y@r
        grads=2*v[:,None]*y*(r-v[:,None])/tau
        rows.append({"temperature":tau,"mean_reward":float(np.mean(v*v)),"mean_gradient":grads.mean(0).tolist(),
                     "observed_gradient_difference_l2":float(np.linalg.norm(grads.mean(0)-exact)),
                     "per_draw_variance":grads.var(0,ddof=1).tolist(),
                     "standard_error":(grads.std(0,ddof=1)/np.sqrt(n)).tolist()})
    logits=torch.tensor(np.log(p),requires_grad=True)
    hard=F.one_hot(torch.argmax(logits),num_classes=3).double()
    hard_reward=(hard@torch.tensor(r))**2
    fig,axs=plt.subplots(1,3,figsize=(13,3.8))
    names=["Exact","REINFORCE","D(p)"]+[f"Gumbel {x['temperature']}" for x in rows]
    allgrads=np.vstack([exact,reinforce.mean(0),continuous_gradient]+[x["mean_gradient"] for x in rows])
    for k in range(3):axs[0].plot(range(len(names)),allgrads[:,k],marker="o",label=f"logit {k}")
    axs[0].set_xticks(range(len(names)),names,rotation=55,ha="right");axs[0].set_ylabel("Gradient of expected reward");axs[0].legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5,1.21), ncol=3)
    axs[1].plot([x["temperature"] for x in rows],[x["observed_gradient_difference_l2"] for x in rows],marker="o")
    axs[1].set(xscale="log",xlabel="Temperature",ylabel="Observed gradient difference (L2)")
    axs[2].plot([x["temperature"] for x in rows],[sum(x["per_draw_variance"]) for x in rows],marker="o")
    axs[2].set(xscale="log",xlabel="Temperature",ylabel="Sum of per-draw gradient variances")
    fig.tight_layout();fig.savefig(FIG/"discrete-gradients.png",dpi=160);plt.close(fig)
    return {"p":p.tolist(),"token_values":r.tolist(),"reward":"(token_values dot input)^2",
       "sample_count":n,"exact_expected_reward":true_mean,"exact_gradient":exact.tolist(),
       "reinforce_mean_gradient":reinforce.mean(0).tolist(),"reinforce_standard_error":(reinforce.std(0,ddof=1)/np.sqrt(n)).tolist(),
       "continuous_D_at_p":ry**2,"continuous_gradient":continuous_gradient.tolist(),
       "hard_argmax_requires_grad":hard_reward.requires_grad,"gumbel":rows}

def sample_markov(transition, n, length, seed):
    rng=np.random.default_rng(seed)
    seq=np.empty((n,length),dtype=int);seq[:,0]=rng.integers(0,4,n)
    cdf=transition.cumsum(1)
    for t in range(1,length):
        u=rng.random(n)
        seq[:,t]=(u[:,None]>cdf[seq[:,t-1]]).sum(1)
    return seq

def count_distribution(seq,n=4):
    uni=np.bincount(seq.ravel(),minlength=n).astype(float);uni/=uni.sum()
    bi=np.bincount((n*seq[:,:-1]+seq[:,1:]).ravel(),minlength=n*n).astype(float).reshape(n,n);bi/=bi.sum()
    return uni,bi

def unpaired_mapping():
    t=np.array([[.1,.6,.2,.1],[.2,.1,.5,.2],[.4,.1,.1,.4],[.3,.2,.2,.3]])
    phone_to_token=np.array([2,0,3,1]);true_inverse=np.argsort(phone_to_token)
    text=sample_markov(t,5000,24,11)
    acoustic_truth=sample_markov(t,6000,20,29)
    acoustic=phone_to_token[acoustic_truth]
    heldout_truth=sample_markov(t,1000,30,71);heldout=phone_to_token[heldout_truth]
    pu,pb=count_distribution(text);au,ab=count_distribution(acoustic)
    candidates=[]
    for perm in itertools.permutations(range(4)):
        g=np.array(perm);inverse=np.argsort(g)
        mapped=g[acoustic];qu,qb=count_distribution(mapped)
        candidates.append({"token_to_phone":list(perm),"cycle_error":float(np.mean(inverse[g[acoustic]]!=acoustic)),
            "unigram_JS":js_divergence(pu,qu),"bigram_JS":js_divergence(pb,qb),
            "heldout_token_error":float(np.mean(g[heldout]!=heldout_truth))})
    ranked=sorted(candidates,key=lambda x:x["bigram_JS"]);best=ranked[0]
    unigram_best=min(candidates,key=lambda x:x["unigram_JS"])
    _,mapped_bi=count_distribution(np.array(best["token_to_phone"])[acoustic])
    fig,axs=plt.subplots(1,3,figsize=(12,3.8))
    for ax,a,title in zip(axs,[pb,ab,mapped_bi],["Text phoneme bigrams","Anonymous acoustic-token bigrams","After the learned permutation"]):
        im=ax.imshow(a,vmin=0,vmax=pb.max(),cmap="YlGnBu")
        for i in range(4):
            for j in range(4):ax.text(j,i,f"{a[i,j]:.3f}",ha="center",va="center",fontsize=9,color="white" if a[i,j]>.1 else "black")
        ax.set(title=title,xlabel="Next ID",ylabel="Current ID");ax.set_xticks(range(4));ax.set_yticks(range(4))
    fig.tight_layout();fig.savefig(FIG/"unpaired-mapping.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,3.7))
    axs[0].bar(np.arange(24),[x["bigram_JS"] for x in ranked],color=["#207568"]+["#93b5ad"]*23)
    axs[0].set(xlabel="All 24 mappings, ranked by bigram JS",ylabel="JS divergence (nats)")
    axs[1].bar(np.arange(24)-.2,[x["unigram_JS"] for x in ranked],width=.4,label="Unigram")
    axs[1].bar(np.arange(24)+.2,[x["cycle_error"] for x in ranked],width=.4,label="Round-trip error")
    axs[1].set(xlabel="Same mapping order",ylabel="Score");axs[1].legend(loc="upper center", bbox_to_anchor=(.5,1.17), ncol=2)
    fig.tight_layout();fig.savefig(FIG/"mapping-objectives.png",dpi=160);plt.close(fig)
    return {"transition":t.tolist(),"stationary_distribution":[.25]*4,"phone_to_token":phone_to_token.tolist(),
       "true_token_to_phone":true_inverse.tolist(),"text_shape":list(text.shape),"acoustic_shape":list(acoustic.shape),
       "test_shape":list(heldout.shape),"best":best,"best_by_unigram":unigram_best,"all_mappings":ranked,
       "independent_corpus_seeds":[11,29,71],"ground_truth_used_for_training":False,
       "population_unigram_JS_for_every_permutation":0.0}

def main():
    setup()
    result={"mean_image":mean_image(),"freeze":freeze_demo(),"conditions":condition_experiment(),
            "labels":label_dependencies(),"discrete":discrete_gradients(),"unpaired":unpaired_mapping(),
            "versions":{"python":__import__("sys").version.split()[0],"numpy":np.__version__,"torch":torch.__version__}}
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({"MSE":result["mean_image"]["losses"],"freeze":result["freeze"],
       "conditional_match":result["conditions"]["conditional"]["match_probability"],
       "unconditional_match":result["conditions"]["unconditional"]["match_probability"],
       "gradient":result["discrete"]["exact_gradient"],"mapping":result["unpaired"]["best"],
       "unigram_best":result["unpaired"]["best_by_unigram"],"figures":len(list(FIG.glob("*.png")))},ensure_ascii=False))
    return result

if __name__ == "__main__":
    main()
