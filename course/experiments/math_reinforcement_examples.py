"""Exact small policy-gradient examples and an actual sampled training loop.
Run: .qa/torch-env/Scripts/python.exe experiments/math_reinforcement_examples.py
All invented games and numeric examples are identified separately from lecture slides.
"""
from pathlib import Path
import hashlib
import itertools
import json
import math
import numpy as np
import torch
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/reinforcement-basics"
FIG = ROOT / "assets/diagrams/reinforcement-basics"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
GROUPS, CHECKS = {}, []

def plain(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)): return [plain(v) for v in x]
    return x

def check(name, condition, detail=None):
    item = {"name": name, "passed": bool(condition)}
    if detail is not None: item["detail"] = plain(detail)
    CHECKS.append(item)
    if not condition: raise AssertionError(name + ": " + str(detail))

def close(name, actual, expected, atol=1e-10, rtol=1e-10):
    a, b = np.asarray(plain(actual)), np.asarray(plain(expected))
    check(name, np.allclose(a, b, atol=atol, rtol=rtol),
          {"actual": a, "expected": b, "max_abs_error": float(np.max(np.abs(a-b)))})

def put(name, value): GROUPS[name] = plain(value)
def sigmoid(x): return 1/(1+np.exp(-np.asarray(x)))
def softmax(z):
    e = np.exp(np.asarray(z)-np.max(z))
    return e/e.sum()
def logit(p): return np.log(np.asarray(p)/(1-np.asarray(p)))
def fd(fun, x, eps=1e-6):
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)
    for i in range(x.size):
        d = np.zeros_like(x); d.flat[i] = eps
        result.flat[i] = (fun(x+d)-fun(x-d))/(2*eps)
    return result
def expectation(rows, key):
    return sum(row["probability"] * np.asarray(row[key]) for row in rows)
def variance(rows, key):
    mean = expectation(rows, key)
    return sum(row["probability"]*(np.asarray(row[key])-mean)**2 for row in rows)

# 1. The English video orders outputs left / right / fire.
prob = np.array([.7, .2, .1])
close("lecture categorical probabilities", softmax(np.log(prob)), prob)
close("softmax shift invariance", softmax(np.log(prob)+100), prob)
put("lecture_policy", {"provenance": "0oucZNfBXlI at 1048 seconds",
    "actions": ["left", "right", "fire"], "probability": prob,
    "logits": np.log(prob), "greedy_action": "left"})

# 2. Mixed strategies can remain useful at evaluation time.
payoff = np.array([[0,-1,1],[1,0,-1],[-1,1,0]])
policies = {"biased": prob, "uniform": np.ones(3)/3, "always_rock": np.array([1,0,0])}
rps = {name: {"policy": p, "payoff_against_each_pure_opponent": p@payoff,
              "worst_payoff": (p@payoff).min()} for name,p in policies.items()}
close("RPS biased opponents", prob@payoff, [.1,-.6,.5])
close("RPS minimax example", [rps[n]["worst_payoff"] for n in policies], [-.6,0,-1])
put("rock_paper_scissors", {"actions": ["rock","paper","scissors"],
    "row_player_payoff": payoff, "policies": rps})

# 3. Returns are reset at each episode boundary.
def returns(rewards, gamma=1.):
    out = np.zeros(len(rewards)); total = 0.
    for i in range(len(rewards)-1, -1, -1):
        total = float(rewards[i]) + gamma*total
        out[i] = total
    return out
reward = [0,0,10]
close("discounted return arithmetic", returns(reward,.9), [8.1,9,10])
episodes = [[0,5],[1]]
separate = np.concatenate([returns(r,.9) for r in episodes])
incorrect_join = returns(sum(episodes,[]),.9)
close("episode reset", separate, [4.5,5,1])
close("cross-episode contamination", incorrect_join, [5.31,5.9,1])
put("returns_and_boundaries", {"rewards": reward, "gamma": .9,
    "returns": returns(reward,.9), "episodes": episodes,
    "separate_returns": separate, "incorrect_joined_returns": incorrect_join})

# 4. Weighted cross entropy has an explicit logit gradient.
ce_rows = []
for advantage in [3., -3.]:
    z = torch.tensor(np.log(prob), requires_grad=True)
    loss = -advantage*F.log_softmax(z, dim=0)[2]
    (gradient,) = torch.autograd.grad(loss,z)
    manual = advantage*(prob-np.eye(3)[2])
    close("weighted CE derivative " + str(advantage), gradient, manual)
    close("weighted CE finite difference " + str(advantage),
          fd(lambda t: -advantage*np.log(softmax(t)[2]), np.log(prob)), manual, atol=1e-8)
    after = torch.softmax(z-.1*gradient,dim=0).detach().numpy()
    check("chosen action moves with advantage " + str(advantage),
          (after[2]-prob[2])*advantage > 0)
    ce_rows.append({"advantage": advantage, "chosen": "fire", "loss": loss,
        "gradient": gradient, "learning_rate": .1, "updated_probabilities": after})
put("weighted_cross_entropy", {"initial_probability": prob, "rows": ce_rows})

# 5. One two-step game: safe gives 1; invest gives 0 and then shoot gives 5.
def tree_rows(p,q,gamma=1.):
    return [
        {"name":"safe","probability":1-p,"actions":[0],"rewards":[1],
         "score":np.array([-p,0.]),"return":1.,"length":1},
        {"name":"invest-rest","probability":p*(1-q),"actions":[1,0],"rewards":[0,0],
         "score":np.array([1-p,-q]),"return":0.,"length":2},
        {"name":"invest-shoot","probability":p*q,"actions":[1,1],"rewards":[0,5],
         "score":np.array([1-p,1-q]),"return":gamma*5,"length":2}
    ]
def objective(theta,gamma=1.):
    p,q = sigmoid(theta)
    return 1-p+gamma*5*p*q
p,q = .4,.6
theta0 = logit([p,q])
rows = tree_rows(p,q)
for row in rows: row["score_times_return"] = row["score"]*row["return"]
exact = expectation(rows,"score_times_return")
t = torch.tensor(theta0,requires_grad=True)
pt,qt = torch.sigmoid(t)
j = 1-pt+5*pt*qt
(tgrad,) = torch.autograd.grad(j,t)
close("tree probability normalization", sum(r["probability"] for r in rows),1)
close("tree return", expectation(rows,"return"),1.8)
close("tree closed-form derivative", exact, [.48,.48])
close("tree autograd derivative", tgrad, exact)
close("tree finite difference", fd(objective,theta0), exact,atol=1e-8)
put("two_step_game", {"provenance":"new constructed environment", "p_invest":p,
    "q_shoot":q,"logits":theta0,"trajectories":rows,"expected_return":j,
    "exact_gradient":exact,"autograd_gradient":tgrad,"finite_difference":fd(objective,theta0)})

# 6. Immediate rewards train the first decision in the wrong direction.
immediate = np.array([-p*(1-p), p*5*q*(1-q)])
close("immediate reward gradient", immediate,[-.24,.48])
check("delayed credit changes first direction", immediate[0]<0<exact[0])
put("immediate_versus_future", {"full_return_gradient":exact,
    "immediate_only_gradient":immediate, "reason":"preparation receives immediate reward zero"})

# 7. Past rewards have zero expected gradient but can add variance.
two_actions = []
for a,b in itertools.product([0,1],repeat=2):
    mass=(p if a else 1-p)*(q if b else 1-q)
    r0,r1=2*a,3*b
    two_actions.append({"actions":[a,b],"probability":mass,"reward":[r0,r1],
        "full":np.array([a-p,b-q])*(r0+r1),
        "to_go":np.array([(a-p)*(r0+r1),(b-q)*r1])})
full_mean,go_mean=expectation(two_actions,"full"),expectation(two_actions,"to_go")
full_var,go_var=variance(two_actions,"full"),variance(two_actions,"to_go")
close("reward-to-go expected derivative",full_mean,[.48,.72])
close("reward-to-go preserves mean",go_mean,full_mean)
close("past reward variance",full_var[1],1.1904)
close("reward-to-go variance",go_var[1],.3456)
put("reward_to_go_variance",{"provenance":"two independent decisions, both always occur",
    "p":p,"q":q,"trajectories":two_actions,"full_mean":full_mean,"to_go_mean":go_mean,
    "full_variance":full_var,"to_go_variance":go_var})

# 8. For J_gamma = E sum_t gamma^t r_t, relative G_t needs outer gamma^t.
gamma=.9
discounted_rows=tree_rows(p,q,gamma)
discounted = sum(r["probability"]*r["score"]*r["return"] for r in discounted_rows)
without_outer=np.array([p*(1-p)*(gamma*5*q-1),p*5*q*(1-q)])
close("discounted exact objective",objective(theta0,gamma),1.68)
close("discounted exact gradient",discounted,[.408,.432])
close("discounted finite difference",fd(lambda t:objective(t,gamma),theta0),discounted,atol=1e-8)
close("relative return without outer discount",without_outer,[.408,.48])
put("discounted_objective",{"gamma":gamma,"objective":"E sum_t gamma^t r_t, t starts at zero",
    "objective_value":objective(theta0,gamma),"correct_gradient":discounted,
    "relative_return_without_outer_gamma_t":without_outer})

# 9. A state-only baseline leaves the expectation; its variance depends on b.
pb=.7
base_rows=[]
for baseline in [0.,3.8,2.2]:
    outcomes=[{"action":a,"probability":pb if a else 1-pb,"reward":1+4*a,
               "gradient":(a-pb)*(1+4*a-baseline)} for a in [0,1]]
    base_rows.append({"baseline":baseline,"outcomes":outcomes,
        "mean":expectation(outcomes,"gradient"),"variance":variance(outcomes,"gradient")})
close("baseline preserves bandit mean",[r["mean"] for r in base_rows],[.84]*3)
close("baseline exact variances",[r["variance"] for r in base_rows],[1.0164,.5376,0.])
opt_b=sum((pb if a else 1-pb)*(1+4*a)*(a-pb)**2 for a in [0,1]) / (
    sum((pb if a else 1-pb)*(a-pb)**2 for a in [0,1]))
close("score-weighted variance-minimizing baseline",opt_b,2.2)
put("fixed_baseline",{"p":pb,"mean_reward":3.8,"optimal_scalar_baseline":opt_b,
    "rows":base_rows})

# 10. The same-batch mean depends on the sampled action.
batch_rows=[]
for actions in itertools.product([0,1],repeat=2):
    mass=math.prod(pb if a else 1-pb for a in actions)
    r=1+4*np.array(actions);score=np.array(actions)-pb
    batch_rows.append({"actions":actions,"probability":mass,
        "raw":np.mean(score*r),"batch_mean":np.mean(score*(r-r.mean())),
        "leave_one_out":np.mean(score*(r-r[::-1]))})
close("raw two-sample gradient",expectation(batch_rows,"raw"),.84)
close("same-batch baseline shrinkage",expectation(batch_rows,"batch_mean"),.42)
close("leave-one-out baseline",expectation(batch_rows,"leave_one_out"),.84)
put("estimated_baseline",{"batch_size":2,"rows":batch_rows,
    "expected_raw":expectation(batch_rows,"raw"),
    "expected_batch_centered":expectation(batch_rows,"batch_mean"),
    "expected_leave_one_out":expectation(batch_rows,"leave_one_out")})

# 11. The value of preparation depends on the future policy.
value_rows=[{"q_shoot":qq,"Q_invest":5*qq,"Q_safe":1.} for qq in [.1,.6,.8]]
close("changing downstream policy changes action value",[r["Q_invest"] for r in value_rows],[.5,3.,4.])
put("policy_dependent_value",{"rows":value_rows})

# 12. Exact trajectory importance sampling changes both decisions.
mu_p,mu_q,new_p,new_q=.2,.3,.6,.8
behavior=tree_rows(mu_p,mu_q)
target=tree_rows(new_p,new_q)
off_rows=[]
for old,new in zip(behavior,target):
    ratio=new["probability"]/old["probability"]
    reward=old["return"]
    off_rows.append({"trajectory":old["name"],"behavior_probability":old["probability"],
        "target_probability":new["probability"],"ratio":ratio,"reward":reward,
        "target_score":new["score"],
        "naive_contribution":old["probability"]*new["score"]*reward,
        "importance_contribution":old["probability"]*ratio*new["score"]*reward})
naive=sum(r["naive_contribution"] for r in off_rows)
corrected=sum(r["importance_contribution"] for r in off_rows)
first_ratio_only=new_p*(1-new_p)*(5*mu_q-1)
close("importance ratios",[r["ratio"] for r in off_rows],[.5,6/7,8.])
close("stale uncorrected gradient",naive,[-.36,.06])
close("full importance corrected gradient",corrected,[.72,.48])
close("importance finite difference",corrected,fd(objective,logit([new_p,new_q])),atol=1e-8)
close("first-action-only correction",first_ratio_only,.12)
put("stale_data_and_importance",{"behavior":[mu_p,mu_q],"target":[new_p,new_q],
    "target_expected_return":objective(logit([new_p,new_q])),"rows":off_rows,
    "naive_gradient":naive,"importance_gradient":corrected,
    "correcting_first_ratio_only_first_component":first_ratio_only})

# 13. PPO clips the surrogate, with different active sides for positive / negative A.
epsilon=.2
ppo_rows=[]
for ratio in [.5,1.,1.5]:
    for advantage in [2.,-2.]:
        raw=ratio*advantage
        clipped=np.clip(ratio,1-epsilon,1+epsilon)*advantage
        ppo_rows.append({"ratio":ratio,"advantage":advantage,"raw":raw,
            "clipped_branch":clipped,"objective":min(raw,clipped)})
close("PPO six surrogate values",[r["objective"] for r in ppo_rows],[1.,-1.6,2.,-2.,2.4,-3.])
put("ppo_clipping",{"epsilon":epsilon,"rows":ppo_rows,
    "old_chosen_probability":.2,"new_chosen_probability":.3,"ratio":1.5})

# 14. Entropy and the probability of never seeing an action.
pi=np.array([.98,.01,.01])
entropy=-np.sum(pi*np.log(pi))
entropy_gradient=-pi*(np.log(pi)+entropy)
entropy_fd=fd(lambda z:-np.sum(softmax(z)*np.log(softmax(z))),np.log(pi))
close("entropy gradient finite difference",entropy_gradient,entropy_fd,atol=1e-8)
close("entropy gradient sums to zero",entropy_gradient.sum(),0.)
close("uniform entropy", -np.sum(np.ones(3)/3*np.log(np.ones(3)/3)),math.log(3))
put("exploration_and_entropy",{"policy":pi,"entropy":entropy,"uniform_entropy":math.log(3),
    "entropy_logit_gradient":entropy_gradient,"trials":100,
    "never_choose_action_at_probability_001":.99**100,
    "never_choose_action_at_probability_01":.9**100})

# 15. Averaging by episodes and by transitions use different denominators.
sample_rows=[rows[0],rows[2]]
sum_gradient=sum(r["score"]*r["return"] for r in sample_rows)
episode_mean=sum_gradient/2
transition_mean=sum_gradient/3
close("sample sum gradient",sum_gradient,[2.6,2.])
close("sample episode average",episode_mean,[1.3,1.])
close("sample transition average",transition_mean,[2.6/3,2/3])
put("episode_normalization",{"sample_trajectories":["safe","invest-shoot"],
    "episodes":2,"transitions":3,"sum_gradient":sum_gradient,
    "per_episode":episode_mean,"per_transition":transition_mean})

# 16. Learn from fresh sampled episodes, with identical budgets and RNG seeds.
def train(mode,seed=731,updates=400,batch_size=64,lr=.08):
    theta=torch.nn.Parameter(torch.zeros(2))
    optimizer=torch.optim.SGD([theta],lr=lr)
    generator=torch.Generator().manual_seed(seed)
    history=[]
    with torch.no_grad():
        p0,q0=torch.sigmoid(theta)
        history.append({"update":0,"p_invest":p0.item(),"q_shoot":q0.item(),
            "exact_return":(1-p0+5*p0*q0).item(),"sampled_return":None})
    for update in range(1,updates+1):
        with torch.no_grad():
            current=torch.sigmoid(theta)
            draw=torch.rand(batch_size,2,generator=generator)
            a=(draw<current).to(torch.get_default_dtype())
            first,second=a[:,0],a[:,1]
            r0=1-first
            r1=5*first*second
            total=r0+r1
        logp0=first*F.logsigmoid(theta[0])+(1-first)*F.logsigmoid(-theta[0])
        logp1=second*F.logsigmoid(theta[1])+(1-second)*F.logsigmoid(-theta[1])
        first_weight=total if mode=="return-to-go" else r0
        loss=-(logp0*first_weight+first*logp1*r1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update==1 or update%20==0:
            with torch.no_grad():
                pp,qq=torch.sigmoid(theta)
                history.append({"update":update,"p_invest":pp.item(),"q_shoot":qq.item(),
                    "exact_return":(1-pp+5*pp*qq).item(),
                    "sampled_return":total.mean().item(),"surrogate_loss":loss.item()})
    return {"mode":mode,"seed":seed,"updates":updates,"batch_episodes":batch_size,
        "total_episodes":updates*batch_size,"learning_rate":lr,"initial_logits":[0.,0.],
        "final_logits":theta.detach(),"final_probability":torch.sigmoid(theta).detach(),
        "history":history,"final_expected_return":history[-1]["exact_return"]}
training=[train(mode) for mode in ["return-to-go","immediate"]]
check("return-to-go training learns preparation",training[0]["final_expected_return"]>4.7,training[0]["final_expected_return"])
check("immediate training favors safe action",training[1]["final_probability"][0]<.1,training[1]["final_probability"])
check("same training episode budget",training[0]["total_episodes"]==training[1]["total_episodes"]==25600)
put("sampled_training",{"environment":"two-step tree above; gamma=1",
    "optimizer":"SGD; no baseline or entropy bonus; each update uses fresh episodes",
    "runs":training})

# 17. A learned baseline is held fixed inside the actor update.
th=torch.tensor(.3,requires_grad=True)
pi_th=torch.sigmoid(th)
action=torch.tensor(1.)
observed_return=torch.tensor(5.)
learned_baseline=2*th
log_probability=F.logsigmoid(th)
detached_loss=-(observed_return-learned_baseline.detach())*log_probability
(detached_grad,)=torch.autograd.grad(detached_loss,th,retain_graph=True)
through_loss=-(observed_return-learned_baseline)*log_probability
(through_grad,)=torch.autograd.grad(through_loss,th)
extra=2*float(F.logsigmoid(torch.tensor(.3)))
close("baseline detaching actor gradient",detached_grad,-(5-.6)*(1-sigmoid(.3)))
close("baseline product-rule extra term",through_grad-detached_grad,extra)
put("detached_advantage",{"theta":.3,"observed_return":5.,"baseline":"2 theta",
    "baseline_value":.6,"actor_loss_derivative_with_detach":detached_grad,
    "actor_loss_derivative_through_baseline":through_grad,
    "extra_product_rule_term":extra})

# 18. Preserve the original critic arithmetic as a bridge to the next lesson.
reward,gamma,v_next,v_now=1.,.9,4.,3.
target=reward+gamma*v_next
close("critic target and TD error",[target,target-v_now],[4.6,1.6])
put("critic_bridge",{"reward":reward,"gamma":gamma,"V_next":v_next,"V_current":v_now,
    "continuing_target":target,"continuing_TD_error":target-v_now,
    "terminated_target":reward,"terminated_TD_error":reward-v_now})

# Figures use saved numbers and explicit axes; no additional training occurs here.
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"svg.fonttype":"none",
    "axes.spines.top":False,"axes.spines.right":False})
colors=["#036B7C","#D45B33","#9E7BB5"]
def save_figure(fig,name):
    fig.savefig(FIG/(name+".svg"),bbox_inches="tight")
    fig.savefig(FIG/(name+".png"),dpi=160,bbox_inches="tight")
    plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(10.4,4.1),layout="constrained")
for i,run in enumerate(training):
    trace=run["history"]; xx=[r["update"] for r in trace]
    ax[0].plot(xx,[r["exact_return"] for r in trace],color=colors[i],label=run["mode"],lw=2)
    ax[1].plot(xx,[r["p_invest"] for r in trace],color=colors[i],label=run["mode"],lw=2)
ax[0].set(xlabel="Policy updates (64 episodes each)",ylabel="Exact expected episode return",ylim=(.8,5.15))
ax[0].axhline(5,color="#777",ls="--",lw=1,label="Optimal return = 5")
ax[1].set(xlabel="Policy updates",ylabel="Probability of preparation",ylim=(-.03,1.03))
ax[0].legend(fontsize=9);ax[1].legend(fontsize=9)
fig.suptitle("Future credit changes the policy that is learned",fontsize=14)
save_figure(fig,"future-credit-training")

fig,ax=plt.subplots(1,2,figsize=(10.4,4.2),layout="constrained")
labels=["b = 0","b = E[R] = 3.8","b* = 2.2"]
vals=[r["variance"] for r in base_rows]
ax[0].bar(labels,vals,color=colors)
for i,val in enumerate(vals): ax[0].text(i,val+.025,f"{val:.4f}",ha="center")
ax[0].set(ylabel="Variance of scalar gradient estimator",ylim=(0,1.2),title="Same expected gradient: 0.84")
ax[1].bar(["Whole return R","Return-to-go G1"],[full_var[1],go_var[1]],color=colors[:2])
for i,val in enumerate([full_var[1],go_var[1]]):ax[1].text(i,val+.025,f"{val:.4f}",ha="center")
ax[1].set(ylabel="Variance of second logit gradient",ylim=(0,1.4),title="Same expected gradient: 0.72")
fig.suptitle("Two ways to reduce noise, with expectations unchanged",fontsize=14)
save_figure(fig,"gradient-variance")

fig,ax=plt.subplots(1,2,figsize=(10.4,4.2),layout="constrained")
rr=np.linspace(0,2,401)
for i,adv in enumerate([2.,-2.]):
    raw=rr*adv;clipped=np.minimum(raw,np.clip(rr,.8,1.2)*adv)
    ax[i].plot(rr,raw,"--",color="#999",label="Unclipped r A")
    ax[i].plot(rr,clipped,color=colors[i],lw=2,label="PPO clipped surrogate")
    ax[i].axvline(.8,color="#bbb",ls=":");ax[i].axvline(1.2,color="#bbb",ls=":")
    ax[i].set(xlabel="Probability ratio r = pi_new / pi_old",ylabel="Surrogate to maximize",title=f"Advantage A = {adv:+.0f}")
    ax[i].legend(fontsize=9)
fig.suptitle("The active clipping side depends on the advantage sign",fontsize=14)
save_figure(fig,"ppo-surrogate")

manifest={"schema_version":1,"script":str(Path(__file__).relative_to(ROOT)).replace("\\","/"),
    "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "environment":{"torch":torch.__version__,"numpy":np.__version__,"dtype":"float64","torch_threads":2},
    "group_count":len(GROUPS),"check_count":len(CHECKS),"all_passed":all(c["passed"] for c in CHECKS),
    "groups":GROUPS,"checks":CHECKS,
    "plots":[str((FIG/(n+".svg")).relative_to(ROOT)).replace("\\","/") for n in
             ["future-credit-training","gradient-variance","ppo-surrogate"]]}
(OUT/"results.json").write_text(json.dumps(plain(manifest),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"group_count":len(GROUPS),"checks":len(CHECKS),"all_passed":manifest["all_passed"],
    "training":[{"mode":r["mode"],"return":r["final_expected_return"],
                 "probability":plain(r["final_probability"])} for r in training],
    "script_sha256":manifest["script_sha256"]},ensure_ascii=False))
