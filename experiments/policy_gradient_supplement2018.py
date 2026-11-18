"""Weighted classification view of policy gradients, executed for the illustrated lesson."""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
REWARD = np.array([[3., 2., 1.], [1., 3., 2.], [2., 1., 3.]])
STATE_P = np.array([.2, .3, .5])
SEEDS = [17, 29, 43]
ROUTES = ["on_policy_weighted", "on_policy_unweighted", "fixed_batch_weighted"]
LABELS = ["Fresh data + reward", "Fresh data + weight 1", "Reuse first batch + reward"]
COLORS = ["#007c91", "#b96035", "#7160a6"]
UPDATES = 300
BATCH = 96
LR = .5

class Actor(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.hidden = torch.nn.Linear(3, 6)
        self.output = torch.nn.Linear(6, 3)
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            self.hidden.weight.copy_(torch.from_numpy(rng.normal(0, .2, (6, 3))))
            self.hidden.bias.zero_()
            self.output.weight.zero_()
            self.output.bias.zero_()
    def forward(self, x):
        return self.output(torch.tanh(self.hidden(x)))

def flat_parameters(model):
    return np.concatenate([p.detach().numpy().ravel() for p in model.parameters()])

def exact_evaluation(model):
    with torch.no_grad():
        policy = model(torch.eye(3)).softmax(-1).numpy()
    value = (policy * REWARD).sum(1)
    return policy, value, float(STATE_P @ value)

def train_run(seed, route, updates=UPDATES, batch=BATCH, learning_rate=LR, baseline=0.):
    model = Actor(seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    tape = np.random.default_rng(seed + 1000).random((updates, batch, 2))
    params, policies, values, objectives = [], [], [], []
    gradients, losses, sampled_states, sampled_actions, rewards, sample_means = [], [], [], [], [], []
    policy, val, obj = exact_evaluation(model)
    params.append(flat_parameters(model)); policies.append(policy); values.append(val); objectives.append(obj)
    fixed = None
    for step in range(updates):
        states = np.searchsorted(np.cumsum(STATE_P), tape[step, :, 0], side="right")
        if route == "fixed_batch_weighted" and fixed is not None:
            states, actions = fixed
        else:
            cumulative = np.cumsum(policy[states], axis=1)
            actions = (tape[step, :, 1, None] > cumulative).sum(1)
            if route == "fixed_batch_weighted":
                fixed = (states.copy(), actions.copy())
        reward = REWARD[states, actions]
        weights = np.ones_like(reward) if route == "on_policy_unweighted" else reward-baseline
        logits = model(torch.eye(3)[torch.from_numpy(states)])
        per_sample_ce = F.cross_entropy(logits, torch.from_numpy(actions), reduction="none")
        loss = (per_sample_ce * torch.from_numpy(weights)).mean()
        optimizer.zero_grad()
        loss.backward()
        gradients.append(np.concatenate([p.grad.numpy().ravel().copy() for p in model.parameters()]))
        optimizer.step()
        losses.append(float(loss.detach()))
        sampled_states.append(states.copy()); sampled_actions.append(actions.copy())
        rewards.append(reward.copy()); sample_means.append(float(reward.mean()))
        policy, val, obj = exact_evaluation(model)
        params.append(flat_parameters(model)); policies.append(policy); values.append(val); objectives.append(obj)
    weighted_counts = np.zeros((3, 3))
    for s, a, r in zip(sampled_states[0], sampled_actions[0], rewards[0]):
        weighted_counts[s, a] += r
    empirical_target = weighted_counts / weighted_counts.sum(1, keepdims=True)
    return dict(seed=seed, route=route, parameter_count=len(params[0]),
        updates=updates, batch=batch, learning_rate=learning_rate, baseline=baseline,
        params=np.array(params), policies=np.array(policies), state_values=np.array(values),
        expected_returns=np.array(objectives), gradients=np.array(gradients), losses=np.array(losses),
        states=np.array(sampled_states), actions=np.array(sampled_actions),
        rewards=np.array(rewards), sampled_mean_rewards=np.array(sample_means),
        weighted_first_batch_counts=weighted_counts, empirical_fixed_target=empirical_target,
        fresh_interactions=batch if route=="fixed_batch_weighted" else updates*batch,
        processed_training_rows=updates*batch)

def mechanism_examples():
    p = torch.tensor([.2, .3, .5])
    z = p.log().requires_grad_()
    ce = F.cross_entropy(z[None], torch.tensor([0]), reduction="none")[0]
    weighted_loss = 2*ce
    grad = torch.autograd.grad(weighted_loss, z)[0]
    next_p = (z.detach() - .1*grad).softmax(-1)
    signs = []
    for weight in [-2., 0., 2.]:
        zi = p.log().requires_grad_()
        li = weight*F.cross_entropy(zi[None], torch.tensor([0]))
        gi = torch.autograd.grad(li, zi)[0]
        signs.append(dict(weight=weight, loss=float(li.detach()), gradient=gi.tolist(),
            next_policy=(zi.detach()-.1*gi).softmax(-1).tolist()))
    base = torch.tensor([[.2, -.1, .3], [.4, .1, -.2], [-.1, .2, .5], [.3, .1, -.2]], requires_grad=True)
    actions = torch.tensor([0, 2, 1, 0])
    weights = torch.tensor([2., 1., 1., 1.])
    per_row = F.cross_entropy(base, actions, reduction="none")
    episode_loss = (per_row*weights).sum()/2
    episode_grad = torch.autograd.grad(episode_loss, base, retain_graph=True)[0]
    row_loss = (per_row*weights).mean()
    row_grad = torch.autograd.grad(row_loss, base, retain_graph=True)[0]
    duplicate_indices = torch.tensor([0, 0, 1, 2, 3])
    replicated_sum = per_row[duplicate_indices].sum()/2
    replicated_grad = torch.autograd.grad(replicated_sum, base, retain_graph=True)[0]
    replicated_mean = per_row[duplicate_indices].mean()
    replicated_mean_grad = torch.autograd.grad(replicated_mean, base, retain_graph=True)[0]
    ce_loss = (per_row*weights).mean()
    logp_loss = -(F.log_softmax(base,-1).gather(1,actions[:,None]).squeeze(1)*weights).mean()
    ce_grad = torch.autograd.grad(ce_loss,base,retain_graph=True)[0]
    logp_grad = torch.autograd.grad(logp_loss,base)[0]
    mu = np.array([.5,.5]); pi = np.array([.2,.8]); rewards = np.array([1.,2.])
    scores = np.eye(2)-pi
    stale = (mu[:,None]*rewards[:,None]*scores).sum(0)
    current = (pi[:,None]*rewards[:,None]*scores).sum(0)
    ratio = pi/mu
    corrected = (mu[:,None]*ratio[:,None]*rewards[:,None]*scores).sum(0)
    unweighted_score = (pi[:,None]*scores).sum(0)
    u = torch.tensor(.4,requires_grad=True)
    logp = F.log_softmax(torch.stack([u, -u]),dim=0)[0]
    advantage = 2-u
    detached = -logp*advantage.detach()
    attached = -logp*advantage
    detached_grad = torch.autograd.grad(detached,u,retain_graph=True)[0]
    attached_grad = torch.autograd.grad(attached,u)[0]
    return dict(single_sample=dict(policy=p.tolist(),action=0,weight=2.,ce=float(ce.detach()),
                loss=float(weighted_loss.detach()),logit_loss_gradient=grad.tolist(),learning_rate=.1,next_policy=next_p.tolist()),
        signed_weights=signs,
        normalization=dict(logits=base.detach().tolist(),actions=actions.tolist(),weights=weights.tolist(),
            episodes=2,rows=4,replicated_rows=5,episode_loss=float(episode_loss.detach()),
            row_mean_loss=float(row_loss.detach()),replicated_mean_loss=float(replicated_mean.detach()),
            episode_gradient=episode_grad.tolist(),row_mean_gradient=row_grad.tolist(),
            replicated_sum_gradient=replicated_grad.tolist(),replicated_mean_gradient=replicated_mean_grad.tolist(),
            same_denominator_max_difference=float((episode_grad-replicated_grad).abs().max()),
            row_gradient_scale=.5,replicated_mean_gradient_scale=.4),
        api_equivalence=dict(ce_loss=float(ce_loss.detach()),logp_loss=float(logp_loss.detach()),
            loss_difference=float((ce_loss-logp_loss).abs().detach()),
            gradient_max_difference=float((ce_grad-logp_grad).abs().max())),
        stale_data=dict(behavior=mu.tolist(),current_policy=pi.tolist(),rewards=rewards.tolist(),
            score_vectors=scores.tolist(),stale_gradient=stale.tolist(),true_gradient=current.tolist(),
            importance_ratios=ratio.tolist(),corrected_gradient=corrected.tolist(),
            fixed_batch_population_target=(mu*rewards/(mu@rewards)).tolist(),
            expected_unweighted_score=unweighted_score.tolist()),
        detach=dict(parameter=float(u.detach()),log_probability=float(logp.detach()),
            advantage=float(advantage.detach()),detached_gradient=float(detached_grad),
            attached_gradient=float(attached_grad),extra_gradient=float(attached_grad-detached_grad)))

# MAIN_OUTPUT
def save_plot(fig, path):
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)

def make_figures(runs, mech, out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.2,"figure.dpi":110})
    paths=[]
    def finish(fig, name):
        path=out/name;save_plot(fig,path);paths.append(path.as_posix())
    fig,ax=plt.subplots(figsize=(8,4.8))
    for route,label,color in zip(ROUTES,LABELS,COLORS):
        values=np.stack([r["expected_returns"] for r in runs if r["route"]==route])
        for row in values:ax.plot(row,color=color,alpha=.2,linewidth=.9)
        ax.plot(values.mean(0),color=color,label=label,linewidth=2.5)
        ax.fill_between(np.arange(values.shape[1]),values.min(0),values.max(0),color=color,alpha=.1)
    ax.axhline(3,color="#374151",linestyle="--",label="Optimal expected reward")
    ax.set(xlabel="Optimizer updates",ylabel="Exact expected reward J",ylim=(.95,3.08),title="Same actor; three ways to use sampled actions")
    ax.legend(loc="lower right",fontsize=9);fig.tight_layout();finish(fig,"figure-01-learning.png")
    fig,axes=plt.subplots(1,3,figsize=(10,3.7))
    for route,label,ax in zip(ROUTES,LABELS,axes):
        pol=next(r["policies"][-1] for r in runs if r["seed"]==17 and r["route"]==route)
        ax.imshow(pol,vmin=0,vmax=1,cmap="Blues")
        for s in range(3):
            for a in range(3):ax.text(a,s,f"{pol[s,a]:.3f}",ha="center",va="center",color="white" if pol[s,a]>.6 else "#17212d")
        ax.set(xticks=[0,1,2],xticklabels=["A","B","C"],yticks=[0,1,2],yticklabels=["s0","s1","s2"],xlabel="Action",title=label)
        ax.grid(False)
    fig.suptitle("Final action probabilities | seed 17",y=1.03)
    fig.tight_layout();finish(fig,"figure-02-final-policy.png")
    fig,axes=plt.subplots(1,3,figsize=(10,3.7))
    r=next(r for r in runs if r["seed"]==17 and r["route"]=="fixed_batch_weighted")
    for state,ax in enumerate(axes):
        x=np.arange(3)
        ax.bar(x-.19,r["empirical_fixed_target"][state],width=.36,label="Count x reward target",color="#bbb0d5")
        ax.bar(x+.19,r["policies"][-1,state],width=.36,label="Trained actor",color=COLORS[2])
        ax.set(xticks=x,xticklabels=["A","B","C"],ylim=(0,1),title=f"State s{state}",ylabel="Action probability")
    axes[0].legend(fontsize=8);fig.tight_layout();finish(fig,"figure-03-fixed-target.png")
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for route,label,color in zip(ROUTES,LABELS,COLORS):
        r=next(r for r in runs if r["seed"]==17 and r["route"]==route)
        axes[0].plot(r["losses"],alpha=.75,color=color,label=label)
        axes[1].plot(r["expected_returns"],color=color,label=label)
    axes[0].set(xlabel="Updates",ylabel="Training loss",title="Loss uses each route's training data")
    axes[1].set(xlabel="Updates",ylabel="Exact expected reward",title="J evaluates the current actor")
    axes[0].legend(fontsize=8);fig.tight_layout();finish(fig,"figure-04-loss-return.png")
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    x=np.arange(3);before=np.array(mech["single_sample"]["policy"])
    for sign,color in zip(mech["signed_weights"],["#b96035","#777777","#007c91"]):
        axes[0].plot(x,sign["gradient"],marker="o",label=f"Weight {sign['weight']:g}",color=color)
        axes[1].plot(x,sign["next_policy"],marker="o",label=f"Weight {sign['weight']:g}",color=color)
    axes[0].axhline(0,color="#333333",linewidth=.8)
    axes[1].scatter(x,before,color="#111111",marker="x",s=70,label="Before update",zorder=6)
    for ax in axes:ax.set(xticks=x,xticklabels=["Chosen A","B","C"]);ax.legend(fontsize=8)
    axes[0].set(ylabel="Loss gradient w.r.t. logit",title="Signed weights change the update")
    axes[1].set(ylabel="Action probability",title="One SGD step, learning rate 0.1")
    fig.tight_layout();finish(fig,"figure-05-signed-weight.png")
    fig,ax=plt.subplots(figsize=(7.8,4.2))
    norms=[1.,.5,1.,.4];names=["Weighted sum / 2 episodes","Weighted mean / 4 rows","Replicated sum / 2 episodes","Replicated mean / 5 rows"]
    ax.barh(names[::-1],norms[::-1],color=["#007c91","#b96035","#007c91","#b96035"][::-1])
    for i,v in enumerate(norms[::-1]):ax.text(v+.025,i,f"{v:.1f}x",va="center")
    ax.set(xlim=(0,1.2),xlabel="Gradient scale relative to episode objective",title="The numerator matches; check the denominator")
    fig.tight_layout();finish(fig,"figure-06-normalization.png")
    fig,ax=plt.subplots(figsize=(7.8,4.4))
    names=["Stale samples","Fresh distribution","Importance corrected"]
    vals=[mech["stale_data"][key][1] for key in ["stale_gradient","true_gradient","corrected_gradient"]]
    ax.bar(names,vals,color=["#b96035","#007c91","#7160a6"])
    ax.axhline(0,color="#333333");ax.set(ylabel="Ascent gradient of action B logit",title="Reusing old samples can reverse the direction",ylim=(-.26,.24))
    for i,v in enumerate(vals):ax.text(i,v+(.012 if v>=0 else -.025),f"{v:+.2f}",ha="center")
    fig.tight_layout();finish(fig,"figure-07-stale-direction.png")
    fig,ax=plt.subplots(figsize=(8,4.4))
    x=np.linspace(.01,.99,199)
    ax.plot(x,1+x,label="True expected reward J = 1 + p(B)",color="#007c91",linewidth=2.5)
    ax2=ax.twinx()
    obj=.5*np.log(1-x)+np.log(x)
    ax2.plot(x,obj,color="#7160a6",label="Stale weighted log likelihood",linewidth=2.5)
    ax.axvline(2/3,color="#7160a6",linestyle="--")
    ax.axvline(.8,color="#b96035",linestyle=":",label="Current p(B) = 0.8")
    ax.set(xlabel="Current action probability p(B)",ylabel="Expected reward",title="The fixed dataset prefers p(B) = 2/3")
    ax2.set(ylabel="Fixed-data objective",ylim=(-4,-.8));ax2.grid(False)
    handles,labels=ax.get_legend_handles_labels();h2,l2=ax2.get_legend_handles_labels()
    ax.legend(handles+h2,labels+l2,loc="lower center",fontsize=8)
    fig.tight_layout();finish(fig,"figure-08-stale-objective.png")
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for route,label,color in zip(ROUTES,LABELS,COLORS):
        rs=[r for r in runs if r["route"]==route]
        i=ROUTES.index(route)
        axes[0].bar(i,sum(r["fresh_interactions"] for r in rs),color=color)
        axes[1].bar(i,sum(r["processed_training_rows"] for r in rs),color=color)
    for ax in axes:ax.set(xticks=np.arange(3),xticklabels=["Fresh\nreward","Fresh\nweight 1","Fixed\nreward"]);ax.ticklabel_format(style="plain",axis="y")
    axes[0].set(title="New environment interactions",ylabel="Samples across three seeds")
    axes[1].set(title="Rows used in training",ylabel="Samples across three seeds")
    fig.tight_layout();finish(fig,"figure-09-data-budget.png")
    fig,ax=plt.subplots(figsize=(7,4))
    x=np.arange(3)
    for route,label,color,offset in zip(ROUTES,LABELS,COLORS,[-.23,0,.23]):
        vals=[next(r["expected_returns"][-1] for r in runs if r["route"]==route and r["seed"]==seed) for seed in SEEDS]
        ax.bar(x+offset,vals,width=.22,color=color,label=label)
    ax.axhline(2,color="#777777",linestyle=":",label="Uniform actor")
    ax.set(xticks=x,xticklabels=SEEDS,xlabel="Seed",ylabel="Final exact expected reward",ylim=(0,3.15),title="All three repetitions are shown")
    ax.legend(fontsize=8,loc="lower right");fig.tight_layout();finish(fig,"figure-10-seeds.png")
    return paths

def main():
    root=Path(__file__).resolve().parents[1]
    result_dir=root/"sources/experiments/policy-gradient-supplement-2018"
    result_dir.mkdir(parents=True,exist_ok=True)
    runs=[]
    for seed in SEEDS:
        for route in ROUTES:
            run=train_run(seed,route);runs.append(run)
            array_path=result_dir/f"{route}-seed{seed}.npz"
            np.savez_compressed(array_path,**{k:v for k,v in run.items() if isinstance(v,np.ndarray)})
            print(json.dumps({"seed":seed,"route":route,"final_J":float(run["expected_returns"][-1]),"updates":run["updates"]}),flush=True)
    mech=mechanism_examples()
    figures=make_figures(runs,mech,root/"assets/diagrams/policy-gradient-supplement-2018")
    summary=dict(experiment="Weighted classification implementation of policy gradients",
        runtime=dict(torch=torch.__version__,numpy=np.__version__,dtype="float64",device="cpu",threads=1),
        protocol=dict(seeds=SEEDS,routes=ROUTES,updates=UPDATES,batch_size=BATCH,learning_rate=LR,
            optimizer="SGD, no momentum or weight decay",architecture="3 one-hot -> 6 tanh -> 3 logits",
            parameter_count=45,state_probabilities=STATE_P.tolist(),reward_matrix=REWARD.tolist(),
            shared_random_tape="Each seed uses the same state/action uniforms across routes; fixed route reuses the first sampled batch.",
            evaluation="Exact enumeration of 3 states x 3 actions after every update"),
        counts=dict(runs=len(runs),optimizer_updates=sum(r["updates"] for r in runs),
            fresh_environment_interactions=sum(r["fresh_interactions"] for r in runs),
            processed_training_rows=sum(r["processed_training_rows"] for r in runs),
            parameter_snapshots=sum(len(r["params"]) for r in runs)),
        mechanisms=mech,runs=[],figures=[Path(p).relative_to(root).as_posix() for p in figures])
    for r in runs:
        summary["runs"].append(dict(seed=r["seed"],route=r["route"],
            initial_J=float(r["expected_returns"][0]),final_J=float(r["expected_returns"][-1]),
            final_policy=r["policies"][-1].tolist(),final_state_values=r["state_values"][-1].tolist(),
            first_loss=float(r["losses"][0]),last_loss=float(r["losses"][-1]),
            first_sample_reward=float(r["sampled_mean_rewards"][0]),last_sample_reward=float(r["sampled_mean_rewards"][-1]),
            weighted_first_batch_counts=r["weighted_first_batch_counts"].tolist(),
            fixed_target=r["empirical_fixed_target"].tolist(),
            fixed_target_max_difference=float(np.max(np.abs(r["policies"][-1]-r["empirical_fixed_target"]))),
            updates=r["updates"],fresh_interactions=r["fresh_interactions"],processed_training_rows=r["processed_training_rows"],
            arrays=f"sources/experiments/policy-gradient-supplement-2018/{r['route']}-seed{r['seed']}.npz"))
    path=result_dir/"results.json";path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(results=path.relative_to(root).as_posix(),counts=summary["counts"],figures=summary["figures"]),ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
