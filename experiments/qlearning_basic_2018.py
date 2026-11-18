# %%
from pathlib import Path
from collections import deque
import copy, json, platform, time
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/qlearning-basic-2018"
FIG = ROOT / "assets/experiments/qlearning-basic-2018"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
np.set_printoptions(precision=6, suppress=True)
GAMMA = 0.9
C_WIN_PROB = .75
C_WIN_REWARD = 4.
C_LOSS_REWARD = -2.
BATCH_SIZE = 64
TARGET_COPY_EVERY = 50
EPSILON_MIN = .1
STATES = ["S", "B", "C", "END"]
results = {"source_video":"o_g9JUMw1Oc", "gamma":GAMMA,
           "environment":{"python":platform.python_version(),
                          "numpy":np.__version__, "torch":torch.__version__,
                          "device":"cpu", "cpu_threads":2}}
print(results["environment"])

# %%
# (probability, next_state, reward, terminated)
TRANSITIONS = {
    (0,0): [(1.,3,1.,True)], (0,1): [(1.,1,0.,False)],
    (1,0): [(1.,3,.5,True)], (1,1): [(1.,2,0.,False)],
    (2,0): [(1.,3,2.,True)],
    (2,1): [(C_WIN_PROB,3,C_WIN_REWARD,True),
            (1-C_WIN_PROB,3,C_LOSS_REWARD,True)]
}
def evaluate_policy(policy):
    P = np.zeros((3,3))
    r = np.zeros(3)
    for s in range(3):
        for p, ns, reward, terminal in TRANSITIONS[(s,int(policy[s]))]:
            r[s] += p * reward
            if not terminal:
                P[s,ns] += p
    return np.linalg.solve(np.eye(3)-GAMMA*P, r)

def q_from_value(v):
    q = np.zeros((3,2))
    for s in range(3):
        for a in range(2):
            q[s,a] = sum(p*(r + (0. if end else GAMMA*v[ns]))
                         for p,ns,r,end in TRANSITIONS[(s,a)])
    return q

policy = np.zeros(3,dtype=int)
policy_history = []
for iteration in range(3):
    v = evaluate_policy(policy)
    q_exact = q_from_value(v)
    improved = q_exact.argmax(axis=1)
    policy_history.append({"iteration":iteration,"policy":policy.tolist(),
                           "V":v.tolist(),"Q":q_exact.tolist(),
                           "improved_policy":improved.tolist()})
    print("iteration",iteration,"policy",policy.tolist(),"V",v)
    print("Q =",q_exact,"next =",improved.tolist())
    policy = improved
optimal_policy = policy.copy()
optimal_v = evaluate_policy(optimal_policy)
optimal_q = q_from_value(optimal_v)
results["transitions"] = {f"{s},{a}":rows for (s,a),rows in TRANSITIONS.items()}
results["policy_iteration"] = policy_history
results["optimal_policy"] = optimal_policy.tolist()
results["optimal_V"] = optimal_v.tolist()
results["optimal_Q"] = optimal_q.tolist()

# %%
fig, axes = plt.subplots(1,3,figsize=(12,4.3),constrained_layout=True)
for ax, row in zip(axes,policy_history):
    qv = np.array(row["Q"])
    im = ax.imshow(qv,vmin=0,vmax=2.5,cmap="YlGnBu",aspect="auto")
    for s in range(3):
        for a in range(2):
            ax.text(a,s,f"{qv[s,a]:.3f}",ha="center",va="center",
                    color="white" if qv[s,a]>1.6 else "#17202a",fontsize=13)
        ax.add_patch(Rectangle((row["policy"][s]-.48,s-.47),.96,.94,
                               fill=False,edgecolor="#d95f02",linewidth=3))
    ax.set(xticks=[0,1],xticklabels=["a0","a1"],yticks=range(3),
           yticklabels=STATES[:3],xlabel="First action, then follow current policy")
    ax.set_title(f"Policy {row['iteration']}: {row['policy']}\nV(S) = {row['V'][0]:.3f}")
fig.suptitle("Exact Q values during policy iteration\nOrange border = action chosen by the current policy")
fig.savefig(FIG/"01-policy-improvement.png",dpi=160)
plt.close(fig)
print("Orange borders follow policies:", [row["policy"] for row in policy_history])


# %%
vb = np.mean([0,1,1,1,1,1,1,0])
mc_eight = np.array([0.,vb])
td_eight = np.array([vb,vb])
returns = GAMMA**2 * np.array([C_LOSS_REWARD,C_WIN_REWARD])
probs = np.array([1-C_WIN_PROB,C_WIN_PROB])
mean_g = float(probs @ returns)
var_g = float(probs @ (returns-mean_g)**2)
continue_v = evaluate_policy([1,1,1])
exact_td = GAMMA * continue_v[1]
biased_td = GAMMA * .5
rng = np.random.default_rng(2018)
sample_returns = np.where(rng.random((2000,100)) < C_WIN_PROB,
                          C_WIN_REWARD,C_LOSS_REWARD) * GAMMA**2
sample_means = sample_returns.mean(axis=1)
print("course 8 episodes: MC",mc_eight,"TD",td_eight)
print("MC outcomes",returns,"probabilities",probs)
print("MC expectation",mean_g,"variance",var_g)
print("TD using exact V(B) for the all-a1 policy:",exact_td,
      "TD with estimated V(B)=0.5:",biased_td)
print("2000 means of 100 returns: mean",sample_means.mean(),
      "variance",sample_means.var(),"theoretical variance",var_g/100)
results["mc_td"] = {"course_MC":mc_eight.tolist(),"course_TD":td_eight.tolist(),
                   "return_values":returns.tolist(),"probabilities":probs.tolist(),
                   "mean":mean_g,"variance":var_g,"exact_TD":float(exact_td),
                   "biased_TD":float(biased_td),
                   "sample_mean_average":float(sample_means.mean()),
                   "sample_mean_variance":float(sample_means.var())}
fig, axes = plt.subplots(1,2,figsize=(11,4.3),constrained_layout=True)
plot_values, groups = np.unique(returns,return_inverse=True)
plot_probs = np.zeros(len(plot_values))
np.add.at(plot_probs,groups,probs)
axes[0].bar(plot_values,plot_probs,width=.55,color=["#d55e00","#126782"][:len(plot_values)])
axes[0].set(xlabel="Discounted return from S",ylabel="Probability",
            xticks=plot_values,ylim=(0,max(.85,float(plot_probs.max())+.1)),
            title="One complete trajectory: all-a1 policy")
for x,p in zip(plot_values,plot_probs):axes[0].text(x,p+.02,f"{p:.0%}",ha="center")
axes[1].hist(sample_means,bins=30,color="#8ac3d0",edgecolor="white")
axes[1].axvline(exact_td,color="#126782",lw=2,label=f"Exact TD = {exact_td:.3f}")
axes[1].axvline(biased_td,color="#d55e00",lw=2,ls="--",label=f"Biased TD = {biased_td:.3f}")
axes[1].set(xlabel="Mean of 100 sampled MC returns",ylabel="Count",
            title="2,000 independently sampled batches")
axes[1].legend()
fig.savefig(FIG/"02-mc-td.png",dpi=160)
plt.close(fig)

# %%
q_demo = np.array([0.,1.,0.])
epsilon = .1
eps_prob = np.full(3,epsilon/3)
eps_prob[q_demo.argmax()] += 1-epsilon
def boltzmann(q,temperature=1.):
    z = np.asarray(q,dtype=float)/temperature
    weights = np.exp(z-z.max())
    return weights/weights.sum()
boltz = {str(t):boltzmann(q_demo,t).tolist() for t in [1.,.5,2.]}
print("epsilon-greedy:",eps_prob)
print("Boltzmann:",boltz)
print("add 100 to all Q:",boltzmann(q_demo+100))
print("scale Q by 2:",boltzmann(2*q_demo))
print("100 visits, never choosing a specified non-greedy action:",
      (1-epsilon/3)**100)
results["exploration"] = {"Q":q_demo.tolist(),"epsilon":epsilon,
                         "epsilon_probabilities":eps_prob.tolist(),"boltzmann":boltz,
                         "never_choose_probability_100":float((1-epsilon/3)**100)}

# %%
q_before = np.array([[.6,.4],[.8,1.1],[1.5,2.2],[0.,0.]])
q_target = np.array([[.7,.6],[.7,2.],[2.5,3.],[99.,99.]])
s_batch = np.array([0,1,2])
a_batch = np.array([1,1,0])
r_batch = np.array([0.,0.,2.])
ns_batch = np.array([1,2,3])
done_batch = np.array([False,False,True])
targets = r_batch+GAMMA*(~done_batch)*q_target[ns_batch].max(axis=1)
selected = q_before[s_batch,a_batch]
delta = targets-selected
q_parameter = torch.tensor(q_before,dtype=torch.float64,requires_grad=True)
chosen = q_parameter[s_batch,a_batch]
fixed_targets = torch.tensor(targets,dtype=torch.float64)
loss = .5*(chosen-fixed_targets).square().mean()
loss.backward()
gradient = q_parameter.grad.numpy().copy()
q_after = q_before-.3*gradient
print("targets:",targets,"chosen Q:",selected,"TD errors:",delta)
print("half mean squared loss:",loss.item())
print("gradient at chosen entries:",gradient[s_batch,a_batch])
print("after one SGD step:",q_after[s_batch,a_batch])
copied_targets = r_batch+GAMMA*(~done_batch)*q_before[ns_batch].max(axis=1)
print("targets immediately after copying online -> target:",copied_targets)
print("residuals after a copy:",copied_targets-selected)
results["one_batch"] = {"Q_before":q_before.tolist(),"target_Q":q_target.tolist(),
                        "states":s_batch.tolist(),"actions":a_batch.tolist(),
                        "rewards":r_batch.tolist(),"next_states":ns_batch.tolist(),
                        "terminated":done_batch.tolist(),"targets":targets.tolist(),
                        "chosen_Q":selected.tolist(),"TD_errors":delta.tolist(),
                        "half_MSE":loss.item(),"gradient":gradient.tolist(),
                        "learning_rate":.3,"Q_after":q_after.tolist(),
                        "copied_targets":copied_targets.tolist()}

# %%
class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4,16),nn.ReLU(),nn.Linear(16,2))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
    def forward(self,x):
        return self.layers(x)

def step_world(s,a,rng):
    options = TRANSITIONS[(s,a)]
    pick = int(rng.choice(len(options),p=[row[0] for row in options]))
    _,ns,reward,end = options[pick]
    return ns,reward,end

def train_dqn(explore,steps=12000,seed=2018):
    torch.manual_seed(seed)
    action_rng = np.random.default_rng(seed+1)
    replay_rng = np.random.default_rng(seed+2)
    env_rng = np.random.default_rng(seed+3)
    online = QNetwork()
    target = copy.deepcopy(online)
    target.requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(),lr=.003)
    eye = torch.eye(4)
    replay = deque(maxlen=2048)
    visits = np.zeros((3,2),dtype=int)
    uses = np.zeros(steps,dtype=int)
    history, trace, episodes = [], [], []
    updates = 0
    state, episode_return, episode_length = 0,0.,0

    def log(step,epsilon):
        with torch.no_grad():
            q_values = online(eye[:3]).numpy()
        greedy = q_values.argmax(axis=1)
        history.append({"step":step,"epsilon":float(epsilon),
                        "greedy_policy":greedy.tolist(),
                        "greedy_expected_return":float(evaluate_policy(greedy)[0]),
                        "Q":q_values.tolist(),
                        "latest_100_behavior_mean":float(np.mean(episodes[-100:])) if episodes else None})
    log(0,1. if explore else 0.)
    started = time.perf_counter()
    for t in range(1,steps+1):
        eps = max(EPSILON_MIN,1.-(1-EPSILON_MIN)*(t-1)/4000) if explore else 0.
        with torch.no_grad():
            greedy_action = int(online(eye[state:state+1]).argmax(dim=1).item())
        action = int(action_rng.integers(2)) if action_rng.random()<eps else greedy_action
        next_state,reward,terminated = step_world(state,action,env_rng)
        visits[state,action] += 1
        replay.append((state,action,reward,next_state,terminated,t-1))
        episode_return += GAMMA**episode_length*reward
        episode_length += 1

        if len(replay)>=BATCH_SIZE:
            indices = replay_rng.choice(len(replay),BATCH_SIZE,replace=False)
            batch = np.array([replay[int(i)] for i in indices],dtype=float)
            si = torch.tensor(batch[:,0],dtype=torch.long)
            ai = torch.tensor(batch[:,1],dtype=torch.long)
            ri = torch.tensor(batch[:,2],dtype=torch.float32)
            ni = torch.tensor(batch[:,3],dtype=torch.long)
            di = torch.tensor(batch[:,4],dtype=torch.bool)
            uses[batch[:,5].astype(int)] += 1
            with torch.no_grad():
                y = ri + GAMMA*(~di).float()*target(eye[ni]).max(dim=1).values
                probe_target = GAMMA*target(eye[1:2]).max().item()
            prediction = online(eye[si]).gather(1,ai[:,None]).squeeze(1)
            mse = (prediction-y).square().mean()
            optimizer.zero_grad()
            mse.backward()
            optimizer.step()
            updates += 1
            if updates<=600:
                with torch.no_grad():
                    trace.append({"update":updates,"fixed_probe_target":float(probe_target),
                                  "online_S_a1":online(eye[0:1])[0,1].item(),
                                  "copy_after":updates%TARGET_COPY_EVERY==0})
            if updates%TARGET_COPY_EVERY==0:
                target.load_state_dict(online.state_dict())

        if terminated:
            episodes.append(float(episode_return))
            state,episode_return,episode_length = 0,0.,0
        else:
            state = next_state
        if t%100==0:
            log(t,eps)
    elapsed = time.perf_counter()-started
    with torch.no_grad():
        final_q = online(eye[:3]).numpy()
        final_target = target(eye[:3]).numpy()
    greedy = final_q.argmax(axis=1)
    return {"explore":explore,"seed":seed,"environment_steps":steps,
            "updates":updates,"target_copies":updates//TARGET_COPY_EVERY,
            "parameters":sum(p.numel() for p in online.parameters()),
            "episode_count":len(episodes),"unfinished_episode_length":episode_length,
            "elapsed_seconds":elapsed,"final_Q":final_q.tolist(),
            "final_target_Q":final_target.tolist(),
            "greedy_policy":greedy.tolist(),
            "greedy_expected_return":float(evaluate_policy(greedy)[0]),
            "visits":visits.tolist(),"history":history,"target_trace":trace,
            "episodes":episodes,"sample_uses":uses.tolist(),
            "sample_use_mean":float(uses.mean()),
            "sample_use_median":float(np.median(uses)),
            "sample_use_max":int(uses.max()),
            "sample_use_zero":int(np.sum(uses==0))}

print("Q-network parameter count:",sum(p.numel() for p in QNetwork().parameters()))

# %%
exploring_run = train_dqn(True)
greedy_only_run = train_dqn(False)
runs = {"epsilon_greedy":exploring_run,"greedy_only":greedy_only_run}
for name,run in runs.items():
    print(name)
    for key in ["environment_steps","updates","target_copies","parameters","episode_count",
                "greedy_policy","greedy_expected_return","sample_use_mean","sample_use_max","elapsed_seconds"]:
        print(" ",key,run[key])
    print(" Q =",np.array(run["final_Q"]))
    print(" visits =",np.array(run["visits"]))
results["training"] = runs

# %%
fig, axes = plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
colors = {"epsilon_greedy":"#126782","greedy_only":"#d55e00"}
for name,run in runs.items():
    h=run["history"]
    steps=[x["step"] for x in h]
    axes[0].plot(steps,[x["greedy_expected_return"] for x in h],label=name,color=colors[name])
    axes[1].plot(steps,[x["Q"][0][1] for x in h],label=name,color=colors[name])
axes[0].axhline(optimal_v[0],color="#444",ls="--",label=f"Optimal = {optimal_v[0]:.3f}")
axes[1].axhline(optimal_q[0,1],color="#444",ls="--",label=f"Exact Q*(S,a1) = {optimal_q[0,1]:.3f}")
axes[0].set(xlabel="Environment interactions",ylabel="Expected discounted return from S",
            title="Greedy policy evaluated with the listed world rules")
axes[1].set(xlabel="Environment interactions",ylabel="Online Q(S,a1)",
            title="The estimated value of continuing from S")
for ax in axes:
    ax.grid(alpha=.2)
    ax.legend()
fig.savefig(FIG/"03-dqn-training.png",dpi=160)
plt.close(fig)
print("Both runs use 12,000 interactions; curves evaluate greedy decisions, epsilon=0 at evaluation.")


# %%
tr = exploring_run["target_trace"]
fig, ax = plt.subplots(figsize=(11,4.4),constrained_layout=True)
x=[r["update"] for r in tr]
ax.plot(x,[r["online_S_a1"] for r in tr],color="#126782",label="Online Q(S,a1)")
ax.step(x,[r["fixed_probe_target"] for r in tr],where="post",
        color="#d55e00",label="Target for S --a1, reward 0--> B")
for k in range(TARGET_COPY_EVERY,601,TARGET_COPY_EVERY):ax.axvline(k,color="gray",alpha=.16)
ax.set(xlabel="Optimizer updates",ylabel="Value",
       title=f"Same probe transition; target network copied after every {TARGET_COPY_EVERY} updates")
ax.grid(alpha=.2);ax.legend()
fig.savefig(FIG/"04-target-network.png",dpi=160)
plt.close(fig)
print(f"Trace records targets before copying every {TARGET_COPY_EVERY} updates.")
print("First three available copy boundaries:")
for k in range(TARGET_COPY_EVERY,min(599,3*TARGET_COPY_EVERY)+1,TARGET_COPY_EVERY):
    print(tr[k-1],tr[k])


# %%
fig, axes = plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
max_count=max(np.max(run["visits"]) for run in runs.values())
for ax,(name,run) in zip(axes,runs.items()):
    counts=np.array(run["visits"])
    ax.imshow(np.log1p(counts),vmin=0,vmax=np.log1p(max_count),cmap="Blues",aspect="auto")
    for s in range(3):
        for a in range(2):
            ax.text(a,s,str(counts[s,a]),ha="center",va="center",fontsize=14,
                    color="white" if counts[s,a]>500 else "#17202a")
    ax.set(xticks=[0,1],xticklabels=["a0","a1"],yticks=range(3),
           yticklabels=STATES[:3],xlabel="Action",title=name)
fig.suptitle("Actual state-action visits in 12,000 environment interactions\nColor uses log(1+count); labels show exact counts")
fig.savefig(FIG/"05-state-action-counts.png",dpi=160)
plt.close(fig)
print("Exploration determines which transitions enter the replay buffer.")


# %%
def sample_policy_returns(policy,episodes=10000,seed=2077):
    rng=np.random.default_rng(seed)
    values=[]
    for _ in range(episodes):
        state,total,t=0,0.,0
        while True:
            ns,r,end=step_world(state,int(policy[state]),rng)
            total += GAMMA**t*r
            if end:
                break
            state,t=ns,t+1
        values.append(total)
    return np.array(values)

evaluations={}
for name,run in runs.items():
    sampled=sample_policy_returns(run["greedy_policy"])
    evaluations[name]={"episodes":len(sampled),"mean":float(sampled.mean()),
                       "sample_std":float(sampled.std(ddof=1)),
                       "standard_error":float(sampled.std(ddof=1)/np.sqrt(len(sampled))),
                       "exact":run["greedy_expected_return"],
                       "total_sampled_training_items":run["updates"]*BATCH_SIZE}
    print(name,evaluations[name])
    print("Replay use mean / median / max / never used:",
          run["sample_use_mean"],run["sample_use_median"],
          run["sample_use_max"],run["sample_use_zero"])
results["evaluation"]=evaluations

# %%
results["configuration"]={"architecture":[4,16,2],"hidden_activation":"relu",
                          "output_activation":"linear","optimizer":"Adam","learning_rate":.003,
                          "batch_size":BATCH_SIZE,"replay_capacity":2048,"warmup":BATCH_SIZE,
                          "target_copy_every_updates":TARGET_COPY_EVERY,
                          "epsilon_start":1.,"epsilon_end":EPSILON_MIN,"epsilon_decay_steps":4000,
                          "C_win_probability":C_WIN_PROB,"C_win_reward":C_WIN_REWARD,
                          "C_loss_reward":C_LOSS_REWARD}
results["executed_at"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved",str((OUT/"results.json").relative_to(ROOT)))
print("Figures:",[p.name for p in FIG.glob("*.png")])
print(f"Q uses discounted reward units; training targets and evaluations use gamma={GAMMA}.")
