"""Q-learning Advanced numerical examples. Run from the project root."""

from pathlib import Path
import itertools, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/20261114-qlearning-tips"
FIG = ROOT / "assets/figures/20261114-qlearning-tips"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
results = {}
np.set_printoptions(precision=7, suppress=True)

def plain(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    raise TypeError(type(v).__name__)

def show(name, value):
    results[name] = value
    print(name)
    print(json.dumps(value, ensure_ascii=False, indent=2, default=plain))

def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

print("NumPy", np.__version__, "| Matplotlib", matplotlib.__version__)


online = np.array([3., 8., 5.])
target = np.array([4., 6., 7.])
r, gamma, q, eta = 1., .9, 2., .1
selected = int(online.argmax())
dqn_y = r + gamma * target.max()
double_y = r + gamma * target[selected]
show("double_target", {
    "online": online, "target": target, "online_action": selected + 1,
    "DQN": dqn_y, "Double_DQN": double_y, "terminal": r,
    "q_before": q, "step_size": eta,
    "q_after_DQN": q - eta * (q - dqn_y),
    "q_after_Double": q - eta * (q - double_y),
    "same_network_target": r + gamma * online.max()
})


errors = np.array(list(itertools.product([-1., 1.], repeat=4)))
a_values = 2 + errors
max_values = a_values.max(axis=1)
selected = a_values.argmax(axis=1)
independent_evaluations = np.array([
    (2 + b)[selected[i]] for i in range(16) for b in errors
])
rho = np.linspace(0, 1, 11)
blend_means = []
for share in rho:
    vals = [2 + (share * a + (1-share) * b)[selected[i]]
            for i, a in enumerate(errors) for b in errors]
    blend_means.append(float(np.mean(vals)))
show("max_bias", {
    "true_value": 2, "estimator_vectors": 16, "pairs": 256,
    "single_max_mean": max_values.mean(),
    "independent_double_mean": independent_evaluations.mean(),
    "probability_all_errors_negative": 1/16,
    "shared_error_fraction": rho, "blended_evaluation_mean": blend_means
})


table_q = np.array([[3.,3.,3.,1.],[1.,-1.,6.,1.],[2.,-2.,3.,1.]])
table_v = table_q.mean(axis=0)
table_a = table_q - table_v
raw = np.array([7.,3.,2.])
centered = raw - raw.mean()
centered_q = 1 + centered
policy = np.array([.8,.1,.1])
v0, a0 = 0., np.array([3.,-1.,-2.])
q0 = v0 + a0 - a0.mean()
observed = np.array([0,1])
y = np.array([4.,0.])
err = q0[observed]-y
gq = np.zeros(3); gq[observed] = err
gv = gq.sum()
ga = gq-gq.mean()
v1, a1 = v0-.3*gv, a0-.3*ga
q1 = v1+a1-a1.mean()
show("dueling", {
    "Q_action_rows":table_q, "V_state_columns":table_v, "centered_A":table_a,
    "raw_advantage":raw, "raw_mean":raw.mean(), "normalized_A":centered,
    "V":1, "Q":centered_q, "uniform_action_mean":centered_q.mean(),
    "policy":policy, "policy_weighted_value":policy@centered_q,
    "q_before":q0, "targets_observed":y, "gradient_V":gv,
    "gradient_raw_A":ga, "V_after":v1, "raw_A_after":a1,
    "q_after":q1, "loss_before":.5*(err@err),
    "loss_after":.5*np.square(q1[observed]-y).sum(),
    "raw_constant_shift_max_difference":np.max(np.abs(1+(raw+9)-(raw+9).mean()-centered_q))
})


priority = np.array([1.,2.,4.,8.])
alpha = 1.
prob = priority**alpha / np.sum(priority**alpha)
gradient = np.array([-1.,2.,-4.,8.])
weights = 1/(len(priority)*prob)
normalized_weights = weights/weights.max()
show("prioritized_replay", {
    "priority":priority, "probabilities":prob, "sample_gradients":gradient,
    "raw_IS_weights_beta1":weights, "normalized_weights":normalized_weights,
    "uniform_gradient":gradient.mean(),
    "prioritized_unweighted_gradient":prob@gradient,
    "raw_IS_expected_gradient":prob@(weights*gradient),
    "normalized_IS_expected_gradient":prob@(normalized_weights*gradient),
    "alpha0_probabilities":np.ones(4)/4
})


rewards = np.array([1.,-2.,4.])
gamma, tail = .9, 5.
discounted = np.power(gamma,np.arange(3))*rewards
partial = discounted.sum()
terminated = False
bootstrap_discount = 0. if terminated else gamma**len(rewards)
ns = np.arange(1,11)
reward_variances = np.array([np.sum(gamma**(2*np.arange(n))) for n in ns])
show("multi_step", {
    "rewards":rewards, "discounted_rewards":discounted,
    "partial_return":partial, "bootstrap":bootstrap_discount*tail,
    "three_step_target":partial+bootstrap_discount*tail,
    "terminal_target":partial, "truncated_with_bootstrap":partial+gamma**3*tail,
    "n":ns, "tail_error_when_estimate_error3":3*gamma**ns,
    "independent_unit_reward_noise_variance":reward_variances,
    "two_step_greedy_intermediate_reward":gamma*1,
    "two_step_behavior_intermediate_reward":gamma*(-1)
})


rng = np.random.default_rng(2018)
episodes, length = 4096, 6
independent_actions = rng.integers(0,2,size=(episodes,length))
episode_preference = rng.integers(0,2,size=episodes)
independent_success = np.all(independent_actions==1,axis=1)
coherent_success = episode_preference==1
show("episode_exploration", {
    "episodes":episodes,"required_right_actions":length,
    "independent_exact_probability":.5**length,
    "episode_fixed_exact_probability":.5,
    "independent_actual_successes":independent_success.sum(),
    "episode_fixed_actual_successes":coherent_success.sum(),
    "independent_first8":independent_actions[:8],
    "fixed_first8":np.repeat(episode_preference[:8,None],length,axis=1)
})


x = np.array([1.,2.])
mu = np.array([.5,-.25])
sigma = np.array([.1,.2])
epsilon = np.array([-1.,.5])
w = mu+sigma*epsilon
prediction = x@w
error = prediction-1
gmu = error*x
gsigma = gmu*epsilon
new_mu, new_sigma = mu-.1*gmu, sigma-.1*gsigma
new_prediction = x@(new_mu+new_sigma*epsilon)
show("noisy_gradient", {
    "x":x,"mu":mu,"sigma":sigma,"epsilon":epsilon,"sampled_weights":w,
    "prediction":prediction,"target":1,"gradient_mu":gmu,"gradient_sigma":gsigma,
    "new_mu":new_mu,"new_sigma":new_sigma,"new_prediction_same_noise":new_prediction,
    "loss_before":.5*error**2,"loss_after_same_noise":.5*(new_prediction-1)**2,
    "linear4to3_parameters_with_bias":4*3+3,
    "noisy4to3_learned_parameters":2*(4*3+3),
    "independent_gaussian_draws":4*3+3,"factorized_gaussian_draws":4+3
})


atoms = np.array([-10.,-5.,0.,5.,10.])
action_distributions = np.array([[0.,.5,0.,.5,0.],[0.,0.,1.,0.,0.],[0.,0.,0.,.8,.2]])
means = action_distributions@atoms
variances = np.sum(action_distributions*np.square(atoms-means[:,None]),axis=1)
logit_demo = np.arange(15,dtype=float).reshape(3,5)/5
p_demo = softmax(logit_demo)
show("return_distributions", {
    "atoms":atoms,"A_B_C_probabilities":action_distributions,
    "means":means,"variances":variances,"greedy_mean_action":int(means.argmax())+1,
    "output_shape":[3,5],"per_action_softmax_sums":p_demo.sum(axis=1)
})


def project_distribution(p, reward, discount, support):
    shifted = reward+discount*support
    clipped = np.clip(shifted,support[0],support[-1])
    step = support[1]-support[0]
    positions = (clipped-support[0])/step
    m = np.zeros_like(p)
    for mass,b in zip(p,positions):
        lo,hi = int(np.floor(b)),int(np.ceil(b))
        if lo==hi:
            m[lo] += mass
        else:
            m[lo] += mass*(hi-b)
            m[hi] += mass*(b-lo)
    return m,shifted,clipped

next_p = np.array([.1,.2,.4,.2,.1])
projected = {}
for reward in [2.,8.,-8.]:
    m,shifted,clipped = project_distribution(next_p,reward,.8,atoms)
    projected[str(int(reward))] = {
        "shifted_atoms":shifted,"clipped_atoms":clipped,"probabilities":m,
        "mass":m.sum(),"mean_before_clipping":next_p@shifted,
        "mean_after_projection":m@atoms
    }
terminal_m,_,_ = project_distribution(next_p,2.,0.,atoms)
show("categorical_projection", {
    "support":atoms,"next_probabilities":next_p,"examples":projected,
    "terminal_reward2_projection":terminal_m,
    "terminal_projected_mean":terminal_m@atoms
})


target_m = projected["2"]["probabilities"].copy()
logits = np.zeros(5)
ce_history = []
prob_history = []
for step in range(201):
    p = softmax(logits)
    ce_history.append(float(-target_m@np.log(p)))
    prob_history.append(p.copy())
    if step<200:
        logits -= p-target_m
entropy = float(-np.sum(np.where(target_m>0, target_m*np.log(np.maximum(target_m,1e-300)), 0)))
show("categorical_training", {
    "target":target_m,"steps":200,"learning_rate":1,
    "p_initial":prob_history[0],"first_logit_gradient":prob_history[0]-target_m,
    "p_after_one_step":prob_history[1],"p_after_200":prob_history[-1],
    "loss_initial":ce_history[0],"loss_after_one":ce_history[1],
    "loss_after_200":ce_history[-1],"target_entropy":entropy,
    "final_KL":ce_history[-1]-entropy,
    "final_mean":prob_history[-1]@atoms,
    "loss_history":ce_history
})


rng = np.random.default_rng(2118)
parameters = {
    "mu_v":rng.normal(0,.15,(2,5)), "sigma_v":np.full((2,5),.05),
    "mu_a":rng.normal(0,.15,(2,15)), "sigma_a":np.full((2,15),.05)
}
target_parameters = {key:v.copy() for key,v in parameters.items()}
target_parameters["mu_v"] += rng.normal(0,.1,(2,5))
target_parameters["mu_a"] += rng.normal(0,.1,(2,15))

def factorized_noise(q):
    f = lambda z: np.sign(z)*np.sqrt(np.abs(z))
    return np.outer(f(rng.normal(size=2)),f(rng.normal(size=q)))

noise_current = (factorized_noise(5),factorized_noise(15))
noise_select = (factorized_noise(5),factorized_noise(15))
noise_target = (factorized_noise(5),factorized_noise(15))

def network(x,params,noise):
    wv = params["mu_v"]+params["sigma_v"]*noise[0]
    wa = params["mu_a"]+params["sigma_a"]*noise[1]
    value = x@wv
    advantage = (x@wa).reshape(-1,3,5)
    logits = value[:,None,:]+advantage-advantage.mean(axis=1,keepdims=True)
    return softmax(logits)

current_x = np.array([[1.,0.],[1.,1.]])
next_x = np.array([[1.,.5],[1.,-.5]])
observed_actions = np.array([0,2])
n_rewards = [np.array([1.,-2.,4.]),np.array([-1.,2.])]
returns = np.array([np.sum(.9**np.arange(len(rs))*rs) for rs in n_rewards])
discounts = np.array([.9**3,0.])
next_online_p = network(next_x,parameters,noise_select)
next_target_p = network(next_x,target_parameters,noise_target)
chosen_actions = (next_online_p@atoms).argmax(axis=1)
targets = np.stack([
    project_distribution(next_target_p[i,a],returns[i],discounts[i],atoms)[0]
    for i,a in enumerate(chosen_actions)
])
sampled_buffer_indices = np.array([1,3])
is_weights = normalized_weights[sampled_buffer_indices]
show("rainbow_target", {
    "current_features":current_x,"next_features":next_x,
    "observed_actions_1based":observed_actions+1,
    "nstep_returns":returns,"bootstrap_discounts":discounts,
    "online_next_expected_values":next_online_p@atoms,
    "target_next_expected_values":next_target_p@atoms,
    "Double_selected_actions_1based":chosen_actions+1,
    "projected_targets":targets,"projected_means":targets@atoms,
    "sampled_buffer_indices_1based":sampled_buffer_indices+1,
    "IS_weights":is_weights,"learned_parameter_count":sum(v.size for v in parameters.values())
})


current_p = network(current_x,parameters,noise_current)
chosen_p = current_p[np.arange(2),observed_actions]
ce_per_sample = -np.sum(targets*np.log(chosen_p),axis=1)
entropy_per_sample = -np.sum(np.where(targets>0,targets*np.log(np.maximum(targets,1e-300)),0),axis=1)
kl_before = ce_per_sample-entropy_per_sample
loss_before = float(np.mean(is_weights*ce_per_sample))

grad_logits = np.zeros((2,3,5))
grad_logits[np.arange(2),observed_actions] = (chosen_p-targets)*is_weights[:,None]/2
grad_value = grad_logits.sum(axis=1)
grad_advantage = grad_logits-grad_logits.mean(axis=1,keepdims=True)
grad_wv = current_x.T@grad_value
grad_wa = current_x.T@grad_advantage.reshape(2,15)
grads = {
    "mu_v":grad_wv,"sigma_v":grad_wv*noise_current[0],
    "mu_a":grad_wa,"sigma_a":grad_wa*noise_current[1]
}
step_size = .5
new_parameters = {key:v-step_size*grads[key] for key,v in parameters.items()}
new_p = network(current_x,new_parameters,noise_current)[np.arange(2),observed_actions]
new_ce = -np.sum(targets*np.log(new_p),axis=1)
loss_after = float(np.mean(is_weights*new_ce))
show("rainbow_update", {
    "probabilities_before":chosen_p,"probabilities_after":new_p,
    "CE_per_sample_before":ce_per_sample,"KL_priority_before":kl_before,
    "KL_priority_after":new_ce-entropy_per_sample,
    "weighted_mean_loss_before":loss_before,
    "weighted_mean_loss_after":loss_after,"learning_rate":step_size,
    "gradient_norms":{key:float(np.linalg.norm(v)) for key,v in grads.items()},
    "each_action_probability_sums":current_p.sum(axis=-1)
})


plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12})
colors = ["#426b9a","#d9753e","#3b8d7d"]
fig,axes = plt.subplots(1,2,figsize=(10,5),dpi=140)
vals = [2,results["max_bias"]["single_max_mean"],results["max_bias"]["independent_double_mean"]]
axes[0].bar(["True","Same estimator","Independent\nevaluator"],vals,color=colors)
axes[0].axhline(2,color="#555555",ls="--",lw=1)
for i,v in enumerate(vals): axes[0].text(i,v+.04,f"{v:.3f}",ha="center")
axes[0].set_ylim(0,3.25);axes[0].set_ylabel("Expected selected estimate")
axes[1].plot(rho,blend_means,"o-",color=colors[0])
axes[1].axhline(2,color="#555555",ls="--",lw=1)
axes[1].set(xlabel="Shared error fraction (rho)",ylabel="Expected evaluation",ylim=(1.9,3))
fig.suptitle("Selecting the largest noisy estimate")
fig.tight_layout();fig.savefig(FIG/"01-selection-bias.png");plt.close(fig)

fig,ax = plt.subplots(figsize=(10,5),dpi=140)
xx=np.arange(3);ww=.24
du=results["dueling"]
for j,(label,v) in enumerate([("Before",du["q_before"]),("V + 1 only",du["q_before"]+1),("One joint SGD step",du["q_after"])]):
    ax.bar(xx+(j-1)*ww,v,width=ww,label=label,color=colors[j])
ax.axhline(0,color="#555555",lw=1)
ax.set_xticks(xx,["Action 1","Action 2","Action 3 (unobserved)"])
ax.set_ylabel("Q value");ax.legend(loc="upper right")
ax.set_title("The shared value stream moves every action")
fig.tight_layout();fig.savefig(FIG/"02-dueling-update.png");plt.close(fig)

fig,axes = plt.subplots(1,2,figsize=(10,5),dpi=140)
per=results["prioritized_replay"]
axes[0].bar(["1","2","3","4"],per["probabilities"],color=colors[0])
axes[0].axhline(.25,color="#555555",ls="--",label="Uniform")
axes[0].set(xlabel="Replay item",ylabel="Sampling probability");axes[0].legend()
expected=[per["uniform_gradient"],per["prioritized_unweighted_gradient"],per["raw_IS_expected_gradient"]]
axes[1].bar(["Uniform","Priority","Priority + IS"],expected,color=colors)
for i,v in enumerate(expected): axes[1].text(i,v+.04,f"{v:.2f}",ha="center")
axes[1].set(ylabel="Expected gradient",ylim=(0,3.8))
fig.suptitle("Sampling more often and weighting the update")
fig.tight_layout();fig.savefig(FIG/"03-prioritized-replay.png");plt.close(fig)
print("Saved figures 01-03")


fig,ax=plt.subplots(figsize=(10,5),dpi=140)
ex=results["episode_exploration"]
actual=np.array([ex["independent_actual_successes"],ex["episode_fixed_actual_successes"]])/episodes
exact=[ex["independent_exact_probability"],ex["episode_fixed_exact_probability"]]
xx=np.arange(2)
ax.bar(xx-.18,exact,.36,label="Exact probability",color=colors[0])
ax.bar(xx+.18,actual,.36,label="4096 sampled episodes",color=colors[1])
ax.set_xticks(xx,["Independent action noise","Episode-fixed preference"])
ax.set(ylabel="Probability of six right actions",ylim=(0,.6),title="Consistent exploration can reach further")
ax.legend()
fig.tight_layout();fig.savefig(FIG/"04-episode-exploration.png");plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(12,4.6),dpi=140,sharey=True)
for ax,p,title in zip(axes,[next_p,projected["2"]["probabilities"],projected["8"]["probabilities"]],
                     ["Next-state distribution","r = 2, gamma = 0.8","r = 8, gamma = 0.8 (clipped)"]):
    ax.bar(atoms,p,width=3.4,color=colors[0])
    ax.set_xticks(atoms);ax.set(title=title,xlabel="Fixed return atoms",ylim=(0,.62))
    for z,mass in zip(atoms,p): ax.text(z,mass+.02,f"{mass:.2f}",ha="center",fontsize=10)
axes[0].set_ylabel("Probability")
fig.suptitle("C51 projection preserves mass")
fig.tight_layout();fig.savefig(FIG/"05-categorical-projection.png");plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(10,5),dpi=140)
xx=np.arange(5);ww=.25
for j,(label,p) in enumerate([("Initial",prob_history[0]),("Target",target_m),("After 200",prob_history[-1])]):
    axes[0].bar(xx+(j-1)*ww,p,ww,label=label,color=colors[j])
axes[0].set_xticks(xx,[str(int(z)) for z in atoms]);axes[0].set(xlabel="Return atom",ylabel="Probability");axes[0].legend()
axes[1].plot(ce_history,color=colors[0],label="Cross entropy")
axes[1].axhline(entropy,color=colors[1],ls="--",label="Target entropy")
axes[1].set(xlabel="Gradient updates",ylabel="Loss");axes[1].legend()
fig.suptitle("Learning the projected distribution")
fig.tight_layout();fig.savefig(FIG/"06-categorical-training.png");plt.close(fig)

out_path=OUT/"results.json"
out_path.write_text(json.dumps(results,ensure_ascii=False,indent=2,default=plain),encoding="utf-8")
print("Saved",out_path.relative_to(ROOT).as_posix())
print("All six figures:",[p.name for p in sorted(FIG.glob("*.png"))])
