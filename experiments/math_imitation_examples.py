"""Finite, reproducible examples for the illustrated imitation-learning lesson.

Run with .qa/torch-env/Scripts/python.exe experiments/math_imitation_examples.py.
All demonstrations, lanes, finite path features and image coordinates here are
constructed teaching data. Original GCL/RIG/Skew-Fit results remain source facts.
"""
from pathlib import Path
import hashlib, itertools, json, math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/imitation-learning"
FIG = ROOT / "assets/diagrams/imitation-learning"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
torch.manual_seed(721)
np.random.seed(721)
GROUPS, CHECKS = {}, []

def plain(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return x

def check(name, actual, expected=True, atol=1e-10, rtol=1e-9):
    a, b = np.asarray(plain(actual)), np.asarray(plain(expected))
    ok = a.shape == b.shape and bool(np.allclose(a, b, atol=atol, rtol=rtol))
    CHECKS.append(dict(name=name, passed=ok, actual=plain(actual), expected=plain(expected)))
    if not ok: raise AssertionError(name)

def add(name, **values):
    GROUPS[name] = plain(values)

def softmax(x):
    x = np.asarray(x, dtype=float)
    a = np.exp(x - x.max())
    return a / a.sum()

def fd(fn, x, step=1e-6):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    for i in range(len(x)):
        d = np.zeros_like(x); d[i] = step
        out[i] = (fn(x + d) - fn(x - d)) / (2 * step)
    return out

def entropy(p, base=math.e):
    p = np.asarray(p)
    return float(-(p[p > 0] * np.log(p[p > 0])).sum() / math.log(base))

def js(p, q):
    m = (p + q) / 2
    return float(.5 * np.sum(p * np.log(p / m)) + .5 * np.sum(q * np.log(q / m)))

# 1: A categorical BC loss and its actual logit gradient.
z = torch.tensor(np.log([.2, .5, .3]), requires_grad=True)
loss = -z.log_softmax(0)[0]
grad, = torch.autograd.grad(loss, z)
check("BC categorical gradient", grad, [-.8, .5, .3])
check("BC NLL", loss, math.log(5))
add("bc_cross_entropy", action_names=["left", "hold", "right"], probabilities=z.softmax(0),
    target_index=0, loss=loss, logit_gradient=grad, step_size=.5,
    updated_probabilities=softmax(plain(z) - .5 * np.array(plain(grad))))

# 2: Two valid modes and a deterministic squared-error average.
actions = torch.tensor([-1., 1.])
mu = torch.tensor(0., requires_grad=True)
mse = ((mu - actions) ** 2).mean()
mg, = torch.autograd.grad(mse, mu)
check("MSE midpoint", mse, 1.)
check("MSE stationary midpoint", mg, 0.)
check("Conditional action targets exact", ((actions - actions) ** 2).mean(), 0.)
add("multimodal_actions", expert_actions=actions, mse_minimizer=0, loss_at_minimizer=mse,
    gradient_at_minimizer=mg, valid_action_set=[-1, 1],
    conditional_targets={"intent_left":-1, "intent_right":1})

# 3: An absorbing off-route model, with a cost after each transition.
epsilon, horizon = .02, 20
bad_probs = 1 - (1 - epsilon) ** np.arange(1, horizon + 1)
first_error_cost = sum((1-epsilon)**(j-1)*epsilon*(horizon-j+1)
                       for j in range(1, horizon+1))
check("Absorbing cost two calculations", bad_probs.sum(), first_error_cost)
check("Absorbing union-bound sum", bad_probs.sum() <= epsilon*horizon*(horizon+1)/2)
check("First-error probability including no error",
      sum((1-epsilon)**(j-1)*epsilon for j in range(1,horizon+1))+(1-epsilon)**horizon, 1.)
add("compounding_errors", epsilon=epsilon, horizon=horizon,
    clean_step_classification_errors=horizon*epsilon, expected_offroute_steps=bad_probs.sum(),
    per_step_bad_probability=bad_probs, union_bound_sum=epsilon*horizon*(horizon+1)/2,
    worst_case_T2_epsilon=horizon*horizon*epsilon,
    approximation_condition="epsilon times horizon small", cost_timing="after transition")

# 4: A real discrete BC / dataset aggregation experiment.
# y in {-3,...,3}; actions -1,0,+1. An unseen row initially prefers hold.
ACTION_VALUES = np.array([-1, 0, 1])
T = 12
def expert(y): return -int(np.sign(y))
def rollout(policy, kicks):
    y, states, acts, ys, labels = 0, [], [], [0], []
    for t in range(T):
        states.append(y)
        a = expert(y) if policy is None else int(ACTION_VALUES[policy[y+3].argmax()])
        acts.append(a); labels.append(expert(y))
        y = int(np.clip(y+a+kicks.get(t,0), -3, 3))
        ys.append(y)
    return dict(states=states, actions=acts, post_states=ys[1:], all_states=ys,
                labels=labels, absolute_state_cost=sum(abs(v) for v in ys[1:]),
                expert_action_accuracy=np.mean(np.array(acts)==labels))

def fit_table(dataset, steps=300):
    x = torch.tensor([y+3 for y,a in dataset], dtype=torch.long)
    target = torch.tensor([a+1 for y,a in dataset], dtype=torch.long)
    initial = torch.zeros(7,3); initial[:,1] = .05
    logits = torch.nn.Parameter(initial)
    opt = torch.optim.Adam([logits], lr=.06)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(logits[x], target).backward()
        opt.step()
    with torch.no_grad():
        nll = float(F.cross_entropy(logits[x], target))
    return logits.detach().numpy(), nll

# Twenty unperturbed expert trajectories provide only the centre-state label.
initial_data = [(y,a) for _ in range(20)
                for y,a in zip(rollout(None, {})["states"], rollout(None, {})["actions"])]
train_kicks = [{2:u,7:v} for u,v in itertools.product([-1,1], repeat=2)]
rng = np.random.default_rng(721)
# Evaluation disturbances occur at different times; this list is fixed before training.
test_kicks = [{3:int(u),8:int(v)} for u,v in rng.choice([-1,1],size=(20,2))]
dataset = initial_data.copy()
history, policies = [], []
for round_id in range(3):
    policy, train_nll = fit_table(dataset)
    policies.append(policy.copy())
    tests = [rollout(policy,k) for k in test_kicks]
    history.append(dict(round=round_id, labelled_pairs=len(dataset), train_nll=train_nll,
                        state_counts={str(y):sum(s==y for s,a in dataset) for y in range(-3,4)},
                        greedy_actions=ACTION_VALUES[policy.argmax(axis=1)].tolist(),
                        test_mean_absolute_cost=np.mean([r["absolute_state_cost"] for r in tests]),
                        test_expert_action_accuracy=np.mean([r["expert_action_accuracy"] for r in tests])))
    if round_id < 2:
        for kicks in train_kicks:
            visited = rollout(policy,kicks)
            # Expert labels at learner-visited states. These are not learner action labels.
            dataset.extend(zip(visited["states"], visited["labels"]))
bc_trace = rollout(policies[0], {3:1,8:-1})
dagger_trace = rollout(policies[-1], {3:1,8:-1})
expert_trace = rollout(None, {3:1,8:-1})
expert_eval = [rollout(None,k) for k in test_kicks]
check("BC initial labels 20 x 12", history[0]["labelled_pairs"], 240)
check("Dataset aggregation 2 rounds x 4 episodes x 12", len(dataset), 336)
check("BC held-out expert-action accuracy lower",
      history[0]["test_expert_action_accuracy"] < history[-1]["test_expert_action_accuracy"])
check("DAgger recovers expert action on evaluation", history[-1]["test_expert_action_accuracy"], 1.)
check("DAgger state cost equals oracle under same perturbations",
      history[-1]["test_mean_absolute_cost"], np.mean([r["absolute_state_cost"] for r in expert_eval]))
check("BC correctly copies centre-state action", history[0]["greedy_actions"][3], 0)
check("DAgger explicitly restores at +1 and -1", [history[-1]["greedy_actions"][2],history[-1]["greedy_actions"][4]], [1,-1])
add("bc_and_dagger_training", environment="y'=clip(y+a+wind,-3,3)", horizon=T,
    optimiser="Adam lr=0.06, 300 updates, fresh same initialization per fit",
    action_order=ACTION_VALUES, initial_hold_logit=.05, initial_expert_episodes=20,
    training_disturbances=train_kicks, evaluation_disturbances=test_kicks, history=history,
    bc_trace=bc_trace, dagger_trace=dagger_trace, expert_trace=expert_trace,
    evaluation_oracle_cost=np.mean([r["absolute_state_cost"] for r in expert_eval]),
    extra_expert_label_queries=96, policy_probabilities_final=softmax(policies[-1][3]))

# 5: Linear trajectory rewards and the cone of consistent weights.
features = np.array([[1,1,-4], [1,0,-1], [0,1,-2], [1,1,-6]],dtype=float)
w1, w2 = np.array([6,4,1.]), np.array([1.5,5,.5])
scores1, scores2 = features @ w1, features @ w2
check("Expert best under w1", int(scores1.argmax()), 0)
check("Expert best under w2", int(scores2.argmax()), 0)
check("Expert margin constraints w1", (features[0]-features[1:]) @ w1, [1,4,2])
check("Expert margin constraints w2", (features[0]-features[1:]) @ w2, [3.5,.5,1])
novel = np.array([0,1,0.])
check("Unseen intact idle below expert under w1", novel @ w1 < scores1[0])
check("Unseen intact idle above expert under w2", novel @ w2 > scores2[0])
check("Positive reward scaling preserves argmax", int((3*scores1).argmax()), 0)
add("reward_ambiguity", feature_names=["placed","intact","negative_steps"],
    path_names=["gentle placement","fast broken plate","wrong slot intact","slow placement"],
    features=features, expert_index=0, w1=w1, w2=w2, scores_w1=scores1, scores_w2=scores2,
    unseen_idle_features=novel, unseen_idle_score_w1=novel@w1, unseen_idle_score_w2=novel@w2,
    zero_weights_scores=features@np.zeros(3),
    conditions=["w_intact >= 3*w_time","w_placed >= 2*w_time","w_time >= 0"])

# 6: Feature expectation matching with a unit-norm reward class.
difference = np.array([.8,.2])
worst_reward_weight = difference / np.linalg.norm(difference)
check("Unit-norm witness weight", np.linalg.norm(worst_reward_weight), 1.)
check("Dual L2 feature distance", worst_reward_weight @ difference, np.linalg.norm(difference))
add("feature_matching", expert_feature_mean=[1.,.5], learner_feature_mean=[.2,.3],
    difference=difference, unit_norm_witness=worst_reward_weight, maximal_reward_gap=np.linalg.norm(difference))

# 7: A finite deterministic path model; log probabilities normalized over full paths.
PHI = torch.tensor([[1.,0.],[0.,1.],[0.,0.]])
P_EXPERT = torch.tensor([.6,.3,.1])
initial_w = torch.zeros(2, requires_grad=True)
def maxent_nll(w):
    return -(P_EXPERT * (PHI @ w).log_softmax(0)).sum()
initial_loss = maxent_nll(initial_w)
initial_grad, = torch.autograd.grad(initial_loss, initial_w)
initial_hessian = torch.autograd.functional.hessian(maxent_nll, initial_w)
check("MaxEnt NLL initial feature gradient", initial_grad, [-4/15,1/30])
check("MaxEnt NLL Hessian covariance", initial_hessian, [[2/9,-1/9],[-1/9,2/9]])
def nll_np(w): return float(-np.dot(plain(P_EXPERT),np.log(softmax(plain(PHI) @ np.asarray(w)))))
check("MaxEnt finite difference", fd(nll_np,[0.,0.]), initial_grad, atol=2e-10)
add("maxent_gradient", expert_counts=[12,6,2], path_features=PHI, expert_feature_mean=P_EXPERT@PHI,
    initial_probabilities=[1/3]*3, initial_model_feature_mean=PHI.mean(0),
    initial_nll=initial_loss, initial_gradient=initial_grad, initial_hessian=initial_hessian)

# 8: Actual likelihood fitting, plus the analytic optimum.
w = torch.nn.Parameter(torch.zeros(2))
opt = torch.optim.Adam([w],lr=.05)
maxent_history=[]
for step in range(601):
    if step in [0,1,10,50,100,300,600]:
        maxent_history.append(dict(step=step, weights=plain(w),
            probabilities=plain((PHI@w).softmax(0)), nll=float(maxent_nll(w).detach())))
    if step<600:
        opt.zero_grad(); maxent_nll(w).backward();opt.step()
optimal_w=np.log([6.,3.])
check("MaxEnt learned weights", w, optimal_w, atol=1e-6)
check("MaxEnt learned probabilities", (PHI@w).softmax(0), P_EXPERT, atol=1e-7)
check("MaxEnt optimum NLL is empirical entropy", maxent_nll(w), entropy(plain(P_EXPERT)), atol=1e-10)
check("Common path-score offset leaves probabilities", softmax([2,1,0]),softmax([9,8,7]))
check("Positive reward scale changes soft preferences", not np.allclose(softmax([2,1,0]),softmax([4,2,0])))
add("maxent_training", updates=600, lr=.05, optimiser="Adam", history=maxent_history,
    analytic_weights=optimal_w, empirical_entropy=entropy(plain(P_EXPERT)),
    score_scaling_example={"base":softmax([2,1,0]),"times_two":softmax([4,2,0])})

# 9: The sample-based partition function used to explain guided cost learning.
cost=np.log([1.,2.,4.]); unnormalized=np.exp(-cost)
proposal=np.array([.5,.25,.25]); sampled_ids=np.array([0,0,1,2])
importance=unnormalized/proposal
z_exact=unnormalized.sum()
z_est=importance[sampled_ids].mean()
q_opt=unnormalized/z_exact
weight_var=np.sum(proposal*(importance-z_exact)**2)
check("Importance sample Z", z_est, z_exact)
check("Importance sample values", importance[sampled_ids], [2,2,2,1])
check("Importance variance", weight_var, .1875)
check("Optimal proposal constant weights", unnormalized/q_opt, [1.75]*3)
demo=np.array([.6,.3,.1])
cost_grad=demo-unnormalized/z_exact
def cost_nll(c): return float(demo@c+math.log(np.exp(-c).sum()))
check("Cost NLL feature sign", fd(cost_nll,cost), cost_grad, atol=2e-10)
add("guided_cost_partition", costs=cost, exp_negative_cost=unnormalized,
    proposal=proposal, sample_indices=sampled_ids, importance_weights=importance,
    exact_Z=z_exact, sample_Z=z_est, no_importance_mean=unnormalized[sampled_ids].mean(),
    optimal_proposal=q_opt, initial_weight_variance=weight_var,
    optimal_weight_variance=np.var(unnormalized/q_opt), nll_cost_gradient=cost_grad)

# 10: Classifier convention: D(s,a) is probability that a sample is expert.
pe=np.array([.6,.3,.1]); pp=np.array([.2,.3,.5])
d_star=pe/(pe+pp)
value=np.sum(pe*np.log(d_star)+pp*np.log1p(-d_star))
disc_initial_gradient=.5*(pe+pp)-pe
check("Discriminator closed form", d_star, [.75,.5,1/6])
check("Discriminator NLL logit gradient at zero", disc_initial_gradient, [-.2,0,.2])
check("GAN value / normalized JS identity", value, -math.log(4)+2*js(pe,pp))
check("Optimal D stationarity", (pe+pp)*d_star-pe, [0,0,0])
add("gail_discriminator", expert_occupancy=pe, learner_occupancy=pp,
    label_convention="expert=1, learner=0", optimal_D=d_star,
    summed_class_expectation_NLL=-value, js_half_weighted=js(pe,pp),
    minimax_value=value, initial_logit_gradient=disc_initial_gradient,
    after_one_unit_gradient_step_D=1/(1+np.exp(disc_initial_gradient)))

# 11: Actor update with discriminator held fixed; envelope theorem checked numerically.
reward=-np.log1p(-d_star)
mean_reward=pp@reward
expected_loss_grad=-pp*(reward-mean_reward)
theta=torch.tensor(np.log(pp),requires_grad=True)
r=torch.tensor(reward)
actor_loss=-(theta.softmax(0)*r).sum()
autograd_grad,=torch.autograd.grad(actor_loss,theta)
def optimum_game(theta_np):
    p=softmax(theta_np);d=pe/(pe+p)
    return float(np.sum(pe*np.log(d)+p*np.log1p(-d)))
check("Actor fixed reward gradient", autograd_grad, expected_loss_grad)
check("Actor finite diff equals optimal game envelope", fd(optimum_game,np.log(pp)), expected_loss_grad,atol=3e-10)
check("Actor reward favouring missing action", int(reward.argmax()), 0)
add("gail_actor_gradient", rewards=reward, mean_reward=mean_reward, loss=actor_loss,
    gradient=autograd_grad, envelope_fd=fd(optimum_game,np.log(pp)),
    lr=.5, updated_policy=softmax(np.log(pp)-.5*expected_loss_grad),
    fixed_D=True, entropy_coefficient=0)

# 12: Actually optimize the finite adversarial policy; each D step has an exact solution.
theta=torch.nn.Parameter(torch.log(torch.tensor(pp)))
opt=torch.optim.Adam([theta],lr=.03)
gail_history=[]
for step in range(801):
    p=theta.softmax(0)
    d=(torch.tensor(pe)/(torch.tensor(pe)+p.detach()))
    if step in [0,1,10,50,100,200,400,800]:
        gail_history.append(dict(step=step, probabilities=plain(p), discriminator=plain(d),
                                 js=js(pe,np.array(plain(p)))))
    if step<800:
        opt.zero_grad()
        (p*torch.log1p(-d)).sum().backward()
        opt.step()
check("Finite adversarial policy matches expert", theta.softmax(0), pe,atol=1e-7)
check("Final discriminator is half", d, [.5]*3,atol=1e-7)
check("Adversarial JS decreases", gail_history[-1]["js"] < gail_history[0]["js"])
add("gail_training", setting="one continuing state, three actions, exact expectations",
    policy_optimiser="Adam lr=.03, 800 updates", discriminator_update="closed-form optimum each round",
    entropy_coefficient=0, history=gail_history)

# 13: State-only and state-action discriminators see different marginals.
check("State marginal agrees", np.sum(pe),np.sum(pp))
check("State-action total variation", .5*np.abs(pe-pp).sum(), .4)
add("state_only_discriminator", state_probability_expert=1,state_probability_learner=1,
    state_only_D=.5, state_action_total_variation=.5*np.abs(pe-pp).sum(),
    expert_action_probabilities=pe, learner_action_probabilities=pp)

# 14: A goal is part of the policy's input.
same_state=[0,0]
goals=np.array([[1,0],[0,1]])
desired_actions=goals-np.array(same_state)
check("Two different goals demand different actions", not np.array_equal(desired_actions[0],desired_actions[1]))
add("goal_conditioning", state=same_state, goals=goals, desired_actions=desired_actions,
    goal_omitted_best_deterministic_accuracy=.5)

# 15: Pixel distance vs a deliberately supplied coordinate encoder.
coords=np.array([[0,0],[1,0],[2,2]])
images=np.zeros((3,3,3))
for i,(x,y) in enumerate(coords):images[i,y,x]=1
pixel_distance=[float(np.linalg.norm(images[0]-im)) for im in images[1:]]
latent_distance=[float(np.linalg.norm(coords[0]-p)) for p in coords[1:]]
check("Pixel shifts both sqrt2", pixel_distance,[math.sqrt(2)]*2)
check("Coordinate distances encode displacement",latent_distance,[1,math.sqrt(8)])
add("image_distance", coordinate_encoder="known bright-dot (x,y), hand-defined for this example",
    coordinates=coords, images=images, pixel_L2_from_origin=pixel_distance,
    coordinate_L2_from_origin=latent_distance)

# 16: Reuse a physical transition, change the goal, recompute reward and bootstrap value.
state=np.array([0.,0.]); action=np.array([1.,0.]); next_state=state+action
old_goal=np.array([0.,1.]); achieved_goal=next_state.copy(); imagined_goal=np.array([.5,.5])
goals3=[old_goal,achieved_goal,imagined_goal]
rewards=np.array([-np.linalg.norm(next_state-g) for g in goals3])
gamma=.9; next_goal_values=np.array([-.5,0.,-.25])
targets=rewards+gamma*next_goal_values
check("Relabel rewards",rewards,[-math.sqrt(2),0.,-math.sqrt(.5)])
check("Relabel targets",targets,[-math.sqrt(2)-.45,0.,-math.sqrt(.5)-.225])
add("goal_relabeling", state=state,action=action,next_state=next_state,
    goal_names=["original","achieved","imagined"],goals=goals3,rewards=rewards,gamma=gamma,
    next_values_for_each_goal=next_goal_values,td_targets=targets,
    continuing_transition=True, dynamics_depend_on_goal=False)

# 17: A fitted latent prior and the RIG sampling mixture.
latent_data=np.array([[-1.,0.],[1.,0.],[-1.,2.],[1.,2.]])
latent_mean=latent_data.mean(0); latent_var=latent_data.var(0)
check("Fitted diagonal Gaussian mean",latent_mean,[0,1])
check("Fitted diagonal Gaussian variance",latent_var,[1,1])
add("fitted_latent_prior", encodings=latent_data,mean=latent_mean,variance=latent_var,
    RIG_prior_fraction=.5,RIG_future_goal_fraction=.5,
    encoder="VAE in the paper; this finite example supplies coordinates")

# 18: Importance resampling weights apply to replay entries, not unique states.
freq=np.array([.7,.2,.08,.02]);counts=np.array([70,20,8,2])
def skew(freq,alpha):
    weights=freq**alpha
    resampled=freq*weights
    return weights,resampled/resampled.sum()
weights_half,p_half=skew(freq,-.5)
weights_one,p_one=skew(freq,-1.)
entry_weight_totals=counts*weights_one
check("Skew -1 state totals equal",entry_weight_totals,[100]*4)
check("Skew -1 uniform distribution",p_one,[.25]*4)
check("Skew -.5 proportional sqrt",p_half,np.sqrt(freq)/np.sqrt(freq).sum())
check("Skew entropy increases",entropy(p_half,2)>entropy(freq,2))
check("Alpha zero leaves distribution",skew(freq,0)[1],freq)
skew_history=[freq.tolist()]
for _ in range(8):skew_history.append(skew(np.array(skew_history[-1]),-.5)[1].tolist())
check("Ideal repeated skew approaches uniform",max(abs(np.array(skew_history[-1])-.25))<.003)
add("skew_fit",counts=counts,empirical_state_probabilities=freq,
    alpha_minus_half_entry_weights=weights_half,alpha_minus_half_state_distribution=p_half,
    alpha_minus_one_entry_weights=weights_one,alpha_minus_one_entry_weight_totals=entry_weight_totals,
    alpha_minus_one_state_distribution=p_one,entropy_bits=[entropy(p,2) for p in [freq,p_half,p_one]],
    ideal_repeated_half_skew=skew_history,condition="estimated goal density equals visitation density, all four states positive")

# 19: Mutual information measures a reliable relation; distance gives goal identity.
def joint_stats(j):
    j=np.asarray(j);g=j.sum(1);s=j.sum(0)
    mask=j>0
    mi=float(np.sum(j[mask]*np.log2((j/(g[:,None]*np.where(s>0,s,1)[None,:]))[mask])))
    return dict(goal_entropy_bits=entropy(g,2),state_entropy_bits=entropy(s,2),
                mutual_information_bits=mi,goal_hit_probability=float(np.trace(j)))
joint_cases={
 "reaches_command":np.diag([.5,.5]),
 "ignores_goal_stays_zero":np.array([[.5,0],[.5,0]]),
 "independent_random_state":np.full((2,2),.25),
 "swaps_the_two_goals":np.array([[0,.5],[.5,0]])}
mi_results={k:joint_stats(j) for k,j in joint_cases.items()}
check("Identity MI",mi_results["reaches_command"]["mutual_information_bits"],1)
check("Random terminal MI",mi_results["independent_random_state"]["mutual_information_bits"],0)
check("Constant terminal MI",mi_results["ignores_goal_stays_zero"]["mutual_information_bits"],0)
check("Inverted goal relation MI",mi_results["swaps_the_two_goals"]["mutual_information_bits"],1)
check("Inverted goals hit zero",mi_results["swaps_the_two_goals"]["goal_hit_probability"],0)
add("mutual_information_and_goal_identity",joint_axis_order=["goal","terminal_state"],
    joint_distributions=joint_cases,statistics=mi_results)

# 20: Add an explicit speed preference to two already successful, intact trajectories.
base_reward=np.array([10.,10.]);lengths=np.array([4.,2.]);speed_weight=.1
new_reward=base_reward-speed_weight*lengths
check("Explicit speed preference",new_reward,[9.6,9.8])
add("new_objective",trajectories=["demonstrated_success","faster_success"],base_reward=base_reward,
    steps=lengths,speed_weight=speed_weight,new_reward=new_reward,
    task_conditions={"placed":True,"intact":True})

# Figures use exact results from this run.
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.facecolor":"#faf9f5","axes.facecolor":"#faf9f5"})
colours=["#1b6f87","#c4783f","#6c5b91"]
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
hs=np.arange(1,51)
absorbing=np.array([np.sum(1-(1-epsilon)**np.arange(1,h+1)) for h in hs])
axes[0].plot(hs,absorbing,label="Expected off-route steps",color=colours[0],lw=2.5)
axes[0].plot(hs,hs*epsilon,label="T x clean-state error",color=colours[1],lw=2)
axes[0].plot(hs,epsilon*hs*(hs+1)/2,label="Union-bound sum",color=colours[2],ls="--")
axes[0].set(xlabel="Horizon T",ylabel="Expected count",title="An error changes later inputs")
axes[0].legend(fontsize=9)
axes[1].step(range(T+1),bc_trace["all_states"],where="post",label="BC",color=colours[1],lw=2)
axes[1].step(range(T+1),dagger_trace["all_states"],where="post",label="Aggregated labels",color=colours[0],lw=2.5)
for t in [4,9]:axes[1].axvline(t,color="#aaa",ls=":",lw=1)
axes[1].set(xlabel="State index (after each action + wind)",ylabel="Lane offset y",title="Same two disturbances",yticks=[-1,0,1,2],ylim=(-1.2,2.2))
axes[1].legend(fontsize=9)
fig.tight_layout()
for ext in ["svg","png"]:fig.savefig(FIG/f"covariate-shift-and-recovery.{ext}",dpi=150)
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for axis,history,title in [(axes[0],maxent_history,"MaxEnt: complete-path probabilities"),
                          (axes[1],gail_history,"Adversarial: state-action probabilities")]:
    for i in range(3):
        axis.plot([h["step"] for h in history],[h["probabilities"][i] for h in history],
                  color=colours[i],marker="o",markersize=3,label=f"Choice {i+1}")
        axis.axhline(pe[i],color=colours[i],ls=":",alpha=.7)
    axis.set(xlabel="Optimizer updates",ylabel="Probability",ylim=(0,.7),title=title)
    axis.legend(fontsize=9)
fig.suptitle("Dotted lines: the demonstration distribution (0.6, 0.3, 0.1)",fontsize=12)
fig.tight_layout(rect=(0,0,1,.94))
for ext in ["svg","png"]:fig.savefig(FIG/f"learning-distributions.{ext}",dpi=150)
plt.close(fig)

fig=plt.figure(figsize=(12,4.8));gs=fig.add_gridspec(2,6)
for i in range(3):
    ax=fig.add_subplot(gs[:,i])
    ax.imshow(images[i],vmin=0,vmax=1,cmap="Blues",interpolation="nearest")
    ax.set_xticks([0,1,2]);ax.set_yticks([0,1,2])
    ax.set_title(f"Dot at ({coords[i,0]}, {coords[i,1]})",fontsize=10)
    ax.set_xlabel("x");ax.set_ylabel("y")
ax=fig.add_subplot(gs[:,3:])
xx=np.arange(4);barw=.24
for offset,p,label,colour in [(-barw,freq,"Replay frequency",colours[0]),(0,p_half,"alpha=-0.5",colours[1]),(barw,p_one,"alpha=-1",colours[2])]:
    ax.bar(xx+offset,p,width=barw,label=label,color=colour)
ax.set(xticks=xx,xticklabels=["A","B","C","D"],ylabel="Resampled state probability",
       title="Replay entries retain their multiplicity",ylim=(0,.8))
ax.legend(fontsize=9)
fig.tight_layout(w_pad=2)
for ext in ["svg","png"]:fig.savefig(FIG/f"image-goals-and-skewed-replay.{ext}",dpi=150)
plt.close(fig)

payload=dict(lesson_id="imitation-learning",source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             runtime={"torch":torch.__version__,"numpy":np.__version__,"dtype":"float64","cpu_threads":2,"seed":721},
             groups=GROUPS,checks=CHECKS,
             passed=all(c["passed"] for c in CHECKS),
             figures=[p.relative_to(ROOT).as_posix() for p in sorted(FIG.glob("*"))])
(OUT/"results.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"groups":len(GROUPS),"checks":len(CHECKS),"passed":payload["passed"],
                  "results":str((OUT/"results.json").relative_to(ROOT)),
                  "bc_dagger":GROUPS["bc_and_dagger_training"]["history"],
                  "figures":payload["figures"]},ensure_ascii=False),flush=True)
