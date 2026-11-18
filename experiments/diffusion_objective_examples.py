"""Small, exact examples for diffusion likelihood, posterior and sampling lessons.

Run: python experiments/diffusion_objective_examples.py
Dependencies: numpy, matplotlib. No pretrained model or network access.
"""
from pathlib import Path
from itertools import product
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/diffusion-objective"
FIG = ROOT / "assets/experiments/diffusion-objective"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
checks = []

def close(name, actual, expected, atol=1e-10):
    a, b = np.asarray(actual), np.asarray(expected)
    assert np.allclose(a, b, atol=atol, rtol=1e-10), (name, a, b)
    checks.append({"name": name, "max_abs_error": float(np.max(np.abs(a-b)))})

def kl(q, p):
    q, p = np.asarray(q, float), np.asarray(p, float)
    keep = q > 0
    return float(np.sum(q[keep] * np.log(q[keep] / p[keep])))

def normal_pdf(x, mean, variance):
    return np.exp(-0.5 * (np.asarray(x)-mean)**2 / variance) / math.sqrt(2*math.pi*variance)

def gaussian_kl(mq, vq, mp, vp):
    return 0.5 * (math.log(vp/vq) + (vq+(mq-mp)**2)/vp - 1)

# 1. Four observations, three of category A and one of B.
data_p = np.array([0.75, 0.25])
entropy = -float(data_p @ np.log(data_p))
mle = []
for a in [0.5, 0.75, 0.9]:
    model = np.array([a, 1-a])
    average_nll = -float(data_p @ np.log(model))
    row = {"p_A": a, "likelihood": a**3*(1-a),
           "average_nll": average_nll, "data_entropy": entropy,
           "kl_data_model": kl(data_p, model)}
    close("cross_entropy_equals_entropy_plus_KL_"+str(a),
          average_nll, entropy+row["kl_data_model"])
    mle.append(row)

# 2. Two possible hidden causes. Observe x=A.
prior_z = np.array([0.5, 0.5])
likelihood_x_given_z = np.array([0.8, 0.2])
joint = prior_z * likelihood_x_given_z
evidence = float(joint.sum())
posterior_z = joint / evidence
elbo_rows = []
for q1 in [0.5, 0.9, 0.8]:
    q = np.array([q1, 1-q1])
    importance_mean = float(q @ (joint/q))
    elbo = float(q @ np.log(joint/q))
    gap = kl(q, posterior_z)
    close("importance_sum_"+str(q1), importance_mean, evidence)
    close("log_evidence_equals_ELBO_plus_KL_"+str(q1),
          math.log(evidence), elbo+gap)
    elbo_rows.append({"q": q.tolist(), "elbo": elbo,
                      "log_evidence": math.log(evidence), "posterior_kl": gap,
                      "importance_ratios": (joint/q).tolist()})

# 3. Normal density has a squared distance, negative sign, and scale.
density_example = {"mean": 0.0, "variance": 0.25,
                   "density_at_0": float(normal_pdf(0, 0, 0.25)),
                   "density_at_1": float(normal_pdf(1, 0, 0.25))}
close("normal_density_ratio", density_example["density_at_1"]/density_example["density_at_0"],
      math.exp(-2))

# 4. Enumerate every path of a two-step binary Markov chain.
# Rows = input state, columns = output state. x0 is observed as 0.
Q1 = np.array([[0.9, 0.1], [0.1, 0.9]])
Q2 = np.array([[0.8, 0.2], [0.2, 0.8]])
pT = np.array([0.5, 0.5])
# With a uniform initial distribution these symmetric chains have the same reverse kernels.
P_x1_given_x2 = Q2.copy()
P_x0_given_x1 = Q1.copy()
q_x1 = Q1[0]
q_x2 = q_x1 @ Q2
paths = []
for x1, x2 in product(range(2), repeat=2):
    q_path = float(Q1[0, x1]*Q2[x1, x2])
    p_joint = float(pT[x2]*P_x1_given_x2[x2, x1]*P_x0_given_x1[x1, 0])
    paths.append({"x1": x1, "x2": x2, "q_path_given_x0": q_path,
                  "p_joint": p_joint, "log_p_over_q": math.log(p_joint/q_path)})
p_x0 = sum(r["p_joint"] for r in paths)
chain_elbo = sum(r["q_path_given_x0"]*r["log_p_over_q"] for r in paths)
prior_term = kl(q_x2, pT)
reconstruction_term = -float(q_x1 @ np.log(P_x0_given_x1[:, 0]))
posterior_rows = []
denoise_term = 0.0
for x2 in range(2):
    conditional = q_x1*Q2[:, x2]/q_x2[x2]
    term = kl(conditional, P_x1_given_x2[x2])
    denoise_term += q_x2[x2]*term
    posterior_rows.append({"x2": x2, "q_x1_given_x2_x0": conditional.tolist(),
                           "p_x1_given_x2": P_x1_given_x2[x2].tolist(), "kl": term})
close("chain_paths_sum", sum(r["q_path_given_x0"] for r in paths), 1)
close("chain_negative_ELBO_decomposition", -chain_elbo,
      prior_term+denoise_term+reconstruction_term)
close("true_reverse_chain_tight_bound", chain_elbo, math.log(p_x0))
chain = {"x0": 0, "Q1": Q1.tolist(), "Q2": Q2.tolist(), "paths": paths,
         "p_x0": p_x0, "q_x2_given_x0": q_x2.tolist(),
         "elbo": chain_elbo, "L_T": prior_term, "L_1": denoise_term,
         "L_0": reconstruction_term, "posterior_rows": posterior_rows}

# 5. Gaussian Bayes update at t=2, conditioned on clean x0 AND observed xt.
x0, eps, eps_pred = 0.8, -0.4, -0.3
alpha, beta, abar_prev = 0.8, 0.2, 0.9
abar = alpha*abar_prev
xt = math.sqrt(abar)*x0 + math.sqrt(1-abar)*eps
prior_mean, prior_var = math.sqrt(abar_prev)*x0, 1-abar_prev
precision = 1/prior_var + alpha/beta
var_post = 1/precision
mean_post = var_post*(prior_mean/prior_var + math.sqrt(alpha)*xt/beta)
weight_x0 = math.sqrt(abar_prev)*beta/(1-abar)
weight_xt = math.sqrt(alpha)*(1-abar_prev)/(1-abar)
mean_formula = weight_x0*x0 + weight_xt*xt
var_formula = beta*(1-abar_prev)/(1-abar)
close("posterior_precision_and_closed_mean", mean_post, mean_formula)
close("posterior_precision_and_closed_variance", var_post, var_formula)
grid = np.linspace(-4, 4, 200001)
bayes_density = (normal_pdf(xt, np.sqrt(alpha)*grid, beta)
                 *normal_pdf(grid, prior_mean, prior_var)/normal_pdf(xt, math.sqrt(abar)*x0, 1-abar))
close("Bayes_density_integral", np.trapezoid(bayes_density, grid), 1, 1e-9)
close("Bayes_density_mean", np.trapezoid(grid*bayes_density, grid), mean_post, 1e-9)
close("Bayes_density_variance", np.trapezoid((grid-mean_post)**2*bayes_density, grid),
      var_post, 1e-9)
gaussian_posterior = {"x0": x0, "epsilon": eps, "xt": xt, "alpha_t": alpha,
                     "beta_t": beta, "abar_prev": abar_prev, "abar_t": abar,
                     "prior_mean": prior_mean, "prior_variance": prior_var,
                     "observation_equivalent_mean": xt/math.sqrt(alpha),
                     "observation_equivalent_variance": beta/alpha,
                     "precision": precision, "posterior_mean": mean_post,
                     "posterior_variance": var_post, "posterior_std": math.sqrt(var_post),
                     "weight_x0": weight_x0, "weight_xt": weight_xt,
                     "weight_sum": weight_x0+weight_xt}

# 6. The mean parameterization turns Gaussian KL into weighted epsilon MSE.
def reverse_mean(e):
    return (xt-beta/math.sqrt(1-abar)*e)/math.sqrt(alpha)

mu_pred = reverse_mean(eps_pred)
kl_rows = []
for name, vp in [("tilde_beta", var_post), ("beta", beta)]:
    covariance_constant = 0.5*(math.log(vp/var_post)+var_post/vp-1)
    mse_weight = beta**2/(2*vp*alpha*(1-abar))
    full_kl = gaussian_kl(mean_post, var_post, mu_pred, vp)
    h = 1e-5
    numerical_grad = (gaussian_kl(mean_post,var_post,reverse_mean(eps_pred+h),vp)
                      -gaussian_kl(mean_post,var_post,reverse_mean(eps_pred-h),vp))/(2*h)
    gradient = 2*mse_weight*(eps_pred-eps)
    close("Gaussian_KL_weighted_MSE_"+name, full_kl,
          covariance_constant+mse_weight*(eps_pred-eps)**2)
    close("Gaussian_KL_gradient_"+name, numerical_grad, gradient, 1e-8)
    kl_rows.append({"model_variance_name": name, "model_variance": vp,
                    "model_mean": mu_pred, "covariance_constant": covariance_constant,
                    "mse_weight": mse_weight, "epsilon_squared_error": (eps_pred-eps)**2,
                    "full_kl": full_kl, "gradient": gradient})

# 7. Two time points share ONE constant output parameter.
betas = np.array([0.1, 0.2, 0.3])
alphas = 1-betas
abars = np.cumprod(alphas)
weights = []
for k in [1, 2]:
    vt = betas[k]*(1-abars[k-1])/(1-abars[k])
    weights.append(float(betas[k]**2/(2*vt*alphas[k]*(1-abars[k]))))
targets = np.array([0., 1.])
weighted_optimum = float(np.dot(weights, targets)/sum(weights))
simple_optimum = float(targets.mean())
close("weighted_optimum_zero_gradient", 2*np.dot(weights, weighted_optimum-targets), 0)
close("simple_optimum_zero_gradient", 2*np.sum(simple_optimum-targets), 0)
shared = {"timesteps": [2,3], "weights": weights, "targets": targets.tolist(),
          "weighted_optimum": weighted_optimum, "simple_optimum": simple_optimum,
          "weighted_loss_at_weighted_optimum": float(np.dot(weights,(weighted_optimum-targets)**2)),
          "weighted_loss_at_simple_optimum": float(np.dot(weights,(simple_optimum-targets)**2)),
          "simple_loss_at_weighted_optimum": float(np.sum((weighted_optimum-targets)**2)),
          "simple_loss_at_simple_optimum": float(np.sum((simple_optimum-targets)**2))}

# 8. DDIM update for ANY earlier s<t; a_s and a_t denote cumulative alpha-bars.
def ddim_update(xt_value, epsilon_prediction, a_s, a_t, eta, random_z):
    xhat0 = (xt_value-math.sqrt(1-a_t)*epsilon_prediction)/math.sqrt(a_t)
    sigma2 = eta**2*(1-a_s)/(1-a_t)*(1-a_t/a_s)
    residual = math.sqrt(max(0., 1-a_s-sigma2))*epsilon_prediction
    value = math.sqrt(a_s)*xhat0 + residual + math.sqrt(sigma2)*random_z
    return {"xhat0": xhat0, "sigma_squared": sigma2,
            "residual_coefficient": math.sqrt(max(0.,1-a_s-sigma2)),
            "random_z": random_z, "result": value}
adjacent = [dict(eta=e, **ddim_update(xt,eps_pred,abar_prev,abar,e,0.5)) for e in [0.,1.]]
close("DDIM_eta1_adjacent_matches_DDPM", adjacent[1]["result"],
      mu_pred+math.sqrt(var_post)*0.5)
close("DDIM_eta0_independent_of_z", adjacent[0]["result"],
      ddim_update(xt,eps_pred,abar_prev,abar,0.,-20.)["result"])
schedule = np.cumprod(1-np.linspace(0.0001,0.02,1000))
a_s, a_t = float(schedule[99]), float(schedule[499])
jump_xt = math.sqrt(a_t)*x0 + math.sqrt(1-a_t)*eps
jump = [dict(eta=e, **ddim_update(jump_xt,eps_pred,a_s,a_t,e,0.5)) for e in [0.,1.]]
oracle_jump = ddim_update(jump_xt,eps,a_s,a_t,0.,0.)["result"]
close("DDIM_oracle_shared_noise_path", oracle_jump,
      math.sqrt(a_s)*x0+math.sqrt(1-a_s)*eps)
close("DDIM_final_s0", ddim_update(xt,eps_pred,1.,abar,0.,123.)["result"],
      (xt-math.sqrt(1-abar)*eps_pred)/math.sqrt(abar))
ddim = {"adjacent": {"s":1,"t":2,"abar_s":abar_prev,"abar_t":abar,"xt":xt,"epsilon_pred":eps_pred,
                     "ddpm_mean_without_random_term":mu_pred,"rows":adjacent},
        "jump": {"s":100,"t":500,"python_indices":[99,499],"abar_s":a_s,"abar_t":a_t,
                 "xt":jump_xt,"epsilon_pred":eps_pred,"rows":jump,
                 "oracle_epsilon":eps,"oracle_eta0_result":oracle_jump}}

# 9. A masked-token transition stays in a categorical state space.
def absorbing_mask(beta_value):
    return np.array([[1-beta_value,0,beta_value],[0,1-beta_value,beta_value],[0,0,1.]])
M1, M2, M3 = [absorbing_mask(b) for b in [.2,.5,1.]]
M12, M123 = M1@M2, M1@M2@M3
close("mask_transition_rows_sum", M12.sum(axis=1), np.ones(3))
close("mask_survival_product", M12[0,0], .8*.5)
close("terminal_all_mask", M123[:,2], np.ones(3))
q_first = M1[0]
q_previous_given_current_mask = q_first*M2[:,2]/M12[0,2]
close("mask_Bayes_posterior", q_previous_given_current_mask, [2/3,0,1/3])
mask = {"states":["A","B","MASK"],"betas":[.2,.5,1.],"Q1":M1.tolist(),"Q2":M2.tolist(),
        "Q1Q2":M12.tolist(),"Q1Q2Q3":M123.tolist(),
        "q_x1_given_x2_MASK_x0_A":q_previous_given_current_mask.tolist(),
        "expected_masks_after_step2_in_length4":4*M12[0,2]}

# 10. Independent positions lose the joint dependence of two valid answers.
joint_answers = {"演員":.5,"老師":.5}
close("joint_answers_sum", sum(joint_answers.values()), 1.)
assert all(len(answer) == 2 and probability >= 0
           for answer, probability in joint_answers.items())
first_tokens = sorted({answer[0] for answer in joint_answers})
second_tokens = sorted({answer[1] for answer in joint_answers})
first_marginal = {a:sum(p for answer,p in joint_answers.items() if answer[0] == a)
                  for a in first_tokens}
second_marginal = {b:sum(p for answer,p in joint_answers.items() if answer[1] == b)
                   for b in second_tokens}
independent_answers = {a+b:first_marginal[a]*second_marginal[b]
                       for a in first_tokens for b in second_tokens}
independent_valid = sum(independent_answers[k] for k in joint_answers if joint_answers[k] > 0)
second_given_first = {
    a:{b:joint_answers.get(a+b,0.)/first_marginal[a] for b in second_tokens}
    for a in first_tokens if first_marginal[a] > 0}
refilled_answers = {a+b:first_marginal[a]*row[b]
                    for a,row in second_given_first.items() for b in second_tokens}
conditional_valid = sum(refilled_answers[k] for k in joint_answers if joint_answers[k] > 0)
first_given_second = {
    b:{a:joint_answers.get(a+b,0.)/second_marginal[b] for a in first_tokens}
    for b in second_tokens if second_marginal[b] > 0}
refilled_first = {a+b:second_marginal[b]*row[a]
                  for b,row in first_given_second.items() for a in first_tokens}
close("independent_probabilities_sum", sum(independent_answers.values()), 1.)
close("refilled_probabilities_sum", sum(refilled_answers.values()), 1.)
close("conditional_refill_matches_joint",
      [refilled_answers.get(k,0.) for k in joint_answers], list(joint_answers.values()))
close("refill_first_matches_joint",
      [refilled_first.get(k,0.) for k in joint_answers], list(joint_answers.values()))
coordination = {"joint":joint_answers,"first_marginal":first_marginal,
                "second_marginal":second_marginal,"independent":independent_answers,
                "independent_valid_probability":independent_valid,
                "second_given_first":second_given_first,"refilled_answers":refilled_answers,
                "first_given_second":first_given_second,"refilled_first":refilled_first,
                "conditional_refill_valid_probability":conditional_valid,
                "assumption":"The refill uses the exact conditional of this two-mode toy distribution."}

# 11. Greedy first-token choice and maximum whole-sequence probability.
sequence = {"Aa":.6*.51,"Ab":.6*.49,"Ba":.4*.99,"Bb":.4*.01}
close("sequence_probabilities_sum", sum(sequence.values()), 1)
greedy = {"sequence_probabilities":sequence,"greedy_sequence":"Aa",
          "maximum_probability_sequence":max(sequence,key=sequence.get)}

# 12. Rounding continuous token embeddings.
embeddings = np.array([[0.,0.],[2.,0.],[0.,2.]])
generated_embedding = np.array([1.2,.4])
distances2 = np.sum((embeddings-generated_embedding)**2,axis=1)
close("embedding_distance_squared", distances2, [1.6,.8,4.])
rounding = {"tokens":["A","B","C"],"embeddings":embeddings.tolist(),
            "generated":generated_embedding.tolist(),"squared_distances":distances2.tolist(),
            "nearest_token":"B"}

plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig, ax = plt.subplots(figsize=(8,4.5), constrained_layout=True)
qs = np.linspace(.001,.999,501)
ys = [q*math.log(.4/q)+(1-q)*math.log(.1/(1-q)) for q in qs]
ax.plot(qs,ys,label="ELBO",color="#156f76",lw=2.5)
ax.axhline(math.log(.5),label="log p(x) = log 0.5",color="#a75527",ls="--")
ax.scatter([.8],[math.log(.5)],color="#a75527",zorder=3)
ax.set(xlabel="q(z=1 | x)",ylabel="Natural-log objective",
       title="The bound meets the evidence at the true posterior")
ax.legend()
fig.savefig(FIG/"elbo-gap.png",dpi=170)
plt.close(fig)

fig,ax=plt.subplots(figsize=(10.5,4.5),constrained_layout=True)
u=np.linspace(-.8,2.2,800)
ax.plot(u,normal_pdf(u,prior_mean,prior_var),label="Prior from clean x0",lw=2)
ax.plot(u,normal_pdf(u,xt/math.sqrt(alpha),beta/alpha),
        label="Observation factor\n(normalized)",lw=2)
ax.plot(u,normal_pdf(u,mean_post,var_post),label="Posterior given xt and x0",lw=2.5)
ax.axvline(mean_post,color="#666",ls=":",lw=1)
ax.set(xlabel="Previous state u",ylabel="Density",title="Known clean state + observed noisy state")
ax.legend(loc="upper left",bbox_to_anchor=(1.01,1),fontsize=10)
fig.savefig(FIG/"gaussian-posterior.png",dpi=170)
plt.close(fig)

result = {"mle":mle,"latent_example":{"prior":prior_z.tolist(),"likelihood":likelihood_x_given_z.tolist(),
          "joint":joint.tolist(),"posterior":posterior_z.tolist(),"rows":elbo_rows},
          "density_example":density_example,"binary_chain":chain,"gaussian_posterior":gaussian_posterior,
          "kl_to_mse":kl_rows,"shared_parameter":shared,"ddim":ddim,"mask_transition":mask,
          "coordination":coordination,"greedy":greedy,"embedding_rounding":rounding,
          "checks":checks,"check_count":len(checks),"passed":True}
(OUT/"verified-examples.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result,ensure_ascii=False,indent=2))
