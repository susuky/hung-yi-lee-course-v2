"""Finite-state ELBO examples. Run from the project root with the CPU torch Python."""
import json
import math
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
OUT = Path("experiments/output/morning-elbo2026")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261111
rng = np.random.default_rng(SEED)


def describe(joint, q):
    joint = np.asarray(joint, dtype=float)
    q = np.asarray(q, dtype=float)
    evidence = joint.sum()
    posterior = joint / evidence
    elbo = float(np.dot(q, np.log(joint / q)))
    gap = float(np.dot(q, np.log(q / posterior)))
    log_evidence = float(np.log(evidence))
    assert abs(log_evidence - elbo - gap) < 1e-12
    return dict(joint=joint.tolist(), q=q.tolist(), evidence=float(evidence),
                posterior=posterior.tolist(), log_evidence=log_evidence,
                elbo=elbo, posterior_kl=gap)


# Array entry 0 means mathematical state z=1; entry 1 means z=2.
old_joint = np.array([0.4, 0.1])
fixed_model = [describe(old_joint, q) for q in
               ([0.5, 0.5], [0.6, 0.4], [0.9, 0.1], [0.8, 0.2])]


def learned_prior(theta, q):
    r = describe([0.9 * theta, 0.4 * (1 - theta)], q)
    r["theta"] = float(theta)
    return r


fixed_q = np.array([0.1, 0.9])
counterexample = [learned_prior(t, fixed_q) for t in [0.5, 0.1]]
theta0 = 0.5
q_e = np.array(learned_prior(theta0, fixed_q)["posterior"])
em_single = [
    {"step": "before E", **learned_prior(theta0, fixed_q)},
    {"step": "E at theta=0.5", **learned_prior(theta0, q_e)},
    {"step": "M with q fixed", **learned_prior(q_e[0], q_e)},
]
q_next = np.array(em_single[-1]["posterior"])
em_single.append({"step": "next E", **learned_prior(q_e[0], q_next)})
assert em_single[2]["elbo"] >= em_single[1]["elbo"]
assert em_single[2]["log_evidence"] >= em_single[1]["log_evidence"]


def prior_gradients(q):
    eta = torch.tensor(0.0, requires_grad=True)
    theta = eta.sigmoid()
    joint = torch.stack([0.9 * theta, 0.4 * (1 - theta)])
    qt = torch.tensor(q)
    elbo = (qt * (joint.log() - qt.log())).sum()
    logev = joint.sum().log()
    ge = float(torch.autograd.grad(elbo, eta, retain_graph=True)[0])
    gl = float(torch.autograd.grad(logev, eta)[0])
    h = 1e-5

    def values(e):
        th = 1 / (1 + math.exp(-e))
        d = learned_prior(th, q)
        return np.array([d["elbo"], d["log_evidence"]])

    finite_difference = (values(h) - values(-h)) / (2 * h)
    formulas = [q[0] - 0.5, 9 / 13 - 0.5]
    assert np.max(np.abs(finite_difference - [ge, gl])) < 1e-9
    assert np.max(np.abs(np.array(formulas) - [ge, gl])) < 1e-12
    return dict(q=list(q), gradient_variable="eta=logit(theta), eta=0",
                autograd_elbo=ge, autograd_log_evidence=gl,
                hand_formula=formulas, finite_difference=finite_difference.tolist())


gradient_prior = [prior_gradients(fixed_q), prior_gradients(q_e)]
em_batch = []
theta = 0.1
for step in range(301):
    pa = 0.4 + 0.5 * theta
    nll = -(0.75 * math.log(pa) + 0.25 * math.log1p(-pa))
    if step in [0, 1, 2, 5, 10, 20, 50, 100, 200, 300]:
        em_batch.append(dict(step=step, theta=theta, probability_A=pa,
                             mean_nll=nll))
    ra = 0.9 * theta / pa
    rb = 0.1 * theta / (1 - pa)
    next_theta = 0.75 * ra + 0.25 * rb
    next_pa = 0.4 + 0.5 * next_theta
    next_nll = -(0.75 * math.log(next_pa) + 0.25 * math.log1p(-next_pa))
    assert next_nll <= nll + 1e-13
    theta = next_theta
assert abs(theta - 0.7) < 1e-9

# Exact distributions of two Monte Carlo estimators under q=(.5,.5).
logw = np.log([0.8, 0.2])
truth_elbo = float(logw.mean())
truth_logev = math.log(0.5)
mc_rows = []
pmf_k4 = []
for k_samples in [1, 4, 16, 64, 256]:
    k = np.arange(k_samples + 1)
    probs = np.array([math.comb(k_samples, int(j)) / (2 ** k_samples) for j in k])
    average_logs = (k * logw[0] + (k_samples - k) * logw[1]) / k_samples
    log_average_weights = np.log((k * 0.8 + (k_samples - k) * 0.2) / k_samples)
    draws = rng.binomial(k_samples, 0.5, size=20000)
    sample_logs = (draws * logw[0] + (k_samples - draws) * logw[1]) / k_samples
    sample_logmean = np.log((draws * 0.8 + (k_samples - draws) * 0.2) / k_samples)
    mean1 = float(np.dot(probs, average_logs))
    mean2 = float(np.dot(probs, log_average_weights))
    assert abs(mean1 - truth_elbo) < 1e-12
    assert mean1 <= mean2 + 1e-12 <= truth_logev + 1e-12
    mc_rows.append(dict(
        K=k_samples, expected_mean_log_weight=mean1,
        exact_sd_mean_log_weight=math.log(2) / math.sqrt(k_samples),
        exact_prob_mean_log_above_log_evidence=float(probs[average_logs > truth_logev].sum()),
        expected_log_mean_weight=mean2,
        monte_carlo_repetitions=20000,
        observed_mean_log_weight=float(sample_logs.mean()),
        observed_sd_mean_log_weight=float(sample_logs.std(ddof=1)),
        observed_log_mean_weight=float(sample_logmean.mean())))
    if k_samples == 4:
        pmf_k4 = [dict(count_z1=int(j), probability=float(p),
                      mean_log_weight=float(a), log_mean_weight=float(b))
                  for j, p, a, b in zip(k, probs, average_logs, log_average_weights)]
assert abs(mc_rows[1]["exact_prob_mean_log_above_log_evidence"] - 5 / 16) < 1e-12

# Learning q requires differentiating the sampling distribution.
phi = torch.tensor(0.0, requires_grad=True)
qphi = torch.stack([phi.sigmoid(), 1 - phi.sigmoid()])
joint = torch.tensor(old_joint)
f = joint.log() - qphi.log()
exact_q_elbo = (qphi * f).sum()
exact_q_gradient = float(torch.autograd.grad(exact_q_elbo, phi)[0])
score = np.array([0.5, -0.5])
sample_f = np.log(old_joint / 0.5)
naive_per_state = -score
reinforce_per_state = sample_f * score
baseline_per_state = (sample_f - truth_elbo) * score
torch.manual_seed(SEED)
phi_sample = torch.tensor(0.0, requires_grad=True)
dist = torch.distributions.Categorical(logits=torch.stack([phi_sample, phi_sample * 0]))
indices = dist.sample((100000,))
logq = dist.log_prob(indices)
sample_rewards = joint[indices].log() - logq
naive_objective = sample_rewards.mean()
naive_gradient = float(torch.autograd.grad(naive_objective, phi_sample, retain_graph=True)[0])
score_surrogate = (sample_rewards.detach() * logq).mean()
score_gradient = float(torch.autograd.grad(score_surrogate, phi_sample, retain_graph=True)[0])
baseline_surrogate = ((sample_rewards.detach() - truth_elbo) * logq).mean()
baseline_gradient = float(torch.autograd.grad(baseline_surrogate, phi_sample)[0])
assert abs(exact_q_gradient - math.log(4) / 4) < 1e-12
assert abs(float(baseline_per_state.mean()) - exact_q_gradient) < 1e-12
assert abs(baseline_gradient - exact_q_gradient) < 1e-12
learned_q = dict(
    state_labels=[1, 2], q=[0.5, 0.5], phi=0.0,
    exact_gradient=exact_q_gradient, formula="log(4)/4",
    log_ratio_per_state=sample_f.tolist(),
    score_per_state=score.tolist(),
    naive_gradient_per_state=naive_per_state.tolist(),
    naive_expected_gradient=float(naive_per_state.mean()),
    score_gradient_per_state=reinforce_per_state.tolist(),
    score_expected_gradient=float(reinforce_per_state.mean()),
    exact_elbo_baseline=truth_elbo,
    baseline_gradient_per_state=baseline_per_state.tolist(),
    sample_count=100000,
    observed_counts_z1_z2=torch.bincount(indices, minlength=2).tolist(),
    observed_naive_gradient=naive_gradient,
    observed_score_gradient=score_gradient,
    observed_baseline_gradient=baseline_gradient)

result = dict(
    seed=SEED, numpy_version=np.__version__, torch_version=torch.__version__,
    dtype="float64", logs="natural", state_labels=[1, 2],
    indexing="array entry 0 is z=1; array entry 1 is z=2",
    fixed_model_emissions=[0.8, 0.2], fixed_model_prior=[0.5, 0.5],
    fixed_model=fixed_model,
    learned_prior_emissions_A=[0.9, 0.4],
    learned_prior_definition="p(z=1)=theta; p(z=2)=1-theta",
    counterexample=counterexample, gradient_prior=gradient_prior,
    em_single=em_single, em_batch_data={"A": 3, "B": 1},
    em_batch=em_batch, em_batch_optimum_theta=0.7,
    monte_carlo={"q": [0.5, 0.5], "weights": [0.8, 0.2],
                 "true_elbo": truth_elbo, "true_log_evidence": truth_logev,
                 "K4_distribution": pmf_k4, "rows": mc_rows},
    learned_q=learned_q)
(OUT / "examples.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
print(json.dumps({"counterexample": counterexample, "em_single": em_single,
                  "gradient_prior": gradient_prior, "em_last": em_batch[-1],
                  "learned_q": learned_q, "output": str(OUT / "examples.json")},
                 ensure_ascii=False, indent=2))
