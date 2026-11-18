"""Gaussian DDPM posterior, actual shared/untied SGD, and generated distributions."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Normal, kl_divergence

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=20261111)
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--batch-size", type=int, default=1024)
args = parser.parse_args()
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
OUT = Path("experiments/output/morning-posterior2026")
OUT.mkdir(parents=True, exist_ok=True)
beta = np.array([0.05, 0.1, 0.6])
alpha = 1 - beta
abar = np.cumprod(alpha)
prev = np.r_[1.0, abar[:-1]]
signal = np.sqrt(abar)
noise = np.sqrt(1 - abar)
sigma2 = beta.copy()
post_var = beta * (1 - prev) / (1 - abar)
coef_x0 = np.sqrt(prev) * beta / (1 - abar)
coef_xt = np.sqrt(alpha) * (1 - prev) / (1 - abar)
weight = beta ** 2 / (2 * sigma2 * alpha * (1 - abar))
variance_constants = np.zeros(3)
variance_constants[1:] = 0.5 * (post_var[1:] / sigma2[1:] - 1
                               + np.log(sigma2[1:] / post_var[1:]))
decoder_constant = 0.5 * np.log(2 * np.pi * sigma2[0])
terminal_constant = -0.5 * np.log(1 - abar[-1])  # E[x0^2]=1
constant = float(decoder_constant + variance_constants.sum() + terminal_constant)
data_entropy = 0.5 * math.log(2 * math.pi * math.e)
rho_weighted = weight / weight.sum()
rho_simple = np.full(3, 1 / 3)
q_joint_cov = np.eye(4)
for i in range(4):
    for j in range(i + 1, 4):
        q_joint_cov[i, j] = q_joint_cov[j, i] = np.prod(np.sqrt(alpha[i:j]))


def expanded(parameters):
    a = np.asarray(parameters, dtype=float).reshape(-1)
    return np.repeat(a, 3) if len(a) == 1 else a


def model_covariance(w):
    coefficient = (1 - beta / noise * w) / np.sqrt(alpha)
    variance = np.ones(4)
    for k in range(2, -1, -1):
        variance[k] = coefficient[k] ** 2 * variance[k + 1] + sigma2[k]
    cov = np.diag(variance)
    for i in range(4):
        for j in range(i + 1, 4):
            cov[i, j] = cov[j, i] = np.prod(coefficient[i:j]) * variance[j]
    return coefficient, variance, cov


def conditional_path_kl(pcov):
    # q and p are zero-mean four-dimensional joints; condition on x0.
    cq = q_joint_cov[1:, 1:] - np.outer(q_joint_cov[1:, 0], q_joint_cov[0, 1:])
    cp = pcov[1:, 1:] - np.outer(pcov[1:, 0], pcov[0, 1:]) / pcov[0, 0]
    delta = q_joint_cov[1:, 0] - pcov[1:, 0] / pcov[0, 0]
    # E_data[x0^2]=1, so the squared conditional-mean contribution is delta'Cp^-1 delta.
    return float(0.5 * (np.trace(np.linalg.solve(cp, cq)) - 3
                        + np.linalg.slogdet(cp)[1] - np.linalg.slogdet(cq)[1]
                        + delta @ np.linalg.solve(cp, delta)))


def evaluate(parameters):
    w = expanded(parameters)
    mse = 1 - 2 * w * noise + w ** 2
    full_bound = float(weight @ mse + constant)
    coeff, variances, pcov = model_covariance(w)
    nll = float(0.5 * (np.log(2 * np.pi * variances[0]) + 1 / variances[0]))
    joint_kl = float(0.5 * (np.trace(np.linalg.solve(pcov, q_joint_cov)) - 4
                           + np.linalg.slogdet(pcov)[1] - np.linalg.slogdet(q_joint_cov)[1]))
    gap = conditional_path_kl(pcov)
    assert abs(full_bound - data_entropy - joint_kl) < 1e-9
    assert abs(full_bound - nll - gap) < 1e-9
    return dict(parameters=np.asarray(parameters).reshape(-1).tolist(),
                coefficients_by_time=w.tolist(), per_time_mse=mse.tolist(),
                simple_loss=float(rho_simple @ mse),
                weighted_normalized_loss=float(rho_weighted @ mse),
                full_negative_elbo=full_bound, exact_data_nll=nll,
                conditional_path_kl=gap, joint_kl=joint_kl,
                reverse_mean_coefficient=coeff.tolist(),
                model_variance_x0_to_x3=variances.tolist(),
                model_joint_covariance=pcov.tolist())


opt_shared_weighted = float(rho_weighted @ noise)
opt_shared_simple = float(noise.mean())
analytic = {
    "shared_weighted": evaluate([opt_shared_weighted]),
    "shared_simple": evaluate([opt_shared_simple]),
    "untied": evaluate(noise),
}
assert abs(analytic["untied"]["full_negative_elbo"] - data_entropy) < 1e-12
assert np.max(np.abs(np.array(analytic["untied"]["model_variance_x0_to_x3"]) - 1)) < 1e-12

# A deterministic 4 x 3 batch compares the full Gaussian objective and its noise-MSE form.
x0 = torch.tensor([-1.5, -0.5, 0.5, 1.5])[:, None]
eps = torch.tensor([[0.2, -0.3, 0.7], [-1.2, 0.6, -0.1],
                    [0.4, -0.8, 1.1], [0.9, 0.5, -0.6]])
xt = x0 * torch.tensor(signal) + eps * torch.tensor(noise)
w = torch.tensor(0.4, requires_grad=True)
mu_q = x0 * torch.tensor(coef_x0) + xt * torch.tensor(coef_xt)
mu_p = (xt - torch.tensor(beta / noise) * w * xt) / torch.tensor(np.sqrt(alpha))
lt_batch = 0.5 * (abar[-1] * x0.square() - abar[-1] - np.log(1 - abar[-1])).mean()
l0 = -Normal(mu_p[:, 0], math.sqrt(sigma2[0])).log_prob(x0[:, 0]).mean()
kl_mid = kl_divergence(Normal(mu_q[:, 1:], torch.tensor(np.sqrt(post_var[1:]))),
                       Normal(mu_p[:, 1:], torch.tensor(np.sqrt(sigma2[1:])))).mean(dim=0)
direct = lt_batch + l0 + kl_mid.sum()
mse_batch = ((w * xt - eps) ** 2).mean(dim=0)
weighted = (torch.tensor(weight) * mse_batch).sum()
weighted = weighted + decoder_constant + variance_constants.sum() + lt_batch
g_direct = float(torch.autograd.grad(direct, w, retain_graph=True)[0])
g_weighted = float(torch.autograd.grad(weighted, w)[0])
per_time_grad = 2 * (0.4 * xt.square().mean(dim=0).numpy()
                     - (eps * xt).mean(dim=0).numpy())
g_hand = float(weight @ per_time_grad)
assert abs(float((direct - weighted).detach())) < 1e-12
assert abs(g_direct - g_weighted) < 1e-12
assert abs(g_direct - g_hand) < 1e-12
manual = dict(
    x0=x0[:, 0].tolist(), epsilon=eps.tolist(), xt=xt.tolist(), w=0.4,
    posterior_mean=mu_q.tolist(), model_mean=mu_p.detach().tolist(),
    per_time_mse=mse_batch.detach().tolist(), per_time_mse_gradient=per_time_grad.tolist(),
    terminal_term=float(lt_batch), decoder_term=float(l0.detach()),
    middle_kl=kl_mid.detach().tolist(),
    direct_full_negative_elbo=float(direct.detach()),
    weighted_form=float(weighted.detach()), direct_gradient=g_direct,
    weighted_gradient=g_weighted, hand_gradient=g_hand,
    normalized_weighted_gradient=g_hand / weight.sum(),
    simple_gradient=float(per_time_grad.mean()))

# Conditional expectation integrates the sampled previous state out of the KL.
rng = np.random.default_rng(args.seed)
k = 1  # theoretical t=2
fixed_x0 = 0.8
shared_w = 0.4
n_rb = 100000
e = rng.standard_normal(n_rb)
z = rng.standard_normal(n_rb)
x = signal[k] * fixed_x0 + noise[k] * e
mq = coef_x0[k] * fixed_x0 + coef_xt[k] * x
coeff = (1 - beta[k] / noise[k] * shared_w) / np.sqrt(alpha[k])
mp = coeff * x
v, s = post_var[k], sigma2[k]
u = mq + np.sqrt(v) * z
raw = 0.5 * np.log(s / v) - (u - mq) ** 2 / (2 * v) + (u - mp) ** 2 / (2 * s)
rb = variance_constants[k] + (mq - mp) ** 2 / (2 * s)
dmu_dw = -beta[k] / (np.sqrt(alpha[k]) * noise[k])
raw_grad = (mp - u) * dmu_dw * x / s
rb_grad = (mp - mq) * dmu_dw * x / s
a0, b0 = signal[k] * fixed_x0, noise[k]
d0 = coef_x0[k] * fixed_x0 + (coef_xt[k] - coeff) * a0
d1 = (coef_xt[k] - coeff) * b0
expected_delta2 = d0 ** 2 + d1 ** 2
objective_mean = variance_constants[k] + expected_delta2 / (2 * s)
rb_variance = (2 * d1 ** 4 + 4 * d0 ** 2 * d1 ** 2) / (4 * s ** 2)
conditional_var = 0.5 * (v / s - 1) ** 2 + v * expected_delta2 / (s ** 2)
scale = -dmu_dw / s
g_linear = scale * (d0 * b0 + d1 * a0)
g_quadratic = scale * d1 * b0
g_mean = scale * (d0 * a0 + d1 * b0)
g_var_rb = g_linear ** 2 + 2 * g_quadratic ** 2
g_var_cond = v * dmu_dw ** 2 * (a0 ** 2 + b0 ** 2) / s ** 2
rao_blackwell = dict(
    x0=fixed_x0, theoretical_t=2, w=shared_w, samples=n_rb,
    posterior_variance=float(v), model_variance=float(s),
    expected_mean=float(objective_mean),
    exact_raw_variance=float(rb_variance + conditional_var),
    exact_conditional_kl_variance=float(rb_variance),
    expected_conditional_variance=float(conditional_var),
    sampled_raw_mean=float(raw.mean()), sampled_kl_mean=float(rb.mean()),
    sampled_raw_variance=float(raw.var()), sampled_kl_variance=float(rb.var()),
    exact_gradient_mean=float(g_mean),
    exact_raw_gradient_variance=float(g_var_rb + g_var_cond),
    exact_conditional_gradient_variance=float(g_var_rb),
    sampled_raw_gradient_mean=float(raw_grad.mean()),
    sampled_conditional_gradient_mean=float(rb_grad.mean()),
    sampled_raw_gradient_variance=float(raw_grad.var()),
    sampled_conditional_gradient_variance=float(rb_grad.var()))

# Pixel-bin probabilities use the actual Gaussian CDF, including the infinite edge bin.
def normal_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

decoder_bins = []
for value in [1 / 255, 1.0]:
    std = 0.1
    low = value - 1 / 255
    high = value + 1 / 255 if value < 1 else math.inf
    probability = normal_cdf((high - value) / std) - normal_cdf((low - value) / std)
    density_width = 2 / 255 / (math.sqrt(2 * math.pi) * std)
    decoder_bins.append(dict(pixel_value=value, model_mean=value, model_std=std,
                             lower=low, upper=high if math.isfinite(high) else "infinity",
                             probability=probability, exact_nll=-math.log(probability),
                             density_times_bin_width=density_width,
                             density_approximation_nll=-math.log(density_width)))

# All four models receive the exact same fresh x0/epsilon batch at each update.
generator = torch.Generator().manual_seed(args.seed)
models = {}
for name, shape, rho in [
        ("shared_weighted", (1,), rho_weighted), ("shared_simple", (1,), rho_simple),
        ("untied_weighted", (3,), rho_weighted), ("untied_simple", (3,), rho_simple)]:
    parameter = torch.zeros(shape, requires_grad=True)
    models[name] = dict(parameter=parameter, rho=torch.tensor(rho),
                        optimizer=torch.optim.SGD([parameter], lr=0.02),
                        history=[{"step": 0, **evaluate(parameter.detach().numpy())}])
keep_steps = {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, args.steps}
for step in range(1, args.steps + 1):
    data = torch.randn((args.batch_size, 1), generator=generator)
    target = torch.randn((args.batch_size, 3), generator=generator)
    noisy = torch.tensor(signal) * data + torch.tensor(noise) * target
    for state in models.values():
        optimizer, parameter = state["optimizer"], state["parameter"]
        optimizer.zero_grad()
        error = (parameter * noisy - target).square()
        loss = (error.mean(dim=0) * state["rho"]).sum()
        loss.backward()
        if step == 1:
            state["first_batch"] = dict(loss=float(loss.detach()), gradient=parameter.grad.tolist())
        optimizer.step()
        if step in keep_steps:
            state["history"].append({"step": step, **evaluate(parameter.detach().numpy())})


def generated(parameters, seed):
    w = expanded(parameters)
    coeff, variances, _ = model_covariance(w)
    rng_gen = np.random.default_rng(seed)
    sample = rng_gen.standard_normal(50000)
    displayed_mean = None
    for k in range(2, -1, -1):
        mean = coeff[k] * sample
        if k == 0:
            displayed_mean = mean.copy()
        sample = mean + np.sqrt(sigma2[k]) * rng_gen.standard_normal(len(sample))
    edges = np.linspace(-5, 5, 101)
    return dict(seed=seed, count=len(sample),
                continuous_decoder=dict(mean=float(sample.mean()), variance=float(sample.var()),
                                        analytic_variance=float(variances[0]),
                                        first12=sample[:12].tolist(),
                                        histogram_counts=np.histogram(sample, bins=edges)[0].tolist()),
                final_mean_display=dict(mean=float(displayed_mean.mean()),
                                        variance=float(displayed_mean.var()),
                                        analytic_variance=float(variances[0] - sigma2[0])),
                histogram_edges=edges.tolist())


trained = {}
for name, state in models.items():
    parameter = state["parameter"].detach().numpy()
    trained[name] = dict(first_batch=state["first_batch"], history=state["history"],
                         final=evaluate(parameter), generated=generated(parameter, args.seed + 100))

result = dict(
    config=dict(seed=args.seed, steps=args.steps, batch_size=args.batch_size, learning_rate=0.02,
                balanced_times=[1, 2, 3], fresh_data="x0~N(0,1), shared across three times in each row",
                targets="independent epsilon per row/time", parameter_initialization=0.0,
                torch_version=torch.__version__, numpy_version=np.__version__, dtype="float64", device="cpu"),
    schedule=dict(beta=beta.tolist(), alpha=alpha.tolist(), alpha_bar=abar.tolist(),
                  previous_alpha_bar=prev.tolist(), signal=signal.tolist(), noise=noise.tolist(),
                  snr=(abar / (1 - abar)).tolist(), posterior_variance=post_var.tolist(),
                  posterior_x0_coefficient=coef_x0.tolist(), posterior_xt_coefficient=coef_xt.tolist(),
                  model_variance=sigma2.tolist(), noise_loss_weight=weight.tolist(),
                  normalized_weight=rho_weighted.tolist(),
                  gaussian_variance_constant=variance_constants.tolist(),
                  continuous_t1_decoder_constant=float(decoder_constant),
                  expected_terminal_constant=float(terminal_constant),
                  sum_constants=constant),
    data_entropy=data_entropy, analytic_optima=analytic, manual_batch=manual,
    rao_blackwell=rao_blackwell, decoder_bins=decoder_bins, trained_models=trained)
(OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"schedule": result["schedule"], "analytic_optima": analytic,
                  "manual_batch": manual, "rao_blackwell": rao_blackwell, "decoder_bins": decoder_bins,
                  "trained_final": {name: r["final"] for name, r in trained.items()},
                  "output": str(OUT / "results.json")}, ensure_ascii=False, indent=2))
