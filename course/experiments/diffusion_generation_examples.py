"""Reproduce the numerical examples in diffusion-basics / generation-control.

Run: .venv/Scripts/python.exe experiments/diffusion_generation_examples.py
Only NumPy and Matplotlib are required. All networks below are small analytic
or least-squares examples; no pretrained image generator is downloaded.
"""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/diffusion-generation"
ASSETS = ROOT / "assets/experiments/diffusion-generation"
OUT.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261110)
results = {"seed": 20261110, "examples": {}}
checks = []


def check(name, actual, expected, atol=1e-11):
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    assert error <= atol, (name, error, atol)
    checks.append({"name": name, "max_abs_error": error, "tolerance": atol})


def add(name, inputs, output):
    results["examples"][name] = {"inputs": inputs, "output": output}


def softmax(x, axis=-1):
    y = np.asarray(x) - np.max(x, axis=axis, keepdims=True)
    p = np.exp(y)
    return p / p.sum(axis=axis, keepdims=True)


def forward(x0, abar, eps):
    return np.sqrt(abar) * x0 + np.sqrt(1 - abar) * eps


def reconstruct(xt, abar, eps_hat):
    return (xt - np.sqrt(1 - abar) * eps_hat) / np.sqrt(abar)


def reverse_mean(xt, alpha, abar, eps_hat):
    return (xt - (1 - alpha) / np.sqrt(1 - abar) * eps_hat) / np.sqrt(alpha)


# 1. A single coordinate: the training target and reconstruction error.
x0, abar, eps, eps_hat = 0.8, 0.25, -0.4, -0.3
xt = float(forward(x0, abar, eps))
x0_hat = float(reconstruct(xt, abar, eps_hat))
error = x0_hat - x0
check("reconstruction_error_identity", error,
      -math.sqrt((1 - abar) / abar) * (eps_hat - eps))
add("scalar_denoising", {"x0": x0, "abar": abar, "epsilon": eps, "prediction": eps_hat},
    {"xt": xt, "noise_squared_error": (eps_hat-eps)**2, "x0_hat": x0_hat,
     "reconstruction_error": error})

# 2. Two independent increments combine into one standard-normal target.
beta = np.array([0.1, 0.2])
alpha = 1 - beta
abars = np.cumprod(alpha)
z1, z2 = 0.5, -1.0
x1 = math.sqrt(alpha[0]) * x0 + math.sqrt(beta[0]) * z1
x2 = math.sqrt(alpha[1]) * x1 + math.sqrt(beta[1]) * z2
combined_eps = (math.sqrt(alpha[1]*beta[0])*z1 + math.sqrt(beta[1])*z2) / math.sqrt(1-abars[1])
check("two_step_marginal", x2, forward(x0, abars[1], combined_eps))
check("combined_noise_variance", (alpha[1]*beta[0]+beta[1])/(1-abars[1]), 1)
add("two_step_forward", {"x0": x0, "beta": beta.tolist(), "z1": z1, "z2": z2},
    {"alpha": alpha.tolist(), "abar": abars.tolist(), "x1": x1, "x2": x2,
     "combined_epsilon": combined_eps, "signal_coefficient": math.sqrt(abars[1]),
     "noise_coefficient": math.sqrt(1-abars[1])})

# 3. Original DDPM linear schedule.
paper_beta = np.linspace(1e-4, 0.02, 1000)
paper_abar = np.cumprod(1-paper_beta)
rows = [{"t": t, "abar": float(paper_abar[t-1]),
         "signal_coefficient": float(np.sqrt(paper_abar[t-1])),
         "noise_coefficient": float(np.sqrt(1-paper_abar[t-1])),
         "snr": float(paper_abar[t-1]/(1-paper_abar[t-1]))}
        for t in [1, 100, 250, 500, 750, 1000]]
add("ddpm_schedule", {"T": 1000, "beta_start": 1e-4, "beta_end": 0.02}, rows)

# 4. Gaussian posterior: precision form, standard coefficient form, epsilon form.
bt, at, ap, ab = 0.2, 0.8, 0.9, 0.72
ep, pred = -0.4, -0.3
noisy = float(forward(x0, ab, ep))
post_var = bt*(1-ap)/(1-ab)
post_mu = math.sqrt(ap)*bt/(1-ab)*x0 + math.sqrt(at)*(1-ap)/(1-ab)*noisy
precision = 1/(1-ap) + at/bt
precision_mu = (math.sqrt(ap)*x0/(1-ap) + math.sqrt(at)*noisy/bt)/precision
pred_mu = float(reverse_mean(noisy, at, ab, pred))
check("posterior_variance", 1/precision, post_var)
check("posterior_mean_precision", precision_mu, post_mu)
check("posterior_mean_epsilon", reverse_mean(noisy, at, ab, ep), post_mu)
weight = bt**2/(2*post_var*at*(1-ab))
kl = (post_mu-pred_mu)**2/(2*post_var)
check("weighted_noise_mse_equals_mean_kl", kl, weight*(ep-pred)**2)
add("reverse_step_and_posterior",
    {"x0": x0, "beta_t": bt, "alpha_t": at, "abar_previous": ap,
     "abar_t": ab, "epsilon": ep, "epsilon_prediction": pred, "sample_z": 0.5},
    {"xt": noisy, "posterior_mean": post_mu, "posterior_variance": post_var,
     "posterior_sd": math.sqrt(post_var), "predicted_mean": pred_mu,
     "sample_with_predicted_mean": pred_mu+math.sqrt(post_var)*0.5,
     "epsilon_mse_weight": weight, "mean_kl": kl})

# 5. Fit a one-parameter denoiser to independent standard Gaussian data.
n = 200000
fit_rows = []
for a in [0.9, 0.5, 0.1]:
    clean, noise = rng.standard_normal((2, n))
    noisy_train = forward(clean, a, noise)
    slope = float(np.dot(noisy_train, noise) / np.dot(noisy_train, noisy_train))
    pred_train = slope * noisy_train
    fit_rows.append({"abar": a, "fitted_slope": slope, "optimal_slope": math.sqrt(1-a),
                     "observed_noise_mse": float(np.mean((pred_train-noise)**2)),
                     "optimal_noise_mse": a,
                     "zero_predictor_mse": float(np.mean(noise**2))})
    check("least_squares_slope_abar_"+str(a), slope, math.sqrt(1-a), atol=0.008)
add("fitted_gaussian_denoiser", {"samples": n, "data_distribution": "N(0,1)"}, fit_rows)

# 6. One intermediate reverse step of a stationary Gaussian chain.
noisy, fresh = rng.standard_normal((2, n))
b = 0.2
means = math.sqrt(1-b)*noisy
sampled = means + math.sqrt(b)*fresh
add("why_sample_one_step", {"samples": n, "beta_t": b, "xt_distribution": "N(0,1)"},
    {"mean_only_variance_theory": 1-b, "sampled_variance_theory": 1.0,
     "mean_only_variance_observed": float(np.var(means)),
     "sampled_variance_observed": float(np.var(sampled))})
check("reverse_sample_variance", np.var(sampled), 1.0, atol=0.015)

# 7. CFG: two predictions on the same latent, then the SAME reverse update.
eu, ec = np.array([0.2, -0.1]), np.array([0.5, -0.3])
latent = np.array([0.4, -0.2])
guidance = []
for scale in [0, 1, 3, 7]:
    guided = eu + scale*(ec-eu)
    mean = reverse_mean(latent, 0.8, 0.72, guided)
    guidance.append({"scale_s": scale, "paper_w": scale-1, "guided_epsilon": guided.tolist(),
                     "predicted_mean": mean.tolist()})
    check("cfg_convention_"+str(scale), guided, scale*ec+(1-scale)*eu)
add("classifier_free_guidance", {"epsilon_unconditional": eu.tolist(),
    "epsilon_conditional": ec.tolist(), "xt": latent.tolist(), "alpha_t": 0.8, "abar_t": 0.72},
    guidance)
delta_mean = reverse_mean(latent, 0.8, 0.72, eu+3*(ec-eu))-reverse_mean(latent, 0.8, 0.72, ec)
expected_delta = -(1-0.8)/(math.sqrt(0.8)*math.sqrt(1-0.72))*2*(ec-eu)
check("cfg_reverse_mean_sign", delta_mean, expected_delta)

# 8. A one-query cross-attention calculation; rows are token vectors.
Q = np.array([[math.sqrt(2)*math.log(3), 0.]])
K = np.eye(2)
V = np.array([[2., 0.], [0., 4.]])
logits = Q @ K.T / math.sqrt(2)
attn = softmax(logits)
attention_output = attn @ V
check("attention_weights", attn, [[0.75,0.25]])
check("attention_values", attention_output, [[1.5,1.]])
add("cross_attention", {"Q": Q.tolist(), "K": K.tolist(), "V": V.tolist(), "d": 2},
    {"logits": logits.tolist(), "weights": attn.tolist(), "output": attention_output.tolist()})

# 9. A two-pair CLIP objective and a prompt-swapping example.
images = np.eye(2)
texts = np.eye(2)
tau = 0.5
similarity = images @ texts.T
probs_i = softmax(similarity/tau, axis=1)
probs_t = softmax(similarity/tau, axis=0)
symmetric_ce = -float(np.log(np.diag(probs_i)).mean()+np.log(np.diag(probs_t)).mean())/2
check("clip_two_pair_ce", symmetric_ce, math.log1p(math.exp(-2)))
add("clip_pairing", {"image_vectors": images.tolist(), "text_vectors": texts.tolist(), "temperature": tau},
    {"cosine_matrix": similarity.tolist(), "row_probabilities": probs_i.tolist(),
     "symmetric_cross_entropy": symmetric_ce,
     "matched_mean_cosine": 1.0, "swapped_mean_cosine": 0.0,
     "fid_change_after_only_swapping_prompts": 0.0})

# 10. Gaussian feature distance: population values and same-moment samples.
fid_1d = (0-1)**2+(1-2)**2
a = np.array([-1.,-1.,1.,1.])
b = np.array([-math.sqrt(2),0.,0.,math.sqrt(2)])
same_moments_fid = float((a.mean()-b.mean())**2 +
                        (np.std(a,ddof=1)-np.std(b,ddof=1))**2)
check("same_moments_fid", same_moments_fid, 0)
add("fid_features", {"real_mean": 0., "real_sd": 1., "generated_mean": 1.,
                    "generated_sd": 2., "sample_set_a": a.tolist(), "sample_set_b": b.tolist(),
                    "sample_variance_ddof": 1},
    {"fid_1d": fid_1d, "sample_means": [float(a.mean()),float(b.mean())],
     "sample_variances": [float(a.var(ddof=1)),float(b.var(ddof=1))],
     "same_moments_fid": same_moments_fid})

# 11. Number of stored values in an explicitly chosen latent configuration.
pixels, latents = 512*512*3, 64*64*4
add("latent_sizes", {"image_shape": [512,512,3], "latent_shape": [64,64,4],
                    "bytes_per_value": 4},
    {"image_values": pixels, "latent_values": latents, "value_ratio": pixels/latents,
     "image_float32_bytes": pixels*4, "latent_float32_bytes": latents*4,
     "image_spatial_positions": 512*512, "latent_spatial_positions": 64*64,
     "spatial_position_ratio": 64})

# 12. Pixel-space dynamic thresholding; 75th percentile chosen for hand calculation.
xhat = np.array([-0.5,0.2,1.4,4.])
threshold = max(1.,float(np.percentile(np.abs(xhat),75)))
dynamic = np.clip(xhat,-threshold,threshold)/threshold
check("dynamic_threshold", threshold, 2.05)
add("pixel_dynamic_thresholding", {"x0_prediction": xhat.tolist(), "percentile": 75,
                                   "training_pixel_range": [-1,1]},
    {"threshold": threshold, "static": np.clip(xhat,-1,1).tolist(), "dynamic": dynamic.tolist()})

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8,4.2))
t = np.arange(1,1001)
ax.plot(t,np.sqrt(paper_abar),label="signal coefficient",color="#176c80",lw=2)
ax.plot(t,np.sqrt(1-paper_abar),label="noise coefficient",color="#c97820",lw=2)
ax.set(xlabel="t",ylabel="coefficient",title="A 1000-step DDPM schedule")
ax.legend(frameon=False);ax.grid(alpha=.18)
fig.tight_layout();fig.savefig(ASSETS/"ddpm-signal-noise.png",dpi=170);plt.close(fig)

fig, axes = plt.subplots(1,2,figsize=(9,3.8),sharex=True,sharey=True)
grid = np.linspace(-4,4,401)
density = np.exp(-grid**2/2)/math.sqrt(2*math.pi)
for ax, values, title, color in zip(axes,[means,sampled],
        ["Use the reverse mean","Sample from the reverse Gaussian"],["#c97820","#176c80"]):
    ax.hist(values,bins=90,range=(-4,4),density=True,alpha=.55,color=color)
    ax.plot(grid,density,color="#20262d",lw=1.7,label="target N(0,1)")
    ax.set(title=title,xlabel="value")
    ax.text(.03,.92,f"variance = {np.var(values):.4f}",transform=ax.transAxes)
axes[0].set_ylabel("density");axes[1].legend(frameon=False,fontsize=9)
fig.tight_layout();fig.savefig(ASSETS/"reverse-mean-or-sample.png",dpi=170);plt.close(fig)

results["checks"] = checks
results["all_checks_passed"] = True
results["figures"] = [(ASSETS/name).relative_to(ROOT).as_posix() for name in
                      ["ddpm-signal-noise.png","reverse-mean-or-sample.png"]]
(OUT/"verified-examples.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(results,ensure_ascii=False,indent=2))
