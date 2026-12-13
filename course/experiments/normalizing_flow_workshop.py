"""Normalizing Flow: exact density, invertible coupling, and a tiny MLE run.

Run from the project root:
  .qa/torch-env/Scripts/python.exe experiments/normalizing_flow_workshop.py
All points and datasets are generated locally with fixed seeds.
G maps latent z to data x; f = G^{-1} maps data x to latent z.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/normalizing-flow"
FIG = ROOT / "assets/figures/normalizing-flow"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(20261110)
np.random.seed(20261110)
torch.use_deterministic_algorithms(True)
DT = torch.float64
LOG2PI = math.log(2 * math.pi)
checks = []

def check(name, actual, expected, atol=1e-9):
    if isinstance(actual, torch.Tensor):
        actual = actual.detach().cpu().numpy()
    if isinstance(expected, torch.Tensor):
        expected = expected.detach().cpu().numpy()
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    ok = bool(np.allclose(a, b, atol=atol, rtol=0))
    checks.append({"name": name, "passed": ok, "actual": a.tolist(),
                   "expected": b.tolist(), "absolute_tolerance": atol})
    if not ok:
        raise AssertionError(name + ": " + str(actual) + " != " + str(expected))

def log_standard(z):
    return -0.5 * (z.square() + LOG2PI).sum(dim=-1)

def as_list(x):
    return x.detach().cpu().tolist() if isinstance(x, torch.Tensor) else x.tolist()

results = {"seed": 20261110, "dtype_exact_examples": "float64",
           "directions": {"G": "latent z -> data x", "f": "data x -> latent z",
                          "density": "log p_X(x) = log p_Z(f(x)) + log|det J_f(x)|"}}

# 1. Length, orientation, probability mass, and point density.
z_interval = [0.2, 0.6]
uniform = []
for slope in (2.0, -2.0, 0.25):
    intercept = 1.0
    support = sorted([intercept, intercept + slope])
    x_interval = sorted([intercept + slope * q for q in z_interval])
    density = 1.0 / abs(slope)
    mass = (x_interval[1] - x_interval[0]) * density
    uniform.append({"slope": slope, "intercept": intercept,
                    "support_x": support, "density_x": density,
                    "z_interval": z_interval, "x_interval": x_interval,
                    "interval_mass": mass})
    check("uniform_mass_slope_" + str(slope), mass, 0.4)
    check("uniform_total_mass_slope_" + str(slope),
          (support[1] - support[0]) * density, 1.0)
results["uniform_change_of_variables"] = uniform

# 2. The lecture's 2D map: x=(z1+z2,2*z1). A negative determinant
# reverses orientation; its absolute value gives the area multiplier.
A = torch.tensor([[1., 1.], [2., 0.]], dtype=DT)
z = torch.tensor([0.2, -0.7], dtype=DT)
x = A @ z
Ainv = torch.linalg.inv(A)
detA = torch.linalg.det(A)
log_pz = log_standard(z)
log_px = log_pz - torch.log(torch.abs(detA))
linear = {"matrix_G": as_list(A), "matrix_f": as_list(Ainv),
          "z": as_list(z), "x": as_list(x), "recovered_z": as_list(Ainv @ x),
          "det_J_G": detA.item(), "det_J_f": torch.linalg.det(Ainv).item(),
          "log_p_z": log_pz.item(), "log_p_x": log_px.item(),
          "p_z": log_pz.exp().item(), "p_x": log_px.exp().item(),
          "uniform_square_area_z": 4, "uniform_parallelogram_area_x": 8,
          "uniform_density_z": 0.25, "uniform_density_x": 0.125}
check("linear_point", x, [-0.5, 0.4])
check("linear_inverse", Ainv @ x, z)
check("linear_negative_determinant", detA, -2)
check("linear_density_ratio", (log_px - log_pz).exp(), 0.5)
results["lecture_linear_map"] = linear

# 3. Two explicitly invertible nonlinear couplings, in generation direction.
# G1(z1,z2)=(z1,exp(log(2)*z1)*z2+3*z1).
# G2(h1,h2)=(exp(0.1*h2)*h1-h2,h2).
def G1(v):
    return torch.stack((v[0], torch.exp(math.log(2) * v[0]) * v[1] + 3 * v[0]))
def G1inv(v):
    return torch.stack((v[0], (v[1] - 3 * v[0]) * torch.exp(-math.log(2) * v[0])))
def G2(v):
    return torch.stack((torch.exp(0.1 * v[1]) * v[0] - v[1], v[1]))
def G2inv(v):
    return torch.stack(((v[0] + v[1]) * torch.exp(-0.1 * v[1]), v[1]))
z2 = torch.tensor([1., 2.], dtype=DT)
h, x2 = G1(z2), G2(G1(z2))
J1 = torch.autograd.functional.jacobian(G1, z2)
J2 = torch.autograd.functional.jacobian(G2, h)
Jall = torch.autograd.functional.jacobian(lambda v: G2(G1(v)), z2)
Jinverse = torch.autograd.functional.jacobian(lambda v: G1inv(G2inv(v)), x2)
logdets = [math.log(2) * z2[0].item(), 0.1 * h[1].item()]
logpx2 = log_standard(z2).item() - sum(logdets)
check("coupling_G1_point", h, [1, 7])
check("coupling_G1_jacobian", J1, [[1, 0], [4 * math.log(2) + 3, 2]])
check("coupling_G1_inverse", G1inv(h), z2)
check("composition_correct_inverse_order", G1inv(G2inv(x2)), z2)
check("composition_chain_rule", Jall, J2 @ J1)
check("composition_logdet_sum", torch.linalg.slogdet(Jall).logabsdet, sum(logdets))
check("inverse_jacobian_at_corresponding_point", Jinverse @ Jall, torch.eye(2, dtype=DT))
check("inverse_logdet_sign", torch.linalg.slogdet(Jinverse).logabsdet, -sum(logdets))
results["coupling_composition"] = {
    "z": as_list(z2), "after_G1": as_list(h), "after_G2": as_list(x2),
    "J_G1": as_list(J1), "J_G2_at_h": as_list(J2), "J_composition": as_list(Jall),
    "per_layer_generation_logdet": logdets,
    "generation_logdet_total": sum(logdets),
    "encoding_logdet_total": -sum(logdets), "log_p_z": log_standard(z2).item(),
    "log_p_x": logpx2, "p_x": math.exp(logpx2),
    "correct_inverse": as_list(G1inv(G2inv(x2))),
    "wrong_inverse_order_result": as_list(G2inv(G1inv(x2)))}

# 4. The scale-only exact MLE explains the opposing terms.
data = torch.tensor([-2., -1., 1., 2.], dtype=DT)
m2 = data.square().mean().item()
astar = 1 / math.sqrt(m2)
scales = [0.01, 0.1, astar, 1.0, 2.0]
scale_rows = []
for a in scales:
    v = torch.tensor(a, dtype=DT, requires_grad=True)
    base_nll = 0.5 * LOG2PI + 0.5 * (v * data).square().mean()
    volume_nll = -torch.log(v)
    loss = base_nll + volume_nll
    grad = torch.autograd.grad(loss, v)[0].item()
    check("scale_nll_gradient_" + str(a), grad, m2 * a - 1/a)
    scale_rows.append({"a": a, "encoded_z": as_list(v * data),
                       "base_nll": base_nll.item(), "negative_logdet": volume_nll.item(),
                       "total_nll": loss.item(), "derivative": grad,
                       "generator_standard_deviation": 1/a})
check("scale_optimum_encoded_second_moment", (astar * data).square().mean(), 1)
results["scale_mle"] = {"data": as_list(data), "mean_x2": m2, "optimal_a": astar,
                       "rows": scale_rows, "optimal_generator_variance": 1/(astar*astar)}

# 5. Invertible 1x1 convolution: one matrix per spatial position.
W = torch.tensor([[2., 1.], [1., 1.]], dtype=DT)
image = torch.arange(12, dtype=DT).reshape(2, 3, 2) / 10
mapped = torch.einsum("oi,hwi->hwo", W, image)
restored = torch.einsum("oi,hwi->hwo", torch.linalg.inv(W), mapped)
# Use a second matrix with det=2 to make the spatial multiplier visible.
W2 = torch.tensor([[2., 1.], [0., 1.]], dtype=DT)
flat_J = torch.kron(torch.eye(6, dtype=DT), W2)
pixel_logdet = torch.linalg.slogdet(W2).logabsdet.item()
check("one_by_one_inverse", restored, image)
check("one_by_one_whole_image_logdet", torch.linalg.slogdet(flat_J).logabsdet, 6 * pixel_logdet)
check("one_by_one_whole_image_determinant", torch.linalg.det(flat_J), 64)
results["invertible_1x1"] = {"height": 2, "width": 3, "channels": 2,
    "mixing_matrix": as_list(W), "first_pixel_input": as_list(image[0, 0]),
    "first_pixel_output": as_list(mapped[0, 0]),
    "counted_matrix": as_list(W2), "per_pixel_det": 2,
    "whole_image_jacobian_shape": list(flat_J.shape), "whole_image_det": 64,
    "whole_image_logdet": 6 * pixel_logdet}

# 6. Squeezing is a permutation, with the same number of scalar coordinates.
arr = torch.arange(16).reshape(1, 4, 4)
squeezed = arr.reshape(1, 2, 2, 2, 2).permute(0, 2, 4, 1, 3).reshape(4, 2, 2)
restored_arr = squeezed.reshape(1, 2, 2, 2, 2).permute(0, 3, 1, 4, 2).reshape(1, 4, 4)
check("squeeze_inverse", restored_arr, arr)
results["squeeze"] = {"input_chw": list(arr.shape), "output_chw": list(squeezed.shape),
                     "input": as_list(arr), "output": as_list(squeezed),
                     "scalar_count": 16, "log_abs_det": 0}

# 7. One-bit dequantization example; y=(k+u)/2, k in {0,1}, u uniform(0,1).
# Continuous p(y)=2*y on [0,1]. True bin probabilities are 1/4 and 3/4.
# Jensen: E_u[log p((k+u)/2)] - log2 <= log P(k).
def primitive_y_log_2y(y):
    return 0.0 if y == 0 else y * math.log(2*y) - y
dequant = []
for k in [0, 1]:
    lo, hi = k/2, (k+1)/2
    P = hi*hi - lo*lo
    expected_log_density = 2 * (primitive_y_log_2y(hi) - primitive_y_log_2y(lo))
    lower_bound = expected_log_density - math.log(2)
    gap = math.log(P) - lower_bound
    check("dequant_gap_nonnegative_bin_" + str(k), float(gap >= 0), 1)
    dequant.append({"integer_bin": k, "interval": [lo, hi], "probability": P,
                    "true_log_probability": math.log(P),
                    "expected_log_density": expected_log_density,
                    "uniform_dequant_log_probability_bound": lower_bound,
                    "gap": gap})
check("dequant_bin_total_probability", sum(r["probability"] for r in dequant), 1)
results["dequantization"] = {"continuous_density": "p(y)=2y on [0,1]", "bins": dequant}

# 8. A reproducible maximum-likelihood experiment, separate train/heldout draws.
# The target generator is x1=u, x2=0.5*v+0.4*(u^2-1), u,v iid N(0,1).
# Its determinant is 0.5 and its inverse gives the oracle density.
def target_G(z):
    return torch.stack((z[:, 0], 0.5*z[:, 1] + 0.4*(z[:, 0].square()-1)), dim=1)
def target_f(x):
    return torch.stack((x[:, 0], 2*(x[:, 1]-0.4*(x[:, 0].square()-1))), dim=1)
def oracle_logp(x):
    return log_standard(target_f(x)) + math.log(2)

class Coupling(nn.Module):
    def __init__(self, condition_index):
        super().__init__()
        self.condition_index = condition_index
        self.net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(),
                                 nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def transform(self, v, inverse=False):
        i, j = self.condition_index, 1-self.condition_index
        a = v[:, i:i+1]
        raw_s, shift = self.net(a).split(1, dim=1)
        s = 1.2 * torch.tanh(raw_s)
        b = (v[:, j:j+1]-shift)*torch.exp(-s) if inverse else v[:, j:j+1]*torch.exp(s)+shift
        out = torch.cat((a, b), dim=1) if i == 0 else torch.cat((b, a), dim=1)
        return out, (-s if inverse else s).squeeze(1)

class TinyFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Coupling(i % 2) for i in range(4)])
    def encode(self, x):
        z, total = x, torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        for layer in self.layers:
            z, ld = layer.transform(z)
            total = total + ld
        return z, total
    def decode(self, z):
        x, total = z, torch.zeros(z.shape[0], dtype=z.dtype, device=z.device)
        for layer in reversed(self.layers):
            x, ld = layer.transform(x, inverse=True)
            total = total + ld
        return x, total
    def log_prob(self, x):
        z, ld = self.encode(x)
        return log_standard(z) + ld

rng = torch.Generator().manual_seed(20261110)
train = target_G(torch.randn(8192, 2, generator=rng))
heldout = target_G(torch.randn(8192, 2, generator=rng))
sampling_z = torch.randn(8192, 2, generator=rng)
model = TinyFlow()
opt = torch.optim.Adam(model.parameters(), lr=0.001)
history = []
with torch.no_grad():
    before = -model.log_prob(heldout).mean().item()
    oracle = -oracle_logp(heldout).mean().item()
    history.append({"step": 0, "train_nll": -model.log_prob(train).mean().item(), "heldout_nll": before})
started = time.perf_counter()
for step in range(1, 2501):
    inds = torch.randint(len(train), (256,), generator=rng)
    loss = -model.log_prob(train[inds]).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 250 == 0:
        with torch.no_grad():
            row = {"step": step, "train_nll": -model.log_prob(train).mean().item(),
                   "heldout_nll": -model.log_prob(heldout).mean().item()}
            history.append(row)
            print(json.dumps({"phase": "training", **row}), flush=True)
elapsed = time.perf_counter() - started
with torch.no_grad():
    after = -model.log_prob(heldout).mean().item()
    encoded, encoded_ld = model.encode(heldout)
    samples, sample_ld = model.decode(sampling_z)
    recovered, recovery_ld = model.decode(encoded)
    training_results = {
        "target_generator": "x1=u; x2=0.5*v+0.4*(u^2-1); (u,v)~N(0,I)",
        "target_covariance": [[1,0],[0,0.57]], "target_mean": [0,0],
        "target_entropy_nats": LOG2PI+1-math.log(2),
        "data": {"train_count": 8192, "heldout_count": 8192, "draws": "disjoint sequential seeded Gaussian draws"},
        "architecture": {"coupling_layers": 4, "condition_indices": [0,1,0,1],
                         "subnet": "1 -> 32 tanh -> 32 tanh -> 2",
                         "log_scale": "1.2*tanh(raw_s)", "parameter_count": sum(p.numel() for p in model.parameters()),
                         "identity_initialization": "last linear weights and bias are zero"},
        "optimizer": {"name": "Adam", "learning_rate": 0.001, "batch_size": 256, "steps": 2500},
        "elapsed_seconds": elapsed, "history": history,
        "heldout_nll_before": before, "heldout_nll_after": after,
        "oracle_heldout_nll": oracle, "model_minus_oracle_heldout_nll": after-oracle,
        "heldout_encoded_mean": as_list(encoded.mean(0)),
        "heldout_encoded_covariance": as_list(torch.cov(encoded.T)),
        "generated_mean": as_list(samples.mean(0)),
        "generated_covariance": as_list(torch.cov(samples.T)),
        "heldout_roundtrip_max_abs_error": (recovered-heldout).abs().max().item(),
        "forward_reverse_logdet_max_abs_error": (encoded_ld+recovery_ld).abs().max().item()}
check("trained_heldout_nll_improved_by_over_0.2", float(after < before-0.2), 1)
check("trained_roundtrip_float32", (recovered-heldout).abs().max().item(), 0, atol=2e-5)
check("trained_logdet_roundtrip_float32", (encoded_ld+recovery_ld).abs().max().item(), 0, atol=1e-5)
# Independent full Jacobians and inverse identities, evaluated in float64.
test_model = copy.deepcopy(model).double()
probe_rows = []
for point in [[0.2,-0.3], [1.1,0.7], [-1.5,0.4]]:
    v = torch.tensor(point, dtype=DT)
    J = torch.autograd.functional.jacobian(lambda u: test_model.encode(u[None])[0][0], v)
    enc, enc_ld = test_model.encode(v[None])
    dec, dec_ld = test_model.decode(enc)
    full_ld = torch.linalg.slogdet(J).logabsdet.item()
    check("trained_full_jacobian_" + str(point), full_ld, enc_ld.item(), atol=1e-10)
    check("trained_inverse_double_" + str(point), dec[0], v, atol=1e-10)
    lp = test_model.log_prob(v[None]).item()
    gen_lp = log_standard(enc[0]).item()-dec_ld.item()
    check("trained_density_both_directions_" + str(point), lp, gen_lp, atol=1e-10)
    probe_rows.append({"x": point, "z": as_list(enc[0]), "J_f": as_list(J),
                      "sum_layer_encoding_logdet": enc_ld.item(), "full_jacobian_logdet": full_ld,
                      "log_p_x": lp, "p_x": math.exp(lp)})
training_results["independent_jacobian_probes"] = probe_rows
results["tiny_training"] = training_results
torch.save({"state_dict": model.state_dict(), "seed": 20261110,
            "architecture": training_results["architecture"]}, OUT / "model.pt")

# Figures use computed values; no generated or retouched source images.
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
for ax, M, title in [(axes[0], np.eye(2), "Latent square: area 4, density 1/4"),
                      (axes[1], A.numpy(), "Mapped region: area 8, density 1/8")]:
    for val in np.linspace(-1,1,9):
        for line in [np.array([[val,val],[-1,1]]),np.array([[-1,1],[val,val]])]:
            q=M@line
            ax.plot(q[0],q[1],color="#3f76ab",alpha=.65,lw=1)
    corners=M@np.array([[-1,1,1,-1,-1],[-1,-1,1,1,-1]])
    ax.fill(corners[0],corners[1],color="#87b6d8",alpha=.18)
    ax.set_aspect("equal"); ax.set_title(title);ax.set_xlabel("coordinate 1");ax.set_ylabel("coordinate 2")
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2)
fig.savefig(FIG / "density-area.png",dpi=160);plt.close(fig)

grid=np.linspace(.025,2,500)
base=.5*LOG2PI+.5*m2*grid**2
vol=-np.log(grid)
fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
ax.plot(grid,base,label="Gaussian base term",color="#3776aa")
ax.plot(grid,vol,label="-log(a): volume term",color="#d28735")
ax.plot(grid,base+vol,label="Total negative log-likelihood",color="#337c48",lw=2.3)
ax.axvline(astar,color="#777",ls="--",label="Best a = 1/sqrt(2.5)")
ax.set(xlabel="Encoding scale a in z = a*x",ylabel="Mean loss (nats)",ylim=(-1,7))
ax.legend(loc="upper left")
fig.savefig(FIG / "scale-mle.png",dpi=160);plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
for ax,points,title in [(axes[0,0],heldout[:1800],"Held-out target data"),
                         (axes[0,1],encoded[:1800],"Encoded data f(x)"),
                         (axes[1,0],samples[:1800],"Generated samples G(z)")]:
    p=points.detach().numpy()
    ax.scatter(p[:,0],p[:,1],s=4,alpha=.3,color="#426fa3")
    ax.set_title(title);ax.set_xlabel("coordinate 1");ax.set_ylabel("coordinate 2")
    ax.set_xlim(-3.5,3.5);ax.set_ylim(-2.8,4.5 if title!="Encoded data f(x)" else 3.5)
ax=axes[1,1]
ax.plot([r["step"] for r in history],[r["train_nll"] for r in history],label="Train NLL")
ax.plot([r["step"] for r in history],[r["heldout_nll"] for r in history],label="Held-out NLL")
ax.axhline(oracle,color="#555",ls="--",label="Oracle on same held-out data")
ax.set(xlabel="Optimizer step",ylabel="Mean negative log density (nats)",title="Exact likelihood during training")
ax.legend(fontsize=9)
fig.savefig(FIG / "tiny-flow-training.png",dpi=150);plt.close(fig)

results["checks"] = checks
results["check_summary"] = {"passed": sum(c["passed"] for c in checks), "total": len(checks)}
results["artifacts"] = {"figures": [str(p.relative_to(ROOT)).replace("\\","/") for p in sorted(FIG.glob("*.png"))],
                        "checkpoint": "experiments/output/normalizing-flow/model.pt",
                        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT / "results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"phase":"complete", "checks":results["check_summary"],
                  "heldout_before":before,"heldout_after":after,"oracle":oracle,
                  "output":"experiments/output/normalizing-flow/results.json"}),flush=True)
