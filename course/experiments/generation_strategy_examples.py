"""Reproducible numerical examples for the 2025 generation-strategy lessons.
Run with .qa/torch-env/Scripts/python.exe experiments/generation_strategy_examples.py
"""
from pathlib import Path
import itertools
import json
import math
import hashlib
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/generation-strategy"
FIG = ROOT / "assets/experiments/generation-strategy"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
checks = []

def check(name, actual, expected, atol=1e-10):
    ok = bool(np.allclose(actual, expected, atol=atol, rtol=1e-10))
    checks.append({"name": name, "passed": ok})
    if not ok:
        raise AssertionError(f"{name}: {actual} != {expected}")

def native(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)

results = {
    "source_video": "ccqCDD9LqCA",
    "seed": 20261110,
    "scope": "Independent teaching examples; measurements specify their units and assumptions."
}
# Count payload values, fixed-width indices, and model calls separately.
raw_bytes = 256 * 256 * 3
grid8 = (256 // 8) ** 2
grid16 = (256 // 16) ** 2
k = 8192
index_bits = math.ceil(math.log2(k))
results["representation_budget"] = {
    "raw_rgb_uint8_bytes": raw_bytes,
    "stride8_tokens": grid8,
    "stride8_fixed_index_bytes": grid8 * index_bits // 8,
    "stride8_raw_to_index_ratio": raw_bytes / (grid8 * index_bits / 8),
    "stride16_tokens": grid16,
    "stride16_fixed_index_bytes": grid16 * index_bits // 8,
    "continuous_256_by_16_fp16_bytes": 256 * 16 * 2,
    "same_length_continuous_to_index_byte_ratio": (256 * 16 * 2) / (256 * 13 / 8),
    "video_16_frames_rgb_scalars": 16 * 256 * 256 * 3,
    "video_temporal2_spatial16_tokens": (16 // 2) * 16 * 16,
    "audio_pcm_16khz_16bit_bps": 16000 * 16,
    "audio_50hz_k200_one_codebook_bps": 50 * math.ceil(math.log2(200)),
    "audio_50hz_k200_two_codebooks_bps": 2 * 50 * math.ceil(math.log2(200)),
    "nextstep_latent_shape": [32, 32, 16],
    "nextstep_grouped_shape": [16, 16, 64],
    "payload_note": "Indices only; shared codebook, decoder, headers and entropy coding are separate."
}
check("stride8_payload_bytes", grid8 * index_bits // 8, 1664)
check("space_to_depth_preserves_values", 32 * 32 * 16, 16 * 16 * 64)
check("16bit_number_of_levels", 2 ** 16, 65536)

# VQ uses a straight-through gradient estimator. The forward map is discrete.
z = torch.tensor([1.2, .7], dtype=torch.float64, requires_grad=True)
e = torch.tensor([1., 1.], dtype=torch.float64, requires_grad=True)
target = torch.tensor([1.5, .5], dtype=torch.float64)
beta = .25
zq = z + (e - z).detach()
lrec = ((zq - target) ** 2).sum()
lbook = ((z.detach() - e) ** 2).sum()
lcommit = beta * ((z - e.detach()) ** 2).sum()
loss = lrec + lbook + lcommit
loss.backward()
results["vq_gradient"] = {
    "encoder_z": z.detach().tolist(), "selected_embedding": e.detach().tolist(),
    "target": target.tolist(), "beta": beta, "reduction": "sum of squared coordinates",
    "forward_zq": zq.detach().tolist(), "reconstruction": lrec.item(),
    "codebook": lbook.item(), "commitment": lcommit.item(), "total": loss.item(),
    "encoder_estimated_gradient": z.grad.tolist(), "embedding_gradient": e.grad.tolist()
}
check("vq_reconstruction", lrec.item(), .5)
check("vq_dictionary", lbook.item(), .13)
check("vq_commitment", lcommit.item(), .0325)
check("vq_total", loss.item(), .6625)
check("vq_encoder_estimator", z.grad.numpy(), [-.9, .85])
check("vq_dictionary_gradient", e.grad.numpy(), [-.4, .6])

residual = np.array([1.2, .7])
codebooks = [
    np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]]),
    np.array([[0., 0.], [.25, -.25], [-.25, .25], [.25, .25]])
]
rvq = []
reconstruction = np.zeros(2)
for stage, book in enumerate(codebooks, 1):
    distances = ((book - residual) ** 2).sum(axis=1)
    index = int(distances.argmin())
    chosen = book[index]
    residual = residual - chosen
    reconstruction = reconstruction + chosen
    rvq.append({"stage": stage, "index_zero_based": index, "chosen": chosen,
                "residual": residual.copy(), "reconstruction": reconstruction.copy(),
                "squared_error": float(residual @ residual)})
results["rvq"] = rvq
check("rvq_second_error", rvq[-1]["squared_error"], .005)

# Circular shift: the magnitude DFT is exactly invariant, while sample MSE changes.
n = np.arange(256)
wave = np.sin(2 * np.pi * 1000 * n / 16000) + .4 * np.sin(2 * np.pi * 3000 * n / 16000)
shifted = np.roll(wave, 1)
sample_mse = float(np.mean((wave - shifted) ** 2))
spectrum_error = float(np.max(np.abs(np.abs(np.fft.rfft(wave)) - np.abs(np.fft.rfft(shifted)))))
results["waveform_shift"] = {
    "sample_rate": 16000, "shift_samples": 1, "shift_seconds": 1 / 16000,
    "boundary": "circular / periodic", "sample_mse": sample_mse,
    "maximum_dft_magnitude_difference": spectrum_error
}
check("circular_shift_dft_magnitude", spectrum_error, 0, atol=1e-10)
paired_original = np.array([-1., 1.])
paired_swapped = -paired_original
results["reconstruction_objectives"] = {
    "original": paired_original, "swapped_reconstruction": paired_swapped,
    "paired_mse": float(np.mean((paired_original - paired_swapped) ** 2)),
    "absolute_feature_mse": float(np.mean((abs(paired_original) - abs(paired_swapped)) ** 2)),
    "same_unconditional_empirical_distribution": bool(np.array_equal(np.sort(paired_original), np.sort(paired_swapped)))
}
check("paired_swap_mse", results["reconstruction_objectives"]["paired_mse"], 4)

# Every permutation gives a valid chain-rule factorization of the same joint.
states = list(itertools.product([0, 1], repeat=3))
joint = dict(zip(states, [.3, .1, .05, .05, .05, .05, .1, .3]))
check("joint_sums_one", sum(joint.values()), 1)
def mass(evidence):
    return sum(p for state, p in joint.items() if all(state[i] == x for i, x in evidence.items()))
order_rows = []
for order in itertools.permutations(range(3)):
    rebuilt = {}
    example = []
    for state in states:
        evidence = {}
        product = 1.
        factors = []
        for i in order:
            denominator = mass(evidence)
            evidence[i] = state[i]
            conditional = mass(evidence) / denominator
            product *= conditional
            factors.append(conditional)
        rebuilt[state] = product
        if state == (0, 0, 1):
            example = factors
    error = max(abs(rebuilt[s] - joint[s]) for s in states)
    check("chain_rule_" + "".join(map(str, order)), error, 0)
    order_rows.append({"order_zero_based": order, "max_absolute_error": error,
                       "001_conditional_factors": example, "001_product": rebuilt[(0, 0, 1)]})
results["autoregressive_order"] = {
    "joint": [{"state": list(s), "probability": p} for s, p in joint.items()],
    "orders": order_rows,
    "joint_entropy_nats": -sum(p * math.log(p) for p in joint.values())
}

prob = np.array([[.2, .3, .5], [.1, .8, .1], [.7, .2, .1], [.3, .2, .5]])
labels = np.array([2, 1, 0, 2])
mask = np.array([True, False, True, False])
per_position = -np.log(prob[np.arange(4), labels])
masked_loss = float(per_position[mask].mean())
results["masked_loss"] = {"probabilities": prob, "labels": labels, "masked": mask,
                           "per_position_ce": per_position, "masked_mean": masked_loss}
check("masked_only_average", masked_loss, -math.log(.35) / 2)
schedule = [{"round": r, "remaining_masked": int(math.floor(256 * math.cos(math.pi * r / 16) + 1e-12))}
            for r in range(9)]
for row in schedule:
    row["committed"] = 256 - row["remaining_masked"]
results["masked_cosine_schedule"] = {"tokens": 256, "rounds": 8, "schedule": schedule,
    "rounding": "floor(256*cos(pi*r/(2*8))); known tokens remain fixed in this teaching schedule"}
check("mask_final_zero", schedule[-1]["remaining_masked"], 0)
check("mask_monotone", all(a["remaining_masked"] >= b["remaining_masked"] for a, b in zip(schedule, schedule[1:])), True)


confidence = np.array([.9,.6,.5,.6,.8,.5,.7,.5,.6])
selected_positions = np.argsort(-confidence, kind="stable")[:3]
results["confidence_example"] = {"scores":confidence, "kept_one_based":selected_positions+1}
check("confidence_top_three",selected_positions+1,[1,5,7])

paired_joint = {(0, 0): .5, (1, 1): .5}
first = {a: sum(p for (x, _), p in paired_joint.items() if x == a) for a in [0, 1]}
second = {b: sum(p for (_, y), p in paired_joint.items() if y == b) for b in [0, 1]}
independent = {(a, b): first[a] * second[b] for a in first for b in second}
conditional = {a: {b: paired_joint.get((a, b), 0) / first[a] for b in second} for a in first}
refilled = {(a, b): first[a] * conditional[a][b] for a in first for b in second}
results["parallel_coordination"] = {
    "target_joint": [{"pattern": list(s), "p": p} for s, p in paired_joint.items()],
    "independent_valid_probability": sum(p for s, p in independent.items() if s in paired_joint),
    "conditionals_second_given_first": conditional,
    "refilled_valid_probability": sum(p for s, p in refilled.items() if s in paired_joint)
}
check("parallel_valid_mass", results["parallel_coordination"]["independent_valid_probability"], .5)
check("conditional_valid_mass", results["parallel_coordination"]["refilled_valid_probability"], 1)

var_scales = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16]
flow_scales = [1, 2, 4, 8, 16]
results["multiscale_and_cost"] = {
    "var_side_lengths": var_scales, "var_total_indices": sum(s * s for s in var_scales),
    "var_sequential_scale_calls": len(var_scales),
    "flowar_side_lengths": flow_scales, "flowar_total_latent_positions": sum(s * s for s in flow_scales),
    "cached_ar_attention_pairs_256": sum(range(1, 257)),
    "eight_full_256_by_256_attention_pairs": 8 * 256 * 256,
    "attention_pair_ratio": (8 * 256 * 256) / sum(range(1, 257)),
    "cost_note": "Counts token-pair scores only, excluding projections/MLP; no wall-clock claim."
}
check("var_indices", sum(s*s for s in var_scales), 680)
check("flowar_positions", sum(s*s for s in flow_scales), 341)


fine_map = np.array([[0.,2.],[2.,4.]])
shared_book = np.array([-2.,0.,2.,4.])
coarse_value = fine_map.mean()
coarse_index = int(np.argmin((shared_book-coarse_value)**2))
upsampled = np.full_like(fine_map,shared_book[coarse_index])
residual_map = fine_map-upsampled
fine_indices = ((residual_map[:,:,None]-shared_book[None,None,:])**2).argmin(axis=-1)
fine_values = shared_book[fine_indices]
results["multiscale_residual_toy"] = {
    "target":fine_map,"shared_codebook":shared_book,"coarse_index_zero_based":coarse_index,
    "upsampled_coarse":upsampled,"residual_target":residual_map,
    "fine_indices_zero_based":fine_indices,"reconstruction":upsampled+fine_values,
    "total_indices":1+fine_map.size,"sequential_scale_calls":2,
    "assumptions":"Mean downsampling; nearest-neighbor upsampling; identity scale convolutions."
}
check("multiscale_residual_reconstruction",upsampled+fine_values,fine_map)

targets = np.array([-2., 2.])
rows = [{"prediction": a, "mse": float(np.mean((targets - a) ** 2))} for a in [-2., -1., 0., 1., 2.]]
results["continuous_conditional_mean"] = {"targets": targets, "rows": rows,
    "minimizer": float(targets.mean()), "minimum_mse": float(targets.var())}
check("conditional_mean_loss", targets.var(), 4)
chol = np.array([[2., 0.], [.5, .75]])
cov = chol @ chol.T
results["gaussian_parameterization"] = {
    "cholesky": chol, "covariance": cov, "eigenvalues": np.linalg.eigvalsh(cov),
    "d10_mean_plus_raw_matrix": 10 + 100,
    "d10_mean_plus_cholesky": 10 + 10 * 11 // 2
}
check("covariance_positive_definite", bool((np.linalg.eigvalsh(cov) > 0).all()), True)

# A tiny conditioned velocity head: the training gradient reaches the context model.
phi = torch.tensor(.7, dtype=torch.float64, requires_grad=True)
a = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
prefix = torch.tensor(2., dtype=torch.float64)
xt, time, target_velocity = .4, .25, 1.5
context = phi * prefix
prediction = a * context + .3 * xt - .2 * time
head_loss = .5 * (prediction - target_velocity) ** 2
head_loss.backward()
def scalar_loss(p, h):
    return .5 * (h * (p * 2.) + .3 * xt - .2 * time - target_velocity) ** 2
eps = 1e-6
fd_phi = (scalar_loss(.7 + eps, 1.2) - scalar_loss(.7 - eps, 1.2)) / (2 * eps)
fd_a = (scalar_loss(.7, 1.2 + eps) - scalar_loss(.7, 1.2 - eps)) / (2 * eps)
results["generation_head_gradient"] = {"phi": .7, "head_a": 1.2, "prefix": 2.,
    "context": context.item(), "prediction": prediction.item(), "target_velocity": target_velocity,
    "half_squared_loss": head_loss.item(), "context_model_gradient": phi.grad.item(),
    "head_gradient": a.grad.item(), "finite_difference_phi": fd_phi, "finite_difference_a": fd_a}
check("head_backprop_context", phi.grad.item(), fd_phi, atol=1e-9)
check("head_backprop_head", a.grad.item(), fd_a, atol=1e-9)
results["nested_loop_compute"] = {
    "tokens": 256, "inner_steps": 20, "backbone_cost_units": 100, "head_cost_units": 1,
    "repeat_full_backbone": 256 * 20 * 100,
    "fixed_context_plus_small_head": 256 * (100 + 20 * 1),
    "ratio": (20 * 100) / (100 + 20 * 1),
    "note": "Illustrative fixed costs; actual latency also depends on batch size, caching and hardware."
}

# Standalone charts keep all axes/conditions explicit.
plt.rcParams.update({"font.size": 11})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
axes[0].plot(n[:48] / 16, wave[:48], label="original")
axes[0].plot(n[:48] / 16, shifted[:48], "--", label="one-sample circular shift")
axes[0].set(xlabel="Time (ms)", ylabel="Amplitude", title="Waveform: same periodic shape, shifted")
axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.18), fontsize=8)
f = np.fft.rfftfreq(256, 1 / 16000)
axes[1].plot(f, abs(np.fft.rfft(wave)), label="original magnitude")
axes[1].plot(f, abs(np.fft.rfft(shifted)), "--", label="shifted magnitude")
axes[1].set(xlabel="Frequency (Hz)", ylabel="DFT magnitude", title=f"Sample MSE = {sample_mse:.6f}")
axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.18), fontsize=8)
fig.savefig(FIG / "waveform-shift.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
grid = np.linspace(-3, 3, 301)
axes[0].plot(grid, grid ** 2 + 4, color="#4754aa")
axes[0].scatter([0], [4], color="#a2743f")
axes[0].set(xlabel="Single predicted value a", ylabel="Expected squared loss", title="Targets -2 and +2, each with probability 1/2")
axes[1].bar([-2, 2], [.5, .5], width=.35, color="#4754aa", label="target outcomes")
axes[1].axvline(0, color="#a2743f", label="MSE point estimate")
axes[1].set(xlabel="Value", ylabel="Probability mass", ylim=(0, .65), title="Sampling keeps the two alternatives")
axes[1].legend(fontsize=9)
fig.savefig(FIG / "conditional-mean.png", dpi=150)
plt.close(fig)

results["checks"] = checks
results["all_checks_passed"] = all(c["passed"] for c in checks)
results["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=native) + "\n", encoding="utf-8")
print(json.dumps({"output": str(OUT / "results.json"), "checks": len(checks), "passed": results["all_checks_passed"]}))
