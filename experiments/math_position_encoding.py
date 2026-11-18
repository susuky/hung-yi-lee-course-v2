"""Small, deterministic calculations for position-encoding and long-context.
Run from the project root: .venv\\Scripts\\python.exe experiments\\math_position_encoding.py
Only NumPy is required; Matplotlib creates the two supplementary diagrams.
The examples use float64, fixed inputs, and explicitly stated small attention models.
"""
from pathlib import Path
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/math-position-encoding"
OUT.mkdir(parents=True, exist_ok=True)

def softmax(x, axis=-1):
    x = np.asarray(x, dtype=np.float64)
    z = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return z / np.sum(z, axis=axis, keepdims=True)

def rotation(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]], dtype=np.float64)

def frequencies(d, base=10000.0):
    assert d % 2 == 0 and d > 0
    return base ** (-2 * np.arange(d // 2, dtype=np.float64) / d)

def rope(x, positions, omega):
    """Rows are token vectors; adjacent coordinates are paired."""
    x = np.asarray(x, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64).reshape(-1)
    omega = np.asarray(omega, dtype=np.float64)
    assert x.shape == (len(positions), 2 * len(omega))
    a = positions[:, None] * omega[None, :]
    c, s = np.cos(a), np.sin(a)
    y = np.empty_like(x)
    y[:, 0::2] = x[:, 0::2] * c - x[:, 1::2] * s
    y[:, 1::2] = x[:, 0::2] * s + x[:, 1::2] * c
    return y

def sinusoidal(position, omega):
    a = position * np.asarray(omega, dtype=np.float64)
    y = np.empty(2 * len(a), dtype=np.float64)
    y[0::2], y[1::2] = np.sin(a), np.cos(a)
    return y

def plain_attention(x, causal=False):
    # W_Q=W_K=W_V=I, no residual, norm, MLP or output projection.
    a = x @ x.T / np.sqrt(x.shape[1])
    if causal:
        a = np.where(np.tril(np.ones(a.shape, dtype=bool)), a, -np.inf)
    return softmax(a) @ x

def causal_mean(x):
    # Q=K=0, so softmax is uniform over each allowed prefix; V=x.
    return np.cumsum(x, axis=0) / np.arange(1, len(x) + 1)[:, None]

def prefill(x, omega, layers=2):
    """Residual attention stack: h_next=h+softmax(Rq Rk^T/sqrt(d)) h.
    Identity Q/K/V/output projections; no normalization or MLP.
    Each cache stores raw K, rotated K, V, and the position IDs.
    """
    h = np.array(x, dtype=np.float64, copy=True)
    pos = np.arange(len(h), dtype=np.float64)
    caches, layer_outputs = [], []
    for _ in range(layers):
        q, k, v = h.copy(), h.copy(), h.copy()
        qr, kr = rope(q, pos, omega), rope(k, pos, omega)
        a = qr @ kr.T / np.sqrt(h.shape[1])
        a = np.where(np.tril(np.ones(a.shape, dtype=bool)), a, -np.inf)
        caches.append({"raw_k": k, "rot_k": kr, "v": v, "positions": pos.copy()})
        h = h + softmax(a) @ v
        layer_outputs.append(h.copy())
    return h, caches, layer_outputs

def decode_one(new_x, caches, omega, rerotate_old_keys):
    """Decode one extra token. Values and layerwise raw K remain cached."""
    h = np.asarray(new_x, dtype=np.float64).reshape(1, -1)
    layer_outputs = []
    for cache in caches:
        new_pos = np.array([len(cache["positions"])], dtype=np.float64)
        qr, kr = rope(h, new_pos, omega), rope(h, new_pos, omega)
        old_k = (rope(cache["raw_k"], cache["positions"], omega)
                 if rerotate_old_keys else cache["rot_k"])
        all_k = np.concatenate([old_k, kr], axis=0)
        all_v = np.concatenate([cache["v"], h], axis=0)
        h = h + softmax(qr @ all_k.T / np.sqrt(h.shape[1])) @ all_v
        layer_outputs.append(h[0].copy())
    return h[0], layer_outputs

def to_json(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)

results = {}

# 1. A full attention layer is permutation-equivariant.
x = np.array([[1., 0.], [0., 1.], [1., 1.], [2., -1.]])
perm = np.array([2, 1, 0, 3])
y, yp = plain_attention(x), plain_attention(x[perm])
err = float(np.max(np.abs(yp - y[perm])))
assert err < 1e-12
results["permutation"] = {
    "inputs": x, "permutation": perm, "outputs": y, "permuted_outputs": yp,
    "equivariance_max_error": err, "fixed_last_output": y[-1],
    "fixed_last_output_after_swap": yp[-1],
}

# 2. Sinusoidal coordinates use [sin,cos], so the shift matrix has +sin top-right.
omega = np.array([math.pi / 6])
p1, p3 = sinusoidal(1, omega), sinusoidal(3, omega)
shift = rotation(-2 * omega[0])
assert np.allclose(shift @ p1, p3, atol=1e-12)
d8 = frequencies(8)
d128 = frequencies(128)
results["sinusoidal"] = {
    "toy_frequency": omega, "p1": p1, "shift_by_2": shift, "p3": p3,
    "shift_result": shift @ p1,
    "d8_frequencies": d8, "d8_position_1": sinusoidal(1, d8),
    "d128_periods_for_pairs_0_32_63": 2 * math.pi / d128[[0, 32, 63]],
}

# 3. Absolute input addition has content-position cross terms.
a, b = np.array([1., 0.]), np.array([0., 1.])
op = np.array([math.pi / 2])
addition = []
for m, n in [(0, 1), (1, 2)]:
    pm, pn = sinusoidal(m, op), sinusoidal(n, op)
    terms = [a @ b, a @ pn, pm @ b, pm @ pn]
    total = float((a + pm) @ (b + pn))
    assert np.isclose(sum(terms), total)
    addition.append({"positions": [m, n], "four_terms": terms, "score": total})
assert np.allclose([z["score"] for z in addition], [2, 0], atol=1e-12)
results["absolute_four_terms"] = addition

# 4. The ALiBi slope is selected to give exact geometric weights.
distance = np.array([2., 1., 0.])
base_logits = np.ones(3)
biased = base_logits - math.log(2) * distance
weights = softmax(biased)
far_content = base_logits + np.array([math.log(8), 0., 0.])
far_weights = softmax(far_content - math.log(2) * distance)
assert np.allclose(weights, np.array([1, 2, 4]) / 7)
assert np.allclose(far_weights, np.array([4, 1, 2]) / 7)
results["alibi"] = {
    "distances": distance, "slope": math.log(2), "logits": biased,
    "weights": weights, "values": [10, 20, 30], "weighted_value": weights @ [10, 20, 30],
    "far_key_extra_content_logit": math.log(8), "far_key_weights": far_weights,
}

# 5. RoPE: hand-computable general q,k, a common position shift, and norm preservation.
q, k = np.array([1., 2.]), np.array([3., 1.])
theta, m, n = math.pi / 6, 3, 1
qr, kr = rotation(m * theta) @ q, rotation(n * theta) @ k
delta = m - n
expanded = (q @ k) * math.cos(delta * theta) + (q[0]*k[1]-q[1]*k[0])*math.sin(delta*theta)
shifted_score = (rotation((m+100)*theta) @ q) @ (rotation((n+100)*theta) @ k)
assert np.allclose([qr @ kr, expanded, shifted_score], (5 - 5*math.sqrt(3))/2)
assert np.isclose(np.linalg.norm(qr), np.linalg.norm(q))
assert np.isclose(np.linalg.norm(kr), np.linalg.norm(k))
results["rope_hand"] = {
    "q": q, "k": k, "theta": theta, "query_position": m, "key_position": n,
    "rotated_q": qr, "rotated_k": kr, "score": qr @ kr,
    "expanded_score": expanded, "common_shift_100_score": shifted_score,
    "query_norm": np.linalg.norm(q), "rotated_query_norm": np.linalg.norm(qr),
}
results["rope_nonmonotonic"] = {
    "theta": 1.0, "q_and_k": [1, 0], "distances": [0, 3, 6],
    "scores": np.cos([0, 3, 6]),
}
lag, theta_peak = 2, math.pi / 3
peak_k = np.array([1., 0.])
peak_q = rotation(-lag * theta_peak) @ peak_k
lags = np.arange(5)
peak_scores = np.array([peak_q @ rotation(-r * theta_peak) @ peak_k for r in lags])
assert np.argmax(peak_scores) == lag
results["rope_target_lag"] = {
    "q": peak_q, "k": peak_k, "theta": theta_peak, "distances": lags,
    "scores": peak_scores, "weights_over_these_five_keys": softmax(peak_scores),
}
results["softmax_candidates"] = {
    "old_logits": [math.log(3), 0], "old_weights": softmax([math.log(3), 0]),
    "after_adding_key_logit_ln2": softmax([math.log(3), 0, math.log(2)]),
}

# 6. Two causal averaging layers expose order while the first last-token output is equal.
u = np.array([[1.], [2.], [3.], [0.]])
v = np.array([[3.], [2.], [1.], [0.]])
u1, v1 = causal_mean(u), causal_mean(v)
u2, v2 = causal_mean(u1), causal_mean(v1)
assert u1[-1, 0] == v1[-1, 0] == 1.5
assert u2[-1, 0] == 1.5 and v2[-1, 0] == 2.25
bos = np.array([[1.], [0.], [0.], [0.]])
results["causal_nope"] = {
    "first_sequence_values": u[:, 0], "second_sequence_values": v[:, 0],
    "first_layer_a": u1[:, 0], "first_layer_b": v1[:, 0],
    "second_layer_a": u2[:, 0], "second_layer_b": v2[:, 0],
    "identical_values_remain_identical": causal_mean(np.ones((4, 1)))[:, 0],
    "bos_indicator_prefix_means": causal_mean(bos)[:, 0],
}

# 7. PI, NTK-aware base change, and the paper's explicit YaRN frequency ramp.
s, d, base = 4., 8, 10000.
omega8 = frequencies(d, base)
ntk_factor = s ** (-2*np.arange(d//2)/(d-2))
new_base = base * s ** (d/(d-2))
assert np.allclose(frequencies(d, new_base), omega8 * ntk_factor)
assert ntk_factor[0] == 1.0 and ntk_factor[-1] == 1/s
rotations = np.array([0.5, 1., 16.5, 32., 64.])
gamma = np.clip((rotations - 1.) / (32. - 1.), 0, 1)
yarn_factor = (1-gamma)/s + gamma
c = 1 + .1*math.log(s)
results["scaling"] = {
    "extension_factor": s, "rotary_dimension": d, "base": base,
    "original_frequencies": omega8, "pi_factors": np.full(d//2, 1/s),
    "ntk_factors": ntk_factor, "ntk_new_base": new_base,
    "ntk_frequencies": omega8*ntk_factor,
    "paper_yarn_rotations": rotations, "paper_yarn_gamma": gamma,
    "paper_yarn_frequency_factors": yarn_factor,
    "yarn_q_and_k_multiplier": c, "yarn_logit_multiplier": c*c,
    "yarn_temperature": 1/(c*c),
    "softmax_0_1": softmax([0, 1]), "softmax_after_yarn_scaling": softmax([0, c*c]),
    "pi_1based_4_to_8": np.arange(1, 9, dtype=float)/2,
    "d128_angles_at_128_for_pairs_0_32_63": 128*d128[[0, 32, 63]],
    "d128_rotations_at_128_for_pairs_0_32_63": 128*d128[[0, 32, 63]]/(2*math.pi),
}

# 8. A single-plane dynamic PI example: old key has position 4, new policy maps it to 3.2.
hand_key = rotation(4.) @ np.array([1., 0.])
hand_query = rotation(4.) @ np.array([1., 0.])  # token 5 maps to 4 under scale 5/4.
updated_key = rotation(-.8) @ hand_key
results["cache_hand"] = {
    "old_key": hand_key, "query_for_token_5": hand_query,
    "stale_key_score": hand_query @ hand_key,
    "rerotated_key": updated_key, "new_policy_score": hand_query @ updated_key,
    "expected_cos_0_8": math.cos(.8),
}

# 9. Multi-layer cache consistency: N=3, new length=4, so current frequency is 3/4.
cache_x = np.array([[1., 0.], [0., 1.], [1., 1.], [2., -1.]])
old_omega, new_omega = np.array([1.]), np.array([.75])
full_new, _, full_layers = prefill(cache_x, new_omega, layers=2)
_, old_cache, old_layers = prefill(cache_x[:-1], old_omega, layers=2)
_, fixed_cache, _ = prefill(cache_x[:-1], new_omega, layers=2)
stale, stale_layers = decode_one(cache_x[-1], old_cache, new_omega, False)
rerotated, rerotated_layers = decode_one(cache_x[-1], old_cache, new_omega, True)
fixed, fixed_layers = decode_one(cache_x[-1], fixed_cache, new_omega, False)
first_error = float(np.max(np.abs(rerotated_layers[0] - full_layers[0][-1])))
second_error = float(np.max(np.abs(rerotated - full_new[-1])))
fixed_error = float(np.max(np.abs(fixed - full_new[-1])))
assert first_error < 1e-12
assert second_error > 1e-5
assert fixed_error < 1e-12
results["cache_two_layers"] = {
    "model": "h_next=h+softmax(Rq Rk^T/sqrt(2))h; Q=K=V=h; two causal layers",
    "positions": [0, 1, 2, 3], "inputs": cache_x,
    "old_frequency": old_omega, "new_frequency": new_omega,
    "full_new_policy_last_output": full_new[-1],
    "stale_rotated_cache_last_output": stale,
    "rerotate_only_last_output": rerotated,
    "fixed_policy_cache_last_output": fixed,
    "first_layer_after_rerotation_error": first_error,
    "second_layer_after_rerotation_error": second_error,
    "fixed_policy_cache_error": fixed_error,
    "first_layer_prefix_old_policy": old_layers[0],
    "first_layer_prefix_new_policy": full_layers[0][:-1],
    "layer2_cached_values_from_old_policy": old_cache[1]["v"],
}

# 10. Memory and retrieval-denominator arithmetic.
layers, kv_heads, head_dim, sequence, byte_count = 32, 8, 128, 32768, 2
kv_bytes = 2 * layers * kv_heads * head_dim * sequence * byte_count
needle_logits = [math.log(9)] + [0.] * 9
longer_logits = [math.log(9)] + [0.] * 99
results["context_costs"] = {
    "layers": layers, "kv_heads": kv_heads, "head_dim": head_dim,
    "sequence": sequence, "bytes_per_element": byte_count,
    "kv_bytes": kv_bytes, "kv_gib": kv_bytes/(1024**3),
    "quadruple_length_kv_gib": 4*kv_bytes/(1024**3),
    "quadruple_length_dense_attention_pair_ratio": 16,
    "needle_weight_9_distractors": softmax(needle_logits)[0],
    "needle_weight_99_distractors": softmax(longer_logits)[0],
}
assert results["context_costs"]["kv_gib"] == 4.0
assert np.isclose(results["context_costs"]["needle_weight_9_distractors"], .5)
assert np.isclose(results["context_costs"]["needle_weight_99_distractors"], 1/12)

output = OUT / "results.json"
output.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=to_json)+"\n", encoding="utf-8")

# Diagrams are supplemental calculations, separately labelled from source-video frames.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
ds = np.arange(25)
axes[0].plot(ds, np.cos(ds), "o-", color="#175d8d", label="q = k = (1,0), theta = 1")
axes[0].set(xlabel="Relative distance (tokens)", ylabel="Pre-softmax dot product",
            title="One RoPE plane: the score oscillates")
axes[0].axhline(0, color="#888888", linewidth=.6)
axes[0].legend(fontsize=8)
axes[1].plot(lags, peak_scores, "o-", color="#cb5b35", label="q = R(-2 theta) k, theta = pi/3")
axes[1].set(xlabel="Relative distance (tokens)", ylabel="Pre-softmax dot product",
            title="Constructing a peak two tokens back", xticks=lags)
axes[1].legend(fontsize=8)
for ax in axes:
    ax.grid(alpha=.2)
fig.savefig(ROOT / "assets/diagrams/position-rope-scores.svg")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.4), constrained_layout=True)
ii = np.arange(64)
freq = frequencies(128)
rot = 2048*freq/(2*math.pi)
ramp = np.clip((rot-1)/31, 0, 1)
ax.plot(ii, np.full(64, .25), label="PI: 1/4", color="#6a6a6a")
ax.plot(ii, 4.**(-2*ii/126), label="NTK-aware", color="#175d8d")
ax.plot(ii, .25+.75*ramp, label="YaRN paper ramp (L=2048, alpha=1, beta=32)", color="#cb5b35")
ax.set(xlabel="Frequency-pair index i (high frequency -> low frequency)",
       ylabel="Frequency multiplier", title="Four-times extension changes different frequency pairs",
       ylim=(.2, 1.06))
ax.legend(fontsize=8)
ax.grid(alpha=.2)
fig.savefig(ROOT / "assets/diagrams/long-context-frequency-scaling.svg")
plt.close(fig)

print(json.dumps({"status": "passed", "output": str(output.relative_to(ROOT)),
                  "example_groups": len(results), "cache": results["cache_two_layers"],
                  "scaling": results["scaling"], "context_costs": results["context_costs"]},
                 ensure_ascii=False, default=to_json))
