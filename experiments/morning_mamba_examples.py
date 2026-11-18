"""Deterministic teaching examples for Hung-yi Lee 2025 Lecture 4.

All arrays are constructed teaching inputs. This script makes no model or API calls.
One explicit scalar feature-map gradient update illustrates attention transfer.
The numerical results and Delta update figure are written to dedicated morning-mamba paths.
"""
from pathlib import Path
import json
import math
import platform
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/morning-mamba"
FIG = ROOT / "assets/diagrams/linear-attention-mamba"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
groups = {}
checks = []
figures = []
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "figure.facecolor": "white",
    "axes.facecolor": "#fafcfd", "savefig.facecolor": "white",
    })

def check(name, actual, expected, atol=1e-10):
    a, b = np.asarray(actual), np.asarray(expected)
    error = float(np.max(np.abs(a - b))) if a.size else 0.0
    ok = bool(np.allclose(a, b, rtol=1e-9, atol=atol))
    checks.append({"name": name, "passed": ok, "max_abs_error": error,
                   "elements": int(a.size)})
    if not ok:
        raise AssertionError((name, actual, expected))

def truth(name, condition):
    checks.append({"name": name, "passed": bool(condition), "elements": 1})
    if not condition:
        raise AssertionError(name)

def softmax(a):
    a = np.asarray(a, dtype=float)
    e = np.exp(a - np.max(a, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def encode(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [encode(v) for v in x]
    return x

def savefig(fig, name, meaning):
    record = {"id": name, "meaning": meaning}
    existing_name = {
        "forgetting-coefficients": "forgetting-coefficients-clear",
        "selective-scalar-memory": "selective-scalar-memory-clear",
    }.get(name, name)
    for ext in ("png", "svg"):
        if name == "delta-overwrite":
            destination = ROOT / "assets/diagrams/linear-attention-mamba" / ("morning-mamba-delta-overwrite." + ext)
            fig.set_size_inches(11, 4)
            for ax, title in zip(fig.axes, ["Before", "Add new value", "Delta overwrite"]):
                ax.set_title(title, fontsize=14, pad=10)
            fig.tight_layout(pad=1.2, w_pad=2.0)
            fig.savefig(destination, dpi=130, metadata={"Date": None} if ext == "svg" else None)
        else:
            destination = FIG / (existing_name + "." + ext)
        record[ext] = destination.relative_to(ROOT).as_posix()
        record[ext + "_bytes"] = destination.stat().st_size
    figures.append(record)
    plt.close(fig)


def heat(ax, arr, title, xlabels=None, ylabels=None, cmap="Blues", fmt=".2f"):
    a = np.asarray(arr)
    vmax = max(float(np.max(np.abs(a))), 1e-9)
    signed = bool(np.min(a) < 0)
    ax.imshow(a, cmap="RdBu_r" if signed else cmap,
              vmin=-vmax if signed else 0, vmax=vmax, aspect="auto")
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            ax.text(j, i, format(a[i, j], fmt), ha="center", va="center",
                    color="white" if abs(a[i, j]) > .58*vmax else "#142b3b")
    ax.set_title(title, pad=10)
    ax.set_xticks(range(a.shape[1]), xlabels if xlabels is not None else range(1, a.shape[1]+1))
    ax.set_yticks(range(a.shape[0]), ylabels if ylabels is not None else range(1, a.shape[0]+1))
    ax.tick_params(length=0)

K = np.array([[1., 0.], [0., 1.], [1., 1.]])
V = np.array([[2., 1.], [1., 3.], [4., -1.]])
Q = np.array([[1., 0.], [1., 1.], [.5, 1.]])
mask = np.tril(np.ones((3, 3), dtype=bool))

# 1. Shifted labels and the actual pre-softmax causal mask.
scores = Q @ K.T / np.sqrt(2.)
masked = np.where(mask, scores, -np.inf)
attention = softmax(masked)
out = attention @ V
changed_v = V.copy()
changed_v[-1] = [100., -100.]
safe_changed = attention @ changed_v
wrong_attention = softmax(np.where(mask, scores, 0.))
wrong_changed = wrong_attention @ changed_v
check("causal_rows_sum_one", attention.sum(axis=1), np.ones(3))
check("causal_future_weights_zero", attention[~mask], np.zeros(3))
check("future_value_change_preserves_earlier_outputs", safe_changed[:2], out[:2])
truth("zero_scores_leave_future_mass", np.all(wrong_attention[~mask] > 0))
groups["causal_mask"] = {
    "input_tokens": ["<BOS>", "A", "B"], "target_tokens": ["A", "B", "<EOS>"],
    "Q": Q, "K": K, "V": V, "scores": scores, "allowed": mask.astype(int),
    "attention": attention, "outputs": out, "changed_future_value": changed_v[-1],
    "outputs_after_future_change": safe_changed,
    "zero_score_mask_attention": wrong_attention,
    "zero_score_mask_outputs_after_change": wrong_changed,
}
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3))
heat(axs[0], attention, "Future score = minus infinity", ["k1", "k2", "k3"], ["q1", "q2", "q3"])
heat(axs[1], wrong_attention, "Future score = 0: nonzero weight", ["k1", "k2", "k3"], ["q1", "q2", "q3"])
savefig(fig, "causal-mask", "Same Q/K; future attention is zero only with the proper score mask.")

# 2. Raw causal attention: direct pairs, recurrent states, and chunks agree.
H = np.zeros((2, 2))
states, recurrent = [], []
for k, v, q in zip(K, V, Q):
    H = H + np.outer(v, k)
    states.append(H.copy())
    recurrent.append(H @ q)
recurrent = np.array(recurrent)
weights_raw = (Q @ K.T) * mask
direct = weights_raw @ V
chunk_H = np.zeros((2, 2))
chunk_outputs, chunk_records = [], []
for start in range(0, 3, 2):
    end = min(start+2, 3)
    kc, vc, qc = K[start:end], V[start:end], Q[start:end]
    cross = qc @ chunk_H.T
    inside = np.tril(qc @ kc.T) @ vc
    chunk_outputs.extend(cross + inside)
    chunk_records.append({"start_1based": start+1, "end_1based": end,
                          "initial_state": chunk_H.copy(), "cross": cross, "inside": inside})
    chunk_H += vc.T @ kc
check("raw_pairs_equal_recurrence", direct, recurrent)
check("raw_chunks_equal_recurrence", chunk_outputs, recurrent)
check("raw_last_state", H, [[6, 5], [0, 2]])
check("raw_expected_outputs", recurrent, [[2, 1], [3, 4], [8, 2]])
global_outputs = Q @ H.T
truth("global_final_state_leaks_into_first_output", not np.allclose(global_outputs[0], recurrent[0]))
groups["raw_attention"] = {
    "K": K, "V": V, "Q": Q, "states": states, "raw_weights": weights_raw,
    "outputs": recurrent, "chunk_size": 2, "chunks": chunk_records,
    "global_final_state_outputs": global_outputs,
    "permuted_final_state": V[::-1].T @ K[::-1],
}
check("additive_final_state_permutation_invariant", V[::-1].T @ K[::-1], H)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
for i, ax in enumerate(axs):
    heat(ax, states[i], "H"+str(i+1), ["key dim 1", "key dim 2"],
         ["value dim 1", "value dim 2"], fmt=".0f")
savefig(fig, "three-memory-writes", "Three outer-product additions in the same 2 by 2 state.")

# 3. Positive feature map, explicit denominator state, and direct-kernel equivalence.
def phi(a):
    a = np.asarray(a)
    return np.where(a > 0, a+1., np.exp(a))
KF = np.array([[-1., 0.], [0., 1.], [1., -1.]])
QF = np.array([[0., -1.], [1., .5], [-.5, 1.]])
pk, pq = phi(KF), phi(QF)
S, z = np.zeros((2, 2)), np.zeros(2)
normal_states, z_states, normal_outputs, denominators = [], [], [], []
for k, q, v in zip(pk, pq, V):
    S += np.outer(v, k)
    z += k
    den = z @ q
    normal_states.append(S.copy())
    z_states.append(z.copy())
    denominators.append(den)
    normal_outputs.append(S @ q / den)
kernel = (pq @ pk.T) * mask
normal_direct = kernel @ V / kernel.sum(axis=1, keepdims=True)
check("normalized_kernel_equals_S_z_recurrence", normal_outputs, normal_direct)
truth("ELU_plus_one_positive_denominators", np.all(np.array(denominators) > 0))
raw_positive_normalized = direct / weights_raw.sum(axis=1, keepdims=True)
soft_unscaled = softmax(np.where(mask, Q @ K.T, -np.inf)) @ V
groups["normalized_kernel"] = {
    "K": KF, "Q": QF, "V": V, "phi_K": pk, "phi_Q": pq,
    "S_states": normal_states, "z_states": z_states, "denominators": denominators,
    "kernel_weights": kernel, "outputs": normal_outputs,
    "same_positive_QK_comparison": {
        "raw": direct[-1], "sum_normalized": raw_positive_normalized[-1],
        "softmax_unscaled": soft_unscaled[-1],
        "scores": (Q @ K.T)[-1],
        "softmax_weights": softmax((Q @ K.T)[-1]),
    },
}
fig, ax = plt.subplots(figsize=(8.5, 4.8))
compare = np.array([direct[-1], raw_positive_normalized[-1], soft_unscaled[-1]])
x = np.arange(3)
for j, color in enumerate(["#2577a7", "#e17e39"]):
    bars = ax.bar(x + (j-.5)*.32, compare[:, j], width=.32, color=color, label="output dim "+str(j+1))
    ax.bar_label(bars, fmt="%.3f", padding=3)
ax.set_xticks(x, ["Raw dot product", "Divide by score sum", "Softmax"])
ax.set_ylabel("Output value")
ax.set_ylim(-.3, 9)
ax.set_title("Same Q/K/V; three weighting rules")
ax.legend()
savefig(fig, "weighting-rules", "Associativity preserves raw attention; changing the kernel changes the result.")

# 4. The noncausal case reuses one global state for every query.
full_kernel = Q @ K.T
full_normalized = (full_kernel @ V) / full_kernel.sum(axis=1, keepdims=True)
full_state = V.T @ K
full_z = K.sum(axis=0)
full_by_state = (Q @ full_state.T) / (Q @ full_z)[:, None]
check("noncausal_full_state_equivalence", full_by_state, full_normalized)
groups["noncausal_vision"] = {
    "Q": Q, "K": K, "V": V, "global_state": full_state,
    "global_z": full_z, "outputs": full_by_state,
    "token_counts": [{"pixels_per_side": side,
                      "F8_P2": (side//16)**2, "F32_P1": (side//32)**2}
                     for side in (1024, 4096)],
}

# 5. Associative affine composition. The order within the sequence remains fixed.
As = np.array([[[.5, 0.], [0., 1.]], [[1., 1.], [0., 1.]],
               [[1., 0.], [1., 1.]], [[1., 0.], [0., .5]]])
bs = np.array([[1., 0.], [0., 2.], [-1., 0.], [0., 1.]])
h0 = np.array([1., -1.])
def compose(earlier, later):
    ae, be = earlier
    al, bl = later
    return al @ ae, al @ be + bl
def balanced_prefix(items):
    if len(items) <= 1:
        return items
    mid = len(items)//2
    left = balanced_prefix(items[:mid])
    right = balanced_prefix(items[mid:])
    return left + [compose(left[-1], r) for r in right]
pairs = list(zip(As, bs))
prefix = balanced_prefix(pairs)
scan_states = np.array([a @ h0 + b for a, b in prefix])
h = h0.copy()
seq_states = []
for a, b in pairs:
    h = a @ h + b
    seq_states.append(h.copy())
left = compose(compose(pairs[0], pairs[1]), pairs[2])
right = compose(pairs[0], compose(pairs[1], pairs[2]))
check("affine_tree_equals_sequential", scan_states, seq_states)
check("affine_associativity_A", left[0], right[0])
check("affine_associativity_b", left[1], right[1])
truth("affine_order_is_not_commutative", not np.allclose(compose(pairs[1], pairs[2])[0], compose(pairs[2], pairs[1])[0]))
groups["affine_scan"] = {"A": As, "b": bs, "h0": h0, "states": seq_states,
                         "prefix_A": [a for a, b in prefix], "prefix_b": [b for a, b in prefix],
                         "order_23": compose(pairs[1], pairs[2]),
                         "order_32": compose(pairs[2], pairs[1])}

# 6. Linear rank bound versus nonlinear softmax selection with four 2D keys.
keys4 = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
scales = np.array([0., 1., 2., 5., 10.])
weight_by_scale = [softmax(scale * keys4 @ keys4.T) for scale in scales]
soft4 = weight_by_scale[3]
raw4 = keys4 @ keys4.T
best_linear_identity = np.linalg.pinv(keys4.T) @ keys4.T
check("four_key_best_linear_identity_error", np.linalg.norm(best_linear_identity - np.eye(4)), np.sqrt(2))
check("softmax_selected_weight_closed_form", soft4[0, 0], np.exp(5)/(np.exp(5)+2+np.exp(-5)))
truth("raw_four_key_rank_two", np.linalg.matrix_rank(raw4) == 2)
truth("softmax_four_key_rank_four", np.linalg.matrix_rank(soft4) == 4)
groups["capacity"] = {
    "keys": keys4, "raw_scores": raw4, "raw_rank": int(np.linalg.matrix_rank(raw4)),
    "scales": scales, "selected_weights": [w[0, 0] for w in weight_by_scale],
    "softmax_scale5": soft4, "softmax_rank": int(np.linalg.matrix_rank(soft4)),
    "best_linear_identity": best_linear_identity,
    "best_linear_identity_Frobenius_error": np.linalg.norm(best_linear_identity - np.eye(4)),
    "unit_orthogonal_key_softmax": softmax(np.array([1., 0., 0.])),
}
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6))
labels = ["+x", "+y", "-x", "-y"]
heat(axs[0], raw4, "Raw dot products: rank 2", labels, labels, fmt=".1f")
heat(axs[1], soft4, "Softmax at scale 5: rank 4", labels, labels, fmt=".3f")
axs[0].set_ylabel("Query direction")
axs[1].set_ylabel("Query direction")
for ax in axs:
    ax.set_xlabel("Stored key direction")
savefig(fig, "four-keys-two-dimensions", "Four keys in two dimensions have sharply selective nonlinear softmax weights.")

# 7. Relative retrieval weights; adding competitors preserves old pairwise odds.
short_scores = np.array([.6, 1., .4])
slide_long_scores = np.array([.5, 1., .5, 2., 1.])
controlled_long_scores = np.r_[short_scores, 2., 1.]
short_w, slide_long_w = softmax(short_scores), softmax(slide_long_scores)
controlled_w = softmax(controlled_long_scores)
check("old_softmax_odds_preserved_when_only_competitors_added",
      controlled_w[0]/controlled_w[1], short_w[0]/short_w[1])
groups["relative_softmax"] = {
    "slide_short_scores": short_scores, "slide_short_weights": short_w,
    "slide_long_scores": slide_long_scores, "slide_long_weights": slide_long_w,
    "controlled_long_scores": controlled_long_scores, "controlled_long_weights": controlled_w,
    "old_weight_ratio": short_w[0]/short_w[1],
}

# 8. Scalar and column gates. Current write does not receive its own forget gate.
def gated_states(gammas):
    h = np.zeros((2, 2))
    hs = []
    for gamma, k, v in zip(gammas, K, V):
        h = gamma*h + np.outer(v, k)
        hs.append(h.copy())
    return np.array(hs)
constant = np.full(3, .5)
selected = np.array([.9, .2, .8])
constant_coeff = np.array([.25, .5, 1.])
selected_coeff = np.array([.16, .8, 1.])
hc, hs = gated_states(constant), gated_states(selected)
check("constant_decay_expansion", hc[-1], sum(c*np.outer(v,k) for c,v,k in zip(constant_coeff,V,K)))
check("selected_decay_expansion", hs[-1], sum(c*np.outer(v,k) for c,v,k in zip(selected_coeff,V,K)))
h_before = np.array([[2., 4., 6.], [1., 3., 5.]])
s = np.array([0., 1., .1])
gate_matrix = np.outer(np.ones(2), s)
decayed = h_before*gate_matrix
h_after = decayed + np.outer([2., -1.], [0., 1., 0.])
check("column_gate_equals_right_diagonal", decayed, h_before @ np.diag(s))
check("column_gate_example", h_after, [[0, 6, .6], [0, 2, .5]])
groups["gates"] = {
    "constant_gamma": constant, "constant_coefficients_at_t3": constant_coeff, "constant_states": hc,
    "selected_gamma": selected, "selected_coefficients_at_t3": selected_coeff, "selected_states": hs,
    "column_before": h_before, "s": s, "G": gate_matrix, "decayed": decayed, "column_after": h_after,
    "half_life_gamma_0_9": math.log(.5)/math.log(.9),
}
fig, ax = plt.subplots(figsize=(8.6, 4.8))
positions = np.arange(3)
for j, (coeff, title, color) in enumerate([
        (np.ones(3), "Additive", "#8798a5"), (constant_coeff, "Constant gamma = 0.5", "#2577a7"),
        (selected_coeff, "Input gates = [0.9, 0.2, 0.8]", "#e17e39")]):
    bars = ax.bar(positions+(j-1)*.24, coeff, width=.24, label=title, color=color)
    ax.bar_label(bars, fmt="%.2f", padding=3)
ax.set_xticks(positions, ["Write 1", "Write 2", "Write 3"])
ax.set_ylabel("Coefficient remaining in H3")
ax.set_ylim(0, 1.3)
ax.set_title("How much of each old write remains?")
ax.legend(loc="upper left", framealpha=.95)
savefig(fig, "forgetting-coefficients", "Only gates after a write multiply that write's contribution.")

# 9. Scalar exact zero-order-hold discretization and Mamba's gate connection.
inputs = np.array([4., 100., -100., -3., 100.])
gates = np.array([.9, .001, .001, .9, .001])
u = np.log(gates/(1-gates))
delta = np.logaddexp(0., u)
a_bar = np.exp(-delta)
b_bar = 1-a_bar
check("ZOH_decay_equals_one_minus_sigmoid", a_bar, 1-gates)
check("ZOH_input_coefficient_equals_sigmoid", b_bar, gates)
def scalar_path(gs):
    h = 0.
    ys = []
    for g, x in zip(gs, inputs):
        h = (1-g)*h + g*x
        ys.append(h)
    return np.array(ys)
selective_path = scalar_path(gates)
fixed_path = scalar_path(np.full(5, .5))
A, B, dt, old_h, x = -2., 3., .25, 1., 2.
exact_a = math.exp(A*dt)
exact_b = B*math.expm1(A*dt)/A
exact_new = exact_a*old_h + exact_b*x
groups["mamba_zoh"] = {
    "inputs": inputs, "gate_logits": u, "gates": gates, "delta": delta,
    "a_bar": a_bar, "b_bar": b_bar, "selective_state_path": selective_path,
    "fixed_gate_0_5_state_path": fixed_path,
    "general_scalar": {"A": A, "B": B, "delta": dt, "old_h": old_h, "x": x,
                       "a_bar": exact_a, "b_bar": exact_b, "new_h": exact_new},
}
fig, ax = plt.subplots(figsize=(9.3, 4.8))
ax.plot(range(1, 6), fixed_path, "o-", color="#8798a5", label="Fixed gate 0.5")
ax.plot(range(1, 6), selective_path, "o-", color="#2577a7", label="Input-dependent gates")
ax.axhline(-3., color="#e17e39", linestyle="--", label="Latest relevant value: -3")
ax.set_xticks(range(1, 6), ["4", "100\nnoise", "-100\nnoise", "-3", "100\nnoise"])
ax.set_xlabel("Incoming value")
ax.set_ylabel("Stored scalar h")
ax.set_title("Small input gates keep noise from dominating")
ax.legend(loc="upper left")
savefig(fig, "selective-scalar-memory", "Exact scalar ZOH example with input-dependent positive time steps.")

# 10. Mamba-2/SSD core as input-gated attention, including rectangular state.
decays = selected.copy()
L = np.zeros((3, 3))
for t in range(3):
    for i in range(t+1):
        L[t, i] = np.prod(decays[i+1:t+1])
ssd_weights = (Q @ K.T) * L
ssd_outputs = ssd_weights @ V
ssd_rec = np.array([h @ q for h, q in zip(hs, Q)])
check("SSD_dual_equals_gated_recurrence", ssd_outputs, ssd_rec)
row_delta = np.array([math.log(2), -math.log(.8)])
A_diagonal = np.array([[-1., -2.], [-1., -2.]])
mamba1_decay = np.exp(row_delta[:, None] * A_diagonal)
groups["ssd_core"] = {
    "K": K, "Q": Q, "V": V, "gamma": decays, "causal_product_mask": L,
    "dual_weights": ssd_weights, "outputs": ssd_outputs,
    "mamba1_diagonal_A_example": A_diagonal, "channel_delta": row_delta,
    "mamba1_elementwise_decay": mamba1_decay,
    "mamba2_one_head_scalar_decay": np.full((2,2), .5),
}
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3))
heat(axs[0], L, "Products of later gates", ["write 1", "write 2", "write 3"], ["read 1", "read 2", "read 3"])
heat(axs[1], ssd_weights, "Dot product x gate product", ["write 1", "write 2", "write 3"], ["read 1", "read 2", "read 3"])
savefig(fig, "ssd-causal-weights", "Mamba-2's scalar-state-transition core yields a structured causal weight matrix.")

# 11. Delta rule: one actual gradient step, exact overwrite, and cross-key interference.
Hd = np.array([[2.,1.],[1.,3.]])
kd = np.array([1.,0.])
vd = np.array([5.,-1.])
beta = .25
def delta_update(h,k,v,b):
    return h + b*np.outer(v-h@k,k)
def local_loss(h,k,v):
    return .5*np.sum((h@k-v)**2)
grad = np.outer(Hd@kd-vd,kd)
fd = np.zeros_like(Hd)
for ix in np.ndindex(Hd.shape):
    plus, minus = Hd.copy(), Hd.copy()
    plus[ix] += 1e-6
    minus[ix] -= 1e-6
    fd[ix] = (local_loss(plus,kd,vd)-local_loss(minus,kd,vd))/2e-6
partial = delta_update(Hd,kd,vd,beta)
overwrite = delta_update(Hd,kd,vd,1.)
check("delta_gradient_finite_difference", grad, fd, 1e-8)
check("delta_gradient_step", partial, Hd-beta*grad)
check("delta_unit_key_exact_overwrite", overwrite@kd, vd)
check("delta_orthogonal_query_preserved", overwrite@np.array([0.,1.]), Hd@np.array([0.,1.]))
mixed_k = np.array([.6,.8])
mixed = delta_update(Hd,mixed_k,vd,1.)
orthogonal_q = np.array([-.8,.6])
check("delta_mixed_unit_key_exact_overwrite", mixed@mixed_k, vd)
check("delta_mixed_orthogonal_query_preserved", mixed@orthogonal_q, Hd@orthogonal_q)
truth("delta_nonorthogonal_query_changes", not np.allclose(mixed[:,0], Hd[:,0]))
groups["delta_update"] = {
    "H_before": Hd, "k": kd, "v": vd, "beta": beta, "gradient": grad,
    "H_after": partial, "read_before": Hd@kd, "read_after": partial@kd,
    "loss_before": local_loss(Hd,kd,vd), "loss_after": local_loss(partial,kd,vd),
    "H_beta1": overwrite, "mixed_key": mixed_k, "mixed_H_beta1": mixed,
    "mixed_read_after": mixed@mixed_k, "orthogonal_query": orthogonal_q,
    "orthogonal_output": mixed@orthogonal_q,
    "nonorthogonal_q_e1_before": Hd[:,0], "nonorthogonal_q_e1_after": mixed[:,0],
    "additive_H_same_new_write": Hd+np.outer(vd,kd),
}
fig, axs = plt.subplots(1, 3, figsize=(11, 3.9))
for ax, h, title in zip(axs,[Hd,Hd+np.outer(vd,kd),overwrite],
                        ["Before","Add the new value","Delta: replace at k = e1"]):
    heat(ax,h,title,["key dim 1","key dim 2"],["value dim 1","value dim 2"],fmt=".0f")
savefig(fig,"delta-overwrite","An additive write accumulates old and new values; a unit-key delta update can replace one direction.")

# 12. Key norm sets the scale of a stable delta update.
kn = np.array([2.,0.])
norm2 = float(kn@kn)
betas = np.array([0., .125, .25, .5, 1.])
base_loss = local_loss(Hd,kn,vd)
losses = np.array([local_loss(delta_update(Hd,kn,vd,b),kn,vd) for b in betas])
ratios = (1-betas*norm2)**2
check("delta_loss_ratio_identity", losses/base_loss, ratios)
check("delta_nonunit_exact_beta", delta_update(Hd,kn,vd,.25)@kn,vd)
check("delta_beta1_nonunit_loss", losses[-1],45.)
groups["delta_step_size"] = {
    "H_before": Hd, "k": kn, "v": vd, "norm_squared": norm2,
    "beta": betas, "loss_before": base_loss, "loss_after": losses,
    "loss_ratio": ratios, "exact_overwrite_beta": 1/norm2,
    "strict_decrease_interval": [0,2/norm2],
}
grid = np.linspace(0,.75,301)
fig, ax = plt.subplots(figsize=(8.8,4.8))
ax.plot(grid,(1-grid*norm2)**2,color="#2577a7")
ax.axhline(1,color="#8798a5",linestyle="--",label="Original loss")
ax.axvline(.25,color="#e17e39",linestyle=":",label="Exact overwrite")
ax.axvspan(0,.5,alpha=.12,color="#2577a7",label="Smaller local loss")
ax.set_xlabel("Beta")
ax.set_ylabel("New loss / old loss")
ax.set_title("For ||k|| squared = 4, stable steps use beta below 0.5")
ax.legend(loc="upper left")
savefig(fig,"delta-step-size","The exact residual factor is 1 - beta times squared key norm.")

# 13. DeltaNet's chunk equations match its original recurrence.
DK = np.array([[1.,0.],[0.,1.],[.6,.8],[1.,0.]])
DV = np.array([[2.,1.],[1.,3.],[4.,-1.],[-2.,2.]])
DQ = np.array([[1.,0.],[1.,1.],[.5,1.],[1.,0.]])
DB = np.array([.8,.7,.6,.9])
h = np.zeros((2,2))
dh, do = [], []
for k,v,q,b in zip(DK,DV,DQ,DB):
    h = delta_update(h,k,v,b)
    dh.append(h.copy())
    do.append(h@q)
chunk_h = np.zeros((2,2))
dchunk_out, dchunk_meta = [], []
for start in (0,2):
    k,v,q,b = DK[start:start+2], DV[start:start+2], DQ[start:start+2], DB[start:start+2]
    T = np.linalg.solve(np.eye(2)+np.tril(np.diag(b)@k@k.T,-1),np.diag(b))
    U,W = T@v,T@k
    pseudo = U-W@chunk_h.T
    chunk_out = q@chunk_h.T+np.tril(q@k.T)@pseudo
    dchunk_out.extend(chunk_out)
    dchunk_meta.append({"start_1based":start+1,"T":T,"U":U,"W":W,
                        "initial_H":chunk_h.copy(),"pseudo_values":pseudo})
    chunk_h += pseudo.T@k
check("delta_chunk_outputs_equal_recurrent",dchunk_out,do)
check("delta_chunk_final_state_equal_recurrent",chunk_h,dh[-1])
groups["delta_chunks"] = {"K":DK,"V":DV,"Q":DQ,"beta":DB,"states":dh,"outputs":do,
                           "chunks":dchunk_meta,"chunk_size":2}

# 14. Inner memory update, outer representation gradient, and independent sequence resets.
w, input_x, value, inner_lr, query, outer_target = 1.,2.,3.,.1,1.,2.
def outer_loss(w):
    key = w*input_x
    memory = inner_lr*value*key
    prediction = memory*query
    return .5*(prediction-outer_target)**2
key = w*input_x
memory = inner_lr*value*key
outer_grad = (memory*query-outer_target)*query*inner_lr*value*input_x
outer_fd = (outer_loss(w+1e-6)-outer_loss(w-1e-6))/2e-6
check("outer_gradient_through_memory_update",outer_grad,outer_fd,1e-9)
groups["inner_outer"] = {
    "fixed_projection_w":w,"input_x":input_x,"key":key,"value":value,"inner_lr":inner_lr,
    "initial_memory":0.,"updated_memory":memory,"query":query,"prediction":memory*query,
    "inner_loss_before":.5*value**2,"inner_loss_after":.5*(memory*key-value)**2,
    "outer_target":outer_target,"outer_loss":outer_loss(w),"outer_gradient_w":outer_grad,
    "reset_example":{"sequence_A_value":2.,"sequence_B_value":-1.,
                     "independent_B_memory":-1.,"B_after_reusing_A_additive_memory":1.},
}

# 15. Titans' squared-error convention (without 1/2) with momentum and forgetting.
tv = np.array([2.,2.,-1.])
def titans_scalar(eta):
    m,surprise = 0.,0.
    records=[]
    for v in tv:
        grad = 2*(m-v)
        surprise = eta*surprise-.1*grad
        m = .9*m+surprise
        records.append({"target":v,"gradient":grad,"surprise":surprise,"memory":m})
    return records
momentum = titans_scalar(.5)
no_momentum = titans_scalar(0.)
check("titans_three_step_memory",[r["memory"] for r in momentum],[.4,.88,.676])
groups["titans_scalar"] = {
    "loss":"(m - v)^2","theta":.1,"eta":.5,"alpha":.1,"records":momentum,
    "eta_zero_records":no_momentum,
}

# 16. Bytes of sequence state under a controlled, matched head configuration.
layers, heads, dk, dv, bytes_per_number = 32,8,128,128,2
lengths = np.array([2048,8192,32768,131072],dtype=np.int64)
kv_bytes = layers*heads*lengths*(dk+dv)*bytes_per_number
h_bytes = layers*heads*dk*dv*bytes_per_number
z_bytes = layers*heads*dk*bytes_per_number
hybrid_bytes = 4*heads*lengths*(dk+dv)*bytes_per_number+28*heads*dk*dv*bytes_per_number
check("KV_at_8192_is_1GiB",kv_bytes[1],2**30)
check("matrix_state_is_8MiB",h_bytes,8*2**20)
groups["memory_bytes"] = {
    "batch":1,"layers":layers,"heads":heads,"key_dim":dk,"value_dim":dv,
    "bytes_per_number":bytes_per_number,"lengths":lengths,"KV_bytes":kv_bytes,
    "matrix_state_bytes":h_bytes,"denominator_state_bytes":z_bytes,
    "matrix_state_fp32_bytes":2*h_bytes,"hybrid_4attention_28recurrent_bytes":hybrid_bytes,
    "one_head_equal_precision_crossover_tokens":dk*dv/(dk+dv),
    "scope":"sequence state only; model weights, activations, workspace and small convolution buffers excluded",
}
fig,ax=plt.subplots(figsize=(9.2,4.8))
ax.plot(lengths,kv_bytes/2**20,"o-",label="32 attention layers",color="#e17e39")
ax.plot(lengths,hybrid_bytes/2**20,"o-",label="4 attention + 28 recurrent",color="#2577a7")
ax.plot(lengths,np.full(4,h_bytes/2**20),"o-",label="32 matrix states",color="#638a56")
ax.set_xscale("log",base=2)
ax.set_yscale("log",base=2)
ax.set_xticks(lengths,["2K","8K","32K","128K"])
ax.set_xlabel("Context length")
ax.set_ylabel("Sequence state (MiB)")
ax.set_title("Same 8 heads per layer, 128 x 128 dimensions, 16-bit state")
ax.legend(loc="upper left")
savefig(fig,"memory-by-context","The exact stored-state byte counts for a constructed matched-dimension comparison.")

# 17. One gradient step that teaches a tiny positive feature map to match a teacher.
tk = np.array([-1.,0.,1.])
tq = np.array([-1.,.5,1.5])
tvv = np.array([2.,-1.,3.])
teacher = softmax(tq[:,None]*tk[None,:])@tvv
def student(theta, need_grad=False):
    # phi_theta(z) = [1, exp(theta*z)] for both Q and K.
    e = np.exp(theta*(tq[:,None]+tk[None,:]))
    kernel = 1+e
    den = kernel.sum(axis=1)
    numerator = kernel@tvv
    y = numerator/den
    derivative_kernel = (tq[:,None]+tk[None,:])*e
    dy = ((derivative_kernel@tvv)*den-numerator*derivative_kernel.sum(axis=1))/den**2
    return (y,dy) if need_grad else y
theta0 = .5
pred0,dy = student(theta0,True)
loss0 = .5*np.mean((pred0-teacher)**2)
gradtheta = np.mean((pred0-teacher)*dy)
eps = 1e-6
fdtheta = (.5*np.mean((student(theta0+eps)-teacher)**2)-.5*np.mean((student(theta0-eps)-teacher)**2))/(2*eps)
theta1 = theta0-.2*gradtheta
pred1 = student(theta1)
loss1 = .5*np.mean((pred1-teacher)**2)
check("attention_transfer_feature_gradient",gradtheta,fdtheta,1e-9)
truth("single_attention_transfer_step_reduces_loss",loss1<loss0)
groups["attention_transfer"] = {
    "keys":tk,"queries":tq,"values":tvv,"teacher_outputs":teacher,
    "feature_map":"[1, exp(theta*z)]","theta_before":theta0,"theta_gradient":gradtheta,
    "learning_rate":.2,"theta_after":theta1,"student_before":pred0,"student_after":pred1,
    "loss_before":loss0,"loss_after":loss1,
    "scope":"one constructed positive-feature-map update; all three stored keys visible to each query",
}
fig,ax=plt.subplots(figsize=(9.1,4.8))
x=np.arange(3)
for j,(values,title,color) in enumerate([(teacher,"Softmax teacher","#e17e39"),
        (pred0,"Student before","#8798a5"),(pred1,"Student after one step","#2577a7")]):
    bars=ax.bar(x+(j-1)*.24,values,width=.24,label=title,color=color)
    ax.bar_label(bars,fmt="%.3f",padding=3)
ax.set_xticks(x,["query -1","query 0.5","query 1.5"])
ax.set_ylabel("Retrieved scalar")
ax.set_title("Learning a feature map from the teacher's outputs")
ax.legend(loc="upper left")
ax.set_ylim(0,max(teacher)*1.3)
savefig(fig,"attention-transfer-step","One actual analytic-gradient update on an explicitly defined student feature map.")

# 18. Arithmetic for reading the historical throughput and visual ablation figures.
groups["reported_figure_arithmetic"] = {
    "mamba_paper_figure8": {
        "source":"arXiv:2312.00752v2 pp15,36",
        "hardware":"A100 80GB PCIe","prompt_tokens":2048,"generated_tokens":128,"repeats":3,
        "batch1_mamba1_4B":140,"batch1_transformer1_3B":79,"batch1_ratio":140/79,
        "batch32_mamba1_4B":1445,"batch32_transformer1_3B":364,"batch32_ratio":1445/364,
        "best_recorded_mamba1_4B":1814,"best_recorded_transformer1_3B":364,
        "best_recorded_throughput_ratio":1814/364,
    },
    "mambaout_paper": {
        "source":"arXiv:2405.07992v1 pp8-9",
        "ImageNet224_top1":{"MambaOut_Tiny":82.7,"VMamba_T":82.2},
        "COCO_MaskRCNN_1x_box_AP":{"MambaOut_Tiny":45.1,"VMamba_T":46.5},
        "COCO_MaskRCNN_1x_mask_AP":{"MambaOut_Tiny":41.0,"VMamba_T":42.1},
    },
}
truth("all_figures_under_native_view_limit",all(f["png_bytes"]<1024**2 for f in figures))
result = {
    "lesson_id": "linear-attention-mamba",
    "owner": "morning-mamba-review",
    "script_path": Path(__file__).relative_to(ROOT).as_posix(),
    "runtime": {"python":platform.python_version(),"numpy":np.__version__,"matplotlib":matplotlib.__version__},
    "method": "Constructed teaching examples; algebraic identities and finite differences; one scalar parameter update.",
    "groups": groups,
    "checks": checks,
    "check_summary": {"total":len(checks),"passed":sum(c["passed"] for c in checks),"elements":sum(c["elements"] for c in checks)},
    "figures": figures,
}
result_path=OUT/"learning-examples.json"
result_path.write_text(json.dumps(encode(result),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
print(json.dumps({"result":result_path.relative_to(ROOT).as_posix(),"groups":len(groups),"checks":result["check_summary"],"figures":len(figures)},ensure_ascii=False))
