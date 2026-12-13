"""Numerical examples for the ML2021 English self-supervised trilogy.
Run from the project root with .venv/Scripts/python.exe experiments/20261114-self-supervised-english.py
"""

from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/20261114-self-supervised-english"
FIG = ROOT / "assets/diagrams"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
results = {}
np.set_printoptions(precision=6, suppress=True)

def softmax(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)

def show(name, value):
    print(name)
    print(json.dumps(value, ensure_ascii=False, indent=2, default=plain))

print("NumPy", np.__version__, "| Matplotlib", matplotlib.__version__)


models = {"BERT-large": 340_000_000, "GPT-3 175B": 175_000_000_000}
storage = {
    name: {"parameters": n, "fp32_GB": n * 4 / 1e9, "fp16_GB": n * 2 / 1e9}
    for name, n in models.items()
}
d = 768
heads = {
    "sentence_2_classes": 2 * d + 2,
    "NLI_3_classes": 3 * d + 3,
    "POS_9_classes": 9 * d + 9,
    "QA_start_and_end": 2 * d,
}
results["capacity"] = {
    "storage": storage,
    "GPT3_over_BERTlarge": models["GPT-3 175B"] / models["BERT-large"],
    "hidden_size": d, "head_parameters": heads,
    "QA_logit_counts": {"8_document_tokens": 16, "80_document_tokens": 160},
}
show("Capacity and task heads", results["capacity"])


documents = [
    ("料理", "水沸騰了。", "把麵放進鍋裡。"),
    ("棒球", "打者擊出安打。", "一壘跑者繞過二壘。"),
    ("園藝", "種子已經發芽。", "我把幼苗移到較大的盆子。"),
    ("天氣", "鋒面逐漸接近。", "下午開始下雨。"),
]
nsp, sop = [], []
for i, (topic, a, b) in enumerate(documents):
    other_topic, _, other_b = documents[(i + 1) % len(documents)]
    nsp += [{"A": a, "B": b, "topic_A": topic, "topic_B": topic, "label": 1},
            {"A": a, "B": other_b, "topic_A": topic, "topic_B": other_topic, "label": 0}]
    sop += [{"A": a, "B": b, "topic_A": topic, "topic_B": topic, "label": 1},
            {"A": b, "B": a, "topic_A": topic, "topic_B": topic, "label": 0}]
for rows in (nsp, sop):
    for row in rows:
        row["topic_rule_prediction"] = int(row["topic_A"] == row["topic_B"])
def topic_accuracy(rows):
    return sum(r["label"] == r["topic_rule_prediction"] for r in rows) / len(rows)
results["nsp_shortcut"] = {
    "NSP_pairs": nsp, "SOP_pairs": sop,
    "NSP_accuracy": topic_accuracy(nsp), "SOP_accuracy": topic_accuracy(sop),
}
show("Topic-only rule", results["nsp_shortcut"])


H = np.array([[1., 0.], [0., 1.], [1., 1.]])
ws = np.array([.2, .8])
we = np.array([.7, -.1])
target_start, target_end = 1, 2
ps, pe = softmax(H @ ws), softmax(H @ we)
gs = ps - np.eye(3)[target_start]
ge = pe - np.eye(3)[target_end]
grad_ws, grad_we = H.T @ gs, H.T @ ge
grad_H = np.outer(gs, ws) + np.outer(ge, we)
def qa_loss(start_vector, end_vector):
    return float(-np.log(softmax(H @ start_vector)[target_start])
                 -np.log(softmax(H @ end_vector)[target_end]))
eta = .4
new_ws, new_we = ws - eta * grad_ws, we - eta * grad_we
eps = 1e-6
fd_s = np.array([(qa_loss(ws + eps * e, we) - qa_loss(ws - eps * e, we)) / (2 * eps)
                 for e in np.eye(2)])
fd_e = np.array([(qa_loss(ws, we + eps * e) - qa_loss(ws, we - eps * e)) / (2 * eps)
                 for e in np.eye(2)])
gradient_error = max(np.abs(fd_s - grad_ws).max(), np.abs(fd_e - grad_we).max())
assert gradient_error < 1e-9
results["qa_gradient"] = {
    "H": H, "start_vector": ws, "end_vector": we,
    "start_logits": H @ ws, "end_logits": H @ we,
    "start_probabilities": ps, "end_probabilities": pe,
    "start_logit_gradient": gs, "end_logit_gradient": ge,
    "start_vector_gradient": grad_ws, "end_vector_gradient": grad_we,
    "representation_gradient": grad_H, "learning_rate": eta,
    "new_start_vector": new_ws, "new_end_vector": new_we,
    "loss_before": qa_loss(ws, we), "loss_after_head_step": qa_loss(new_ws, new_we),
    "finite_difference_max_error": gradient_error,
    "shared_bias_probability_change": float(np.abs(softmax(H @ ws + 4.0) - ps).max()),
}
show("QA head update", results["qa_gradient"])


maximum_tokens, question_tokens = 12, 3
capacity = maximum_tokens - question_tokens - 3
doc_length, answer_length = 20, 3
def make_windows(n, size, overlap):
    return [(start, min(start + size, n)) for start in range(0, n, size - overlap)]
def covered_answer_starts(windows):
    return [s for s in range(doc_length - answer_length + 1)
            if any(a <= s and s + answer_length <= b for a, b in windows)]
disjoint = make_windows(doc_length, capacity, 0)
overlapping = make_windows(doc_length, capacity, 2)
window_start, global_start, global_end_inclusive = 4, 5, 7
document_offset = question_tokens + 2
local_start = document_offset + global_start - window_start
local_end = document_offset + global_end_inclusive - window_start
restored = [window_start + local_start - document_offset,
            window_start + local_end - document_offset]
assert restored == [5, 7]
results["qa_windows"] = {
    "real_BERT_budget_for_32_question_tokens": 512 - 32 - 3,
    "toy_maximum": maximum_tokens, "question_tokens": question_tokens,
    "special_tokens": 3, "document_capacity": capacity,
    "document_length": doc_length, "answer_length": answer_length,
    "nonoverlapping_windows": disjoint, "overlap2_windows": overlapping,
    "possible_answer_starts": doc_length - answer_length + 1,
    "covered_starts_nonoverlap": covered_answer_starts(disjoint),
    "covered_starts_overlap2": covered_answer_starts(overlapping),
    "combined_document_offset": document_offset,
    "answer_global_inclusive": [global_start, global_end_inclusive],
    "answer_window_start": window_start,
    "answer_combined_inclusive": [local_start, local_end],
    "restored_global_inclusive": restored,
    "attention_scores_per_head": {str(n): n * n for n in [128, 256, 512]},
}
show("QA windows and indices", results["qa_windows"])


task_sizes = np.array([1000, 100])
scores = {"A": np.array([.9, .5]), "B": np.array([.8, .8])}
results["benchmark_average"] = {
    name: {"task_accuracies": value, "macro": float(value.mean()),
           "micro": float(value @ task_sizes / task_sizes.sum())}
    for name, value in scores.items()
}
results["benchmark_average"]["task_sizes"] = task_sizes
show("Two ways to average accuracy", results["benchmark_average"])


vocabulary = ["cat", "貓", "dog", "狗"]
W = np.array([[2., -1.], [2., 1.], [-2., -1.], [-2., 1.]])
h = np.array([1., -1.])
mean_en, mean_zh = np.array([0., -1.]), np.array([0., 1.])
delta = mean_zh - mean_en
shift_rows = []
for alpha in [0., .25, .5, 1., 2.]:
    shifted = h + alpha * delta
    logits = W @ shifted
    probability = softmax(logits)
    shift_rows.append({
        "alpha": alpha, "representation": shifted, "logits": logits,
        "probabilities": probability,
        "English_mass": float(probability[[0, 2]].sum()),
        "Chinese_mass": float(probability[[1, 3]].sum()),
        "cat_meaning_mass": float(probability[:2].sum()),
    })
results["language_shift"] = {
    "vocabulary": vocabulary, "W": W, "initial_h": h,
    "mean_en": mean_en, "mean_zh": mean_zh, "delta": delta,
    "logit_direction_W_delta": W @ delta, "rows": shift_rows,
}
show("Language shift with a fixed output head", results["language_shift"])


X = np.array([[1., 0.], [0., 1.], [1., 1.], [-1., .5]])
position = np.array([[0., 0.], [.1, 0.], [.2, 0.], [.3, 0.]])
X = X + position
Wq = np.array([[1., .2], [-.1, .8]])
Wk = np.array([[.7, -.3], [.2, 1.1]])
Wv = np.array([[1., .5], [-.4, .8]])
U = np.array([[.8, -.2, .1, .4], [-.1, .7, .5, -.3]])
def causal_attention(inputs):
    q, k, v = inputs @ Wq, inputs @ Wk, inputs @ Wv
    score = q @ k.T / math.sqrt(q.shape[1])
    allowed = np.tril(np.ones(score.shape, dtype=bool))
    attention = softmax(np.where(allowed, score, -np.inf))
    representation = inputs + attention @ v
    return representation, attention, representation @ U
full_h, full_attention, full_logits = causal_attention(X)
prefix_logits = np.stack([causal_attention(X[:i + 1])[2][-1] for i in range(len(X))])
prefix_error = float(np.abs(full_logits - prefix_logits).max())
assert prefix_error < 1e-12
targets = np.array([1, 2, 3, 0])
target_probabilities = softmax(full_logits)[np.arange(4), targets]
results["causal_parallel"] = {
    "inputs_with_positions": X, "Wq": Wq, "Wk": Wk, "Wv": Wv, "U": U,
    "full_attention": full_attention, "full_representations": full_h,
    "full_logits": full_logits, "prefix_logits": prefix_logits,
    "maximum_logit_difference": prefix_error,
    "next_token_targets": targets, "target_probabilities": target_probabilities,
    "position_losses": -np.log(target_probabilities),
    "mean_loss": float(-np.log(target_probabilities).mean()),
}
show("Parallel and prefix computation", results["causal_parallel"])


keys = np.array([[1., 0.], [0., 1.]])
query = np.array([1., 0.])
temperature = .25
attention = softmax(query @ keys.T / temperature)
values_A = np.eye(2)
values_B = values_A[::-1]
results["fixed_context_memory"] = {
    "keys": keys, "query": query, "temperature": temperature,
    "attention": attention, "labels": ["紅", "藍"],
    "context_A_values": values_A, "context_B_values": values_B,
    "context_A_output": attention @ values_A,
    "context_B_output": attention @ values_B,
    "ambiguous_query_attention": softmax(np.array([.5, .5]) @ keys.T / temperature),
}
show("Same rule, changed examples", results["fixed_context_memory"])


similarities = np.array([.8, .95, .9, -.8, -.7])
candidate_names = ["same_photo_view", "other_dog_view1", "other_dog_view2",
                   "chair_view1", "chair_view2"]
temperature_rows = []
for tau in [.2, .5, 1.]:
    probability = softmax(similarities / tau)
    similarity_gradient = (probability - np.eye(5)[0]) / tau
    temperature_rows.append({
        "temperature": tau, "candidate_probabilities": probability,
        "loss": float(-np.log(probability[0])),
        "similarity_gradient": similarity_gradient,
        "other_dog_probability_mass": float(probability[1:3].sum()),
    })
results["false_negatives"] = {
    "candidate_names": candidate_names, "cosine_similarities": similarities,
    "positive_candidate_index": 0, "rows": temperature_rows,
}
show("One anchor's contrastive objective", results["false_negatives"])


collapsed = np.tile([1., 0.], (4, 1))
separated = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
labels = np.array([1, 1, 0, 0])
def linear_probe(representation, target):
    design = np.c_[representation, np.ones(len(representation))]
    weights = np.linalg.lstsq(design, np.eye(2)[target], rcond=None)[0]
    scores = design @ weights
    predicted = scores.argmax(axis=1)
    return {"weights_with_bias": weights, "scores": scores, "predictions": predicted,
            "accuracy_on_four_examples": float(np.mean(predicted == target))}
collapse_rows = {}
for name, representation in [("collapsed", collapsed), ("separated", separated)]:
    first_view = representation.copy()
    second_view = representation.copy()
    first_view /= np.linalg.norm(first_view, axis=1, keepdims=True)
    second_view /= np.linalg.norm(second_view, axis=1, keepdims=True)
    collapse_rows[name] = {
        "representation": representation,
        "mean_normalized_alignment_loss": float(np.mean(np.sum((first_view - second_view)**2, axis=1))),
        "variance_per_coordinate": representation.var(axis=0),
        "sum_of_coordinate_variances": float(representation.var(axis=0).sum()),
        "probe": linear_probe(representation, labels),
    }
results["collapse"] = {"labels": labels, "cases": collapse_rows}
show("Alignment, variance, and a linear readout", results["collapse"])


utterances = ["甲說開燈", "乙說開燈", "甲說關燈", "乙說關燈"]
content_labels = np.array([0, 0, 1, 1])
speaker_labels = np.array([0, 1, 0, 1])
content_only = np.eye(2)[content_labels]
content_and_speaker = np.c_[content_only, np.eye(2)[speaker_labels]]
speech_rows = {}
for name, representation in [("content_only", content_only), ("content_and_speaker", content_and_speaker)]:
    speech_rows[name] = {
        "representation": representation,
        "content_probe": linear_probe(representation, content_labels),
        "speaker_probe": linear_probe(representation, speaker_labels),
    }
results["speech_probes"] = {
    "utterances": utterances, "content_labels": content_labels, "speaker_labels": speaker_labels,
    "cases": speech_rows,
}
show("Two tasks reading the same frozen representation", results["speech_probes"])


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
fig, ax = plt.subplots(figsize=(10, 5.5), dpi=144)
for row, (a, b) in enumerate(overlapping):
    ax.broken_barh([(a, b-a)], (row-.25, .5), facecolors="#d9e9f0", edgecolors="#42677a")
    ax.text(a + (b-a)/2, row, f"[{a}, {b})", ha="center", va="center")
ax.axvspan(5, 8, color="#e79742", alpha=.25, label="answer tokens 5, 6, 7")
ax.set(xlim=(0, 20), ylim=(-.7, 4.7), xticks=np.arange(0, 21, 2),
       yticks=np.arange(5), yticklabels=[f"window {i+1}" for i in range(5)],
       xlabel="Global token boundary (zero-based)", title="6 document tokens per window, overlap = 2")
ax.invert_yaxis()
ax.grid(axis="x", alpha=.2)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), frameon=False)
fig.tight_layout()
window_plot = FIG / "20261114-ssl-qa-windows.png"
fig.savefig(window_plot, dpi=144)
plt.close(fig)

alpha_grid = np.linspace(0, 2, 101)
probabilities = softmax(np.stack([W @ (h + a * delta) for a in alpha_grid]))
fig, ax = plt.subplots(figsize=(10, 5.5), dpi=144)
ax.plot(alpha_grid, probabilities[:, [0, 2]].sum(axis=1), label="English tokens", color="#37648b", linewidth=2.5)
ax.plot(alpha_grid, probabilities[:, [1, 3]].sum(axis=1), label="Chinese tokens", color="#c46f29", linewidth=2.5)
ax.plot(alpha_grid, probabilities[:, :2].sum(axis=1), label="cat meaning (either language)", color="#3b805c", linestyle="--")
ax.axvline(.5, color="#777777", linestyle=":", linewidth=1)
ax.set(xlabel="Shift strength alpha", ylabel="Probability mass", xlim=(0, 2), ylim=(0, 1.02),
       title="A fixed readout changes language after a representation shift")
ax.grid(alpha=.2)
ax.legend(loc="center right", frameon=False)
fig.tight_layout()
language_plot = FIG / "20261114-ssl-language-shift.png"
fig.savefig(language_plot, dpi=144)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 5), dpi=144, sharex=True, sharey=True)
axs[0].scatter([1], [0], s=250, color="#8a648e")
axs[0].annotate("4 examples at (1, 0)", xy=(1, 0), xytext=(-.8, .65),
                arrowprops={"arrowstyle":"->", "color":"#555555"})
axs[0].set_title("Collapsed: variance sum = 0")
colors = ["#37648b", "#37648b", "#c46f29", "#c46f29"]
axs[1].scatter(separated[:, 0], separated[:, 1], s=170, c=colors)
for i, point in enumerate(separated):
    axs[1].annotate(f"{i+1}", point, xytext=(7, 7), textcoords="offset points")
axs[1].plot([-1.3, 1.3], [1.3, -1.3], "--", color="#777777")
axs[1].set_title("Separated: variance sum = 1")
for ax in axs:
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), xlabel="Coordinate 1", ylabel="Coordinate 2")
    ax.set_aspect("equal")
    ax.grid(alpha=.2)
fig.suptitle("Both cases: same-image view alignment loss = 0")
fig.tight_layout()
collapse_plot = FIG / "20261114-ssl-collapse.png"
fig.savefig(collapse_plot, dpi=144)
plt.close(fig)

results["figures"] = [str(p.relative_to(ROOT)).replace("\\", "/")
                      for p in [window_plot, language_plot, collapse_plot]]
(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=plain), encoding="utf-8")
print("Saved experiments/output/20261114-self-supervised-english/results.json")
print("\n".join(results["figures"]))
