from __future__ import annotations
import contextlib
import inspect
import io
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/unsupervised-parsing-2019"
FIG = ROOT / "assets/figures/unsupervised-parsing-2019"


def softmax(x):
    x = np.asarray(x, dtype=float)
    z = np.exp(x - x.max())
    return z / z.sum()


def language_metrics(correct_probabilities=(1/3, 1/3, 1/3)):
    p = np.asarray(correct_probabilities, dtype=float)
    nll = -np.log(p)
    return {"correct_probabilities": p.tolist(), "token_nll": nll.tolist(),
            "mean_nll_nats": float(nll.mean()),
            "perplexity": float(np.exp(nll.mean())),
            "bits_per_token": float(nll.mean()/np.log(2)),
            "sequence_probability": float(np.prod(p))}


def stick_breaking(alphas=(0.2, 0.8, 0.6)):
    # alphas[j-1] is alpha_j^t, j=1,...,t-1.
    a = np.asarray(alphas, dtype=float)
    t = len(a)+1
    probabilities = np.zeros(t)
    remaining = 1.0
    for j in range(t-1, 0, -1):
        probabilities[j] = (1-a[j-1])*remaining
        remaining *= a[j-1]
    probabilities[0] = remaining
    gates = np.array([np.prod(a[i:]) for i in range(t)])
    return {"alphas": a.tolist(), "boundary_probabilities": probabilities.tolist(),
            "probability_sum": float(probabilities.sum()),
            "gates_by_product": gates.tolist(), "gates_by_cdf": np.cumsum(probabilities).tolist()}


def prpn_distances(prior_distances=(0.8, 0.2, 0.4), current_distance=0.5, tau=2.0):
    prior = np.asarray(prior_distances, dtype=float)
    scaled = tau*(current_distance-prior)
    alphas = (np.clip(scaled, -1, 1)+1)/2
    result = stick_breaking(alphas)
    result.update({"prior_distances_d1_to_d3": prior.tolist(),
                   "current_distance": current_distance, "tau": tau,
                   "scaled_differences": scaled.tolist()})
    return result


def structured_attention(base_weights=(0.1, 0.2, 0.3, 0.4),
                         gates=(0.096, 0.48, 0.6, 1.0),
                         hidden=((1, 0), (0, 1), (1, 1), (2, -1)),
                         cells=((2, 0), (0, 2), (2, 2), (4, -2))):
    base = np.asarray(base_weights, dtype=float)
    base = base/base.sum()
    gate = np.asarray(gates, dtype=float)
    weighted = base*gate
    weights = weighted/weighted.sum()
    return {"base_attention": base.tolist(), "gates": gate.tolist(),
            "unnormalized": weighted.tolist(), "normalizer": float(weighted.sum()),
            "attention": weights.tolist(), "attention_sum": float(weights.sum()),
            "hidden_summary": (weights@np.asarray(hidden, dtype=float)).tolist(),
            "cell_summary": (weights@np.asarray(cells, dtype=float)).tolist(),
            "paper_printed_denominator_result_sum": float(weighted.sum()/gate.sum())}


def predict_distance(conv_feature=(0.3, 0.7), weight=(0.2, 0.4), bias=0.1):
    feature = np.asarray(conv_feature, dtype=float)
    preactivation = float(feature@np.asarray(weight, dtype=float)+bias)
    return {"causal_conv_feature": feature.tolist(), "weight": list(weight), "bias": bias,
            "preactivation": preactivation, "next_distance_estimate": max(0.0, preactivation)}


def prpn_language_step(prior_distances=(0.8, 0.2, 0.4), current_distance=0.5,
                       tau=2.0, target=1, learning_rate=0.1):
    # Four memory positions, two-dimensional LSTM cell, three possible next tokens.
    H = np.array([[1., 0.], [0., 1.], [1., 1.], [2., -1.]])
    C = 2*H
    base = np.array([0.1, 0.2, 0.3, 0.4])
    U = np.array([[0.2, -0.1], [0.1, 0.3]])
    W = np.array([[0.8, -0.4], [-0.3, 0.7], [0.2, 0.1]])
    f, inp, out = np.array([0.7, 0.6]), np.array([0.4, 0.5]), np.array([0.8, 0.7])

    def forward(prior, current):
        scaled = tau*(current-prior)
        a = (np.clip(scaled, -1, 1)+1)/2
        gate = np.array([np.prod(a[i:]) for i in range(4)])
        raw = base*gate
        s = raw/raw.sum()
        hb, cb = s@H, s@C
        candidate = np.tanh(U@hb+np.array([0.1, -0.2]))
        cell = f*cb+inp*candidate
        hidden = out*np.tanh(cell)
        probabilities = softmax(W@hidden)
        return {"scaled": scaled, "alpha": a, "gate": gate, "raw": raw, "s": s,
                "hb": hb, "cb": cb, "candidate": candidate, "cell": cell,
                "hidden": hidden, "probabilities": probabilities,
                "loss": float(-np.log(probabilities[target]))}

    prior = np.asarray(prior_distances, dtype=float)
    before = forward(prior, current_distance)
    grad_logits = before["probabilities"].copy()
    grad_logits[target] -= 1
    grad_hidden = W.T@grad_logits
    grad_cell = grad_hidden*out*(1-np.tanh(before["cell"])**2)
    grad_cb = grad_cell*f
    grad_hb = U.T@(grad_cell*inp*(1-before["candidate"]**2))
    grad_attention = H@grad_hb+C@grad_cb
    grad_gates = base/before["raw"].sum()*(grad_attention-before["s"]@grad_attention)
    grad_alpha = np.zeros(3)
    # Product derivative without dividing by alpha; also works at alpha=0.
    for j in range(3):
        for i in range(j+1):
            other_factors = np.delete(before["alpha"][i:], j-i)
            grad_alpha[j] += grad_gates[i]*np.prod(other_factors)
    active = np.abs(before["scaled"]) < 1
    grad_current = float(np.sum(grad_alpha*active*tau/2))
    grad_prior = -grad_alpha*active*tau/2
    new_prior = prior-learning_rate*grad_prior
    new_current = current_distance-learning_rate*grad_current
    after = forward(new_prior, new_current)
    return {
        "prior_before": prior.tolist(), "current_before": current_distance, "tau": tau,
        "target": target, "learning_rate": learning_rate,
        "loss_before": before["loss"], "loss_after": after["loss"],
        "probabilities_before": before["probabilities"].tolist(),
        "probabilities_after": after["probabilities"].tolist(),
        "gate_before": before["gate"].tolist(), "gate_after": after["gate"].tolist(),
        "attention_before": before["s"].tolist(), "attention_after": after["s"].tolist(),
        "hidden_summary_before": before["hb"].tolist(), "cell_summary_before": before["cb"].tolist(),
        "candidate_before": before["candidate"].tolist(), "cell_before": before["cell"].tolist(),
        "hidden_before": before["hidden"].tolist(),
        "gradient_gates": grad_gates.tolist(), "gradient_alphas": grad_alpha.tolist(),
        "gradient_prior": grad_prior.tolist(), "gradient_current": grad_current,
        "prior_after": new_prior.tolist(), "current_after": new_current,
        "ordinary_forget": f.tolist(), "ordinary_input": inp.tolist(), "output_gate": out.tolist(),
        "candidate_matrix": U.tolist(), "output_matrix": W.tolist()}


def cumax(logits):
    return np.cumsum(softmax(logits))


def on_lstm_step(forget_probabilities=(0.1, 0.2, 0.3, 0.4),
                 input_probabilities=(0.4, 0.3, 0.2, 0.1),
                 forget=(0.7, 0.7, 0.7, 0.7), inp=(0.4, 0.4, 0.4, 0.4),
                 previous_cell=(1., 2., 3., 4.), candidate=(0.5, -0.5, 0.25, 1.),
                 output=(0.8, 0.8, 0.8, 0.8)):
    pf = np.asarray(forget_probabilities, dtype=float)
    pi = np.asarray(input_probabilities, dtype=float)
    pf, pi = pf/pf.sum(), pi/pi.sum()
    mf, mi = np.cumsum(pf), 1-np.cumsum(pi)
    overlap = mf*mi
    effective_f = mf-overlap+np.asarray(forget)*overlap
    effective_i = mi-overlap+np.asarray(inp)*overlap
    cell = effective_f*np.asarray(previous_cell)+effective_i*np.asarray(candidate)
    hidden = np.asarray(output)*np.tanh(cell)
    d = len(pf)
    return {"forget_probabilities": pf.tolist(), "input_probabilities": pi.tolist(),
            "master_forget": mf.tolist(), "master_input": mi.tolist(),
            "overlap": overlap.tolist(), "effective_forget": effective_f.tolist(),
            "effective_input": effective_i.tolist(), "previous_cell": list(previous_cell),
            "candidate": list(candidate), "cell": cell.tolist(), "hidden": hidden.tolist(),
            "expected_erased_chunks": float(d-mf.sum()),
            "expected_forget_cut_from_probabilities": float(np.arange(d)@pf),
            "expected_writable_chunks": float(mi.sum()),
            "expected_input_cut_from_probabilities": float(np.arange(d)@pi),
            "code_normalized_forget_distance": float(1-mf.sum()/d),
            "code_normalized_input_distance": float(mi.sum()/d)}


def on_language_step(forget_probabilities=(0.1, 0.2, 0.3, 0.4),
                     input_probabilities=(0.4, 0.3, 0.2, 0.1),
                     target=1, learning_rate=0.1):
    zf, zi = np.log(forget_probabilities), np.log(input_probabilities)
    f, inp, out = np.full(4, 0.7), np.full(4, 0.4), np.full(4, 0.8)
    previous = np.array([1., 2., 3., 4.])
    candidate = np.array([0.5, -0.5, 0.25, 1.])
    W = np.array([[0.3, -0.2, 0.1, 0.2], [-0.4, 0.6, -0.3, 0.1], [0.1, 0.2, 0.4, -0.5]])

    def forward(a, b):
        pf, pi = softmax(a), softmax(b)
        mf, mi = np.cumsum(pf), 1-np.cumsum(pi)
        ef = mf*(1-mi+f*mi)
        ei = mi*(1-mf+inp*mf)
        cell = ef*previous+ei*candidate
        hidden = out*np.tanh(cell)
        p = softmax(W@hidden)
        return pf, pi, mf, mi, cell, hidden, p, float(-np.log(p[target]))

    pf, pi, mf, mi, cell, hidden, p, loss = forward(zf, zi)
    gz = p.copy()
    gz[target] -= 1
    gc = (W.T@gz)*out*(1-np.tanh(cell)**2)
    gmf = gc*((1-mi+f*mi)*previous+mi*(inp-1)*candidate)
    gmi = gc*(mf*(f-1)*previous+(1-mf+inp*mf)*candidate)
    gpf = np.cumsum(gmf[::-1])[::-1]
    gpi = -np.cumsum(gmi[::-1])[::-1]
    gzf = pf*(gpf-pf@gpf)
    gzi = pi*(gpi-pi@gpi)
    after = forward(zf-learning_rate*gzf, zi-learning_rate*gzi)
    return {"target": target, "learning_rate": learning_rate, "loss_before": loss,
            "loss_after": after[-1], "probabilities_before": p.tolist(),
            "probabilities_after": after[-2].tolist(),
            "gradient_master_forget": gmf.tolist(), "gradient_master_input": gmi.tolist(),
            "gradient_forget_logits": gzf.tolist(), "gradient_input_logits": gzi.tolist(),
            "forget_probabilities_after": after[0].tolist(),
            "input_probabilities_after": after[1].tolist(),
            "master_forget_before": mf.tolist(), "master_input_before": mi.tolist(),
            "master_forget_after": after[2].tolist(), "master_input_after": after[3].tolist(),
            "output_matrix": W.tolist()}


def hard_master_cases(forget=0.7, inp=0.4, previous_cell=2., candidate=0.5):
    rows = []
    for mf, mi in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        omega = mf*mi
        ef, ei = mf-omega+forget*omega, mi-omega+inp*omega
        rows.append({"master_forget": mf, "master_input": mi, "overlap": omega,
                     "effective_forget": ef, "effective_input": ei,
                     "cell": ef*previous_cell+ei*candidate})
    return rows


def chunk_parameters(hidden_size=1150, input_size=400, chunk_size=10):
    """One concatenated [x,h] affine with one combined bias per output."""
    chunks = hidden_size//chunk_size
    master = 2*chunks*(input_size+hidden_size+1)
    ordinary = 4*hidden_size*(input_size+hidden_size+1)
    return {"hidden_size": hidden_size, "input_size": input_size, "chunk_size": chunk_size,
            "master_dimensions": chunks, "extra_master_parameters_one_cell": master,
            "ordinary_gate_parameters_one_cell": ordinary, "extra_fraction": master/ordinary}


def distance_tree(tokens=("今天", "早上", "我", "在", "學校", "操場", "跑步"),
                  distances=(0., 1., 6., 2., 1.5, 1., 5.)):
    # Author's active helper in both PRPN and ON-LSTM: left + (pivot + right).
    tokens, distances = list(tokens), list(distances)
    if len(tokens) == 1:
        return tokens[0]
    pivot = int(np.argmax(distances))
    tree = tokens[pivot]
    if pivot < len(tokens)-1:
        tree = [tree, distance_tree(tokens[pivot+1:], distances[pivot+1:])]
    if pivot > 0:
        tree = [distance_tree(tokens[:pivot], distances[:pivot]), tree]
    return tree


def bracketed(tree):
    return tree if isinstance(tree, str) else "("+ " ".join(bracketed(x) for x in tree)+")"


def constituent_spans(tree):
    spans = set()
    def walk(node, start):
        if isinstance(node, str):
            return start+1
        end = start
        for child in node:
            end = walk(child, end)
        if end-start > 1:
            spans.add((start, end))
        return end
    length = walk(tree, 0)
    spans.discard((0, length))
    return sorted(spans)


def span_score(gold_spans=((1, 5), (3, 5)), predicted_spans=((1, 5), (2, 5), (3, 5))):
    gold, pred = set(map(tuple, gold_spans)), set(map(tuple, predicted_spans))
    matched = gold & pred
    precision, recall = len(matched)/len(pred), len(matched)/len(gold)
    return {"gold": sorted(gold), "predicted": sorted(pred), "matched": sorted(matched),
            "precision": precision, "recall": recall,
            "f1": 2*len(matched)/(len(gold)+len(pred))}


def f1_aggregation(matched=(1, 1), predicted=(1, 9), gold=(1, 9)):
    m, p, g = map(lambda x: np.asarray(x, dtype=float), (matched, predicted, gold))
    sentence_f1 = 2*m/(p+g)
    return {"sentence_f1": sentence_f1.tolist(), "mean_sentence_f1": float(sentence_f1.mean()),
            "corpus_micro_f1": float(2*m.sum()/(p.sum()+g.sum()))}


def set_relation(a, b, universe):
    a, b, universe = set(a), set(b), set(universe)
    if a == b:
        return "equivalence"
    if a < b:
        return "forward entailment"
    if b < a:
        return "reverse entailment"
    if not a & b:
        return "negation" if a | b == universe else "alternation"
    return "cover" if a | b == universe else "independence"


def logical_relations():
    examples = [
        ([1], [1, 2]), ([1, 2], [1]), ([1, 2], [1, 2]),
        ([1], [2]), ([1, 2], [3, 4]), ([1, 2, 3], [2, 3, 4]),
        ([1, 2], [2, 3])]
    return [{"a": a, "b": b, "universe": [1, 2, 3, 4],
             "relation": set_relation(a, b, [1, 2, 3, 4])} for a, b in examples]


def pair_features(h1=(1., 2.), h2=(3., -1.)):
    a, b = np.asarray(h1), np.asarray(h2)
    return {"h1": a.tolist(), "h2": b.tolist(),
            "product": (a*b).tolist(), "absolute_difference": np.abs(a-b).tolist(),
            "concatenation": np.concatenate([a, b, a*b, np.abs(a-b)]).tolist()}


def calculations():
    chinese_tree = distance_tree()
    english_tree = ["I", ["do", ["like", ["eating", "fish"]]]]
    return {
        "uniform_language": language_metrics(), "varying_language": language_metrics((0.5, 0.25, 0.125)),
        "bpc_conversion": {"bpc": 1.202, "perplexity": float(2**1.202)},
        "stick_breaking": stick_breaking(), "distances": prpn_distances(),
        "tau_zero": prpn_distances(tau=0), "tau_sharp": prpn_distances(tau=20),
        "attention": structured_attention(), "next_distance": predict_distance(),
        "prpn_learning": prpn_language_step(), "on_cell": on_lstm_step(),
        "on_learning": on_language_step(), "hard_master_cases": hard_master_cases(),
        "chunk_10": chunk_parameters(), "chunk_50": chunk_parameters(chunk_size=50),
        "chinese_tree": {"tree": chinese_tree, "bracketed": bracketed(chinese_tree),
                         "spans": constituent_spans(chinese_tree)},
        "english_binary_tree": {"tree": english_tree, "bracketed": bracketed(english_tree),
                                "spans": constituent_spans(english_tree)},
        "span_score": span_score(), "f1_aggregation": f1_aggregation(),
        "logical_relations": logical_relations(), "pair_features": pair_features()}


def minimal_pair_score(grammatical=(0.4, 0.3, 0.8), ungrammatical=(0.4, 0.3, 0.2)):
    good, bad = np.asarray(grammatical), np.asarray(ungrammatical)
    lg, lb = float(np.log(good).sum()), float(np.log(bad).sum())
    return {"grammatical_token_probabilities": good.tolist(),
            "ungrammatical_token_probabilities": bad.tolist(),
            "grammatical_log_probability": lg, "ungrammatical_log_probability": lb,
            "log_probability_difference": lg-lb, "correct_preference": bool(lg > lb)}


def learning_trajectories(steps=20, learning_rate=0.5, target=1):
    prior, current = np.array([0.8, 0.2, 0.4]), 0.5
    pf, pi = np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.4, 0.3, 0.2, 0.1])
    prpn_losses, on_losses = [], []
    for k in range(steps):
        a = prpn_language_step(prior, current, target=target, learning_rate=learning_rate)
        b = on_language_step(pf, pi, target=target, learning_rate=learning_rate)
        if k == 0:
            prpn_losses.append(a["loss_before"]); on_losses.append(b["loss_before"])
        prpn_losses.append(a["loss_after"]); on_losses.append(b["loss_after"])
        prior, current = np.array(a["prior_after"]), a["current_after"]
        pf, pi = np.array(b["forget_probabilities_after"]), np.array(b["input_probabilities_after"])
    return {"steps": steps, "learning_rate": learning_rate, "target": target,
            "prpn_loss": prpn_losses, "on_lstm_loss": on_losses,
            "prpn_prior_final": prior.tolist(), "prpn_current_final": current,
            "on_forget_probabilities_final": pf.tolist(), "on_input_probabilities_final": pi.tolist()}


def make_figures(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.sans-serif": ["Microsoft JhengHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False})
    FIG.mkdir(parents=True, exist_ok=True)
    blue, orange, green = "#276583", "#ce6333", "#4b917a"
    x = np.arange(4)
    r = results["stick_breaking"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    axes[0].bar(x, r["boundary_probabilities"], color=blue)
    axes[1].bar(x, r["gates_by_cdf"], color=orange)
    for ax, values in zip(axes, [r["boundary_probabilities"], r["gates_by_cdf"]]):
        ax.set_xticks(x); ax.set(xlabel="過去記憶的位置 i", ylim=(0, 1.12))
        for k, value in enumerate(values): ax.text(k, value+0.025, f"{value:.3f}", ha="center")
    axes[0].set(title=r"邊界落在 i：$P(l_4=i)$", ylabel="機率")
    axes[1].set(title=r"位置 i 可以被讀：$g_i^4=P(l_4\leq i)$", ylabel="gate")
    fig.savefig(FIG/"boundary-and-gate.png", dpi=160); plt.close(fig)

    a = results["attention"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    axes[0].bar(x-0.18, a["base_attention"], width=0.36, color=blue, label="內容 attention")
    axes[0].bar(x+0.18, a["attention"], width=0.36, color=orange, label="乘 gate 後重新正規化")
    axes[0].set_xticks(x); axes[0].set(xlabel="記憶位置 i", ylabel="總和為 1 的權重", ylim=(0, .68))
    axes[0].legend()
    for k, value in enumerate(a["attention"]): axes[0].text(k+0.18, value+.015, f"{value:.3f}", ha="center", fontsize=10)
    ys = np.linspace(0, 1, 201)
    for tau, color in [(0., "#777777"), (2., blue), (20., orange)]:
        vals = [prpn_distances(current_distance=float(d), tau=tau)["gates_by_product"][0] for d in ys]
        axes[1].plot(ys, vals, color=color, label=f"τ={tau:g}")
    axes[1].set(xlabel=r"目前距離 $d_4$", ylabel=r"最遠位置的 gate $g_0^4$", title="溫度放大距離差，邊界變得陡峭")
    axes[1].legend()
    fig.savefig(FIG/"structured-attention.png", dpi=160); plt.close(fig)

    o = results["on_cell"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.2), constrained_layout=True)
    specs = [("forget_probabilities", "input_probabilities", "兩個切點各有自己的分布"),
             ("master_forget", "master_input", "CDF 決定保留與寫入的範圍"),
             ("overlap", None, "兩個 master gate 的重疊"),
             ("effective_forget", "effective_input", "重疊區再套用普通 LSTM gate")]
    for ax, (k1, k2, title) in zip(axes.flat, specs):
        ax.bar(x-0.16 if k2 else x, o[k1], width=.32 if k2 else .5, color=blue, label=k1)
        if k2: ax.bar(x+0.16, o[k2], width=.32, color=orange, label=k2)
        ax.set_xticks(x); ax.set(xlabel="chunk 的排序（左低、右高）", ylim=(0,1.12), title=title)
        ax.legend(fontsize=9)
    fig.savefig(FIG/"onlstm-master-gates.png", dpi=160); plt.close(fig)

    old = np.array(o["effective_forget"])*np.array(o["previous_cell"])
    new = np.array(o["effective_input"])*np.array(o["candidate"])
    fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
    ax.bar(x-.23, old, width=.23, color=blue, label="舊記憶 × effective forget")
    ax.bar(x, new, width=.23, color=orange, label="候選記憶 × effective input")
    ax.bar(x+.23, o["cell"], width=.23, color=green, label="相加得到新 cell")
    ax.axhline(0, color="#bbbbbb", linewidth=.8)
    for k, value in enumerate(o["cell"]): ax.text(k+.23, value+.08, f"{value:.3f}", ha="center")
    ax.set_xticks(x); ax.set(xlabel="chunk / cell index", ylabel="cell 值", ylim=(-.5,4.7),
                             title="index 1 寫進負值，index 3 完整保留舊記憶")
    ax.legend(loc="upper left")
    fig.savefig(FIG/"onlstm-cell-step.png", dpi=160); plt.close(fig)

    def draw_tree(ax, tree, title):
        cursor = [0]
        def layout(node, depth=0):
            if isinstance(node, str):
                p = (cursor[0], -depth)
                cursor[0] += 1
                ax.text(p[0], p[1]-.08, node, ha="center", va="top", fontsize=11)
                return p
            children = [layout(c, depth+1) for c in node]
            p = (sum(c[0] for c in children)/len(children), -depth)
            for c in children:
                ax.plot([p[0], c[0]], [p[1], c[1]], color=blue, linewidth=1.5)
            ax.scatter([p[0]], [p[1]], s=20, color=orange, zorder=3)
            return p
        layout(tree)
        ax.set_title(title, pad=15); ax.margins(x=.09, y=.14); ax.axis("off")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    draw_tree(axes[0], results["chinese_tree"]["tree"], "給定 distance 的中文手算樹")
    draw_tree(axes[1], results["english_binary_tree"]["tree"], "英文全右分支：多出一個 [2,5) 片段")
    fig.savefig(FIG/"trees-and-spans.png", dpi=160); plt.close(fig)

    trajectory = results["learning_trajectories"]
    fig, axes = plt.subplots(1, 2, figsize=(12,4.4), constrained_layout=True)
    for ax, key, title, color in zip(axes, ["prpn_loss", "on_lstm_loss"],
                                   ["PRPN：調整 syntactic distance", "ON-LSTM：調整兩個切點分布"], [blue, orange]):
        ax.plot(trajectory[key], marker="o", markersize=3, color=color)
        ax.set(xlabel="更新次數", ylabel="下一詞的 cross-entropy（nats）", title=title)
        ax.text(.97, .95, f"{trajectory[key][0]:.4f} → {trajectory[key][-1]:.4f}",
                transform=ax.transAxes, ha="right", va="top")
    fig.savefig(FIG/"language-loss-updates.png", dpi=160); plt.close(fig)


def make_notebook():
    cells = []
    def md(s):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)})
    def code(s):
        cells.append({"cell_type": "code", "metadata": {}, "source": s.splitlines(keepends=True),
                      "execution_count": None, "outputs": []})
    def src(fn):
        return inspect.getsource(fn)

    md("# 不給句法樹，LSTM 怎麼學出括號？\n\n"
       "配套 2019 莊永松的 PRPN／ON-LSTM 講義。每個算例的參數都在呼叫處，直接改值再執行。"
       "兩個小型語言模型只更新結構參數：固定記憶、普通 LSTM gate 與輸出矩陣，追下一詞 loss 如何改變 distance／master gate。")
    code("import json\nimport numpy as np\nnp.set_printoptions(precision=8, suppress=True)\n"
         "def show(x):\n    print(json.dumps(x, ensure_ascii=False, indent=2))\n\n"+src(softmax))
    md("## 1. 平均交叉熵、perplexity 與 BPC\n\n把正確詞機率改成自己的數列。perplexity 是正確詞機率的幾何平均取倒數；NLL 先相加再平均。")
    code(src(language_metrics)+"\nshow(language_metrics((1/3, 1/3, 1/3)))\n"
         "show(language_metrics((0.5, 0.25, 0.125)))\n"
         "bpc = 1.202\nprint('BPC 轉 perplexity:', 2**bpc)\n")
    md("## 2. 從右邊折棒，得到左邊界機率\n\nalpha[j-1] 對應 α_j；最左端收下剩餘機率。")
    code(src(stick_breaking)+"\nshow(stick_breaking((0.2, 0.8, 0.6)))\n")
    code(src(prpn_distances)+"\nfor tau in (0.0, 2.0, 20.0):\n"
         "    show(prpn_distances(prior_distances=(0.8, 0.2, 0.4), current_distance=0.5, tau=tau))\n")
    md("## 3. Gate 與內容 attention 相乘，再正規化\n\n先讀 unnormalized，再讀 normalizer；每個 attention 權重都會跟著 gate 重新分配。")
    code(src(structured_attention)+"\nshow(structured_attention())\n")
    code(src(predict_distance)+"\nshow(predict_distance(conv_feature=(0.3, 0.7), weight=(0.2, 0.4), bias=0.1))\n")
    md("## 4. 下一詞 loss 回傳到 PRPN 的距離\n\n"
       "固定四個記憶向量，gate 決定 structured attention；加權後的 h、c 送進 LSTM 更新，再預測三個候選詞。"
       "target 是正確下一詞的索引。這格把解析梯度一路寫出，learning_rate=0 時可只讀目前 loss 與梯度。")
    code(src(prpn_language_step)+"\nshow(prpn_language_step(prior_distances=(0.8, 0.2, 0.4), current_distance=0.5,"
         " tau=2.0, target=1, learning_rate=0.1))\n")
    md("## 5. cumax、兩個 master gate 與 cell 更新\n\n"
       "排序由左側短期 chunk 走向右側長期 chunk。forget 與 input 有各自的切點分布。")
    code(src(cumax)+"\nprobabilities = np.array([0.1, 0.2, 0.3, 0.4])\n"
         "print('logits:', np.log(probabilities))\nprint('cumax:', cumax(np.log(probabilities)))\n")
    code(src(on_lstm_step)+"\nshow(on_lstm_step())\n")
    code(src(hard_master_cases)+"\nshow(hard_master_cases(forget=0.7, inp=0.4, previous_cell=2., candidate=0.5))\n")
    code(src(chunk_parameters)+"\nshow(chunk_parameters(hidden_size=1150, input_size=400, chunk_size=10))\n"
         "show(chunk_parameters(hidden_size=1150, input_size=400, chunk_size=50))\n")
    md("## 6. 下一詞 loss 也能學 ON-LSTM 的切點\n\n"
       "累積和的反傳是反向累積和；接著再經 softmax Jacobian。兩組 logits 各自得到梯度。")
    code(src(on_language_step)+"\nshow(on_language_step(forget_probabilities=(0.1,0.2,0.3,0.4),"
         " input_probabilities=(0.4,0.3,0.2,0.1), target=1, learning_rate=0.1))\n")
    md("## 7. 照原作者的 active helper 把 distance 轉成樹\n\n"
       "找出 pivot，先組 (pivot, right)，再接 left。PRPN 與 ON-LSTM 的作者程式使用同一個 helper。"
       "下面的 distance 由本篇指定，修改任一個數字即可觀察括號變化。")
    code(src(distance_tree)+"\n"+src(bracketed)+"\n"+src(constituent_spans)+
         "\ntokens = ('今天','早上','我','在','學校','操場','跑步')\n"
         "distances = (0.,1.,6.,2.,1.5,1.,5.)\ntree = distance_tree(tokens, distances)\n"
         "print(bracketed(tree))\nshow(constituent_spans(tree))\n")
    code(src(span_score)+"\nshow(span_score(gold_spans=((1,5),(3,5)), predicted_spans=((1,5),(2,5),(3,5))))\n")
    code(src(f1_aggregation)+"\nshow(f1_aggregation(matched=(1,1), predicted=(1,9), gold=(1,9)))\n")
    md("## 8. 最小句對：把各詞的 log 機率加起來\n\n這格使用本篇指定的機率。可把兩句中某一詞的機率改掉，觀察偏好是否翻轉。")
    code(src(minimal_pair_score)+"\nshow(minimal_pair_score(grammatical=(0.4,0.3,0.8), ungrammatical=(0.4,0.3,0.2)))\n")
    md("## 9. 七種邏輯關係與句對特徵\n\n"
       "用非空、非全集的集合實算七種關係。U={1,2,3,4}；句子可理解為哪些世界讓它成立。")
    code(src(set_relation)+"\n"+src(logical_relations)+"\nshow(logical_relations())\n"
         "print('自己改一對:', set_relation({1,2},{2,3},{1,2,3,4}))\n")
    code(src(pair_features)+"\nshow(pair_features(h1=(1.,2.), h2=(3.,-1.)))\n")
    md("## 10. 把結構參數連續更新二十步\n\n"
       "普通 gate、候選內容與輸出矩陣固定，只有兩種結構機制的參數改變。改 target 或 learning_rate，再讀整條 loss。")
    code(src(learning_trajectories)+"\nshow(learning_trajectories(steps=20, learning_rate=0.5, target=1))\n")
    md("## 可直接試的變因\n\n"
       "1. 把 τ 改成 0，核對 α=.5 和幾何衰減的 gate。\n"
       "2. 把所有 gate 改成 1，讀回原始內容 attention。\n"
       "3. 對調兩個 master gate 的切點機率，觀察它們各自控制哪一項。\n"
       "4. 把中文 distance 的最大值移到「跑步」，重建整棵樹。\n"
       "5. 把正確下一詞 target 改成 0，對照兩組結構參數的梯度方向。\n\n"
       "完整手算、原片畫面、歷史實驗數字與練習解答都在配套講義。")
    namespace = {"__name__": "__main__"}
    count = 0
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        count += 1
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile("".join(cell["source"]), f"unsupervised-parsing-cell-{count}", "exec"), namespace)
        cell["execution_count"] = count
        if stream.getvalue():
            cell["outputs"] = [{"output_type": "stream", "name": "stdout",
                                "text": stream.getvalue().splitlines(keepends=True)}]
    nb = {"cells": cells, "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"}},
          "nbformat": 4, "nbformat_minor": 5}
    path = ROOT/"experiments/unsupervised_parsing_2019_follow_along.ipynb"
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return {"path": path.relative_to(ROOT).as_posix(), "cells": len(cells), "executed_code_cells": count}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = calculations()
    result["minimal_pair"] = minimal_pair_score()
    result["learning_trajectories"] = learning_trajectories()
    (OUT/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    make_figures(result)
    notebook = make_notebook()
    print(json.dumps({"notebook": notebook, "prpn_learning": result["prpn_learning"],
                      "on_cell": result["on_cell"], "on_learning": result["on_learning"],
                      "chinese_tree": result["chinese_tree"], "figures": [
                          p.relative_to(ROOT).as_posix() for p in sorted(FIG.glob("*.png"))]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
