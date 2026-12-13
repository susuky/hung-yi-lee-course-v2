"""Small sequence-to-set objectives and an OCD prefix example.

The two-label conditional tables and all model probabilities are constructed
for this handout. The OCD target set and the B,C,A,D,EOS trajectory follow
Table 1 of Tsai & Lee (arXiv:1909.03434v1). We hold that trajectory fixed when
taking one local update; these independent logit tables expose the objective.
"""
from pathlib import Path
import itertools
import json
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/transformer-english2021"
FIG = ROOT / "assets/figures/transformer-english2021"
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

def two_label_initial():
    # start: A,B,EOS; after A: B,EOS; after B: A,EOS.
    return torch.log(torch.tensor([.5, .3, .2, .6, .4, .8, .2]))

def sequence_log_probs(z):
    start = torch.log_softmax(z[:3], dim=0)
    after_a = torch.log_softmax(z[3:5], dim=0)
    after_b = torch.log_softmax(z[5:7], dim=0)
    # At AB or BA, the only remaining action is EOS with probability 1.
    return torch.stack([
        start[2], start[0] + after_a[1], start[1] + after_b[1],
        start[0] + after_a[0], start[1] + after_b[0],
    ])

def objective(z, name):
    lp = sequence_log_probs(z)
    if name == "fixed_AB":
        return -lp[3]
    if name == "uniform_order":
        return -(lp[3] + lp[4]) / 2
    if name == "set_marginal":
        return -torch.logsumexp(lp[3:5], dim=0)
    raise ValueError(name)

def two_label_example(rate=.2):
    initial = two_label_initial()
    lp = sequence_log_probs(initial)
    probs = lp.exp()
    rows = []
    for name in ["fixed_AB", "uniform_order", "set_marginal"]:
        z = initial.clone().requires_grad_()
        loss = objective(z, name)
        gradient, = torch.autograd.grad(loss, z)
        updated = z.detach() - rate * gradient
        updated_paths = sequence_log_probs(updated).exp()
        rows.append({
            "objective": name, "loss_before": loss.item(),
            "gradient": gradient.tolist(), "logits_after": updated.tolist(),
            "loss_after": objective(updated, name).item(),
            "path_probabilities_after": updated_paths.tolist(),
            "set_probability_after": updated_paths[3:5].sum().item(),
        })
    posterior = probs[3:5] / probs[3:5].sum()
    return {
        "meaning": "A and B are distinct labels; EOS ends the sequence.",
        "parameter_order": ["start:A", "start:B", "start:EOS",
                            "after A:B", "after A:EOS",
                            "after B:A", "after B:EOS"],
        "sequence_order": ["EOS", "A EOS", "B EOS", "A B EOS", "B A EOS"],
        "initial_logits": initial.tolist(),
        "path_probabilities": probs.tolist(),
        "set_order": ["empty", "{A}", "{B}", "{A,B}"],
        "set_probabilities": [*probs[:3].tolist(), probs[3:5].sum().item()],
        "fixed_BA_loss": -lp[4].item(),
        "posterior_order_weights": posterior.tolist(),
        "learning_rate": rate, "updates": rows,
    }

LABELS = ["A", "B", "C", "D"]
VOCAB = LABELS + ["EOS"]
TARGET = {"A", "B", "D"}
TRACE = ["B", "C", "A", "D", "EOS"]

def set_reward(target, sequence):
    predicted = set(sequence) - {"EOS"}
    return -len(target - predicted) - len(predicted - target)

def best_completion_values(prefix):
    """Enumerate this four-label example to make max-over-completions concrete."""
    seen = set(prefix)
    values = {}
    for action in [label for label in VOCAB if label not in seen]:
        if action == "EOS":
            values[action] = {"q": set_reward(TARGET, prefix), "suffix": []}
            continue
        remaining = [label for label in LABELS if label not in seen | {action}]
        best = None
        best_suffix = None
        for n in range(len(remaining) + 1):
            for suffix in itertools.permutations(remaining, n):
                reward = set_reward(TARGET, prefix + [action] + list(suffix))
                if best is None or reward > best:
                    best, best_suffix = reward, list(suffix)
        values[action] = {"q": best, "suffix": best_suffix + ["EOS"]}
    return values

def ocd_example(rate=.2):
    raw = torch.tensor([
        [.20, .35, .25, .15, .05],
        [.15, .10, .50, .20, .05],
        [.40, .10, .20, .20, .10],
        [.10, .10, .15, .55, .10],
        [.05, .05, .05, .05, .80],
    ])
    targets = []
    allowed = []
    records = []
    prefix = []
    for step, action in enumerate(TRACE):
        remaining = TARGET - set(prefix)
        target = [float(v in remaining) / len(remaining) if remaining
                  else float(v == "EOS") for v in VOCAB]
        mask = [v not in prefix for v in VOCAB]
        targets.append(target)
        allowed.append(mask)
        q = best_completion_values(prefix)
        records.append({
            "prefix": prefix.copy(), "chosen_action": action,
            "remaining_targets": sorted(remaining), "optimal_completion": q,
            "target_policy": target,
        })
        if action != "EOS":
            prefix.append(action)
    targets = torch.tensor(targets)
    allowed = torch.tensor(allowed, dtype=torch.bool)
    z = raw.log().requires_grad_()
    log_p = torch.log_softmax(z, dim=-1)
    # Eq. 3 gives the unmasked model distribution used in Eq. 10.
    ce_by_step = -(targets * log_p).sum(dim=-1)
    target_entropy = -(targets * targets.clamp_min(1e-300).log()).sum(dim=-1)
    kl_by_step = ce_by_step - target_entropy
    loss = ce_by_step.sum()
    gradient, = torch.autograd.grad(loss, z)
    updated = z.detach() - rate * gradient
    updated_log_p = torch.log_softmax(updated, dim=-1)
    # Eq. 4-5 mask previously produced labels when sampling the next token.
    sampling = torch.softmax(z.detach().masked_fill(~allowed, -torch.inf), dim=-1)
    after_sampling = torch.softmax(updated.masked_fill(~allowed, -torch.inf), dim=-1)
    trace_probability = math.prod(
        sampling[i, VOCAB.index(action)].item() for i, action in enumerate(TRACE))
    for i, record in enumerate(records):
        record.update({
            "model_probability": raw[i].tolist(),
            "sampling_probability": sampling[i].tolist(),
            "cross_entropy": ce_by_step[i].item(),
            "target_entropy": target_entropy[i].item(),
            "kl": kl_by_step[i].item(),
            "gradient": gradient[i].tolist(),
            "model_probability_after": updated_log_p[i].exp().tolist(),
            "sampling_probability_after": after_sampling[i].tolist(),
        })
    after_ce = -(targets * updated_log_p).sum()
    return {
        "vocabulary": VOCAB, "target_set": sorted(TARGET),
        "fixed_trace": TRACE, "trace_probability": trace_probability,
        "final_set_reward": set_reward(TARGET, TRACE),
        "learning_rate": rate, "rows": records,
        "cross_entropy_sum": loss.item(),
        "target_entropy_sum": target_entropy.sum().item(),
        "kl_sum": kl_by_step.sum().item(),
        "cross_entropy_sum_after": after_ce.item(),
        "kl_sum_after": (after_ce - target_entropy.sum()).item(),
    }

def draw_figures(result):
    FIG.mkdir(parents=True, exist_ok=True)
    font_path = Path("C:/Windows/Fonts/msjh.ttc")
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=font_path).get_name(),
        "font.size": 12, "axes.unicode_minus": False, "figure.dpi": 160,
    })
    two = result["two_labels"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    names = ["EOS", "A → EOS", "B → EOS", "A → B → EOS", "B → A → EOS"]
    colors = ["#74889c"] * 3 + ["#c35a42", "#de9c73"]
    for ax, labels, values, cs, title in [
        (axes[0], names, two["path_probabilities"], colors, "按輸出順序計算"),
        (axes[1], ["空集合", "{A}", "{B}", "{A, B}"],
         two["set_probabilities"], ["#74889c"] * 3 + ["#c35a42"], "把同一集合的路徑相加"),
    ]:
        y = np.arange(len(labels))
        ax.barh(y, values, color=cs, height=.65)
        for yi, val in zip(y, values):
            ax.text(val + .012, yi, f"{val:.2f}", va="center")
        ax.set(yticks=y, yticklabels=labels, xlim=(0, .65), xlabel="機率", title=title)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIG / "01-sequences-and-sets.png", bbox_inches="tight")
    plt.close(fig)

    updates = two["updates"]
    grad = np.array([u["gradient"] for u in updates])
    fig, axes = plt.subplots(2, 1, figsize=(11.8, 7), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.25, 1]})
    axes[0].imshow(grad, cmap="RdBu", vmin=-.5, vmax=.5, aspect="auto")
    for i in range(3):
        for j in range(7):
            axes[0].text(j, i, f"{grad[i,j]:+.3f}", ha="center", va="center",
                         color="white" if abs(grad[i,j]) > .3 else "#161b22")
    axes[0].set(xticks=np.arange(7), xticklabels=["起點 A", "起點 B", "起點 EOS",
                "A 後 B", "A 後 EOS", "B 後 A", "B 後 EOS"],
                yticks=np.arange(3), yticklabels=["固定 AB", "兩種順序平均", "集合機率"],
                title="同一組初值，三種損失對七個 logit 的梯度")
    path_rows = np.array([two["path_probabilities"]] +
                        [u["path_probabilities_after"] for u in updates])
    y = np.arange(4)
    axes[1].barh(y, path_rows[:, 3], label="AB → EOS", color="#c35a42")
    axes[1].barh(y, path_rows[:, 4], left=path_rows[:, 3],
                 label="BA → EOS", color="#de9c73")
    for yi, value in zip(y, path_rows[:, 3:5].sum(axis=1)):
        axes[1].text(value + .008, yi, f"{value:.6f}", va="center")
    axes[1].set(yticks=y, yticklabels=["更新前", "固定 AB", "兩種順序平均", "集合機率"],
                xlim=(0, .75), xlabel="集合 {A,B} 的機率", title="各自做一次 SGD：學習率 0.2")
    axes[1].invert_yaxis()
    axes[1].legend(loc="lower right")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.savefig(FIG / "02-objective-gradients.png", bbox_inches="tight")
    plt.close(fig)

    rows = result["ocd"]["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3), constrained_layout=True)
    for ax, key, title in [
        (axes[0], "model_probability", "指定的模型分布 p：算 loss"),
        (axes[1], "sampling_probability", "遮掉已輸出標籤：抽下一步"),
        (axes[2], "target_policy", "OCD 目標：尚未輸出的正確標籤"),
    ]:
        values = np.array([r[key] for r in rows])
        ax.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{values[i,j]:.2f}", ha="center", va="center",
                        color="white" if values[i,j] > .55 else "#161b22")
        ax.set(xticks=np.arange(5), xticklabels=VOCAB, yticks=np.arange(5),
               yticklabels=["空前綴", "B", "B,C", "B,C,A", "B,C,A,D"], title=title,
               xlabel="下一個輸出")
    axes[0].set_ylabel("已生成的前綴")
    fig.savefig(FIG / "03-ocd-prefix-targets.png", bbox_inches="tight")
    plt.close(fig)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "environment": {"torch": torch.__version__, "numpy": np.__version__,
                        "device": "cpu", "dtype": "float64"},
        "two_labels": two_label_example(), "ocd": ocd_example(),
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    draw_figures(result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
