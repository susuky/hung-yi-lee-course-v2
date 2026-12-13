"""Small, deterministic examples accompanying the 2017 course guide."""
from pathlib import Path
import itertools
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
PLOTS = OUT / "plots"
BLUE = "#276c92"
GREEN = "#32806d"
ORANGE = "#b35b3e"
GRAY = "#a5adb5"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12,
                     "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    path = PLOTS / (name + ".png")
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path.relative_to(ROOT))

def one_hot():
    a = np.eye(3, dtype=int)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.imshow(a, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, j in itertools.product(range(3), repeat=2):
        ax.text(j, i, str(a[i, j]), ha="center", va="center",
                color="white" if a[i, j] else "#233247", fontsize=18)
    ax.set(xticks=range(3), xticklabels=["slot A", "slot B", "slot C"],
           yticks=range(3), yticklabels=["class A", "class B", "class C"],
           title="Three distinct labels, three distinct one-hot vectors")
    fig.tight_layout()
    return {"vectors": a.tolist(), "figure": save(fig, "one-hot")}

def graph_states():
    states = list(itertools.product((0, 1), repeat=3))
    edges = [(0, 1), (0, 2), (1, 2)]
    pos = np.array([[0, 1], [-0.86, -0.5], [0.86, -0.5]])
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    rows = []
    for ax, state in zip(axes.flat, states):
        valid = sum(state) == 2
        for present, (a, b) in zip(state, edges):
            if present:
                ax.plot(pos[[a, b], 0], pos[[a, b], 1],
                        color=GREEN if valid else GRAY, lw=3, zorder=1)
        ax.scatter(pos[:, 0], pos[:, 1], s=360, color=BLUE, zorder=2)
        for label, (x, y) in zip("ABC", pos):
            ax.text(x, y, label, ha="center", va="center", color="white", weight="bold")
        ax.set(xlim=(-1.2, 1.2), ylim=(-.9, 1.4), aspect="equal")
        ax.axis("off")
        ax.set_title("".join(map(str, state)) + ("  tree" if valid else "  not a tree"),
                     color=GREEN if valid else "#4b5563")
        rows.append({"bits": list(state), "is_tree": valid})
    fig.suptitle("Bits are AB, AC, BC: exactly three of eight graphs are spanning trees", y=1.01)
    fig.tight_layout()
    return {"edge_order": ["AB", "AC", "BC"], "states": rows,
            "valid_count": sum(r["is_tree"] for r in rows),
            "figure": save(fig, "eight-graphs")}

def joint_distribution():
    states = list(itertools.product((0, 1), repeat=3))
    p = 2 / 3
    joint = np.array([1 / 3 if sum(s) == 2 else 0 for s in states])
    independent = np.array([p ** sum(s) * (1 - p) ** (3 - sum(s)) for s in states])
    marginals = np.array(states).T @ joint
    valid = np.array([sum(s) == 2 for s in states])
    x = np.arange(8)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - .18, joint, .36, label="Joint: uniform over the three trees", color=GREEN)
    ax.bar(x + .18, independent, .36, label="Independent edges, each p = 2/3", color=BLUE)
    ax.set(xticks=x, xticklabels=["".join(map(str, s)) for s in states],
           ylim=(0, .43), ylabel="Probability", xlabel="AB AC BC")
    ax.legend(loc="upper left", fontsize=10)
    for i in range(8):
        if independent[i]:
            ax.text(i + .18, independent[i] + .012, f"{independent[i]:.3f}",
                    ha="center", fontsize=9)
    fig.tight_layout()
    return {"states": [list(s) for s in states], "joint": joint.tolist(),
            "independent": independent.tolist(), "marginals": marginals.tolist(),
            "joint_tree_probability": float(joint[valid].sum()),
            "independent_tree_probability": float(independent[valid].sum()),
            "independent_triangle_probability": float(independent[-1]),
            "thresholded_marginals": (marginals >= .5).astype(int).tolist(),
            "figure": save(fig, "joint-versus-independent")}

def gradient_descent():
    steps = np.arange(11)
    traces = {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for lr, color in [(1., ORANGE), (.25, BLUE)]:
        w = np.array([(1 - 2 * lr) ** t for t in steps])
        loss = w ** 2
        gradient = 2 * w
        traces[str(lr)] = {"w": w.tolist(), "loss": loss.tolist(),
                           "abs_gradient": np.abs(gradient).tolist()}
        for ax, values in zip(axes, [w, loss, np.abs(gradient)]):
            ax.plot(steps, values, marker="o", ms=4, label=f"learning rate {lr:g}", color=color)
    for ax, title in zip(axes, ["Parameter w", "Loss L(w) = w squared", "Absolute gradient |2w|"]):
        ax.set(xlabel="Update number", title=title)
        ax.grid(alpha=.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=10, loc="lower center", bbox_to_anchor=(.5, -.04), ncol=2)
    fig.tight_layout(rect=(0, .09, 1, 1))
    return {"start": 1., "updates": 10, "traces": traces, "figure": save(fig, "flat-loss")}

def error_vs_loss():
    p = np.array([.55, .65, .8, .95])
    error = (p < .5).astype(float)
    loss = -np.log(p)
    logit_gradient = p - 1
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, values, title, color in zip(axes, [error, loss, logit_gradient],
                                       ["Classification error", "Cross-entropy: -ln(p)", "Logit gradient: p - 1"],
                                       [GRAY, BLUE, GREEN]):
        ax.plot(p, values, "o-", color=color, lw=2)
        for x, y in zip(p, values):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=9)
        ax.set(xlabel="Probability assigned to the correct class", title=title)
        ax.margins(x=.15, y=.3)
        ax.grid(alpha=.15)
    axes[0].set_ylim(-.1, .1)
    fig.tight_layout()
    return {"correct_class_probability": p.tolist(), "classification_error": error.tolist(),
            "cross_entropy": loss.tolist(), "logit_gradient": logit_gradient.tolist(),
            "figure": save(fig, "error-loss-gradient")}

def parameter_budgets():
    def count(widths):
        return [a * b + b for a, b in zip(widths, widths[1:])]
    shallow = [2, 80, 1]
    deep = [2, 8, 8, 8, 8, 8, 1]
    shallow_counts, deep_counts = count(shallow), count(deep)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    colors = ["#2c6c91", "#468ca4", "#64a4ad", "#82b7af", "#a3c8b2", "#bed7b7"]
    for y, counts in enumerate([shallow_counts, deep_counts]):
        start = 0
        for i, value in enumerate(counts):
            ax.barh(y, value, left=start, color=colors[i], edgecolor="white")
            if value >= 24:
                ax.text(start + value / 2, y, str(value), va="center", ha="center",
                        color="white" if i < 3 else "#233247")
            start += value
        ax.text(start + 4, y, str(start), va="center", weight="bold")
    ax.set(yticks=[0, 1], yticklabels=["2 -> 80 -> 1", "2 -> five 8-wide layers -> 1"],
           xlim=(0, 355), xlabel="Parameters, including biases",
           title="Equal parameter budgets: 321 in each architecture")
    ax.invert_yaxis()
    fig.tight_layout()
    return {"shallow": {"widths": shallow, "per_layer": shallow_counts, "total": sum(shallow_counts)},
            "deep": {"widths": deep, "per_layer": deep_counts, "total": sum(deep_counts)},
            "figure": save(fig, "parameter-budget")}

def cloud_budget():
    credit, rate, validity = 300., .8, 60.
    available_hours = credit / rate
    rows = []
    for h in [24, 8, 4]:
        used_hours = min(available_hours, h * validity)
        rows.append({"hours_per_day": h, "days_to_spend_all_credit": available_hours / h,
                     "hours_used_within_60_days": used_hours,
                     "spent_usd": used_hours * rate,
                     "unused_credit_usd": credit - used_hours * rate})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(3)
    axes[0].bar(x, [r["days_to_spend_all_credit"] for r in rows], color=BLUE)
    axes[0].axhline(60, color=ORANGE, ls="--", label="60-day historical window")
    axes[0].set(title="Days needed to spend USD 300", ylabel="Days", ylim=(0, 110))
    for i, r in enumerate(rows):
        axes[0].text(i, r["days_to_spend_all_credit"] + 2,
                     f'{r["days_to_spend_all_credit"]:.3f}', ha="center", fontsize=10)
    axes[0].legend(fontsize=9, loc="upper left")
    axes[1].bar(x, [r["spent_usd"] for r in rows], label="Spent by day 60", color=GREEN)
    axes[1].bar(x, [r["unused_credit_usd"] for r in rows],
                bottom=[r["spent_usd"] for r in rows], label="Unused credit", color=GRAY)
    axes[1].set(title="Credit at the end of the window", ylabel="USD", ylim=(0, 420))
    axes[1].legend(fontsize=9, loc="upper right")
    for ax in axes:
        ax.set_xticks(x, [f'{r["hours_per_day"]} h/day' for r in rows])
    fig.suptitle("2017 slide assumptions: USD 300, USD 0.80/hour, 60 days", y=1.02)
    fig.tight_layout()
    return {"source": "Spring introduction page 33, historical example",
            "credit_usd": credit, "usd_per_hour": rate, "validity_days": validity,
            "available_gpu_hours": available_hours,
            "continuous_days": available_hours / 24,
            "daily_plans": rows, "figure": save(fig, "historical-credit")}

def grade_weights():
    values = {"Spring": [20, 30, 20, 20, 30], "Fall": [18, 18, 18, 18, 25, 5]}
    labels = {"Spring": ["HW1", "HW2", "HW3", "HW4", "Final"],
              "Fall": ["A1", "A2", "A3", "A4", "Final", "Other"]}
    colors = ["#276c92", "#4d8fa6", "#729eae", "#9db4bf", "#32806d", "#b35b3e"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for y, term in enumerate(values):
        start = 0
        for i, (label, value) in enumerate(zip(labels[term], values[term])):
            ax.barh(y, value, left=start, color=colors[i], edgecolor="white")
            if value > 5:
                ax.text(start + value / 2, y, f"{label}\n{value}", ha="center", va="center",
                        color="white" if i in [0, 1, 4] else "#233247", fontsize=10)
            else:
                ax.text(start + value / 2, y, str(value), ha="center", va="center", color="white", fontsize=10)
                ax.annotate(f"{label} {value}", xy=(start + value / 2, y+.4),
                            xytext=(112, y+.67), ha="center", va="center", fontsize=10,
                            color="#233247", arrowprops={"arrowstyle":"-", "color":"#777"})
            start += value
        ax.text(start + 2, y, str(start), va="center", weight="bold")
    ax.axvline(100, color="#444", ls=":", alpha=.6)
    ax.set(yticks=[0, 1], yticklabels=list(values), xlim=(0, 130),
           xlabel="Sum of the percentages printed in the slides",
           title="Spring page 23: 120; Fall page 7: 102")
    ax.set_ylim(-.5, 1.85)
    ax.invert_yaxis()
    fig.tight_layout()
    return {"spring": {"labels": labels["Spring"], "weights": values["Spring"], "sum": sum(values["Spring"])},
            "fall": {"labels": labels["Fall"], "weights": values["Fall"], "sum": sum(values["Fall"])},
            "figure": save(fig, "printed-weights")}

def run_all():
    result = {name: function() for name, function in [
        ("one_hot", one_hot), ("graph_states", graph_states),
        ("joint_distribution", joint_distribution), ("gradient_descent", gradient_descent),
        ("error_vs_loss", error_vs_loss), ("parameter_budgets", parameter_budgets),
        ("cloud_budget", cloud_budget), ("grade_weights", grade_weights)]}
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result

if __name__ == "__main__":
    result = run_all()
    print(json.dumps({"examples": len(result), "figures": len(list(PLOTS.glob("*.png"))),
                      "results": str(OUT / "results.json")}))
