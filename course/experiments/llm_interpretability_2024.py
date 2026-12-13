"""Re-runnable, author-created examples for the 2024 interpretability lesson."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/llm-interpretability-2024"
FIG = ROOT / "assets/experiments/llm-interpretability-2024"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

def attention_intervention():
    weights = np.array([0.8, 0.2])
    values = np.array([0., 10.])
    output = float(weights @ values)
    changed = []
    for i in range(2):
        v = values.copy()
        v[i] = 0.
        changed.append(float(weights @ v))
    result = {"weights": weights.tolist(), "values": values.tolist(),
              "weighted_contributions": (weights * values).tolist(),
              "output": output, "zero_value_outputs": changed,
              "output_differences": [z - output for z in changed],
              "intervention": "Keep attention weights fixed; set one scalar value to zero."}
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(["Original", "Zero value 1", "Zero value 2"],
                  [output, *changed], color=["#1f7188", "#5e92a0", "#ce6a43"])
    ax.bar_label(bars, fmt="%.1f", padding=3)
    low, high = min(0., output, *changed), max(0., output, *changed)
    padding = max(1., high-low) * 0.2
    ax.set_ylim(low-padding if low < 0 else 0, high+padding)
    ax.set_ylabel("Attention weighted sum")
    ax.set_title("Fixed-weight value intervention")
    fig.tight_layout(); fig.savefig(FIG / "attention-values.png", dpi=150); plt.close(fig)
    return result

def sigmoid(z):
    return 1. / (1. + np.exp(-np.clip(z, -40, 40)))

def fit_logistic(x, y, steps=2000, lr=0.1):
    design = np.column_stack([x, np.ones(len(x))])
    w = np.zeros(design.shape[1])
    for _ in range(steps):
        w -= lr * (design.T @ (sigmoid(design @ w) - y)) / len(y)
    return w

def predict_logistic(x, w):
    return sigmoid(np.column_stack([x, np.ones(len(x))]) @ w)

def probe_comparison():
    train = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    test = np.array([[-2., -3.], [-2., 3.], [2., -3.], [2., 3.]])
    train_y = (train[:, 0] * train[:, 1] > 0).astype(int)
    test_y = (test[:, 0] * test[:, 1] > 0).astype(int)
    linear = fit_logistic(train, train_y)
    product = fit_logistic(np.prod(train, axis=1, keepdims=True), train_y)
    lp = predict_logistic(test, linear)
    pp = predict_logistic(np.prod(test, axis=1, keepdims=True), product)
    la = float(np.mean((lp >= 0.5) == test_y))
    pa = float(np.mean((pp >= 0.5) == test_y))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(test[:, 0], test[:, 1], c=test_y, cmap="coolwarm",
                    vmin=0, vmax=1, s=140, edgecolor="black")
    for i, (x, y) in enumerate(test):
        axes[0].annotate(f"label {test_y[i]}", (x, y), xytext=(0, 12),
                         textcoords="offset points", ha="center")
    axes[0].set(xlim=(-3,3), ylim=(-4,4), xlabel="Representation x1",
                ylabel="Representation x2", title="Held-out coordinates")
    bars = axes[1].bar(["Linear logistic", "Product feature + logistic"],
                       [la, pa], color=["#ce6a43", "#1f7188"])
    axes[1].bar_label(bars, fmt="%.2f", padding=3)
    axes[1].set(ylim=(0,1.15), ylabel="Test accuracy", title="Same representations, different probes")
    fig.tight_layout(); fig.savefig(FIG / "probe-readout.png", dpi=150); plt.close(fig)
    return {"train_x": train.tolist(), "train_y": train_y.tolist(),
            "test_x": test.tolist(), "test_y": test_y.tolist(),
            "linear_logistic_weights_bias": linear.tolist(),
            "product_logistic_weights_bias": product.tolist(),
            "linear_test_probabilities": lp.tolist(), "product_test_probabilities": pp.tolist(),
            "linear_test_accuracy": la, "product_test_accuracy": pa,
            "steps": 2000, "learning_rate": 0.1,
            "note": "The linear probe receives the two original coordinates. The product probe receives only x1*x2. Both probes fit train_x/train_y and are evaluated on test_x/test_y."}

def projection_example():
    x = np.array([[0.,0.,0.],[0.,0.,3.],[1.,1.,0.],[1.,1.,3.]])
    xy, xz = x[:,[0,1]], x[:,[0,2]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].scatter(xy[:,0], xy[:,1], s=160, color="#1f7188")
    axes[0].annotate("A, B", (0,0), xytext=(10,10), textcoords="offset points")
    axes[0].annotate("C, D", (1,1), xytext=(10,10), textcoords="offset points")
    axes[0].set(xlabel="x", ylabel="y", title="XY: depth overlaps")
    axes[0].margins(0.3)
    axes[1].scatter(xz[:,0], xz[:,1], c=[0,1,0,1], cmap="coolwarm", s=120, edgecolor="black")
    for label, (a,b) in zip("ABCD", xz):
        axes[1].annotate(label, (a,b), xytext=(8,5), textcoords="offset points")
    axes[1].set(xlabel="x", ylabel="z", title="XZ: depth is visible")
    axes[1].margins(0.2)
    fig.tight_layout(); fig.savefig(FIG / "projection-directions.png", dpi=150); plt.close(fig)
    return {"points_3d": x.tolist(), "xy": xy.tolist(), "xz": xz.tolist(),
            "distance_A_B_3d": float(np.linalg.norm(x[0]-x[1])),
            "distance_A_B_xy": float(np.linalg.norm(xy[0]-xy[1])),
            "distance_A_B_xz": float(np.linalg.norm(xz[0]-xz[1]))}

def score_calibration(p, outcomes):
    groups = []
    for value in np.unique(p):
        selected = np.isclose(p, value)
        groups.append({"confidence":float(value), "count":int(selected.sum()),
                       "accuracy":float(np.mean(outcomes[selected]))})
    ece = sum(g["count"] / len(p) * abs(g["accuracy"] - g["confidence"]) for g in groups)
    return {"accuracy":float(np.mean(outcomes)), "mean_confidence":float(np.mean(p)),
            "ece":float(ece), "brier":float(np.mean((p-outcomes)**2)), "bins":groups}

def calibration_example():
    outcomes = np.array([1]*6 + [0]*4 + [1]*9 + [0])
    calibrated = np.array([0.6]*10 + [0.9]*10)
    overconfident = np.array([0.95]*20)
    ca = score_calibration(calibrated, outcomes)
    ov = score_calibration(overconfident, outcomes)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0,1],[0,1], linestyle="--", color="#8d99a3", label="Confidence = accuracy")
    ax.plot([b["confidence"] for b in ca["bins"]], [b["accuracy"] for b in ca["bins"]],
            "o-", color="#1f7188", label="Grouped forecasts")
    alt_label = f"All forecasts {ov['bins'][0]['confidence']:g}" if len(ov["bins"]) == 1 else "Alternative forecasts"
    ax.plot([b["confidence"] for b in ov["bins"]], [b["accuracy"] for b in ov["bins"]],
            "s-", color="#ce6a43", markersize=9, label=alt_label)
    ax.text(.04, .50, f"{len(outcomes)} cases: {int(outcomes.sum())} correct",
            transform=ax.transAxes)
    ax.set(xlim=(0,1.02), ylim=(0,1.02), xlabel="Reported confidence",
           ylabel="Observed accuracy", title="Same answers, different calibration")
    ax.legend(loc="upper left"); ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(FIG / "confidence-calibration.png", dpi=150); plt.close(fig)
    return {"outcomes":outcomes.tolist(), "grouped_probabilities":calibrated.tolist(),
            "overconfident_probabilities":overconfident.tolist(),
            "grouped":ca, "overconfident":ov,
            "binning":"Group by each exact reported confidence in this finite author-created example."}

def run_all():
    result = {"source":"Author-created numeric examples; no pretrained LLM measurements.",
              "attention":attention_intervention(), "probe":probe_comparison(),
              "projection":projection_example(), "calibration":calibration_example()}
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return result

if __name__ == "__main__":
    print(json.dumps(run_all(), ensure_ascii=False, indent=2))
