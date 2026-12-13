"""Correlated, unit-variance features: a worked normalization example.

This is a four-row linear-regression example constructed for the handout.
All preprocessing statistics are fixed from those four rows. The objective is
mean squared residual / 2, with no bias because both features and y are centered.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/normalization-english2021"
FIG = ROOT / "assets/figures/normalization-english2021"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
font_path = Path("C:/Windows/Fonts/msjh.ttc")
if font_path.exists():
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
plt.rcParams.update({"font.size": 13, "axes.unicode_minus": False, "figure.dpi": 160})

def make_example():
    u = np.array([-1., -1., 1., 1.])
    v = np.array([-1., 1., -1., 1.])
    z = np.column_stack([u, (99*u + 20*v)/101])
    target = np.array([2., -1.])
    y = z @ target
    h = z.T @ z / len(z)
    # Columns are the sum and difference directions, each divided by its std.
    rotation = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    curvatures = np.array([200/101, 2/101])
    whitening = rotation @ np.diag(1 / np.sqrt(curvatures))
    q = z @ whitening
    white_target = np.linalg.solve(whitening, target)
    return dict(u=u, v=v, z=z, target=target, y=y, h=h,
                rotation=rotation, curvatures=curvatures,
                whitening=whitening, q=q, white_target=white_target)

def gradient_descent(a, y, steps=500, learning_rate=None):
    h = a.T @ a / len(a)
    rate = 1 / np.linalg.eigvalsh(h)[-1] if learning_rate is None else learning_rate
    w = np.zeros(a.shape[1])
    history = []
    for step in range(steps + 1):
        residual = a @ w - y
        history.append({"step": step, "weights": w.copy(),
                        "loss": float(residual @ residual / (2*len(a)))})
        w = w - rate * (a.T @ residual / len(a))
    return rate, history

def arrays_to_lists(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: arrays_to_lists(v) for k, v in value.items()}
    if isinstance(value, list):
        return [arrays_to_lists(v) for v in value]
    return value

def figures(d, std_history, white_history):
    colors = ["#177c91", "#d08420", "#5774c7", "#b35d87"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.3), constrained_layout=True)
    for ax, data, title, xlabel, ylabel, text in [
        (axes[0], d["z"], "每欄已經平均 0、變異數 1", r"$z_1$", r"$z_2$",
         "相關係數 = 99/101，約 0.9802"),
        (axes[1], d["q"], "先轉到和／差方向，再各自縮放", r"$q_+$", r"$q_-$",
         "兩欄的變異數 = 1；共變異數 = 0"),
    ]:
        ax.axhline(0, color="#c5ccd0", lw=.8)
        ax.axvline(0, color="#c5ccd0", lw=.8)
        for i, point in enumerate(data):
            ax.scatter(*point, color=colors[i], s=70, zorder=3)
            ax.annotate(str(i+1), point, xytext=(6, 7), textcoords="offset points")
        ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), xlabel=xlabel, ylabel=ylabel)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=14, pad=14)
        ax.text(.5, -.20, text, transform=ax.transAxes, ha="center", fontsize=12)
        ax.grid(alpha=.17)
    fig.savefig(FIG / "01-correlated-features.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.6), constrained_layout=True)
    configs = [
        (axes[0], d["h"], d["target"], std_history,
         (-.5, 2.5), (-1.5, 1.5), "各欄標準化：谷底仍是斜的",
         r"$\theta_1$", r"$\theta_2$"),
        (axes[1], d["q"].T @ d["q"] / 4, d["white_target"], white_history,
         (-.4, 1.6), (-.7, 1.3), "Whitening：兩個方向曲率相同",
         r"$\alpha_+$", r"$\alpha_-$"),
    ]
    for ax, h, target, hist, xlim, ylim, title, xlabel, ylabel in configs:
        xx, yy = np.meshgrid(np.linspace(*xlim, 450), np.linspace(*ylim, 450))
        error = np.stack([xx-target[0], yy-target[1]], axis=-1)
        loss = np.einsum("...i,ij,...j->...", error, h, error) / 2
        ax.contour(xx, yy, loss, levels=[.002, .01, .04, .1, .25, .54, 1.],
                   colors="#97b9c6", linewidths=1)
        count = 101 if ax is axes[0] else 2
        path = np.array([row["weights"] for row in hist[:count]])
        ax.plot(path[:, 0], path[:, 1], color="#c76c25", linewidth=2)
        ax.scatter(0, 0, color="#263e50", s=45, zorder=4)
        ax.annotate("起點", (0, 0), xytext=(-27, -20), textcoords="offset points")
        for k in ([1, 10, 100] if ax is axes[0] else [1]):
            p = hist[k]["weights"]
            ax.scatter(*p, s=38, color="#c76c25", zorder=4)
            offset = (7, 8) if k != 10 else (8, -18)
            ax.annotate(f"{k} 步", p, xytext=offset, textcoords="offset points", fontsize=11)
        ax.scatter(*target, marker="*", s=170, color="#237a59", zorder=5)
        ax.annotate("最小值", target, xytext=(8, -21), textcoords="offset points", color="#237a59")
        ax.set(xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel=ylabel)
        ax.set_title(title, fontsize=14, pad=14)
        ax.set_aspect("equal")
        ax.grid(alpha=.12)
    fig.savefig(FIG / "02-gradient-paths.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)

def main():
    d = make_example()
    eta, standard = gradient_descent(d["z"], d["y"])
    eta_white, white = gradient_descent(d["q"], d["y"], learning_rate=1.)
    fast_target = np.array([1., 1.])
    fast_y = d["z"] @ fast_target
    _, fast = gradient_descent(d["z"], fast_y, steps=1, learning_rate=eta)
    retained_steps = [0, 1, 10, 100, 300, 500]
    result = {
        "setting": "Self-authored four-row, centered linear regression; L=||A w-y||^2/(2N).",
        "data": d,
        "feature_means": d["z"].mean(axis=0),
        "feature_variances": d["z"].var(axis=0),
        "correlation": 99/101,
        "standard_hessian_eigenvalues": np.linalg.eigvalsh(d["h"]),
        "condition_number": 100.,
        "white_hessian": d["q"].T @ d["q"] / 4,
        "learning_rates": {"standard": eta, "white": eta_white},
        "standard_selected_steps": [standard[k] for k in retained_steps],
        "white_selected_steps": [white[k] for k in [0, 1]],
        "white_first_step_mapped_to_theta": d["whitening"] @ white[1]["weights"],
        "target_prediction_difference": float(np.max(np.abs(d["z"] @ d["target"] - d["q"] @ d["white_target"]))),
        "slow_error_multiplier_per_step": .99,
        "fast_error_multiplier_per_step": 0.,
        "slow_error_remaining_at_100": .99**100,
        "fast_direction_target": fast_target,
        "fast_direction_after_one_step": fast[1],
    }
    (OUT / "results.json").write_text(json.dumps(arrays_to_lists(result), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    figures(d, standard, white)
    print(json.dumps(arrays_to_lists({k: v for k, v in result.items() if k != "standard_history"}), ensure_ascii=False, indent=2))
    print("Figures:", *(str(p.relative_to(ROOT)) for p in sorted(FIG.glob("*.png"))))

if __name__ == "__main__":
    main()
