"""Numerical extensions for the 2021 English optimization lectures."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/optimization-english2021-extensions"
FIG = ROOT / "assets/figures/optimization-english2021-extensions"


def curvature_sectors():
    rows = []
    for negative_magnitude in (0.1, 1.0, 10.0):
        H = np.diag([-negative_magnitude, 1.0])
        half_angle = math.atan(math.sqrt(negative_magnitude))
        rows.append({
            "H": H,
            "eigenvalues": np.linalg.eigvalsh(H),
            "positive_eigenvalue_ratio": 0.5,
            "negative_sector_half_angle_radians": half_angle,
            "negative_total_angle_radians": 4 * half_angle,
            "uniform_angle_negative_fraction": 2 * half_angle / math.pi,
            "quadratic_at_x_axis": -0.5 * negative_magnitude,
            "quadratic_at_45_degrees": 0.25 * (1 - negative_magnitude),
            "quadratic_at_y_axis": 0.5,
        })
    return rows


def mean_loss(theta):
    x, y = theta
    return float(x * x + (y * y - 1) ** 2)


def mean_gradient(theta):
    x, y = theta
    return np.array([2 * x, 4 * y * (y * y - 1)], dtype=np.float64)


def noise_projection():
    eta, amplitude = 0.1, 0.2
    negative_direction = np.array([0.0, 1.0])
    cases = {}
    for name, axis in [("horizontal", [1.0, 0.0]), ("vertical", [0.0, 1.0])]:
        q = np.array(axis)
        covariance = amplitude ** 2 * np.outer(q, q)
        theta = np.zeros(2, dtype=np.float64)
        trace = [{"step": 0, "theta": theta.copy(), "loss": mean_loss(theta)}]
        chosen_batch_gradient = mean_gradient(theta) + amplitude * q
        theta -= eta * chosen_batch_gradient
        trace.append({"step": 1, "theta": theta.copy(), "loss": mean_loss(theta)})
        for step in range(2, 22):
            theta -= eta * mean_gradient(theta)
            trace.append({"step": step, "theta": theta.copy(), "loss": mean_loss(theta)})
        cases[name] = {
            "q": q,
            "two_batch_gradients_at_origin": [amplitude * q, -amplitude * q],
            "full_mean_gradient_at_origin": [0.0, 0.0],
            "noise_covariance": covariance,
            "noise_variance_in_negative_direction": float(
                negative_direction @ covariance @ negative_direction),
            "trace": trace,
        }
    return {
        "objective": "F(x,y) = x^2 + (y^2 - 1)^2",
        "batch_objectives": "ell_plus/minus = F +/- 0.2 q^T theta",
        "protocol": "One plus-batch step, then 20 full-mean gradient steps.",
        "eta": eta,
        "noise_amplitude": amplitude,
        "H_at_origin": [[2.0, 0.0], [0.0, -4.0]],
        "negative_eigenvector": negative_direction,
        "full_gradient_from_origin_stays_at": [0.0, 0.0],
        "full_gradient_from_origin_loss": 1.0,
        "cases": cases,
    }


def quadratic_loss(theta, H):
    return float(0.5 * theta @ H @ theta)


def momentum_vectors():
    H = np.diag([1.0, 4.0])
    eta, beta = 0.2, 0.8
    theta = np.array([2.0, 1.0])
    movement = np.zeros(2)
    rows = []
    for step in range(1, 4):
        before = theta.copy()
        gradient = H @ before
        memory = beta * movement
        current = -eta * gradient
        movement = memory + current
        theta = before + movement
        rows.append({
            "step": step,
            "theta_before": before,
            "gradient": gradient,
            "retained_movement": memory,
            "current_gradient_step": current,
            "new_movement": movement.copy(),
            "theta_after": theta.copy(),
            "loss_before": quadratic_loss(before, H),
            "loss_after": quadratic_loss(theta, H),
            "first_order_change": float(gradient @ movement),
            "quadratic_change": float(0.5 * movement @ H @ movement),
        })
    before = rows[2]["theta_before"]
    gradient = H @ before
    reset_movement = -eta * gradient
    reset_theta = before + reset_movement
    return {
        "objective": "L(theta) = (theta_1^2 + 4 theta_2^2)/2",
        "H": H,
        "eta": eta,
        "beta": beta,
        "initial_theta": [2.0, 1.0],
        "initial_movement": [0.0, 0.0],
        "steps": rows,
        "reset_before_step_3": {
            "theta_before": before,
            "gradient": gradient,
            "movement": reset_movement,
            "theta_after": reset_theta,
            "loss_after": quadratic_loss(reset_theta, H),
            "first_order_change": float(gradient @ reset_movement),
            "quadratic_change": float(0.5 * reset_movement @ H @ reset_movement),
        },
    }


def figure_sectors(rows):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), constrained_layout=True)
    angles = np.linspace(0.0, 2 * math.pi, 1001)
    for ax, row in zip(axes, rows):
        H = row["H"]
        a = -H[0, 0]
        half = row["negative_sector_half_angle_radians"]
        ax.fill(np.cos(angles), np.sin(angles), color="#eef0f2")
        for center in (0.0, math.pi):
            phi = np.linspace(center - half, center + half, 160)
            ax.fill(np.r_[0.0, np.cos(phi), 0.0],
                    np.r_[0.0, np.sin(phi), 0.0], color="#42a89c")
            for boundary in (center - half, center + half):
                ax.plot([0, math.cos(boundary)], [0, math.sin(boundary)],
                        color="#287568", linewidth=1)
        ax.plot(np.cos(angles), np.sin(angles), color="#263746", linewidth=1.2)
        ax.axhline(0, color="#7c8792", linewidth=.7)
        ax.axvline(0, color="#7c8792", linewidth=.7)
        ax.set_aspect("equal")
        ax.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15),
               xticks=[-1, 0, 1], yticks=[-1, 0, 1],
               xlabel="v1", ylabel="v2")
        ax.set_title(f"H = diag(-{a:g}, 1)\n"
                     f"Negative angle: {100 * row['uniform_angle_negative_fraction']:.3f}%")
    fig.suptitle("Same 1/2 positive eigenvalue ratio; different downhill sectors\n"
                 "Green: v^T H v < 0, with unit-length directions and uniform angle", fontsize=13)
    fig.savefig(FIG / "01-negative-curvature-sectors.png", dpi=120)
    plt.close(fig)


def figure_noise(result):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    xx, yy = np.meshgrid(np.linspace(-.027, .027, 160),
                         np.linspace(-.027, .027, 160))
    values = xx**2 + (yy**2 - 1)**2
    axes[0].contour(xx, yy, values,
                    levels=[.9988, .9992, .9996, 1, 1.0002, 1.0004],
                    colors="#abb5be", linewidths=.8)
    axes[0].plot(0, 0, "ko", markersize=5)
    for direction, color, label in [
        ((-.02, 0), "#d57b37", "horizontal noise"),
        ((0, -.02), "#237cbe", "vertical noise"),
    ]:
        axes[0].annotate("", xy=direction, xytext=(0, 0),
                         arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.5})
        axes[0].plot(*direction, "o", color=color, label=label)
    axes[0].set(aspect="equal", xlabel="x", ylabel="y",
                title="Same kick length: 0.02\nNegative-curvature direction is vertical")
    axes[0].legend(loc="upper left", fontsize=9)
    for name, color in [("horizontal", "#d57b37"), ("vertical", "#237cbe")]:
        rows = result["cases"][name]["trace"]
        axes[1].plot([r["step"] for r in rows], [r["loss"] for r in rows],
                     "o-", markersize=3, color=color, label=name)
    axes[1].axhline(1, color="#606b73", linestyle="--", label="full gradient from origin")
    axes[1].set(xlabel="Update (1 batch kick, then full gradient)", ylabel="F(x,y)",
                title="The direction of the noise determines the following path")
    axes[1].grid(alpha=.2)
    axes[1].legend(fontsize=9)
    fig.savefig(FIG / "02-noise-projection.png", dpi=120)
    plt.close(fig)


def figure_momentum(result):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=True)
    xx, yy = np.meshgrid(np.linspace(-.15, 2.3, 180),
                         np.linspace(-1.05, 1.35, 180))
    values = .5 * (xx**2 + 4 * yy**2)
    axes[0].contour(xx, yy, values, levels=[.1, .3, .6, 1.2, 2, 3, 4, 5],
                    colors="#c0c8ce", linewidths=.8)
    points = np.vstack([result["initial_theta"]] +
                       [r["theta_after"] for r in result["steps"]])
    axes[0].plot(points[:, 0], points[:, 1], "o-", color="#237cbe", label="keep momentum")
    for i, p in enumerate(points):
        axes[0].annotate(f"theta{i}", p, xytext=(5, 7), textcoords="offset points")
    before = result["steps"][2]["theta_before"]
    reset = result["reset_before_step_3"]["theta_after"]
    axes[0].plot([before[0], reset[0]], [before[1], reset[1]], "o--",
                 color="#d57b37", label="reset before step 3")
    axes[0].annotate("reset", reset, xytext=(5, 7), textcoords="offset points", color="#a65120")
    axes[0].set(xlabel="theta1", ylabel="theta2",
                title="A quadratic objective, eta=0.2, beta=0.8")
    axes[0].legend(fontsize=9)
    row = result["steps"][2]
    memory, current, combined = (
        row["retained_movement"], row["current_gradient_step"], row["new_movement"])
    for start, end, color, style in [
        (np.zeros(2), memory, "#237cbe", "-"),
        (memory, combined, "#259b76", "-"),
        (np.zeros(2), current, "#259b76", "--"),
        (np.zeros(2), combined, "#263746", "-"),
    ]:
        axes[1].annotate("", xy=end, xytext=start,
                         arrowprops={"arrowstyle": "-|>", "color": color,
                                     "lw": 2.3, "linestyle": style})
    axes[1].text(memory[0], memory[1]-.075, "0.8 m2 = (-0.512, -0.640)", fontsize=9, color="#237cbe")
    axes[1].text(current[0]+.025, current[1], "-0.2 g3 = (-0.192, +0.480)", fontsize=9, color="#188261")
    axes[1].text(combined[0]-.13, combined[1]+.075, "m3 = (-0.704, -0.160)", fontsize=9)
    axes[1].axhline(0, color="#bcc3c9", linewidth=.8)
    axes[1].axvline(0, color="#bcc3c9", linewidth=.8)
    axes[1].set(xlim=(-.95, .52), ylim=(-.83, .7), aspect="equal",
                xlabel="movement in theta1", ylabel="movement in theta2",
                title="Step 3: memory plus the current negative gradient")
    fig.savefig(FIG / "03-momentum-vectors.png", dpi=120)
    plt.close(fig)


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    results = {
        "purpose": "Self-authored worked extensions to the 2021 English lectures.",
        "dtype": "float64",
        "curvature_sectors": curvature_sectors(),
        "batch_noise": noise_projection(),
        "momentum": momentum_vectors(),
    }
    (OUT / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=json_value) + "\n",
        encoding="utf-8")
    figure_sectors(results["curvature_sectors"])
    figure_noise(results["batch_noise"])
    figure_momentum(results["momentum"])
    print(json.dumps({
        "negative_angle_fractions": [r["uniform_angle_negative_fraction"] for r in results["curvature_sectors"]],
        "noise_final_loss": {k: v["trace"][-1]["loss"] for k, v in results["batch_noise"]["cases"].items()},
        "momentum_step3_loss": results["momentum"]["steps"][2]["loss_after"],
        "reset_step3_loss": results["momentum"]["reset_before_step_3"]["loss_after"],
    }))


if __name__ == "__main__":
    main()
