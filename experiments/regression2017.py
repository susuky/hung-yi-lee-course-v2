"""Regression 2017: executed least-squares fits and explicit gradient descent.

All reported fits use float64. The study objective is
    J(theta) = ||X theta - y||^2 / (2N) + lam ||D theta||^2 / 2.
The first column is an intercept when a polynomial basis is used; D omits it.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np


def write_json(path, obj):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                    default=convert, allow_nan=False) + "\n", encoding="utf8")


def design(x, degree, basis="centered"):
    x = np.asarray(x, dtype=np.float64)
    z = 2 * x - 1 if basis == "centered" else x
    return np.column_stack([z ** k for k in range(degree + 1)])


def derivative(x, theta, basis="centered"):
    z = 2 * x - 1 if basis == "centered" else x
    scale = 2.0 if basis == "centered" else 1.0
    return sum((scale * k * theta[k] * z ** (k - 1)
                for k in range(1, len(theta))), np.zeros_like(x))


def metrics(y, pred):
    r = pred - y
    return {"sse": float(r @ r), "mse": float(np.mean(r * r)),
            "rmse": float(np.sqrt(np.mean(r * r))), "mae": float(np.mean(np.abs(r)))}


def fit(X, y, lam=0.0, D=None):
    n, p = X.shape
    if D is None:
        D = np.eye(p)
        D[0, 0] = 0
    A = np.vstack([X, np.sqrt(n * lam) * D]) if lam else X
    b = np.r_[y, np.zeros(D.shape[0])] if lam else y
    theta, residuals, rank, singular = np.linalg.lstsq(A, b, rcond=None)
    grad = X.T @ (X @ theta - y) / n + lam * D.T @ D @ theta
    return theta, {"rank": int(rank), "singular_values": singular,
                   "stationarity_norm": float(np.linalg.norm(grad)),
                   "objective": float(np.mean((X @ theta - y) ** 2) / 2
                                      + lam * np.sum((D @ theta) ** 2) / 2),
                   "penalty_norm": float(np.linalg.norm(D @ theta))}


def gd(X, y, rate, steps, theta0=None):
    theta = np.zeros(X.shape[1]) if theta0 is None else np.array(theta0, dtype=np.float64)
    weights = [theta.copy()]
    gradients = []
    losses = [np.mean((X @ theta - y) ** 2) / 2]
    for _ in range(steps):
        grad = X.T @ (X @ theta - y) / len(y)
        theta = theta - rate * grad
        gradients.append(grad.copy())
        weights.append(theta.copy())
        losses.append(np.mean((X @ theta - y) ** 2) / 2)
    return {"X": X, "y": y, "theta": np.asarray(weights),
            "gradient": np.asarray(gradients), "loss": np.asarray(losses),
            "learning_rate": np.asarray(rate), "steps": np.asarray(steps)}


def toy_mechanisms(out):
    out.mkdir(parents=True, exist_ok=True)
    x = np.arange(4, dtype=np.float64)
    y = np.array([1., 2., 2., 4.])
    X = np.column_stack([np.ones(4), x])
    H = X.T @ X / 4
    eigen = np.linalg.eigvalsh(H)
    theta_star, _ = fit(X, y)
    z = (x - x.mean()) / x.std()
    Xz = np.column_stack([np.ones(4), z])
    X100 = np.column_stack([np.ones(4), 100 * x])
    L100 = np.linalg.eigvalsh(X100.T @ X100 / 4)[-1]
    configs = [
        ("raw-rate-0p1", X, .1, 200),
        ("raw-rate-1-over-L", X, 1 / eigen[-1], 200),
        ("raw-rate-2-over-L", X, 2 / eigen[-1], 50),
        ("raw-rate-2p2-over-L", X, 2.2 / eigen[-1], 50),
        ("scaled100-stable", X100, 1 / L100, 4000),
        ("scaled100-same-rate", X100, .1, 15),
        ("standardized-rate1", Xz, 1., 4),
    ]
    runs = []
    for name, matrix, rate, steps in configs:
        a = gd(matrix, y, rate, steps)
        np.savez_compressed(out / f"gd-{name}.npz", **a)
        opt, _ = fit(matrix, y)
        runs.append({"id": name, "learning_rate": rate, "updates": steps,
                     "final_theta": a["theta"][-1], "final_loss": a["loss"][-1],
                     "optimal_loss": np.mean((matrix @ opt - y) ** 2) / 2,
                     "eigenvalues": np.linalg.eigvalsh(matrix.T @ matrix / len(y)),
                     "path": f"gd-{name}.npz"})
    initial_residual = -y
    first_gradient = X.T @ initial_residual / 4
    step = -.1 * first_gradient
    eps = 1e-6
    fd = []
    for i in range(2):
        d = np.eye(2)[i] * eps
        fd.append((np.mean((X @ d - y) ** 2) / 2
                  - np.mean((X @ -d - y) ** 2) / 2) / (2 * eps))
    # A nested feature set can reduce optimized SSE while increasing MAE.
    xm = np.array([1., -1., 2., -2.])
    ym = np.array([1., -1., 0., 0.])
    Xm0 = np.ones((4, 1))
    Xm1 = np.column_stack([np.ones(4), xm])
    tm0, _ = fit(Xm0, ym)
    tm1, _ = fit(Xm1, ym)
    # A convex objective may have a whole line of minimizers.
    Xrank = np.column_stack([np.ones(4), np.full(4, 2.)])
    yrank = np.full(4, 7.)
    theta_a = np.array([7., 0.])
    theta_b = np.array([1., 3.])
    data = {
        "objective": "SSE/(2N); gradient X.T@(X@theta-y)/N",
        "x": x, "y": y, "X": X, "hessian": H, "eigenvalues": eigen,
        "strict_rate_upper_bound": 2 / eigen[-1], "theta_star": theta_star,
        "optimal_metrics": metrics(y, X @ theta_star),
        "per_example_gradient_at_zero": X * initial_residual[:, None],
        "first_gradient": first_gradient, "finite_difference": fd,
        "rate_0p1_first_theta": step, "first_metrics": metrics(y, X @ step),
        "gd_runs": runs, "total_gd_updates": sum(c[-1] for c in configs),
        "metric_counterexample": {"x": xm, "y": ym, "constant_theta": tm0,
            "expanded_theta": tm1, "constant_pred": Xm0 @ tm0, "expanded_pred": Xm1 @ tm1,
            "constant_metrics": metrics(ym, Xm0 @ tm0), "expanded_metrics": metrics(ym, Xm1 @ tm1)},
        "rank_deficient": {"X": Xrank, "y": yrank, "theta_a": theta_a, "theta_b": theta_b,
            "pred_a": Xrank @ theta_a, "pred_b": Xrank @ theta_b,
            "hessian_eigenvalues": np.linalg.eigvalsh(Xrank.T @ Xrank / 4)},
    }
    write_json(out / "mechanisms.json", data)
    return data


def generated_data(seed):
    rng = np.random.default_rng(seed)
    arrays = {}
    for split, x in [("train", np.linspace(0, 1, 10)),
                     ("val", np.sort(rng.uniform(0, 1, 40))),
                     ("test", np.linspace(0, 1, 1000)),
                     ("more", np.linspace(0, 1, 100))]:
        truth = np.sin(2 * np.pi * x)
        arrays[f"x_{split}"] = x
        arrays[f"truth_{split}"] = truth
        arrays[f"y_{split}"] = truth + rng.normal(0, .2, len(x))
    arrays["x_extra"] = np.linspace(-.25, 1.25, 601)
    arrays["truth_extra"] = np.sin(2 * np.pi * arrays["x_extra"])
    return arrays


def one_fit(out, run_id, data, degree, lam=0., basis="centered", train_split="train",
            shift=0., penalize_bias=False, D=None):
    X = design(data[f"x_{train_split}"], degree, basis)
    y = data[f"y_{train_split}"] + shift
    if D is None:
        D = np.eye(degree + 1)
        D[0, 0] = 1 if penalize_bias else 0
    theta, diagnostic = fit(X, y, lam, D)
    arrays = {"theta": theta, "X_train": X, "y_train": y, "D": D,
              "lambda": np.asarray(lam), "singular_values": diagnostic["singular_values"]}
    report = {"id": run_id, "degree": degree, "lambda": lam, "basis": basis,
              "train_split": train_split, "target_shift": shift, "penalize_bias": penalize_bias,
              **diagnostic, "metrics": {}, "path": run_id + ".npz"}
    for split in ["train", "val", "test", "more", "extra"]:
        pred = design(data["x_" + split], degree, basis) @ theta
        arrays["pred_" + split] = pred
        if split != "extra":
            report["metrics"][split] = metrics(data["y_" + split] + shift, pred)
            report["metrics"][split]["truth_rmse"] = float(np.sqrt(np.mean(
                (pred - data["truth_" + split] - shift) ** 2)))
    arrays["derivative_test"] = derivative(data["x_test"], theta, basis)
    report["derivative_rms"] = float(np.sqrt(np.mean(arrays["derivative_test"] ** 2)))
    report["derivative_max_abs"] = float(np.max(np.abs(arrays["derivative_test"])))
    report["train_fit_metrics"] = metrics(y, X @ theta)
    np.savez_compressed(out / (run_id + ".npz"), **arrays)
    return report


def category_design(x, group, kind):
    eye = np.eye(4)[group]
    if kind == "common":
        return np.column_stack([np.ones(len(x)), x])
    if kind == "intercepts":
        return np.column_stack([eye, x])
    return np.stack([eye, eye * x[:, None]], axis=2).reshape(len(x), 8)


def species_experiment(out, seed):
    rng = np.random.default_rng(seed + 4000)
    intercept = np.array([3., -2., 1., 4.])
    slope = np.array([1.7, 2.6, 3.3, 2.2])
    arrays = {"true_intercepts": intercept, "true_slopes": slope}
    for split, n in [("train", 12), ("val", 8), ("test", 20)]:
        groups = np.repeat(np.arange(4), n)
        x = rng.uniform(1, 10, len(groups))
        y = intercept[groups] + slope[groups] * x + rng.normal(0, .4, len(x))
        arrays["x_" + split] = x
        arrays["group_" + split] = groups
        arrays["y_" + split] = y
    np.savez_compressed(out / "category-data.npz", **arrays)
    result = []
    for kind in ["common", "intercepts", "interactions"]:
        X = category_design(arrays["x_train"], arrays["group_train"], kind)
        theta, diagnostics = fit(X, arrays["y_train"])
        a = {"theta": theta, "X_train": X, "y_train": arrays["y_train"]}
        row = {"id": "category-" + kind, "parameters": len(theta), **diagnostics, "metrics": {}}
        for split in ["train", "val", "test"]:
            pred = category_design(arrays["x_" + split], arrays["group_" + split], kind) @ theta
            a["pred_" + split] = pred
            row["metrics"][split] = metrics(arrays["y_" + split], pred)
        np.savez_compressed(out / (row["id"] + ".npz"), **a)
        result.append(row)
    return result


def run_seed(root, seed):
    out = root / f"seed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    data = generated_data(seed)
    np.savez_compressed(out / "inputs.npz", **data)
    fits = []
    for degree in range(10):
        fits.append(one_fit(out, f"degree-{degree}", data, degree))
    for lam in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1, 1., 10.]:
        fits.append(one_fit(out, f"ridge-{lam:g}", data, 9, lam))
    # Selection uses validation RMSE only; test entries are never used here.
    best_degree = min(fits[:10], key=lambda r: r["metrics"]["val"]["rmse"])
    ridge_candidates = [fits[9]] + fits[10:]
    best_ridge = min(ridge_candidates, key=lambda r: r["metrics"]["val"]["rmse"])
    best_joint = min(fits, key=lambda r: r["metrics"]["val"]["rmse"])
    selection = {k: {"id": v["id"], "degree": v["degree"], "lambda": v["lambda"],
                     "val_rmse": v["metrics"]["val"]["rmse"],
                     "test_rmse": v["metrics"]["test"]["rmse"]}
                 for k, v in [("degree", best_degree), ("ridge", best_ridge), ("joint", best_joint)]}
    more = one_fit(out, "degree-9-more100", data, 9, train_split="more")
    # Same cubic function family, different feature coordinates.
    basis_runs = []
    for basis in ["raw", "centered"]:
        for lam in [0., .01]:
            basis_runs.append(one_fit(out, f"basis-{basis}-lambda{lam:g}", data, 3, lam, basis))
    transform = np.zeros((4, 4))
    for j in range(4):
        for k in range(j + 1):
            transform[k, j] = math.comb(j, k) * 2 ** k * (-1) ** (j - k)
    matched = one_fit(out, "basis-centered-matched-penalty", data, 3, .01,
                      D=transform[1:, :])
    np.savez_compressed(out / "basis-transform.npz", transform=transform,
                        D_centered_matching_raw=transform[1:, :])
    shifts = []
    for penalize_bias in [False, True]:
        for shift in [0., 5.]:
            shifts.append(one_fit(out, f"bias-{int(penalize_bias)}-shift{int(shift)}",
                                  data, 3, .1, shift=shift, penalize_bias=penalize_bias))
    species = species_experiment(out, seed)
    result = {"seed": seed, "polynomial_fits": fits, "selection": selection,
              "more_data": more, "basis": basis_runs + [matched], "target_shift": shifts,
              "categories": species,
              "least_squares_fit_count": len(fits) + 1 + len(basis_runs) + 1 + len(shifts) + len(species)}
    write_json(out / "results.json", result)
    return result


def run_study(root, seeds=(17, 29, 43), include_gd=True):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    protocol = {"source": "Original teaching experiment inspired by the lecture and Bishop §1.1",
                "dtype": "float64", "seeds": list(seeds), "noise_std": .2,
                "polynomial_basis": "(2*x-1)**k, k=0..degree",
                "sizes": {"train": 10, "validation": 40, "test": 1000, "more_train": 100},
                "objective": "SSE/(2*N) + lambda*||D theta||^2/2",
                "intercept_penalty_default": False,
                "selection": "strict minimum validation RMSE in listed candidate order",
                "solver": "numpy.linalg.lstsq on augmented design [X; sqrt(N*lambda)*D]",
                "gradient_descent": "explicit X.T@(X@theta-y)/N; every update saved"}
    write_json(root / "protocol.json", protocol)
    result = {"seeds": [run_seed(root, int(seed)) for seed in seeds]}
    if include_gd:
        result["mechanisms"] = toy_mechanisms(root)
    result["least_squares_fit_count"] = sum(x["least_squares_fit_count"] for x in result["seeds"])
    result["gradient_updates"] = result.get("mechanisms", {}).get("total_gd_updates", 0)
    write_json(root / "results.json", result)
    print(json.dumps({"output": root.as_posix(), "least_squares_fits": result["least_squares_fit_count"],
                      "gradient_updates": result["gradient_updates"],
                      "selection": [{"seed": r["seed"], **r["selection"]} for r in result["seeds"]]},
                     ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/output/regression-2017")
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    ap.add_argument("--no-gd", action="store_true")
    args = ap.parse_args()
    run_study(args.out, args.seeds, not args.no_gd)
