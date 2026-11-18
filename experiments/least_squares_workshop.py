#!/usr/bin/env python3
"""Reproduce LA2021 HW5 with NumPy least squares and explicit time alignment.

Run from the course project:
    .venv/Scripts/python.exe experiments/least_squares_workshop.py

Inputs:
    sources/datasets/la2021-hw5/{train,validation,test-source}.csv
Outputs:
    experiments/output/least-squares-workshop/

The official N=1..30 validation MSE selects N. A second validation metric
uses the same target hours for every N, so the changing evaluation rows
are visible. The held-out test is evaluated once, after N is selected.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ATTRS = [
    "AMB_TEMP", "CH4", "CO", "NMHC", "NO", "NO2", "NOx", "O3", "PM10",
    "PM2.5", "RAINFALL", "RH", "SO2", "THC", "WD_HR", "WIND_DIREC",
    "WIND_SPEED", "WS_HR",
]
PM25 = ATTRS.index("PM2.5")
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def read_months(path: Path, days_per_month: np.ndarray) -> list[np.ndarray]:
    """Return one (hours, 18) matrix per month, preserving source order."""
    raw = np.genfromtxt(path, delimiter=",", skip_header=1)
    expected_days = int(days_per_month.sum())
    if raw.shape != (expected_days * 18, 27):
        raise ValueError(f"{path}: shape {raw.shape}, expected "
                         f"{(expected_days * 18, 27)}")
    values = raw[:, 3:]
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite measurement values")
    daily = values.reshape(expected_days, 18, 24)
    months = []
    offset = 0
    for count in days_per_month:
        chunk = daily[offset:offset + int(count)]
        months.append(chunk.transpose(0, 2, 1).reshape(-1, 18))
        offset += int(count)
    return months


def make_windows(months: list[np.ndarray], n: int, stride: int = 1
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Use n previous hours; append bias LAST; predict PM2.5 at i+n.

    Each row is:
    [hour_i's 18 measurements, ..., hour_(i+n-1)'s 18 measurements, 1].
    Windows are created within individual months.
    """
    if n < 1 or stride < 1:
        raise ValueError("n and stride must be positive")
    xs, ys, month_ids, targets = [], [], [], []
    for month_index, hours in enumerate(months, start=1):
        if n >= len(hours):
            raise ValueError(f"n={n} leaves no targets in month {month_index}")
        starts = np.arange(0, len(hours) - n, stride)
        rows = np.stack([hours[i:i+n].reshape(-1) for i in starts])
        xs.append(np.column_stack([rows, np.ones(len(starts))]))
        ys.append(hours[starts+n, PM25])
        month_ids.append(np.full(len(starts), month_index, dtype=int))
        targets.append(starts+n)
    return (np.concatenate(xs), np.concatenate(ys),
            np.concatenate(month_ids), np.concatenate(targets))


def mse(pred: np.ndarray, truth: np.ndarray) -> float:
    """Keep both operands one-dimensional to avoid accidental broadcasting."""
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if pred.ndim != 1 or pred.shape != truth.shape or len(pred) == 0:
        raise ValueError(f"MSE shapes differ: {pred.shape} versus {truth.shape}")
    return float(np.mean((pred - truth) ** 2))


def fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    w, _, rank, singular_values = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ w
    normal_residual = X.T @ residual
    relative_orthogonality = float(
        np.linalg.norm(normal_residual)
        / max(np.linalg.norm(X, "fro") * np.linalg.norm(residual),
              np.finfo(float).eps)
    )
    # Scale the gate by the data, so an almost exact fit is not rejected
    # because roundoff dominates the tiny residual's direction.
    x_norm = np.linalg.norm(X, "fro")
    data_scale = x_norm * (x_norm * np.linalg.norm(w) + np.linalg.norm(y))
    backward_normal_residual = float(
        np.linalg.norm(normal_residual) / max(data_scale, np.finfo(float).tiny)
    )
    if not np.isfinite(w).all() or backward_normal_residual > 1e-9:
        raise ArithmeticError("Least-squares numerical check failed")
    return w, {
        "rank": int(rank),
        "features": int(X.shape[1]),
        "relative_orthogonality": relative_orthogonality,
        "backward_normal_residual": backward_normal_residual,
        "largest_singular_value": float(singular_values[0]),
        "smallest_singular_value": float(singular_values[-1]),
    }


def hand_example() -> dict:
    """A tiny next-hour model with one measurement and a bias."""
    x = np.array([1., 2., 3.])
    y = np.array([2., 2., 4.])
    X = np.column_stack([x, np.ones_like(x)])
    w, info = fit(X, y)
    pred = X @ w
    residual = y - pred
    assert np.allclose(w, [1., 2./3.])
    assert np.allclose(X.T @ residual, 0., atol=1e-12)
    assert np.isclose(mse(pred, y), 2./9.)
    return {
        "X": X.tolist(), "y": y.tolist(),
        "w_slope_then_bias": w.tolist(),
        "prediction": pred.tolist(), "residual_y_minus_prediction": residual.tolist(),
        "mse": mse(pred, y), "rmse": math.sqrt(mse(pred, y)),
        "normal_equation_left": (X.T @ X).tolist(),
        "normal_equation_right": (X.T @ y).tolist(),
        **info,
    }


def save_predictions(path: Path, n: int, values: np.ndarray) -> None:
    """Match the official historical submission header and row ordering."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([f"testdata_id|{n}", f"PM2.5__DAY{n+1:03d}"])
        for index, value in enumerate(values):
            writer.writerow([index, format(float(value), ".17g")])


def save_test_input(path: Path, n: int, X: np.ndarray) -> None:
    """The exported test file omits bias; its reader appends the final 1."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([f"testdata_id|{n}"] +
                        [f"{attr}__DAY{hour+1:03d}"
                         for hour in range(n) for attr in ATTRS])
        for index, row in enumerate(X[:, :-1]):
            writer.writerow([index] + [format(float(v), ".17g") for v in row])


def plot_results(rows: list[dict], out: Path) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    ns = [row["N"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    axes[0].plot(ns, [r["train_mse"] for r in rows], label="Training", color="#1b6b7a")
    axes[0].plot(ns, [r["validation_mse"] for r in rows],
                 label="Official validation rows", color="#d16b37")
    axes[0].set_title("Original homework protocol")
    axes[1].plot(ns, [r["validation_mse"] for r in rows],
                 label="Official: target hours N..47", color="#d16b37")
    axes[1].plot(ns, [r["common_validation_mse"] for r in rows],
                 label=f"Fixed targets: {max(ns)}..47", color="#5766b4")
    axes[1].set_title("Keep target hours fixed for comparison")
    for ax in axes:
        ax.set_xlabel("History length N (hours)")
        ax.set_ylabel("MSE")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    path = out / "mse-curve.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path.relative_to(ROOT).as_posix()


def run(args: argparse.Namespace) -> dict:
    if not (1 <= args.max_n < 48):
        raise ValueError("max-n must be between 1 and 47")
    data_dir = args.data_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    train_months = read_months(data_dir / "train.csv", np.full(12, 20))
    valid_months = read_months(data_dir / "validation.csv", np.full(12, 2))
    rows = []
    best = None
    best_w = None
    for n in range(1, args.max_n + 1):
        X, y, _, _ = make_windows(train_months, n)
        V, vy, _, target_hours = make_windows(valid_months, n)
        w, diagnostics = fit(X, y)
        train_pred, valid_pred = X @ w, V @ w
        common = target_hours >= args.max_n
        row = {
            "N": n, "train_samples": len(y), "validation_samples": len(vy),
            "common_validation_samples": int(common.sum()),
            **diagnostics,
            "train_mse": mse(train_pred, y),
            "validation_mse": mse(valid_pred, vy),
            "common_validation_mse": mse(valid_pred[common], vy[common]),
            "validation_persistence_mse": mse(V[:, (n-1)*18 + PM25], vy),
        }
        rows.append(row)
        if best is None or row["validation_mse"] < best["validation_mse"]:
            best, best_w = row.copy(), w.copy()
        print(json.dumps(row, ensure_ascii=False), flush=True)
    assert best is not None and best_w is not None
    with (out / "sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    n = best["N"]
    np.save(out / "weights.npy", best_w)
    result = {
        "dataset": str(data_dir),
        "selection_rule": "minimum official validation MSE; ties retain smaller N",
        "max_N": args.max_n,
        "selected": best,
        "best_N_on_common_validation": min(rows, key=lambda r:r["common_validation_mse"])["N"],
        "common_validation_target_hours_zero_based": [args.max_n, 47],
        "attributes": ATTRS,
        "feature_order": "time-major, chronological, 18 attributes per hour; bias last",
        "hand_example": hand_example(),
        "sweep": rows,
        "curve": plot_results(rows, out),
    }
    test_source = data_dir / "test-source.csv"
    if test_source.is_file():
        # Test targets are first read AFTER all N selection is finished.
        test_months = read_months(test_source, DAYS-22)
        T, ty, month_ids, targets = make_windows(test_months, n, stride=n+1)
        pred = T @ best_w
        save_test_input(out / f"test_{n}.csv", n, T)
        save_predictions(out / f"prediction_{n}.csv", n, pred)
        persistence = T[:, (n-1)*18 + PM25]
        result["test"] = {
            "N": n, "samples": len(ty), "features": T.shape[1],
            "stride": n+1, "evaluated_after_N_selection": True,
            "mse": mse(pred, ty), "rmse": math.sqrt(mse(pred, ty)),
            "persistence_mse": mse(persistence, ty),
            "per_month_samples": [int((month_ids==m).sum()) for m in range(1,13)],
            "first_five": [
                {"id":int(i), "month":int(month_ids[i]),
                 "target_hour_within_test_month":int(targets[i]),
                 "prediction":float(pred[i]), "actual":float(ty[i])}
                for i in range(min(5,len(ty)))
            ],
        }
    (out / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_N":n,"results":str(out/"results.json"),
                      "test":result.get("test"),"curve":result["curve"]},
                     ensure_ascii=False), flush=True)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT/"sources/datasets/la2021-hw5")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT/"experiments/output/least-squares-workshop")
    parser.add_argument("--max-n", type=int, default=30)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
