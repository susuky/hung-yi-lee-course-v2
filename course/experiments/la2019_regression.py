"""2019 HW5: keep the official data and compare the two sets of test times."""
from pathlib import Path
from datetime import datetime, timedelta
import csv, json, os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "2")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources/code/linearalgebralee-official/HW5-master"
ATTRS = ["AMB_TEMP", "CH4", "CO", "NMHC", "NO", "NO2", "NOx", "O3",
         "PM10", "PM2.5", "RAINFALL", "RH", "SO2", "THC", "WD_HR",
         "WIND_DIREC", "WIND_SPEED", "WS_HR"]
COMMON_START = 48
DEFAULT_CONFIG = {
    "history_values": list(range(1, 49)),
    "detail_N": 6,
    "show_month": 1,
    "window_target": 6,
}

def load_months(split):
    with (SOURCE / "data" / f"{split}.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    days = {}
    for start in range(0, len(rows), 18):
        group = rows[start:start + 18]
        date = datetime.strptime(group[0][0], "%Y/%m/%d")
        values = np.asarray([r[3:] for r in group], dtype=float).T
        days.setdefault(date.month, []).append((date, values))
    months = []
    for month, group in sorted(days.items()):
        values = np.concatenate([v for _, v in group], axis=0)
        times = [d + timedelta(hours=h) for d, _ in group for h in range(24)]
        months.append({"month": month, "values": values, "times": times})
    return months

def make_windows(months, N):
    X_parts, y_parts, labels = [], [], []
    for block in months:
        values, times = block["values"], block["times"]
        rows = np.stack([values[t - N:t].reshape(-1) for t in range(N, len(values))])
        X_parts.append(np.column_stack([rows, np.ones(len(rows))]))
        y_parts.append(values[N:, 9])
        labels.extend({"month": block["month"], "target_hour": t,
                       "time": times[t].strftime("%Y/%m/%d %H:%M")} for t in range(N, len(values)))
    return np.concatenate(X_parts), np.concatenate(y_parts), labels

def mse(prediction, truth):
    return float(np.mean((prediction - truth) ** 2))

def feature_permutation(N):
    return np.r_[np.arange(18 * N).reshape(N, 18).T.reshape(-1), 18 * N]

def describe_window(block, N, target, weights):
    values, times = block["values"], block["times"]
    history = values[target - N:target]
    row = np.r_[history.reshape(-1), 1.]
    contributions = (history * weights[:-1].reshape(N, 18)).sum(axis=0)
    return {
        "N": N, "month": block["month"], "target_hour": target,
        "history_start": times[target - N].strftime("%Y/%m/%d %H:%M"),
        "history_end": times[target - 1].strftime("%Y/%m/%d %H:%M"),
        "target_time": times[target].strftime("%Y/%m/%d %H:%M"),
        "history_pm25": history[:, 9].tolist(),
        "actual": float(values[target, 9]),
        "prediction": float(row @ weights),
        "row_values": row.tolist(),
        "by_attribute": [{"attribute": attr, "contribution": float(v)}
                         for attr, v in zip(ATTRS, contributions)],
        "bias": float(weights[-1]),
        "contribution_sum": float(contributions.sum() + weights[-1]),
    }

def run_experiment(config, output):
    config = {**DEFAULT_CONFIG, **config}
    histories = sorted(set(int(n) for n in config["history_values"]))
    detail_N, show_month, target = (int(config[k]) for k in ("detail_N", "show_month", "window_target"))
    if not histories or not all(1 <= n <= 48 for n in histories):
        raise ValueError("history_values 請選 1–48 的整數。")
    if detail_N not in histories:
        raise ValueError("detail_N 請選本次 history_values 中的一個 N。")
    train, test = load_months("train"), load_months("test")
    show = next(b for b in test if b["month"] == show_month)
    if not detail_N <= target < len(show["values"]):
        raise ValueError("window_target 要有足夠的 N 小時歷史，並位在所選月份內。")
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rows, checks, detail, common_ids = [], [], None, None
    old = json.loads((ROOT / "experiments/output/la-regression2018/default/results.json").read_text(encoding="utf-8"))
    old_rows = {int(r["N"]): r for r in old["rows"]}
    reference = []
    for N in histories:
        X, y, train_ids = make_windows(train, N)
        T, z, test_ids = make_windows(test, N)
        weights, _, rank, singular = np.linalg.lstsq(X, y, rcond=None)
        train_prediction, prediction = X @ weights, T @ weights
        mask = np.asarray([r["target_hour"] >= COMMON_START for r in test_ids])
        ids = [r["time"] for r, keep in zip(test_ids, mask) if keep]
        if common_ids is None:
            common_ids = ids
        checks.append({"name": f"N={N} common dates", "passed": ids == common_ids})
        row = {"N": N, "columns": X.shape[1], "rank": int(rank),
               "train_samples": len(y), "test_samples": len(z),
               "common_samples": int(mask.sum()),
               "train_mse": mse(train_prediction, y),
               "test_mse": mse(prediction, z),
               "common_mse": mse(prediction[mask], z[mask])}
        rows.append(row)
        reference.append({"N": N, "train_2018": old_rows[N]["train_mse"],
                          "train_2019": row["train_mse"],
                          "test_2018": old_rows[N]["test_mse"],
                          "test_2019_common": row["common_mse"],
                          "train_difference": row["train_mse"] - old_rows[N]["train_mse"],
                          "common_difference": row["common_mse"] - old_rows[N]["test_mse"]})
        checks.extend([
            {"name": f"N={N} sample counts", "passed": len(y) == 12 * (480 - N) and len(z) == 3000 - 12 * N and int(mask.sum()) == 2424},
            {"name": f"N={N} 2018 common-time reproduction", "passed": bool(np.isclose(row["common_mse"], old_rows[N]["test_mse"], rtol=1e-10, atol=1e-9))},
            {"name": f"N={N} 2018 training reproduction", "passed": bool(np.isclose(row["train_mse"], old_rows[N]["train_mse"], rtol=1e-10, atol=1e-9))},
        ])
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if N == detail_N:
            detail = (X, y, T, z, test_ids, mask, weights, prediction, row)
    X, y, T, z, test_ids, mask, weights, prediction, row = detail
    permutation = feature_permutation(detail_N)
    feature_weights = weights[permutation]
    train_gap = float(np.max(np.abs(X[:, permutation] @ feature_weights - X @ weights)))
    test_gap = float(np.max(np.abs(T[:, permutation] @ feature_weights - prediction)))
    normal = X.T @ (y - X @ weights)
    scaled_normal = float(np.linalg.norm(normal, np.inf) / (np.linalg.norm(X, 1) * np.linalg.norm(y, np.inf)))
    first_native = describe_window(test[0], detail_N, detail_N, weights)
    first_common = describe_window(test[0], detail_N, COMMON_START, weights)
    chosen = describe_window(show, detail_N, target, weights)
    checks.extend([
        {"name": "permuted training prediction", "passed": train_gap < 1e-9},
        {"name": "permuted test prediction", "passed": test_gap < 1e-9},
        {"name": "least-squares normal residual", "passed": scaled_normal < 1e-10},
        {"name": "selected-window contribution sum", "passed": bool(np.isclose(chosen["prediction"], chosen["contribution_sum"], atol=1e-10))},
    ])
    predictions = [{**r, "actual": float(actual), "prediction": float(pred),
                    "squared_error": float((pred - actual) ** 2), "common_from_48": bool(keep)}
                   for r, actual, pred, keep in zip(test_ids, z, prediction, mask)]
    result = {
        "config": {**config, "history_values": histories},
        "numpy_version": np.__version__,
        "rows": rows,
        "minimum_native": min(rows, key=lambda r: r["test_mse"]),
        "minimum_common": min(rows, key=lambda r: r["common_mse"]),
        "common_start": COMMON_START,
        "common_first_time": common_ids[0],
        "common_last_time": common_ids[-1],
        "reference_2018": reference,
        "data": [{"split": split, "hours": sum(len(b["values"]) for b in blocks),
                  "monthly_hours": [len(b["values"]) for b in blocks],
                  "first_time": blocks[0]["times"][0].strftime("%Y/%m/%d %H:%M"),
                  "last_time": blocks[-1]["times"][-1].strftime("%Y/%m/%d %H:%M")}
                 for split, blocks in [("train", train), ("test", test)]],
        "detail": {"N": detail_N, **row, "X_shape": list(X.shape), "y_shape": list(y.shape),
                   "W_shape": list(weights.shape), "test_X_shape": list(T.shape), "test_y_shape": list(z.shape),
                   "weights_time_major": weights.tolist(), "weights_feature_major": feature_weights.tolist(),
                   "permutation": permutation.tolist(),
                   "first_training_row_time_major": X[0].tolist(),
                   "first_training_row_feature_major": X[0, permutation].tolist(),
                   "permuted_training_prediction_max_difference": train_gap,
                   "permuted_test_prediction_max_difference": test_gap,
                   "scaled_normal_residual": scaled_normal,
                   "first_native_window": first_native, "first_common_window": first_common,
                   "chosen_window": chosen},
        "predictions": predictions,
        "checks": checks,
    }
    assert all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]
    (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for filename, data in [("sweep.csv", rows), ("predictions.csv", predictions), ("compare-2018.csv", reference)]:
        with (output / filename).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    weight_rows = [{"hour_before_target": h - detail_N, "attribute": attr, "weight": float(weights[h * 18 + k])}
                   for h in range(detail_N) for k, attr in enumerate(ATTRS)]
    weight_rows.append({"hour_before_target": "", "attribute": "bias", "weight": float(weights[-1])})
    with (output / "weights.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(weight_rows[0])); writer.writeheader(); writer.writerows(weight_rows)
    return result

def render_figures(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"],
                         "font.size": 12, "axes.unicode_minus": False})
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rows = result["rows"]; histories = [r["N"] for r in rows]
    example_N = sorted(set([histories[max(0, len(histories) // 2 - 1)], result["detail"]["N"], histories[-1]]))
    fig, axes = plt.subplots(len(example_N), 2, figsize=(13, 2.35 * len(example_N)), squeeze=False, sharex=True)
    for i, N in enumerate(example_N):
        for col, start in enumerate([N, COMMON_START]):
            ax = axes[i, col]
            ax.broken_barh([(start - N, N)], (-.3, .6), facecolors="#77bbc8")
            ax.broken_barh([(start, 72 - start)], (-.3, .6), facecolors="#cf8852")
            ax.axvline(start, color="#283b47", lw=1.2)
            ax.set_yticks([0], [f"N={N}"]); ax.set_ylim(-.5, .5); ax.set_xlim(-1, 73)
            if N < 6:
                ax.text(start - N, .4, f"{N}小時", ha="left", va="center", fontsize=11,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .95, "pad": 1.2})
            else:
                ax.text(start - N / 2, 0, f"{N}小時", ha="center", va="center", fontsize=11)
            ax.text((start + 72) / 2, 0, "逐小時取答案", ha="center", va="center", fontsize=11)
            for side in ["top", "right", "left"]: ax.spines[side].set_visible(False)
            ax.tick_params(axis="y", length=0)
    axes[0, 0].set_title("2019 原 reader：答案從第 N 小時開始\n全年筆數 3000−12N")
    axes[0, 1].set_title("共同時刻：答案都從第 48 小時開始\n全年同一批 2424 筆")
    for ax in axes[-1]:
        ax.set_xticks([0, 24, 48, 72], ["21日00時", "22日00時", "23日00時", "24日00時"])
    fig.tight_layout(pad=1.6)
    timeline = output / "test-starts.png"; fig.savefig(timeline, dpi=120); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    x = [r["N"] for r in rows]
    axes[0].plot(x, [r["train_mse"] for r in rows], color="#246c99", label="訓練 MSE", lw=2)
    axes[0].plot(x, [r["test_mse"] for r in rows], color="#c26f34", label="原 reader 測試 MSE", lw=2)
    axes[0].set_title("照 2019 main.py 比較各個 N")
    axes[1].plot(x, [r["test_mse"] for r in rows], color="#c26f34", label="原 reader：各 N 的全部時刻", lw=2)
    axes[1].plot(x, [r["common_mse"] for r in rows], color="#268474", label="共同時刻：每月第48小時起", lw=2)
    axes[1].set_title("同一個模型，換一組評分時刻")
    for key, field, color, offset in [
        ("minimum_native", "test_mse", "#c26f34", (10, 12)),
        ("minimum_common", "common_mse", "#268474", (10, 12))]:
        row = result[key]; axes[1].scatter([row["N"]], [row[field]], color=color, zorder=3)
        axes[1].annotate(f"N={row['N']}，{row[field]:.4f}", (row["N"], row[field]), xytext=offset,
                         textcoords="offset points", color=color, fontsize=11,
                         bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 1.2})
    for ax in axes:
        ax.set_xlabel("歷史長度 N（小時）"); ax.set_ylabel("MSE"); ax.grid(alpha=.18)
        ax.legend(fontsize=10); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=1.6)
    curves = output / "history-comparison.png"; fig.savefig(curves, dpi=120); plt.close(fig)
    return [str(timeline), str(curves)]
