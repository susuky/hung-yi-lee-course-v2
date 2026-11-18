"""A fixed 2 x 2 research experiment on genuine sklearn digits.
Question: Does class weighting help digit 8 more when training examples are scarce?
All four conditions and five split seeds are written before model fitting.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

SEEDS = [2027, 2028, 2029, 2030, 2031]
CONDITIONS = [
    ("scarce_none", "scarce", None),
    ("scarce_balanced", "scarce", "balanced"),
    ("full_none", "full", None),
    ("full_balanced", "full", "balanced"),
]


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def score(y, prediction):
    target = y == 8
    return {
        "correct": int(np.sum(y == prediction)),
        "total": int(len(y)),
        "accuracy": float(np.mean(y == prediction)),
        "eight_correct": int(np.sum(prediction[target] == 8)),
        "eight_total": int(np.sum(target)),
        "eight_recall": float(np.mean(prediction[target] == 8)),
    }


def paired(y, before, after):
    old_ok, new_ok = before == y, after == y
    return {
        "rescued": int(np.sum(~old_ok & new_ok)),
        "new_errors": int(np.sum(old_ok & ~new_ok)),
        "both_correct": int(np.sum(old_ok & new_ok)),
        "both_wrong": int(np.sum(~old_ok & ~new_ok)),
    }


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    data = load_digits()
    x, y = data.data / 16.0, data.target
    indices = np.arange(len(y))
    with (output / "data.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_id", "label"] + [f"pixel_{i:02}" for i in range(64)])
        writer.writerows(
            [int(i), int(y[i])] + data.data[i].astype(int).tolist() for i in indices
        )

    splits = []
    for seed in SEEDS:
        train_ids, test_ids = train_test_split(
            indices, test_size=0.25, random_state=seed, stratify=y
        )
        eight_ids = train_ids[y[train_ids] == 8]
        chosen_eights = np.random.default_rng(seed + 100).permutation(eight_ids)[:12]
        scarce_ids = np.sort(np.concatenate([train_ids[y[train_ids] != 8], chosen_eights]))
        splits.append({
            "seed": seed,
            "full_train_ids": sorted(train_ids.tolist()),
            "scarce_train_ids": scarce_ids.tolist(),
            "test_ids": sorted(test_ids.tolist()),
        })

    plan = {
        "question": "Does balanced weighting improve digit-8 recall more with only 12 training eights than with all available training eights?",
        "hypothesis": "The balanced-minus-none recall gain is larger in the scarce-eight condition.",
        "authorship": "The lesson author fixed the question, four conditions, split seeds and analysis; Python performs actual CPU fits. No language-model call.",
        "data": {"name": "sklearn load_digits", "rows": len(y), "features": 64,
                 "source_pixels": "data.csv; original 0..16 values", "model_input": "pixels divided by 16"},
        "factors": {"training_eights": ["12", "all"], "class_weight": ["None", "balanced"]},
        "fixed": {"split_seeds": SEEDS, "test_size": 0.25, "stratify": "label",
                  "C": 1.0, "solver": "lbfgs", "max_iter": 1000, "tol": 1e-6, "threads": 1},
        "metrics": ["digit-8 recall", "overall accuracy", "paired rescued/new errors"],
        "comparison": "Within each split, compare balanced with None at each data amount; subtract the two recall gains.",
        "reporting": "Report every split and every cell, plus arithmetic means and ranges. No best-split selection.",
        "scope": "Five overlapping train/test splits of the same 1797-image dataset.",
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "splits": splits,
    }
    save_json(output / "plan.json", plan)  # Fixed plan exists before any model fit.
    trials, comparisons, trace = [], [], [{"event": "plan_saved", "conditions": 4, "splits": 5}]
    prediction_rows = []
    for split in splits:
        seed = split["seed"]
        test_ids = np.array(split["test_ids"])
        y_test = y[test_ids]
        predictions, cell_scores = {}, {}
        for condition, amount, weight in CONDITIONS:
            train_ids = np.array(split[f"{amount}_train_ids"])
            model = LogisticRegression(
                C=1.0, solver="lbfgs", max_iter=1000, tol=1e-6, class_weight=weight
            )
            with threadpool_limits(limits=1):
                model.fit(x[train_ids], y[train_ids])
                probabilities = model.predict_proba(x[test_ids])
            prediction = model.classes_[np.argmax(probabilities, axis=1)]
            p8 = probabilities[:, np.flatnonzero(model.classes_ == 8)[0]]
            result = score(y_test, prediction)
            result.update({
                "seed": seed, "condition": condition, "class_weight": weight,
                "train_count": len(train_ids), "train_eights": int(np.sum(y[train_ids] == 8)),
                "iterations": int(model.n_iter_[0]),
                "class_counts": np.bincount(y[train_ids], minlength=10).tolist(),
            })
            trials.append(result)
            predictions[condition], cell_scores[condition] = prediction, result
            prediction_rows.extend(
                [seed, condition, int(i), int(truth), int(pred), float(prob)]
                for i, truth, pred, prob in zip(test_ids, y_test, prediction, p8)
            )
            trace.append({"event": "fit_evaluated", "seed": seed, "condition": condition,
                          "correct": result["correct"], "eight_correct": result["eight_correct"]})
        gains = {}
        for amount in ["scarce", "full"]:
            before, after = cell_scores[f"{amount}_none"], cell_scores[f"{amount}_balanced"]
            gains[amount] = {
                "recall_gain": after["eight_recall"] - before["eight_recall"],
                "accuracy_gain": after["accuracy"] - before["accuracy"],
                **paired(y_test, predictions[f"{amount}_none"], predictions[f"{amount}_balanced"]),
            }
        comparisons.append({
            "seed": seed, **gains,
            "recall_gain_difference": gains["scarce"]["recall_gain"] - gains["full"]["recall_gain"],
        })

    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "condition", "row_id", "true_label", "prediction", "p8"])
        writer.writerows(prediction_rows)
    cells = []
    for condition, _, _ in CONDITIONS:
        rows = [r for r in trials if r["condition"] == condition]
        cells.append({
            "condition": condition,
            **{metric: {"mean": float(np.mean([r[metric] for r in rows])),
                        "min": float(np.min([r[metric] for r in rows])),
                        "max": float(np.max([r[metric] for r in rows]))}
               for metric in ["accuracy", "eight_recall"]},
        })
    report = {
        "cells": cells, "trials": trials, "paired_comparisons": comparisons,
        "mean_recall_gain_difference": float(np.mean([c["recall_gain_difference"] for c in comparisons])),
        "positive_recall_gain_differences": sum(c["recall_gain_difference"] > 0 for c in comparisons),
        "scope": plan["scope"], "prediction_rows": len(prediction_rows), "model_fits": len(trials),
    }
    save_json(output / "results.json", report)
    save_json(output / "trace.json", trace)
    print(json.dumps({"cells": cells, "paired_comparisons": comparisons,
                      "mean_recall_gain_difference": report["mean_recall_gain_difference"],
                      "model_fits": len(trials), "prediction_rows": len(prediction_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/output/morning-agentteam2026-research")
    run(Path(parser.parse_args().output))
