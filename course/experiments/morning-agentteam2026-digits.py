"""Local role workflow using genuine sklearn digits and authored fixed decisions."""
from __future__ import annotations
import argparse
import csv
import json
import platform
import time
from pathlib import Path
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def metrics(y, pred):
    support = np.bincount(y, minlength=10)
    correct = np.bincount(y[y == pred], minlength=10)
    return {
        "n": int(len(y)), "correct": int((y == pred).sum()),
        "accuracy": float((y == pred).mean()),
        "digit8_correct": int(correct[8]), "digit8_support": int(support[8]),
        "digit8_recall": float(correct[8] / support[8]),
        "per_class": [
            {"digit": i, "correct": int(correct[i]), "support": int(support[i]),
             "recall": float(correct[i] / support[i])} for i in range(10)
        ],
    }

def paired(y, reference, candidate, ids):
    improved = (reference != y) & (candidate == y)
    harmed = (reference == y) & (candidate != y)
    return {"improved_ids": ids[improved].tolist(), "harmed_ids": ids[harmed].tolist(),
            "improved": int(improved.sum()), "harmed": int(harmed.sum()),
            "both_correct": int(((reference == y) & (candidate == y)).sum()),
            "both_wrong": int(((reference != y) & (candidate != y)).sum())}

def with_threshold(probabilities, threshold):
    pred = probabilities.argmax(axis=1)
    pred[probabilities[:, 8] >= threshold] = 8
    return pred

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="experiments/output/morning-agentteam2026")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    events = []
    def event(role, action, inputs, output, detail):
        events.append({"sequence": len(events) + 1, "seconds": time.perf_counter() - started,
                       "role": role, "action": action, "inputs": inputs,
                       "output": output, "detail": detail})
    data = load_digits()
    x = data.data.astype(np.float64) / 16.0
    y = data.target
    ids = np.arange(len(y))
    train_pool, test = train_test_split(ids, test_size=0.2, stratify=y, random_state=2026)
    train_full, val = train_test_split(train_pool, test_size=0.25,
                                     stratify=y[train_pool], random_state=2026)
    rng = np.random.default_rng(2026)
    retained8 = np.sort(rng.choice(train_full[y[train_full] == 8], 12, replace=False))
    train = np.sort(np.concatenate([train_full[y[train_full] != 8], retained8]))
    goal = {"minimum_digit8_recall_gain": 0.05, "maximum_accuracy_drop": 0.01,
            "selection": "eligible candidate with highest digit8 recall, then accuracy",
            "fallback": "baseline if no candidate meets both validation constraints"}
    inputs = {"dataset": "sklearn.datasets.load_digits",
              "dataset_origin": "UCI optical handwritten digits test set bundled with sklearn",
              "shape": list(x.shape), "pixel_scaling": "divide by 16, no fitted scaler",
              "split_seed": 2026, "digit8_subsample_seed": 2026,
              "train_original": train_full.tolist(), "train_used": train.tolist(),
              "validation": val.tolist(), "test": test.tolist(),
              "train_class_counts": np.bincount(y[train], minlength=10).tolist(),
              "validation_class_counts": np.bincount(y[val], minlength=10).tolist(),
              "test_class_counts": np.bincount(y[test], minlength=10).tolist(),
              "goal": goal,
              "decision_source": "All roles, proposals and selection rules are authored for this lesson; no LLM calls.",
              "proposals": {"actor_a": "train LogisticRegression with class_weight=balanced",
                            "actor_b": "reuse baseline probabilities; predict 8 when p8 >= 0.05"}}
    write_json(out / "inputs.json", inputs)
    event("coordinator", "assign", ["digits data", "goal"], "inputs.json",
          "Both workers use the same saved training and validation indices.")
    models, predictions, candidates = {}, {}, {}
    fit_options = dict(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-6)
    def fit_model(name, class_weight):
        t = time.perf_counter()
        with threadpool_limits(limits=1):
            model = LogisticRegression(**fit_options, class_weight=class_weight)
            model.fit(x[train], y[train])
        models[name] = model
        return {"fit_seconds": time.perf_counter() - t,
                "iterations": model.n_iter_.tolist(), "options": fit_options,
                "class_weight": class_weight}

    base_fit = fit_model("baseline", None)
    base_probs = models["baseline"].predict_proba(x[val])
    base_pred = base_probs.argmax(axis=1)
    base_metrics = metrics(y[val], base_pred)
    predictions["baseline"] = base_pred
    candidates["baseline"] = {"validation": base_metrics, "fit": base_fit}
    write_json(out / "baseline.json", candidates["baseline"])
    event("baseline_worker", "fit_and_predict", ["inputs.json"], "baseline.json", base_metrics)

    def review(name, pred, experiment):
        stat = metrics(y[val], pred)
        differences = paired(y[val], base_pred, pred, val)
        gain = stat["digit8_recall"] - base_metrics["digit8_recall"]
        drop = base_metrics["accuracy"] - stat["accuracy"]
        gain_ok = gain >= goal["minimum_digit8_recall_gain"] - 1e-12
        accuracy_ok = drop <= goal["maximum_accuracy_drop"] + 1e-12
        review_result = {"digit8_recall_gain": gain, "accuracy_drop": drop,
                         "recall_goal_met": gain_ok, "accuracy_goal_met": accuracy_ok,
                         "eligible": gain_ok and accuracy_ok,
                         "decision": "eligible" if gain_ok and accuracy_ok else "reject"}
        result = {"validation": stat, "paired_vs_baseline": differences,
                  "experiment": experiment, "review": review_result}
        predictions[name], candidates[name] = pred, result
        write_json(out / (name + ".json"), result)
        event("critic_" + name, "compare_to_shared_goal",
              ["inputs.json", "baseline.json", name + " predictions"], name + ".json",
              {"correct": stat["correct"], "digit8": [stat["digit8_correct"], stat["digit8_support"]],
               "improved": differences["improved"], "harmed": differences["harmed"], **review_result})
        return review_result

    weighted_fit = fit_model("balanced", "balanced")
    weighted_pred = models["balanced"].predict(x[val])
    event("actor_a", "fit_balanced", ["inputs.json"], "balanced predictions", weighted_fit)
    review("balanced", weighted_pred, {"kind": "training change", "fit": weighted_fit})
    threshold = 0.05
    threshold_pred = with_threshold(base_probs, threshold)
    event("actor_b", "apply_threshold", ["baseline probabilities", "inputs.json"],
          "threshold_005 predictions", {"threshold": threshold, "additional_training_runs": 0})
    review("threshold_005", threshold_pred,
           {"kind": "prediction rule change", "threshold": threshold})

    eligible = [n for n, r in candidates.items() if n != "baseline" and r["review"]["eligible"]]
    selected = max(eligible, key=lambda n: (candidates[n]["validation"]["digit8_recall"],
                                          candidates[n]["validation"]["accuracy"])) if eligible else "baseline"
    selection = {"selected": selected, "eligible": eligible, "goal": goal,
                 "validation": candidates[selected]["validation"]}
    write_json(out / "selection.json", selection)
    event("integrator", "select", [n + ".json" for n in candidates],
          "selection.json", {"selected": selected, "eligible": eligible})
    # Test predictions and performance are computed after the validation decision is saved.
    base_test_probs = models["baseline"].predict_proba(x[test])
    base_test_pred = base_test_probs.argmax(axis=1)
    if selected == "balanced":
        selected_test_pred = models["balanced"].predict(x[test])
    elif selected.startswith("threshold_"):
        selected_test_pred = with_threshold(base_test_probs, candidates[selected]["experiment"]["threshold"])
    else:
        selected_test_pred = base_test_pred.copy()
    test_result = {"selected": selected, "baseline": metrics(y[test], base_test_pred),
                   "selected_metrics": metrics(y[test], selected_test_pred),
                   "paired_vs_baseline": paired(y[test], base_test_pred, selected_test_pred, test)}
    write_json(out / "test-result.json", test_result)
    event("test_evaluator", "evaluate_saved_selection", ["selection.json", "test indices"],
          "test-result.json", test_result)
    with (out / "validation-predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "baseline_p8"] + list(predictions))
        for row, idx in enumerate(val):
            writer.writerow([int(idx), int(y[idx]), float(base_probs[row, 8])] +
                            [int(p[row]) for p in predictions.values()])
    with (out / "test-predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "baseline", "selected"])
        writer.writerows(zip(test.tolist(), y[test].tolist(),
                             base_test_pred.tolist(), selected_test_pred.tolist()))
    write_json(out / "trace.json", events)
    result = {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
              "numpy": np.__version__, "decision_source": inputs["decision_source"],
              "input_file": "inputs.json", "candidates": candidates, "selection": selection,
              "test": test_result, "events": len(events), "total_seconds": time.perf_counter() - started}
    write_json(out / "results.json", result)
    print(json.dumps({"versions": {"python": result["python"], "scikit_learn": result["scikit_learn"],
                                  "numpy": result["numpy"]},
                      "train_counts": inputs["train_class_counts"],
                      "validation_counts": inputs["validation_class_counts"],
                      "candidates": {n: {"validation": r["validation"],
                                         "review": r.get("review")} for n, r in candidates.items()},
                      "selection": selection, "test": test_result, "events": len(events),
                      "seconds": result["total_seconds"]}, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
