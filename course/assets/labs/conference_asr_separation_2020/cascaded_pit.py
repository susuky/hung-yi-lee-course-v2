"""Small, completely enumerated examples for interrupted/cascaded PIT.

Array convention: row examples, row hidden states; outputs reshape to
(sample, output_channel, waveform_coordinate). All toy MSE objectives use
the mean over every displayed waveform coordinate.
"""
from itertools import permutations
import json
from pathlib import Path
import numpy as np


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def array(x):
    return np.asarray(x, dtype=float)


def assignment(predicted, sources):
    """Enumerate N! mappings: permutation[k] is source for output k."""
    y, s = array(predicted), array(sources)
    n, frames = y.shape
    residuals = y[:, None, :] - s[None, :, :]
    costs = np.mean(residuals ** 2, axis=2)
    rows = []
    for perm in permutations(range(n)):
        residual = y - s[list(perm)]
        rows.append({
            "permutation": list(perm),
            "selected_costs": [costs[k, j] for k, j in enumerate(perm)],
            "loss": np.mean(residual ** 2),
            "gradient_outputs": 2 * residual / (n * frames),
        })
    chosen = min(range(len(rows)), key=lambda k: (round(float(rows[k]["loss"]), 12),
                                                rows[k]["permutation"]))
    return {"cost_matrix": costs, "all_permutations": rows,
            "chosen_index": chosen, "chosen": rows[chosen]}


def p01(c):
    rows = []
    for case in c["cases"]:
        a = assignment(case["predicted"], case["sources"])
        reversed_a = assignment(case["predicted"][::-1], case["sources"])
        rows.append({"name": case["name"], "inputs": case, **a,
                     "output_reversal": reversed_a})
    import math
    counts = [{"speakers": n, "mixtures": c["dataset_mixtures"],
               "per_mixture": math.factorial(n),
               "dataset_assignments": math.factorial(n) ** c["dataset_mixtures"]}
              for n in c["speaker_counts"]]
    return {"cases": rows, "counts": counts,
            "rank_rule": "round(loss, 12), then lexicographic source-index permutation"}


def projection_score(source, prediction):
    s, y = array(source), array(prediction)
    a, e, h = s @ y, s @ s, y @ y
    d = e * h - a * a
    coefficient = a / e
    target = coefficient * s
    residual = y - target
    target_energy = target @ target
    error_energy = residual @ residual
    ratio = a * a / d
    score = 10 * np.log10(ratio)
    grad = (10 / np.log(10)) * (2 * s / a - (2 * e * y - 2 * a * s) / d)
    return {"dot": a, "source_energy": e, "prediction_energy": h,
            "denominator": d, "coefficient": coefficient,
            "projection": target, "residual": residual,
            "projection_energy": target_energy, "residual_energy": error_energy,
            "ratio": ratio, "score_db": score, "score_gradient_prediction": grad}


def p02(c):
    s, y = array(c["sources"]), array(c["predicted"])
    mixture = s.sum(axis=0)
    pair = [[projection_score(s[j], y[k]) for j in range(len(s))]
            for k in range(len(y))]
    candidates = []
    for perm in permutations(range(len(s))):
        scores = [pair[k][j]["score_db"] for k, j in enumerate(perm)]
        candidates.append({"permutation": list(perm), "scores_db": scores,
                           "mean_score_db": float(np.mean(scores))})
    chosen = min(range(len(candidates)),
                 key=lambda i: (-round(candidates[i]["mean_score_db"], 12),
                                candidates[i]["permutation"]))
    perm = candidates[chosen]["permutation"]
    baseline = [projection_score(x, mixture) for x in s]
    selected = [pair[k][j] for k, j in enumerate(perm)]
    improvements = [selected[k]["score_db"] - baseline[j]["score_db"]
                    for k, j in enumerate(perm)]
    gradient = [-x["score_gradient_prediction"] / len(s) for x in selected]
    scaled = [[projection_score(s[j], scale * y[k]) for k, j in enumerate(perm)]
              for scale in c["scales"]]
    return {"mixture": mixture, "all_pairs": pair, "permutations": candidates,
            "chosen_index": chosen, "chosen_permutation": perm,
            "mixture_baseline_by_source": baseline,
            "improvements_db": improvements,
            "mean_improvement_db": np.mean(improvements),
            "loss_negative_mean_score": -candidates[chosen]["mean_score_db"],
            "loss_gradient_outputs": gradient, "scales": c["scales"],
            "scaled_selected_pairs": scaled,
            "mean_subtraction": "Inputs are already zero-mean; no extra transform is applied."}


def p03(c):
    energies = []
    for i, pair in enumerate(c["signals"]):
        records = []
        for j, signal in enumerate(pair):
            x = array(signal)
            mask = np.asarray(c["active_masks"][i][j], dtype=bool)
            records.append({"signal": x, "active_mask": mask.astype(int),
                            "squared": x ** 2, "active_energy_sum": np.sum(x[mask] ** 2),
                            "active_frames": int(mask.sum()),
                            "mean_active_energy": np.mean(x[mask] ** 2)})
        order = sorted(range(2), key=lambda j: (-round(float(records[j]["mean_active_energy"]), 12), j))
        energies.append({"mixture": i, "sources": records,
                         "source_indices_for_output_channels": order})
    emb = array(c["embedding_pairs"])
    means = array(c["initial_centroids"])
    previous = None
    trace = []
    for step in range(1, c["max_iterations"] + 1):
        records, labels = [], []
        for i, pair in enumerate(emb):
            distance = np.sum((pair[:, None, :] - means[None, :, :]) ** 2, axis=2)
            identity = distance[0, 0] + distance[1, 1]
            swapped = distance[0, 1] + distance[1, 0]
            # The paper's strict '< ... otherwise' chooses the swapped
            # assignment at equality. Decimal rounding makes the toy tie explicit.
            label = [0, 1] if round(float(identity), 12) < round(float(swapped), 12) else [1, 0]
            labels.append(label)
            records.append({"mixture": i, "distances_source_by_cluster": distance,
                            "identity_cost": identity, "swapped_cost": swapped,
                            "cost_keys": [round(float(identity), 12), round(float(swapped), 12)],
                            "source_indices_for_clusters": label,
                            "unconstrained_nearest_clusters": np.argmin(distance, axis=1),
                            "selected_cost": identity if label == [0, 1] else swapped})
        members = [[emb[i, labels[i][k]] for i in range(len(emb))] for k in range(2)]
        new_means = np.mean(members, axis=1)
        after_sse = sum(float(np.sum((emb[i, labels[i][k]] - new_means[k]) ** 2))
                        for i in range(len(emb)) for k in range(2))
        trace.append({"iteration": step, "centroids_before": means, "pairs": records,
                      "members_by_cluster": np.asarray(members),
                      "centroids_after": new_means,
                      "sse_before_centroid_update": sum(r["selected_cost"] for r in records),
                      "sse_after_centroid_update": after_sse,
                      "assignment_unchanged": previous == labels})
        means = new_means
        if previous == labels:
            break
        previous = labels
    return {"energy_assignment": energies, "clustering_trace": trace,
            "final_centroids": means, "final_assignments": labels,
            "converged": trace[-1]["assignment_unchanged"]}


def p04(c):
    labels = np.asarray(c["labels_by_epoch"], dtype=int)
    ref = labels[c["reference_epoch_index"]]
    records = []
    for i, row in enumerate(labels):
        if i:
            changed = np.flatnonzero(row != labels[i-1])
            count = int(len(changed))
        else:
            changed, count = [], None
        reference_diff = np.flatnonzero(row != ref)
        records.append({"epoch": c["epoch_names"][i], "labels": row,
                        "changed_mixture_indices": changed,
                        "adjacent_switches": count,
                        "adjacent_switch_rate": None if count is None else count / len(row),
                        "reference_difference_indices": reference_diff,
                        "reference_differences": int(len(reference_diff)),
                        "reference_difference_rate": len(reference_diff) / len(row)})
    boundary = []
    for t in c["boundary_coordinates"]:
        a, b = (t-1)**2, (t+1)**2
        index = 0 if round(a, 12) <= round(b, 12) else 1
        gradients = [2*(t-1), 2*(t+1)]
        boundary.append({"t": t, "identity_loss": a, "swapped_loss": b,
                         "identity_gradient": gradients[0], "swapped_gradient": gradients[1],
                         "chosen_index": index, "chosen_loss": [a, b][index],
                         "chosen_gradient": gradients[index]})
    return {"epochs": records, "reference_epoch": c["epoch_names"][c["reference_epoch_index"]],
            "pairwise_hamming_counts": np.sum(labels[:, None, :] != labels[None, :, :], axis=2),
            "boundary": boundary}


PARAMETERS = ["W1", "b1", "W2", "b2"]


def copied(params):
    return {k: array(params[k]).copy() for k in PARAMETERS}


def network(x, sources, params, fixed_labels=None):
    x, sources = array(x), array(sources)
    a = x @ params["W1"] + params["b1"]
    h = np.tanh(a)
    flat = h @ params["W2"] + params["b2"]
    prediction = flat.reshape(sources.shape)
    matching = [assignment(y, s) for y, s in zip(prediction, sources)]
    dynamic_labels = [r["chosen"]["permutation"] for r in matching]
    labels = dynamic_labels if fixed_labels is None else fixed_labels
    aligned = np.stack([sources[i, labels[i]] for i in range(len(sources))])
    residual = prediction - aligned
    coordinate_losses = residual ** 2
    dy = 2 * residual / sources.size
    dflat = dy.reshape(flat.shape)
    dW2 = h.T @ dflat
    db2 = dflat.sum(axis=0)
    dh = dflat @ params["W2"].T
    da = dh * (1 - h ** 2)
    dW1 = x.T @ da
    db1 = da.sum(axis=0)
    dx = da @ params["W1"].T
    gradients = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
    # Per-example contributions make both shared-parameter sums explicit.
    contributions = {
        "W1": np.stack([np.outer(x[i], da[i]) for i in range(len(x))]),
        "b1": da,
        "W2": np.stack([np.outer(h[i], dflat[i]) for i in range(len(x))]),
        "b2": dflat,
    }
    return {"inputs": x, "preactivation": a, "hidden": h,
            "flat_prediction": flat, "prediction": prediction,
            "pair_cost_matrices": [r["cost_matrix"] for r in matching],
            "candidate_losses": [[z["loss"] for z in r["all_permutations"]] for r in matching],
            "dynamic_labels": dynamic_labels, "training_labels": labels,
            "aligned_sources": aligned, "residuals": residual,
            "coordinate_squared_errors": coordinate_losses,
            "loss": np.mean(coordinate_losses),
            "dynamic_pit_loss": np.mean([r["chosen"]["loss"] for r in matching]),
            "gradient_prediction": dy, "gradient_flat": dflat,
            "gradient_hidden": dh, "gradient_preactivation": da,
            "gradient_inputs": dx, "gradient_contributions": contributions,
            "gradients": gradients}


def phase(x, s, start, steps, lr, fixed=None, name="pit", snapshot_step=None):
    params = copied(start)
    trace, snapshots = [], {}
    previous = None
    for step in range(1, steps + 1):
        before = network(x, s, params, fixed)
        new = {k: params[k] - lr * before["gradients"][k] for k in PARAMETERS}
        after = network(x, s, new, fixed)
        labels = before["training_labels"]
        switch = None if previous is None else sum(a != b for a, b in zip(previous, labels))
        trace.append({"step": step, "phase": name, "parameters_before": params,
                      "before": before, "parameters_after": new, "after": after,
                      "training_assignment_switches": switch})
        params = new
        previous = [list(row) for row in labels]
        if snapshot_step == step:
            snapshots[str(step)] = [list(row) for row in after["dynamic_labels"]]
    return {"name": name, "initial_parameters": copied(start), "trace": trace,
            "final_parameters": params, "final": network(x, s, params, fixed),
            "snapshots_after_updates": snapshots}


def p05(c):
    s = array(c["sources"])
    x = s.sum(axis=1)
    lr = c["learning_rate"]
    steps = c["phase_steps"]
    first = phase(x, s, c["initial_A"], steps[0], lr, name="stage1-PIT",
                  snapshot_step=c["label_snapshot_step"])
    labels = first["snapshots_after_updates"][str(c["label_snapshot_step"])]
    second = phase(x, s, c["initial_B"], steps[1], lr, labels, name="stage2-fixed-reset")
    third = phase(x, s, second["final_parameters"], steps[2], lr, name="stage3-PIT-continue")
    baseline = phase(x, s, c["initial_A"], sum(steps), lr, name="continuous-PIT")
    summary = [
        {"name": "initial A", "updates": 0,
         "dynamic_pit_loss": network(x, s, copied(c["initial_A"]))["dynamic_pit_loss"]},
        {"name": "stage1 final", "updates": steps[0],
         "dynamic_pit_loss": first["final"]["dynamic_pit_loss"]},
        {"name": "stage2 final", "updates": sum(steps[:2]),
         "dynamic_pit_loss": second["final"]["dynamic_pit_loss"]},
        {"name": "stage3 final", "updates": sum(steps),
         "dynamic_pit_loss": third["final"]["dynamic_pit_loss"]},
        {"name": "continuous PIT final", "updates": sum(steps),
         "dynamic_pit_loss": baseline["final"]["dynamic_pit_loss"]},
    ]
    return {"mixture_inputs": x, "label_snapshot_after_update": c["label_snapshot_step"],
            "fixed_assignments": labels, "stage1": first, "stage2": second,
            "stage3": third, "continuous_pit": baseline, "summary": summary,
            "total_parameters": sum(array(v).size for v in c["initial_A"].values()),
            "loss_normalizer": s.size,
            "stage3_start_equals_stage2_end": all(np.array_equal(third["initial_parameters"][k],
                                                                second["final_parameters"][k])
                                                   for k in PARAMETERS)}


def p06(c):
    rows = c["table1"]
    ref = rows[c["reference_row"]]
    deltas = [{"method": r["method"], "valid_db": r["valid_db"],
               "test_db": r["test_db"], "reported_difference_percent": r["different_percent"],
               "valid_delta_db": r["valid_db"] - ref["valid_db"],
               "test_delta_db": r["test_db"] - ref["test_db"]} for r in rows]
    fig2 = [{"L": n, "different_labels": v,
             "percent_inferred_from_axis": 100 * v / c["axis_implied_training_mixtures"]}
            for n, v in zip(c["fig2_L"], c["fig2_counts"])]
    comparisons = []
    final = c["table2"][-1]
    for r in c["table2"]:
        comparisons.append({**r, "final_minus_sisnri_db": final["si_snri_db"] - r["si_snri_db"],
                            "final_minus_sdri_db": final["sdri_db"] - r["sdri_db"]})
    return {"reference_method": ref["method"], "table1_deltas": deltas,
            "fig2_counts_and_rates": fig2, "fig2_exactly_labeled_scores": c["fig2_labeled_scores"],
            "table2_final_comparison": comparisons,
            "stage2_test_gain_over_pit": rows[6]["test_db"] - rows[4]["test_db"],
            "stage3_test_gain_over_pit": rows[7]["test_db"] - rows[4]["test_db"],
            "stage3_incremental_test_gain": rows[7]["test_db"] - rows[6]["test_db"],
            "stage3_valid_gain_over_pit": rows[7]["valid_db"] - rows[4]["valid_db"]}


CALCULATORS = {"P01": p01, "P02": p02, "P03": p03, "P04": p04, "P05": p05, "P06": p06}


def run(config):
    return plain({name: CALCULATORS[name](config[name]) for name in CALCULATORS})


if __name__ == "__main__":
    import sys
    source = Path(sys.argv[1])
    output = Path(sys.argv[2])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(run(json.loads(source.read_text(encoding="utf-8"))),
                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output, flush=True)
