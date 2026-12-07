"""Small, fully enumerated calculations accompanying the ASV defense lesson."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np


def scalar_model(x, w, b, y):
    x, w = np.asarray(x, float), np.asarray(w, float)
    z = float(w @ x + b)
    p = float(1 / (1 + np.exp(-z)))
    loss = float(np.logaddexp(0, z) - y * z)
    residual = p - y
    return {"logit": z, "p_bonafide": p, "loss": loss,
            "residual": residual, "input_gradient": (residual * w).tolist(),
            "weight_gradient": (residual * x).tolist(), "bias_gradient": residual,
            "predicted_class": int(p >= .5)}


def pgd(x, w, b, target, epsilon, alpha, steps, transform=None):
    x0 = np.asarray(x, float)
    w = np.asarray(w, float)
    S = np.eye(len(x0)) if transform is None else np.asarray(transform, float)
    effective_w = S.T @ w
    current = x0.copy()
    trace = []
    for k in range(steps):
        before = scalar_model(current, effective_w, b, target)
        grad = np.asarray(before["input_gradient"])
        proposed = current - alpha * np.sign(grad)
        clipped = np.clip(proposed, x0 - epsilon, x0 + epsilon)
        after = scalar_model(clipped, effective_w, b, target)
        trace.append({"step": k + 1, "before_x": current.tolist(),
                      "before": before, "sign": np.sign(grad).astype(int).tolist(),
                      "proposed": proposed.tolist(), "after_x": clipped.tolist(),
                      "delta": (clipped - x0).tolist(),
                      "linf": float(np.max(abs(clipped - x0))), "after": after})
        current = clipped
    return {"initial": scalar_model(x0, effective_w, b, target),
            "effective_weight": effective_w.tolist(), "trace": trace,
            "final_x": current.tolist(), "final_features": (S @ current).tolist(),
            "final": scalar_model(current, effective_w, b, target)}


def direction_case(c):
    good = pgd(c["x"], c["w"], c["b"], c["target"], c["epsilon"], c["alpha"], c["steps"])
    original = np.asarray(c["x"], float)
    current = original.copy()
    wrong = []
    for k in range(c["steps"]):
        before = scalar_model(current, c["w"], c["b"], c["target"])
        proposal = np.clip(current + c["alpha"] * np.sign(before["input_gradient"]),
                           original - c["epsilon"], original + c["epsilon"])
        candidate = scalar_model(proposal, c["w"], c["b"], c["target"])
        accept = candidate["loss"] < before["loss"]
        wrong.append({"step": k + 1, "before_x": current.tolist(), "before": before,
                      "plus_candidate": proposal.tolist(), "candidate": candidate,
                      "accepted_if_loss_decreases": accept})
        if accept:
            current = proposal
    return {"targeted_descent": good, "plus_with_decrease_test": wrong,
            "plus_final_x": current.tolist(),
            "projection_lower": (original - c["epsilon"]).tolist(),
            "projection_upper": (original + c["epsilon"]).tolist()}


def filter_case(c):
    x = np.asarray(c["spectrogram"], float)
    kernels = {"mean": np.ones((3, 3)) / 9,
               "gaussian": np.outer([1, 2, 1], [1, 2, 1]) / 16}
    output = {k: np.zeros((x.shape[0] - 2, x.shape[1] - 2)) for k in ["mean", "gaussian", "median"]}
    windows = []
    for i in range(x.shape[0] - 2):
        for j in range(x.shape[1] - 2):
            window = x[i:i+3, j:j+3]
            products = {k: (window * kernel).tolist() for k, kernel in kernels.items()}
            values = {k: float(np.sum(window * kernel)) for k, kernel in kernels.items()}
            values["median"] = float(np.sort(window.ravel(), kind="stable")[4])
            for k, value in values.items():
                output[k][i, j] = value
            windows.append({"output_row": i, "output_col": j,
                            "input_center_row": i + 1, "input_center_col": j + 1,
                            "window": window.tolist(), "sorted": sorted(window.ravel().tolist()),
                            "weighted_terms": products, "values": values})
    return {"kernels": {k: v.tolist() for k, v in kernels.items()},
            "windows": windows, "outputs": {k: v.tolist() for k, v in output.items()}}


def mean_matrix(rows, cols):
    """3x3 mean with edge replication, flattened in row-major order."""
    S = np.zeros((rows * cols, rows * cols))
    for i in range(rows):
        for j in range(cols):
            for di in [-1, 0, 1]:
                for dj in [-1, 0, 1]:
                    ri = min(max(i + di, 0), rows - 1)
                    cj = min(max(j + dj, 0), cols - 1)
                    S[i * cols + j, ri * cols + cj] += 1 / 9
    return S


def filter_gradient_case(c):
    S = mean_matrix(c["rows"], c["cols"])
    args = [c["x"], c["w"], c["b"], c["target"], c["epsilon"], c["alpha"], c["steps"]]
    unaware = pgd(*args)
    aware = pgd(*args, transform=S)
    w, x = np.asarray(c["w"], float), np.asarray(c["x"], float)
    original_filtered = scalar_model(S @ x, w, c["b"], c["target"])
    feature_gradient = np.asarray(original_filtered["input_gradient"])
    contribution = S.T * feature_gradient[None, :]
    evaluations = []
    for name, point in [("original", x), ("base_attack", unaware["final_x"]),
                        ("filter_aware_attack", aware["final_x"])]:
        point = np.asarray(point, float)
        evaluations.append({"name": name, "x": point.tolist(),
                            "unfiltered": scalar_model(point, w, c["b"], c["target"]),
                            "filtered_x": (S @ point).tolist(),
                            "filtered": scalar_model(S @ point, w, c["b"], c["target"])})
    return {"smoothing_matrix": S.tolist(), "row_sums": S.sum(axis=1).tolist(),
            "effective_weight": (S.T @ w).tolist(),
            "initial_gradient_wrt_filtered_features": feature_gradient.tolist(),
            "chain_rule_contributions": contribution.tolist(),
            "initial_gradient_wrt_input": contribution.sum(axis=1).tolist(),
            "base_attack": unaware, "filter_aware_attack": aware, "evaluations": evaluations}


def batch_loss(x, y, w, b):
    rows = [scalar_model(xi, w, b, yi) for xi, yi in zip(x, y)]
    return {"samples": rows, "loss": float(np.mean([s["loss"] for s in rows])),
            "weight_gradient": np.mean([s["weight_gradient"] for s in rows], axis=0).tolist(),
            "bias_gradient": float(np.mean([s["bias_gradient"] for s in rows]))}


def training_case(c):
    x, y = np.asarray(c["x"], float), c["y"]
    w, b = np.asarray(c["w"], float), float(c["b"])
    trace = []
    for step in range(c["outer_steps"]):
        inner = [pgd(xi, w, b, 1-yi, c["epsilon"], c["alpha"], c["inner_steps"])
                 for xi, yi in zip(x, y)]
        adv = np.asarray([v["final_x"] for v in inner])
        clean = batch_loss(x, y, w, b)
        attacked = batch_loss(adv, y, w, b)
        rho = c["adversarial_weight"]
        gw = (1-rho)*np.asarray(clean["weight_gradient"]) + rho*np.asarray(attacked["weight_gradient"])
        gb = (1-rho)*clean["bias_gradient"] + rho*attacked["bias_gradient"]
        loss = (1-rho)*clean["loss"] + rho*attacked["loss"]
        nw, nb = w-c["learning_rate"]*gw, b-c["learning_rate"]*gb
        new_clean, new_attacked = batch_loss(x, y, nw, nb), batch_loss(adv, y, nw, nb)
        trace.append({"step": step+1, "before_w": w.tolist(), "before_b": b,
                      "inner_attacks": inner, "adversarial_x": adv.tolist(),
                      "clean": clean, "adversarial": attacked, "loss": loss,
                      "weight_gradient": gw.tolist(), "bias_gradient": float(gb),
                      "after_w": nw.tolist(), "after_b": float(nb),
                      "after_clean": new_clean, "after_fixed_adversarial": new_attacked,
                      "after_fixed_batch_loss": (1-rho)*new_clean["loss"]+rho*new_attacked["loss"]})
        w, b = nw, nb
    fresh = [pgd(xi, w, b, 1-yi, c["epsilon"], c["alpha"], c["inner_steps"])
             for xi, yi in zip(x, y)]
    fresh_x = [v["final_x"] for v in fresh]
    return {"trace": trace, "final_w": w.tolist(), "final_b": float(b),
            "final_clean": batch_loss(x, y, w, b), "final_fresh_attacks": fresh,
            "final_fresh_adversarial": batch_loss(fresh_x, y, w, b)}


def results_case(c):
    rows = []
    for model, values in c["accuracy_percent"].items():
        for condition, pair in values.items():
            before, after = pair
            before_ref, after_ref = values[c["comparison_reference"]]
            rows.append({"model": model, "condition": condition,
                         "before": before, "after": after,
                         "before_error_percent": 100-before, "after_error_percent": 100-after,
                         "training_change_pp": after-before,
                         "training_relative_error_reduction": (after-before)/(100-before),
                         "before_vs_reference_pp": before-before_ref,
                         "after_vs_reference_pp": after-after_ref,
                         "before_vs_reference_relative_error_reduction": (before-before_ref)/(100-before_ref),
                         "after_vs_reference_relative_error_reduction": (after-after_ref)/(100-after_ref)})
    return {"comparison_reference": c["comparison_reference"], "rows": rows}


VGG_ROWS = [
    ("Conv2D-1-1", "conv", 64, 600, 257), ("MaxPool-1", "pool", 64, 300, 128),
    ("Conv2D-2-1", "conv", 128, 300, 128), ("MaxPool-2", "pool", 128, 150, 64),
    ("Conv2D-3-1", "conv", 256, 150, 64), ("Conv2D-3-2", "conv", 256, 150, 64),
    ("MaxPool-3", "pool", 256, 75, 32), ("Conv2D-4-1", "conv", 512, 75, 32),
    ("Conv2D-4-2", "conv", 512, 75, 32), ("MaxPool-4", "pool", 512, 37, 16),
    ("Conv2D-5-1", "conv", 512, 37, 16), ("Conv2D-5-2", "conv", 512, 37, 16),
    ("MaxPool-5", "pool", 512, 18, 8), ("Avgpool", "pool", 512, 7, 7)]


def architecture_case(c):
    rows, cin = [], c["input_channels"]
    for name, kind, cout, h, width in VGG_ROWS:
        weights = 9*cin*cout if kind == "conv" else 0
        biases = cout if kind == "conv" and c["include_bias"] else 0
        macs = weights*h*width
        rows.append({"name": name, "kind": kind, "input_channels": cin,
                     "output_shape": [cout,h,width], "output_values": cout*h*width,
                     "weights": weights, "biases": biases, "parameters": weights+biases,
                     "multiply_accumulates": macs})
        cin = cout
    flat = 512*7*7
    dense, previous = [], flat
    for index, width in enumerate(c["fc_widths"]):
        weights, biases = previous*width, width if c["include_bias"] else 0
        dense.append({"name": "FC"+str(index+1), "input": previous, "output": width,
                      "weights": weights, "biases": biases, "parameters": weights+biases,
                      "multiply_accumulates": weights})
        previous = width
    conv_params = sum(x["parameters"] for x in rows)
    fc_params = sum(x["parameters"] for x in dense)
    total = conv_params+fc_params
    return {"feature_layers": rows, "flatten": flat, "dense_layers": dense,
            "convolution_parameters": conv_params, "dense_parameters": fc_params,
            "parameters": total, "dense_fraction": fc_params/total,
            "parameter_bytes": total*c["bytes_per_parameter"],
            "parameter_mib": total*c["bytes_per_parameter"]/2**20,
            "multiply_accumulates": sum(x["multiply_accumulates"] for x in rows+dense)}


def calculate(inputs):
    return {"D01": direction_case(inputs["D01"]), "D02": filter_case(inputs["D02"]),
            "D03": filter_gradient_case(inputs["D03"]), "D04": training_case(inputs["D04"]),
            "D05": results_case(inputs["D05"]), "D06": architecture_case(inputs["D06"])}


if __name__ == "__main__":
    import sys
    source, dest = map(Path, sys.argv[1:3])
    result = calculate(json.loads(source.read_text(encoding="utf-8")))
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
