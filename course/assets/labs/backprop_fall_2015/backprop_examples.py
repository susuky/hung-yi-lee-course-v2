"""Reproduce every Fall 2015 backpropagation example from an editable JSON."""
from __future__ import annotations
from pathlib import Path
import argparse
import copy
import json
import numpy as np
from backprop_core import (LOSS_KINDS, as_layers, backward, batch, coordinates,
                           finite_differences, forward, loss_seed, plain,
                           premature_update, sigmoid, update, vector)

HERE = Path(__file__).resolve().parent

def default_data():
    return {
        "origin": "本講義的小網路；17個初始參數沿用既有反向傳播算例。",
        "layers": [
            {"W": [[.4, -.2], [-.3, .5], [.2, .1]], "b": [.1, -.1, .05]},
            {"W": [[.3, -.4, .2], [-.2, .1, .5]], "b": [-.05, .1]}],
        "example_x": [1., -2.], "example_target": [1., 0.],
        "batch_x": [[1., -2.], [.5, .25], [-1., 1.5]],
        "batch_targets": [[1., 0.], [0., 1.], [1., 0.]],
        "update_eta": .5, "chain_x": 2., "branch_s": 2.,
        "loss_residual": [3., 4.], "zero_feature_index": 0,
        "hadamard": {"W": [[.3, -.4, .2], [-.2, .1, .5]],
                     "downstream_delta": [-.3, .4], "slopes": [.2, .16, .25]},
        "linear_seed_a": [-.3, .4], "linear_seed_b": [.2, -.1],
        "slope_z": [-8., -2., 0., 2., 8.],
        "finite_difference_h": 1e-4,
        "training": {"epochs": 180, "eta": 1., "loss": "half_sse"}}

def custom_data():
    d = default_data()
    d.update({
        "origin": "本講義自訂版：三層23參數、四筆資料；所有輸出重新計算。",
        "layers": [
            {"W": [[.2, -.1], [-.5, .3]], "b": [.05, -.15]},
            {"W": [[.3, -.4], [.2, .5], [-.6, .1]], "b": [.1, -.05, .2]},
            {"W": [[.4, -.2, .3], [-.3, .1, .5]], "b": [-.05, .08]}],
        "example_x": [.5, -1.], "example_target": [.7, .2],
        "batch_x": [[.5, -1.], [-.7, .4], [1., .2], [0., 1.]],
        "batch_targets": [[.7, .2], [.1, .9], [.8, .1], [.2, .7]],
        "update_eta": .35, "chain_x": -1.5, "branch_s": -1.5,
        "loss_residual": [2., -1.],
        "hadamard": {"W": [[.2, -.5, .1], [.4, .3, -.2]],
                     "downstream_delta": [.25, -.35], "slopes": [.12, .2, .24]},
        "linear_seed_a": [.3, -.7], "linear_seed_b": [.5, .2],
        "slope_z": [-6., -1., 0., 1., 6.],
        "training": {"epochs": 120, "eta": .8, "loss": "half_sse"}})
    return d

def input_differences(layers, X, T, kind, h):
    X = np.asarray(X, dtype=np.float64)
    expected = batch(layers, X, T, kind)["mean_input_gradients"]
    rows = []
    for index in np.ndindex(X.shape):
        values = {}
        for shift in (-2, -1, 1, 2):
            changed = X.copy()
            changed[index] += shift * h
            values[shift] = batch(layers, changed, T, kind)["loss"]
        fd = (values[-2] - 8 * values[-1] + 8 * values[1] - values[2]) / (12 * h)
        rows.append({"sample": index[0] + 1, "feature": index[1] + 1,
                     "analytic": float(expected[index]), "finite_difference": fd,
                     "absolute_error": abs(expected[index] - fd)})
    return {"h": h, "rows": rows,
            "max_absolute_error": max(r["absolute_error"] for r in rows)}

def train(data, output):
    """Full-batch gradient descent; save every actual forward/backward/update."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    layers = as_layers(data["layers"])
    X, T, spec = data["batch_x"], data["batch_targets"], data["training"]
    history, saved = [], {}
    def append(key, value):
        saved.setdefault(key, []).append(np.asarray(value).copy())
    initial = batch(layers, X, T, spec["loss"])
    for step in range(int(spec["epochs"])):
        before = batch(layers, X, T, spec["loss"])
        changed = update(layers, before["gradients"], float(spec["eta"]))
        after = batch(changed, X, T, spec["loss"])
        append("theta_before", vector(layers))
        append("gradient", vector(before["gradients"]))
        append("theta_after", vector(changed))
        append("outputs_before", before["outputs"])
        append("outputs_after", after["outputs"])
        for i in range(len(layers)):
            for field in ("z", "a", "slope"):
                append(f"layer{i+1}_{field}",
                       [f["layers"][i][field] for f in before["forwards"]])
            for field in ("incoming_dC_da", "delta_dC_dz", "contributions_to_previous"):
                append(f"layer{i+1}_{field}",
                       [b["layers"][i][field] for b in before["backwards"]])
        norm = float(np.linalg.norm(vector(before["gradients"])))
        history.append({"step": step + 1, "loss_before": before["loss"],
                        "gradient_norm": norm, "loss_after": after["loss"]})
        layers = changed
    final = batch(layers, X, T, spec["loss"])
    arrays = {key: np.stack(values) for key, values in saved.items()}
    np.savez_compressed(output / "all-steps.npz", **arrays)
    np.savez(output / "final-parameters.npz",
             **{key + str(i + 1): layer[key]
                for i, layer in enumerate(layers) for key in ("W", "b")})
    labels = [c[3] for c in coordinates(layers)]
    table = ["step,loss_before,gradient_norm,loss_after"]
    table += [",".join(str(row[key]) for key in
                      ("step", "loss_before", "gradient_norm", "loss_after"))
              for row in history]
    (output / "history.csv").write_text("\n".join(table) + "\n", encoding="utf-8")
    summary = {
        "origin": data["origin"], "config": spec, "updates": len(history),
        "samples": len(X), "parameters": len(labels), "coordinate_order": labels,
        "initial": initial, "final": final, "final_layers": layers,
        "history": history,
        "arrays": {key: list(value.shape) for key, value in arrays.items()},
        "full_trace": "training/all-steps.npz"}
    (output / "results.json").write_text(
        json.dumps(plain(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary

def evaluate(data, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    layers = as_layers(data["layers"])
    x, target = np.asarray(data["example_x"]), np.asarray(data["example_target"])
    eta, h = float(data["update_eta"]), float(data["finite_difference_h"])
    groups = []
    def add(identifier, title, inputs, outputs):
        groups.append({"number": len(groups) + 1, "id": identifier,
                       "title": title, "inputs": inputs, "outputs": outputs})

    u = float(data["chain_x"])
    add("chain-one-path", "一條路徑：把兩段斜率乘起來",
        {"x": u, "y": "x^2", "z": "3y+1"},
        {"y": u*u, "z": 3*u*u+1, "dy_dx": 2*u, "dz_dy": 3.,
         "dz_dx": 6*u, "direct_derivative": 6*u})
    s = float(data["branch_s"]); xx, yy = s*s, 3*s
    add("chain-two-paths", "同一個s走兩條路，每條都要算",
        {"s": s, "x": "s^2", "y": "3s", "z": "xy"},
        {"x": xx, "y": yy, "z": xx*yy, "dx_ds": 2*s, "dy_ds": 3.,
         "dz_dx": yy, "dz_dy": xx, "via_x": yy*2*s, "via_y": xx*3,
         "total": yy*2*s+xx*3, "direct_derivative": 9*s*s})

    residual = np.asarray(data["loss_residual"], dtype=float)
    loss_cases = {}
    for kind in LOSS_KINDS:
        value, seed = loss_seed(residual, np.zeros_like(residual), kind)
        loss_cases[kind] = {"loss": value, "seed": seed}
    add("loss-seeds", "同一個誤差，三種明確定義的loss",
        {"residual": residual}, {"variants": loss_cases,
          "zero_l2": {"chosen_subgradient": np.zeros_like(residual),
                      "scalar_probe": [-.001, 0., .001],
                      "losses": [.001, 0., .001],
                      "left_derivative": -1., "right_derivative": 1.}})

    labels = [c[3] for c in coordinates(layers)]
    add("network-inputs", "把每個輸入、權重與bias列出來",
        {"layers": layers, "x": x, "target": target},
        {"parameter_count": len(labels), "coordinate_order": labels,
         "parameter_vector": vector(layers),
         "shapes": [{"layer": i+1, "W": list(p["W"].shape), "b": list(p["b"].shape)}
                    for i, p in enumerate(layers)]})
    nets = {}
    for kind in LOSS_KINDS:
        cache = forward(layers, x, target, kind)
        back = backward(layers, cache)
        changed = update(layers, back["gradients"], eta)
        nets[kind] = {"forward": cache, "backward": back, "updated_layers": changed,
                      "after_update": forward(changed, x, target, kind),
                      "finite_difference": finite_differences(layers, [x], [target], kind, h)}
    base = nets["half_sse"]
    add("all-forward", "forward pass：乘、加bias、通過sigmoid",
        {"layers": layers, "x": x, "target": target, "loss": "half_sse"},
        base["forward"])
    add("output-delta", "最後一層從loss的導數開始",
        {"same_output": base["forward"]["output"], "target": target},
        {kind: {"loss": net["forward"]["loss"],
                "seed": net["forward"]["loss_seed"],
                "output_slope": net["forward"]["layers"][-1]["slope"],
                "delta": net["backward"]["layers"][-1]["delta_dC_dz"]}
         for kind, net in nets.items()})
    add("hidden-branches", "每條下游支路帶回多少影響",
        {"layers": layers, "forward": base["forward"]}, base["backward"])
    add("all-gradients", "所有權重、所有bias與輸入的梯度",
        {"coordinate_order": labels},
        {kind: {"gradient_vector": vector(net["backward"]["gradients"]),
                "gradients": net["backward"]["gradients"],
                "input_gradient": net["backward"]["input_gradient"],
                "finite_difference": net["finite_difference"]}
         for kind, net in nets.items()})

    zero_x = x.copy();zero_x[int(data["zero_feature_index"])] = 0.
    zero_forward = forward(layers, zero_x, target, "half_sse")
    zero_backward = backward(layers, zero_forward)
    add("bias-and-zero-feature", "輸入為0時，權重和bias怎麼分開",
        {"x": zero_x, "target": target, "zero_feature": data["zero_feature_index"]},
        {"forward": zero_forward, "backward": zero_backward})

    hd = data["hadamard"]; W = np.asarray(hd["W"]);delta = np.asarray(hd["downstream_delta"])
    slope = np.asarray(hd["slopes"]);terms = W.T * delta[None, :]
    u = terms.sum(axis=1);correct = u*slope
    add("elementwise-and-transpose", "轉置之後，再逐格相乘",
        hd, {"W_shape": list(W.shape), "transpose_shape": list(W.T.shape),
             "contributions": terms, "sum_before_slope": u,
             "delta_previous": correct, "inner_product": float(u@slope)})

    ga, gb = np.asarray(data["linear_seed_a"]), np.asarray(data["linear_seed_b"])
    ba, bb, bab = [backward(layers, base["forward"], seed) for seed in (ga, gb, ga+gb)]
    add("fixed-forward-linearity", "固定這次前傳，反向網路對seed是線性的",
        {"seed_a": ga, "seed_b": gb, "forward": base["forward"]},
        {"backward_a": ba, "backward_b": bb, "backward_sum": bab,
         "parameter_difference": vector(bab["gradients"])-vector(ba["gradients"])-vector(bb["gradients"]),
         "input_difference": bab["input_gradient"]-ba["input_gradient"]-bb["input_gradient"]})

    add("one-update", "算完全部梯度，才一起改權重",
        {"eta": eta, "theta_before": vector(layers), "coordinate_order": labels},
        {kind: {"gradient": vector(net["backward"]["gradients"]),
                "theta_after": vector(net["updated_layers"]), "layers_after": net["updated_layers"],
                "loss_before": net["forward"]["loss"], "forward_after": net["after_update"]}
         for kind, net in nets.items()})
    wrong = premature_update(layers, base["forward"], eta)
    add("premature-update", "把W提前改掉，回傳會多出哪些數值",
        {"eta": eta, "layers_before": layers, "same_forward": base["forward"]},
        {"correct_deltas": [b["delta_dC_dz"] for b in base["backward"]["layers"]],
         "premature": wrong, "correct_theta_after": vector(base["updated_layers"]),
         "premature_theta_after": vector(wrong["layers_after"]),
         "premature_forward_after": forward(wrong["layers_after"], x, target, "half_sse")})

    batches = {kind: batch(layers, data["batch_x"], data["batch_targets"], kind)
               for kind in LOSS_KINDS}
    for kind, item in batches.items():
        matrix_grads = []
        for i in range(len(layers)):
            A = np.column_stack([f["layers"][i]["input"] for f in item["forwards"]])
            D = np.column_stack([b["layers"][i]["delta_dC_dz"] for b in item["backwards"]]) / item["samples"]
            matrix_grads.append({"A_columns": A, "D_columns_already_divided_by_R": D,
                                 "W": D@A.T, "b": D.sum(axis=1)})
        item["matrix_gradients"] = matrix_grads
    add("batch-mean", "三筆或更多樣本，梯度怎麼取平均",
        {"X_rows": data["batch_x"], "target_rows": data["batch_targets"], "layers": layers},
        batches)

    true = batches["l2"];E = true["outputs"]-np.asarray(data["batch_targets"])
    norm = float(np.linalg.norm(E));R = true["samples"]
    alt_seeds = E/(R*norm) if norm else np.zeros_like(E)
    alt_backs = [backward(layers, f, seed) for f, seed in zip(true["forwards"], alt_seeds)]
    alt_grads = [{key: sum(b["gradients"][i][key] for b in alt_backs) for key in ("W", "b")}
                 for i in range(len(layers))]
    add("mean-distance-vs-frobenius", "每筆距離平均，與整張誤差矩陣的距離",
        {"residual_rows": E, "R": R},
        {"mean_sample_distance": true["loss"], "matrix_distance_divided_by_R": norm/R,
         "mean_distance_output_seeds": np.asarray([f["loss_seed"] for f in true["forwards"]])/R,
         "matrix_distance_output_seeds": alt_seeds,
         "mean_distance_gradients": true["gradients"], "matrix_distance_gradients": alt_grads})

    add("finite-difference-batch", "把每個參數與輸入稍微移動，直接量loss的斜率",
        {"h": h, "X_rows": data["batch_x"], "target_rows": data["batch_targets"]},
        {kind: {"parameters": finite_differences(layers, data["batch_x"], data["batch_targets"], kind, h),
                "inputs": input_differences(layers, data["batch_x"], data["batch_targets"], kind, h)}
         for kind in LOSS_KINDS})
    z = np.asarray(data["slope_z"]);a = sigmoid(z)
    add("sigmoid-slope", "同一條sigmoid，在不同位置放大多少",
        {"z": z}, {"activation": a, "slope": a*(1-a)})
    training = train(data, output / "training")
    add("training-run", "用同一份反傳連續更新，每一步都保留下來",
        {"config": data["training"], "X_rows": data["batch_x"],
         "target_rows": data["batch_targets"], "initial_layers": layers},
        {"updates": training["updates"], "parameters": training["parameters"],
         "initial_loss": training["initial"]["loss"], "final_loss": training["final"]["loss"],
         "initial_outputs": training["initial"]["outputs"], "final_outputs": training["final"]["outputs"],
         "history": training["history"], "coordinate_order": training["coordinate_order"],
         "arrays": training["arrays"], "trace": "training/all-steps.npz",
         "full_results": "training/results.json"})
    result = {"origin": data["origin"], "dtype": "float64", "groups": groups}
    (output / "data.json").write_text(json.dumps(plain(data), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (output / "results.json").write_text(json.dumps(plain(result), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return plain(result)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE/"data.json")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--write-default-data", action="store_true")
    args = parser.parse_args()
    if args.write_default_data:
        args.data.parent.mkdir(parents=True, exist_ok=True)
        args.data.write_text(json.dumps(default_data(), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    data = json.loads(args.data.read_text(encoding="utf-8"))
    result = evaluate(data, args.output)
    last = result["groups"][-1]["outputs"]
    print(json.dumps({"groups": len(result["groups"]), "parameters": last["parameters"],
                      "updates": last["updates"], "initial_loss": last["initial_loss"],
                      "final_loss": last["final_loss"]}, ensure_ascii=False))

if __name__ == "__main__":
    main()
