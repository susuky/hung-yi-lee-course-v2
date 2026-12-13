"""The lecture's column-vector backpropagation, written with NumPy.

W[l][i,j] connects previous-layer j to current-layer i.
All layers use sigmoid. Each loss is defined explicitly below.
"""
from __future__ import annotations
import copy
import numpy as np

LOSS_KINDS = ("l2", "sse", "half_sse")

def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value

def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exponent = np.exp(z[~positive])
    out[~positive] = exponent / (1.0 + exponent)
    return out

def as_layers(specification):
    return [{"W": np.asarray(layer["W"], dtype=np.float64).copy(),
             "b": np.asarray(layer["b"], dtype=np.float64).copy()}
            for layer in specification]

def loss_seed(output, target, kind):
    residual = np.asarray(output) - np.asarray(target)
    if kind == "l2":
        loss = float(np.linalg.norm(residual))
        # At residual zero the L2 norm has a set of subgradients; choose zero.
        seed = residual / loss if loss else np.zeros_like(residual)
    elif kind == "sse":
        loss, seed = float(residual @ residual), 2 * residual
    elif kind == "half_sse":
        loss, seed = float(0.5 * (residual @ residual)), residual.copy()
    else:
        raise ValueError("Use l2, sse, or half_sse.")
    return loss, seed

def forward(layers, x, target, kind):
    activation = np.asarray(x, dtype=np.float64)
    records = []
    for index, layer in enumerate(layers, 1):
        terms = layer["W"] * activation[None, :]
        weighted_sum = terms.sum(axis=1)
        z = weighted_sum + layer["b"]
        output = sigmoid(z)
        records.append({"layer": index, "input": activation.copy(),
                        "weighted_terms": terms, "weighted_sum": weighted_sum,
                        "bias": layer["b"].copy(), "z": z, "a": output,
                        "slope": output * (1 - output)})
        activation = output
    target = np.asarray(target, dtype=np.float64)
    loss, seed = loss_seed(activation, target, kind)
    return {"kind": kind, "x": np.asarray(x, dtype=np.float64),
            "target": target, "layers": records, "output": activation,
            "residual": activation - target, "loss": loss, "loss_seed": seed}

def backward(layers, cache, seed=None):
    incoming = np.asarray(cache["loss_seed"] if seed is None else seed,
                          dtype=np.float64).copy()
    records = [None] * len(layers)
    gradients = [None] * len(layers)
    for index in range(len(layers) - 1, -1, -1):
        saved = cache["layers"][index]
        delta = incoming * saved["slope"]
        gradient_w = delta[:, None] * saved["input"][None, :]
        gradient_b = delta.copy()
        # One row per previous-layer unit, one column per outgoing path.
        contributions = layers[index]["W"].T * delta[None, :]
        upstream = contributions.sum(axis=1)
        records[index] = {
            "layer": index + 1, "incoming_dC_da": incoming.copy(),
            "local_slope": saved["slope"], "delta_dC_dz": delta,
            "gradient_W": gradient_w, "gradient_b": gradient_b,
            "contributions_to_previous": contributions,
            "upstream_previous": upstream}
        gradients[index] = {"W": gradient_w, "b": gradient_b}
        incoming = upstream
    return {"layers": records, "gradients": gradients, "input_gradient": incoming}

def coordinates(layers):
    result = []
    for layer_index, layer in enumerate(layers):
        for key in ("W", "b"):
            for index in np.ndindex(layer[key].shape):
                label = key + str(layer_index + 1)
                label += "[" + ",".join(str(i + 1) for i in index) + "]"
                result.append((layer_index, key, index, label))
    return result

def vector(layers):
    return np.concatenate([np.asarray(layer[key]).ravel()
                           for layer in layers for key in ("W", "b")])

def update(layers, gradients, learning_rate):
    return [{key: layer[key] - learning_rate * grad[key] for key in ("W", "b")}
            for layer, grad in zip(layers, gradients)]

def batch(layers, inputs, targets, kind):
    inputs = np.asarray(inputs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    forwards = [forward(layers, x, t, kind) for x, t in zip(inputs, targets)]
    backwards = [backward(layers, cache) for cache in forwards]
    gradients = [{key: np.mean([b["gradients"][i][key] for b in backwards], axis=0)
                  for key in ("W", "b")} for i in range(len(layers))]
    return {"kind": kind, "samples": len(inputs), "inputs": inputs,
            "targets": targets, "loss": float(np.mean([f["loss"] for f in forwards])),
            "forwards": forwards, "backwards": backwards, "gradients": gradients,
            "mean_input_gradients": np.asarray([b["input_gradient"] for b in backwards]) / len(inputs),
            "outputs": np.asarray([f["output"] for f in forwards])}

def finite_differences(layers, inputs, targets, kind, h=1e-4):
    analytic = batch(layers, inputs, targets, kind)
    rows = []
    for layer_index, key, index, label in coordinates(layers):
        values = {}
        for shift in (-2, -1, 1, 2):
            changed = copy.deepcopy(layers)
            changed[layer_index][key][index] += shift * h
            values[shift] = batch(changed, inputs, targets, kind)["loss"]
        derivative = (values[-2] - 8 * values[-1] + 8 * values[1] - values[2]) / (12 * h)
        exact = float(analytic["gradients"][layer_index][key][index])
        rows.append({"parameter": label, "analytic": exact,
                     "minus_2h_loss": values[-2], "minus_h_loss": values[-1],
                     "plus_h_loss": values[1], "plus_2h_loss": values[2],
                     "finite_difference": derivative, "absolute_error": abs(exact - derivative)})
    return {"h": h, "rows": rows,
            "max_absolute_error": max(row["absolute_error"] for row in rows)}

def premature_update(layers, cache, learning_rate):
    """Intentionally change W before propagating to the preceding layer."""
    changed = copy.deepcopy(layers)
    incoming = cache["loss_seed"].copy()
    deltas = [None] * len(layers)
    for i in range(len(layers) - 1, -1, -1):
        saved = cache["layers"][i]
        delta = incoming * saved["slope"]
        deltas[i] = delta
        changed[i]["W"] -= learning_rate * np.outer(delta, saved["input"])
        changed[i]["b"] -= learning_rate * delta
        incoming = changed[i]["W"].T @ delta
    return {"layers_after": changed, "deltas": deltas}
