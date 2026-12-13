"""Recompute the backpropagation lesson with Python's standard library.

python experiments/backpropagation_examples.py
python experiments/backpropagation_examples.py --torch

The optional --torch run checks the same results against PyTorch in float64.
The six-neuron weights come from the lecture at 11:50; target [1, 0] is
an added teaching example. Every other example is constructed for this note.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


class Value:
    """One scalar node; backward() resets this graph's gradients for each call."""

    def __init__(self, data, parents=(), label=""):
        self.data = float(data)
        self.grad = 0.0
        self.parents = tuple(parents)
        self.label = label
        self._backward = lambda: None

    @staticmethod
    def wrap(other):
        return other if isinstance(other, Value) else Value(other)

    def __add__(self, other):
        other = self.wrap(other)
        out = Value(self.data + other.data, (self, other), "+")

        def backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = backward
        return out

    __radd__ = __add__

    def __mul__(self, other):
        other = self.wrap(other)
        left, right = self.data, other.data
        out = Value(left * right, (self, other), "*")

        def backward():
            self.grad += right * out.grad
            other.grad += left * out.grad

        out._backward = backward
        return out

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-self.wrap(other))

    def __rsub__(self, other):
        return self.wrap(other) + (-self)

    def relu(self):
        slope = 1.0 if self.data > 0.0 else 0.0
        out = Value(max(0.0, self.data), (self,), "ReLU")

        def backward():
            self.grad += slope * out.grad

        out._backward = backward
        return out

    def sigmoid(self):
        a = 1.0 / (1.0 + math.exp(-self.data))
        out = Value(a, (self,), "sigmoid")

        def backward():
            self.grad += a * (1.0 - a) * out.grad

        out._backward = backward
        return out

    def backward(self):
        topo, seen = [], set()

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            for parent in node.parents:
                visit(parent)
            topo.append(node)

        visit(self)
        for node in topo:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
        return len(topo)


def close(actual, expected, tolerance=1e-10):
    if isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), (actual, expected)
        for a, b in zip(actual, expected):
            close(a, b, tolerance)
    else:
        assert abs(actual - expected) <= tolerance, (actual, expected, tolerance)


def relu_loss(p):
    z = p["w1"] * 2.0 + p["b1"]
    pred = p["w2"] * max(0.0, z) + p["b2"]
    return 0.5 * (pred - 3.0) ** 2


def two_layer_example():
    initial = {"w1": 1.5, "b1": -1.0, "w2": 0.5, "b2": 0.5}
    p = {name: Value(v, label=name) for name, v in initial.items()}
    z = p["w1"] * 2.0 + p["b1"]
    a = z.relu()
    pred = p["w2"] * a + p["b2"]
    error = pred - 3.0
    loss = 0.5 * error * error
    loss.backward()
    grads = {name: node.grad for name, node in p.items()}
    close(list(grads.values()), [-1.5, -0.75, -3.0, -1.5])
    finite_difference = {}
    for name in p:
        plus, minus = initial.copy(), initial.copy()
        plus[name] += 1e-6
        minus[name] -= 1e-6
        finite_difference[name] = (relu_loss(plus) - relu_loss(minus)) / 2e-6
        close(finite_difference[name], grads[name], 1e-8)
    updated = {name: value - 0.1 * grads[name] for name, value in initial.items()}
    close(relu_loss(updated), 0.10125)
    return {
        "initial": initial, "z": z.data, "a": a.data,
        "prediction": pred.data, "loss": loss.data, "grads": grads,
        "finite_difference": finite_difference,
        "max_fd_error": max(abs(grads[n] - finite_difference[n]) for n in p),
        "updated": updated, "updated_loss": relu_loss(updated),
    }


SOURCE_WEIGHTS = [
    [[1.0, -2.0], [-1.0, 1.0]],
    [[2.0, -1.0], [-2.0, -1.0]],
    [[3.0, -1.0], [-1.0, 4.0]],
]
SOURCE_BIASES = [[1.0, 0.0], [0.0, 0.0], [-2.0, 2.0]]


def lecture_network():
    weights = [[[Value(w) for w in row] for row in layer] for layer in SOURCE_WEIGHTS]
    biases = [[Value(b) for b in layer] for layer in SOURCE_BIASES]
    activations = [[Value(1.0), Value(-1.0)]]
    zs = []
    for layer, bias in zip(weights, biases):
        z = [sum(w * a for w, a in zip(row, activations[-1])) + b
             for row, b in zip(layer, bias)]
        zs.append(z)
        activations.append([v.sigmoid() for v in z])
    target = [1.0, 0.0]  # Added for this lesson, not supplied in the lecture.
    errors = [a - y for a, y in zip(activations[-1], target)]
    loss = sum(0.5 * error * error for error in errors)
    nodes = loss.backward()
    values = [[v.data for v in row] for row in activations]
    deltas = [[v.grad for v in row] for row in zs]
    dweights = [[[v.grad for v in row] for row in layer] for layer in weights]
    manual = [None, None, [(a-y)*a*(1-a) for a, y in zip(values[-1], target)]]
    for layer in (1, 0):
        manual[layer] = [
            values[layer+1][i] * (1-values[layer+1][i]) *
            sum(SOURCE_WEIGHTS[layer+1][j][i] * manual[layer+1][j] for j in range(2))
            for i in range(2)
        ]
    close(deltas, manual)
    for layer in range(3):
        close(dweights[layer], [
            [manual[layer][j] * a for a in values[layer]] for j in range(2)
        ])
    close([round(a, 2) for a in values[1]], [0.98, 0.12])
    close([round(a, 2) for a in values[2]], [0.86, 0.11])
    return {
        "weights": SOURCE_WEIGHTS, "biases": SOURCE_BIASES, "target_added": target,
        "z": [[v.data for v in row] for row in zs], "activations": values,
        "loss": loss.data, "deltas": deltas, "weight_grads": dweights,
        "bias_grads": [[v.grad for v in row] for row in biases],
        "graph_nodes": nodes,
    }


def shared_weight():
    w, x = Value(2.0, label="w"), Value(3.0, label="x")
    linear = w * x
    square = w * w
    pred = linear + square
    error = pred - 8.0
    loss = 0.5 * error * error
    nodes = loss.backward()
    close([pred.data, loss.data, w.grad, x.grad], [10.0, 2.0, 14.0, 4.0])
    # A second call resets this small engine's graph instead of accumulating.
    loss.backward()
    close(w.grad, 14.0)
    return {"prediction": pred.data, "loss": loss.data, "w_grad": w.grad,
            "x_grad": x.grad, "w_path_contributions": [6.0, 4.0, 4.0],
            "graph_nodes": nodes}


def matrix_batch():
    x = [[1.0, 2.0, 3.0], [-1.0, 0.0, 2.0]]
    w = [[1.0, 0.0, -1.0], [2.0, 1.0, 0.5]]
    b = [0.5, -0.5]
    g = [[4.0, -1.0], [2.0, 3.0]]
    y = [[sum(row[k] * w[j][k] for k in range(3)) + b[j] for j in range(2)] for row in x]
    dw = [[sum(g[n][j] * x[n][k] for n in range(2)) for k in range(3)] for j in range(2)]
    db = [sum(row[j] for row in g) for j in range(2)]
    dx = [[sum(g[n][j] * w[j][k] for j in range(2)) for k in range(3)] for n in range(2)]
    close(dw, [[2, 8, 16], [-4, -2, 3]])
    close(db, [6, 2])
    close(dx, [[2, -1, -4.5], [8, 3, -0.5]])
    return {"X": x, "W": w, "b": b, "G": g, "Y": y, "dW": dw, "db": db, "dX": dx}


def accumulation():
    samples = [1.0, 2.0, 3.0]
    w = Value(1.0)
    errors = [w*x for x in samples]
    loss = sum(0.5*e*e for e in errors) * (1.0 / len(samples))
    loss.backward()
    full = w.grad
    batch_means = [sum(x*x for x in group)/len(group) for group in (samples[:2], samples[2:])]
    weighted = batch_means[0]*(2/3) + batch_means[1]*(1/3)
    close(full, 14/3)
    close(weighted, full)
    return {"loss": loss.data, "per_sample_grad": [1, 4, 9], "full_mean_grad": full,
            "microbatch_sizes": [2, 1], "microbatch_mean_grads": batch_means,
            "mean_of_means": sum(batch_means)/2, "weighted_mean": weighted}


def output_seeds():
    a = 1.0/(1.0 + math.exp(-2.0))
    logits = [1.0, 0.0, -1.0]
    exps = [math.exp(z-max(logits)) for z in logits]
    probs = [v/sum(exps) for v in exps]
    ce_grad = [p - float(i == 1) for i, p in enumerate(probs)]
    return {"sigmoid_z": 2.0, "target": 1.0, "sigmoid_a": a,
            "sigmoid_half_mse_delta": (a-1)*a*(1-a),
            "sigmoid_bce_delta": a-1,
            "softmax_logits": logits, "class_index": 1, "softmax": probs,
            "softmax_ce": -math.log(probs[1]), "softmax_ce_grad": ce_grad}


def torch_checks(results):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    tensor = lambda data: torch.tensor(data, dtype=torch.float64, requires_grad=True)
    p = {name: tensor(value) for name, value in results["two_layer"]["initial"].items()}
    pred = p["w2"]*torch.relu(p["w1"]*2+p["b1"]) + p["b2"]
    (0.5*(pred-3)**2).backward()
    close([p[n].grad.item() for n in p], list(results["two_layer"]["grads"].values()))

    weights = [tensor(layer) for layer in SOURCE_WEIGHTS]
    biases = [tensor(layer) for layer in SOURCE_BIASES]
    a = tensor([1.0, -1.0])
    for w, b in zip(weights, biases):
        a = torch.sigmoid(w@a+b)
    (0.5*((a-tensor([1.0, 0.0]))**2).sum()).backward()
    close(a.tolist(), results["lecture_network"]["activations"][-1])
    close([w.grad.tolist() for w in weights], results["lecture_network"]["weight_grads"])
    close([b.grad.tolist() for b in biases], results["lecture_network"]["bias_grads"])

    w, x = tensor(2.0), tensor(3.0)
    (0.5*(w*x+w*w-8)**2).backward()
    close([w.grad.item(), x.grad.item()], [14.0, 4.0])

    m = results["matrix_batch"]
    x, w, b = tensor(m["X"]), tensor(m["W"]), tensor(m["b"])
    ((x@w.T+b)*tensor(m["G"])).sum().backward()
    close(w.grad.tolist(), m["dW"])
    close(b.grad.tolist(), m["db"])
    close(x.grad.tolist(), m["dX"])

    w = tensor(1.0)
    # Each microbatch contributes its loss SUM divided by the total sample count.
    for group in ([1.0, 2.0], [3.0]):
        (0.5*(w*tensor(group))**2).sum().div(3).backward()
    close(w.grad.item(), 14/3)
    accumulated = w.grad.item()

    z = tensor(2.0)
    (0.5*(torch.sigmoid(z)-1)**2).backward()
    close(z.grad.item(), results["output_seeds"]["sigmoid_half_mse_delta"])
    z = tensor(2.0)
    F.binary_cross_entropy_with_logits(z, torch.tensor(1.0, dtype=torch.float64)).backward()
    close(z.grad.item(), results["output_seeds"]["sigmoid_bce_delta"])
    z = tensor([[1.0, 0.0, -1.0]])
    ce = F.cross_entropy(z, torch.tensor([1]))
    ce.backward()
    close(ce.item(), results["output_seeds"]["softmax_ce"])
    close(z.grad[0].tolist(), results["output_seeds"]["softmax_ce_grad"])

    zero = tensor(0.0)
    torch.relu(zero).backward()
    fd_at_zero = (max(0.0, 1e-6)-max(0.0, -1e-6))/2e-6
    close([zero.grad.item(), fd_at_zero], [0.0, 0.5])
    return {"version": torch.__version__, "dtype": "float64", "all_comparisons": "passed",
            "accumulated_microbatch_grad": accumulated,
            "relu_grad_at_zero": zero.grad.item(), "relu_central_difference_at_zero": fd_at_zero}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent /
                        "output/backpropagation/results.json")
    args = parser.parse_args()
    results = {
        "two_layer": two_layer_example(), "lecture_network": lecture_network(),
        "shared_weight": shared_weight(), "matrix_batch": matrix_batch(),
        "accumulation": accumulation(), "output_seeds": output_seeds(),
    }
    if args.torch:
        results["torch"] = torch_checks(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "checks": "passed", "torch": args.torch,
                      "fd_max_error": results["two_layer"]["max_fd_error"],
                      "lecture_loss": results["lecture_network"]["loss"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
