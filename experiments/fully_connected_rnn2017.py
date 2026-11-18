"""Experiments for 2017 Basic Structures Part I.

CPU float64; explicit RNN/LSTM/reset-before GRU equations.
The main suite runs 18 marked-addition models and 15 delayed-tagging models.
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DTYPE = torch.float64
torch.set_num_threads(1)

ADD_CONFIGS = [
    dict(code="rnn16", family="rnn", hidden=16, forget_bias=0.0),
    dict(code="rnn33", family="rnn", hidden=33, forget_bias=0.0),
    dict(code="lstm16-b0", family="lstm", hidden=16, forget_bias=0.0),
    dict(code="lstm16-b1", family="lstm", hidden=16, forget_bias=1.0),
    dict(code="gru16", family="gru", hidden=16, forget_bias=0.0),
    dict(code="gru19", family="gru", hidden=19, forget_bias=0.0),
]
TAG_CONFIGS = [
    dict(code="frame-mlp16", family="mlp", hidden=16, window=1, delay=0),
    dict(code="window7-mlp16", family="mlp", hidden=16, window=7, delay=0),
    dict(code="rnn-delay0", family="rnn", hidden=16, window=1, delay=0),
    dict(code="rnn-delay3", family="rnn", hidden=16, window=1, delay=3),
    dict(code="birnn11", family="birnn", hidden=11, window=1, delay=0),
]

def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def parameter(rng, rows, cols, bound=None):
    if bound is None:
        bound = math.sqrt(6.0 / (rows + cols))
    return nn.Parameter(torch.tensor(rng.uniform(-bound, bound, (rows, cols)), dtype=DTYPE))

class Core(nn.Module):
    def __init__(self, family, inputs, hidden, rng, forget_bias=0.0):
        super().__init__()
        self.family, self.hidden = family, hidden
        gates = {"rnn": 1, "lstm": 4, "gru": 3}[family]
        bound = math.sqrt(6.0 / (inputs + 2 * hidden))
        self.weight = parameter(rng, gates * hidden, inputs + hidden, bound)
        b = np.zeros(gates * hidden)
        if family == "lstm":
            b[hidden:2 * hidden] = forget_bias
        self.bias = nn.Parameter(torch.tensor(b, dtype=DTYPE))

    def forward(self, x, trace=False):
        batch, steps, _ = x.shape
        h = x.new_zeros((batch, self.hidden))
        c = x.new_zeros((batch, self.hidden))
        hs, records = [], {}
        for t in range(steps):
            q = torch.cat((x[:, t], h), dim=-1) @ self.weight.T + self.bias
            if self.family == "rnn":
                h = torch.tanh(q)
                values = {"h": h}
            elif self.family == "lstm":
                ai, af, ag, ao = q.chunk(4, dim=-1)
                i, f, g, o = torch.sigmoid(ai), torch.sigmoid(af), torch.tanh(ag), torch.sigmoid(ao)
                c = f * c + i * g
                h = o * torch.tanh(c)
                values = {"i": i, "f": f, "g": g, "o": o, "c": c, "h": h}
            else:
                ar, az, _ = q.chunk(3, dim=-1)
                r, z = torch.sigmoid(ar), torch.sigmoid(az)
                candidate_input = torch.cat((x[:, t], r * h), dim=-1)
                n = torch.tanh(candidate_input @ self.weight[2 * self.hidden:].T + self.bias[2 * self.hidden:])
                h = z * h + (1.0 - z) * n
                values = {"r": r, "z": z, "n": n, "h": h}
            hs.append(h)
            if trace:
                for key, value in values.items():
                    records.setdefault(key, []).append(value)
        return torch.stack(hs, dim=1), {k: torch.stack(v, dim=1) for k, v in records.items()}

class Model(nn.Module):
    def __init__(self, config, seed):
        super().__init__()
        self.config = dict(config)
        self.task = config["task"]
        self.family = config["family"]
        self.delay = config.get("delay", 0)
        self.window = config.get("window", 1)
        h, d, out = config["hidden"], config["inputs"], config["outputs"]
        rng = np.random.default_rng(seed)
        if self.family == "mlp":
            self.input_weight = parameter(rng, h, d * self.window)
            self.input_bias = nn.Parameter(torch.zeros(h, dtype=DTYPE))
            feature_size = h
        else:
            family = "rnn" if self.family == "birnn" else self.family
            self.core = Core(family, d, h, rng, config.get("forget_bias", 0.0))
            if self.family == "birnn":
                self.reverse_core = Core("rnn", d, h, rng)
            feature_size = h * (2 if self.family == "birnn" else 1)
        self.head_weight = parameter(rng, out, feature_size)
        self.head_bias = nn.Parameter(torch.zeros(out, dtype=DTYPE))

    def forward(self, x, trace=False):
        original_steps = x.shape[1]
        if self.delay:
            x = torch.cat((x, x.new_zeros((x.shape[0], self.delay, x.shape[2]))), dim=1)
        records = {}
        if self.family == "mlp":
            if self.window > 1:
                radius = self.window // 2
                padded = F.pad(x, (0, 0, radius, radius))
                x = torch.cat([padded[:, j:j + original_steps] for j in range(self.window)], dim=-1)
            features = torch.tanh(x @ self.input_weight.T + self.input_bias)
            if trace:
                records["features"] = features
        else:
            features, records = self.core(x, trace=trace)
            if self.family == "birnn":
                reverse, reverse_records = self.reverse_core(torch.flip(x, dims=(1,)), trace=trace)
                reverse = torch.flip(reverse, dims=(1,))
                features = torch.cat((features, reverse), dim=-1)
                records.update({"reverse_" + k: torch.flip(v, dims=(1,)) for k, v in reverse_records.items()})
        if self.task == "addition":
            logits = features[:, -1] @ self.head_weight.T + self.head_bias
        else:
            logits = features @ self.head_weight.T + self.head_bias
            if self.delay:
                logits = logits[:, self.delay:self.delay + original_steps]
        if trace:
            return logits, records
        return logits

def layout(model):
    return [{"name": name, "shape": list(p.shape), "size": p.numel()} for name, p in model.named_parameters()]

def vector(model, gradients=False):
    values = [p.grad if gradients else p for p in model.parameters()]
    return torch.cat([p.detach().reshape(-1) for p in values]).cpu().numpy().copy()

def assign(model, theta):
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.as_tensor(theta[offset:offset + p.numel()].reshape(p.shape), dtype=DTYPE))
            offset += p.numel()

def make_addition(n, steps, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, steps, 2), dtype=np.float64)
    x[:, :, 0] = rng.uniform(-1.0, 1.0, (n, steps))
    first = rng.integers(0, steps // 4, n)
    second = rng.integers(steps // 2, 3 * steps // 4, n)
    x[np.arange(n), first, 1] = 1.0
    x[np.arange(n), second, 1] = 1.0
    y = (x[:, :, 0] * x[:, :, 1]).sum(axis=1, keepdims=True)
    return x, y

def make_tagging(n, steps, seed):
    rng = np.random.default_rng(seed)
    blocks = steps // 4
    labels = rng.integers(0, 2, (n, blocks))
    y = np.repeat(labels, 4, axis=1)
    x = np.zeros((n, steps, 5), dtype=np.float64)
    x[:, :, :4] = np.eye(4)[np.arange(steps) % 4]
    x[:, :, 4] = rng.normal(0.0, 0.2, (n, steps))
    x[:, 3::4, 4] = 2 * labels - 1
    return x, y

def make_data(task, small=False):
    maker = make_addition if task == "addition" else make_tagging
    train_n, val_n, test_n, steps = (512, 256, 512, 16) if small else (2048, 512, 1024, 32)
    specs = {"train": (train_n, steps, 1001), "validation": (val_n, steps, 1002), "test": (test_n, steps, 1003),
             "test-2x": (test_n, 2 * steps, 1004)}
    if task == "addition":
        specs["test-3x"] = (test_n, 3 * steps, 1005)
    return {name: maker(n, t, seed) for name, (n, t, seed) in specs.items()}

def loss_for(task, pred, y):
    if task == "addition":
        return (pred - y).square().mean()
    return F.cross_entropy(pred.reshape(-1, 2), y.reshape(-1))

def infer(model, x):
    with torch.no_grad():
        return np.concatenate([model(torch.as_tensor(x[i:i + 128], dtype=DTYPE)).numpy()
                               for i in range(0, len(x), 128)], axis=0)

def metrics(task, pred, y):
    if task == "addition":
        residual = pred - y
        return {"mse": float(np.mean(residual ** 2)), "mae": float(np.mean(np.abs(residual)))}
    shifted = pred - pred.max(axis=-1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    correct = pred.argmax(axis=-1) == y
    nll = -np.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
    return {"cross_entropy": float(nll.mean()), "accuracy": float(correct.mean()),
            "phase_accuracy": [float(correct[:, p::4].mean()) for p in range(4)]}

def objective(task, report):
    return report["mse" if task == "addition" else "cross_entropy"]

def train_one(config, seed, data, epochs, folder, batch_size=64, learning_rate=0.003):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model = Model(config, seed)
    params = list(model.parameters())
    optimizer = torch.optim.Adam(params, lr=learning_rate, betas=(0.9, 0.999), eps=1e-8,
                                 weight_decay=0.0, foreach=False, fused=False)
    task = config["task"]
    tx = torch.tensor(data["train"][0], dtype=DTYPE)
    ty = torch.tensor(data["train"][1], dtype=DTYPE if task == "addition" else torch.long)
    rng = np.random.default_rng(seed + 1000)
    orders = np.stack([rng.permutation(len(tx)) for _ in range(epochs)])
    checkpoint_theta = [vector(model)]
    initial_train = metrics(task, infer(model, data["train"][0]), data["train"][1])
    initial_val = metrics(task, infer(model, data["validation"][0]), data["validation"][1])
    history = [{"epoch": 0, "updates": 0, "train": initial_train, "validation": initial_val}]
    best, best_epoch = objective(task, initial_val), 0
    step_losses, raw_norms, clip_scales, step_indices = [], [], [], []
    start = time.monotonic()
    first_step = None
    for epoch, order in enumerate(orders, 1):
        for begin in range(0, len(tx), batch_size):
            indices = order[begin:begin + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(tx[indices])
            loss = loss_for(task, pred, ty[indices])
            before = vector(model) if first_step is None else None
            loss.backward()
            raw = vector(model, gradients=True)
            norm = float(torch.sqrt(sum(p.grad.square().sum() for p in params)))
            scale = min(1.0, 5.0 / (norm + 1e-6))
            with torch.no_grad():
                for p in params:
                    p.grad.mul_(scale)
            optimizer.step()
            step_losses.append(float(loss.detach()))
            raw_norms.append(norm)
            clip_scales.append(scale)
            step_indices.append(indices)
            if first_step is None:
                first_step = dict(indices=indices, x=data["train"][0][indices], y=data["train"][1][indices],
                                  theta_before=before, gradient_raw=raw, gradient_clipped=raw * scale,
                                  theta_after=vector(model), logits=pred.detach().numpy(),
                                  m=np.concatenate([optimizer.state[p]["exp_avg"].numpy().ravel() for p in params]),
                                  v=np.concatenate([optimizer.state[p]["exp_avg_sq"].numpy().ravel() for p in params]),
                                  loss=np.array(float(loss.detach())), raw_norm=np.array(norm),
                                  clip_scale=np.array(scale))
        train = metrics(task, infer(model, data["train"][0]), data["train"][1])
        val = metrics(task, infer(model, data["validation"][0]), data["validation"][1])
        checkpoint_theta.append(vector(model))
        history.append({"epoch": epoch, "updates": len(step_losses), "train": train, "validation": val})
        if objective(task, val) < best:
            best, best_epoch = objective(task, val), epoch
        if epoch % 5 == 0:
            print(json.dumps({"task": task, "code": config["code"], "seed": seed, "epoch": epoch,
                              "validation": val, "elapsed_seconds": round(time.monotonic() - start, 2)}), flush=True)
    final_theta = vector(model)
    selected_theta = checkpoint_theta[best_epoch]
    predictions, evaluations = {}, {}
    for label, theta in [("final", final_theta), ("selected", selected_theta)]:
        assign(model, theta)
        evaluations[label] = {}
        for split, (x, y) in data.items():
            p = infer(model, x)
            predictions[label + "__" + split] = p
            evaluations[label][split] = metrics(task, p, y)
    assign(model, selected_theta)
    probe_x = torch.tensor(data["test"][0][:16], dtype=DTYPE, requires_grad=True)
    probe_pred, traces = model(probe_x, trace=True)
    probe = {"x": probe_x.detach().numpy(), "y": data["test"][1][:16], "prediction": probe_pred.detach().numpy()}
    probe.update({k: value.detach().numpy() for k, value in traces.items()})
    if task == "addition":
        probe["input_gradient"] = torch.autograd.grad(probe_pred.sum(), probe_x)[0].numpy()
        changed = data["test"][0][:16].copy()
        first_positions = (changed[:, :, 1] == 1).argmax(axis=1)
        changed[np.arange(16), first_positions, 0] = 0.0
        probe["first_value_zeroed_x"] = changed
        probe["first_value_zeroed_prediction"] = infer(model, changed)
        probe["first_value_zeroed_target"] = (changed[:, :, 0] * changed[:, :, 1]).sum(axis=1, keepdims=True)
    np.savez_compressed(folder / "weights.npz", epochs=np.arange(epochs + 1),
                        theta=np.stack(checkpoint_theta), final=final_theta, selected=selected_theta,
                        selected_epoch=np.array(best_epoch))
    np.savez_compressed(folder / "first-step.npz", **first_step)
    np.savez_compressed(folder / "steps.npz", loss=np.array(step_losses), gradient_norm=np.array(raw_norms),
                        clip_scale=np.array(clip_scales), indices=np.stack(step_indices), orders=orders)
    np.savez_compressed(folder / "optimizer-final.npz",
                        m=np.concatenate([optimizer.state[p]["exp_avg"].numpy().ravel() for p in params]),
                        v=np.concatenate([optimizer.state[p]["exp_avg_sq"].numpy().ravel() for p in params]),
                        step=np.array(len(step_losses)))
    np.savez_compressed(folder / "predictions.npz", **predictions)
    np.savez_compressed(folder / "probes.npz", **probe)
    report = {"status": "complete", "config": config, "seed": seed,
              "parameter_count": sum(p.numel() for p in params), "parameter_layout": layout(model),
              "epochs": epochs, "updates": len(step_losses), "selected_epoch": best_epoch,
              "selection": "strict minimum validation loss among epochs 0 through final; first minimum retained",
              "learning_rate": learning_rate, "batch_size": batch_size, "gradient_clip_norm": 5.0,
              "optimizer": {"name": "Adam", "betas": [0.9, 0.999], "epsilon": 1e-8, "weight_decay": 0.0},
              "dtype": "float64", "device": "cpu", "history": history, "evaluations": evaluations,
              "elapsed_seconds": time.monotonic() - start}
    save_json(folder / "results.json", report)
    return report

def run_suite(output, seeds=(17, 29, 43), small=False, tasks=("addition", "tagging"), route_codes=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    all_reports = []
    for task in tasks:
        folder = output / task
        folder.mkdir(exist_ok=True)
        data = make_data(task, small=small)
        np.savez_compressed(folder / "inputs.npz",
                            **{split + "__" + field: arrays[i]
                               for split, arrays in data.items()
                               for i, field in enumerate(("x", "y"))})
        configs = ADD_CONFIGS if task == "addition" else TAG_CONFIGS
        epochs = (8 if task == "addition" else 6) if small else (20 if task == "addition" else 10)
        reports = []
        for base in configs:
            if route_codes is not None and base["code"] not in route_codes:
                continue
            config = {**base, "task": task, "inputs": 2 if task == "addition" else 5,
                      "outputs": 1 if task == "addition" else 2}
            for seed in seeds:
                dest = folder / f"{config['code']}-seed-{seed}"
                finished = dest / "results.json"
                if finished.exists():
                    report = json.loads(finished.read_text(encoding="utf-8"))
                    print(json.dumps({"status": "existing_completed_run", "path": str(finished)}), flush=True)
                else:
                    report = train_one(config, seed, data, epochs, dest)
                reports.append(report)
                save_json(folder / "results.json", reports)
        if task == "addition":
            mean = float(data["train"][1].mean())
            baseline = {s: metrics(task, np.full_like(y, mean), y) for s, (_, y) in data.items()}
        else:
            baseline = {"causal_population_optimum": {"accuracy": 0.625, "cross_entropy": 0.75 * math.log(2)},
                        "label_rule": "Each four-step block has one independent fair binary label; first three observations are independent of it; fourth is exactly -1 or +1."}
        save_json(folder / "baseline.json", baseline)
        all_reports.extend(reports)
    protocol = {"lesson_id": "fully-connected-rnn-2017", "mode": "notebook_short" if small else "main",
                "seeds": list(seeds), "runs": len(all_reports), "total_updates": sum(r["updates"] for r in all_reports),
                "addition": "Sum two marked U[-1,1] values; one mark in first quarter, one in third quarter; train fixed length, evaluate doubled/tripled lengths.",
                "tagging": "Independent binary labels for four-step blocks, revealed only at step four. Delayed RNN appends three zero input vectors and scores outputs 3 through T+2.",
                "initialization": "NumPy default_rng(seed); each recurrent gate uses uniform +/-sqrt(6/(D+2H)); hidden and cell start at zero; explicit forget bias; head uses Xavier uniform.",
                "minibatches": "Same permutation tape default_rng(seed+1000) for all routes within a task.",
                "training": "CPU float64 Adam, learning_rate .003, beta .9/.999, eps 1e-8; global gradient norm clipping at 5; full BPTT; one thread.",
                "gru": "Reset before recurrent matrix; z weights retained old state, matching course convention.",
                "selection": "Minimum validation loss over initialization and all completed epochs; test sets never choose checkpoints.",
                "saved": ["inputs", "all epoch weights", "first full forward/backward/Adam step", "all minibatch indices/losses/gradient norms", "final optimizer moments", "selected and final predictions on all splits", "hidden/gate traces and input perturbation probes"]}
    save_json(output / "protocol.json", protocol)
    save_json(output / "results.json", all_reports)
    print(json.dumps(protocol, ensure_ascii=False), flush=True)
    return all_reports

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/output/fully-connected-rnn-2017")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--task", choices=["both", "addition", "tagging"], default="both")
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    chosen = ("addition", "tagging") if args.task == "both" else (args.task,)
    run_suite(args.output, seeds=args.seeds, small=args.small, tasks=chosen)
