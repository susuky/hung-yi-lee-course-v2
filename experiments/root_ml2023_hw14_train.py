"""2023 HW14: run the official MLP and six regularizers on fixed Rotated MNIST subsets."""
import argparse, ast, copy, gzip, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms.functional import rotate
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources/notebooks/root-ml2023-hw14-official.ipynb"
TODO = """loss = output.pow(2).sum(dim=1).mean()
loss.backward()
for n, p in self.model.named_parameters():
    precision_matrices[n].data += p.grad.data.abs() / num_data
"""

def official_namespace(completed=True):
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    namespace = dict(torch=torch, nn=nn, F=F, np=np,
                     trange=lambda count, **kwargs: range(count))
    cells = [17, 20, 22, 25, 28, 31, 34, 37, 40]
    definitions = []
    for i in cells:
        module = ast.parse("".join(notebook["cells"][i]["source"]))
        for node in module.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                if completed and isinstance(node, ast.ClassDef) and node.name == "mas":
                    method = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "calculate_importance")
                    for loop in ast.walk(method):
                        if isinstance(loop, ast.For) and isinstance(loop.target, ast.Name) and loop.target.id == "data":
                            loop.body.extend(ast.parse(TODO).body)
                definitions.append(node)
    ast.fix_missing_locations(module := ast.Module(body=definitions, type_ignores=[]))
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace

def read_mnist(split):
    prefix = "train" if split == "train" else "t10k"
    folder = ROOT / "sources/data/mnist"
    with gzip.open(folder / (prefix + "-images-idx3-ubyte.gz"), "rb") as f:
        x = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 28, 28).copy()
    with gzip.open(folder / (prefix + "-labels-idx1-ubyte.gz"), "rb") as f:
        y = np.frombuffer(f.read(), dtype=np.uint8, offset=8).copy()
    return x, y

def balanced_indices(labels, count, seed):
    rng = np.random.default_rng(seed)
    indices = np.concatenate([rng.permutation(np.flatnonzero(labels == d))[:count // 10] for d in range(10)])
    return rng.permutation(indices)

def make_tasks(train_count, test_count, angle_step, seed):
    tx, ty = read_mnist("train")
    vx, vy = read_mnist("test")
    ti = balanced_indices(ty, train_count, seed + 1)
    vi = balanced_indices(vy, test_count, seed + 2)
    raw_train = torch.from_numpy(tx[ti]).float().unsqueeze(1) / 255
    raw_test = torch.from_numpy(vx[vi]).float().unsqueeze(1) / 255
    train_y = torch.from_numpy(ty[ti].astype(np.int64))
    test_y = torch.from_numpy(vy[vi].astype(np.int64))
    angles = [angle_step * i for i in range(5)]
    train_x = [rotate(raw_train, a) for a in angles]
    test_x = [rotate(raw_test, a) for a in angles]
    return dict(train_x=train_x, train_y=train_y, test_x=test_x, test_y=test_y,
                train_indices=ti, test_indices=vi, angles=angles)

def guard_summary(guard):
    values = getattr(guard, "_precision_matrices", getattr(guard, "_n_omega", {}))
    return {n: dict(mean=float(p.mean()), maximum=float(p.max()), nonzero=int(torch.count_nonzero(p)),
                    elements=p.numel()) for n, p in values.items()}

def run_method(name, data, epochs, seed, mas_lambda):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ns = official_namespace(completed=(name != "empty_mas"))
    model = ns["Model"]()
    base_name = "mas" if name in ("empty_mas", "mas_last") else name
    cls = ns[base_name]
    coefficient = {"baseline": 0., "empty_mas": mas_lambda, "ewc": 100.,
                   "mas": mas_lambda, "mas_last": mas_lambda, "si": 1.,
                   "rwalk": 100., "scp": 100.}[name]
    extra = {"epsilon": .1} if name in ("si", "rwalk") else ({"L": 100} if name == "scp" else {})
    guard = cls(model=model, dataloader=None, device="cpu", **extra)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    tests = [DataLoader(TensorDataset(x, data["test_y"]), batch_size=8192, shuffle=False)
             for x in data["test_x"]]
    acc_rows, history, predictions, guards = [], [], [], []
    previous_guards = []
    parameter_count = sum(p.numel() for p in model.parameters())
    started = time.perf_counter()
    for task in range(5):
        loader = DataLoader(TensorDataset(data["train_x"][task], data["train_y"]),
                            batch_size=128, shuffle=True,
                            generator=torch.Generator().manual_seed(seed + 1000 + task))
        epoch_rows = []
        collecting = []
        def evaluate_recorded(current_model, test_loader, device):
            value = ns["evaluate"](current_model, test_loader, device)
            collecting.append(value * 100)
            if len(collecting) == task + 1:
                epoch_rows.append(list(collecting) + [None] * (4 - task))
                collecting.clear()
            return value
        model, optimizer, mean_acc = ns["train"](
            model, optimizer, loader, epochs, guard, coefficient, tests[:task + 1],
            evaluate_recorded, "cpu")
        acc_rows.extend(epoch_rows)
        history.extend(mean_acc)
        with torch.no_grad():
            predictions.append(np.stack([model(x).argmax(1).numpy() for x in data["test_x"]]))
        if base_name in ("ewc", "mas", "rwalk", "scp"):
            previous_guards.append(guard._precision_matrices)
            passed = previous_guards[-1:] if name == "mas_last" else previous_guards
            guard = cls(model=model, dataloader=loader, device="cpu", prev_guards=passed, **extra)
        else:
            guard = cls(model=model, dataloader=loader, device="cpu", **extra)
        guards.append(guard_summary(guard))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        print(json.dumps(dict(method=name, task=task + 1, final_seen_mean=mean_acc[-1],
                              elapsed=round(time.perf_counter()-started, 2))), flush=True)
    matrix = np.stack(predictions)
    phase_accuracy = (matrix == data["test_y"].numpy()[None, None, :]).mean(2) * 100
    diagonal = np.diag(phase_accuracy)
    forgetting = diagonal[:-1] - phase_accuracy[-1, :-1]
    result = dict(method=name, coefficient=coefficient, parameter_count=parameter_count,
                  mean_accuracy=history, task_accuracy_per_epoch=acc_rows,
                  task_accuracy_after_phase=phase_accuracy.tolist(),
                  first_learned_accuracy=diagonal.tolist(),
                  final_old_task_forgetting=forgetting.tolist(),
                  mean_final_old_task_forgetting=float(forgetting.mean()),
                  importance_after_phase=guards,
                  elapsed_seconds=time.perf_counter()-started)
    weights = torch.cat([p.detach().flatten() for p in model.parameters()]).numpy()
    return result, matrix, weights

def run_all(output, train_count=1000, test_count=200, epochs=10, angle_step=20, seed=0, mas_lambda=.1):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    data = make_tasks(train_count, test_count, angle_step, seed)
    np.savez_compressed(output / "data.npz", train_indices=data["train_indices"],
                        test_indices=data["test_indices"], test_labels=data["test_y"].numpy(),
                        train_labels=data["train_y"].numpy(),
                        test_rotations=np.stack([x.numpy() for x in data["test_x"]]),
                        sample_rotations=np.stack([x[:20].numpy() for x in data["train_x"]]),
                        digit_rotations=np.stack([x[[int(torch.where(data["train_y"] == d)[0][0]) for d in range(10)]].numpy() for x in data["train_x"]]))
    config = dict(train_count=len(data["train_y"]), test_count=len(data["test_y"]), epochs=epochs,
                  angle_step=angle_step, angles=data["angles"], seed=seed, mas_lambda=mas_lambda,
                  batch_size=128, test_batch_size=8192, learning_rate=.0001, cpu_threads=2,
                  torch_version=torch.__version__, original_model=True, original_train_function=True,
                  original_evaluate_function=True, original_guard_classes=True,
                  mas_completion=TODO, task_count=5,
                  changes_from_official=["balanced fixed subsets", "cached tensor rotations",
                    "matched per-method initialization and independent train-loader generators",
                    "test shuffle disabled; all chosen test examples retained",
                    "extra per-task accuracy and predictions",
                    "empty MAS and last-guard-only teaching comparisons"])
    results = {}; arrays = {}; baseline_weights = None
    for name in ["baseline", "empty_mas", "ewc", "mas", "si", "rwalk", "scp", "mas_last"]:
        result, predictions, weights = run_method(name, data, epochs, seed, mas_lambda)
        results[name] = result
        arrays[name] = predictions
        if name == "baseline": baseline_weights = weights.copy()
        if name == "empty_mas":
            config["empty_mas_max_final_parameter_difference_from_baseline"] = float(np.max(np.abs(weights-baseline_weights)))
        (output / (name + ".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(output / "predictions.npz", **arrays)
    report = dict(config=config, methods=results)
    (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/output/root-ml2023-hw14/default")
    parser.add_argument("--angle-step", type=float, default=20)
    parser.add_argument("--mas-lambda", type=float, default=.1)
    args = parser.parse_args()
    run_all(ROOT / args.output, angle_step=args.angle_step, mas_lambda=args.mas_lambda)
