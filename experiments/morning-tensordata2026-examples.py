"""CPU examples for the 2023 PyTorch tensor/data tutorial.
Run from the project root with .qa/torch-env/Scripts/python.exe.
The five sensor windows are explicit teaching data; no external data/model is used.
"""
from pathlib import Path
import argparse
import copy
import csv
import json
import math
import platform

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/morning-tensordata2026"
FIG = ROOT / "assets/experiments/morning-tensordata2026"
DT = torch.float64


def values(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): values(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [values(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def info(x):
    return {"values": values(x), "shape": list(x.shape), "dtype": str(x.dtype),
            "device": str(x.device), "stride": list(x.stride()),
            "is_contiguous": x.is_contiguous(), "requires_grad": x.requires_grad,
            "is_leaf": x.is_leaf}


def error_from(call):
    """Record the actual error shown by a deliberately incorrect lesson example."""
    try:
        result = call()
    except Exception as exc:
        return {"exception": type(exc).__name__, "message": str(exc)}
    return {"returned": values(result)}


def tensor_examples():
    a = torch.tensor([[1., 2., 3.], [4., 5., 6.]], dtype=DT)
    b = torch.tensor([[1., 3.], [5., 9.]], dtype=DT)
    t = a.transpose(0, 1)
    result = {
        "creation": {
            "integer": info(torch.tensor([[1, -1], [-1, 1]])),
            "floating": info(torch.tensor([[1., -1.], [-1., 1.]])),
            "scalar": info(torch.tensor(3.)),
            "zeros": info(torch.zeros(2, 2)),
            "ones": info(torch.ones(1, 2, 5)),
        },
        "axes": {"a": info(a), "item_1_2": a[1, 2].item(),
                 "sum_all": a.sum().item(), "mean_all": a.mean().item(),
                 "mean_dim0": info(a.mean(0)), "mean_dim1": info(a.mean(1)),
                 "mean_dim1_keepdim": info(a.mean(1, keepdim=True)),
                 "center_rows": info(a-a.mean(1, keepdim=True)),
                 "missing_keepdim_error": error_from(lambda: a-a.mean(1)),
                 "square_input": values(b), "square_row_means": values(b.mean(1)),
                 "square_wrong_centering": values(b-b.mean(1)),
                 "square_row_centering": values(b-b.mean(1, keepdim=True))},
        "layout": {"a": info(a), "transpose": info(t), "reshape": info(a.reshape(3, 2)),
                   "transpose_view_error": error_from(lambda: t.view(6)),
                   "transpose_reshape": info(t.reshape(6)),
                   "transpose_contiguous": info(t.contiguous()),
                   "wrong_add_error": error_from(lambda: a+t)},
        "joining": {"unsqueeze0": info(a.unsqueeze(0)), "unsqueeze1": info(a.unsqueeze(1)),
                    "squeeze_non_singleton": info(a.squeeze(0)),
                    "squeeze_inserted": info(a.unsqueeze(0).squeeze(0)),
                    "cat0": info(torch.cat([a, a+10], 0)),
                    "cat1": info(torch.cat([a, a+10], 1)),
                    "stack0": info(torch.stack([a, a+10], 0))},
    }
    base = a.clone()
    transposed = base.T
    transposed[0, 1] = 40
    result["layout"]["transpose_mutation"] = {"base": values(base), "transpose": values(transposed)}
    base2 = a.clone()
    flat_copy = base2.T.reshape(6)
    flat_copy[0] = 99
    result["layout"]["reshape_after_transpose_mutation"] = {
        "reshaped": values(flat_copy), "base": values(base2)}
    base3 = a.clone()
    slice_view = base3[:1]
    indexed_copy = base3[[0]]
    slice_view[0, 0] = 77
    indexed_copy[0, 1] = 88
    result["layout"]["indexing"] = {
        "base": values(base3), "basic_slice": values(slice_view), "advanced_index": values(indexed_copy)}

    arr = np.array([[1., 2.], [3., 4.]], dtype=np.float64)
    shared = torch.from_numpy(arr)
    copied = torch.tensor(arr)
    casted = shared.to(torch.float32)
    stages = [{"operation": "created", "numpy_00": float(arr[0, 0]),
               "shared_00": shared[0, 0].item(), "copied_00": copied[0, 0].item(),
               "casted_00": casted[0, 0].item()}]
    arr[0, 0] = 99
    stages.append({"operation": "numpy[0,0] = 99", "numpy_00": float(arr[0, 0]),
                   "shared_00": shared[0, 0].item(), "copied_00": copied[0, 0].item(),
                   "casted_00": casted[0, 0].item()})
    shared[0, 0] = 55
    stages.append({"operation": "shared[0,0] = 55", "numpy_00": float(arr[0, 0]),
                   "shared_00": shared[0, 0].item(), "copied_00": copied[0, 0].item(),
                   "casted_00": casted[0, 0].item()})
    result["numpy"] = {"stages": stages, "shared_dtype": str(shared.dtype),
                      "copied_dtype": str(copied.dtype), "casted_dtype": str(casted.dtype),
                      "to_same_dtype_returns_self": shared.to(torch.float64) is shared,
                      "to_float32_returns_self": casted is shared}
    layer32 = nn.Linear(2, 1)
    with torch.no_grad():
        layer32.weight.copy_(torch.tensor([[1., -1.]])); layer32.bias.zero_()
    dtype_input = torch.from_numpy(np.array([[2., 5.]], dtype=np.float64))
    result["dtype"] = {
        "model_dtype": str(layer32.weight.dtype), "input_dtype": str(dtype_input.dtype),
        "mismatch": error_from(lambda: layer32(dtype_input)),
        "corrected": values(layer32(dtype_input.to(layer32.weight.dtype))),
        "integer_requires_grad": error_from(lambda: torch.tensor([1, 2], requires_grad=True)),
        "cuda_available": torch.cuda.is_available(), "actual_device": "cpu"}
    return result


def max_examples():
    x = torch.tensor([[1., 4., 2.], [4., 3., 4.]], dtype=DT)
    other = torch.tensor([[2., 0., 5.], [1., 6., 4.]], dtype=DT)
    row = x.max(dim=1)
    col = x.max(dim=0)
    keep = x.max(dim=1, keepdim=True)
    out = (torch.empty(2, dtype=DT), torch.empty(2, dtype=torch.long))
    d = {"input": values(x), "other": values(other),
         "global": info(x.max()), "row_values": info(row.values), "row_indices": info(row.indices),
         "column_values": info(col.values), "column_indices": info(col.indices),
         "keepdim_values": info(keep.values), "keepdim_indices": info(keep.indices),
         "elementwise": values(torch.max(x, other)),
         "bool_as_dim_error": error_from(lambda: torch.max(x, True)),
         "positional_out_error": error_from(lambda: torch.max(x, 1, False, out))}
    fixed = torch.max(x, 1, False, out=out)
    d["keyword_out"] = {"values": values(fixed.values), "indices": values(fixed.indices)}
    global_x = x.clone().requires_grad_()
    global_x.max().backward()
    axis_x = x.clone().requires_grad_()
    axis_x.max(dim=1).values.sum().backward()
    d["global_max_gradient"] = values(global_x.grad)
    d["row_max_gradient"] = values(axis_x.grad)
    d["slide_examples"] = {
        "p7_global": torch.tensor([[1, 2, 3], [5, 6, 4]]).max().item(),
        "p8_row_values": values(torch.tensor([[1, 2, 7], [5, 6, 4]]).max(dim=1).values),
        "p8_row_indices": values(torch.tensor([[1, 2, 7], [5, 6, 4]]).max(dim=1).indices),
        "p9_elementwise": values(torch.max(torch.tensor([[1, 2, 3], [5, 6, 4]]),
                                          torch.tensor([[2, 4, 6], [1, 3, 5]])))}
    return d


RECORDS = [
    (101, [[1, 2, 3], [4, 5, 6]], -1.),
    (102, [[4, 6, 8], [1, 2, 3]], 3.),
    (103, [[0, 1, 2], [2, 3, 4]], -2.),
    (104, [[8, 6, 4], [2, 2, 2]], 5.),
    (105, [[3, 3, 3], [4, 4, 4]], 0.),
]


def write_csv():
    path = OUT / "sensor-windows.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "a0", "a1", "a2", "b0", "b1", "b2", "target"])
        for ident, window, target in RECORDS:
            writer.writerow([ident, *window[0], *window[1], target])
    return path


class WindowsDataset(Dataset):
    def __init__(self, path):
        with Path(path).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.ids = torch.tensor([int(r["id"]) for r in rows], dtype=torch.long)
        self.x = torch.tensor(
            [[[float(r[f"{sensor}{t}"]) for t in range(3)] for sensor in ("a", "b")]
             for r in rows], dtype=DT)
        self.y = torch.tensor([[float(r["target"])] for r in rows], dtype=DT)
        self.requests = []

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        self.requests.append(int(self.ids[index]))
        return {"id": self.ids[index], "x": self.x[index], "y": self.y[index]}


def loader_examples(path):
    dataset = WindowsDataset(path)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    batches = list(loader)
    d = {"csv": path.relative_to(ROOT).as_posix(), "dataset_length": len(dataset),
         "dataset_x": info(dataset.x), "dataset_y": info(dataset.y),
         "loader_length": len(loader), "requested_ids": list(dataset.requests),
         "batches": [{k: info(v) for k, v in b.items()} for b in batches]}
    dropping = DataLoader(dataset, batch_size=2, shuffle=False, drop_last=True, num_workers=0)
    d["drop_last_ids"] = [values(b["id"]) for b in dropping]
    generator = torch.Generator().manual_seed(20261111)
    shuffled = DataLoader(dataset, batch_size=2, shuffle=True, generator=generator, num_workers=0)
    d["shuffle_epoch1"] = [values(b["id"]) for b in shuffled]
    d["shuffle_epoch2"] = [values(b["id"]) for b in shuffled]
    fresh = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0,
                       generator=torch.Generator().manual_seed(20261111))
    d["shuffle_fresh_same_seed"] = [values(b["id"]) for b in fresh]
    last = batches[-1]
    d["last_batch"] = {
        "x": list(last["x"].shape), "x_squeeze_all": list(last["x"].squeeze().shape),
        "y": list(last["y"].shape), "y_squeeze_all": list(last["y"].squeeze().shape),
        "y_squeeze_last": list(last["y"].squeeze(-1).shape)}
    original_value = dataset.x[0, 0, 0].item()
    batches[0]["x"][0, 0, 0] = 77
    d["batch_mutation"] = {"dataset_before": original_value,
                           "batch_after": batches[0]["x"][0, 0, 0].item(),
                           "dataset_after": dataset.x[0, 0, 0].item()}
    separate = WindowsDataset(path)
    sample = separate[0]
    independent = sample["x"].clone()
    sample["x"][0, 0] = 99
    independent[0, 1] = 88
    d["sample_view_mutation"] = {
        "dataset_after": values(separate.x[0]), "cloned_sample_after": values(independent)}
    return d


def linear_examples(dataset):
    x = dataset.x[:2]
    layer = nn.Linear(3, 2, dtype=DT)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1, 0, -1], [.5, .5, .5]], dtype=DT))
        layer.bias.copy_(torch.tensor([.5, -1], dtype=DT))
    y = layer(x)
    return {"input": info(x), "weight": info(layer.weight), "bias": info(layer.bias),
            "output": info(y), "parameter_count": sum(p.numel() for p in layer.parameters()),
            "flatten_then_wrong_linear": error_from(lambda: layer(x.flatten(1))),
            "manual_max_error": (y-(x@layer.weight.T+layer.bias)).abs().max().item()}


class WindowRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1, dtype=DT)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[1., -1.]], dtype=DT))
            self.linear.bias.zero_()

    def forward(self, x):
        features = x.mean(dim=-1)
        return self.linear(features)


def one_batch_examples(dataset):
    batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)))
    model = WindowRegressor()
    x = batch["x"].detach().clone().requires_grad_()
    # Expand forward explicitly so its pooled features can retain their gradients.
    features = x.mean(dim=-1)
    features.retain_grad()
    pred = model.linear(features)
    pred.retain_grad()
    loss = nn.MSELoss()(pred, batch["y"])
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model_forward_difference = (model(x)-pred).abs().max().item()
    loss.backward()
    e = pred.detach()-batch["y"]
    manual_dpred = 2*e/e.numel()
    manual_dw = manual_dpred.T@features.detach()
    manual_db = manual_dpred.sum(0)
    manual_dfeatures = manual_dpred@model.linear.weight.detach()
    manual_dx = manual_dfeatures.unsqueeze(-1).expand_as(x)/x.shape[-1]
    d = {"ids": values(batch["id"]), "input": info(x), "target": info(batch["y"]),
         "features": info(features), "prediction": info(pred), "loss": loss.item(),
         "state_before_backward": values(before), "grad_prediction": values(pred.grad),
         "grad_features": values(features.grad), "grad_input": values(x.grad),
         "parameter_gradients": {n: values(p.grad) for n, p in model.named_parameters()},
         "manual": {"dpred": values(manual_dpred), "dw": values(manual_dw),
                    "db": values(manual_db), "dfeatures": values(manual_dfeatures), "dx": values(manual_dx)},
         "manual_max_error": max((model.linear.weight.grad-manual_dw).abs().max().item(),
                                  (model.linear.bias.grad-manual_db).abs().max().item(),
                                  (x.grad-manual_dx).abs().max().item()),
         "model_forward_difference": model_forward_difference,
         "parameter_change_after_backward": max((p-before[n]).abs().max().item()
                                                 for n, p in model.named_parameters()),
         "steps": []}
    for lr in [.05, .1]:
        fresh = WindowRegressor()
        optimizer = torch.optim.SGD(fresh.parameters(), lr=lr)
        optimizer.zero_grad()
        before_loss = nn.MSELoss()(fresh(batch["x"]), batch["y"])
        before_loss.backward()
        optimizer.step()
        after_pred = fresh(batch["x"])
        after_loss = nn.MSELoss()(after_pred, batch["y"])
        d["steps"].append({"learning_rate": lr, "updates": 1, "loss_before": before_loss.item(),
                           "weights_after": values(fresh.linear.weight), "bias_after": values(fresh.linear.bias),
                           "prediction_after": values(after_pred), "loss_after": after_loss.item()})
        if lr == .05:
            checkpoint = OUT/"window-model.pt"
            torch.save(fresh.state_dict(), checkpoint)
            loaded = WindowRegressor()
            loaded.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            loaded.eval()
            with torch.no_grad():
                all_pred = loaded(dataset.x)
            d["reload"] = {"path": checkpoint.relative_to(ROOT).as_posix(),
                            "state_keys": list(loaded.state_dict()),
                            "predictions_for_all_five": values(all_pred),
                            "prediction_max_difference": (all_pred-fresh(dataset.x)).abs().max().item()}
    direction = features.detach()@manual_dw.T+manual_db
    d["loss_along_gradient"] = {
        "constant": e.square().mean().item(),
        "linear": (-2*e*direction).mean().item(),
        "quadratic": direction.square().mean().item(),
        "residual_at_zero": values(e), "prediction_change_per_unit_lr": values(-direction)}
    accumulating = WindowRegressor()
    for _ in range(2):
        nn.MSELoss()(accumulating(batch["x"]), batch["y"]).backward()
    d["two_backward_calls"] = {n: values(p.grad) for n, p in accumulating.named_parameters()}
    accumulating.zero_grad(set_to_none=True)
    d["after_zero_grad"] = {n: p.grad for n, p in accumulating.named_parameters()}
    return d


def autograd_examples():
    source = torch.tensor([[1., 0.], [-1., 1.]], dtype=DT, requires_grad=True)
    z = source.square().sum()
    z.backward()
    x = source.detach().clone().requires_grad_()
    vector_error = error_from(lambda: x.square().backward())
    vector_x = source.detach().clone().requires_grad_()
    vector_x.square().backward(torch.ones_like(vector_x))
    cloned_from = torch.tensor([1., 2.], dtype=DT, requires_grad=True)
    cloned = cloned_from.clone()
    cloned.square().sum().backward()
    detached_from = torch.tensor([1., 2.], dtype=DT, requires_grad=True)
    detached = detached_from.detach()
    detached[0] = 99.
    logits = torch.tensor([[2., 0., -1.], [-1., 0., 2.]], dtype=DT)
    labels_float = torch.tensor([0., 2.], dtype=DT)
    numpy_x = torch.tensor([1., 2.], dtype=DT, requires_grad=True)
    return {"source_x": values(source), "source_z": z.item(), "source_gradient": values(source.grad),
            "non_scalar_backward_error": vector_error, "ones_seed_gradient": values(vector_x.grad),
            "clone": {"requires_grad": cloned.requires_grad, "is_leaf": cloned.is_leaf,
                      "gradient_to_original": values(cloned_from.grad)},
            "detach": {"requires_grad": detached.requires_grad, "original_after_shared_mutation": values(detached_from),
                       "detached_after_mutation": values(detached)},
            "numpy_requires_grad_error": error_from(lambda: numpy_x.numpy()),
            "detach_numpy": values(numpy_x.detach().numpy()),
            "cross_entropy": {"logits": values(logits), "float_labels": values(labels_float),
                              "float_error": error_from(lambda: nn.CrossEntropyLoss()(logits, labels_float)),
                              "long_labels": values(labels_float.long()),
                              "correct_loss": nn.CrossEntropyLoss()(logits, labels_float.long()).item()}}


class LayerListExample(nn.Module):
    def __init__(self, registered):
        super().__init__()
        layer = nn.Linear(2, 1, dtype=DT)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[1., -1.]], dtype=DT)); layer.bias.zero_()
        self.layers = nn.ModuleList([layer]) if registered else [layer]

    def forward(self, x):
        return self.layers[0](x)


class ExplicitNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(2, 3, dtype=DT)
        self.activation = nn.ReLU()
        self.layer2 = nn.Linear(3, 1, dtype=DT)
        with torch.no_grad():
            self.layer1.weight.copy_(torch.tensor([[1, 0], [0, 1], [1, -1]], dtype=DT))
            self.layer1.bias.copy_(torch.tensor([0, 0, -1], dtype=DT))
            self.layer2.weight.copy_(torch.tensor([[1, -1, .5]], dtype=DT))
            self.layer2.bias.fill_(.25)

    def forward(self, x):
        return self.layer2(self.activation(self.layer1(x)))


def module_examples(dataset):
    features = dataset.x[:2].mean(-1)
    explicit = ExplicitNetwork()
    sequential = nn.Sequential(copy.deepcopy(explicit.layer1), nn.ReLU(), copy.deepcopy(explicit.layer2))
    bad = LayerListExample(False)
    good = LayerListExample(True)
    nn.MSELoss()(bad(features), dataset.y[:2]).backward()
    return {
        "features": values(features), "explicit_output": values(explicit(features)),
        "sequential_output": values(sequential(features)),
        "same_output_max_difference": (explicit(features)-sequential(features)).abs().max().item(),
        "hidden_before_relu": values(explicit.layer1(features)),
        "hidden_after_relu": values(explicit.activation(explicit.layer1(features))),
        "explicit_parameters": [{"name": n, "shape": list(p.shape), "count": p.numel()}
                                 for n, p in explicit.named_parameters()],
        "explicit_parameter_count": sum(p.numel() for p in explicit.parameters()),
        "plain_list": {"registered_parameter_count": sum(p.numel() for p in bad.parameters()),
                       "state_keys": list(bad.state_dict()),
                       "underlying_weight_gradient": values(bad.layers[0].weight.grad),
                       "optimizer_error": error_from(lambda: torch.optim.SGD(bad.parameters(), lr=.05))},
        "module_list": {"registered_parameter_count": sum(p.numel() for p in good.parameters()),
                        "state_keys": list(good.state_dict()), "output": values(good(features))}}


def run_examples():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(20261111)
    path = write_csv()
    dataset = WindowsDataset(path)
    r = {
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "numpy": np.__version__, "default_dtype": str(torch.get_default_dtype()),
                    "main_example_dtype": str(DT), "device": "cpu", "threads": 1},
        "records": [{"id": i, "x": x, "target": y} for i, x, y in RECORDS],
        "tensor": tensor_examples(), "max": max_examples(), "loader": loader_examples(path),
        "linear_last_axis": linear_examples(dataset), "one_batch": one_batch_examples(dataset),
        "autograd": autograd_examples(), "modules": module_examples(dataset),
        "memory": {"main_dataset_elements": dataset.x.numel(), "main_dataset_element_bytes": dataset.x.element_size(),
                   "main_dataset_data_bytes": dataset.x.numel()*dataset.x.element_size(),
                   "source_large_image_shape": [512, 3, 244, 244],
                   "source_input_float32_bytes": math.prod([512, 3, 244, 244])*4,
                   "source_input_float32_MiB": math.prod([512, 3, 244, 244])*4/(1024**2),
                   "source_large_image_executed": False,
                   "scope": "The source CUDA example is quantified from shape; this program allocates only its small CPU examples."},
    }
    (OUT/"results.json").write_text(json.dumps(values(r), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return r


def make_plots(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "figure.dpi": 160})
    names = []

    def heat(ax, a, title, vmin=None, vmax=None, cmap="Blues", xlabels=None, ylabels=None):
        a = np.asarray(a, dtype=float)
        if a.ndim == 1:
            a = a[None, :]
        im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                val = a[i, j]
                label = f"{val:.3f}".rstrip("0").rstrip(".")
                rgba = im.cmap(im.norm(val))
                color = "white" if .299*rgba[0]+.587*rgba[1]+.114*rgba[2] < .5 else "#14213d"
                ax.text(j, i, label, ha="center", va="center", color=color, fontsize=12)
        ax.set_title(title, pad=10)
        ax.set_xticks(range(a.shape[1]), xlabels or [str(i) for i in range(a.shape[1])])
        ax.set_yticks(range(a.shape[0]), ylabels or [str(i) for i in range(a.shape[0])])
        ax.set_xticks(np.arange(-.5, a.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-.5, a.shape[0], 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        return im

    def save(fig, name):
        path = FIG/(name+".png")
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        names.append(path.relative_to(ROOT).as_posix())

    axdata = r["tensor"]["axes"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    heat(axs[0, 0], axdata["a"]["values"], "A: sensor x time", 0, 6,
         xlabels=["t0", "t1", "t2"], ylabels=["a", "b"])
    heat(axs[0, 1], axdata["mean_dim1_keepdim"]["values"], "Mean over time: (2, 1)", 0, 6,
         xlabels=["mean"], ylabels=["a", "b"])
    heat(axs[1, 0], [axdata["mean_dim0"]["values"]], "Mean over sensors: (3,)", 0, 6,
         xlabels=["t0", "t1", "t2"], ylabels=["mean"])
    heat(axs[1, 1], axdata["center_rows"]["values"], "A - row mean", -1, 1, "RdBu_r",
         xlabels=["t0", "t1", "t2"], ylabels=["a", "b"])
    save(fig, "axis-reductions")

    l = r["tensor"]["layout"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    heat(axs[0, 0], l["a"]["values"], "A: (2, 3), stride (3, 1)", 1, 6)
    heat(axs[0, 1], l["transpose"]["values"], "A.T: (3, 2), stride (1, 3)", 1, 6)
    heat(axs[1, 0], l["reshape"]["values"], "A.reshape(3, 2)", 1, 6)
    axs[1, 1].axis("off")
    axs[1, 1].text(.02, .8, "Flatten each displayed tensor by rows", fontsize=13)
    axs[1, 1].text(.02, .58, "A:       1, 2, 3, 4, 5, 6", fontsize=12)
    axs[1, 1].text(.02, .38, "A.T:    1, 4, 2, 5, 3, 6", fontsize=12)
    axs[1, 1].text(.02, .18, "reshape: 1, 2, 3, 4, 5, 6", fontsize=12)
    save(fig, "transpose-reshape")

    stages = r["tensor"]["numpy"]["stages"]
    fig, ax = plt.subplots(figsize=(10, 3.3), constrained_layout=True)
    ax.axis("off")
    table = ax.table(cellText=[[s["operation"], s["numpy_00"], s["shared_00"], s["copied_00"], s["casted_00"]] for s in stages],
                     colLabels=["Operation", "NumPy", "from_numpy", "tensor(copy)", "to(float32)"],
                     cellLoc="center", loc="center", colWidths=[.32, .14, .18, .18, .18])
    table.auto_set_font_size(False); table.set_fontsize(11); table.scale(1, 2.1)
    ax.set_title("The same [0, 0] element after each write", pad=18)
    save(fig, "numpy-sharing")

    raw = np.asarray(r["loader"]["dataset_x"]["values"]).reshape(5, 6)
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    heat(ax, raw, "Five windows, batch_size=2, shuffle=False", 0, 8,
         xlabels=["a0", "a1", "a2", "b0", "b1", "b2"],
         ylabels=["101 | batch 1", "102 | batch 1", "103 | batch 2", "104 | batch 2", "105 | batch 3"])
    for y in [1.5, 3.5]:
        ax.axhline(y, color="#e76f51", linewidth=3)
    ax.set_xlabel("Six values in each stored sample")
    save(fig, "dataset-batches")

    m = r["max"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    heat(axs[0, 0], m["input"], "X", 0, 6)
    axs[0, 1].axis("off")
    for y, text_value in [( .8, "X.max() = 4"),
                          ( .6, "X.max(dim=1): values [4, 4]"),
                          ( .42, "indices [1, 0]"),
                          ( .22, "X.max(dim=0): values [4, 4, 4]"),
                          ( .05, "indices [1, 0, 1]")]:
        axs[0, 1].text(.02, y, text_value, fontsize=12)
    heat(axs[1, 0], m["other"], "Other", 0, 6)
    heat(axs[1, 1], m["elementwise"], "torch.max(X, other)", 0, 6)
    save(fig, "max-three-forms")

    fig, axs = plt.subplots(2, 1, figsize=(7, 5.6), constrained_layout=True)
    heat(axs[0], m["global_max_gradient"], "Gradient of X.max(): ties share 1", 0, 1)
    heat(axs[1], m["row_max_gradient"], "Gradient of X.max(dim=1).values.sum()", 0, 1)
    save(fig, "max-tie-gradients")

    lin = r["linear_last_axis"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    for i in range(2):
        heat(axs[i, 0], lin["input"]["values"][i], f"Input {101+i}: (2, 3)", -4, 8,
             xlabels=["t0", "t1", "t2"], ylabels=["a", "b"])
        heat(axs[i, 1], lin["output"]["values"][i], f"Linear(3, 2) output {101+i}", -4, 8,
             xlabels=["out 0", "out 1"], ylabels=["a", "b"])
    save(fig, "linear-last-axis")

    b = r["one_batch"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.9), constrained_layout=True)
    for i in range(2):
        heat(axs[i], b["grad_input"][i], f"dL/dX for ID {b['ids'][i]}", -2/3, 2/3, "RdBu_r",
             xlabels=["t0", "t1", "t2"], ylabels=["sensor a", "sensor b"])
    save(fig, "gradient-to-input")

    p = b["loss_along_gradient"]
    eta = np.linspace(0, .12, 241)
    curve = p["constant"]+p["linear"]*eta+p["quadratic"]*eta**2
    fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
    ax.plot(eta, curve, color="#1d4e89", linewidth=2, label="Same batch, one gradient direction")
    points = [(0., b["loss"])] + [(s["learning_rate"], s["loss_after"]) for s in b["steps"]]
    for lr, loss in points:
        ax.scatter([lr], [loss], color="#e76f51", zorder=3)
        ax.annotate(f"eta={lr:g}\nMSE={loss:.4f}", (lr, loss),
                    xytext=(8, 10), textcoords="offset points", fontsize=11)
    ax.set(xlabel="Learning rate for one SGD update", ylabel="MSE on IDs 101 and 102",
           title="One update: step length changes the result", xlim=(-.005, .125))
    ax.grid(alpha=.2); ax.legend(loc="upper center")
    save(fig, "one-step-loss")

    mod = r["modules"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 5.8), constrained_layout=True)
    heat(axs[0, 0], mod["hidden_before_relu"], "Linear(2, 3) before ReLU", -4, 6, "RdBu_r")
    heat(axs[0, 1], mod["hidden_after_relu"], "After ReLU", -4, 6, "RdBu_r")
    heat(axs[1, 0], mod["explicit_output"], "Linear(3, 1) output", -4, 6, "RdBu_r",
         xlabels=["output"], ylabels=["101", "102"])
    axs[1, 1].axis("off")
    axs[1, 1].text(.02, .75, "Explicit Module = Sequential", fontsize=14)
    axs[1, 1].text(.02, .48, "Same 13 parameters\nSame two outputs", fontsize=13)
    axs[1, 1].text(.02, .18, f"Maximum difference: {mod['same_output_max_difference']:g}", fontsize=13)
    save(fig, "module-sequential")
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    if args.plots_only:
        r = json.loads((OUT/"results.json").read_text(encoding="utf-8"))
    else:
        r = run_examples()
    paths = make_plots(r)
    print(json.dumps({"results": (OUT/"results.json").relative_to(ROOT).as_posix(),
                      "main_loss": r["one_batch"]["loss"],
                      "step_losses": [s["loss_after"] for s in r["one_batch"]["steps"]],
                      "manual_gradient_max_error": r["one_batch"]["manual_max_error"],
                      "figures": paths}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
