"""PyTorch 2021: original tensor examples and an executable CPU training loop.
Run from the course project root:
    .qa\\torch-env\\Scripts\\python.exe experiments\\pytorch_tutorial_2021.py
The script executes every notebook code cell and keeps its actual output.
"""
from pathlib import Path
import contextlib
import inspect
import io
import json
import platform
import textwrap

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset


def constructor_examples():
    values = [[1, -1], [-1, 1]]
    inferred = torch.tensor(values)
    capital = torch.Tensor(values)
    explicit = torch.tensor(values, dtype=torch.float32)
    array = np.array(values, dtype=np.int64)
    shared = torch.from_numpy(array)
    copied = torch.tensor(array)
    before = shared.tolist()
    array[0, 0] = 9
    size_constructor = torch.Tensor(2, 3)
    return {
        "original_values": values,
        "torch_tensor": {"values": inferred.tolist(), "dtype": str(inferred.dtype)},
        "torch_Tensor": {"values": capital.tolist(), "dtype": str(capital.dtype)},
        "explicit_float": {"values": explicit.tolist(), "dtype": str(explicit.dtype)},
        "from_numpy": {
            "array_dtype": str(array.dtype), "tensor_dtype": str(shared.dtype),
            "before_array_edit": before,
            "array_after_edit": array.tolist(),
            "shared_tensor_after_edit": shared.tolist(),
            "copied_tensor_after_edit": copied.tolist(),
        },
        "size_constructor": {
            "call": "torch.Tensor(2, 3)", "shape": list(size_constructor.shape),
            "dtype": str(size_constructor.dtype),
        },
        "zeros_2_by_2": torch.zeros([2, 2]).tolist(),
        "ones_1_by_2_by_5": torch.ones([1, 2, 5]).tolist(),
    }


def shape_examples():
    source = torch.zeros([1, 2, 3])
    squeezed = source.squeeze(0)
    unsqueezed = squeezed.unsqueeze(1)
    matrix = torch.arange(6).reshape(2, 3)
    return {
        "source_shapes": [list(torch.zeros(shape).shape)
                          for shape in [(5,), (3, 5), (4, 5, 3)]],
        "squeeze": {"before": list(source.shape), "dim": 0,
                    "after": list(squeezed.shape), "elements": squeezed.numel()},
        "unsqueeze": {"before": list(squeezed.shape), "dim": 1,
                      "after": list(unsqueezed.shape), "elements": unsqueezed.numel()},
        "transpose": {"before": matrix.tolist(), "before_shape": list(matrix.shape),
                      "after": matrix.transpose(0, 1).tolist(),
                      "after_shape": list(matrix.transpose(0, 1).shape)},
        "reshape": matrix.reshape(3, 2).tolist(),
        "view": matrix.view(3, 2).tolist(),
        "numpy_expand_dims_shape": list(np.expand_dims(np.zeros((2, 3)), 1).shape),
    }


def cat_example(y_value=0.0):
    x = torch.zeros([2, 1, 3])
    y = torch.full([2, 3, 3], float(y_value))
    z = torch.zeros([2, 2, 3])
    joined = torch.cat([x, y, z], dim=1)
    return {
        "input_shapes": [list(t.shape) for t in (x, y, z)],
        "dim": 1, "y_value": float(y_value),
        "output_shape": list(joined.shape),
        "first_sample_rows": joined[0].tolist(),
    }


def arithmetic_examples():
    x = torch.tensor([[1., -1.], [-1., 1.]])
    y = torch.ones(2, 2)
    return {
        "x": x.tolist(), "y": y.tolist(),
        "add": (x + y).tolist(), "subtract": (x - y).tolist(),
        "power_two": x.pow(2).tolist(),
        "sum": x.sum().item(), "mean": x.mean().item(),
        "sum_dim0": x.sum(dim=0).tolist(),
        "mean_dim1": x.mean(dim=1).tolist(),
    }


def square_gradient(x00=1.0):
    x = torch.tensor([[float(x00), 0.], [-1., 1.]], requires_grad=True)
    z = x.pow(2).sum()
    z.backward()
    return {"x": x.detach().tolist(), "z": z.item(), "gradient": x.grad.tolist()}


def gradient_accumulation():
    x = torch.tensor([[1., 0.], [-1., 1.]], requires_grad=True)
    x.pow(2).sum().backward()
    first = x.grad.clone()
    x.pow(2).sum().backward()
    accumulated = x.grad.clone()
    x.grad = None
    x.pow(2).sum().backward()
    return {"first": first.tolist(), "second_without_clearing": accumulated.tolist(),
            "after_clearing": x.grad.tolist()}


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, 32), nn.Sigmoid(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x)


def layers_and_losses(seed=2021):
    torch.manual_seed(seed)
    layer = nn.Linear(32, 64)
    cases = [(10, 32), (10, 5, 32), (1, 1, 3, 32)]
    shape_results = []
    for shape in cases:
        output = layer(torch.zeros(shape))
        shape_results.append({"input": list(shape), "output": list(output.shape)})
    model = MyModel()
    activation_input = torch.tensor([-1., 0., 1.])
    mse_prediction = torch.tensor([[0.], [1.], [2.]])
    mse_target = torch.tensor([[0.], [0.], [3.]])
    return {
        "linear_weight_shape": list(layer.weight.shape),
        "linear_bias_shape": list(layer.bias.shape),
        "linear_parameter_count": sum(p.numel() for p in layer.parameters()),
        "linear_shapes": shape_results,
        "model": str(model),
        "model_parameter_shapes": {name: list(p.shape) for name, p in model.named_parameters()},
        "model_parameter_count": sum(p.numel() for p in model.parameters()),
        "model_output_shape": list(model(torch.zeros(4, 10)).shape),
        "activation_input": activation_input.tolist(),
        "sigmoid": nn.Sigmoid()(activation_input).tolist(),
        "relu": nn.ReLU()(activation_input).tolist(),
        "mse_prediction": mse_prediction.tolist(), "mse_target": mse_target.tolist(),
        "mse": nn.MSELoss()(mse_prediction, mse_target).item(),
    }


def mode_and_grad_examples():
    torch.manual_seed(2021)
    model = MyModel()
    x = torch.zeros(2, 10)
    model.train()
    training_output = model(x)
    model.eval()
    evaluation_output = model(x)
    with torch.no_grad():
        prediction_output = model(x)
    return {
        "train_output_requires_grad": training_output.requires_grad,
        "eval_output_requires_grad": evaluation_output.requires_grad,
        "no_grad_output_requires_grad": prediction_output.requires_grad,
        "model_training_flag_after_eval": model.training,
        "train_eval_output_max_difference": (training_output - evaluation_output).abs().max().item(),
        "note": "This Linear/Sigmoid model has no mode-dependent layer. eval() sets module mode; no_grad() controls graph recording.",
    }


def weighted_validation_example(batch_size=16):
    predictions = torch.zeros(19, 1)
    targets = torch.cat([torch.ones(16, 1), torch.full((3, 1), 3.0)])
    loader = DataLoader(TensorDataset(predictions, targets), batch_size=batch_size, shuffle=False)
    criterion = nn.MSELoss()
    batch_records = []
    total = 0.0
    for pred, target in loader:
        loss = criterion(pred, target)
        total += loss.item() * len(pred)
        batch_records.append({"samples": len(pred), "batch_mean": loss.item()})
    return {
        "sample_count": len(loader.dataset), "batch_size": batch_size,
        "batches": batch_records, "sum_squared_errors": total,
        "sample_weighted_mean": total / len(loader.dataset),
        "unweighted_batch_mean": sum(b["batch_mean"] for b in batch_records) / len(batch_records),
        "direct_all_samples_mean": criterion(predictions, targets).item(),
    }


class RegressionDataset(Dataset):
    def __init__(self, x, y=None):
        self.x = x
        self.y = y

    def __getitem__(self, index):
        return self.x[index] if self.y is None else (self.x[index], self.y[index])

    def __len__(self):
        return len(self.x)


def make_regression_data(seed=2021):
    generator = torch.Generator().manual_seed(seed)
    x = 2 * torch.rand(95, 10, generator=generator) - 1
    weights = torch.tensor([.4, -.3, .2, .1, -.2, .3, -.1, .05, .15, -.25])
    y = (x @ weights + .2).unsqueeze(1)
    train = RegressionDataset(x[:65], y[:65])
    validation = RegressionDataset(x[65:84], y[65:84])
    test = RegressionDataset(x[84:])
    return train, validation, test, weights


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    batch_records = []
    predictions = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            pred = model(x)
            loss = criterion(pred, y)
        total_loss += loss.cpu().item() * len(x)
        batch_records.append({"samples": len(x), "batch_mean": loss.item()})
        predictions.append(pred.cpu())
    return {
        "sample_weighted_mse": total_loss / len(loader.dataset),
        "unweighted_batch_mse": sum(b["batch_mean"] for b in batch_records) / len(batch_records),
        "batches": batch_records,
    }, torch.cat(predictions, dim=0)


def predict(model, loader, device):
    model.eval()
    predictions = []
    for x in loader:
        x = x.to(device)
        with torch.no_grad():
            pred = model(x)
        predictions.append(pred.cpu())
    return torch.cat(predictions, dim=0)


def train_validate_test(output_dir, batch_size=16, learning_rate=.1, epochs=80, seed=2021):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "model.pt"
    device = torch.device("cpu")
    torch.manual_seed(seed)
    train, validation, test, target_weights = make_regression_data(seed)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    validation_loader = DataLoader(validation, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    model = MyModel().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    initial_train, _ = evaluate(model, DataLoader(train, batch_size=batch_size, shuffle=False),
                                criterion, device)
    initial_validation, _ = evaluate(model, validation_loader, criterion, device)
    best_validation = float("inf")
    history = []
    first_update = None
    for epoch in range(1, epochs + 1):
        model.train()
        training_sum = 0.0
        train_batch_sizes = []
        for x, y in train_loader:
            optimizer.zero_grad()
            x, y = x.to(device), y.to(device)
            before = model.net[0].weight[0, 0].item()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            gradient = model.net[0].weight.grad[0, 0].item()
            optimizer.step()
            if first_update is None:
                after = model.net[0].weight[0, 0].item()
                first_update = {
                    "parameter": "net.0.weight[0,0]", "before": before,
                    "gradient": gradient, "learning_rate": learning_rate, "after": after,
                    "before_minus_lr_gradient": before - learning_rate * gradient,
                }
            training_sum += loss.item() * len(x)
            train_batch_sizes.append(len(x))
        validation_report, validation_prediction = evaluate(model, validation_loader, criterion, device)
        validation_mse = validation_report["sample_weighted_mse"]
        history.append({"epoch": epoch,
                        "training_online_mse": training_sum / len(train),
                        "validation_mse": validation_mse,
                        "validation_unweighted_batch_mse": validation_report["unweighted_batch_mse"]})
        if validation_mse < best_validation:
            best_validation = validation_mse
            best_epoch = epoch
            best_validation_prediction = validation_prediction.clone()
            torch.save(model.state_dict(), checkpoint)

    loaded = MyModel().to(device)
    loaded.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    loaded_validation, loaded_validation_prediction = evaluate(
        loaded, validation_loader, criterion, device)
    regrouped_validation, _ = evaluate(
        loaded, DataLoader(validation, batch_size=8, shuffle=False), criterion, device)
    final_train, _ = evaluate(
        loaded, DataLoader(train, batch_size=batch_size, shuffle=False), criterion, device)
    test_prediction = predict(loaded, test_loader, device)
    summary = {
        "device": str(device), "seed": seed, "batch_size": batch_size,
        "learning_rate": learning_rate, "epochs": epochs,
        "parameter_count": sum(p.numel() for p in loaded.parameters()),
        "train_samples": len(train), "validation_samples": len(validation), "test_samples": len(test),
        "train_batch_sizes": train_batch_sizes,
        "target_rule": {"weights": target_weights.tolist(), "bias": .2},
        "initial_train_mse": initial_train["sample_weighted_mse"],
        "initial_validation_mse": initial_validation["sample_weighted_mse"],
        "first_update": first_update,
        "best_epoch": best_epoch, "best_validation_mse": best_validation,
        "loaded_train_mse": final_train["sample_weighted_mse"],
        "loaded_validation": loaded_validation,
        "same_model_validation_batch_size_8": regrouped_validation,
        "save_load_validation_prediction_max_difference": (
            best_validation_prediction - loaded_validation_prediction).abs().max().item(),
        "checkpoint": checkpoint.as_posix(),
        "test_prediction_shape": list(test_prediction.shape),
        "test_predictions_in_input_order": test_prediction.flatten().tolist(),
        "history": history,
    }
    return loaded, summary


def three_max_examples():
    global_input = torch.tensor([[1, 2, 3], [5, 6, 4]])
    dimension_input = torch.tensor([[1, 2, 7], [5, 6, 4]])
    elementwise_input = torch.tensor([[1, 2, 3], [5, 6, 4]])
    other = torch.tensor([[2, 4, 6], [1, 3, 5]])
    values0, indices0 = torch.max(dimension_input, dim=0)
    values1, indices1 = torch.max(dimension_input, dim=1)
    kept, kept_indices = torch.max(dimension_input, dim=0, keepdim=True)
    maximum = torch.max(global_input)
    return {
        "global": {"input": global_input.tolist(), "value": maximum.item(),
                   "shape": list(maximum.shape), "return_type": type(maximum).__name__},
        "dimension": {
            "input": dimension_input.tolist(),
            "dim0_values": values0.tolist(), "dim0_indices": indices0.tolist(),
            "dim1_values": values1.tolist(), "dim1_indices": indices1.tolist(),
            "keepdim_values": kept.tolist(), "keepdim_indices": kept_indices.tolist(),
            "keepdim_shape": list(kept.shape), "indices_dtype": str(indices0.dtype),
        },
        "elementwise": {
            "input": elementwise_input.tolist(), "other": other.tolist(),
            "output": torch.max(elementwise_input, other).tolist(),
        },
    }


def max_argument_calls(seed=2021):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(4, 5, generator=generator)
    y = torch.randn(4, 5, generator=generator)
    z = torch.randn(4, 5, generator=generator)
    calls = {
        "max(x,0)": torch.max(x, 0),
        "max(input=x,dim=0)": torch.max(input=x, dim=0),
        "max(x,0,False)": torch.max(x, 0, False),
        "max(x,dim=0,keepdim=True)": torch.max(x, dim=0, keepdim=True),
    }
    correct = {name: {"values": value.values.tolist(), "indices": value.indices.tolist(),
                       "shape": list(value.values.shape)}
               for name, value in calls.items()}
    p = (torch.empty(5, dtype=x.dtype), torch.empty(5, dtype=torch.long))
    torch.max(x, 0, False, out=p)
    correct["max(x,0,False,out=p)"] = {
        "values": p[0].tolist(), "indices": p[1].tolist(),
        "shape": list(p[0].shape), "indices_dtype": str(p[1].dtype),
    }
    errors = {}
    try:
        torch.max(x, 0, False, p)
    except TypeError as error:
        errors["positional_out"] = {"type": type(error).__name__,
                                    "message": str(error).splitlines()[0]}
    try:
        torch.max(x, True)
    except TypeError as error:
        errors["bool_as_dim"] = {"type": type(error).__name__,
                                 "message": str(error).splitlines()[0]}
    return {
        "x": x.tolist(), "y": y.tolist(), "z": z.tolist(),
        "global_max": torch.max(x).item(), "correct_calls": correct,
        "elementwise_max": torch.max(x, y).tolist(), "errors": errors,
        "original_buffer_note": "Official cell9 keeps dim (1,5), then cell10 reuses p with keepdim=False. This example allocates matching (5,) value and long-index buffers.",
    }


def mismatched_shape_example(seed=2021):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(4, 5, generator=generator)
    y = torch.randn(5, 4, generator=generator)
    error_result = None
    try:
        x + y
    except RuntimeError as error:
        error_result = {"type": type(error).__name__, "message": str(error).splitlines()[0]}
    corrected = x + y.transpose(0, 1)
    return {"x_shape": list(x.shape), "y_shape": list(y.shape), "error": error_result,
            "transposed_y_shape": list(y.transpose(0, 1).shape),
            "result_shape": list(corrected.shape), "result": corrected.tolist()}


def cross_entropy_dtype_example(seed=2021):
    outputs = torch.randn(5, 5, generator=torch.Generator().manual_seed(seed))
    labels = torch.Tensor([1, 2, 3, 4, 0])
    criterion = nn.CrossEntropyLoss()
    error_result = None
    try:
        criterion(outputs, labels)
    except RuntimeError as error:
        error_result = {"type": type(error).__name__, "message": str(error).splitlines()[0]}
    long_labels = labels.long()
    loss = criterion(outputs, long_labels)
    per_item = -torch.log_softmax(outputs, dim=1)[torch.arange(5), long_labels]
    return {
        "logits": outputs.tolist(), "labels": labels.tolist(),
        "before_dtype": str(labels.dtype), "error": error_result,
        "after_dtype": str(long_labels.dtype), "fixed_loss": loss.item(),
        "per_sample_nll": per_item.tolist(), "mean_nll": per_item.mean().item(),
        "lowercase_constructor_dtype": str(torch.tensor([1, 2, 3, 4, 0]).dtype),
    }


class AlphabetDataset(Dataset):
    def __init__(self, include_uppercase=False):
        self.data = "abcdefghijklmnopqrstuvwxyz"
        self.include_uppercase = include_uppercase

    def __getitem__(self, index):
        if index >= len(self.data):
            return self.data[index % len(self.data)].upper()
        return self.data[index]

    def __len__(self):
        return len(self.data) * (2 if self.include_uppercase else 1)


def collect_alphabet(dataset, batch_size, shuffle, seed=2021):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                        generator=torch.Generator().manual_seed(seed))
    letters = []
    sizes = []
    for batch in loader:
        letters.extend(batch)
        sizes.append(len(batch))
    return {"letters": "".join(letters), "count": len(letters), "batch_sizes": sizes}


def alphabet_examples(seed=2021):
    lower = AlphabetDataset(False)
    expanded = AlphabetDataset(True)
    ordered_lower = collect_alphabet(lower, 1, False, seed)
    shuffled_lower = collect_alphabet(lower, 1, True, seed)
    ordered_expanded = collect_alphabet(expanded, 1, False, seed)
    shuffled_one = collect_alphabet(expanded, 1, True, seed)
    shuffled_eight = collect_alphabet(expanded, 8, True, seed)
    return {
        "stored_lowercase": expanded.data,
        "lowercase_len": len(lower), "expanded_len": len(expanded),
        "indexed_examples": {str(i): expanded[i] for i in [0, 25, 26, 51]},
        "ordered_lowercase": ordered_lower, "shuffled_lowercase": shuffled_lower,
        "ordered_52": ordered_expanded, "shuffled_52_batch1": shuffled_one,
        "shuffled_52_batch8": shuffled_eight,
        "same_shuffle_order_with_same_seed": shuffled_one["letters"] == shuffled_eight["letters"],
    }


def device_example():
    torch.manual_seed(2021)
    device = torch.device("cpu")
    model = nn.Linear(5, 1).to(device)
    x = torch.Tensor([1, 2, 3, 4, 5]).to(device)
    with torch.no_grad():
        output = model(x)
    return {
        "model_device": str(next(model.parameters()).device),
        "input_device": str(x.device), "input_shape": list(x.shape),
        "output_shape": list(output.shape), "output": output.tolist(),
        "cuda_available": torch.cuda.is_available(),
        "source_gpu_error": {
            "source": "Part2 p11; official notebook cells17–18",
            "original_configuration": "model cuda:0, input cpu",
            "original_error_type": "RuntimeError",
            "execution": "source example; CPU code above uses one common device",
        },
    }


def image_memory_arithmetic(counts=(1, 16, 512, 2048)):
    records = []
    for batch in counts:
        elements = batch * 3 * 244 * 244
        byte_count = elements * 4
        records.append({"batch": batch, "shape": [batch, 3, 244, 244],
                        "dtype": "float32", "elements": elements,
                        "bytes": byte_count, "MiB": byte_count / 1024**2})
    return {
        "rows": records,
        "slide_batch": 512, "official_notebook_code_batch": 2048,
        "official_notebook_comment_batch": 512,
        "original_error_type": "RuntimeError (2021 CUDA out-of-memory example)",
        "execution": "arithmetic only; no image tensor or GPU allocation",
        "memory_scope": "input tensor only; model parameters, activations and gradients occupy additional memory",
    }


def source_map():
    return {
        "part1": {
            "video": "8DaeP2vSu90", "read_seconds": [0, 1321.02966], "audio_clips": 6,
            "pdf": "sources/pdf/ml2021-pytorch-tutorial-1.pdf", "pages_read": [1, 46],
            "mapping": [
                {"pages": [8, 10], "functions": ["constructor_examples"]},
                {"pages": [9, 18], "functions": ["shape_examples", "cat_example", "arithmetic_examples"]},
                {"pages": [19, 21], "functions": ["device_example", "square_gradient", "gradient_accumulation"]},
                {"pages": [23, 24], "functions": ["RegressionDataset", "AlphabetDataset", "collect_alphabet"]},
                {"pages": [26, 34], "functions": ["MyModel", "layers_and_losses"]},
                {"pages": [36, 42], "functions": ["train_validate_test", "evaluate", "predict", "weighted_validation_example", "mode_and_grad_examples"]},
            ],
        },
        "part2": {
            "video": "CyV3zbcuufs", "read_seconds": [0, 560.994104], "audio_clips": 3,
            "pdf": "sources/pdf/ml2021-pytorch-tutorial-2.pdf", "pages_read": [1, 15],
            "native_pages_checked": [7, 8, 9],
            "mapping": [
                {"pages": [3, 10], "functions": ["three_max_examples", "max_argument_calls"]},
                {"pages": [11, 15], "functions": ["device_example", "mismatched_shape_example", "image_memory_arithmetic", "cross_entropy_dtype_example"]},
            ],
        },
        "official_notebook": {
            "path": "sources/notebooks/ml2021-pytorch-tutorial-official.ipynb",
            "url": "https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/Pytorch/Pytorch_Tutorial.ipynb",
            "cells_read": [0, 36],
            "mapping": [
                {"cells": [2, 13], "functions": ["max_argument_calls"]},
                {"cells": [17, 24], "functions": ["device_example", "mismatched_shape_example", "image_memory_arithmetic", "cross_entropy_dtype_example"]},
                {"cells": [26, 36], "functions": ["AlphabetDataset", "collect_alphabet", "alphabet_examples"]},
            ],
        },
        "added_worked_examples": [
            "from_numpy shared array edit versus torch.tensor copy",
            "one changed tensor entry in the square-sum gradient",
            "gradient accumulation and clearing",
            "explicit 19-sample validation arithmetic at batch16 and batch8",
            "65/19/11 synthetic regression split and a complete 385-parameter training/save/load pipeline",
            "same trained model re-evaluated with validation batch8",
        ],
    }


def build_notebook_cells():
    cells = []

    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

    def code(text):
        cells.append({"cell_type": "code", "metadata": {}, "source": text,
                      "execution_count": None, "outputs": []})

    def definitions(*objects):
        return "\n\n".join(textwrap.dedent(inspect.getsource(obj)).rstrip() for obj in objects)

    md("# PyTorch 2021：把原範例跑到訓練、驗證與存檔\n\n"
       "對照張恆瑞的 PyTorch Tutorial 與許湛然的 Documentation and Common Errors。"
       "這份伴讀保留課堂原始張量、三種 max 的各自輸入，以及官方 Colab 的 26／52 字母 Dataset。"
       "訓練部分用 65／19／11 筆自造資料，讓 batch_size=16 的尾批大小看得見。"
       "\n\n程式固定使用 CPU。從上到下執行，每個主題都附可修改的函式與呼叫。")
    code("from pathlib import Path\nimport json\nimport platform\nimport numpy as np\nimport torch\n"
         "from torch import nn\nfrom torch.utils.data import Dataset, DataLoader, TensorDataset\n\n"
         "torch.set_default_dtype(torch.float32)\ntorch.set_num_threads(1)\n"
         "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "OUTPUT_DIR = PROJECT_ROOT / 'experiments/output/pytorch-tutorial-2021'\n"
         "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n"
         "results = {'runtime': {'python': platform.python_version(), 'torch': torch.__version__, "
         "'numpy': np.__version__, 'device': 'cpu'}}\n"
         "print(json.dumps(results['runtime'], ensure_ascii=False, indent=2))")

    md("## 1. Constructor：小寫 tensor 與大寫 Tensor\n\n"
       "Part1 p8–10；Part2 p15。小寫 torch.tensor 依資料推斷 dtype；"
       "大寫 torch.Tensor 是這個原例中產生浮點 label 的原因。"
       "from_numpy 與原陣列共享記憶體：把 NumPy 的左上角改成 9，看哪一個 tensor 跟著變。"
       "torch.Tensor(2, 3) 的兩個整數是大小，這格只查看它的 shape。")
    code(definitions(constructor_examples) +
         "\n\nresults['constructors'] = constructor_examples()\n"
         "print(json.dumps(results['constructors'], ensure_ascii=False, indent=2))")

    md("## 2. Shape、squeeze、unsqueeze、transpose、cat\n\n"
       "Part1 p9、p11–14、p17–18。squeeze(0) 把 (1,2,3) 變 (2,3)，"
       "unsqueeze(1) 再得到 (2,1,3)。transpose 交換軸；reshape 依元素順序重排形狀。"
       "\n\ncat 原值是三個全零 tensor：(2,1,3)、(2,3,3)、(2,2,3)。"
       "第二次只把 y 的填充值改成 2，觀察中間三列來自哪一段。")
    code(definitions(shape_examples, cat_example) +
         "\n\nresults['shapes'] = shape_examples()\n"
         "results['cat_original'] = cat_example(y_value=0)\n"
         "results['cat_changed_y'] = cat_example(y_value=2)\n"
         "for name in ['shapes', 'cat_original', 'cat_changed_y']:\n"
         "    print(name, json.dumps(results[name], ensure_ascii=False, indent=2))")

    md("## 3. 加減、平方、加總、平均\n\n"
       "Part1 p15–16。這裡用明確的浮點矩陣，先猜每個位置的結果，再看 sum 與 mean。")
    code(definitions(arithmetic_examples) +
         "\n\nresults['arithmetic'] = arithmetic_examples()\n"
         "print(json.dumps(results['arithmetic'], ensure_ascii=False, indent=2))")

    md("## 4. 原平方和的梯度，以及為什麼要清 gradient\n\n"
       "Part1 p21：x=[[1,0],[-1,1]]，z=1²+0²+(-1)²+1²=3，梯度逐格是 2x。"
       "第二次只把 x[0,0] 改成 2，z 會變 6，那一格梯度變 4。"
       "\n\n再用同一個 x 重新建立 loss 並 backward 兩次，觀察 .grad 累積。"
       "清掉 gradient 後重算，就回到一次 backward 的數字。")
    code(definitions(square_gradient, gradient_accumulation) +
         "\n\nresults['gradient_original'] = square_gradient(x00=1)\n"
         "results['gradient_changed_x00'] = square_gradient(x00=2)\n"
         "results['gradient_accumulation'] = gradient_accumulation()\n"
         "for name in ['gradient_original', 'gradient_changed_x00', 'gradient_accumulation']:\n"
         "    print(name, json.dumps(results[name], ensure_ascii=False, indent=2))")

    md("## 5. Linear 的最後一軸與 385 個參數\n\n"
       "Part1 p26–34。Linear(32,64) 把最後一軸從 32 改為 64，其餘軸保留。"
       "課堂 MyModel 是 Linear(10,32) → Sigmoid → Linear(32,1)，"
       "參數數量=(10×32+32)+(32×1+1)=385。")
    code(definitions(MyModel, layers_and_losses) +
         "\n\nresults['layers_and_losses'] = layers_and_losses()\n"
         "print(json.dumps(results['layers_and_losses'], ensure_ascii=False, indent=2))")

    md("## 6. train、eval 與 no_grad 各改了什麼\n\n"
       "Part1 p39–41。eval() 改 module 的模式；no_grad() 控制這段前向是否建立梯度圖。"
       "這個 Linear/Sigmoid 網路沒有 Dropout、BatchNorm，train 與 eval 的輸出數值相同。"
       "印出 requires_grad，就能分別看到模式與梯度記錄的效果。")
    code(definitions(mode_and_grad_examples) +
         "\n\nresults['modes'] = mode_and_grad_examples()\n"
         "print(json.dumps(results['modes'], ensure_ascii=False, indent=2))")

    md("## 7. 尾批只有三筆，驗證 loss 怎麼平均\n\n"
       "Part1 p40 的寫法先累加 batch_mean × batch_size，再除總筆數。"
       "這裡前 16 筆的平方誤差都是 1，最後 3 筆都是 9：總和=16×1+3×9=43，"
       "逐筆平均=43/19。直接平均兩個 batch 的 1 與 9 會得到 5。"
       "\n\n只把 batch_size 改成 8，再看逐筆平均與未加權的 batch 平均。")
    code(definitions(weighted_validation_example) +
         "\n\nresults['weighted_validation_batch16'] = weighted_validation_example(16)\n"
         "results['weighted_validation_batch8'] = weighted_validation_example(8)\n"
         "for name in ['weighted_validation_batch16', 'weighted_validation_batch8']:\n"
         "    print(name, json.dumps(results[name], ensure_ascii=False, indent=2))")

    md("## 8. 完整 train／validation／test／save／load\n\n"
       "Part1 p23–24、p36–42。資料集每次回傳一筆，DataLoader 組成 mini-batch。"
       "下面保留原 batch_size=16、SGD learning_rate=.1。"
       "65 筆訓練資料會分成 16、16、16、16、1；19 筆驗證分成 16、3。"
       "\n\n每一步依序 zero_grad、forward、算 loss、backward、step。"
       "驗證變好就存 state_dict，訓練後建立同樣的 MyModel 載回。"
       "測試集回傳 x，最後依原順序收齊 11 個預測。"
       "\n\n第一個權重更新另列 before、gradient、after，可直接代入 w←w−lr×gradient。")
    code(definitions(RegressionDataset, make_regression_data, evaluate, predict,
                     train_validate_test) +
         "\n\ntrained_model, results['training'] = train_validate_test(\n"
         "    OUTPUT_DIR, batch_size=16, learning_rate=.1, epochs=80, seed=2021)\n"
         "summary = {k: v for k, v in results['training'].items() if k != 'history'}\n"
         "print(json.dumps(summary, ensure_ascii=False, indent=2))\n"
         "print('history first / last:', results['training']['history'][0], "
         "results['training']['history'][-1])")

    md("## 9. 三種 max：三張投影片用了不同輸入\n\n"
       "Part2 p7 的全域 max 用 [[1,2,3],[5,6,4]]，答案 6。"
       "p8 的 dim 例把第一列第三個值改為 7。"
       "p9 的逐元素比較又用回第三個值 3，另一個 tensor 是 [[2,4,6],[1,3,5]]。"
       "\n\n先看回傳型態，再看維度：dim=0 沿著列方向選，留下每一欄；"
       "keepdim=True 會保留長度 1 的被縮減軸。")
    code(definitions(three_max_examples) +
         "\n\nresults['three_max'] = three_max_examples()\n"
         "print(json.dumps(results['three_max'], ensure_ascii=False, indent=2))")

    md("## 10. 同一個 max，哪些參數要寫名稱\n\n"
       "Part2 p3–10、官方 Notebook cells4–13。保留原 4×5 隨機 x、y、z。"
       "out 位在 * 後面，要寫 out=p；True 放在第二個位置會落到 dim，"
       "正確的保留維度呼叫是 dim=0, keepdim=True。"
       "\n\n原 Notebook 先算 (1,5) 的 keepdim 結果，再把該 buffer 給 keepdim=False。"
       "這份跟做版預先配置 (5,) 的 values 與 long indices，與該次輸出一致。"
       "兩個指定錯誤以 try/except 印出實際 TypeError，後面的格子會繼續執行。")
    code(definitions(max_argument_calls) +
         "\n\nresults['max_calls'] = max_argument_calls()\n"
         "print(json.dumps(results['max_calls'], ensure_ascii=False, indent=2))")

    md("## 11. Shape 不合：先對齊軸，再做逐元素加法\n\n"
       "Part2 p12、官方 cells19–20。原例 (4,5)+(5,4) 會報 RuntimeError；"
       "把第二個 tensor transpose(0,1) 後，兩者都是 (4,5)。")
    code(definitions(mismatched_shape_example) +
         "\n\nresults['shape_error'] = mismatched_shape_example()\n"
         "print(json.dumps(results['shape_error'], ensure_ascii=False, indent=2))")

    md("## 12. CrossEntropyLoss 的類別索引要 long\n\n"
       "Part2 p15、官方 cells23–24。原碼用大寫 torch.Tensor([1,2,3,4,0])，dtype 是 float32。"
       "把它轉成 long 後，五筆資料各自選取正確類別的負 log probability，再平均，"
       "會與 CrossEntropyLoss 相同。輸入是 logits，直接交給 loss。")
    code(definitions(cross_entropy_dtype_example) +
         "\n\nresults['cross_entropy_dtype'] = cross_entropy_dtype_example()\n"
         "print(json.dumps(results['cross_entropy_dtype'], ensure_ascii=False, indent=2))")

    md("## 13. 官方字母 Dataset：26 筆變 52 筆，完整收集一輪\n\n"
       "官方 cells26–36。底層只存小寫 a–z；index 26–51 用 index%26 取同一個字母，再轉大寫。"
       "__len__ 同時變成 52。下面列出有序、shuffle 後的完整字串，"
       "再把 batch_size 從 1 改為 8：52 筆會分成六批 8 筆與最後 4 筆。")
    code(definitions(AlphabetDataset, collect_alphabet, alphabet_examples) +
         "\n\nresults['alphabet'] = alphabet_examples()\n"
         "print(json.dumps(results['alphabet'], ensure_ascii=False, indent=2))")

    md("## 14. 裝置一致，與影像張量的記憶體算式\n\n"
       "Part1 p19–20、Part2 p11、p13–14。CPU 範例把 model 與 x 放到同一個 device。"
       "原 GPU 錯誤的配置是 model 在 cuda:0、x 在 cpu；修正時兩者放到同一邊。"
       "\n\n影像輸入的 bytes=batch×3×244×244×4，MiB=bytes/1024²。"
       "PDF 使用 512 張；官方 Notebook 實碼為 2048，旁邊註解仍寫 512。"
       "下面直接計算 1、16、512、2048 張的輸入大小。模型參數、中間 activations 與梯度另佔記憶體。"
       "原 GPU 的 OOM 範例改為逐張取 d，再 unsqueeze(0) 補回 batch 軸。")
    fence = chr(96) * 3
    md("### GPU 原碼對照\n\n"
       "Part2 p11 的裝置錯誤與修正：\n\n" + fence + "python\n"
       "model = torch.nn.Linear(5, 1).to('cuda:0')\n"
       "x = torch.Tensor([1, 2, 3, 4, 5]).to('cpu')\n"
       "y = model(x)  # 原例：model 與 x 在不同裝置\n\n"
       "x = x.to('cuda:0')\n"
       "y = model(x)\n" + fence + "\n\n"
       "Part2 p13 的整批影像呼叫；官方 Notebook cell21 的實際 batch 是 2048：\n\n"
       + fence + "python\n"
       "import torchvision.models as models\n"
       "resnet18 = models.resnet18().to('cuda:0')\n"
       "data = torch.randn(512, 3, 244, 244)\n"
       "out = resnet18(data.to('cuda:0'))\n" + fence + "\n\n"
       "p14 與官方 cell22 改為逐張輸入，unsqueeze(0) 補回 batch 軸：\n\n"
       + fence + "python\n"
       "for d in data:\n"
       "    out = resnet18(d.to('cuda:0').unsqueeze(0))\n" + fence)
    code(definitions(device_example, image_memory_arithmetic) +
         "\n\nresults['device'] = device_example()\n"
         "results['image_memory'] = image_memory_arithmetic()\n"
         "print(json.dumps(results['device'], ensure_ascii=False, indent=2))\n"
         "print(json.dumps(results['image_memory'], ensure_ascii=False, indent=2))")

    md("## 15. 保存結果與來源對照\n\n"
       "results.json 保留每個算例、完整 80 個 epoch 的紀錄、所有 52 個字母與錯誤類型。"
       "model.pt 是 validation 最好時保存的權重。"
       "source_map 列出每段程式對應的投影片頁碼、官方 Notebook 格號與原片閱讀區段。")
    code(definitions(source_map) +
         "\n\nresults['source_map'] = source_map()\n"
         "result_path = OUTPUT_DIR / 'results.json'\n"
         "result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\\n', encoding='utf-8')\n"
         "print('Saved:', result_path)\n"
         "print('Parameters:', results['training']['parameter_count'])\n"
         "print('Validation:', results['training']['initial_validation_mse'], '->', "
         "results['training']['best_validation_mse'])")
    md("### 改一個參數再看一次\n\n"
       "1. 把 square_gradient 的 x00 改成 3：z 應為 11，左上梯度應為 6。\n"
       "2. 把 cat_example 的 y_value 改成 -1：形狀仍是 (2,6,3)，中間三列變 -1。\n"
       "3. 把 weighted_validation_example 的 batch_size 改成 19：只剩一批，兩種平均都為 43/19。\n"
       "4. 把 train_validate_test 的 epochs 改成 20：看 validation 歷程與選到的 best_epoch。\n"
       "5. 把 AlphabetDataset 的 include_uppercase 改成 False：長度與收集筆數都回到 26。\n")
    return cells


def main():
    root = Path(__file__).resolve().parents[1]
    cells = build_notebook_cells()
    namespace = {"__name__": "__notebook__"}
    count = 0
    for index, cell in enumerate(cells):
        cell["id"] = f"pytorch-2021-{index:02d}"
        if cell["cell_type"] != "code":
            continue
        count += 1
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(cell["source"], f"pytorch_tutorial_2021_cell_{count}", "exec"), namespace)
        cell["execution_count"] = count
        text = output.getvalue()
        cell["outputs"] = ([{"output_type": "stream", "name": "stdout", "text": text}]
                           if text else [])
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": platform.python_version()}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    notebook_path = root / "notebooks/pytorch-tutorial-2021.ipynb"
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    results = namespace["results"]
    results["notebook_execution"] = {"path": "notebooks/pytorch-tutorial-2021.ipynb",
                                     "cells": len(cells), "executed_code_cells": count,
                                     "execution_counts": list(range(1, count + 1)),
                                     "errors": []}
    (root / "experiments/output/pytorch-tutorial-2021/results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "notebook": results["notebook_execution"],
        "gradient": results["gradient_original"],
        "three_max": results["three_max"],
        "weighted_validation": results["weighted_validation_batch16"],
        "training": {k: v for k, v in results["training"].items() if k != "history"},
        "error_types": {
            "max": results["max_calls"]["errors"],
            "shape": results["shape_error"]["error"],
            "dtype": results["cross_entropy_dtype"]["error"],
        },
        "alphabet": results["alphabet"],
        "image_memory": results["image_memory"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
