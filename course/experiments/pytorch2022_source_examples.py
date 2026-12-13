"""ML2022 PyTorch: comma, CSV dimensions, and zero_grad placement.
Run from the course project root with the installed torch environment.
"""
from pathlib import Path
import csv
import json
import platform
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/pytorch2022-source-examples"
OUT.mkdir(parents=True, exist_ok=True)

class TinyNetwork(nn.Module):
    def __init__(self, comma=False):
        super().__init__()
        self.layer1 = nn.Linear(10, 32, dtype=torch.float64)
        if comma:
            self.layer2 = nn.Sigmoid(),
        else:
            self.layer2 = nn.Sigmoid()
        self.layer3 = nn.Linear(32, 1, dtype=torch.float64)
        with torch.no_grad():
            self.layer1.weight.fill_(0.1)
            self.layer1.bias.zero_()
            self.layer3.weight.fill_(1/32)
            self.layer3.bias.zero_()

    def forward(self, x):
        return self.layer3(self.layer2(self.layer1(x)))

def comma_example():
    x = torch.stack([torch.zeros(10), torch.ones(10)]).double()
    bad, fixed = TinyNetwork(True), TinyNetwork(False)
    try:
        bad(x)
        failure = None
    except TypeError as e:
        failure = str(e)
    sequential = nn.Sequential(fixed.layer1, fixed.layer2, fixed.layer3)
    return {
        "input": x.tolist(), "error": failure,
        "bad_layer_type": type(bad.layer2).__name__,
        "fixed_layer_type": type(fixed.layer2).__name__,
        "bad_children": [k for k, _ in bad.named_children()],
        "fixed_children": [k for k, _ in fixed.named_children()],
        "bad_parameter_count": sum(p.numel() for p in bad.parameters()),
        "fixed_parameter_count": sum(p.numel() for p in fixed.parameters()),
        "bad_state_keys": list(bad.state_dict()),
        "fixed_state_keys": list(fixed.state_dict()),
        "fixed_output": fixed(x).detach().flatten().tolist(),
        "sequential_output": sequential(x).detach().flatten().tolist()
    }

class SurveyDataset(Dataset):
    def __init__(self, x, y=None):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = None if y is None else torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index] if self.y is None else (self.x[index], self.y[index])

def survey_model(input_dim, hidden):
    h1, h2 = hidden
    return nn.Sequential(nn.Linear(input_dim, h1), nn.ReLU(),
                         nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], [[float(v) for v in r] for r in rows[1:]]

def survey_example():
    directory = ROOT / "sources/data/ml2022-hw01"
    header, rows = read_csv(directory / "covid.train.csv")
    test_header, test_rows = read_csv(directory / "covid.test.csv")
    x, y = [r[:-1] for r in rows], [r[-1] for r in rows]
    dataset = SurveyDataset(x, y)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    batches = list(loader)
    shape_cases = []
    for xb, yb in [batches[0], batches[-1], (dataset.x[:1], dataset.y[:1])]:
        model = survey_model(117, (64, 32))
        raw = model(xb)
        shape_cases.append({"x": list(xb.shape), "target": list(yb.shape),
                            "raw_output": list(raw.shape),
                            "squeeze1": list(raw.squeeze(1).shape),
                            "squeeze_all": list(raw.squeeze().shape)})
    counts = {}
    for input_dim in [117, 116]:
        for hidden in [(64, 32), (16, 8)]:
            model = survey_model(input_dim, hidden)
            counts[f"{input_dim}-{hidden[0]}-{hidden[1]}-1"] = sum(p.numel() for p in model.parameters())
    return {
        "train_rows": len(rows), "train_columns": len(header),
        "test_rows": len(test_rows), "test_columns": len(test_header),
        "header": header, "first_input_column": header[0],
        "has_date": "date" in header, "last_column": header[-1],
        "first_target": y[0], "last_batch_targets": batches[-1][1].tolist(),
        "batch_size": 32, "batch_count": len(batches),
        "full_batches": sum(len(yb) == 32 for _, yb in batches),
        "last_batch_size": len(batches[-1][1]),
        "parameter_counts": counts, "shape_cases": shape_cases,
        "test_item_shape": list(SurveyDataset(test_rows)[0].shape)
    }

def gradient_placement(clear_before=True, initial_grad=None):
    w = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    optimizer = torch.optim.SGD([w], lr=0.1)
    if initial_grad is not None:
        w.grad = torch.tensor(float(initial_grad), dtype=torch.float64)
    trace = []
    for x, target in [(1., 2.), (2., 4.)]:
        entering = None if w.grad is None else w.grad.item()
        if clear_before:
            optimizer.zero_grad(set_to_none=True)
        before = w.item()
        new_gradient = 2 * (before*x - target) * x
        loss = (w*x - target).square()
        loss.backward()
        accumulated = w.grad.item()
        optimizer.step()
        if not clear_before:
            optimizer.zero_grad(set_to_none=True)
        trace.append({
            "x": x, "target": target, "w_before": before,
            "entering_grad": entering, "new_gradient": new_gradient,
            "gradient_used": accumulated, "loss": loss.item(), "w_after": w.item(),
            "grad_after_iteration": None if w.grad is None else w.grad.item()
        })
    return trace

def gradient_examples():
    return {
        "fresh_clear_before": gradient_placement(True),
        "fresh_clear_after": gradient_placement(False),
        "stale3_clear_before": gradient_placement(True, 3),
        "stale3_clear_after": gradient_placement(False, 3)
    }

def tensor_example():
    x = torch.tensor([[1., 0.], [-1., 1.]], requires_grad=True)
    z = x.square().sum()
    z.backward()
    return {"input": x.detach().tolist(), "squared_sum": z.item(),
            "gradient": x.grad.tolist(),
            "integer_literal_dtype": str(torch.tensor([[1,-1],[-1,1]]).dtype),
            "shape_property": list(x.shape),
            "squeeze1_batch_one": list(torch.zeros(1,1).squeeze(1).shape),
            "squeeze_all_batch_one": list(torch.zeros(1,1).squeeze().shape)}

def main():
    torch.manual_seed(2022)
    result = {"python": platform.python_version(), "pytorch": torch.__version__,
              "comma": comma_example(), "survey": survey_example(),
              "gradient_placement": gradient_examples(), "tensor": tensor_example()}
    (OUT/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
