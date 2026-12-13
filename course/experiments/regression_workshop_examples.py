"""ML2022 HW1: inspect real CSVs, run two small regressors, and verify the pipeline."""
from pathlib import Path
import copy
import csv
import hashlib
import json
import math
import warnings

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
SEED = 5201314
DATA = Path("sources/data/ml2022-hw01")
OUT = Path("experiments/output/regression-workshop")
FIG = Path("assets/diagrams/regression-workshop")
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        values = np.asarray(list(reader), dtype=np.float64)
    return header, values

header, train = read_csv(DATA/"covid.train.csv")
test_header, test = read_csv(DATA/"covid.test.csv")
assert train.shape == (2699, 118) and test.shape == (1078, 117)
assert header[:-1] == test_header and header[-1] == "tested_positive"
assert np.isfinite(train).all() and np.isfinite(test).all()
assert np.isin(train[:, 1:38], [0, 1]).all()
assert np.all(train[:, 1:38].sum(1) == 1)
assert np.all(test[:, 1:38].sum(1) == 1)

n_valid = int(0.2 * len(train))
train_subset, valid_subset = random_split(
    np.arange(len(train)), [len(train)-n_valid, n_valid],
    generator=torch.Generator().manual_seed(SEED)
)
tr = np.asarray(train_subset.indices)
va = np.asarray(valid_subset.indices)
np.savez(OUT/"split-indices.npz", train=tr, validation=va)
target = train[:, -1]
history_columns = [53, 69, 85, 101]
all_feature_columns = list(range(1, 117))
state_names = header[1:38]
daily_names = header[38:54]
feature_names = state_names + [
    f"day{day}_{name}" for day in range(1, 6)
    for name in daily_names[:16 if day < 5 else 15]
]
assert len(feature_names) == 116
assert [i for i, name in enumerate(header) if name == "tested_positive"] == history_columns + [117]

# A fixed predictor exposes the effect of averaging unequal batch means.
persistence_pred = train[va, 101]
persistence_error = (persistence_pred - target[va])**2
def aggregate(errors, order):
    groups = [errors[order[start:start+256]] for start in range(0, len(order), 256)]
    return {
        "batch_sizes": [len(group) for group in groups],
        "batch_means": [float(group.mean()) for group in groups],
        "mean_of_batch_means": float(np.mean([group.mean() for group in groups])),
        "sample_mean": float(sum(group.sum() for group in groups) / sum(len(group) for group in groups))
    }
orders = {
    "largest_errors_in_tail": np.argsort(persistence_error),
    "smallest_errors_in_tail": np.argsort(persistence_error)[::-1],
    "seed_0_shuffle": np.random.default_rng(0).permutation(len(va)),
    "seed_1_shuffle": np.random.default_rng(1).permutation(len(va))
}
aggregation = {name: aggregate(persistence_error, order) for name, order in orders.items()}
correct_mse = float(persistence_error.mean())
assert all(abs(row["sample_mean"]-correct_mse) < 1e-12 for row in aggregation.values())

# Shape and derivative examples with independently readable numbers.
pred_column = torch.tensor([[1.0], [3.0]], dtype=torch.float64)
truth = torch.tensor([1.0, 3.0], dtype=torch.float64)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    broadcast_mse = float(nn.MSELoss()(pred_column, truth))
proper_mse = float(nn.MSELoss()(pred_column.squeeze(1), truth))
assert broadcast_mse == 2 and proper_mse == 0
assert tuple(torch.ones(1, 1).squeeze(1).shape) == (1,)

w = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
toy_x = torch.tensor([1.0, 2.0], dtype=torch.float64)
toy_y = torch.tensor([2.0, 4.0], dtype=torch.float64)
toy_loss = ((w*toy_x+b-toy_y)**2).mean()
toy_loss.backward()
toy_grad = [w.grad.item(), b.grad.item()]
with torch.no_grad():
    w -= 0.1*w.grad
    b -= 0.1*b.grad
    toy_after = float(((w*toy_x+b-toy_y)**2).mean())
assert abs(toy_loss.item()-5.625) < 1e-12
assert toy_grad == [-7.5, -4.5] and abs(toy_after-0.59625) < 1e-12

decay_weight = nn.Parameter(torch.tensor([2.0, -1.0], dtype=torch.float64))
decay_weight.grad = torch.tensor([0.4, -0.2], dtype=torch.float64)
decay_opt = torch.optim.SGD([decay_weight], lr=0.01, momentum=0.9, weight_decay=0.1)
decay_opt.step()
assert torch.allclose(decay_weight, torch.tensor([1.994, -0.997], dtype=torch.float64))
penalty_weight = torch.tensor([2.0, -1.0], dtype=torch.float64, requires_grad=True)
penalty = 0.1/2 * penalty_weight.square().sum()
penalty.backward()
assert torch.allclose(penalty_weight.grad, torch.tensor([0.2, -0.1], dtype=torch.float64))

class Regressor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dim, 16), nn.ReLU(),
                                    nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))
    def forward(self, x):
        return self.layers(x).squeeze(1)

def scale_from_training(columns):
    raw = train[:, columns]
    mean = raw[tr].mean(0)
    std = raw[tr].std(0)
    for i, column in enumerate(columns):
        if 1 <= column <= 37:
            mean[i], std[i] = 0.0, 1.0
    std[std == 0] = 1.0
    x = torch.tensor((raw-mean)/std, dtype=torch.float32)
    xt = torch.tensor((test[:, columns]-mean)/std, dtype=torch.float32)
    return x, xt, mean, std

def predictions(model, values):
    model.eval()
    with torch.no_grad():
        return model(values).cpu().numpy().astype(np.float64)

def fit(name, columns, epochs=120):
    torch.manual_seed(SEED)
    x, xt, mean, std = scale_from_training(columns)
    y = torch.tensor(target, dtype=torch.float32)
    model = Regressor(len(columns))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    loader = DataLoader(TensorDataset(x[tr], y[tr]), batch_size=256,
                        shuffle=True, generator=torch.Generator().manual_seed(SEED+1))
    best_loss = math.inf
    history = []
    best_path = OUT/(name+"-best.pt")
    for epoch in range(1, epochs+1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = (prediction-yb).square().mean()
            loss.backward()
            optimizer.step()
        train_pred = predictions(model, x[tr])
        valid_pred = predictions(model, x[va])
        train_mse = float(np.mean((train_pred-target[tr])**2))
        valid_mse = float(np.mean((valid_pred-target[va])**2))
        assert math.isfinite(train_mse) and math.isfinite(valid_mse)
        row = {"epoch":epoch, "train_mse":train_mse, "valid_mse":valid_mse}
        history.append(row)
        if valid_mse < best_loss:
            best_loss = valid_mse
            best_epoch = epoch
            best_prediction = valid_pred.copy()
            torch.save({
                "model": copy.deepcopy(model.state_dict()),
                "feature_indices": columns,
                "mean": torch.tensor(mean),
                "std": torch.tensor(std),
                "epoch": epoch,
                "validation_mse": valid_mse
            }, best_path)
    saved = torch.load(best_path, map_location="cpu", weights_only=True)
    reloaded = Regressor(len(columns))
    reloaded.load_state_dict(saved["model"])
    reloaded_pred = predictions(reloaded, x[va])
    assert np.array_equal(reloaded_pred, best_prediction)
    rebuilt_test = torch.tensor((test[:, saved["feature_indices"]]-saved["mean"].numpy())/saved["std"].numpy(), dtype=torch.float32)
    assert torch.equal(rebuilt_test, xt)
    test_pred = predictions(reloaded, rebuilt_test)
    assert np.isfinite(test_pred).all() and len(test_pred) == len(test)
    report = {
        "feature_indices": columns,
        "features": len(columns),
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs": epochs,
        "updates": epochs*len(loader),
        "optimizer": "SGD lr=.001 momentum=.9; weight_decay=0",
        "scaling": "Training split mean and population std for continuous features; state one-hot unchanged.",
        "mean": mean.tolist(), "std": std.tolist(),
        "best_epoch": best_epoch, "best_validation_mse": best_loss,
        "final_epoch": history[-1],
        "checkpoint": best_path.as_posix(), "checkpoint_sha256": digest(best_path),
        "reload_prediction_max_error": float(np.max(np.abs(reloaded_pred-best_prediction))),
        "history": history,
        "first_ten_test_predictions": test_pred[:10].tolist()
    }
    print(json.dumps({"model": name, "best_epoch":best_epoch, "best_validation_mse":best_loss, "updates":report["updates"]}),flush=True)
    return report, reloaded, x, rebuilt_test, test_pred

runs = {}
models = {}
for name, columns in [("four-history-rates", history_columns), ("all-116-features", all_feature_columns)]:
    report, model, x, xt, pred = fit(name, columns)
    runs[name] = report
    models[name] = (model, xt, pred)
chosen = min(runs, key=lambda name: runs[name]["best_validation_mse"])
model, xt, test_pred = models[chosen]
ids = test[:, 0].astype(np.int64)
assert len(np.unique(ids)) == len(ids)
csv_path = OUT/"pred.csv"
with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["id", "tested_positive"])
    writer.writerows(zip(ids.tolist(), test_pred.tolist()))
with csv_path.open(encoding="utf-8", newline="") as file:
    loaded = list(csv.reader(file))
assert loaded[0] == ["id", "tested_positive"]
assert np.array_equal(np.asarray([row[0] for row in loaded[1:]], dtype=np.int64), ids)
assert np.allclose(np.asarray([row[1] for row in loaded[1:]], dtype=float), test_pred, atol=0, rtol=0)
permutation = np.random.default_rng(SEED).permutation(len(test))
reordered = predictions(model, xt[permutation])
restored = np.empty_like(reordered);restored[permutation] = reordered
assert np.max(np.abs(restored-test_pred)) < 1e-5

trace = json.loads(Path("sources/code/ml2022-hw01-epoch-trace.json").read_text(encoding="utf-8"))["rows"]
assert len(trace) == 1883 and [r["epoch"] for r in trace] == list(range(1, 1884))
saved_epochs = [row["epoch"] for row in trace if row["saved"]]
assert saved_epochs[-1] == 1483 and trace[-1]["halt"] and 1883-1483 == 400
assert trace[1482]["valid_loss"] == min(row["valid_loss"] for row in trace)

plt.rcParams.update({"font.size":11, "figure.dpi":130})
fig, ax = plt.subplots(figsize=(9, 4.6))
for label in ["train_loss", "valid_loss"]:
    ax.plot([r["epoch"] for r in trace], [r[label] for r in trace], lw=.8, alpha=.75, label=label.replace("_", " "))
ax.axvline(1483, color="#b54a32", ls="--", label="saved minimum: epoch 1483")
ax.axvspan(1483, 1883, color="#f3c37a", alpha=.18, label="400 epochs until stopping")
ax.set(xlabel="Epoch", ylabel="Mean of batch MSEs", yscale="log", title="Stored output from the official notebook")
ax.legend(fontsize=9);fig.tight_layout();fig.savefig(FIG/"official-notebook-history.png");plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
for name, run in runs.items():
    ax.plot([r["epoch"] for r in run["history"]], [r["valid_mse"] for r in run["history"]], label=name)
ax.axhline(correct_mse, color="#b54a32", ls="--", label="copy day 4 rate")
ax.set(xlabel="Epoch", ylabel="Validation MSE per row", yscale="log", title="Two small regressors on one fixed validation split")
ax.legend(fontsize=9);fig.tight_layout();fig.savefig(FIG/"small-regressors.png");plt.close(fig)

names=list(aggregation)
fig, ax = plt.subplots(figsize=(10, 4.5))
positions=np.arange(len(names))
ax.bar(positions-.18,[aggregation[n]["mean_of_batch_means"] for n in names],.36,label="Mean of 3 batch means",color="#d19034")
ax.bar(positions+.18,[aggregation[n]["sample_mean"] for n in names],.36,label="Sum of squared errors / 539",color="#247e86")
ax.set_xticks(positions,["Largest errors\nin 27-row tail","Smallest errors\nin 27-row tail","Shuffle seed 0","Shuffle seed 1"])
ax.set(ylabel="MSE",title="Same predictions, different row order")
ax.legend(fontsize=9);fig.tight_layout();fig.savefig(FIG/"validation-batch-weighting.png");plt.close(fig)

results = {
    "seed":SEED,"torch_version":torch.__version__,"helper_sha256":digest(__file__),
    "source_hashes":{str(DATA/"covid.train.csv"):digest(DATA/"covid.train.csv"),str(DATA/"covid.test.csv"):digest(DATA/"covid.test.csv"),"sources/code/ml2022-hw01.ipynb":digest("sources/code/ml2022-hw01.ipynb")},
    "data":{"train_shape":list(train.shape),"test_shape":list(test.shape),"train_rows":len(tr),"validation_rows":len(va),"training_batch_sizes":[256]*8+[112],"validation_batch_sizes":[256,256,27],"state_columns":state_names,"daily_feature_names":daily_names,"clean_feature_names":feature_names,"raw_positive_indices":[53,69,85,101,117],"train_id_missing":sorted(set(range(int(train[:,0].max())+1))-set(train[:,0].astype(int).tolist())),"first_three_rows":[{"id":int(row[0]),"state":state_names[int(np.argmax(row[1:38]))],"five_daily_positive_rates":row[[53,69,85,101,117]].tolist()}for row in train[:3]],"split_file":str(OUT/"split-indices.npz"),"split_sha256":digest(OUT/"split-indices.npz")},
    "shape":{"wrong_broadcast_MSE":broadcast_mse,"aligned_MSE":proper_mse,"batch_one_shape":[1],"warning":str(caught[0].message) if caught else None},
    "one_update":{"loss_before":toy_loss.item(),"grad_w_b":toy_grad,"updated_w_b":[w.item(),b.item()],"loss_after":toy_after},
    "weight_decay":{"lambda":0.1,"penalty":penalty.item(),"penalty_gradient":penalty_weight.grad.tolist(),"SGD_parameters_after":decay_weight.detach().tolist()},
    "validation_aggregation":{"predictor":"copy day4 tested_positive","correct_sample_MSE":correct_mse,"tail_to_full_row_weight_ratio":256/27,"orders":aggregation},
    "models":runs,"selected_model":chosen,
    "csv":{"path":csv_path.as_posix(),"sha256":digest(csv_path),"rows":len(test_pred),"id_order_preserved":True,"reload_exact":True,"reordered_inference_restoration_max_error":float(np.max(np.abs(restored-test_pred)))},
    "official_saved_output":{"epoch_count":len(trace),"saved_epochs":saved_epochs,"best_epoch":1483,"best_printed_validation_batch_mean":1.6272,"stopped_epoch":1883,"patience":400},
    "figures":[{"path":p.as_posix(),"sha256":digest(p)}for p in sorted(FIG.glob("*.png"))]
}
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"output":str(OUT/"results.json"),"selected_model":chosen,"persistence_validation_mse":correct_mse,"batch_aggregation":aggregation,"best_runs":{name:{"best_epoch":r["best_epoch"],"validation_mse":r["best_validation_mse"]}for name,r in runs.items()},"figures":results["figures"],"csv":results["csv"]},ensure_ascii=False,indent=2),flush=True)
