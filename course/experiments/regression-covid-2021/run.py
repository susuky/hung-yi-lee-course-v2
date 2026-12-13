# Adapted from Heng-Jui Chang @ NTUEE, ML2021 HW01.ipynb.
from pathlib import Path
import csv, io, json, copy, math, time, urllib.request, platform
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
DATA = ROOT / "datasets/regression-covid-2021"
OUT = ROOT / "experiments/regression-covid-2021"
FIG = ROOT / "assets/experiments/regression-covid-2021"
for p in (DATA, OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
SEED = 42069
HIDDEN = 64  # Change this one value to try another hidden width.
DEVICE = torch.device("cpu")
print("PyTorch", torch.__version__, "| NumPy", np.__version__, "| device", DEVICE)


provenance = []
for name in ("covid.train.csv", "covid.test.csv"):
    url = "https://raw.githubusercontent.com/Offliners/NTUML-2021Spring/main/HW1/data/" + name
    path = DATA / name
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    provenance.append({"file": name, "url": url, "source_type": "public coursework mirror"})

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], np.asarray(rows[1:], dtype=np.float32)

header, train_table = read_csv(DATA / "covid.train.csv")
test_header, test_table = read_csv(DATA / "covid.test.csv")
raw_x = torch.from_numpy(train_table[:, 1:-1].copy())
raw_y = torch.from_numpy(train_table[:, -1].copy())
raw_test = torch.from_numpy(test_table[:, 1:].copy())
row = torch.arange(len(raw_x))
train_mask, dev_mask = row % 10 != 0, row % 10 == 0
print("CSV shapes:", train_table.shape, test_table.shape)
print("x / y / test:", tuple(raw_x.shape), tuple(raw_y.shape), tuple(raw_test.shape))
print("train / dev:", int(train_mask.sum()), int(dev_mask.sum()))
print("first row: state =", header[1 + int(raw_x[0, :40].argmax())])
print("day1 / day2 / target:", raw_x[0, 57].item(), raw_x[0, 75].item(), raw_y[0].item())
print("zero-standard-deviation continuous train columns:",
      int((raw_x[train_mask, 40:].std(0, correction=1) == 0).sum()))


train_demo = torch.tensor([2., 4., 6.])
dev_demo = torch.tensor([6., 8., 10.])
mu, sd = train_demo.mean(), train_demo.std(correction=1)
print("train z:", ((train_demo-mu)/sd).tolist())
print("dev, own statistics:", ((dev_demo-dev_demo.mean())/dev_demo.std(correction=1)).tolist())
print("dev, training statistics:", ((dev_demo-mu)/sd).tolist())

x = torch.tensor([[1., 0.], [-1., 1.]], requires_grad=True)
z = x.square().sum()
z.backward()
print("sum of squares:", z.item(), "| gradient:", x.grad.tolist())
pred, target = torch.tensor([[1.], [3.]]), torch.tensor([1., 3.])
print("wrong broadcast shape:", tuple((pred-target).shape),
      "| MSE", (pred-target).square().mean().item())
print("aligned MSE:", (pred.squeeze(1)-target).square().mean().item())
print("batch MSEs 2 (n=2), 8 (n=1): weighted", (2*2+8*1)/3, "| unweighted", (2+8)/2)

w = torch.tensor(1., requires_grad=True)
b = torch.tensor(0., requires_grad=True)
loss = (w * 2 + b - 5).square()
loss.backward()
print("one sample: loss", loss.item(), "| dw", w.grad.item(), "| db", b.grad.item())
with torch.no_grad():
    w -= 0.1 * w.grad
    b -= 0.1 * b.grad
print("after one step: w", w.item(), "| b", b.item(), "| prediction", (w*2+b).item())


class Regressor(nn.Module):
    def __init__(self, input_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, x):
        return self.net(x).squeeze(1)

def prepare(features, normalization):
    x_train = raw_x[train_mask][:, features].clone()
    x_dev = raw_x[dev_mask][:, features].clone()
    x_test = raw_test[:, features].clone()
    mu = x_train[:, 40:].mean(0, keepdim=True)
    sd = x_train[:, 40:].std(0, correction=1, keepdim=True)
    for x in (x_train, x_dev, x_test):
        if normalization == "separate":
            local_mu = x[:, 40:].mean(0, keepdim=True)
            local_sd = x[:, 40:].std(0, correction=1, keepdim=True)
            x[:, 40:] = (x[:, 40:] - local_mu) / local_sd
        else:
            x[:, 40:] = (x[:, 40:] - mu) / sd
    return x_train, x_dev, x_test, mu, sd

def evaluate(model, loader):
    model.eval()
    squared_error_sum, count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(DEVICE))
            batch_mse = nn.functional.mse_loss(pred, y.to(DEVICE))
            squared_error_sum += batch_mse.item() * len(x)
            count += len(x)
    return squared_error_sum / count

def train_one(name, features, normalization):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    x_train, x_dev, x_test, mu, sd = prepare(features, normalization)
    train_loader = DataLoader(TensorDataset(x_train, raw_y[train_mask]),
                              batch_size=270, shuffle=True, num_workers=0)
    dev_loader = DataLoader(TensorDataset(x_dev, raw_y[dev_mask]),
                            batch_size=270, shuffle=False, num_workers=0)
    model = Regressor(len(features), hidden=HIDDEN).to(DEVICE)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    best_mse, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, 3001):
        model.train()
        total_train = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            pred = model(x)
            loss = nn.functional.mse_loss(pred, y)
            loss.backward()
            optimizer.step()
            total_train += loss.item() * len(x)
        dev_mse = evaluate(model, dev_loader)
        history.append({"epoch": epoch, "train_mse": total_train/len(x_train), "dev_mse": dev_mse})
        if dev_mse < best_mse:
            best_mse, best_epoch, stale = dev_mse, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale > 200:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        dev_pred = model(x_dev.to(DEVICE)).cpu()
        test_pred = model(x_test.to(DEVICE)).cpu()
    result = {
        "name": name, "input_dim": len(features),
        "parameters": sum(p.numel() for p in model.parameters()),
        "normalization": normalization, "best_epoch": best_epoch,
        "stopped_epoch": epoch, "dev_mse": best_mse,
        "dev_rmse": math.sqrt(best_mse), "elapsed_seconds": time.perf_counter()-started,
        "dev_examples": [{"row_id": int(train_table[dev_mask.numpy()][i,0]),
                          "target": raw_y[dev_mask][i].item(),
                          "prediction": dev_pred[i].item()} for i in range(5)],
        "feature_indices": features,
        "continuous_mean": mu.squeeze(0).tolist(), "continuous_std": sd.squeeze(0).tolist()
    }
    torch.save({"state_dict": best_state, "features": features, "mean": mu,
                "std": sd, "normalization": normalization, "input_dim": len(features),
                "hidden": HIDDEN},
               OUT / (name + ".pt"))
    with (OUT / (name + "-pred.csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "tested_positive"])
        writer.writerows(zip(test_table[:, 0].astype(int).tolist(), test_pred.tolist()))
    (OUT / (name + "-history.json")).write_text(json.dumps(history), encoding="utf-8")
    print(name, "parameters", result["parameters"], "best epoch", best_epoch,
          "stopped", epoch, "dev MSE", round(best_mse, 6),
          "dev RMSE", round(result["dev_rmse"], 6))
    return result, history, dev_pred

runs, histories, dev_predictions = [], {}, {}
for name, features, normalization in [
    ("A-93-separate", list(range(93)), "separate"),
    ("B-93-train-statistics", list(range(93)), "train"),
    ("C-42-train-statistics", list(range(40)) + [57, 75], "train")
]:
    result, history, predictions = train_one(name, features, normalization)
    runs.append(result)
    histories[name] = history
    dev_predictions[name] = predictions


baselines = []
for name, p in [
    ("training mean", torch.full_like(raw_y[dev_mask], raw_y[train_mask].mean())),
    ("day 2 persistence", raw_x[dev_mask, 75]),
    ("linear extrapolation", 2*raw_x[dev_mask, 75] - raw_x[dev_mask, 57])
]:
    mse = (p-raw_y[dev_mask]).square().mean().item()
    baselines.append({"name": name, "dev_mse": mse, "dev_rmse": math.sqrt(mse)})
    print(name, "MSE", round(mse,6), "RMSE", round(math.sqrt(mse),6))

summary = {
    "date": "2026-11-14", "seed": SEED, "device": str(DEVICE),
    "torch": torch.__version__, "numpy": np.__version__,
    "data": provenance, "split": "row index % 10 == 0 -> dev; all other rows -> train",
    "n_train": int(train_mask.sum()), "n_dev": int(dev_mask.sum()), "n_test": len(raw_test),
    "metric": "local dev MSE / RMSE; no Kaggle submission was performed",
    "settings": {"hidden":HIDDEN,"activation":"ReLU","optimizer":"SGD",
                 "lr":0.001,"momentum":0.9,"batch_size":270,"max_epochs":3000,
                 "stop_condition":"more than 200 consecutive non-improving epochs"},
    "runs": runs, "baselines": baselines,
    "first_train_row": {"id":int(train_table[0,0]),"state":"AL",
                       "day1_positive":float(train_table[0,58]),
                       "day2_positive":float(train_table[0,76]),
                       "target_day3_positive":float(train_table[0,94])}
}
(OUT / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6), constrained_layout=True)
for ax, run in zip(axes, runs):
    h = histories[run["name"]]
    ax.plot([v["epoch"] for v in h], [v["train_mse"] for v in h], label="train (updates within epoch)", lw=1)
    ax.plot([v["epoch"] for v in h], [v["dev_mse"] for v in h], label="dev (end of epoch)", lw=1.3)
    ax.axvline(run["best_epoch"], color="gray", ls="--", lw=0.8)
    ax.set(title=run["name"], xlabel="Epoch", ylabel="MSE", yscale="log")
    ax.grid(alpha=.2)
axes[0].legend(fontsize=7)
fig.savefig(FIG / "learning-curves.png", dpi=150)
plt.close(fig)
fig, ax = plt.subplots(figsize=(5, 4.5), constrained_layout=True)
y = raw_y[dev_mask].numpy()
p = dev_predictions["C-42-train-statistics"].numpy()
ax.scatter(y,p,s=12,alpha=.65)
lo, hi = min(float(y.min()),float(p.min())), max(float(y.max()),float(p.max()))
ax.plot([lo,hi],[lo,hi],color="gray",ls="--")
ax.set(xlabel="Actual day 3 tested_positive (%)", ylabel="Predicted (%)",
       title="C: 42 features, training statistics")
ax.grid(alpha=.2)
fig.savefig(FIG / "dev-scatter.png", dpi=150)
plt.close(fig)
print("Saved results.json, three checkpoints, prediction CSVs, histories, and two figures.")
print("C first five dev rows:", runs[2]["dev_examples"])


checkpoint = torch.load(OUT / "C-42-train-statistics.pt", map_location=DEVICE, weights_only=True)
restored = Regressor(checkpoint["input_dim"], hidden=checkpoint["hidden"]).to(DEVICE)
restored.load_state_dict(checkpoint["state_dict"])
sample = raw_test[:3, checkpoint["features"]].clone()
sample[:, 40:] = (sample[:, 40:] - checkpoint["mean"]) / checkpoint["std"]
restored.eval()
with torch.no_grad():
    restored_predictions = restored(sample.to(DEVICE)).cpu().tolist()
print("First 3 test ids:", test_table[:3,0].astype(int).tolist())
print("First 3 predictions:", restored_predictions)
print("CSV:", str(OUT / "C-42-train-statistics-pred.csv"))
