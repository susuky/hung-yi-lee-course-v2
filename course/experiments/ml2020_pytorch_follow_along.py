# %% 準備環境與輸出位置
from pathlib import Path
import json, math, csv, copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from torch.nn.utils.rnn import pad_sequence
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if not (ROOT / "experiments/data/ml2020-pytorch-digit.json").exists():
    ROOT = ROOT.parent
FIG = ROOT / "assets/figures/pytorch2020"
OUT = ROOT / "experiments/outputs/pytorch2020"
FIG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(446)
np.random.seed(446)
results = {"torch_version": torch.__version__, "device": "cpu", "seed": 446}
def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close()
print("PyTorch", torch.__version__, "；結果寫入", OUT)


# %% Tensor：數字、軸與形狀
arr = np.array([0.1, 0.2, 0.3], dtype=np.float32)
shared = torch.from_numpy(arr)
arr[0] = 0.5
mean0 = torch.tensor([[1., 2.], [3., 4.]]).mean(dim=0)
x = torch.zeros(10, 3, 28, 28)
flat = x.view(-1, 3, 784)
broadcast = torch.zeros(5, 1, 4, 1) + torch.zeros(3, 1, 1)
errors = {}
for name, operation in {
    "two_negative_dims": lambda: x.view(-1, -1, 784),
    "broadcast_mismatch": lambda: torch.zeros(5, 2, 4, 1) + torch.zeros(3, 1, 1),
}.items():
    try:
        operation()
    except RuntimeError as error:
        errors[name] = str(error).splitlines()[0]
a = torch.arange(6).reshape(2, 3)
transposed = a.T
try:
    transposed.view(-1)
except RuntimeError as error:
    errors["noncontiguous_view"] = str(error).splitlines()[0]
results["tensor"] = {
    "shared_after_numpy_edit": shared.tolist(), "mean_dim0": mean0.tolist(),
    "view_shape": list(flat.shape), "broadcast_shape": list(broadcast.shape),
    "cat_shape": list(torch.cat([a, a], dim=0).shape),
    "stack_shape": list(torch.stack([a, a], dim=0).shape),
    "transpose_reshape": transposed.reshape(-1).tolist(), "errors": errors,
}
print(json.dumps(results["tensor"], indent=2, ensure_ascii=False))


# %% Autograd：一條路與兩條路的導數
a = torch.tensor(2., requires_grad=True)
b = torch.tensor(1., requires_grad=True)
c, d = a + b, b + 1
e = c * d
e.backward()
x = torch.tensor(1., requires_grad=True)
((x - 2) ** 2).backward()
w = torch.tensor([math.pi, 1.], dtype=torch.float64, requires_grad=True)
g = 2 * w[0] * w[1] + w[1] * torch.cos(w[0])
g.backward()
z = torch.tensor(1., requires_grad=True)
(z * z).backward()
first_grad = z.grad.item()
(z * z).backward()
results["autograd"] = {
    "e": e.item(), "da": a.grad.item(), "db": b.grad.item(),
    "fprime_at_1": x.grad.item(), "vector_gradient": w.grad.tolist(),
    "accumulation": [first_grad, z.grad.item()],
}
print(results["autograd"])


# %% 手動梯度下降：5 怎麼走到 2
x = torch.tensor(5., requires_grad=True)
trajectory = []
for step in range(15):
    x.grad = None
    loss = (x - 2) ** 2
    loss.backward()
    trajectory.append([step, x.item(), loss.item(), x.grad.item()])
    with torch.no_grad():
        x -= 0.25 * x.grad
results["scalar_gd"] = {"trajectory": trajectory, "final_x": x.item()}
print("前五步：", trajectory[:5], "；15 步後：", x.item())
grid = np.linspace(1.5, 5.25, 200)
plt.figure(figsize=(7, 4))
plt.plot(grid, (grid - 2) ** 2, label="f(x) = (x - 2)^2")
plt.scatter([r[1] for r in trajectory], [r[2] for r in trajectory], c=range(15), cmap="viridis", label="iterates")
plt.xlabel("x"); plt.ylabel("loss"); plt.legend()
savefig("scalar-gd.png")


# %% 線性迴歸：手算、autograd、Module 對照
torch.manual_seed(446)
X = torch.randn(50, 2)
true_w = torch.tensor([[-1.], [2.]])
y = X @ true_w + 0.1 * torch.randn(50, 1)
w = torch.tensor([[1.], [0.]], requires_grad=True)
loss = ((X @ w - y) ** 2).mean()
loss.backward()
analytic = 2 * X.T @ (X @ w.detach() - y) / len(X)
gradient_error = (w.grad - analytic).abs().max().item()
w.grad = None
manual_losses = []
for step in range(20):
    w.grad = None
    loss = ((X @ w - y) ** 2).mean()
    loss.backward()
    manual_losses.append(loss.item())
    with torch.no_grad():
        w -= 0.1 * w.grad
model = nn.Linear(2, 1, bias=False)
with torch.no_grad():
    model.weight.copy_(torch.tensor([[1., 0.]]))
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
module_losses = []
for step in range(20):
    optimizer.zero_grad(set_to_none=True)
    loss = nn.functional.mse_loss(model(X), y)
    loss.backward()
    optimizer.step()
    module_losses.append(loss.item())
single = nn.Linear(2, 1)
single_opt = torch.optim.SGD(single.parameters(), lr=0.01)
rng = torch.Generator().manual_seed(446)
for step in range(200):
    i = torch.randint(len(X), (1,), generator=rng)
    single_opt.zero_grad(set_to_none=True)
    loss = nn.functional.mse_loss(single(X[i]), y[i])
    loss.backward(); single_opt.step()
results["linear"] = {
    "analytic_gradient": analytic.flatten().tolist(), "gradient_max_error": gradient_error,
    "manual_weights": w.detach().flatten().tolist(),
    "module_weights": model.weight.detach().flatten().tolist(),
    "manual_module_max_error": (w.T - model.weight).detach().abs().max().item(),
    "single_sample_weights": single.weight.detach().flatten().tolist(),
    "single_sample_bias": single.bias.item(),
    "first_loss": module_losses[0], "last_preupdate_loss": module_losses[-1],
    "postupdate_loss": nn.functional.mse_loss(model(X), y).item(),
}
print(json.dumps(results["linear"], indent=2))
plt.figure(figsize=(7, 4))
plt.semilogy(manual_losses, "o", label="manual")
plt.semilogy(module_losses, "-", label="Module + SGD")
plt.xlabel("update"); plt.ylabel("MSE"); plt.legend()
savefig("linear-loss.png")


# %% Module 與損失：把數字算給自己看
linear = nn.Linear(3, 4)
network = nn.Sequential(linear, nn.Tanh(), nn.Linear(4, 1), nn.Sigmoid())
sample = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
target = torch.tensor([1, 1, 0], dtype=torch.long)
ce_cases = {}
for name, scale, sign in [("correct", 1., 1.), ("confident_correct", 3., 1.),
                          ("wrong", 1., -1.), ("confident_wrong", 3., -1.)]:
    logits = torch.tensor([[-1., 1.], [-1., 1.], [1., -1.]]) * scale * sign
    ce_cases[name] = nn.functional.cross_entropy(logits, target).item()
results["module_loss"] = {
    "linear_output": list(linear(sample).shape), "weight_shape": list(linear.weight.shape),
    "bias_shape": list(linear.bias.shape), "network_output": list(network(sample).shape),
    "parameter_count": sum(p.numel() for p in network.parameters()),
    "relu": nn.ReLU()(torch.tensor([-1., 1., 0.])).tolist(),
    "mse": nn.MSELoss()(torch.zeros(3), torch.tensor([1., 0., -1.])).item(),
    "cross_entropy": ce_cases,
    "multilabel_bce": nn.BCEWithLogitsLoss()(torch.zeros(1, 3), torch.tensor([[1., 0., 1.]])).item(),
    "weighted_epoch_example": (4 * 2. + 1 * 8.) / 5,
}
print(json.dumps(results["module_loss"], indent=2))


# %% 非線性迴歸：原片三種設定
torch.manual_seed(446)
nonlinear_x = torch.rand(200, 1)
nonlinear_y = 4 * torch.sin(math.pi * nonlinear_x) * torch.cos(6 * math.pi * nonlinear_x ** 2)
def make_network(use_relu=False):
    activation = nn.ReLU if use_relu else nn.Tanh
    return nn.Sequential(nn.Linear(1, 32), activation(),
                         nn.Linear(32, 32), activation(), nn.Linear(32, 1))
torch.manual_seed(447)
initial = copy.deepcopy(make_network().state_dict())
grid = torch.linspace(0, 1, 500).reshape(-1, 1)
curves, nonlinear_stats, loss_curves = {}, {}, {}
for name, relu, momentum, epochs in [
    ("Tanh-Tanh", False, 0., 6000),
    ("ReLU-ReLU", True, 0., 6000),
    ("Tanh + momentum", False, 0.9, 1500),
]:
    net = make_network(relu); net.load_state_dict(initial)
    opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=momentum)
    trace = []
    for epoch in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(net(nonlinear_x), nonlinear_y)
        loss.backward(); opt.step()
        trace.append(loss.item())
    with torch.no_grad():
        curves[name] = net(grid).numpy().ravel()
        nonlinear_stats[name] = {"steps": epochs, "train_mse": nn.functional.mse_loss(net(nonlinear_x), nonlinear_y).item()}
    loss_curves[name] = trace
results["nonlinear"] = nonlinear_stats
print(json.dumps(nonlinear_stats, indent=2))
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, (name, prediction) in zip(axes, curves.items()):
    ax.scatter(nonlinear_x.numpy(), nonlinear_y.numpy(), s=8, color="#2563eb", label="data")
    ax.plot(grid.numpy(), prediction, color="#dc2626", label="prediction")
    ax.set_title(name); ax.set_xlabel("x"); ax.legend()
axes[0].set_ylabel("y")
savefig("nonlinear-comparison.png")
plt.figure(figsize=(8, 4))
for name, trace in loss_curves.items():
    plt.semilogy(range(1, len(trace) + 1), trace, label=name, alpha=0.85)
plt.xlabel("update"); plt.ylabel("training MSE"); plt.legend()
savefig("nonlinear-loss.png")


# %% 學習率、Dropout 與 BatchNorm 的狀態
p = nn.Parameter(torch.tensor(1.))
opt = torch.optim.SGD([p], lr=0.1)
scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
step_lrs = [opt.param_groups[0]["lr"]]
for epoch in range(3):
    opt.zero_grad(set_to_none=True); (p*p).backward(); opt.step(); scheduler.step()
    step_lrs.append(opt.param_groups[0]["lr"])
opt2 = torch.optim.SGD([nn.Parameter(torch.tensor(1.))], lr=0.1)
plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt2, factor=0.5, patience=1)
plateau_lrs = []
for val_loss in [1., 0.9, 0.9, 0.91, 0.92]:
    plateau.step(val_loss); plateau_lrs.append(opt2.param_groups[0]["lr"])
torch.manual_seed(446)
drop = nn.Dropout(p=0.5)
drop.train(); drop_train = drop(torch.ones(12))
drop.eval(); drop_eval = drop(torch.ones(12))
bn = nn.BatchNorm1d(2)
bn.train(); bn(torch.tensor([[1., 3.], [3., 5.]]))
bn.eval()
results["state"] = {"step_lrs": step_lrs, "plateau_lrs": plateau_lrs,
                    "dropout_train": drop_train.tolist(), "dropout_eval": drop_eval.tolist(),
                    "bn_running_mean": bn.running_mean.tolist(),
                    "bn_eval": bn(torch.tensor([[1., 3.]])).detach().tolist()}
print(json.dumps(results["state"], indent=2))


# %% Convolution：同一張 7 真的模糊了嗎
digit = torch.tensor(json.loads((ROOT / "experiments/data/ml2020-pytorch-digit.json").read_text(encoding="utf-8")), dtype=torch.float32).reshape(1, 1, 28, 28)
kernel = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16
conv = nn.Conv2d(1, 1, 3, bias=False)
with torch.no_grad():
    conv.weight.copy_(kernel.reshape(1, 1, 3, 3))
    blurred = conv(digit)
results["gaussian"] = {"input_shape": list(digit.shape), "output_shape": list(blurred.shape),
                       "kernel_sum": kernel.sum().item(), "bias": None}
fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
for ax, image_data, title in zip(axes, [digit[0,0], blurred[0,0]], ["Original 28 x 28", "Gaussian 26 x 26"]):
    ax.imshow(image_data.numpy(), cmap="gray", vmin=float(digit.min()), vmax=float(digit.max()))
    ax.set_title(title); ax.set_axis_off()
savefig("gaussian-blur.png")
conv_shapes, pool_shapes = [], []
for k, s, p in [(7,1,0), (9,3,0), (3,1,1), (6,2,3)]:
    layer = nn.Conv2d(3, 128, k, stride=s, padding=p)
    with torch.no_grad(): out = layer(torch.zeros(1,3,100,100))
    conv_shapes.append({"kernel": k, "stride": s, "padding": p, "spatial": list(out.shape[-2:]), "channels": out.shape[1]})
for k, s, p in [(6,6,0), (7,9,0), (5,3,2)]:
    out = nn.MaxPool2d(k, stride=s, padding=p)(torch.zeros(1,3,100,100))
    pool_shapes.append({"kernel": k, "stride": s, "padding": p, "spatial": list(out.shape[-2:]), "channels": out.shape[1]})
results["conv_shapes"], results["pool_shapes"] = conv_shapes, pool_shapes
print(results["gaussian"]); print("Conv:", conv_shapes); print("Pool:", pool_shapes)


# %% Dataset、DataLoader 與變長句子的 batch
class FakeDataset(Dataset):
    def __init__(self, x, y):
        self.x, self.y = x, y
    def __len__(self):
        return len(self.x)
    def __getitem__(self, index):
        return self.x[index], self.y[index]

torch.manual_seed(446)
fake = FakeDataset(torch.randn(100, 10), torch.randn(100))
loader = DataLoader(fake, batch_size=4, shuffle=True, num_workers=0)
batch_x, batch_y = next(iter(loader))
train_part, val_part = random_split(fake, [80, 20], generator=torch.Generator().manual_seed(446))
sentences = [torch.tensor([2,5,1]), torch.tensor([4]), torch.tensor([3,8])]
def collate_sentences(batch):
    lengths = torch.tensor([len(sentence) for sentence in batch])
    padded = pad_sequence(batch, batch_first=True, padding_value=0)
    return padded, lengths
padded, lengths = next(iter(DataLoader(sentences, batch_size=3, collate_fn=collate_sentences)))
results["data_loader"] = {"dataset_size": len(fake), "batch_count": len(loader),
    "x_shape": list(batch_x.shape), "y_shape": list(batch_y.shape),
    "train_size": len(train_part), "val_size": len(val_part),
    "padded": padded.tolist(), "lengths": lengths.tolist()}
print(json.dumps(results["data_loader"], indent=2))


# %% 人臉標記：照片和座標一起變換
face_info = json.loads((ROOT / "experiments/data/ml2020-pytorch-face-landmarks.json").read_text(encoding="utf-8"))
face = Image.open(ROOT / face_info["image"]).convert("RGB")
landmarks = np.asarray(face_info["landmarks"], dtype=np.float32)
old_w, old_h = face.size
scale = 256 / min(old_w, old_h)
new_w, new_h = int(old_w * scale), int(old_h * scale)
resized = face.resize((new_w, new_h), Image.Resampling.BILINEAR)
resized_points = landmarks * np.array([new_w / old_w, new_h / old_h])
left, top = (new_w - 224) // 2, (new_h - 224) // 2
cropped = resized.crop((left, top, left + 224, top + 224))
cropped_points = resized_points - np.array([left, top])
chw = torch.from_numpy(np.asarray(cropped).copy().transpose(2,0,1)).float() / 255
visible = ((cropped_points >= 0) & (cropped_points < 224)).all(axis=1)
results["face"] = {"source": face_info["source"], "filename": face_info["original_filename"],
    "original_wh": [old_w, old_h], "resized_wh": [new_w, new_h], "crop_left_top": [left, top],
    "tensor_shape": list(chw.shape), "landmark_shape": list(landmarks.shape),
    "first_point_original": landmarks[0].tolist(), "first_point_resized": resized_points[0].tolist(),
    "first_point_cropped": cropped_points[0].tolist(), "visible_after_crop": int(visible.sum())}
fig, axes = plt.subplots(1,3,figsize=(11,4))
for ax, img, pts, title in zip(axes, [face,resized,cropped],
        [landmarks,resized_points,cropped_points], ["Original", "Short edge = 256", "Crop = 224"]):
    ax.imshow(img); ax.scatter(pts[:,0],pts[:,1],s=8,c="#dc2626")
    ax.set_xlim(0,img.width); ax.set_ylim(img.height,0); ax.set_title(title); ax.axis("off")
savefig("face-transforms.png")
print(json.dumps(results["face"], indent=2))


# %% Embedding、LSTM 與 GRU：每一軸都有用途
embedding = nn.Embedding(10, 3)
ids = torch.tensor([[1,2,4,5],[4,3,2,9]], dtype=torch.long)
embedded = embedding(ids)
tokens = "The model is used for training".lower().split()
vectors = torch.randn(len(tokens), 100)
frozen_embedding = nn.Embedding.from_pretrained(vectors, freeze=True)
sentence_vectors = frozen_embedding(torch.arange(len(tokens)))
sequence = torch.randn(5, 3, 100)
lstm = nn.LSTM(input_size=100, hidden_size=80, num_layers=2)
lstm_out, (h_n,c_n) = lstm(sequence)
gru = nn.GRU(input_size=100, hidden_size=80, num_layers=2)
gru_out, gru_h = gru(sequence)
results["sequence"] = {"embedding": list(embedded.shape),
    "six_word_vectors": list(sentence_vectors.shape), "frozen_requires_grad": frozen_embedding.weight.requires_grad,
    "lstm_output": list(lstm_out.shape), "lstm_h": list(h_n.shape), "lstm_c": list(c_n.shape),
    "gru_output": list(gru_out.shape), "gru_h": list(gru_h.shape)}
print(json.dumps(results["sequence"], indent=2))


# %% 完整訓練、驗證、最佳模型與 CSV
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

torch.manual_seed(448)
full_x = torch.randn(1000, 4)
coeff = torch.tensor([[1.,-2.],[0.5,1.],[2.,0.],[-1.,0.5]])
full_y = full_x @ coeff + 0.1 * torch.randn(1000, 2)
whole = TensorDataset(full_x, full_y)
train_ds, val_ds = random_split(whole, [800,200], generator=torch.Generator().manual_seed(448))
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0,
                      generator=torch.Generator().manual_seed(448))
val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4,16), nn.ReLU(), nn.Linear(16,2))
    def forward(self, x):
        return self.layers(x)

net = SmallNet()
opt = torch.optim.Adam(net.parameters(), lr=0.01)
run_dir = OUT / "runs" / "training"
writer = SummaryWriter(str(run_dir))
history, best_loss, best_epoch = [], float("inf"), -1
for epoch in range(20):
    net.train(); train_sum = 0.
    for xb, yb in train_dl:
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(net(xb),yb)
        loss.backward(); opt.step()
        train_sum += loss.item() * len(xb)
    net.eval(); val_sum = 0.
    with torch.no_grad():
        for xb,yb in val_dl:
            val_sum += nn.functional.mse_loss(net(xb),yb).item() * len(xb)
    train_loss, val_loss = train_sum / len(train_ds), val_sum / len(val_ds)
    history.append({"epoch":epoch+1,"train":train_loss,"val":val_loss})
    writer.add_scalar("Loss/train",train_loss,epoch+1)
    writer.add_scalar("Loss/val",val_loss,epoch+1)
    if val_loss < best_loss:
        best_loss, best_epoch = val_loss, epoch+1
        best_state = copy.deepcopy(net.state_dict())
writer.close()
net.load_state_dict(best_state); net.eval()
checkpoint = OUT / "best-model.pt"
torch.save(net.state_dict(), checkpoint)
loaded = SmallNet()
loaded.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
loaded.eval()
with torch.no_grad():
    original_pred = net(full_x[:8])
    restored_pred = loaded(full_x[:8])
    all_predictions = loaded(full_x).numpy()
with (OUT / "predictions.csv").open("w",newline="",encoding="utf-8") as handle:
    csv_writer = csv.writer(handle); csv_writer.writerow(["index","prediction_0","prediction_1"])
    csv_writer.writerows((i,float(row[0]),float(row[1])) for i,row in enumerate(all_predictions))
(OUT / "loss.txt").write_text("\n".join(f'{r["epoch"]}\t{r["train"]:.8f}\t{r["val"]:.8f}' for r in history),encoding="utf-8")
events = EventAccumulator(str(run_dir)); events.Reload()
results["training"] = {"history":history,"best_epoch":best_epoch,"best_val_loss":best_loss,
    "reload_prediction_max_error":(original_pred-restored_pred).abs().max().item(),
    "csv_rows":len(all_predictions), "tensorboard_tags":events.Tags()["scalars"]}
print(json.dumps({k:v for k,v in results["training"].items() if k!="history"},indent=2))
print("第一輪：",history[0], "最後一輪：",history[-1])
plt.figure(figsize=(7,4))
plt.semilogy([r["epoch"] for r in history],[r["train"] for r in history],label="train")
plt.semilogy([r["epoch"] for r in history],[r["val"] for r in history],label="validation")
plt.xlabel("epoch"); plt.ylabel("mean squared error"); plt.legend()
savefig("train-validation.png")


# %% Mixed precision：先看小數怎麼消失
small = torch.tensor(1e-8, dtype=torch.float32)
rounded = small.to(torch.float16)
recovered = (small * 1024).to(torch.float16).float() / 1024
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
amp_model = nn.Linear(10,100).to(device)
amp_opt = torch.optim.SGD(amp_model.parameters(),lr=1e-3)
scaler = torch.amp.GradScaler("cuda", enabled=device.type=="cuda")
amp_x, amp_y = torch.randn(128,10,device=device), torch.randn(128,100,device=device)
amp_opt.zero_grad(set_to_none=True)
with torch.autocast(device_type=device.type,dtype=amp_dtype):
    amp_prediction = amp_model(amp_x)
    amp_loss = nn.functional.mse_loss(amp_prediction,amp_y)
scaler.scale(amp_loss).backward()
scaler.step(amp_opt)
scaler.update()
results["amp"] = {"tiny_float32":small.item(),"tiny_float16":rounded.item(),
    "scaled_then_unscaled":recovered.item(),"executed_device":device.type,
    "autocast_dtype":str(amp_dtype),"output_dtype":str(amp_prediction.dtype),
    "loss_dtype":str(amp_loss.dtype),"parameter_dtype":str(amp_model.weight.dtype),
    "loss":amp_loss.item(),"grad_scaler_enabled":scaler.is_enabled()}
print(json.dumps(results["amp"],indent=2))


# %% 保存這次執行結果
(OUT / "results.json").write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding="utf-8")
print("已保存",OUT / "results.json")
print("圖：",", ".join(p.name for p in sorted(FIG.glob("*.png"))))
