"""TA 2020 network pruning: executed teaching examples and notebook."""
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import platform
import textwrap
import time

CELLS = [
("環境與輸出位置", r'''
from pathlib import Path
import copy
import json
import platform
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/pruning-ta-2020"
FIG = ROOT / "assets/figures/pruning-ta-2020"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(20200518)
np.random.seed(20200518)
RESULTS = {"kind": "controlled teaching examples",
           "environment": {"python": platform.python_version(),
                           "numpy": np.__version__, "torch": torch.__version__,
                           "dtype": "float64", "seed": 20200518}}
PLOTS = []
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fbfaf7", "axes.facecolor": "#fbfaf7",
                     "axes.titleweight": "bold", "savefig.facecolor": "#fbfaf7"})
def save_plot(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    PLOTS.append(path)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)
def nparams(model):
    return sum(p.numel() for p in model.parameters())
print(json.dumps(RESULTS["environment"], ensure_ascii=False))
'''),
("刪一個中間通道，兩側張量一起變小", r'''
counts = {}
for bias in (False, True):
    dnn = nn.Sequential(nn.Linear(4, 3, bias=bias), nn.ReLU(),
                        nn.Linear(3, 2, bias=bias))
    small_dnn = nn.Sequential(nn.Linear(4, 2, bias=bias), nn.ReLU(),
                              nn.Linear(2, 2, bias=bias))
    cnn = nn.Sequential(nn.Conv2d(4, 3, 3, padding=1, bias=bias), nn.ReLU(),
                        nn.Conv2d(3, 2, 3, padding=1, bias=bias))
    small_cnn = nn.Sequential(nn.Conv2d(4, 2, 3, padding=1, bias=bias), nn.ReLU(),
                              nn.Conv2d(2, 2, 3, padding=1, bias=bias))
    counts[str(bias)] = {"dnn": [nparams(dnn), nparams(small_dnn)],
                        "cnn": [nparams(cnn), nparams(small_cnn)]}
keep = torch.tensor([0, 2])
with torch.no_grad():
    small_cnn[0].weight.copy_(cnn[0].weight[keep])
    small_cnn[0].bias.copy_(cnn[0].bias[keep])
    small_cnn[2].weight.copy_(cnn[2].weight[:, keep])
    small_cnn[2].bias.copy_(cnn[2].bias)
    x_shape = torch.randn(2, 4, 5, 5)
    mask = torch.tensor([1., 0., 1.]).view(1, 3, 1, 1)
    masked = cnn[2](cnn[1](cnn[0](x_shape)) * mask)
    compact = small_cnn(x_shape)
shape_example = {"counts": counts,
                 "before_shapes": [list(cnn[0].weight.shape), list(cnn[2].weight.shape)],
                 "after_shapes": [list(small_cnn[0].weight.shape), list(small_cnn[2].weight.shape)],
                 "masked_compact_max_abs_diff": float((masked-compact).abs().max())}
RESULTS["shape_example"] = shape_example
print(json.dumps(shape_example, indent=2))
'''),
("四個 filter，共用同一份資料與下游模型", r'''
names = ["A", "B", "C", "D"]
filters = torch.tensor([[.1, .1], [2., 0.], [2.1, 0.], [0., 2.]])
gamma = torch.tensor([.4, .7, .02, 1.2])
head_weights = torch.tensor([10., .1, 10., 1.])
X = torch.tensor([[1., -1.], [2., -1.], [3., -2.], [4., -1.],
                  [-1., -1.], [-2., 1.], [1., 2.], [2., -3.]])
PROBE = torch.tensor([[1., 1.], [-1., 2.], [0., 3.], [2., 2.]])
class FourChannelNet(nn.Module):
    def __init__(self, channels=4):
        super().__init__()
        self.conv = nn.Conv2d(2, channels, 1, bias=False)
        # This arithmetic example fixes running variance=1, so eps=0 is well-defined.
        self.bn = nn.BatchNorm2d(channels, eps=0., affine=True)
        self.head = nn.Conv2d(channels, 1, 1, bias=False)
    def features(self, x):
        return torch.relu(self.bn(self.conv(x)))
    def forward(self, x):
        return self.head(self.features(x))
model = FourChannelNet().eval()
with torch.no_grad():
    model.conv.weight.copy_(filters[:, :, None, None])
    model.bn.weight.copy_(gamma)
    model.bn.bias.zero_()
    model.bn.running_mean.zero_()
    model.bn.running_var.fill_(1.)
    model.head.weight.copy_(head_weights[None, :, None, None])
    X4, P4 = X[:, :, None, None], PROBE[:, :, None, None]
    H = model.features(X4)[:, :, 0, 0]
    HP = model.features(P4)[:, :, 0, 0]
    target = model(X4).flatten()
    probe_target = model(P4).flatten()
RESULTS["toy"] = {"filters": filters.tolist(), "gamma": gamma.tolist(),
                  "beta": [0.]*4, "running_mean": [0.]*4, "running_variance": [1.]*4,
                  "bn_eps": 0., "head": head_weights.tolist(), "calibration_inputs": X.tolist(),
                  "probe_inputs": PROBE.tolist(), "features": H.tolist(),
                  "target": target.tolist(), "probe_target": probe_target.tolist(),
                  "parameters": nparams(model)}
print("features:\n", H.numpy())
print("target:", target.tolist(), "parameters:", nparams(model))
'''),
("FPGM：與其他 filter 的距離總和", r'''
distance = torch.cdist(filters, filters, p=2)
fpgm = distance.sum(dim=1)
l1 = filters.abs().sum(dim=1)
l2 = filters.square().sum(dim=1).sqrt()
RESULTS["distance_matrix"] = distance.tolist()
RESULTS["l1"] = l1.tolist()
RESULTS["l2"] = l2.tolist()
RESULTS["fpgm"] = fpgm.tolist()
print("pairwise L2 distances:\n", np.round(distance.numpy(), 6))
print("L1:", l1.tolist(), "FPGM:", fpgm.tolist())
fig, ax = plt.subplots(figsize=(8.4, 5.5), layout="constrained")
colors = ["#c45a3c", "#1d746c", "#5568a0", "#bd8a29"]
for j in range(4):
    ax.scatter(*filters[j], s=160, color=colors[j], zorder=3)
    dx, dy = [(.05,.11),(-.19,.15),(.05,-.16),(.06,.05)][j]
    ax.annotate(f"{names[j]} {tuple(filters[j].tolist())}",
                xy=filters[j].tolist(), xytext=(float(filters[j,0])+dx, float(filters[j,1])+dy))
center = int(fpgm.argmin())
for j in [j for j in range(4) if j != center]:
    ax.plot([filters[center,0], filters[j,0]], [filters[center,1], filters[j,1]],
            color="#1d746c", alpha=.6, ls="--", lw=1.4)
ax.set(xlim=(-.35,2.8), ylim=(-.4,2.5), xlabel="Weight on input channel 0",
       ylabel="Weight on input channel 1", title=f"FPGM selects {names[center]}: smallest total distance")
ax.text(.95,2.1,f"B total distance = {float(fpgm[1]):.6f}\nC total distance = {float(fpgm[2]):.6f}",
        bbox=dict(boxstyle="round,pad=.5", facecolor="white", edgecolor="#ddd"))
ax.set_aspect("equal", adjustable="box")
ax.grid(alpha=.15)
save_plot(fig, "01-filter-geometry.png")
'''),
("同一個通道，四種不同的分數", r'''
apoz = (H == 0).to(torch.float64).mean(dim=0)
scores = {"L1": l1, "FPGM": fpgm, "BN gamma": gamma.abs(), "APoZ": apoz}
selected = {key: int(torch.argmax(val) if key == "APoZ" else torch.argmin(val))
            for key, val in scores.items()}
RESULTS["scores"] = {key: val.tolist() for key, val in scores.items()}
RESULTS["selected"] = {key: names[index] for key,index in selected.items()}
print(json.dumps({"scores": RESULTS["scores"], "remove": RESULTS["selected"]}, indent=2))
fig, axs = plt.subplots(2,2,figsize=(10,7),layout="constrained")
for ax,(key,values) in zip(axs.flat,scores.items()):
    index = selected[key]
    bars = ax.bar(names,values.numpy(),color=["#1d746c" if j==index else "#cbd6d2" for j in range(4)])
    ax.bar_label(bars, labels=[f"{x:.3f}" for x in values],padding=4)
    ax.set_title(f"{key}: remove {names[index]} ({'largest' if key=='APoZ' else 'smallest'})")
    ax.set_ylim(0,float(values.max())*1.3)
    ax.set_ylabel("Score within this method")
save_plot(fig, "02-four-rankings.png")
'''),
("APoZ：逐個位置數零，再換一批輸入看看", r'''
probe_apoz = (HP == 0).to(torch.float64).mean(dim=0)
RESULTS["apoz"] = {"zero_counts": (H==0).sum(dim=0).tolist(),
                   "calibration_count": len(X), "calibration": apoz.tolist(),
                   "probe": probe_apoz.tolist()}
print("calibration zeros / 8:", (H==0).sum(dim=0).tolist())
print("APoZ calibration:", apoz.tolist(), "probe:", probe_apoz.tolist())
fig, ax = plt.subplots(figsize=(8.2,6.5),layout="constrained")
im = ax.imshow(H.numpy(),cmap="YlGnBu",aspect="auto",vmin=0)
for i in range(len(X)):
    for j in range(4):
        v=float(H[i,j])
        ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v>3 else "#102c35")
ax.set_xticks(range(4),[f"{n}\nAPoZ {float(apoz[j]):.0%}" for j,n in enumerate(names)])
ax.set_yticks(range(len(X)),[f"{i+1}: {tuple(x)}" for i,x in enumerate(X.tolist())])
ax.set(xlabel="Channel after BatchNorm and ReLU",ylabel="Calibration input",
       title="APoZ counts zero outputs")
fig.colorbar(im,ax=ax,label="Activation")
save_plot(fig, "03-apoz-activations.png")
'''),
("先直接刪：每個通道對輸出誤差的影響", r'''
removed = {}
for j,name in enumerate(names):
    contribution = H[:,j] * head_weights[j]
    pred = target - contribution
    probe_pred = probe_target - HP[:,j]*head_weights[j]
    removed[name] = {"mse": float(((pred-target)**2).mean()),
                     "probe_mse": float(((probe_pred-probe_target)**2).mean()),
                     "contribution": contribution.tolist(),
                     "prediction": pred.tolist()}
RESULTS["direct_removal"] = removed
print(json.dumps(removed,indent=2))
'''),
("真的縮成三通道；比較遮罩輸出與縮小模型", r'''
surgery = {}
compact_models = {}
for dropped,name in enumerate(names):
    keep_j = torch.tensor([j for j in range(4) if j != dropped])
    compact_model = FourChannelNet(channels=3).eval()
    with torch.no_grad():
        compact_model.conv.weight.copy_(model.conv.weight[keep_j])
        compact_model.bn.weight.copy_(model.bn.weight[keep_j])
        compact_model.bn.bias.copy_(model.bn.bias[keep_j])
        compact_model.bn.running_mean.copy_(model.bn.running_mean[keep_j])
        compact_model.bn.running_var.copy_(model.bn.running_var[keep_j])
        compact_model.bn.num_batches_tracked.copy_(model.bn.num_batches_tracked)
        compact_model.head.weight.copy_(model.head.weight[:,keep_j])
        gate = torch.ones(1,4,1,1)
        gate[:,dropped]=0.
        masked_output = model.head(model.features(X4)*gate)
        compact_output = compact_model(X4)
        masked_probe = model.head(model.features(P4)*gate)
        compact_probe = compact_model(P4)
    surgery[name] = {"keep": keep_j.tolist(), "parameters_before": nparams(model),
                      "parameters_after": nparams(compact_model),
                      "conv_shapes": [list(model.conv.weight.shape),list(compact_model.conv.weight.shape)],
                      "head_shapes": [list(model.head.weight.shape),list(compact_model.head.weight.shape)],
                      "masked_compact_max_abs_diff": float((masked_output-compact_output).abs().max()),
                      "probe_masked_compact_max_abs_diff": float((masked_probe-compact_probe).abs().max()),
                      "conv_macs_per_spatial_position": [12,9]}
    compact_models[name] = compact_model
RESULTS["surgery"] = surgery
print(json.dumps(surgery,indent=2))
'''),
("固定剩餘特徵，只重估最後一層", r'''
refit = {}
for dropped,name in enumerate(names):
    keep_j = [j for j in range(4) if j!=dropped]
    design = H[:,keep_j]
    solution = torch.linalg.lstsq(design,target[:,None],driver="gelsd").solution[:,0]
    with torch.no_grad():
        compact_models[name].head.weight.copy_(solution[None,:,None,None])
        pred = compact_models[name](X4).flatten()
        probe_pred = compact_models[name](P4).flatten()
    refit[name] = {"head": solution.tolist(),
                   "mse": float(((pred-target)**2).mean()),
                   "probe_mse": float(((probe_pred-probe_target)**2).mean()),
                   "prediction": pred.tolist(), "probe_prediction": probe_pred.tolist()}
RESULTS["head_refit"] = refit
print(json.dumps(refit,indent=2))
fig, axs = plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
xx=np.arange(4)
for ax,key,title in zip(axs,["mse","probe_mse"],["8 calibration inputs","4 probe inputs"]):
    vals1=[removed[n][key] for n in names];vals2=[refit[n][key] for n in names]
    b1=ax.bar(xx-.18,vals1,width=.36,color="#c45a3c",label="Immediately after removal")
    b2=ax.bar(xx+.18,vals2,width=.36,color="#1d746c",label="Refit output layer")
    ax.bar_label(b1,labels=[f"{v:.3f}" for v in vals1],padding=3,fontsize=9)
    ax.bar_label(b2,labels=["≈0" if v<1e-25 else f"{v:.3f}" for v in vals2],padding=3,fontsize=9)
    ax.set_xticks(xx,[f"Drop {n}" for n in names])
    ax.set(title=title,ylabel="Mean squared error against the full model")
    ax.set_ylim(0,max(vals1+vals2)*1.25)
axs[0].legend(loc="upper left",fontsize=8.5)
save_plot(fig, "04-removal-refit-errors.png")
'''),
("Network Slimming：L1 是加在 γ 上", r'''
regularized = copy.deepcopy(model)
regularized.train(False)
optimizer = torch.optim.SGD([regularized.bn.weight],lr=.1)
optimizer.zero_grad()
data_loss = ((regularized(X4).flatten()-target)**2).mean()
penalty = .1 * regularized.bn.weight.abs().sum()
loss = data_loss + penalty
loss.backward()
before = regularized.bn.weight.detach().clone()
gradient = regularized.bn.weight.grad.detach().clone()
optimizer.step()
after = regularized.bn.weight.detach().clone()
# If gamma=0 but beta>0, that channel can still emit a constant.
beta_example = nn.BatchNorm2d(1,eps=0.).eval()
with torch.no_grad():
    beta_example.weight.zero_(); beta_example.bias.fill_(2.)
    beta_example.running_mean.zero_(); beta_example.running_var.fill_(1.)
    beta_output = torch.relu(beta_example(torch.zeros(1,1,1,1))).item()
RESULTS["gamma_step"] = {"lambda":.1,"learning_rate":.1,"data_loss":float(data_loss.detach()),
                         "penalty":float(penalty.detach()),"before":before.tolist(),
                         "gradient":gradient.tolist(),"after":after.tolist(),
                         "zero_gamma_beta2_output":beta_output}
print(json.dumps(RESULTS["gamma_step"],indent=2))
'''),
("門檻、排名，以及在哪些層之間比較", r'''
layer_scores = np.array([[.01,.02,.03,.04],[1.,2.,3.,4.]])
global_flat = np.argsort(layer_scores.ravel(),kind="stable")[:4]
global_counts = np.bincount(global_flat//4,minlength=2)
local_indices = np.argsort(layer_scores,axis=1,kind="stable")[:,:2]
threshold = .025
RESULTS["allocation"] = {"scores":layer_scores.tolist(),"global_half_removed_per_layer":global_counts.tolist(),
                          "local_half_removed_indices":local_indices.tolist(),
                          "threshold":threshold,"below_threshold":(layer_scores<threshold).sum(axis=1).tolist()}
print(json.dumps(RESULTS["allocation"],indent=2))
'''),
("mask 分數：最後多大、增加多少、移動多遠", r'''
wi = np.array([.8,-.7,.05,-.04,.1,-.2])
wf = np.array([.9,.6,.5,-.45,-.4,-.18])
mask_scores = {"large final": np.abs(wf),
               "magnitude increase": np.abs(wf)-np.abs(wi),
               "movement": np.abs(wf-wi)}
top_two = {key:np.argsort(-values,kind="stable")[:2].tolist()
           for key,values in mask_scores.items()}
same_sign = np.sign(wi)==np.sign(wf)
eligible = np.flatnonzero(same_sign)
same_sign_top = eligible[np.argsort(-np.abs(wf[eligible]),kind="stable")[:2]]
alpha = float(np.std(wi,ddof=0))
signed_constant = np.sign(wi)*alpha
RESULTS["mask_criteria"] = {"wi":wi.tolist(),"wf":wf.tolist(),
                            "scores":{k:v.tolist() for k,v in mask_scores.items()},
                            "top_two_zero_based":top_two,
                            "same_sign":same_sign.tolist(),"same_sign_large_final_top_two":same_sign_top.tolist(),
                            "initial_population_std":alpha,"signed_constant":signed_constant.tolist()}
print(json.dumps(RESULTS["mask_criteria"],indent=2))
fig,axs=plt.subplots(3,1,figsize=(9.3,8),layout="constrained")
for ax,(key,values) in zip(axs,mask_scores.items()):
    selected_j=top_two[key]
    bars=ax.bar(range(6),values,color=["#1d746c" if j in selected_j else "#cad6d2" for j in range(6)])
    ax.bar_label(bars,labels=[f"{v:.2f}" for v in values],padding=3)
    ax.axhline(0,color="#777",linewidth=.7)
    ax.set_xticks(range(6),[f"w{j+1}: {wi[j]:g} → {wf[j]:g}" for j in range(6)])
    ax.set(title=key,ylabel="Score to keep",ylim=(min(0,float(values.min()))-.15,float(values.max())+.27))
save_plot(fig,"05-mask-criteria.png")
'''),
("一個 ReLU 的正負號，直接改變梯度", r'''
sign_runs={}
for initial in [.5,-.5]:
    w=torch.tensor(initial,requires_grad=True)
    trace=[]
    for step in range(20):
        pred=torch.relu(w)
        loss=(pred-1.)**2
        loss.backward()
        trace.append({"step":step,"w":float(w.detach()),"output":float(pred.detach()),
                      "loss":float(loss.detach()),"gradient":float(w.grad)})
        with torch.no_grad():
            w-=.1*w.grad
        w.grad.zero_()
    sign_runs[str(initial)]={"trace":trace,"final_weight":float(w.detach()),
                              "final_output":float(torch.relu(w).detach()),
                              "final_loss":float(((torch.relu(w)-1.)**2).detach())}
RESULTS["relu_sign_example"]=sign_runs
print(json.dumps({k:{"first":v["trace"][0],"last":v["trace"][-1],
                    "final_loss":v["final_loss"]} for k,v in sign_runs.items()},indent=2))
'''),
("Scratch-E 與 Scratch-B 的計算預算", r'''
large_epochs=200
large_cost_per_epoch=1.
small_cost_per_epoch=.4
scratch_e_epochs=large_epochs
scratch_b_epochs=int(large_epochs*large_cost_per_epoch/small_cost_per_epoch)
budget={"large_epochs":large_epochs,"large_cost":large_epochs*large_cost_per_epoch,
        "small_cost_per_epoch":small_cost_per_epoch,
        "scratch_E_epochs":scratch_e_epochs,"scratch_E_cost":scratch_e_epochs*small_cost_per_epoch,
        "scratch_B_epochs":scratch_b_epochs,"scratch_B_cost":scratch_b_epochs*small_cost_per_epoch,
        "cost_unit":"FLOPs for one full-model epoch; illustrative uncapped budget"}
RESULTS["budget"]=budget
print(json.dumps(budget,indent=2))
fig,axs=plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
labels=["Large model","Scratch-E","Scratch-B"]
for ax,values,title in zip(axs,[[large_epochs,scratch_e_epochs,scratch_b_epochs],
                         [budget["large_cost"],budget["scratch_E_cost"],budget["scratch_B_cost"]]],
                        ["Training epochs","Total relative FLOPs"]):
    bars=ax.bar(labels,values,color=["#9eaaa5","#c45a3c","#1d746c"])
    ax.bar_label(bars,padding=4)
    ax.set_title(title);ax.set_ylim(0,max(values)*1.2)
save_plot(fig,"06-scratch-budgets.png")
'''),
("把實算結果保存，供講義與練習題共用", r'''
RESULTS["figures"]=[p.relative_to(ROOT).as_posix() for p in PLOTS]
(OUT/"results.json").write_text(json.dumps(RESULTS,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved", (OUT/"results.json").relative_to(ROOT))
print("Selected filters:", RESULTS["selected"])
print("MSE before refit:",{n:round(removed[n]["mse"],6) for n in names})
print("MSE after refit:",{n:refit[n]["mse"] for n in names})
print("Physical parameters: 20 -> 15")
print("Figures:",len(PLOTS))
''')
]

def main():
    os.environ["MPLBACKEND"] = "Agg"
    root = Path.cwd()
    ns = {"__name__": "__lesson__"}
    notebook_cells = [{"cell_type": "markdown", "metadata": {},
                       "source": ["# Network Pruning 助教課實算\n",
                                  "\n同一個四通道模型比較 L1、FPGM、BN γ 與 APoZ；",
                                  "再做實體通道刪除、輸出層重估、mask 排名與訓練預算。\n",
                                  "\n模型、輸入與教師輸出都在下方完整定義。可從專案根目錄或 notebooks 目錄依序執行。\n"]}]
    timings = []
    for number,(title,source) in enumerate(CELLS,1):
        source = textwrap.dedent(source).strip()+"\n"
        notebook_cells.append({"cell_type":"markdown","metadata":{},
                               "source":[f"## {number}. {title}\n"]})
        output=io.StringIO()
        before_plots=len(ns.get("PLOTS",[]))
        started=time.perf_counter()
        with contextlib.redirect_stdout(output):
            exec(compile(source,f"<pruning-ta-cell-{number}>","exec"),ns)
        outputs=[]
        if output.getvalue():
            outputs.append({"output_type":"stream","name":"stdout",
                            "text":output.getvalue().splitlines(keepends=True)})
        for path in ns.get("PLOTS",[])[before_plots:]:
            outputs.append({"output_type":"display_data","metadata":{},
                            "data":{"image/png":base64.b64encode(path.read_bytes()).decode("ascii"),
                                    "text/plain":[path.name]}})
        notebook_cells.append({"cell_type":"code","metadata":{},"source":source.splitlines(keepends=True),
                               "execution_count":number,"outputs":outputs})
        timings.append({"cell":number,"title":title,"seconds":round(time.perf_counter()-started,4),
                        "outputs":len(outputs),"errors":0})
    notebook={"cells":notebook_cells,
              "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                          "language_info":{"name":"python","version":platform.python_version()}},
              "nbformat":4,"nbformat_minor":4}
    destination=root/"notebooks/20261114-pruning-ta2020.ipynb"
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    record={"status":"executed","notebook":destination.relative_to(root).as_posix(),
            "script":"experiments/pruning_ta_2020.py","code_cells":len(CELLS),"error_count":0,
            "plots":len(ns["PLOTS"]),"cells":timings}
    (root/"sources/notes/20261114-fourth-pruning-ta2020-execution.json").write_text(
        json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(record,ensure_ascii=False))
    print(json.dumps({"selected":ns["RESULTS"]["selected"],
                      "surgery":ns["RESULTS"]["surgery"],
                      "direct_removal":{k:v["mse"] for k,v in ns["RESULTS"]["direct_removal"].items()},
                      "head_refit":ns["RESULTS"]["head_refit"]},ensure_ascii=False))

if __name__ == "__main__":
    main()
