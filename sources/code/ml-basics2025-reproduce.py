"""Reproduce the official 2025 lecture-5 notebook on CPU.
Run from project root: .venv/Scripts/python.exe sources/code/ml-basics2025-reproduce.py
Source: sources/code/genai-ml2025-basicml.ipynb (44 cells).
The fixed-seed neural-network sections execute original cell source;
we add copies of the best validation parameters and snapshots.
"""
import ast, contextlib, io, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "sources/notes/ml-basics2025-reproduction-20261112.json"
ASSETS = ROOT / "assets/experiments/ml-basics2025"
ASSETS.mkdir(parents=True, exist_ok=True)
book = json.loads((ROOT / "sources/code/genai-ml2025-basicml.ipynb").read_text(encoding="utf-8"))
env = {"np": np}
exec("".join(book["cells"][3]["source"]), env)
for index in [7, 11, 29, 36, 38]:
    tree = ast.parse("".join(book["cells"][index]["source"]))
    defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(ast.Module(body=defs, type_ignores=[]), f"official-cell-{index+1}", "exec"), env)

mse = env["mean_squared_error"]
data = {key: env[key] for key in ["page_2021","duration_2021","page_2024","word_2024","duration_2024","page_2025","word_2025","duration_2025"]}
x21, y21 = data["page_2021"].astype(float), data["duration_2021"].astype(float)
x24, y24 = data["page_2024"].astype(float), data["duration_2024"].astype(float)
xv, yv = data["page_2025"].astype(float), data["duration_2025"].astype(float)
avg24, avgv = data["word_2024"]/x24, data["word_2025"]/xv

def linear_gd(X, y, learning_rate, steps, initial):
    theta = np.asarray(initial, dtype=float).copy()
    path, losses = [theta.copy()], [float(mse(X @ theta, y))]
    for _ in range(steps):
        residual = X @ theta - y
        gradient = (2/len(y)) * X.T @ residual
        theta -= learning_rate * gradient
        path.append(theta.copy())
        losses.append(float(mse(X @ theta, y)))
    return theta, np.asarray(path), np.asarray(losses)

def summarize_linear(theta, X, y, V, label):
    return {"label":label,"parameters":theta.tolist(),"train_mse":float(mse(X@theta,y)),
            "validation_mse":float(mse(V@theta,yv)),"validation_predictions":(V@theta).tolist()}

X21 = np.column_stack([x21,np.ones(len(x21))])
X24 = np.column_stack([x24,np.ones(len(x24))])
V = np.column_stack([xv,np.ones(len(xv))])
ols21 = np.linalg.lstsq(X21,y21,rcond=None)[0]
ols24 = np.linalg.lstsq(X24,y24,rcond=None)[0]
wgrid, bgrid = np.linspace(0,3,100), np.linspace(0,20,300)
grid = ((wgrid[None,:,None]*x21[None,None,:]+bgrid[:,None,None]-y21[None,None,:])**2).mean(axis=2)
bi, wi = np.unravel_index(np.argmin(grid), grid.shape)
gd21,path21,loss21 = linear_gd(X21,y21,1e-4,10000,[1,15])
gd24,path24,loss24 = linear_gd(X24,y24,1e-4,10000,[1,15])
rawX = np.column_stack([x24,data["word_2024"],np.ones(len(x24))])
rawV = np.column_stack([xv,data["word_2025"],np.ones(len(xv))])
avgX = np.column_stack([x24,avg24,np.ones(len(x24))])
avgV = np.column_stack([xv,avgv,np.ones(len(xv))])
rawtheta,rawpath,rawloss = linear_gd(rawX,y24,1e-7,10000,[1,1,15])
avgtheta,avgpath,avgloss = linear_gd(avgX,y24,1e-4,10000,[1,1,15])
hessian_eigenvalues = np.linalg.eigvalsh(2/len(y21)*X21.T@X21)
first_residual = X21 @ np.array([1.,15.])-y21
initial_gradient = (2/len(y21))*X21.T@first_residual

batch_runs = []
for batch_size in [20,5,1]:
    rng = np.random.default_rng(42)
    theta = np.array([1.,15.])
    records = []
    for epoch in range(1,101):
        order = rng.permutation(len(y21))
        for start in range(0,len(y21),batch_size):
            idx=order[start:start+batch_size]
            residual=X21[idx]@theta-y21[idx]
            theta-=1e-4*(2/len(idx))*X21[idx].T@residual
            records.append({"epoch":epoch,"update":len(records)+1,
                "batch_mse_after_update":float(mse(X21[idx]@theta,y21[idx])),
                "full_train_mse_after_update":float(mse(X21@theta,y21)),
                "parameters":theta.tolist()})
    batch_runs.append({"batch_size":batch_size,"epochs":100,"updates":len(records),
        "train_mse":float(mse(X21@theta,y21)),"parameters":theta.tolist(),
        "first_epoch":records[:20//batch_size],
        "min_batch_loss":min(r["batch_mse_after_update"] for r in records),
        "min_full_train_loss":min(r["full_train_mse_after_update"] for r in records)})

env.update(x1_train=x24,x2_train=avg24,y_train=y24,
           x1_val=xv,x2_val=avgv,y_val=yv)
cell42="".join(book["cells"][41]["source"]).split("# --- 視覺化訓練過程 ---")[0]
env["best_value"] = float("inf")
env["best_state"] = None
env["snapshots"] = {}
capture = """
    if loss_val < best_value:
        best_value = float(loss_val)
        best_epoch = epoch
        best_state = [p.copy() for p in (W,b,Wp,bp)]
    if epoch in (1,23,24,100,500):
        snapshots[epoch] = {
          "train_mse": float(loss), "validation_mse": float(loss_val),
          "validation_predictions": y_pred_val.ravel().tolist(),
          "this_class_prediction": float(nn_forward(np.array([[84.],[3388/84]]),W,b,Wp,bp)[0].item())
        }
"""
cell42=cell42.replace("    loss_val_history.append(loss_val)", "    loss_val_history.append(loss_val)\n"+capture)
with contextlib.redirect_stdout(io.StringIO()):
    exec(cell42,env)
best_state=env["best_state"]
best_epoch=int(env["best_epoch"])
hist_train=np.asarray(env["loss_history"])
hist_val=np.asarray(env["loss_val_history"])
snapshots=env["snapshots"]
best_pred=env["nn_forward"](np.vstack([xv,avgv]),*best_state)[0].ravel()
best_train=env["nn_forward"](np.vstack([x24,avg24]),*best_state)[0].ravel()
test_X=np.array([[84.],[3388/84]])
best_test=float(env["nn_forward"](test_X,*best_state)[0].item())
np.savez(ASSETS/"best-model.npz",W=best_state[0],b=best_state[1],Wp=best_state[2],bp=best_state[3],epoch=best_epoch)

with contextlib.redirect_stdout(io.StringIO()):
    exec("".join(book["cells"][39]["source"]),env)
p1000=env["nn_forward"](np.vstack([xv,avgv]),env["W"],env["b"],env["Wp"],env["bp"])[0].ravel()
t1000=float(env["nn_forward"](test_X,env["W"],env["b"],env["Wp"],env["bp"])[0].item())
train1000=float(env["loss_history"][-1])

floor_residual=np.zeros(len(y24))
groups=[]
for p in np.unique(x24):
    mask=x24==p
    groupmean=y24[mask].mean()
    floor_residual[mask]=groupmean-y24[mask]
    if mask.sum()>1:groups.append({"pages":int(p),"durations":y24[mask].tolist(),"best_single_output":float(groupmean),"squared_errors":((groupmean-y24[mask])**2).tolist()})

results={
 "source_notebook":"sources/code/genai-ml2025-basicml.ipynb",
 "run_method":"NumPy CPU; data/functions from official cells. Fixed-seed Adam executes cells 40/42 with original equations and adds best-parameter copies.",
 "numpy_version":np.__version__,
 "dataset":{k:v.tolist() for k,v in data.items()},
 "split":{"training":"2021:20 rows or 2024:18 rows","validation":"2025 lectures 0–4:5 rows","test":"lecture 5:84 pages,3388 words,107 minutes excluding break and Colab demonstration (official notebook cell44)"},
 "grid":{"w_count":100,"b_count":300,"w_range":[0,3],"b_range":[0,20],"best_w":float(wgrid[wi]),"best_b":float(bgrid[bi]),"train_mse":float(grid[bi,wi])},
 "linear":[summarize_linear(ols21,X21,y21,V,"2021 exact least squares"),
  summarize_linear(gd21,X21,y21,V,"2021 GD lr=0.0001,10000 updates"),
  summarize_linear(ols24,X24,y24,V,"2024 exact least squares"),
  summarize_linear(gd24,X24,y24,V,"2024 GD lr=0.0001,10000 updates"),
  summarize_linear(rawtheta,rawX,y24,rawV,"2024 pages+total words GD lr=1e-7,10000 updates"),
  summarize_linear(avgtheta,avgX,y24,avgV,"2024 pages+words per page GD lr=0.0001,10000 updates")],
 "gradient":{"start":[1,15],"initial_train_mse":float(loss21[0]),"initial_gradient":initial_gradient.tolist(),
 "lr_1e4_first_two":path21[:3].tolist(),
 "hessian_eigenvalues":hessian_eigenvalues.tolist(),"fixed_lr_upper_bound_for_this_quadratic":float(2/hessian_eigenvalues[-1]),
 "snapshots":[{"update":i,"parameters":path21[i].tolist(),"train_mse":float(loss21[i])} for i in [0,1,2,100,1000,10000]]},
 "mini_batch":{"seed":42,"learning_rate":0.0001,"runs":batch_runs},
 "page_only_irreducible_training_mse":{"definition":"Minimum training MSE of any deterministic function using only page count, obtained by the mean duration for each identical page count.","mse":float(np.mean(floor_residual**2)),"duplicate_groups":groups},
 "neural_network":{"architecture":"2-100-1 ReLU,401 parameters","seed":42,"optimizer":"Adam","learning_rate":0.01,
  "validation_selected_epoch":best_epoch,"zero_based_list_index":int(np.argmin(hist_val)),
  "best":{"train_mse":float(mse(best_train,y24)),"validation_mse":float(mse(best_pred,yv)),
    "validation_predictions":best_pred.tolist(),"this_class_prediction":best_test,"this_class_absolute_error":abs(best_test-107)},
  "snapshots":snapshots,
  "epoch1000":{"train_mse":train1000,"validation_mse":float(mse(p1000,yv)),"validation_predictions":p1000.tolist(),"this_class_prediction":t1000},
  "history_500":{"train_mse":hist_train.tolist(),"validation_mse":hist_val.tolist()},
  "saved_best_model":"assets/experiments/ml-basics2025/best-model.npz"},
 "version_notes":["PDF p21 labels b=4.85; notebook grid prints 4.88. Reproduction uses exact grid b=4.882943...",
  "PDF p46 lecture4 duration is105, downloaded notebook duration_2025[-1] is120; theory-slide MSE and notebook MSE therefore belong to their own displayed data and execution.",
  "Notebook cell42 list.index is zero-based; index23 corresponds to update24. This reproduction labels updates starting at1.",
  "Notebook cell44 saved output -818.27453426 differs from fresh fixed-seed inference; this reproduction uses explicitly saved parameter states."]
}
OUT.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"output":str(OUT),"grid":results["grid"],"linear":results["linear"],"gradient":results["gradient"],"floor":results["page_only_irreducible_training_mse"],"best":results["neural_network"]["best"],"best_epoch":best_epoch,"index":int(np.argmin(hist_val)),"snapshots":snapshots,"epoch1000":results["neural_network"]["epoch1000"]},ensure_ascii=False))
