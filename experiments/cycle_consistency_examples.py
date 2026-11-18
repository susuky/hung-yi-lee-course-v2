"""Numerical teaching examples for the CycleGAN lesson."""
from pathlib import Path
import itertools
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/cycle-consistency"
FIG = ROOT / "assets/diagrams/cycle-consistency"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)

X = np.array([-2., -1., 1., 2.])
Y = np.array([8., 9., 11., 12.])
rows = []
for perm in itertools.permutations(range(4)):
    forward = dict(zip(X, Y[list(perm)]))
    backward = {v: k for k, v in forward.items()}
    gx = np.array([forward[x] for x in X])
    fy = np.array([backward[y] for y in Y])
    rows.append({
        "permutation": list(perm),
        "G_of_X": gx.tolist(),
        "cycle_X_mae": float(np.mean([abs(backward[forward[x]] - x) for x in X])),
        "cycle_Y_mae": float(np.mean([abs(forward[backward[y]] - y) for y in Y])),
        "forward_distribution_W1": float(np.mean(abs(np.sort(gx) - Y))),
        "reverse_distribution_W1": float(np.mean(abs(np.sort(fy) - X))),
        "error_against_chosen_order_preserving_mapping": float(np.mean(abs(gx - (X + 10)))),
    })
permutations = {
    "X": X.tolist(), "Y": Y.tolist(), "mass_per_point": .25,
    "number_of_bijections": len(rows),
    "zero_cycle_and_distribution_match": sum(
        r["cycle_X_mae"] == r["cycle_Y_mae"] ==
        r["forward_distribution_W1"] == r["reverse_distribution_W1"] == 0
        for r in rows),
    "matches_chosen_order_preserving_mapping": sum(
        r["error_against_chosen_order_preserving_mapping"] == 0 for r in rows),
    "ordered": rows[0], "reversed": rows[-1], "all_mappings": rows,
}
random_pairs = {
    "target_mean": float(Y.mean()), "target_variance": float(Y.var()),
    "predictions": [{"prediction": u, "expected_squared_error": float(np.mean((u-Y)**2))}
                    for u in [8., 9., 10., 11., 12.]],
}
collapse = {
    "G_constant": 10., "F_constant": 0.,
    "cycle_X_mae": float(np.mean(abs(X))),
    "cycle_Y_mae": float(np.mean(abs(Y-10))),
    "forward_distribution_W1": float(np.mean(abs(Y-10))),
    "reverse_distribution_W1": float(np.mean(abs(X))),
}
mse = lambda v, target: float(np.mean((np.asarray(v)-target)**2))
mae = lambda a, b: float(np.mean(abs(np.asarray(a)-np.asarray(b))))
scores = {"DY_real": [.9,.8], "DY_fake": [.2,.4],
          "DX_real": [.7,.9], "DX_fake": [.3,.1]}
x, rec_x = [.1,.3,.5], [.2,.4,.6]
y, rec_y = [.2,.5,.8], [.4,.7,1.]
g_y, f_x = [.25,.55,.85], [.18,.38,.58]
losses = {
    "scores": scores,
    "x": x, "F_G_x": rec_x, "y": y, "G_F_y": rec_y,
    "G_y_identity": g_y, "F_x_identity": f_x,
    "DY": .5*(mse(scores["DY_real"],1)+mse(scores["DY_fake"],0)),
    "DX": .5*(mse(scores["DX_real"],1)+mse(scores["DX_fake"],0)),
    "G_adversarial": mse(scores["DY_fake"],1),
    "F_adversarial": mse(scores["DX_fake"],1),
    "cycle_X": mae(x,rec_x), "cycle_Y": mae(y,rec_y),
    "identity_Y": mae(y,g_y), "identity_X": mae(x,f_x),
    "lambda_cycle_X": 10., "lambda_cycle_Y": 10.,
    "identity_ratio": .5, "identity_coefficient_each": 5.,
}
losses["generators_total"] = (
    losses["G_adversarial"] + losses["F_adversarial"]
    + 10*(losses["cycle_X"] + losses["cycle_Y"])
    + 5*(losses["identity_Y"] + losses["identity_X"]))

params = torch.tensor([1.2,.3,.8,-.1], requires_grad=True)
def cycles(p, detach_middle=False):
    a,b,c,d = p
    gx = a*2+b
    fy = c*3+d
    if detach_middle:
        gx,fy = gx.detach(),fy.detach()
    rx,ry = c*gx+d, a*fy+b
    return rx,ry,torch.abs(rx-2)+torch.abs(ry-3)

rx,ry,cyc = cycles(params)
cyc.backward()
grad = params.grad.detach().clone()
updated = (params.detach()-.001*grad)
new_rx,new_ry,new_loss = cycles(updated)
detached = params.detach().clone().requires_grad_(True)
_,_,cut_loss = cycles(detached, True)
cut_loss.backward()
gradient = {
    "definition": "G(x)=a*x+b, F(y)=c*y+d; x=2, y=3; sum of two absolute reconstruction errors",
    "parameter_order": ["a","b","c","d"], "before": params.detach().tolist(),
    "G_x": 2.7, "F_y": 2.3,
    "reconstruction_X": float(rx.detach()), "reconstruction_Y": float(ry.detach()),
    "cycle_loss_before": float(cyc.detach()), "gradient": grad.tolist(),
    "gradient_with_both_middle_tensors_detached": detached.grad.tolist(),
    "learning_rate": .001, "after_one_sgd_step": updated.tolist(),
    "new_reconstruction_X": float(new_rx), "new_reconstruction_Y": float(new_ry),
    "cycle_loss_after": float(new_loss),
}
# One forward cycle isolates which G gradients disappear under detach.
forward_params = params.detach().clone().requires_grad_(True)
a,b,c,d = forward_params
torch.abs(c*(a*2+b).detach()+d-2).backward()
gradient["forward_cycle_detached_gradient"] = forward_params.grad.tolist()
gradient["forward_cycle_full_gradient_analytic"] = [1.6,.8,2.7,1.]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
colors = ["#21618c","#148f77","#b9770e","#a93226"]
for ax, perm, title in zip(axes, [[0,1,2,3],[3,2,1,0]],
                          ["G(x) = x + 10", "G(x) = 10 - x"]):
    for i in range(4):
        ax.scatter(.1,3-i,s=120,color=colors[i],zorder=3)
        ax.scatter(.9,3-i,s=120,color="#d5d8dc",edgecolor="#566573",zorder=3)
        ax.text(.02,3-i,str(int(X[i])),ha="right",va="center",fontsize=13)
        ax.text(.98,3-i,str(int(Y[i])),ha="left",va="center",fontsize=13)
        ax.annotate("",xy=(.86,3-perm[i]),xytext=(.14,3-i),
                    arrowprops=dict(arrowstyle="->",color=colors[i],lw=2,alpha=.85))
    ax.text(.1,3.55,"Domain X",ha="center",fontsize=12)
    ax.text(.9,3.55,"Domain Y",ha="center",fontsize=12)
    ax.set_title(title,fontsize=16,pad=20)
    ax.text(.5,-.7,"Cycle MAE = 0 in both directions\nOutput W1 = 0 in both directions",
            ha="center",va="center",fontsize=12)
    ax.set(xlim=(-.15,1.15),ylim=(-1.15,3.9))
    ax.axis("off")
fig.savefig(FIG/"equally-valid-mappings.png",dpi=170,facecolor="white")
plt.close(fig)

result = {"settings":{"dtype":"float64","device":"cpu","torch":torch.__version__},
          "random_unpaired_squared_loss":random_pairs,
          "bijection_enumeration":permutations,
          "constant_collapse":collapse,
          "one_batch_lsgan_cycle_identity":losses,
          "cycle_gradient_and_one_step":gradient,
          "text_reconstruction_example":{"correct_token_probabilities":[.7,.5,.8], "mean_negative_log_likelihood":float(-np.log([.7,.5,.8]).mean())},
          "figure":"assets/diagrams/cycle-consistency/equally-valid-mappings.png"}
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k!="bijection_enumeration"},ensure_ascii=False,indent=2))
print(json.dumps({"bijections":len(rows),"zero_cycle_and_distribution_match":permutations["zero_cycle_and_distribution_match"],
                  "ordered_error":rows[0]["error_against_chosen_order_preserving_mapping"],
                  "reversed_error":rows[-1]["error_against_chosen_order_preserving_mapping"]}))
