"""Small pointer network, polygon metrics, and pointer-generator gradients.

Run with Python + numpy + torch + matplotlib. All numbers use float64.
The 2D tanh RNN is a lesson construction; the original Ptr-Net uses LSTMs.
"""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/pointer-network-2017"
FIG = ROOT / "assets/figures/pointer-network-2017"
DTYPE = torch.float64
torch.set_num_threads(2)
POINTS = np.array([[0., 0.], [1., 0.], [.35, .3], [.2, 1.]])
TARGETS = [1, 2, 4, 0]  # lowest index, CCW; close only when drawing; 0 is END
WEIGHTS = {
    "A": [[.3, -.2], [.1, .4]], "B": [[.2, .1], [-.1, .3]],
    "be": [.05, -.02], "C": [[.25, .15], [-.2, .3]],
    "D": [[.1, -.15], [.2, .2]], "bd": [-.03, .04],
    "Wh": [[.4, -.1], [.2, .3]], "Wz": [[-.2, .25], [.15, .1]],
    "v": [.6, -.4]
}


class TinyPointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.params = nn.ParameterDict({
            key: nn.Parameter(torch.tensor(value, dtype=DTYPE))
            for key, value in WEIGHTS.items()
        })

    def encode(self, points):
        source = torch.cat([torch.tensor([[-1., -1.]], dtype=DTYPE), points])
        state = torch.zeros(2, dtype=DTYPE)
        states = []
        for point in source:
            state = torch.tanh(self.params["A"] @ point
                               + self.params["B"] @ state + self.params["be"])
            states.append(state)
        return source, torch.stack(states)

    def forward(self, points, targets):
        source, encoded = self.encode(points)
        state = encoded[-1]
        previous_point = torch.tensor([-1., 1.], dtype=DTYPE)  # BOS
        logits, decoder_states = [], []
        for target in targets:
            state = torch.tanh(self.params["C"] @ previous_point
                               + self.params["D"] @ state + self.params["bd"])
            score = torch.tanh(encoded @ self.params["Wh"].T
                               + self.params["Wz"] @ state) @ self.params["v"]
            logits.append(score)
            decoder_states.append(state)
            previous_point = source[target]  # teacher forcing
        return torch.stack(logits), encoded, torch.stack(decoder_states)


def pointer_step():
    model = TinyPointer()
    points = torch.tensor(POINTS, dtype=DTYPE)
    logits, encoded, states = model(points, TARGETS)
    logits.retain_grad()
    labels = torch.tensor(TARGETS, dtype=torch.long)
    loss = F.cross_entropy(logits, labels, reduction="mean")
    loss.backward()
    before = {k: v.detach().numpy().copy() for k, v in model.params.items()}
    gradients = {k: v.grad.detach().numpy().copy() for k, v in model.params.items()}
    key_part = before["Wh"] @ encoded.detach().numpy()[1]
    query_part = before["Wz"] @ states.detach().numpy()[0]
    attention_hidden = np.tanh(key_part + query_part)
    step = .5
    with torch.no_grad():
        for parameter in model.parameters():
            parameter -= step * parameter.grad
        next_logits, next_encoded, next_states = model(points, TARGETS)
        next_loss = F.cross_entropy(next_logits, labels, reduction="mean")
        extended = torch.tensor(np.vstack([
            POINTS, [.8, .8], [.55, .1], [.1, .55]
        ]), dtype=DTYPE)
        larger_logits, _, _ = model(extended, [1])
    return {
        "points": POINTS.tolist(), "end_vector": [-1., -1.], "bos_vector": [-1., 1.],
        "target_indices": TARGETS, "parameter_count": sum(p.numel() for p in model.parameters()),
        "weights_before": {k: v.tolist() for k, v in before.items()},
        "encoded_before": encoded.detach().tolist(),
        "decoder_states_before": states.detach().tolist(),
        "first_step_point1_detail": {
            "key_part": key_part.tolist(), "query_part": query_part.tolist(),
            "sum": (key_part+query_part).tolist(),
            "tanh": attention_hidden.tolist(),
            "score": float(before["v"] @ attention_hidden)},
        "logits_before": logits.detach().tolist(),
        "probabilities_before": logits.detach().softmax(dim=1).tolist(),
        "token_losses_before": F.cross_entropy(logits.detach(), labels, reduction="none").tolist(),
        "mean_loss_before": loss.item(),
        "logit_gradient": logits.grad.tolist(),
        "parameter_gradients": {k: v.tolist() for k, v in gradients.items()},
        "gradient_l2": float(np.sqrt(sum(np.sum(g*g) for g in gradients.values()))),
        "learning_rate": step,
        "weights_after": {k: v.detach().tolist() for k, v in model.params.items()},
        "logits_after": next_logits.tolist(),
        "probabilities_after": next_logits.softmax(dim=1).tolist(),
        "mean_loss_after": next_loss.item(),
        "four_point_output_shape": list(next_logits.shape),
        "seven_point_output_shape": list(larger_logits.shape),
        "seven_point_first_distribution": larger_logits.softmax(dim=1)[0].tolist()
    }


def polygon_area(points):
    x, y = np.asarray(points).T
    return float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def geometry_examples():
    examples = []
    square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    for delta in [.02, .002, .0002]:
        true_hull = np.array([[0., 0.], [1., 0.], [1.+delta, .5], [1., 1.], [0., 1.]])
        exact, predicted = polygon_area(true_hull), polygon_area(square)
        examples.append({"delta": delta, "true_area": exact, "predicted_area": predicted,
                         "area_coverage_percent": 100*predicted/exact,
                         "exact_polygon_correct": False})
    return {"examples": examples, "four_point_hull_area": polygon_area(POINTS[[0, 1, 3]])}


def generator_head(target_index=0):
    # Extended vocabulary [A,B,C,Z]; source positions [A,Z,A].
    attention_logits = torch.log(torch.tensor([.2, .5, .3], dtype=DTYPE)).requires_grad_()
    vocab_logits = torch.log(torch.tensor([.1, .6, .3], dtype=DTYPE)).requires_grad_()
    gate_logit = torch.tensor(np.log(.4/.6), dtype=DTYPE, requires_grad=True)

    def distribution(a_logits, v_logits, s):
        a, v, g = a_logits.softmax(0), v_logits.softmax(0), s.sigmoid()
        copy = torch.stack([a[0]+a[2], a.new_zeros(()), a.new_zeros(()), a[1]])
        vocab = torch.cat([v, v.new_zeros(1)])
        return g*vocab + (1-g)*copy, a, v, g, copy

    final, a, v, gate, copy = distribution(attention_logits, vocab_logits, gate_logit)
    loss = -final[target_index].log()
    loss.backward()
    eta = .5
    with torch.no_grad():
        final_after, a_after, v_after, gate_after, _ = distribution(
            attention_logits-eta*attention_logits.grad,
            vocab_logits-eta*vocab_logits.grad,
            gate_logit-eta*gate_logit.grad)
        gate_only = (gate_logit-eta*gate_logit.grad).sigmoid()
        full_vocab = torch.cat([v, v.new_zeros(1)])
        gate_only_final = gate_only*full_vocab + (1-gate_only)*copy
    return {
        "target": ["A", "B", "C", "Z"][target_index],
        "source_tokens": ["A", "Z", "A"], "extended_vocabulary": ["A", "B", "C", "Z"],
        "attention": a.detach().tolist(), "vocab": v.detach().tolist(),
        "gate": gate.item(), "copy_distribution": copy.detach().tolist(),
        "final_distribution": final.detach().tolist(), "loss": loss.item(),
        "gate_logit_gradient": gate_logit.grad.item(),
        "attention_logit_gradient": attention_logits.grad.tolist(),
        "vocab_logit_gradient": vocab_logits.grad.tolist(),
        "learning_rate": eta,
        "gate_only_after": gate_only.item(),
        "gate_only_target_probability": gate_only_final[target_index].item(),
        "gate_only_loss_after": -gate_only_final[target_index].log().item(),
        "all_heads_after": {
            "attention": a_after.tolist(), "vocab": v_after.tolist(), "gate": gate_after.item(),
            "distribution": final_after.tolist(), "loss": -final_after[target_index].log().item()
        }
    }


def coverage_examples():
    attentions = np.array([[.2, .5, .3], [.1, .2, .7], [.05, .05, .9]])
    previous = np.zeros(3)
    rows = []
    for t, attention in enumerate(attentions, start=1):
        logits = torch.log(torch.tensor(attention, dtype=DTYPE)).requires_grad_()
        distribution = logits.softmax(0)
        past = torch.tensor(previous, dtype=DTYPE)
        penalty = torch.minimum(distribution, past).sum()
        penalty.backward()
        rows.append({"step": t, "attention": attention.tolist(),
                     "coverage_before": previous.tolist(), "penalty": penalty.item(),
                     "attention_logit_gradient": logits.grad.tolist()})
        previous = previous + attention
    return {"steps": rows, "sum_penalty": sum(r["penalty"] for r in rows),
            "mean_penalty": sum(r["penalty"] for r in rows)/len(rows)}


def save_figure(fig, name):
    path = FIG / f"{name}.webp"
    fig.savefig(path, dpi=150, pil_kwargs={"quality": 93})
    plt.close(fig)
    return str(path.relative_to(ROOT)).replace("\\", "/")


def figures(results):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    paths = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    hull = POINTS[[0, 1, 3, 0]]
    axes[0].fill(hull[:, 0], hull[:, 1], color="#dceee8")
    axes[0].plot(hull[:, 0], hull[:, 1], color="#06755e", linewidth=2)
    axes[0].scatter(POINTS[:, 0], POINTS[:, 1], s=70, color="#245c86")
    for i, (x, y) in enumerate(POINTS, 1):
        axes[0].annotate(f"{i}: ({x:g}, {y:g})", (x, y), xytext=(5, 7), textcoords="offset points")
    axes[0].set(xlim=(-.12, 1.3), ylim=(-.14, 1.2), aspect="equal",
                title="Four inputs; target indices 1, 2, 4, END", xlabel="x", ylabel="y")
    p = np.array(results["pointer"]["probabilities_before"])
    im = axes[1].imshow(p, cmap="YlGnBu", vmin=.15, vmax=.25, aspect="auto")
    for i in range(4):
        for j in range(5):
            axes[1].text(j, i, f"{p[i,j]:.4f}", ha="center", va="center", fontsize=9)
    axes[1].set(xticks=range(5), xticklabels=["END", "1", "2", "3", "4"],
                yticks=range(4), yticklabels=["t=1 / gold 1", "t=2 / gold 2",
                                            "t=3 / gold 4", "t=4 / gold END"],
                title="Before one update: every row sums to 1", xlabel="Candidate input index")
    fig.colorbar(im, ax=axes[1], shrink=.75)
    paths.append(save_figure(fig, "hull-and-pointer"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    before = np.array(results["pointer"]["probabilities_before"])
    after = np.array(results["pointer"]["probabilities_after"])
    inds = np.arange(4)
    axes[0].bar(inds-.18, before[inds, TARGETS], width=.36, label="Before", color="#96b7cc")
    axes[0].bar(inds+.18, after[inds, TARGETS], width=.36, label="After SGD", color="#06755e")
    axes[0].set(xticks=inds, xticklabels=["1", "2", "4", "END"], ylabel="Gold probability",
                xlabel="Teacher-forced target", title="30 parameters updated together", ylim=(0, .27))
    axes[0].legend()
    vals = [results["pointer"]["mean_loss_before"], results["pointer"]["mean_loss_after"]]
    axes[1].bar(["Before", "After"], vals, color=["#96b7cc", "#06755e"])
    for i, val in enumerate(vals):
        axes[1].text(i, val+.025, f"{val:.8f}", ha="center")
    axes[1].set(ylabel="Mean cross-entropy (natural log)", title="The same four gold steps",
                ylim=(0, max(vals)*1.16))
    paths.append(save_figure(fig, "one-pointer-update"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [0., 0.]])
    true = np.array([[0., 0.], [1., 0.], [1.002, .5], [1., 1.], [0., 1.], [0., 0.]])
    for ax in axes:
        ax.fill(true[:, 0], true[:, 1], alpha=.15, color="#e29434")
        ax.plot(true[:, 0], true[:, 1], color="#c67516", linewidth=2, label="True: five vertices")
        ax.plot(square[:, 0], square[:, 1], "--", color="#245c86", linewidth=2, label="Predicted: four vertices")
        ax.scatter([1.002], [.5], s=35, color="#c67516")
    axes[0].set(xlim=(-.08,1.08), ylim=(-.08,1.08), aspect="equal",
                title="99.9001% area coverage; one vertex omitted")
    axes[0].legend(loc="lower left", fontsize=9)
    axes[1].set(xlim=(.9994,1.0025), ylim=(.2,.8),
                title="Magnified x scale near the right edge", xlabel="x (zoomed)", ylabel="y")
    axes[1].annotate("Omitted point (1.002, 0.5)", (1.002,.5), xytext=(.9995,.72),
                     arrowprops={"arrowstyle":"->"}, fontsize=10)
    paths.append(save_figure(fig, "area-versus-exact-polygon"))

    data = results["generator"]["A"]
    final = np.array(data["final_distribution"])
    copy = np.array(data["copy_distribution"])*.6
    vocab = np.array([.1,.6,.3,0.])*.4
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    x = np.arange(4)
    axes[0].bar(x, vocab, label="0.4 x vocabulary", color="#06755e")
    axes[0].bar(x, copy, bottom=vocab, label="0.6 x copy", color="#478cc3")
    for i, value in enumerate(final):
        axes[0].text(i, value+.015, f"{value:.2f}", ha="center")
    axes[0].set(xticks=x, xticklabels=["A","B","C","Z"], ylim=(0,.44),
                title="Merge source positions that contain the same word", ylabel="Final probability")
    axes[0].legend(fontsize=9)
    names = ["A","B","Z"]
    grads = [results["generator"][key]["gate_logit_gradient"] for key in names]
    axes[1].bar(names, grads, color=["#478cc3","#c67516","#478cc3"])
    axes[1].axhline(0,color="#555",linewidth=.8)
    for i, value in enumerate(grads):
        axes[1].text(i, value + (.025 if value>=0 else -.065), f"{value:.6f}", ha="center")
    axes[1].set(ylim=(-.75,.52), title="Which way should the generate gate move?",
                xlabel="Gold word", ylabel="d(-log P(gold)) / d(gate logit)")
    paths.append(save_figure(fig, "copy-mixture-and-gate"))

    rows = results["coverage"]["steps"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, row in zip(axes, rows):
        x = np.arange(3); a = np.array(row["attention"]); c = np.array(row["coverage_before"])
        ax.bar(x-.18,c,width=.36,color="#b7c7cc",label="Previous coverage")
        ax.bar(x+.18,a,width=.36,color="#478cc3",label="Current attention")
        ax.scatter(x,np.minimum(a,c),marker="_",s=180,color="#c67516",linewidths=3,label="min(a, c)")
        ax.set(xticks=x,xticklabels=["position 1","position 2","position 3"],
               title=f"t={row['step']}: overlap={row['penalty']:.1f}",ylim=(0,1.2))
    axes[0].legend(fontsize=8)
    paths.append(save_figure(fig, "coverage-history"))
    return paths


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {"pointer": pointer_step(), "geometry": geometry_examples(),
               "generator": {name: generator_head(index) for name,index in [("A",0),("B",1),("Z",3)]},
               "coverage": coverage_examples()}
    results["figures"] = figures(results)
    results["runtime"] = {"torch":torch.__version__,"numpy":np.__version__,"dtype":"float64","device":"cpu"}
    (OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
