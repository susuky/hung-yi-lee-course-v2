"""Reproduce the ML2022 HW13 lesson's model budgets, KD example and pruning curve.

Run from the project root:
    .qa/torch-env/Scripts/python.exe experiments/ml2022_hw13_local.py
The validation subset and the teacher come from the official 2022 archive.
"""
from __future__ import annotations
import ast
import copy
import json
import platform
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import prune
import ml2023_hw13_models as M

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/ml2022-hw13"
MANIFEST = ROOT / "sources/notes/ml2022-hw13-data-acquisition-20261113.json"
NOTEBOOK = ROOT / "sources/notebooks/ml2022-hw13-official.ipynb"

def official_definitions():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    scope = {"torch": torch, "nn": nn, "__name__": "hw13_2022_source"}
    for cell in (16, 19):
        source = "".join(nb["cells"][cell]["source"])
        nodes = [n for n in ast.parse(source).body
                 if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]),
                     str(NOTEBOOK) + f":cell{cell}", "exec"), scope)
    return scope

OFFICIAL = official_definitions()

class DWStudent(nn.Module):
    """Keep the starter's spatial schedule; factor its last three convolutions."""
    def __init__(self, channels=(32, 32, 64, 100)):
        super().__init__()
        a, b, c, d = channels
        dw = OFFICIAL["dwpw_conv"]
        self.cnn = nn.Sequential(
            nn.Conv2d(3, a, 3), nn.BatchNorm2d(a), nn.ReLU(),
            dw(a, b, 3), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2),
            dw(b, c, 3), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2),
            dw(c, d, 3), nn.BatchNorm2d(d), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)))
        self.fc = nn.Linear(d, 11)

    def forward(self, x):
        return self.fc(self.cnn(x).flatten(1))

def teacher_2022():
    # The official 2022 notebook uses torchvision v0.10.0's ResNet18 definition.
    path = ROOT / "sources/code/ml2023-hw13-torchvision-v0.10.0-resnet.py"
    names = {"conv3x3", "conv1x1", "BasicBlock", "Bottleneck", "ResNet"}
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    scope = dict(M.__dict__)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    model = scope["ResNet"](scope["BasicBlock"], [2, 2, 2, 2], num_classes=11)
    state = torch.load(ROOT / "sources/data/ml2022-hw13/resnet18_teacher.ckpt",
                       map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)

def loss_fn_kd(student_logits, labels, teacher_logits, alpha=0.5, temperature=1.0):
    hard = F.cross_entropy(student_logits, labels)
    soft = F.kl_div(F.log_softmax(student_logits / temperature, dim=1),
                    F.softmax(teacher_logits / temperature, dim=1),
                    reduction="batchmean")
    return (1 - alpha) * hard + alpha * temperature**2 * soft

def kd_example():
    student = torch.tensor([[2.0, 0.0, -1.0], [0.5, 1.0, -0.5]])
    teacher = torch.tensor([[3.0, 1.0, 0.0], [1.0, 2.0, -1.0]])
    labels = torch.tensor([0, 1])
    rows = []
    for temperature in (1.0, 4.0):
        ps = F.softmax(student / temperature, dim=1)
        pt = F.softmax(teacher / temperature, dim=1)
        kl_teacher_student = F.kl_div(ps.log(), pt, reduction="batchmean")
        kl_student_teacher = F.kl_div(pt.log(), ps, reduction="batchmean")
        rows.append({
            "temperature": temperature, "alpha": 0.5,
            "teacher_probabilities": pt.tolist(), "student_probabilities": ps.tolist(),
            "hard_ce": F.cross_entropy(student, labels).item(),
            "kl_teacher_student": kl_teacher_student.item(),
            "kl_student_teacher": kl_student_teacher.item(),
            "scaled_soft": (temperature**2 * kl_teacher_student).item(),
            "loss": loss_fn_kd(student, labels, teacher, 0.5, temperature).item()})
    return {"student_logits": student.tolist(), "teacher_logits": teacher.tolist(),
            "labels": labels.tolist(), "results": rows,
            "single_example_prediction_list": student[:1].argmax(dim=-1).tolist()}

@torch.inference_mode()
def evaluate(model, x, y):
    logits = torch.cat([model(batch) for batch in x.split(20)])
    prediction = logits.argmax(dim=1)
    correct = int((prediction == y).sum())
    return {
        "count": len(y), "correct": correct, "accuracy": correct / len(y),
        "cross_entropy": F.cross_entropy(logits, y).item(),
        "predictions": prediction.tolist(),
        "per_class_correct": [int(((prediction == y) & (y == k)).sum()) for k in range(11)]
    }

def prune_copy(teacher, ratio):
    model = copy.deepcopy(teacher)
    if ratio:
        for layer in model.modules():
            if isinstance(layer, nn.Conv2d):
                prune.l1_unstructured(layer, name="weight", amount=ratio)
    return model.eval()

def mask_stats(model):
    rows = []
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Conv2d):
            mask = getattr(layer, "weight_mask", None)
            rows.append({"layer": name, "shape": list(layer.weight.shape),
                         "eligible_weights": layer.weight.numel(),
                         "masked_weights": int((mask == 0).sum()) if mask is not None else 0})
    eligible = sum(r["eligible_weights"] for r in rows)
    masked = sum(r["masked_weights"] for r in rows)
    return {"eligible_weights": eligible, "masked_weights": masked,
            "masked_fraction_of_conv_weights": masked / eligible,
            "registered_parameters": M.parameter_count(model), "layers": rows}

def saved_official_history():
    # These are cell 27's saved outputs in the downloaded original Colab.
    return {
        "source": "sources/notebooks/ml2022-hw13-official.ipynb",
        "source_cell": 27, "origin": "official saved notebook output",
        "epochs": list(range(1, 11)),
        "train_loss": [1.96928, 1.80375, 1.70950, 1.64602, 1.58718, 1.54489, 1.51102, 1.47462, 1.44954, 1.42505],
        "train_accuracy": [.32708, .38324, .41891, .43777, .46615, .47882, .49311, .50841, .50740, .51551],
        "validation_loss": [1.86290, 1.75821, 1.70542, 1.64029, 1.63266, 1.64561, 1.53390, 1.53192, 1.48030, 1.51466],
        "validation_accuracy": [.34781, .37726, .41020, .43819, .44198, .44694, .46093, .46297, .50845, .50583],
        "best_epoch_one_based": 9
    }

def figures(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False})
    target = ROOT / "assets/figures"
    target.mkdir(parents=True, exist_ok=True)

    rows = results["pruning"]["ratios"]
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    xs = [r["ratio"] * 100 for r in rows]
    ys = [r["metrics"]["accuracy"] * 100 for r in rows]
    ax.plot(xs, ys, marker="o", linewidth=2.4, color="#176b5a")
    for x, y, row in zip(xs, ys, rows):
        ax.annotate(f'{row["metrics"]["correct"]}/220', (x, y),
                    xytext=(0, 9), textcoords="offset points", ha="center")
    ax.set(xlabel="Conv2d weight pruning ratio (%)", ylabel="Validation accuracy (%)",
           title="2022 teacher: independent L1 masks, 220 validation images",
           ylim=(0, 104), xticks=xs)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(target / "ml2022-hw13-pruning-curve.svg")
    fig.savefig(target / "ml2022-hw13-pruning-curve.png", dpi=160)
    plt.close(fig)

    hist = results["official_history"]
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    ax.plot(hist["epochs"], [x * 100 for x in hist["train_accuracy"]],
            marker="o", label="Training", color="#b46621")
    ax.plot(hist["epochs"], [x * 100 for x in hist["validation_accuracy"]],
            marker="s", label="Validation", color="#176b5a")
    ax.scatter([9], [50.845], s=130, facecolors="none", edgecolors="#172b4d", linewidths=2)
    ax.annotate("Saved best: epoch 9 (50.845%)", (9, 50.845),
                xytext=(4.0, 55), arrowprops={"arrowstyle": "->", "color": "#172b4d"})
    ax.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Official 2022 Colab: saved CE training run",
           xticks=list(range(1, 11)), ylim=(28, 59))
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=.2)
    fig.savefig(target / "ml2022-hw13-official-training.svg")
    fig.savefig(target / "ml2022-hw13-official-training.png", dpi=160)
    plt.close(fig)

def main():
    torch.set_num_threads(4)
    torch.manual_seed(202213)
    OUT.mkdir(parents=True, exist_ok=True)
    models = {
        "official_dense": OFFICIAL["get_student_model"](),
        "dw_same_channels": DWStudent((32, 32, 64, 100)),
        "dw_wider_channels": DWStudent((32, 64, 128, 512)),
    }
    costs = {name: M.cost(model) for name, model in models.items()}
    print("BUDGETS", json.dumps({k: {"parameters": v["parameters"],
          "conv_linear_macs": v["conv_linear_macs"]} for k, v in costs.items()}), flush=True)
    teacher = teacher_2022()
    costs["teacher"] = M.cost(teacher)
    info = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows = info["images"]
    x = torch.stack([M.transform_image(ROOT / row["path"]) for row in rows])
    y = torch.tensor([row["label"] for row in rows], dtype=torch.long)
    curve = []
    for ratio in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        model = prune_copy(teacher, ratio)
        row = {"ratio": ratio, "mask": mask_stats(model),
               "metrics": evaluate(model, x, y)}
        curve.append(row)
        print("PRUNING", json.dumps({"ratio": ratio, "correct": row["metrics"]["correct"],
              "accuracy": row["metrics"]["accuracy"], "masked": row["mask"]["masked_weights"]}), flush=True)
        del model

    probe = x[:1]
    masked = prune_copy(teacher, .8)
    masked_cost = M.cost(masked)
    with torch.inference_mode():
        before_remove = masked(probe).clone()
    timing = {"baseline": M.latency(teacher, probe),
              "mask_80_percent": M.latency(masked, probe)}
    for layer in masked.modules():
        if isinstance(layer, nn.Conv2d):
            prune.remove(layer, "weight")
    removed_cost = M.cost(masked)
    with torch.inference_mode():
        remove_max_abs_error = float((masked(probe) - before_remove).abs().max())
    timing["materialized_80_percent"] = M.latency(masked, probe)

    result = {
        "source_year": 2022, "environment": {"torch": torch.__version__,
            "python": platform.python_version(), "platform": platform.platform(),
            "device": "cpu", "threads": torch.get_num_threads(), "input_shape": [1, 3, 224, 224]},
        "architecture_costs": costs, "kd_example": kd_example(),
        "official_history": saved_official_history(),
        "pruning": {"teacher_path": "sources/data/ml2022-hw13/resnet18_teacher.ckpt",
            "validation_selection": "20 images per class, 11 classes; seed 202213",
            "manifest": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
            "validation_count": len(rows), "ratio_semantics": "fresh teacher copy, per-Conv2d weight L1 masks",
            "finetuning_steps": 0, "batch_size": 20, "ratios": curve,
            "mask_cost": masked_cost, "materialized_cost": removed_cost,
            "materialization_max_abs_output_error": remove_max_abs_error, "timing": timing}
    }
    M.save_json(OUT / "results.json", result)
    figures(result)
    print("DONE", json.dumps({"output": str(OUT / "results.json"),
          "teacher_parameters": costs["teacher"]["parameters"],
          "remove_max_abs_error": remove_max_abs_error,
          "timing_median_ms": {k: v["median_ms"] for k, v in timing.items()}}), flush=True)

if __name__ == "__main__":
    main()
