"""Extra worked examples for ML2021 HW13 English tutorial."""
from __future__ import annotations
import copy
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from network_compression_workshop import (
    CompactStudent, FoodDataset, StudentNet, count_parameters,
    distillation_loss, load_teacher,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/network-compression-english2021"
FIG = ROOT / "assets/figures/network-compression-english2021"
torch.set_num_threads(2)


def soft_target_example(alpha=0.5):
    p = torch.tensor([[0.6, 0.4]], dtype=torch.float64)
    z = torch.tensor([[0.9, 0.1]], dtype=torch.float64).log().requires_grad_()
    hard = F.cross_entropy(z, torch.tensor([0]))
    soft = F.kl_div(z.log_softmax(-1), p, reduction="batchmean")
    loss = (1 - alpha) * hard + alpha * soft
    hard_grad = torch.autograd.grad(hard, z, retain_graph=True)[0]
    soft_grad = torch.autograd.grad(soft, z, retain_graph=True)[0]
    grad = torch.autograd.grad(loss, z)[0]
    target = (1 - alpha) * torch.tensor([[1.0, 0.0]]) + alpha * p
    return {
        "alpha": alpha, "teacher": p.tolist()[0], "student": z.detach().softmax(-1).tolist()[0],
        "hard": hard.item(), "soft": soft.item(), "loss": loss.item(),
        "hard_grad": hard_grad.tolist()[0], "soft_grad": soft_grad.tolist()[0],
        "combined_grad": grad.tolist()[0], "optimal_q": target.tolist()[0],
        "one_step_q_lr_0_1": (z.detach() - 0.1 * grad).softmax(-1).tolist()[0],
    }


def receptive_field(kernel_size=3):
    size = 2 * kernel_size + 3
    x = torch.ones(1, 2, size, size, dtype=torch.float64, requires_grad=True)
    wdw = torch.ones(2, 1, kernel_size, kernel_size, dtype=torch.float64)
    wpw = torch.ones(1, 2, 1, 1, dtype=torch.float64)
    wnext = torch.ones(1, 1, kernel_size, kernel_size, dtype=torch.float64)
    dw = F.conv2d(x, wdw, padding=kernel_size // 2, groups=2)
    mixed = F.conv2d(dw, wpw)
    stacked = F.conv2d(mixed, wnext, padding=kernel_size // 2)
    center = size // 2
    masks, counts = {}, {}
    for name, y in [("DW", dw), ("DW-PW", mixed), ("DW-PW-DW", stacked)]:
        grad = torch.autograd.grad(y[0, 0, center, center], x, retain_graph=True)[0]
        mask = (grad[0] != 0).detach().numpy()
        masks[name] = mask
        counts[name] = mask.sum(axis=(1, 2)).tolist()
    report = {"kernel_size": kernel_size, "input_shape": list(x.shape),
              "center": center, "support_per_input_channel": counts,
              "field_widths": [kernel_size, kernel_size, 2 * kernel_size - 1]}
    return report, masks


def prune_channel(keep=(0, 1, 2)):
    torch.manual_seed(202113)
    dw = nn.Conv2d(4, 4, 3, padding=1, groups=4, bias=False).double()
    pw = nn.Conv2d(4, 6, 1, bias=False).double()
    x = torch.randn(2, 4, 9, 9, dtype=torch.float64)
    keep = list(keep)
    removed = [i for i in range(4) if i not in keep]
    masked_x = x.clone()
    masked_x[:, removed] = 0
    small_dw = nn.Conv2d(len(keep), len(keep), 3, padding=1,
                         groups=len(keep), bias=False).double()
    small_pw = nn.Conv2d(len(keep), 6, 1, bias=False).double()
    with torch.no_grad():
        small_dw.weight.copy_(dw.weight[keep])
        small_pw.weight.copy_(pw.weight[:, keep])
        full_masked = pw(dw(masked_x))
        pruned = small_pw(small_dw(x[:, keep]))
    return {
        "kept_channels": keep, "removed_channels": removed,
        "before_parameters": count_parameters(dw) + count_parameters(pw),
        "after_parameters": count_parameters(small_dw) + count_parameters(small_pw),
        "masked_parameters": count_parameters(dw) + count_parameters(pw),
        "before_shapes": [list(dw.weight.shape), list(pw.weight.shape)],
        "after_shapes": [list(small_dw.weight.shape), list(small_pw.weight.shape)],
        "output_shape": list(pruned.shape),
        "max_difference_vs_zeroed_input": (pruned - full_masked).abs().max().item(),
    }


def rkd_relations(stretch=1.0):
    teacher = torch.tensor([[0., 0.], [3., 0.], [0., 4.]], dtype=torch.float64)
    student = torch.tensor([[10., -2., 7.], [10., 4., 7.],
                            [10. - 8. * stretch, -2., 7.]], dtype=torch.float64)
    def relation(points):
        distances = torch.pdist(points)
        normalized = distances / distances.mean()
        angles = []
        for vertex in range(3):
            ends = [i for i in range(3) if i != vertex]
            a, b = points[ends[0]] - points[vertex], points[ends[1]] - points[vertex]
            angles.append(torch.dot(a, b) / (a.norm() * b.norm()))
        return distances, normalized, torch.stack(angles)
    td, tn, ta = relation(teacher)
    sd, sn, sa = relation(student)
    report = {
        "stretch": stretch, "teacher_shape": list(teacher.shape), "student_shape": list(student.shape),
        "teacher_distances": td.tolist(), "student_distances": sd.tolist(),
        "teacher_mean_distance": td.mean().item(), "student_mean_distance": sd.mean().item(),
        "teacher_normalized_distances": tn.tolist(), "student_normalized_distances": sn.tolist(),
        "teacher_angle_cosines": ta.tolist(), "student_angle_cosines": sa.tolist(),
        "distance_huber_mean": F.smooth_l1_loss(sn, tn).item(),
        "angle_huber_mean": F.smooth_l1_loss(sa, ta).item(),
    }
    return report, teacher.numpy(), student.numpy()


def dml_step(lr=0.1):
    a, b = nn.Linear(2, 3).double(), nn.Linear(2, 3).double()
    with torch.no_grad():
        a.weight.copy_(torch.tensor([[1., 0.], [0., 0.5], [-0.5, 1.]]))
        b.weight.copy_(torch.tensor([[0.2, -0.4], [1., 0.], [0., 0.8]]))
        a.bias.zero_()
        b.bias.zero_()
    x = torch.tensor([[1., 0.], [0., 1.]], dtype=torch.float64)
    y = torch.tensor([0, 2])
    opt_a = torch.optim.SGD(a.parameters(), lr=lr)
    opt_b = torch.optim.SGD(b.parameters(), lr=lr)
    before = [a(x).detach().softmax(-1).tolist(), b(x).detach().softmax(-1).tolist()]
    # Paper Algorithm 1: update A, then recompute A's predictions to update B.
    za = a(x)
    with torch.no_grad():
        target_b = b(x).softmax(-1)
    hard_a = F.cross_entropy(za, y)
    kl_a = F.kl_div(za.log_softmax(-1), target_b, reduction="batchmean")
    opt_a.zero_grad()
    (hard_a + kl_a).backward()
    grad_a = torch.cat([p.grad.flatten() for p in a.parameters()]).norm().item()
    opt_a.step()
    opt_a.zero_grad(set_to_none=True)
    zb = b(x)
    with torch.no_grad():
        target_a = a(x).softmax(-1)
    hard_b = F.cross_entropy(zb, y)
    kl_b = F.kl_div(zb.log_softmax(-1), target_a, reduction="batchmean")
    opt_b.zero_grad()
    (hard_b + kl_b).backward()
    grad_b = torch.cat([p.grad.flatten() for p in b.parameters()]).norm().item()
    a_grad_from_b_loss = any(p.grad is not None for p in a.parameters())
    opt_b.step()
    return {
        "lr": lr, "update_order": "A, recompute A, B",
        "probabilities_before": before,
        "A_hard": hard_a.item(), "A_KL_peer_to_A": kl_a.item(),
        "B_hard": hard_b.item(), "B_KL_updated_A_to_B": kl_b.item(),
        "gradient_norms": [grad_a, grad_b], "A_received_gradient_from_B_loss": a_grad_from_b_loss,
        "probabilities_after": [a(x).detach().softmax(-1).tolist(), b(x).detach().softmax(-1).tolist()],
        "parameters_each": count_parameters(a),
    }


def food_batch(alpha=0.5, temperature=4.0, steps=3, out_dir=OUT):
    torch.manual_seed(202113)
    manifest = json.loads((ROOT / "sources/notes/catalog-network-compression-data-acquisition.json")
                          .read_text(encoding="utf-8"))
    rows = [next(r for r in manifest["images"] if r["split"] == "train" and r["label"] == label)
            for label in (0, 1, 2)]
    dataset = FoodDataset(rows, augment=False)
    items = [dataset[i] for i in range(len(dataset))]
    images = torch.stack([item[0] for item in items])
    labels = torch.tensor([item[1] for item in items])
    teacher = load_teacher()
    student = CompactStudent()
    optimizer = torch.optim.Adam(student.parameters(), lr=0.0003)
    with torch.no_grad():
        teacher_logits = teacher(images)
    history = []
    student.train()
    for step in range(steps):
        optimizer.zero_grad()
        logits = student(images)
        loss, hard, soft = distillation_loss(logits, labels, teacher_logits, alpha, temperature)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(student.parameters(), 10.0)
        optimizer.step()
        history.append({"update": step + 1, "loss": loss.item(), "hard": hard.item(),
                        "soft": soft.item(), "gradient_norm_before_clip": grad_norm.item()})
    student.eval()
    with torch.no_grad():
        logits = student(images)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "three-image-student.pt"
    torch.save(student.state_dict(), checkpoint)
    restored = CompactStudent().eval()
    restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    with torch.no_grad():
        difference = (restored(images) - logits).abs().max().item()
    return {
        "alpha": alpha, "temperature": temperature, "steps": steps, "learning_rate": 0.0003,
        "crop": "resize142-center128", "members": [r["member"] for r in rows],
        "labels": labels.tolist(), "image_shape": list(images.shape),
        "teacher_logits_shape": list(teacher_logits.shape), "student_logits_shape": list(logits.shape),
        "teacher_predictions": teacher_logits.argmax(-1).tolist(),
        "student_predictions_after_updates": logits.argmax(-1).tolist(),
        "teacher_parameters": count_parameters(teacher), "student_parameters": count_parameters(student),
        "teacher_has_gradients": any(p.grad is not None for p in teacher.parameters()),
        "history": history, "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "reload_max_difference": difference,
    }


def figures(kernel_size=3, stretch=1.0, fig_dir=FIG):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    q = np.linspace(0.01, 0.99, 500)
    hard = -np.log(q)
    soft = 0.6 * np.log(0.6 / q) + 0.4 * np.log(0.4 / (1 - q))
    fig, ax = plt.subplots(figsize=(8.4, 4.4), constrained_layout=True)
    for alpha, color in [(0.0, "#167b91"), (0.5, "#b15b16"), (1.0, "#7651aa")]:
        ax.plot(q, (1 - alpha) * hard + alpha * soft, color=color, label=f"alpha={alpha:g}")
        optimum = 1 - 0.4 * alpha
        if optimum < 1:
            y = (1 - alpha) * (-np.log(optimum)) + alpha * (
                0.6 * np.log(0.6 / optimum) + 0.4 * np.log(0.4 / (1 - optimum)))
            ax.plot(optimum, y, "o", color=color)
            ax.annotate(f"q*={optimum:.1f}", (optimum, y), xytext=(-48, 14),
                        textcoords="offset points", color=color)
    ax.set(xlabel="Student probability of dog", ylabel="Loss (natural log)",
           title="Hard label: dog; teacher: dog 0.6, cat 0.4", ylim=(0, 2.5))
    ax.legend()
    path = fig_dir / "soft-label-objective.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path.relative_to(ROOT)).replace("\\", "/"))

    report, masks = receptive_field(kernel_size)
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.2), constrained_layout=True)
    for col, (name, mask) in enumerate(masks.items()):
        for channel in range(2):
            ax = axes[channel, col]
            ax.imshow(mask[channel], vmin=0, vmax=1, cmap="Blues")
            ax.set_title(f"{name} | input channel {channel}")
            ax.set_xticks([])
            ax.set_yticks([])
            count = report["support_per_input_channel"][name][channel]
            ax.set_xlabel(f"{count} contributing pixels")
    fig.suptitle(f"Gradient support of one central output; kernel={kernel_size}")
    path = fig_dir / "receptive-field.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path.relative_to(ROOT)).replace("\\", "/"))

    report, teacher, student = rkd_relations(stretch)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), constrained_layout=True)
    for ax, points, title in zip(axes, (teacher, student[:, :2]),
                                 ("Teacher: 2 dimensions", "Student: 3 dimensions (z=7)")):
        closed = np.concatenate((points, points[:1]))
        ax.plot(closed[:, 0], closed[:, 1], "o-", color="#167b91")
        for point, name in zip(points, "ABC"):
            ax.annotate(name, point, xytext=(7, 7), textcoords="offset points")
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        ax.margins(0.2)
        ax.set(xlabel="coordinate 1", ylabel="coordinate 2")
    fig.suptitle(f"RKD relative geometry; student stretch={stretch:g}")
    path = fig_dir / "relational-triangle.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path.relative_to(ROOT)).replace("\\", "/"))
    return paths



def takd_workflow(steps_per_stage=2, alpha=0.5, temperature=4.0):
    torch.manual_seed(202114)
    manifest = json.loads((ROOT / "sources/notes/catalog-network-compression-data-acquisition.json")
                          .read_text(encoding="utf-8"))
    rows = [next(r for r in manifest["images"] if r["split"] == "train" and r["label"] == label)
            for label in (0, 1, 2)]
    dataset = FoodDataset(rows, augment=False)
    batch = [dataset[i] for i in range(3)]
    images = torch.stack([item[0] for item in batch])
    labels = torch.tensor([item[1] for item in batch])
    teacher = load_teacher()
    assistant = StudentNet()
    student = CompactStudent()

    def train_stage(learner, fixed_teacher):
        fixed_teacher.eval().requires_grad_(False)
        with torch.no_grad():
            targets = fixed_teacher(images)
        learner.train()
        optimizer = torch.optim.Adam(learner.parameters(), lr=0.0003)
        history = []
        for step in range(steps_per_stage):
            optimizer.zero_grad()
            loss, hard, soft = distillation_loss(
                learner(images), labels, targets, alpha, temperature)
            loss.backward()
            nn.utils.clip_grad_norm_(learner.parameters(), 10.0)
            optimizer.step()
            history.append({"update": step + 1, "hard": hard.item(),
                            "soft": soft.item(), "total": loss.item()})
        return history

    first = train_stage(assistant, teacher)
    assistant.zero_grad(set_to_none=True)
    second = train_stage(student, assistant)
    return {
        "steps_per_stage": steps_per_stage, "alpha": alpha, "temperature": temperature,
        "parameters": {"teacher": count_parameters(teacher), "assistant": count_parameters(assistant),
                       "deployed_student": count_parameters(student)},
        "teacher_to_assistant": first, "assistant_to_student": second,
        "assistant_training_after_stage2": assistant.training,
        "assistant_trainable_parameters_after_stage2": sum(
            p.numel() for p in assistant.parameters() if p.requires_grad),
        "assistant_has_gradients_after_stage2": any(p.grad is not None for p in assistant.parameters()),
    }


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "settings": {"alpha": 0.5, "temperature": 4.0, "kernel_size": 3, "stretch": 1.0,
                     "food_steps": 3, "torch_version": torch.__version__, "device": "cpu"},
        "soft_target": soft_target_example(),
        "receptive_field": receptive_field()[0],
        "pruning": prune_channel(),
        "rkd": rkd_relations()[0],
        "rkd_stretch_1_5": rkd_relations(1.5)[0],
        "dml": dml_step(),
        "takd_workflow": takd_workflow(),
        "food_batch": food_batch(),
        "figures": figures(),
        "model_counts": {"original_student": count_parameters(StudentNet()),
                         "compact_student": count_parameters(CompactStudent())},
    }
    (OUT / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
