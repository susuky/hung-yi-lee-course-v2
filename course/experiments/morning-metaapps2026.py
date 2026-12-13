"""Small authored numerical episodes for meta-learning-applications.

Run from the project root:
.qa/torch-env/Scripts/python.exe experiments/morning-metaapps2026.py

All targets, losses, and task groups below are synthetic teaching examples.
The program uses CPU PyTorch float64 and saves every numerical update.
"""
import argparse
import json
from pathlib import Path
import torch

torch.set_default_dtype(torch.float64)


def scalar_teacher():
    theta = torch.tensor(0.0, requires_grad=True)
    psi = torch.tensor(1.0, requires_grad=True)
    student_lr, teacher_lr, quiz_target = 0.5, 1.0, 1.0
    train_loss = 0.5 * (theta - psi).square()
    student_gradient, = torch.autograd.grad(train_loss, theta, create_graph=True)
    pilot = theta - student_lr * student_gradient
    quiz_loss = 0.5 * (pilot - quiz_target).square()
    teacher_gradient, = torch.autograd.grad(quiz_loss, psi)

    # The real student starts from the preserved original theta.
    new_teacher = (psi - teacher_lr * teacher_gradient).detach()
    real_start = theta.detach().clone().requires_grad_(True)
    real_train = 0.5 * (real_start - new_teacher).square()
    real_gradient, = torch.autograd.grad(real_train, real_start)
    real_student = real_start - student_lr * real_gradient
    real_quiz = 0.5 * (real_student - quiz_target).square()

    def objective(teacher):
        student_after = (1 - student_lr) * float(theta.detach()) + student_lr * teacher
        return 0.5 * (student_after - quiz_target) ** 2

    eps = 1e-6
    finite_difference = (objective(1.0 + eps) - objective(1.0 - eps)) / (2 * eps)

    broken_theta = torch.tensor(0.0, requires_grad=True)
    broken_psi = torch.tensor(1.0, requires_grad=True)
    broken_train = 0.5 * (broken_theta - broken_psi.detach()).square()
    broken_g, = torch.autograd.grad(broken_train, broken_theta, create_graph=True)
    broken_pilot = broken_theta - student_lr * broken_g
    broken_quiz = 0.5 * (broken_pilot - quiz_target).square()
    disconnected, = torch.autograd.grad(broken_quiz, broken_psi, allow_unused=True)

    reuse_pilot = float(pilot.detach()) - student_lr * (
        float(pilot.detach()) - float(new_teacher)
    )
    horizons = []
    for steps in [1, 2, 4, 8]:
        response = 1 - (1 - student_lr) ** steps
        teacher = quiz_target / response
        learned = 0.0
        for _ in range(steps):
            learned -= student_lr * (learned - teacher)
        horizons.append({
            "student_steps": steps,
            "student_response_to_teacher": response,
            "optimal_teacher_for_this_start": teacher,
            "student_after_steps": learned,
        })
    candidates = [
        {"teacher": t, "teacher_own_loss": 0.5 * (t - 1.0) ** 2,
         "student_after_one_step": 0.5 * t, "student_quiz_loss": objective(t)}
        for t in [0.0, 1.0, 1.25, 2.0]
    ]
    return {
        "data_origin": "Authored scalar regression; one training target supplied by the teacher, quiz target 1.",
        "inputs": {"original_student": 0.0, "original_teacher": 1.0,
                   "student_lr": student_lr, "teacher_lr": teacher_lr,
                   "quiz_target": quiz_target},
        "trace": [
            {"step": "copy_original_student", "student": 0.0},
            {"step": "pilot_update", "training_loss": float(train_loss.detach()),
             "student_gradient": float(student_gradient.detach()),
             "pilot_student": float(pilot.detach())},
            {"step": "quiz", "quiz_loss": float(quiz_loss.detach()),
             "teacher_gradient": float(teacher_gradient.detach())},
            {"step": "update_teacher", "teacher": float(new_teacher)},
            {"step": "update_original_student", "start": float(real_start.detach()),
             "student_gradient": float(real_gradient.detach()),
             "real_student": float(real_student.detach()),
             "quiz_loss": float(real_quiz.detach())},
        ],
        "finite_difference": {"epsilon": eps, "value": finite_difference,
                              "autograd": float(teacher_gradient.detach()),
                              "absolute_difference": abs(finite_difference - float(teacher_gradient.detach()))},
        "detached_teacher_gradient": None if disconnected is None else float(disconnected),
        "reuse_pilot_instead_of_original": {
            "student": reuse_pilot, "student_updates": 2,
            "quiz_loss": 0.5 * (reuse_pilot - 1.0) ** 2,
        },
        "candidates": candidates,
        "horizons": horizons,
    }


def pseudo_target_domains():
    targets = [0.0, 2.0, 4.0]
    rows, losses, gradients = [], [], []
    for held_index, held in enumerate(targets):
        phi = torch.tensor(0.0, requires_grad=True)
        source_targets = [x for i, x in enumerate(targets) if i != held_index]
        source_loss = torch.stack([0.5 * (phi - x).square() for x in source_targets]).mean()
        inner_gradient, = torch.autograd.grad(source_loss, phi, create_graph=True)
        adapted = phi - 0.5 * inner_gradient
        held_loss = 0.5 * (adapted - held).square()
        outer_gradient, = torch.autograd.grad(held_loss, phi)
        losses.append(float(held_loss.detach()))
        gradients.append(float(outer_gradient.detach()))
        rows.append({
            "pseudo_target": held, "inner_source_targets": source_targets,
            "initialization": float(phi.detach()),
            "inner_gradient": float(inner_gradient.detach()),
            "adapted_parameter": float(adapted.detach()),
            "held_query_loss": float(held_loss.detach()),
            "outer_gradient": float(outer_gradient.detach()),
        })
    return {
        "data_origin": "Three authored one-dimensional domain losses L_d(theta)=0.5*(theta-d)^2.",
        "available_source_domains": targets,
        "actual_deployment_target": "not supplied to this calculation",
        "inner_lr": 0.5, "rows": rows,
        "mean_outer_loss": sum(losses) / len(losses),
        "mean_outer_gradient": sum(gradients) / len(gradients),
        "initialization_after_outer_lr_1": -sum(gradients) / len(gradients),
    }


def learned_update():
    anchor = torch.tensor([1.0, 0.0])
    new_target = torch.tensor([0.0, 1.0])
    old_curvature = torch.tensor([10.0, 1.0])
    new_gradient = anchor - new_target
    outer_lr, old_weight = 0.1, 1.0

    def evaluate(rates):
        after = anchor - rates * new_gradient
        new_loss = 0.5 * (after - new_target).square().sum()
        old_loss = 0.5 * (old_curvature * (after - anchor).square()).sum()
        return after, new_loss, old_loss, new_loss + old_weight * old_loss

    rates = torch.tensor([0.5, 0.5], requires_grad=True)
    trace = []
    for step in range(21):
        after, new_loss, old_loss, total = evaluate(rates)
        gradient, = torch.autograd.grad(total, rates)
        trace.append({
            "outer_step": step, "rates": rates.detach().tolist(),
            "student_after_new_update": after.detach().tolist(),
            "new_query_loss": float(new_loss.detach()),
            "old_query_loss": float(old_loss.detach()),
            "outer_loss": float(total.detach()),
            "rate_gradient": gradient.detach().tolist(),
        })
        if step < 20:
            rates = (rates - outer_lr * gradient).detach().requires_grad_(True)

    optimum = torch.tensor([1.0 / 11.0, 0.5])
    opt_after, opt_new, opt_old, opt_total = evaluate(optimum)
    return {
        "data_origin": "One authored two-coordinate meta-training episode; explicit quadratic new/old query losses.",
        "inputs": {"old_anchor": anchor.tolist(), "new_target": new_target.tolist(),
                   "old_curvature": old_curvature.tolist(), "old_weight": old_weight,
                   "new_training_gradient": new_gradient.tolist(),
                   "initial_rates": [0.5, 0.5], "outer_lr": outer_lr},
        "trace": trace,
        "analytic_optimum": {"rates": optimum.tolist(),
                             "student_after_new_update": opt_after.tolist(),
                             "new_query_loss": float(opt_new),
                             "old_query_loss": float(opt_old),
                             "outer_loss": float(opt_total)},
    }


def forgetting_initialization():
    groups = {"A": [-3.0, -1.0], "B": [1.0, 3.0]}
    inner_lr, outer_lr = 0.25, 1.0

    def group_loss(phi, targets):
        after = [(1 - inner_lr) * phi + inner_lr * target for target in targets]
        losses = [0.5 * (value - target).square() for value, target in zip(after, targets)]
        return torch.stack(losses).mean(), after

    phi = torch.tensor(-2.0, requires_grad=True)
    trace = []
    for step in range(17):
        loss_a, adapted_a = group_loss(phi, groups["A"])
        loss_b, adapted_b = group_loss(phi, groups["B"])
        grad_b, = torch.autograd.grad(loss_b, phi)
        trace.append({
            "outer_step_on_B": step, "initialization": float(phi.detach()),
            "A_loss_after_adaptation": float(loss_a.detach()),
            "B_loss_after_adaptation": float(loss_b.detach()),
            "A_adapted_parameters": [float(x.detach()) for x in adapted_a],
            "B_adapted_parameters": [float(x.detach()) for x in adapted_b],
            "B_outer_gradient": float(grad_b.detach()),
        })
        if step < 16:
            phi = (phi - outer_lr * grad_b).detach().requires_grad_(True)

    anchors = []
    for point in [-2.0, 0.0, 2.0]:
        a, _ = group_loss(torch.tensor(point), groups["A"])
        b, _ = group_loss(torch.tensor(point), groups["B"])
        anchors.append({"initialization": point, "A_loss": float(a), "B_loss": float(b)})
    return {
        "data_origin": "Authored task groups with unit-curvature scalar regression losses.",
        "groups": groups, "inner_lr": inner_lr, "outer_lr": outer_lr,
        "evaluation": "Reset to the saved initialization separately for every task; take exactly one inner update, then score.",
        "trace": trace, "reference_initializations": anchors,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/output/morning-metaapps2026")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    results = {
        "environment": {"torch": torch.__version__, "device": "cpu", "dtype": "float64"},
        "teacher": scalar_teacher(),
        "pseudo_target": pseudo_target_domains(),
        "update_rule": learned_update(),
        "meta_forgetting": forgetting_initialization(),
    }
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "teacher_final": results["teacher"]["trace"][-1],
        "finite_difference": results["teacher"]["finite_difference"],
        "detached_teacher_gradient": results["teacher"]["detached_teacher_gradient"],
        "pseudo_target": results["pseudo_target"]["rows"],
        "update_rule_final": results["update_rule"]["trace"][-1],
        "meta_forgetting_reference": results["meta_forgetting"]["reference_initializations"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
