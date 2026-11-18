"""重算 Meta-learning 講義中的一步／多步適應與外層梯度。
執行：.qa/torch-env/Scripts/python.exe experiments/meta_learning_examples.py
"""
from pathlib import Path
import json
import math
import torch

torch.set_num_threads(2)
DTYPE = torch.float64
TASKS = ((0.0, 1.0), (4.0, 4.0))


def loss(theta, target, curvature):
    return 0.5 * curvature * (theta - target) ** 2


def outer_value(phi, alpha, tasks=TASKS, steps=1):
    return sum(
        0.5 * a * ((1.0 - alpha * a) ** steps * (phi - t)) ** 2
        for t, a in tasks
    )


def exact_gradient(phi, alpha, tasks=TASKS, steps=1):
    return sum(a * (1.0 - alpha * a) ** (2 * steps) * (phi - t) for t, a in tasks)


def first_order_gradient(phi, alpha, tasks=TASKS, steps=1):
    return sum(a * (1.0 - alpha * a) ** steps * (phi - t) for t, a in tasks)


def exact_optimum(alpha, tasks=TASKS, steps=1):
    weights = [a * (1.0 - alpha * a) ** (2 * steps) for _, a in tasks]
    return sum(w * t for w, (t, _) in zip(weights, tasks)) / sum(weights)


def torch_outer(phi_value, alpha_value, tasks=TASKS, steps=1, first_order=False):
    phi = torch.tensor(phi_value, dtype=DTYPE, requires_grad=True)
    alpha = torch.tensor(alpha_value, dtype=DTYPE, requires_grad=True)
    queries = []
    adapted = []
    for target, curvature in tasks:
        theta = phi
        for _ in range(steps):
            support = loss(theta, target, curvature)
            (gradient,) = torch.autograd.grad(support, theta, create_graph=not first_order)
            theta = theta - alpha * gradient
        queries.append(loss(theta, target, curvature))
        adapted.append(float(theta.detach()))
    total = torch.stack(queries).sum()
    grad_phi, grad_alpha = torch.autograd.grad(total, (phi, alpha))
    return {
        "phi": phi_value, "alpha": alpha_value, "steps": steps,
        "adapted": adapted, "query_losses": [float(q.detach()) for q in queries],
        "outer_loss": float(total.detach()),
        "gradient_phi": float(grad_phi), "gradient_alpha": float(grad_alpha),
    }


def finite_difference(fn, x, eps=1e-5):
    return (fn(x + eps) - fn(x - eps)) / (2 * eps)


def close(actual, expected, tolerance=1e-8):
    assert math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance), (actual, expected)


def main():
    cases = []
    for phi, alpha, steps in [(0.0, 0.2, 1), (0.8, 0.2, 1), (2.0, 0.2, 1),
                              (3.2, 0.2, 1), (0.0, 0.4, 1), (0.0, 0.2, 2)]:
        exact = torch_outer(phi, alpha, steps=steps)
        first_order = torch_outer(phi, alpha, steps=steps, first_order=True)
        numerical_phi = finite_difference(lambda x: outer_value(x, alpha, steps=steps), phi)
        numerical_alpha = finite_difference(lambda x: outer_value(phi, x, steps=steps), alpha)
        close(exact["outer_loss"], outer_value(phi, alpha, steps=steps))
        close(exact["gradient_phi"], exact_gradient(phi, alpha, steps=steps))
        close(exact["gradient_phi"], numerical_phi)
        close(exact["gradient_alpha"], numerical_alpha, 1e-6)
        close(first_order["gradient_phi"], first_order_gradient(phi, alpha, steps=steps))
        cases.append({
            "exact": exact, "first_order_gradient_phi": first_order["gradient_phi"],
            "finite_difference_phi": numerical_phi, "finite_difference_alpha": numerical_alpha,
        })

    symmetric = ((0.0, 1.0), (4.0, 1.0))
    symmetric_rows = [torch_outer(phi, 0.5, tasks=symmetric) for phi in (0.0, 2.0, 4.0)]
    close(exact_optimum(0.5, symmetric), 2.0)
    close(exact_optimum(0.2), 0.8)
    joint_optimum = sum(t * a for t, a in TASKS) / sum(a for _, a in TASKS)
    close(joint_optimum, 3.2)
    close(outer_value(0.8, 0.2), 1.024)
    close(outer_value(joint_optimum, 0.2), 3.328)

    # A normal optimizer step changes one shared parameter tensor in place.
    # The differentiable inner loop above keeps a separate theta for each task.
    phi = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)
    alpha = 0.2
    history = []
    for step in range(16):
        meta = sum(loss(phi - alpha * torch.autograd.grad(
            loss(phi, t, a), phi, create_graph=True)[0], t, a) for t, a in TASKS)
        (gradient,) = torch.autograd.grad(meta, phi)
        history.append({"step": step, "phi": float(phi.detach()), "outer_loss": float(meta.detach())})
        phi = (phi - 0.5 * gradient).detach().requires_grad_(True)
    assert abs(float(phi.detach()) - 0.8) < 0.001
    assert all(b["outer_loss"] < a["outer_loss"] for a, b in zip(history, history[1:]))

    # A one-step reweighting example: the outer query target is 1.
    weights = torch.tensor([1.0, 1.0], dtype=DTYPE, requires_grad=True)
    sample_gradients = torch.tensor([-1.0, 1.0], dtype=DTYPE)
    reweighted_theta = -0.1 * torch.dot(weights, sample_gradients)
    reweighted_query = 0.5 * (reweighted_theta - 1.0) ** 2
    (weight_gradient,) = torch.autograd.grad(reweighted_query, weights)
    close(float(weight_gradient[0]), -0.1)
    close(float(weight_gradient[1]), 0.1)
    weight_example = {"phi": 0.0, "alpha": 0.1, "sample_gradients": [-1.0, 1.0],
                      "weights": [1.0, 1.0], "query_target": 1.0,
                      "gradient_weights": weight_gradient.tolist()}

    # A scalar regression teacher chooses a real-valued teaching target.
    teacher_examples = []
    for teaching_target in (0.0, 1.0, 2.0):
        teacher = torch.tensor(teaching_target, dtype=DTYPE, requires_grad=True)
        student_after_one_step = 0.5 * teacher
        student_query_loss = 0.5 * (student_after_one_step - 1.0) ** 2
        (teacher_gradient,) = torch.autograd.grad(student_query_loss, teacher)
        close(float(teacher_gradient), 0.5 * (0.5 * teaching_target - 1.0))
        teacher_examples.append({"teaching_target": teaching_target,
                                 "student_after_one_step": float(student_after_one_step.detach()),
                                 "student_query_loss": float(student_query_loss.detach()),
                                 "teacher_own_error": 0.5 * (teaching_target - 1.0) ** 2,
                                 "gradient_teacher": float(teacher_gradient)})
    close(teacher_examples[1]["student_query_loss"], 0.125)
    close(teacher_examples[2]["student_query_loss"], 0.0)

    # Support/query sample IDs come from disjoint original examples in an episode.
    episodes = [
        {"classes": ["apple", "orange", "bike"],
         "support": ["apple-1", "apple-2", "orange-1", "orange-2", "bike-1", "bike-2"],
         "query": ["apple-3", "orange-3", "bike-3"],
         "class_to_local_label": {"apple": 0, "orange": 1, "bike": 2}},
        {"classes": ["bike", "apple", "orange"],
         "support": ["bike-4", "bike-5", "apple-4", "apple-5", "orange-4", "orange-5"],
         "query": ["bike-6", "apple-6", "orange-6"],
         "class_to_local_label": {"bike": 0, "apple": 1, "orange": 2}},
    ]
    for episode in episodes:
        assert set(episode["support"]).isdisjoint(episode["query"])
        assert len(episode["support"]) == len(episode["classes"]) * 2
    result = {
        "environment": {"torch": torch.__version__, "device": "cpu", "dtype": "float64", "threads": 2},
        "tasks": [{"target": t, "support_and_query_curvature": a} for t, a in TASKS],
        "symmetric_example": symmetric_rows,
        "unequal_curvature": {"alpha": 0.2, "meta_optimum": exact_optimum(0.2),
                             "joint_training_optimum": joint_optimum,
                             "meta_loss_at_meta_optimum": outer_value(0.8, 0.2),
                             "meta_loss_at_joint_optimum": outer_value(joint_optimum, 0.2)},
        "gradient_checks": cases, "outer_training_history": history,
        "learned_sample_weights": weight_example, "learned_teacher": teacher_examples,
        "after_16_outer_updates": float(phi.detach()), "episodes": episodes,
        "passed": True,
    }
    out = Path("experiments/output/meta-learning")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "meta_optimum": result["unequal_curvature"],
                      "gradient_checks": len(cases), "after_16_updates": float(phi.detach())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
