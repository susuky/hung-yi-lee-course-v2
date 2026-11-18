"""Small, reproducible calculations for the English 2021 meta-learning lecture."""
from pathlib import Path
from itertools import permutations
import json
import torch

torch.set_default_dtype(torch.float64)

def coordinate_chain_rule():
    phi = torch.tensor([1.0, 2.0], requires_grad=True)
    hessian = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
    support_loss = 0.5 * phi @ hessian @ phi
    support_gradient, = torch.autograd.grad(support_loss, phi, create_graph=True)
    adapted = phi - 0.1 * support_gradient
    query_loss = 0.5 * adapted.square().sum()
    full_gradient, = torch.autograd.grad(query_loss, phi)
    jacobian = torch.eye(2) - 0.1 * hessian
    return {
        "phi": phi.detach().tolist(), "support_gradient": support_gradient.detach().tolist(),
        "adapted": adapted.detach().tolist(), "jacobian": jacobian.tolist(),
        "query_loss": query_loss.item(), "full_gradient": full_gradient.tolist(),
        "first_order_gradient": adapted.detach().tolist(),
        "routes_to_phi_1": [0.8 * 0.6, -0.1 * 1.5],
    }

def conditioned_initialization():
    targets = torch.tensor([-3.0, -1.0, 1.0, 3.0])
    # The group is an observed attribute in support data, not a query label.
    group = torch.tensor([-1.0, -1.0, 1.0, 1.0])
    common = torch.zeros(4)
    conditioned = 2.0 * group
    common_after = common - 0.25 * (common - targets)
    conditioned_after = conditioned - 0.25 * (conditioned - targets)
    common_losses = 0.5 * (common_after - targets).square()
    conditioned_losses = 0.5 * (conditioned_after - targets).square()
    return {
        "targets": targets.tolist(), "observed_group": group.tolist(),
        "common_initialization": common.tolist(), "conditioned_initialization": conditioned.tolist(),
        "common_adapted": common_after.tolist(), "conditioned_adapted": conditioned_after.tolist(),
        "common_losses": common_losses.tolist(), "conditioned_losses": conditioned_losses.tolist(),
        "mean_common_loss": common_losses.mean().item(),
        "mean_conditioned_loss": conditioned_losses.mean().item(),
        "relative_reduction": (1 - conditioned_losses.mean()/common_losses.mean()).item(),
    }

def label_permutations():
    support_features = torch.eye(3)
    query_features = torch.eye(3)
    rows = []
    for labels_tuple in permutations(range(3)):
        support_labels = torch.tensor(labels_tuple)
        prototypes = torch.stack([support_features[support_labels == label].mean(0) for label in range(3)])
        distances = ((query_features[:, None, :] - prototypes[None, :, :])**2).sum(-1)
        local_predictions = distances.argmin(-1)
        fixed_predictions = query_features.argmax(-1)
        rows.append({
            "support_labels": list(labels_tuple),
            "fixed_predictions": fixed_predictions.tolist(),
            "local_predictions": local_predictions.tolist(),
            "fixed_accuracy": (fixed_predictions == support_labels).double().mean().item(),
            "local_accuracy": (local_predictions == support_labels).double().mean().item(),
        })
    return {"rows": rows,
            "mean_fixed_accuracy": sum(r["fixed_accuracy"] for r in rows)/len(rows),
            "mean_local_accuracy": sum(r["local_accuracy"] for r in rows)/len(rows)}

def gate_update():
    theta = torch.tensor([2.0, -1.0])
    support_gradient = torch.tensor([0.5, -2.0])
    target = torch.tensor([1.0, 0.0])
    forget = torch.tensor([0.9, 0.8], requires_grad=True)
    rate = torch.tensor([0.1, 0.25], requires_grad=True)
    adapted = forget * theta - rate * support_gradient
    loss = 0.5 * (adapted-target).square().sum()
    df, di = torch.autograd.grad(loss, (forget, rate))
    # Optimize gate outputs directly for this calculation; a real LSTM learns its weights.
    new_forget = forget.detach() - 0.1 * df
    new_rate = rate.detach() - 0.1 * di
    new_adapted = new_forget * theta - new_rate * support_gradient
    new_loss = 0.5 * (new_adapted-target).square().sum()
    return {"theta": theta.tolist(), "support_gradient": support_gradient.tolist(),
            "target": target.tolist(), "forget": forget.detach().tolist(), "rate": rate.detach().tolist(),
            "adapted": adapted.detach().tolist(), "query_loss": loss.item(),
            "d_forget": df.tolist(), "d_rate": di.tolist(),
            "new_forget": new_forget.tolist(), "new_rate": new_rate.tolist(),
            "new_adapted": new_adapted.tolist(), "new_query_loss": new_loss.item()}

def recurrent_gradient(detach_gradient_input):
    forget = torch.tensor(0.9, requires_grad=True)
    rate = torch.tensor(0.1, requires_grad=True)
    theta = torch.tensor(2.0, requires_grad=True)
    trajectory = [theta.item()]
    for _ in range(2):
        support_loss = 0.5 * theta.square()
        gradient, = torch.autograd.grad(support_loss, theta, create_graph=True)
        if detach_gradient_input:
            gradient = gradient.detach()
        theta = forget * theta - rate * gradient
        trajectory.append(theta.item())
    query_loss = 0.5 * theta.square()
    df, di = torch.autograd.grad(query_loss, (forget, rate))
    return {"detach_gradient_input": detach_gradient_input, "trajectory": trajectory,
            "query_loss": query_loss.item(), "d_forget": df.item(), "d_rate": di.item()}

def run_all():
    return {"coordinate_chain_rule": coordinate_chain_rule(),
            "conditioned_initialization": conditioned_initialization(),
            "label_permutations": label_permutations(), "gate_update": gate_update(),
            "recurrent_full": recurrent_gradient(False),
            "recurrent_detached_input": recurrent_gradient(True)}

if __name__ == "__main__":
    results = run_all()
    output = Path(__file__).resolve().parent / "output" / "meta2021-english"
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
