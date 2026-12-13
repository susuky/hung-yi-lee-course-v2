"""A single, inspectable CycleGAN G/F step followed by a D step."""
from pathlib import Path
import json

# LESSON BEGIN setup
import torch
from torch import nn

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)

def affine(weight, bias):
    net = nn.Linear(1, 1)
    with torch.no_grad():
        net.weight.fill_(weight)
        net.bias.fill_(bias)
    return net

G, F = affine(1.2, 0.3), affine(0.8, -0.1)
D_X, D_Y = affine(0.3, -0.2), affine(0.2, 0.1)
params_GF = list(G.parameters()) + list(F.parameters())
params_D = list(D_X.parameters()) + list(D_Y.parameters())
opt_GF = torch.optim.SGD(params_GF, lr=0.0001)
opt_D = torch.optim.SGD(params_D, lr=0.001)
x, y = torch.tensor([[2.0]]), torch.tensor([[3.0]])

def mse_score(score, target):
    return (score - target).square().mean()

l1 = nn.L1Loss()
# LESSON END setup

def snapshot():
    return {
        name: [float(p.detach().item()) for p in net.parameters()]
        for name, net in [("G", G), ("F", F), ("D_X", D_X), ("D_Y", D_Y)]
    }

before = snapshot()
# LESSON BEGIN generators
for p in params_D:
    p.requires_grad_(False)
opt_GF.zero_grad(set_to_none=True)

fake_y, fake_x = G(x), F(y)
rec_x, rec_y = F(fake_y), G(fake_x)
adv_G = mse_score(D_Y(fake_y), 1)
adv_F = mse_score(D_X(fake_x), 1)
cycle_X, cycle_Y = l1(rec_x, x), l1(rec_y, y)
identity_Y, identity_X = l1(G(y), y), l1(F(x), x)
loss_GF = adv_G + adv_F + 10 * (cycle_X + cycle_Y)
loss_GF = loss_GF + 5 * (identity_Y + identity_X)

loss_GF.backward()
g_grads = [round(p.grad.item(), 6) for p in params_GF]
opt_GF.step()
print("G/F loss, gradients:", round(loss_GF.item(), 6), g_grads)
# LESSON END generators

after_G = snapshot()
generator_record = {
    "unweighted_losses": {
        key: float(value.detach().item())
        for key, value in [
            ("adversarial_G", adv_G), ("adversarial_F", adv_F),
            ("cycle_X", cycle_X), ("cycle_Y", cycle_Y),
            ("identity_Y", identity_Y), ("identity_X", identity_X)
        ]
    },
    "loss_total": float(loss_GF.detach().item()),
    "gradients_abcd": [float(p.grad.item()) for p in params_GF],
    "old_fake_y": float(fake_y.detach().item()),
    "old_fake_x": float(fake_x.detach().item()),
    "old_reconstruction_x": float(rec_x.detach().item()),
    "old_reconstruction_y": float(rec_y.detach().item()),
    "D_gradients_are_none": all(p.grad is None for p in params_D),
    "parameters_after": after_G
}
# LESSON BEGIN discriminators
for p in params_D:
    p.requires_grad_(True)
opt_D.zero_grad(set_to_none=True)
opt_GF.zero_grad(set_to_none=True)

loss_DY = 0.5 * (
    mse_score(D_Y(y), 1) + mse_score(D_Y(fake_y.detach()), 0)
)
loss_DX = 0.5 * (
    mse_score(D_X(x), 1) + mse_score(D_X(fake_x.detach()), 0)
)
loss_D = loss_DY + loss_DX
loss_D.backward()
d_grads = [round(p.grad.item(), 6) for p in params_D]
opt_D.step()
print("D loss, gradients:", round(loss_D.item(), 6), d_grads)
print("G/F gradients stay empty:", all(p.grad is None for p in params_GF))
# LESSON END discriminators

after_D = snapshot()
discriminator_record = {
    "loss_DY": float(loss_DY.detach().item()),
    "loss_DX": float(loss_DX.detach().item()),
    "loss_total": float(loss_D.detach().item()),
    "gradients_DX_weight_bias_DY_weight_bias": [float(p.grad.item()) for p in params_D],
    "G_gradients_are_none": all(p.grad is None for p in params_GF),
    "parameters_after": after_D
}
with torch.no_grad():
    fresh_y, fresh_x = G(x), F(y)
    updated = {
        "new_fake_y": float(fresh_y.item()),
        "new_fake_x": float(fresh_x.item()),
        "new_reconstruction_x": float(F(fresh_y).item()),
        "new_reconstruction_y": float(G(fresh_x).item())
    }

checks = {
    "G_total_matches_8_5897": abs(generator_record["loss_total"] - 8.5897) < 1e-12,
    "D_total_matches_0_54985": abs(discriminator_record["loss_total"] - 0.54985) < 1e-12,
    "frozen_D_weights_unchanged_during_G_step": before["D_X"] == after_G["D_X"] and before["D_Y"] == after_G["D_Y"],
    "G_and_F_changed_during_G_step": before["G"] != after_G["G"] and before["F"] != after_G["F"],
    "G_F_weights_unchanged_during_D_step": after_G["G"] == after_D["G"] and after_G["F"] == after_D["F"],
    "D_X_and_D_Y_changed_during_D_step": after_G["D_X"] != after_D["D_X"] and after_G["D_Y"] != after_D["D_Y"],
    "frozen_D_accumulates_no_parameter_gradients": generator_record["D_gradients_are_none"],
    "detached_fakes_leave_G_F_gradients_empty": discriminator_record["G_gradients_are_none"]
}
assert all(checks.values()), checks
report = {
    "purpose": "Teaching example: four affine networks, one full G/F step then one D step.",
    "torch_version": torch.__version__,
    "dtype": str(torch.get_default_dtype()),
    "cycle_weights_X_Y": [10.0, 10.0],
    "identity_weights_Y_X": [5.0, 5.0],
    "learning_rates_GF_D": [0.0001, 0.001],
    "parameter_order_each_network": ["weight", "bias"],
    "parameters_before": before,
    "generator_step": generator_record,
    "discriminator_step": discriminator_record,
    "fresh_outputs_after_updates": updated,
    "checks": checks,
}
output = Path("experiments/output/cycle-consistency/full-step.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
