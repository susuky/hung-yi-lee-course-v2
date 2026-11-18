"""SCE for the 2025 HW9 LoRA factors; inputs already include sqrt(alpha/r)."""
import torch

def sce_weight(task_tensors):
    energy = task_tensors.square().mean(dim=tuple(range(1, task_tensors.ndim)))
    total = energy.sum()
    if abs(total.item()) < 1e-6:
        return torch.ones_like(energy) / len(energy)
    return energy / total

def sce_mask(task_tensors, density):
    variance = task_tensors.var(dim=0, unbiased=False)
    if density <= 0:
        return torch.zeros_like(variance)
    if density >= 1:
        return torch.ones_like(variance)
    k = int(torch.count_nonzero(variance).item() * density)
    mask = torch.zeros_like(variance)
    if k:
        indices = torch.topk(variance.abs().reshape(-1), k).indices
        mask.reshape(-1)[indices] = 1
    return mask

def sce_details(task_tensors, density=1.0, majority_sign_method="total"):
    stacked = torch.stack(list(task_tensors))
    mask = sce_mask(stacked, density)
    selected = stacked * mask
    signs = selected.sign()
    votes = selected.sum(dim=0) if majority_sign_method == "total" else signs.sum(dim=0)
    majority = torch.where(votes >= 0, 1, -1)
    agreement = signs == majority
    coefficients = sce_weight(selected)
    broadcast = coefficients.reshape((len(coefficients),)+(1,)*(selected.ndim-1))
    remaining_weights = broadcast * agreement
    denominator = remaining_weights.sum(dim=0)
    result = (selected * remaining_weights).sum(dim=0) / denominator.clamp(min=1e-6)
    return {"variance":stacked.var(dim=0,unbiased=False),"mask":mask,"selected":selected,
            "coefficients":coefficients,"agreement":agreement,"denominator":denominator,"result":result}

def sce(task_tensors, density=1.0, majority_sign_method="total"):
    return sce_details(task_tensors, density, majority_sign_method)["result"]
