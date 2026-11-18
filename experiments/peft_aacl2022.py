"""Small, executable examples for AACL 2022 Part 4.

Run from the project root with:
    .qa\\torch-env\\Scripts\\python.exe experiments\\peft_aacl2022.py
"""
from pathlib import Path
import json
import math
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "output" / "peft-aacl2022"
FIG = ROOT / "assets" / "experiments" / "peft-aacl2022"
DTYPE = torch.float64


def lora_gradient_demo():
    """Show which factor first receives a gradient when B starts at zero."""
    x = torch.eye(4, dtype=DTYPE)
    base = nn.Parameter(torch.eye(4, dtype=DTYPE), requires_grad=False)
    target_delta = torch.diag(torch.tensor([3., 2., 0., 0.], dtype=DTYPE))
    y = x @ (base + target_delta).T
    rows = []
    for mode in ("random_A_zero_B", "zero_A_zero_B"):
        gen = torch.Generator().manual_seed(32)
        a = nn.Parameter(.1 * torch.randn(2, 4, generator=gen, dtype=DTYPE)
                         if mode == "random_A_zero_B" else torch.zeros(2, 4, dtype=DTYPE))
        b = nn.Parameter(torch.zeros(4, 2, dtype=DTYPE))
        opt = torch.optim.SGD([a, b], lr=.1)
        observations = []
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            prediction = x @ base.T + x @ a.T @ b.T
            loss = (prediction - y).square().mean()
            loss.backward()
            observations.append({
                "backward": step + 1,
                "loss_before_step": loss.item(),
                "A_gradient_norm": a.grad.norm().item(),
                "B_gradient_norm": b.grad.norm().item(),
                "base_gradient_is_none": base.grad is None,
            })
            opt.step()
        rows.append({"initialization": mode, "steps": observations})
    return rows


def fit_lora(rank, steps=600, target_diagonal=(3., 2., 0., 0.)):
    """Fit a specified diagonal update on all four coordinate-basis inputs."""
    gen = torch.Generator().manual_seed(32)
    x = torch.eye(4, dtype=DTYPE)
    base = nn.Parameter(torch.eye(4, dtype=DTYPE), requires_grad=False)
    target_delta = torch.diag(torch.tensor(target_diagonal, dtype=DTYPE))
    y = x @ (base + target_delta).T
    a = nn.Parameter(.1 * torch.randn(rank, 4, generator=gen, dtype=DTYPE))
    b = nn.Parameter(torch.zeros(4, rank, dtype=DTYPE))
    opt = torch.optim.Adam([a, b], lr=.05)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        prediction = x @ base.T + x @ a.T @ b.T
        loss = (prediction - y).square().mean()
        losses.append(loss.item())
        loss.backward()
        opt.step()
    with torch.no_grad():
        delta = b @ a
        prediction = x @ base.T + x @ a.T @ b.T
        merged_prediction = x @ (base + delta).T
        final_mse = (prediction - y).square().mean().item()
        return {
            "rank": rank,
            "steps": steps,
            "learning_rate": .05,
            "optimizer": "Adam",
            "training_inputs": "four rows of the 4x4 identity matrix",
            "target_delta": target_delta.tolist(),
            "learned_delta": delta.tolist(),
            "trainable_parameters": a.numel() + b.numel(),
            "final_mse": final_mse,
            "merged_output_max_absolute_difference": (prediction - merged_prediction).abs().max().item(),
            "base_gradient_is_none": base.grad is None,
            "loss_history": losses,
        }


def prefix_attention():
    """The scores below are already scaled q·k/sqrt(d_k)."""
    content_scores = np.log(np.array([2., 1.]))
    prefix_score = math.log(3.)
    content_values = np.array([[1., 0.], [0., 2.]])
    prefix_value = np.array([2., -1.])
    old_weights = np.exp(content_scores)
    old_weights /= old_weights.sum()
    all_scores = np.r_[prefix_score, content_scores]
    weights = np.exp(all_scores)
    weights /= weights.sum()
    old_output = old_weights @ content_values
    new_output = weights[0] * prefix_value + weights[1:] @ content_values
    mixture_output = (1 - weights[0]) * old_output + weights[0] * prefix_value
    return {
        "scaled_scores": {"prefix": prefix_score, "content": content_scores.tolist()},
        "exp_scores": [3., 2., 1.],
        "content_values": content_values.tolist(),
        "prefix_value": prefix_value.tolist(),
        "weights_before_prefix_content1_content2": [0., *old_weights.tolist()],
        "weights_after_prefix_content1_content2": weights.tolist(),
        "lambda_prefix_mass": weights[0].item(),
        "output_before": old_output.tolist(),
        "output_after": new_output.tolist(),
        "mixture_output": mixture_output.tolist(),
        "delta_output": (new_output - old_output).tolist(),
    }


def soft_prompt_gradient_demo(steps=100):
    """A trainable input vector learns through frozen key/value projections."""
    key = nn.Linear(2, 2, bias=False, dtype=DTYPE)
    value = nn.Linear(2, 2, bias=False, dtype=DTYPE)
    with torch.no_grad():
        key.weight.copy_(torch.tensor([[.4, -.2], [.3, .5]], dtype=DTYPE))
        value.weight.copy_(torch.tensor([[1., .2], [-.1, .8]], dtype=DTYPE))
    for layer in (key, value):
        layer.requires_grad_(False)
    content = torch.tensor([[.8, .2], [.1, 1.]], dtype=DTYPE)
    query = torch.tensor([1., -.5], dtype=DTYPE)
    target = torch.tensor([1.2, -.5], dtype=DTYPE)
    prompt = nn.Parameter(torch.tensor([[.2, -.3]], dtype=DTYPE))
    opt = torch.optim.SGD([prompt], lr=.2)
    losses, first_gradient = [], None
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        sequence = torch.cat([prompt, content], dim=0)
        scores = key(sequence) @ query / math.sqrt(2)
        weights = scores.softmax(dim=0)
        output = weights @ value(sequence)
        loss = (output - target).square().mean()
        losses.append(loss.item())
        loss.backward()
        if step == 0:
            first_gradient = prompt.grad.detach().tolist()
        opt.step()
    with torch.no_grad():
        sequence = torch.cat([prompt, content], dim=0)
        weights = (key(sequence) @ query / math.sqrt(2)).softmax(dim=0)
        output = weights @ value(sequence)
        return {
            "steps": steps, "learning_rate": .2, "optimizer": "SGD",
            "frozen_projection_parameters": sum(p.numel() for m in (key, value) for p in m.parameters()),
            "trainable_prompt_parameters": prompt.numel(),
            "first_prompt_gradient": first_gradient,
            "base_gradients_are_none": all(p.grad is None for m in (key, value) for p in m.parameters()),
            "first_loss": losses[0],
            "final_loss": (output - target).square().mean().item(),
            "learned_prompt": prompt.tolist(),
            "final_attention_weights": weights.tolist(),
            "final_output": output.tolist(),
            "target": target.tolist(),
        }


def parameter_counts():
    d, layers, rank, length = 768, 12, 8, 20
    adapter = 2 * layers * (2 * d * rank + d + rank)
    norm = layers * 2 * (2 * d)
    lora_qv = layers * 2 * rank * (d + d)
    lora_ffn = layers * 2 * rank * (d + 4 * d)
    prefix = 2 * length * d * layers
    soft = length * d
    head = d * 3 + 3
    base = 110_000_000
    tasks = 100
    return {
        "d_model": d, "layers": layers, "rank_or_bottleneck": rank, "prompt_length": length,
        "adapter_two_per_layer_with_bias": adapter,
        "two_layernorms_per_layer_scale_and_bias": norm,
        "three_class_head": head,
        "adapter_plus_layernorms_plus_head": adapter + norm + head,
        "lora_query_value_only_no_bias": lora_qv,
        "lora_both_ffn_projections_no_bias": lora_ffn,
        "prefix_saved_key_value_vectors": prefix,
        "soft_prompt_embeddings_only": soft,
        "storage_example": {
            "scope": "base weights and LoRA updates only, at 2 bytes per value",
            "base_parameters": base, "tasks": tasks,
            "full_copies_parameters": base * tasks,
            "shared_plus_lora_parameters": base + tasks * lora_qv,
            "full_copies_decimal_GB": 2 * base * tasks / 1e9,
            "shared_plus_lora_decimal_MB": 2 * (base + tasks * lora_qv) / 1e6,
        }
    }


def make_plots(results):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 17, "axes.labelsize": 14})
    fig, ax = plt.subplots(figsize=(10.8, 5.7), dpi=120)
    for row, color, style in zip(results["rank_fits"], ["#2450c8", "#c35000"], ["-", "--"]):
        ax.plot(range(1, row["steps"] + 1), row["loss_history"], color=color,
                linestyle=style, linewidth=2.3,
                label=f'Rank {row["rank"]}: {row["trainable_parameters"]} trainable values')
    ax.axhline(.25, color="#60656f", linestyle=":", linewidth=1.4, label="Best rank-1 MSE: 0.25")
    ax.set(xlabel="Optimizer step", ylabel="Mean squared error (16 output entries)",
           title="A rank-two update needs two independent directions", ylim=(-.025, .87))
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG / "lora-rank-fit.png")
    plt.close(fig)

    p = results["prefix_attention"]
    fig, ax = plt.subplots(figsize=(10.8, 5.7), dpi=120)
    x = np.arange(3)
    for offset, values, label, color, hatch in [
        (-.19, p["weights_before_prefix_content1_content2"], "Before prefix", "#2450c8", ""),
        (.19, p["weights_after_prefix_content1_content2"], "With prefix", "#c35000", "//"),
    ]:
        bars = ax.bar(x + offset, values, width=.38, color=color, hatch=hatch, label=label)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=5, fontsize=13)
    ax.set(xticks=x, xticklabels=["Prefix", "Content token 1", "Content token 2"],
           ylabel="Attention weight", ylim=(0, .8),
           title="One softmax shares probability across all keys")
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "prefix-attention-weights.png")
    plt.close(fig)


def run():
    torch.set_num_threads(2)
    results = {
        "scope": "Specified numerical learning examples; matrix data and attention scores are defined in this file.",
        "runtime": {"torch": torch.__version__, "dtype": "float64", "device": "cpu"},
        "lora_initialization": lora_gradient_demo(),
        "rank_fits": [fit_lora(1), fit_lora(2)],
        "prefix_attention": prefix_attention(),
        "soft_prompt": soft_prompt_gradient_demo(),
        "parameter_counts": parameter_counts(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    make_plots(results)
    concise = dict(results)
    concise["rank_fits"] = [{k: v for k, v in r.items() if k != "loss_history"} for r in results["rank_fits"]]
    print(json.dumps(concise, indent=2))
    return results


if __name__ == "__main__":
    run()
