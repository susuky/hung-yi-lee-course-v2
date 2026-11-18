"""Read the saved 2025 HW4 run and try a tiny Qwen2 on real pixel sequences."""
from pathlib import Path
import json
import re
import math
import argparse
import torch
import transformers
from transformers import Qwen2Config, AutoModelForCausalLM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "sources/notebooks/root-spring-hw4-transformer2025-official.ipynb"
LOCAL = ROOT / "experiments/output/morning-transformer2026/results.json"
DATA = ROOT / "datasets/morning-transformer2026-pokemon/data.json"

def saved_history():
    notebook = json.loads(OFFICIAL.read_text(encoding="utf-8"))
    outputs = notebook["cells"][30]["outputs"]
    text = "".join("".join(o.get("text", [])) for o in outputs)
    loss = {int(e): float(v) for e, v in re.findall(r"Epoch (\d+)/50, Loss: ([0-9.]+)", text)}
    accuracy = {int(e): float(v) for e, v in re.findall(r"Epoch (\d+)/50, Reconstruction Accuracy: ([0-9.]+)", text)}
    saved = {int(e) for e in re.findall(r"Model saved at .*?Epoch: (\d+)\)", text)}
    return [{"epoch": e, "train_loss": loss[e], "reconstruction_accuracy": accuracy[e],
             "checkpoint_saved": e in saved} for e in sorted(loss)]

def highest_baseline(fid, pdr, year=2025):
    thresholds = {
        2025: [("strong", 73, .85), ("medium", 81, .5), ("simple", 84.5, .1)],
        2026: [("strong", 73, .85), ("medium", 80, .5), ("simple", 86, .1)],
    }
    for name, max_fid, min_pdr in thresholds[year]:
        if fid <= max_fid and pdr >= min_pdr:
            return name
    return "none"

def draw_curves(history, output):
    local = json.loads(LOCAL.read_text(encoding="utf-8"))["training"]
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 16, "axes.labelsize": 13})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), constrained_layout=True)
    epochs = [h["epoch"] for h in history]
    axes[0].plot(epochs, [h["train_loss"] for h in history], color="#27699e", lw=2.5,
                 label="2025 notebook: saved output")
    axes[0].plot([h["epoch"] for h in local["history"]],
                 [h["mean_batch_loss"] for h in local["history"]], color="#c0632c",
                 linestyle="--", lw=1.7, label="Local CPU run: same settings")
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Mean batch cross-entropy", ylim=(0, 4))
    axes[1].plot(epochs, [100*h["reconstruction_accuracy"] for h in history], color="#27699e",
                 lw=2.3, label="2025 notebook: all 50 epochs")
    snapshots = [h for h in local["snapshots"] if h["epoch"] > 0]
    axes[1].plot([h["epoch"] for h in snapshots],
                 [100*h["generated_suffix"]["pixel_accuracy"] for h in snapshots],
                 color="#c0632c", marker="o", linestyle="--", label="Local run: 6 sampled epochs")
    axes[1].axhline(41, color="#66717d", linestyle=":", lw=1.5, label="All-white suffix: 41%")
    axes[1].set(title="Greedy suffix reconstruction", xlabel="Epoch", ylabel="Accuracy (%)", ylim=(0, 50))
    for ax in axes:
        ax.set_xlim(1, 50)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=9, loc="lower left", frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)
    return str(output.relative_to(ROOT))

def qwen_example(kv_heads=2, seed=0, learning_rate=.001):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    data = json.loads(DATA.read_text(encoding="utf-8"))
    config = Qwen2Config(
        vocab_size=167, hidden_size=64, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=kv_heads,
        max_position_embeddings=400, bos_token_id=None, eos_token_id=None,
        pad_token_id=None, tie_word_embeddings=False, use_sliding_window=False,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config)
    full = torch.tensor([row["pixel_color"] for row in data["train"][:2]], dtype=torch.long)
    inputs, targets = full[:, :-1], full[:, 1:]
    model.train()
    logits = model(inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 167), targets.reshape(-1))
    loss.backward()
    first_q_grad = float(model.model.layers[0].self_attn.q_proj.weight.grad.norm())
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.1)
    optimizer.step()
    optimizer.zero_grad()
    prefix = torch.tensor([data["dev"][0]["pixel_color"][:240]], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        after = model(inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits
        after_loss = torch.nn.functional.cross_entropy(after.reshape(-1, 167), targets.reshape(-1))
        pref = model(prefix, attention_mask=torch.ones_like(prefix), use_cache=True)
        cache = pref.past_key_values.to_legacy_cache()
        complete = model.generate(input_ids=prefix, attention_mask=torch.ones_like(prefix),
                                  max_new_tokens=160, do_sample=False)
    parameter_groups = {
        "embedding": sum(p.numel() for p in model.model.embed_tokens.parameters()),
        "decoder_blocks": sum(p.numel() for p in model.model.layers.parameters()),
        "final_norm": sum(p.numel() for p in model.model.norm.parameters()),
        "output_head": sum(p.numel() for p in model.lm_head.parameters()),
    }
    return {
        "seed": seed, "kv_heads": kv_heads, "learning_rate": learning_rate,
        "training_examples": [data["train"][i]["id"] for i in range(2)], "optimizer_updates": 1,
        "parameters": sum(p.numel() for p in model.parameters()), "parameter_groups": parameter_groups,
        "qkv_bias_parameters": sum(p.numel() for n,p in model.named_parameters()
                                  if any(n.endswith(k) for k in ("q_proj.bias","k_proj.bias","v_proj.bias"))),
        "input_shape": list(inputs.shape), "logits_shape": list(logits.shape),
        "loss_before_update": float(loss.detach()), "loss_after_update_same_batch": float(after_loss),
        "first_q_gradient_norm": first_q_grad,
        "prefix_id": data["dev"][0]["id"], "prefix_shape": list(prefix.shape),
        "cache_shapes": [[list(k.shape),list(v.shape)] for k,v in cache],
        "cache_bytes": sum(t.numel()*t.element_size() for pair in cache for t in pair),
        "generated_shape": list(complete.shape), "prefix_preserved": bool(torch.equal(prefix,complete[:,:240])),
        "generated_suffix": complete[0,240:].tolist(),
        "scope": "One AdamW update on two training images; then a complete 160-token greedy continuation of dev_0."
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--output", default="experiments/output/spring-hw4-transformer2025/results.json")
    args=parser.parse_args()
    history=saved_history()
    result={"official_notebook":str(OFFICIAL.relative_to(ROOT)), "official_cell":30,
            "history":history, "min_training_loss":min(history,key=lambda h:h["train_loss"]),
            "max_reconstruction_accuracy":max(history,key=lambda h:h["reconstruction_accuracy"]),
            "min_reconstruction_accuracy":min(history,key=lambda h:h["reconstruction_accuracy"]),
            "threshold_examples":[{"fid":fid,"pdr":pdr,"2025":highest_baseline(fid,pdr,2025),
                                    "2026":highest_baseline(fid,pdr,2026)}
                                   for fid,pdr in [(80.5,.5),(85,.1),(73,.85),(72,.84)]],
            "curve":draw_curves(history,ROOT/"assets/experiments/spring-hw4-transformer2025/official-training-curves.png"),
            "qwen":qwen_example(kv_heads=args.kv_heads),
            "environment":{"torch":torch.__version__,"transformers":transformers.__version__,"device":"cpu","threads":2}}
    out=ROOT/args.output;out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"path":str(out.relative_to(ROOT)),"epochs":len(history),
                      "best_loss":result["min_training_loss"],"best_accuracy":result["max_reconstruction_accuracy"],
                      "qwen":{k:v for k,v in result["qwen"].items() if k!="generated_suffix"}},ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
