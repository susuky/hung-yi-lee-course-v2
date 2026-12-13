"""Replay the HW8/HW6 FT loss with controlled logits and the GPT2-XL tokenizer."""
from pathlib import Path
from types import SimpleNamespace
import ast
import json
import math
import numpy as np
import torch
from transformers import AutoTokenizer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "sources/notebooks/editing-spring2025-official.ipynb"
TOKENIZER = ROOT / "assets/materials/morning-editing2026/gpt2-xl-tokenizer"
FIGURES = ROOT / "assets/experiments/editing-spring2025"
OUTPUT = ROOT / "experiments/editing_spring2025"
LABELS = [" New", " York", " other"]
PROMPT = "My home is"
# Rows: after the prompt; after prompt + New; after prompt + York.
PROBABILITIES = [[0.6, 0.3, 0.1], [0.1, 0.8, 0.1], [0.2, 0.1, 0.7]]

def original_loss_block():
    """Read the selected, unchanged assignments from official cell 18 (zero-based)."""
    notebook = json.loads(OFFICIAL.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][18]["source"])
    function = next(n for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == "execute_ft")
    names = {"last_token_inds", "loss_mask", "bs", "probs", "loss"}
    nodes = [n for n in ast.walk(function) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    nodes.sort(key=lambda n: n.lineno)
    block = ast.Module(body=nodes, type_ignores=[])
    return compile(block, str(OFFICIAL) + ":cell18", "exec"), "\n".join(
        ast.get_source_segment(source, n) for n in nodes)

def replay_original(tok, label_ids, target_order, probabilities):
    ids = tok(PROMPT, return_tensors="pt")
    length = ids["input_ids"].shape[1]
    logits = torch.zeros((1, length, len(tok)), dtype=torch.float64)
    logits[:, -1, :] = -1e9
    logits[0, -1, label_ids] = torch.log(torch.tensor(probabilities, dtype=torch.float64))
    logits.requires_grad_(True)
    model = lambda **inputs: SimpleNamespace(logits=logits)
    target_ids = torch.tensor([[label_ids[i] for i in target_order]], dtype=torch.long)
    env = dict(torch=torch, model=model, tok=tok, inputs=ids, target_ids=target_ids)
    block, source = original_loss_block()
    exec(block, env)
    env["loss"].backward()
    gradient = logits.grad[0, -1, label_ids].detach().tolist()
    return {
        "target_order": target_order,
        "target_ids": target_ids[0].tolist(),
        "loss": env["loss"].item(),
        "last_position_logit_gradient": gradient,
        "gradient_absolute_sum_by_position": logits.grad.abs().sum(-1)[0].tolist(),
        "selected_position": env["last_token_inds"].item(),
        "input_ids": ids["input_ids"][0].tolist(),
        "source_block": source,
    }

def teacher_forced(target_order, probabilities):
    rows = [0, target_order[0] + 1] if len(target_order) == 2 else [0]
    logits = torch.log(torch.tensor([probabilities[i] for i in rows],
                                    dtype=torch.float64)).requires_grad_(True)
    log_probs = torch.log_softmax(logits, dim=-1)
    target = torch.tensor(target_order, dtype=torch.long)
    per_token = -log_probs[torch.arange(len(target_order)), target]
    loss = per_token.mean()
    loss.backward()
    return {
        "target_order": target_order,
        "conditioning_rows": rows,
        "per_token_nll": per_token.detach().tolist(),
        "loss": loss.item(),
        "sequence_probability": math.exp(-per_token.sum().item()),
        "logit_gradient_by_position": logits.grad.tolist(),
    }

def make_figures(result, figures=FIGURES):
    figures = Path(figures)
    figures.mkdir(parents=True, exist_ok=True)
    p = np.asarray(result["probabilities"])
    colors = ["#285e93", "#c46a30", "#7b8a93"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    ax = axes[0]
    ax.imshow(p, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for row in range(3):
        for col in range(3):
            ax.text(col, row, f"{p[row, col]:.2f}", ha="center", va="center",
                    color="white" if p[row, col] > .55 else "#172635", fontsize=16)
    ax.set_xticks(range(3), [s.strip() for s in LABELS])
    ax.set_yticks(range(3), ["prompt only", "prompt + New", "prompt + York"])
    ax.set_xlabel("Next token")
    ax.set_title("Controlled next-token probabilities", loc="left", fontweight="bold")
    ax = axes[1]
    keys = ["new_york", "york_new"]
    values = [result["original"][k]["loss"] for k in keys]
    conditioned = [result["teacher_forced"][k]["loss"] for k in keys]
    x = np.arange(2)
    ax.bar(x-.18, values, width=.36, color=colors[0], label="Official FT: one position")
    ax.bar(x+.18, conditioned, width=.36, color=colors[1], label="Teacher forcing: two positions")
    for xpos, v in list(zip(x-.18, values)) + list(zip(x+.18, conditioned)):
        ax.text(xpos, v+.025, f"{v:.4f}", ha="center", fontsize=11)
    ax.set_xticks(x, ["New → York", "York → New"])
    ax.set_ylim(0, max(values+conditioned)*1.32)
    ax.set_ylabel("Mean negative log probability")
    ax.set_title("Token order changes the conditioning", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    path = figures/"ft-position-loss.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), constrained_layout=True)
    shared = result["original"]["new_york"]["last_position_logit_gradient"]
    gradients = result["teacher_forced"]["new_york"]["logit_gradient_by_position"]
    all_gradients = shared + [x for row in gradients for x in row]
    limits = (min(all_gradients) - .12, max(all_gradients) + .12)
    ax = axes[0]
    ax.bar(np.arange(3), shared, color=colors)
    ax.axhline(0, color="#596873", lw=1)
    for i, v in enumerate(shared):
        ax.text(i, v + (.012 if v >= 0 else -.015), f"{v:+.3f}", ha="center",
                va="bottom" if v >= 0 else "top")
    ax.set_xticks(np.arange(3), [s.strip() for s in LABELS])
    ax.set_ylim(*limits)
    ax.set_ylabel("d loss / d logit")
    ax.set_title("Official FT: both targets at prompt end", loc="left", fontweight="bold")
    ax.text(.03,.94, "Gradient descent subtracts this value", transform=ax.transAxes,
            va="top", fontsize=10, color="#465a68")
    ax = axes[1]
    gradients = result["teacher_forced"]["new_york"]["logit_gradient_by_position"]
    x = np.arange(3)
    for row, (values, label) in enumerate(zip(gradients, ["predict New", "predict York after New"])):
        pos=x+(-.18 if row==0 else .18)
        ax.bar(pos, values, width=.36, color=colors[row], label=label)
        for i,v in zip(pos, values):
            ax.text(i,v+(.01 if v>=0 else -.015),f"{v:+.3f}",ha="center",
                    va="bottom" if v>=0 else "top",fontsize=10)
    ax.axhline(0,color="#596873",lw=1)
    ax.set_xticks(x,[s.strip() for s in LABELS])
    ax.set_ylim(*limits)
    ax.set_ylabel("d loss / d logit (mean over two tokens)")
    ax.set_title("Teacher forcing: a target at each position", loc="left",fontweight="bold")
    ax.legend(frameon=False,loc="upper right",fontsize=9)
    path2=figures/"ft-position-gradient.png"
    fig.savefig(path2,dpi=150,facecolor="white")
    plt.close(fig)
    return [path.relative_to(ROOT).as_posix(),path2.relative_to(ROOT).as_posix()]

def run_all(probabilities=None, figures=FIGURES, output=OUTPUT):
    probabilities = PROBABILITIES if probabilities is None else probabilities
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    label_ids = [tok.encode(s, add_special_tokens=False)[0] for s in LABELS]
    assert all(len(tok.encode(s, add_special_tokens=False)) == 1 for s in LABELS)
    target_ids = tok.encode(" New York", add_special_tokens=False)
    assert target_ids == label_ids[:2]
    # These logits are hand-set teaching inputs; only tokenization and the
    # selected official loss assignments are executed from the real materials.
    orders={"new_york":[0,1],"york_new":[1,0],"single_new":[0]}
    result={"scope":"official cell 18 loss assignments + hand-set logits + real tokenizer",
            "official_notebook":str(OFFICIAL.relative_to(ROOT)),
            "cell_index_zero_based":18,"labels":LABELS,"token_ids":label_ids,
            "prompt":PROMPT,"probabilities":probabilities,
            "original":{name:replay_original(tok,label_ids,order,probabilities[0])
                        for name,order in orders.items()},
            "teacher_forced":{name:teacher_forced(order,probabilities)
                              for name,order in orders.items()},
            "two_distinct_target_minimum_loss":math.log(2),
            "runtime":{"torch":torch.__version__,"numpy":np.__version__,
                       "device":"cpu","dtype":"float64"}}
    result["figures"]=make_figures(result,figures)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__ == "__main__":
    result=run_all()
    print(json.dumps({"token_ids":result["token_ids"],
                      "official_losses":{k:v["loss"] for k,v in result["original"].items()},
                      "teacher_forced_losses":{k:v["loss"] for k,v in result["teacher_forced"].items()},
                      "figures":result["figures"]},ensure_ascii=False))
