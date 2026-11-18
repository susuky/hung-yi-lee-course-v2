"""Figures drawn from the 2022 HW7 run, including saved endpoint logits."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

COLORS = {"bert-base-chinese": "#176b8c", "bert-wwm-ext": "#c65f26"}
NAMES = {"bert-base-chinese": "BERT base", "bert-wwm-ext": "BERT WWM-ext"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def finish(fig, directory, filename):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)
    return path


def crop_positions(rows, plan, config, directory):
    row = rows["train"][0]
    a, b = row["answer_tokens"]
    width, length = config["width"], len(row["paragraph_ids"])
    center = max(0, min((a+b)//2 - width//2, length-width))
    selected = [x["paragraph_start"] for batch in plan for x in batch if x["id"] == row["id"]]
    positions = [center] + selected + list(range(0, length, config["stride"]))
    labels = ["Official center crop"] + [f"Training exposure {i+1}" for i in range(len(selected))]
    labels += [f"Full scan: start {s}" for s in range(0, length, config["stride"])]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for i, (start, label) in enumerate(zip(positions, labels)):
        color = "#176b8c" if i <= len(selected) else "#adbcc5"
        ax.broken_barh([(start, min(width, length-start))], (i-.28, .56), facecolors=color)
        if start <= a <= b < start + width:
            ax.broken_barh([(a, b-a+1)], (i-.34, .68), facecolors="#e8a42e")
    ax.axvline(a, color="#bd7620", ls=":", lw=1)
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlim=(-5, length+8),
           xlabel="Original paragraph token index", title=f"Train id {row['id']}: one answer, different visible context")
    ax.invert_yaxis()
    ax.text(.995, .015, f"Gold tokens {a}...{b}; paragraph {length}; width {width}; stride {config['stride']}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10)
    fig.tight_layout()
    return finish(fig, directory, "01-crops.png")


def training_loss(result, directory):
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    for name, value in result["models"].items():
        hist = value["history"]
        ax.plot([r["update"] for r in hist], [r["loss"] for r in hist], lw=1.6,
                color=COLORS[name], label=NAMES[name])
    ax.set(xlabel="Optimizer update", ylabel="Mean endpoint cross-entropy",
           title=f"Same {result['config']['updates']} batches and answer-containing crops")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    return finish(fig, directory, "02-loss.png")


def paired_outcomes(result, directory):
    data, labels = [], []
    for name, value in result["models"].items():
        p = value["after"]["predictions"]
        raw = [2 if not x["independent"]["valid_paragraph_span"] else
               int(x["correct"]["independent_decode"]) for x in p]
        joint = [int(x["correct"]["joint_offset"]) for x in p]
        data += [raw, joint]
        labels += [NAMES[name] + " / raw", NAMES[name] + " / joint"]
    fig, ax = plt.subplots(figsize=(12, 3.4))
    cmap = ListedColormap(["#dae1e6", "#238b66", "#da8f37"])
    ax.imshow(data, aspect="auto", cmap=cmap, norm=BoundaryNorm([-.5,.5,1.5,2.5], 3))
    ax.set(yticks=range(len(labels)), yticklabels=labels, xticks=range(len(result["dev_ids"])),
           xticklabels=result["dev_ids"], xlabel="Official dev question id",
           title="Every selected question stays in the comparison")
    ax.tick_params(axis="x", labelsize=9)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=cmap(i), label=t) for i,t in enumerate(
        ["Wrong text", "Exact match", "Invalid raw span"])],
        ncols=3, loc="upper center", bbox_to_anchor=(.5,-.24), frameon=False)
    fig.tight_layout()
    return finish(fig, directory, "03-paired-outcomes.png")


def endpoint_scores(result, directory, question_id=5):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), layout="constrained")
    cap = result["config"]["max_answer_length"]
    for ax, (name, value) in zip(axes, result["models"].items()):
        pred = next(x for x in value["after"]["predictions"] if x["id"] == question_id)
        joint, raw = pred["joint"], pred["independent"]
        trace = next(x for x in pred["score_trace"] if x["window"] == joint["window"])
        offset, count = trace["paragraph_offset"], trace["paragraph_count"]
        pos = np.arange(offset, offset+count)
        s = np.array(trace["start_logits"])[pos]
        e = np.array(trace["end_logits"])[pos]
        values = s[:,None] + e[None,:]
        legal = (pos[None,:] >= pos[:,None]) & (pos[None,:]-pos[:,None] < cap)
        cmap = matplotlib.colormaps["viridis"].copy()
        cmap.set_bad("#e1e4e6")
        im = ax.imshow(np.ma.masked_where(~legal,values), origin="lower", cmap=cmap,
                       extent=(offset-.5,offset+count-.5,offset-.5,offset+count-.5), aspect="equal")
        ax.scatter([joint["local_end"]],[joint["local_start"]],s=130, facecolors="none",
                   edgecolors="#f44755",linewidths=2, label="Best legal pair")
        if raw["window"] == joint["window"]:
            ax.scatter([raw["local_end"]],[raw["local_start"]],s=90,marker="x",
                       c="black", linewidths=2, label="Independent maxima")
        ax.set(xlabel="End index in 193-position input", ylabel="Start index in input",
               title=f"{NAMES[name]} / window {joint['window']} / cap {cap}")
        ax.set_xlim(offset-4, offset+count+2)
        ax.set_ylim(offset-4, offset+count+2)
        ax.legend(fontsize=8, loc="upper left", framealpha=.95)
        fig.colorbar(im, ax=ax, fraction=.046, pad=.025, label="Start logit + end logit")
    fig.suptitle(f"Dev id {question_id}: gray cells are excluded before argmax", fontsize=13)
    return finish(fig, directory, "04-endpoint-scores.png")
