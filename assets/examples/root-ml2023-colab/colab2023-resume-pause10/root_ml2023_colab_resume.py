"""2023 Colab extension: save Adam state and continue in a fresh process."""
from pathlib import Path
import argparse, json, os, subprocess, sys
import torch

ROOT = Path(__file__).resolve().parents[1]
DTYPE = torch.float64

def make_model(config):
    torch.set_num_threads(2)
    model = torch.nn.Linear(1, 1, dtype=DTYPE)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"],
        betas=(0.9, 0.999), eps=1e-8, weight_decay=0,
        foreach=False, fused=False,
    )
    return model, optimizer

def training_data():
    x = torch.tensor([[-1.5], [-0.5], [0.5], [1.5]], dtype=DTYPE)
    return x, 2 * x + 1

def snapshot(model, optimizer, completed_steps):
    x, y = training_data()
    with torch.no_grad():
        loss = torch.mean((model(x) - y) ** 2).item()
    state = {}
    for name, parameter in model.named_parameters():
        entry = optimizer.state.get(parameter, {})
        state[name] = {
            "value": parameter.detach().flatten().tolist(),
            "adam_step": int(entry["step"].item()) if entry else 0,
            "exp_avg": entry["exp_avg"].flatten().tolist() if entry else [0.0],
            "exp_avg_sq": entry["exp_avg_sq"].flatten().tolist() if entry else [0.0],
            "initialized": bool(entry),
        }
    return {"completed_steps": completed_steps, "mse": loss, "parameters": state}

def train(model, optimizer, start, stop):
    x, y = training_data()
    trace = [snapshot(model, optimizer, start)]
    for completed_steps in range(start + 1, stop + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.mean((model(x) - y) ** 2)
        loss.backward()
        optimizer.step()
        trace.append(snapshot(model, optimizer, completed_steps))
    return trace

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def resume_worker(checkpoint_path, mode, output_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model, optimizer = make_model(checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    if mode == "model-and-adam":
        optimizer.load_state_dict(checkpoint["optimizer"])
    trace = train(model, optimizer, checkpoint["completed_steps"], checkpoint["config"]["steps"])
    query = torch.tensor([[-1.0], [0.0], [1.0], [2.0]], dtype=DTYPE)
    with torch.no_grad():
        predictions = model(query).flatten().tolist()
    result = {"mode": mode, "process_id": os.getpid(), "trace": trace, "predictions": predictions}
    write_json(output_path, result)
    return result

def run_experiment(output, pause_step=10, steps=20, learning_rate=0.1):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = {"pause_step": pause_step, "steps": steps, "learning_rate": learning_rate,
              "optimizer": "Adam", "betas": [0.9, 0.999], "eps": 1e-8,
              "batch_size": 4, "dtype": "float64", "device": "cpu"}
    baseline, baseline_optimizer = make_model(config)
    full_trace = train(baseline, baseline_optimizer, 0, steps)
    partial, partial_optimizer = make_model(config)
    partial_trace = train(partial, partial_optimizer, 0, pause_step)
    checkpoint_path = output / "training-checkpoint.pt"
    torch.save({"completed_steps": pause_step, "model": partial.state_dict(),
                "optimizer": partial_optimizer.state_dict(), "config": config}, checkpoint_path)
    workers = {}
    commands = []
    for mode in ["model-and-adam", "model-only"]:
        result_path = output / (mode + ".json")
        argv = [sys.executable, str(Path(__file__).resolve()), "--worker", mode,
                "--checkpoint", str(checkpoint_path), "--worker-output", str(result_path)]
        completed = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
        workers[mode] = json.loads(result_path.read_text(encoding="utf-8"))
        commands.append({"mode": mode, "exit_code": completed.returncode,
                         "stdout": completed.stdout, "stderr": completed.stderr})
    query = torch.tensor([[-1.0], [0.0], [1.0], [2.0]], dtype=DTYPE)
    with torch.no_grad():
        baseline_predictions = baseline(query).flatten().tolist()
    comparison = {}
    for mode, worker in workers.items():
        differences = []
        for actual in worker["trace"]:
            expected = full_trace[actual["completed_steps"]]
            for name in ["weight", "bias"]:
                differences.append(abs(actual["parameters"][name]["value"][0] -
                                       expected["parameters"][name]["value"][0]))
        comparison[mode] = {
            "largest_parameter_difference_after_pause": max(differences),
            "final_mse": worker["trace"][-1]["mse"],
            "next_update": worker["trace"][1],
            "final": worker["trace"][-1],
        }
    result = {
        "config": config, "torch_version": torch.__version__, "python_version": sys.version,
        "parent_process_id": os.getpid(), "data": {"x": [-1.5, -0.5, 0.5, 1.5], "y": [-2, 0, 2, 4]},
        "baseline": {"trace": full_trace, "predictions": baseline_predictions},
        "partial": {"trace": partial_trace, "checkpoint": str(checkpoint_path)},
        "workers": workers, "subprocesses": commands, "comparison": comparison,
    }
    write_json(output / "results.json", result)
    return result

def make_figures(result, figure_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False,
                         "font.size": 12, "figure.dpi": 140})
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    pause = result["config"]["pause_step"]
    full = result["baseline"]["trace"]
    intact = result["workers"]["model-and-adam"]["trace"]
    reset = result["workers"]["model-only"]["trace"]
    colors = ["#2456a6", "#ee9741", "#b23c65"]
    labels = ["Uninterrupted", "Model + Adam", "Model only"]
    rows = [full, intact, reset]
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for tr, color, label, style in zip(rows, colors, labels, ["-", "--", ":"]):
        ax.plot([r["completed_steps"] for r in tr], [r["mse"] for r in tr],
                color=color, label=label, linestyle=style, linewidth=2.5)
    ax.axvline(pause, color="#777777", linewidth=1, alpha=.6)
    ax.set(xlabel="Completed parameter updates", ylabel="MSE on four training examples",
           title=f"Save at step {pause}; resume in a new process")
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(figure_dir / "01-loss.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    for ax, name, target in zip(axes, ["weight", "bias"], [2, 1]):
        for tr, color, label, style in zip(rows, colors, labels, ["-", "--", ":"]):
            ax.plot([r["completed_steps"] for r in tr],
                    [r["parameters"][name]["value"][0] for r in tr],
                    color=color, label=label, linestyle=style, linewidth=2.5)
        ax.axhline(target, color="#777777", linewidth=1, alpha=.6)
        ax.axvline(pause, color="#777777", linewidth=1, alpha=.4)
        ax.set(title="w: slope" if name == "weight" else "b: intercept", xlabel="Completed parameter updates")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=10)
    fig.suptitle("Starting from the same saved weights")
    fig.savefig(figure_dir / "02-parameters.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.7), constrained_layout=True)
    groups = [full[pause + 1], intact[1], reset[1]]
    fields = [("adam_step", "Adam step"), ("exp_avg", "m: first moment"), ("exp_avg_sq", "v: second moment")]
    for ax, (field, title) in zip(axes, fields):
        for i, (row, label, color) in enumerate(zip(groups, labels, colors)):
            vals = [row["parameters"][name][field] for name in ["weight", "bias"]]
            vals = [v[0] if isinstance(v, list) else v for v in vals]
            ax.bar(np.arange(2) + (i - 1) * .25, vals, width=.23, label=label, color=color)
        ax.set_xticks([0, 1], ["weight", "bias"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=9)
    axes[0].set_ylim(0, 1.6 * (pause + 1))
    fig.suptitle(f"Adam state after global update {pause + 1}")
    fig.savefig(figure_dir / "03-adam-state.png")
    plt.close(fig)
    return [str(figure_dir / name) for name in ["01-loss.png", "02-parameters.png", "03-adam-state.png"]]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/output/root-ml2023-colab/default")
    parser.add_argument("--pause-step", type=int, default=10)
    parser.add_argument("--figures", default="assets/experiments/root-ml2023-colab")
    parser.add_argument("--worker", choices=["model-and-adam", "model-only"])
    parser.add_argument("--checkpoint")
    parser.add_argument("--worker-output")
    args = parser.parse_args()
    if args.worker:
        resume_worker(args.checkpoint, args.worker, args.worker_output)
    else:
        result = run_experiment(args.output, pause_step=args.pause_step)
        sys.path.append(str(ROOT / ".venv/Lib/site-packages"))
        print(json.dumps({"config": result["config"], "comparison": result["comparison"],
                          "figures": make_figures(result, args.figures)}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
