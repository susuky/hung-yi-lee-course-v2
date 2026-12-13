"""Fixed-seed, shared-stream 2-D EBGAN / MAGAN v3 / BEGAN experiment."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
ALGORITHMS = ("EBGAN", "MAGAN", "BEGAN")
SNAPSHOT_STEPS = (0, 256, 1024, 4096)
CONFIG = {
    "seed": 2017, "samples": 2048, "batch_size": 128,
    "steps": 4096, "epochs": 256, "batches_per_epoch": 16,
    "pretrain_epochs_ebgan_magan": 2, "pretrain_updates": 32,
    "latent_size": 2, "evaluation_samples": 4096,
    "centers": 8, "radius": 2.0, "sigma": 0.08,
    "latent_distribution": "uniform[-1,1]^2",
    "energy": "per-sample Euclidean norm ||AE(x)-x||_2; batch mean",
    "generator_widths": [2, 64, 64, 2],
    "autoencoder_widths": [2, 64, 32, 1, 32, 64, 2],
    "activation": "ELU in hidden layers; linear bottleneck and outputs",
    "optimizer": "Adamax", "learning_rate": 5e-4,
    "betas": [0.5, 0.999], "epsilon": 1e-8, "weight_decay": 0.0,
    "gamma": 0.5, "lambda_k": 0.001, "k_initial": 0.0,
    "cpu_threads": 2, "pull_away_term": False,
    "margin_rule_version": "MAGAN arXiv:1704.03817v3 (2017-05-23), previousFake <= currentFake",
    "checkpoint_steps": list(SNAPSHOT_STEPS),
}


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 2)
        )

    def forward(self, z):
        return self.net(z)


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(2, 64), nn.ELU(), nn.Linear(64, 32), nn.ELU(), nn.Linear(32, 1)
        )
        self.decoder = nn.Sequential(
            nn.Linear(1, 32), nn.ELU(), nn.Linear(32, 64), nn.ELU(), nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def energy(autoencoder, x):
    return torch.linalg.vector_norm(autoencoder(x) - x, ord=2, dim=1)


def _output_dir(output_dir=None):
    return Path(output_dir) if output_dir is not None else OUT


def load_training_streams(output_dir=None):
    return torch.load(_output_dir(output_dir) / "training-streams.pt", map_location="cpu", weights_only=True)


def load_checkpoint(algorithm="EBGAN", step=4096, output_dir=None):
    """Return fixed keys: generator, autoencoder, metadata; never train."""
    algorithm = algorithm.upper()
    saved = torch.load(
        _output_dir(output_dir) / "training-checkpoints.pt",
        map_location="cpu", weights_only=True,
    )
    ckpt = saved["runs"][algorithm][str(int(step))]
    generator, autoencoder = Generator(), Autoencoder()
    generator.load_state_dict(ckpt["generator"])
    autoencoder.load_state_dict(ckpt["autoencoder"])
    generator.eval()
    autoencoder.eval()
    return {
        "generator": generator,
        "autoencoder": autoencoder,
        "metadata": {
            "algorithm": algorithm, "step": int(step), "config": saved["config"],
            "margin": ckpt["margin"], "k": ckpt["k"],
            "pretrain_updates": ckpt["pretrain_updates"],
        },
    }


def generate_samples(algorithm="EBGAN", step=4096, z=None, output_dir=None):
    """Use saved evaluation latent by default. Return float32 NumPy array (N,2)."""
    models = load_checkpoint(algorithm, step, output_dir)
    if z is None:
        z = load_training_streams(output_dir)["evaluation_z"]
    z = torch.as_tensor(z, dtype=torch.float32)
    with torch.no_grad():
        return models["generator"](z).cpu().numpy()


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _new_optimizer(model):
    return torch.optim.Adamax(
        model.parameters(), lr=CONFIG["learning_rate"],
        betas=tuple(CONFIG["betas"]), eps=CONFIG["epsilon"],
        weight_decay=CONFIG["weight_decay"],
    )


def _make_streams():
    # All draws are made once, before any algorithm is trained.
    rng = np.random.default_rng(CONFIG["seed"])
    angles = np.arange(8, dtype=np.float64) * (2 * np.pi / 8)
    centers = np.stack((2 * np.cos(angles), 2 * np.sin(angles)), axis=1).astype(np.float32)
    labels = np.repeat(np.arange(8), 256)
    data = (centers[labels] + rng.normal(0, CONFIG["sigma"], (2048, 2))).astype(np.float32)
    streams = {
        "data": torch.from_numpy(data),
        "centers": torch.from_numpy(centers),
        "labels": torch.from_numpy(labels),
        "pretrain_indices": torch.from_numpy(np.stack([rng.permutation(2048) for _ in range(2)])),
        "epoch_indices": torch.from_numpy(np.stack([rng.permutation(2048) for _ in range(256)])),
        "z_discriminator": torch.from_numpy(rng.uniform(-1, 1, (4096, 128, 2)).astype(np.float32)),
        "z_generator": torch.from_numpy(rng.uniform(-1, 1, (4096, 128, 2)).astype(np.float32)),
        "evaluation_z": torch.from_numpy(rng.uniform(-1, 1, (4096, 2)).astype(np.float32)),
        "config": copy.deepcopy(CONFIG),
    }
    torch.manual_seed(CONFIG["seed"])
    generator, autoencoder = Generator(), Autoencoder()
    streams["initial_generator"] = copy.deepcopy(generator.state_dict())
    streams["initial_autoencoder"] = copy.deepcopy(autoencoder.state_dict())
    return streams


def _distribution_metrics(samples, centers):
    distances_to_centers = np.linalg.norm(samples[:, None, :] - centers[None, :, :], axis=2)
    nearest = np.argmin(distances_to_centers, axis=1)
    distance = distances_to_centers[np.arange(len(samples)), nearest]
    near = distance <= 3 * CONFIG["sigma"]
    all_counts = np.bincount(nearest, minlength=8)
    near_counts = np.bincount(nearest[near], minlength=8)
    metrics = {
        "count": int(len(samples)),
        "nearest_center_counts": all_counts.tolist(),
        "within_3sigma_counts": near_counts.tolist(),
        "within_3sigma_radius": float(3 * CONFIG["sigma"]),
        "within_3sigma_count": int(near.sum()),
        "within_3sigma_fraction": float(near.mean()),
        "modes_with_at_least_one_near_sample": int((near_counts > 0).sum()),
        "distance_mean": float(distance.mean()),
        "distance_median": float(np.median(distance)),
        "distance_p90": float(np.quantile(distance, 0.9)),
        "distance_p95": float(np.quantile(distance, 0.95)),
        "distance_max": float(distance.max()),
    }
    return metrics, nearest, distance


def run_training(output_dir=None):
    out = _output_dir(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(CONFIG["cpu_threads"])
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    _write_json(out / "training-config.json", CONFIG)
    streams = _make_streams()
    torch.save(streams, out / "training-streams.pt")
    data, centers = streams["data"], streams["centers"]
    arrays = {
        "data": data.numpy(), "centers": centers.numpy(), "labels": streams["labels"].numpy(),
        "evaluation_z": streams["evaluation_z"].numpy(),
    }
    saved = {"config": copy.deepcopy(CONFIG), "runs": {}}
    metrics = {
        "config": copy.deepcopy(CONFIG),
        "phases": {
            "EBGAN_MAGAN": "D real/fake stats: before D step; G fake stats: after D step and before G step",
            "MAGAN_epoch": "16 equally sized batches; meanReal averages D pre-update energies, meanFake averages G pre-update energies after each D step",
            "BEGAN": "D and G gradients both computed at the same pre-update parameter state; D step, G step, then clipped k update using pre-update real and fakeG energy",
            "step0": "EBGAN/MAGAN after 32 real-only AE updates; BEGAN at common initial weights",
        },
        "comparison": "One fixed-seed shared-configuration teaching experiment; all three raw results retained.",
        "environment": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform()},
        "runs": {},
    }
    history_all = []
    for algorithm in ALGORITHMS:
        run_start = time.perf_counter()
        G, D = Generator(), Autoencoder()
        G.load_state_dict(streams["initial_generator"])
        D.load_state_dict(streams["initial_autoencoder"])
        opt_g, opt_d = _new_optimizer(G), _new_optimizer(D)
        pretrain_rows = []
        pretrain_updates = 0
        if algorithm in ("EBGAN", "MAGAN"):
            for ep, order in enumerate(streams["pretrain_indices"], 1):
                for j in range(16):
                    x = data[order[j * 128:(j + 1) * 128]]
                    opt_d.zero_grad(set_to_none=True)
                    loss = energy(D, x).mean()
                    loss.backward()
                    opt_d.step()
                    pretrain_updates += 1
                    pretrain_rows.append({"epoch": ep, "update": pretrain_updates, "real_energy_before_step": float(loss.detach())})
            with torch.no_grad():
                margin = float(energy(D, data).mean())
        else:
            margin = None
        initial_margin = margin
        k = 0.0
        previous_fake = math.inf
        history, epoch_rows = [], []
        saved["runs"][algorithm] = {}
        run_metrics = {"initial_margin": initial_margin, "pretrain_updates": pretrain_updates, "snapshots": {}, "gradient_checks_first_step": {}}
        metrics["runs"][algorithm] = run_metrics

        def snapshot(step):
            with torch.no_grad():
                samples = G(streams["evaluation_z"]).numpy()
                real_energies = energy(D, data).numpy()
                fake_energies = energy(D, torch.from_numpy(samples)).numpy()
            values, nearest, distances = _distribution_metrics(samples, centers.numpy())
            values.update({"real_energy": float(real_energies.mean()), "fake_energy": float(fake_energies.mean()), "margin": margin, "k": k})
            if algorithm == "BEGAN":
                values["balance_eval"] = CONFIG["gamma"] * values["real_energy"] - values["fake_energy"]
                values["M_global_eval"] = values["real_energy"] + abs(values["balance_eval"])
            run_metrics["snapshots"][str(step)] = values
            prefix = f"{algorithm}_step{step}"
            arrays[f"{prefix}_samples"] = samples
            arrays[f"{prefix}_distances"] = distances
            arrays[f"{prefix}_nearest"] = nearest
            arrays[f"{prefix}_real_energies"] = real_energies
            arrays[f"{prefix}_fake_energies"] = fake_energies
            saved["runs"][algorithm][str(step)] = {
                "generator": copy.deepcopy(G.state_dict()), "autoencoder": copy.deepcopy(D.state_dict()),
                "optimizer_generator": copy.deepcopy(opt_g.state_dict()), "optimizer_autoencoder": copy.deepcopy(opt_d.state_dict()),
                "margin": margin, "k": k, "step": step, "pretrain_updates": pretrain_updates,
            }
            print(json.dumps({"algorithm": algorithm, "step": step, "real_energy": values["real_energy"], "fake_energy": values["fake_energy"], "within_3sigma": values["within_3sigma_fraction"], "near_mode_counts": values["within_3sigma_counts"], "margin": margin, "k": k}), flush=True)
            # Save actual completed stages so the notebook can read them as they finish.
            torch.save(saved, out / "training-checkpoints.pt")
            np.savez_compressed(out / "training-snapshots.npz", **arrays)
            _write_json(out / "training-metrics.json", metrics)

        snapshot(0)
        epoch_real, epoch_fake = [], []
        for index in range(CONFIG["steps"]):
            step = index + 1
            ep, batch = divmod(index, 16)
            order = streams["epoch_indices"][ep]
            x = data[order[batch * 128:(batch + 1) * 128]]
            z_d, z_g = streams["z_discriminator"][index], streams["z_generator"][index]
            margin_used, k_used = margin, k
            opt_d.zero_grad(set_to_none=True)
            opt_g.zero_grad(set_to_none=True)
            real = energy(D, x)
            fake_d = energy(D, G(z_d).detach())
            real_mean, fake_d_mean = real.mean(), fake_d.mean()
            if algorithm == "BEGAN":
                d_loss = real_mean - k_used * fake_d_mean
            else:
                d_loss = real_mean + torch.relu(margin_used - fake_d).mean()
            d_loss.backward()
            if step == 1:
                run_metrics["gradient_checks_first_step"]["generator_has_no_gradient_from_D_loss"] = all(p.grad is None for p in G.parameters())
            if algorithm != "BEGAN":
                opt_d.step()
            # Keep the input derivative through D while omitting gradients for D parameters.
            for parameter in D.parameters():
                parameter.requires_grad_(False)
            fake_g = energy(D, G(z_g))
            g_loss = fake_g.mean()
            g_loss.backward()
            if step == 1:
                run_metrics["gradient_checks_first_step"]["generator_gradient_l2"] = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in G.parameters() if p.grad is not None)))
            for parameter in D.parameters():
                parameter.requires_grad_(True)
            if algorithm == "BEGAN":
                opt_d.step()
            opt_g.step()
            real_value = float(real_mean.detach())
            fake_d_value = float(fake_d_mean.detach())
            fake_g_value = float(g_loss.detach())
            global_measure = None
            balance = None
            if algorithm == "BEGAN":
                balance = CONFIG["gamma"] * real_value - fake_g_value
                global_measure = real_value + abs(balance)
                k = max(0.0, min(1.0, k_used + CONFIG["lambda_k"] * balance))
            epoch_real.append(real_value)
            epoch_fake.append(fake_g_value)
            if batch == 15:
                mean_real, mean_fake = float(np.mean(epoch_real)), float(np.mean(epoch_fake))
                if algorithm == "MAGAN":
                    c1 = mean_real < margin
                    c2 = mean_real < mean_fake
                    c3 = previous_fake <= mean_fake
                    margin_before = margin
                    if c1 and c2 and c3:
                        margin = mean_real
                    epoch_rows.append({
                        "epoch": ep + 1, "step": step,
                        "mean_real": mean_real, "mean_fake": mean_fake,
                        "previous_fake": None if math.isinf(previous_fake) else previous_fake,
                        "previous_fake_initially_infinite": math.isinf(previous_fake),
                        "real_below_margin": c1, "real_below_fake": c2,
                        "previous_fake_le_current_fake": c3,
                        "margin_changed": bool(c1 and c2 and c3),
                        "margin_before": margin_before, "margin_after": margin,
                    })
                    previous_fake = mean_fake
                epoch_real, epoch_fake = [], []
            row = {
                "algorithm": algorithm, "step": step, "epoch": ep + 1,
                "real_energy_D_before": real_value,
                "fake_energy_D_before": fake_d_value,
                "fake_energy_G_before": fake_g_value,
                "D_loss": float(d_loss.detach()), "G_loss": fake_g_value,
                "margin_used": margin_used, "margin_next": margin,
                "k_used": k_used if algorithm == "BEGAN" else None,
                "k_next": k if algorithm == "BEGAN" else None,
                "balance": balance, "M_global": global_measure,
            }
            history.append(row)
            if step in SNAPSHOT_STEPS:
                snapshot(step)
            elif step % 512 == 0:
                print(json.dumps({"algorithm": algorithm, "step": step, "D_loss": row["D_loss"], "G_loss": row["G_loss"], "margin": margin, "k": k}), flush=True)
        history_all.extend(history)
        _write_csv(out / f"training-{algorithm.lower()}-history.csv", history)
        if pretrain_rows:
            _write_csv(out / f"training-{algorithm.lower()}-pretrain.csv", pretrain_rows)
        if epoch_rows:
            _write_csv(out / "training-magan-epochs.csv", epoch_rows)
        run_metrics["margin_changes"] = sum(int(x["margin_changed"]) for x in epoch_rows)
        run_metrics["runtime_seconds"] = time.perf_counter() - run_start
        run_metrics["final_margin"] = margin
        run_metrics["final_k"] = k
        print(json.dumps({"algorithm": algorithm, "completed_updates": len(history), "seconds": run_metrics["runtime_seconds"]}), flush=True)

    # One common square shows every saved generated point, plus the real data.
    all_points = np.concatenate([arrays["data"]] + [arrays[f"{a}_step{s}_samples"] for a in ALGORITHMS for s in SNAPSHOT_STEPS])
    bound = max(2.6, float(np.max(np.abs(all_points))) * 1.06)
    axis = np.linspace(-bound, bound, 161, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    grid = torch.from_numpy(np.stack((xx.ravel(), yy.ravel()), axis=1))
    arrays["grid_axis"] = axis
    for algorithm in ALGORITHMS:
        for step in SNAPSHOT_STEPS:
            models = load_checkpoint(algorithm, step, out)
            with torch.no_grad():
                grid_energy = torch.cat([energy(models["autoencoder"], batch) for batch in grid.split(2048)]).numpy()
            arrays[f"{algorithm}_step{step}_energy_grid"] = grid_energy.reshape(161, 161)
    np.savez_compressed(out / "training-snapshots.npz", **arrays)
    _write_csv(out / "training-history.csv", history_all)
    reproduce = []
    for algorithm in ALGORITHMS:
        for step in SNAPSHOT_STEPS:
            fresh = generate_samples(algorithm, step, output_dir=out)
            reference = arrays[f"{algorithm}_step{step}_samples"]
            reproduce.append({"algorithm": algorithm, "step": step, "samples": len(fresh), "max_abs_difference": float(np.max(np.abs(fresh - reference)))})
    metrics["checkpoint_reproduction"] = reproduce
    metrics["plot_bounds"] = [-bound, bound]
    metrics["parameter_counts"] = {
        "generator": sum(p.numel() for p in Generator().parameters()),
        "autoencoder": sum(p.numel() for p in Autoencoder().parameters()),
    }
    metrics["runtime_seconds"] = time.perf_counter() - start
    metrics["completed"] = True
    metrics["command"] = sys.argv
    _write_json(out / "training-metrics.json", metrics)
    print(json.dumps({"completed": True, "total_adversarial_updates": len(history_all), "seconds": metrics["runtime_seconds"], "reproductions": reproduce}), flush=True)
    return metrics



def plot_training(output_dir=None, figure_dir=None):
    """Draw eight figures from saved arrays/checkpoints; perform no training."""
    import shutil
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Circle

    out = _output_dir(output_dir)
    target = Path(figure_dir) if figure_dir is not None else None
    if target is not None:
        target.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    archive = np.load(out / "training-snapshots.npz")
    arrays = {key: archive[key] for key in archive.files}
    archive.close()
    metrics = json.loads((out / "training-metrics.json").read_text(encoding="utf-8"))
    data, centers = arrays["data"], arrays["centers"]
    near_radius, zoom_bound = 0.24, 2.6
    colors = {"EBGAN": "#2469a2", "MAGAN": "#8053a4", "BEGAN": "#16836b"}
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 9, "savefig.facecolor": "white",
    })
    produced = []

    def save(fig, stem):
        name = f"training-{stem}.png"
        fig.savefig(out / name, dpi=140, bbox_inches="tight")
        plt.close(fig)
        webp = name.replace(".png", ".webp")
        with Image.open(out / name) as raster:
            raster.convert("RGB").save(out / webp, "WEBP", lossless=True, method=6)
        if target is not None:
            shutil.copy2(out / name, target / name)
            shutil.copy2(out / webp, target / webp)
        produced.append(name)

    def reference(ax, bound, labels=False, gray_data=True):
        if gray_data:
            ax.scatter(data[:, 0], data[:, 1], s=2, color="#b5bcc4", alpha=0.4, linewidths=0, rasterized=True)
        ax.scatter(centers[:, 0], centers[:, 1], marker="+", color="#172432", s=38, linewidths=1, zorder=5)
        for index, (cx, cy) in enumerate(centers):
            ax.add_patch(Circle((cx, cy), near_radius, fill=False, edgecolor="#576675", linewidth=0.8, linestyle="--", alpha=0.8))
            if labels:
                ax.annotate(str(index), (cx, cy), xytext=(7, 7), textcoords="offset points", fontsize=10, weight="bold")
        ax.set(xlim=(-bound, bound), ylim=(-bound, bound), aspect="equal")
        ax.grid(alpha=0.12)

    # 1. Original data, mode numbering, and the actual radius used by the counts.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    palette = plt.get_cmap("tab10")
    for mode in range(8):
        pts = data[arrays["labels"] == mode]
        axes[0].scatter(pts[:, 0], pts[:, 1], s=6, color=palette(mode), alpha=0.6, linewidths=0)
    reference(axes[0], zoom_bound, labels=True, gray_data=False)
    axes[0].set(title="2,048 real points; mode IDs 0..7", xlabel="x", ylabel="y")
    axes[1].bar(np.arange(8), np.bincount(arrays["labels"], minlength=8), color=[palette(i) for i in range(8)])
    axes[1].set(xticks=np.arange(8), ylim=(0, 310), xlabel="Mode ID", ylabel="Real-point count", title="256 points per mode")
    for i in range(8):
        axes[1].text(i, 263, "256", ha="center", va="bottom")
    axes[1].text(0.5, 0.96, "Dashed circles: distance <= 0.24 = 3 sigma", transform=axes[1].transAxes, ha="center", fontsize=10)
    fig.suptitle("Seed 2017 | radius 2 | Gaussian sigma 0.08", fontsize=14)
    save(fig, "data")

    # 2 / 3. The full view includes outliers; the zoom explicitly counts omissions.
    for zoom in (False, True):
        bound = zoom_bound if zoom else metrics["plot_bounds"][1]
        fig, axes = plt.subplots(3, 4, figsize=(14.5, 10.6), constrained_layout=True)
        for row, algorithm in enumerate(ALGORITHMS):
            for col, step in enumerate(SNAPSHOT_STEPS):
                ax = axes[row, col]
                p = arrays[f"{algorithm}_step{step}_samples"]
                reference(ax, bound)
                ax.scatter(p[:, 0], p[:, 1], s=2.7, color=colors[algorithm], alpha=0.5, linewidths=0, rasterized=True)
                value = metrics["runs"][algorithm]["snapshots"][str(step)]
                outside = int((np.abs(p).max(axis=1) > bound).sum())
                text = f"near: {value['within_3sigma_count']:,}/4,096"
                if zoom:
                    text += f"\noutside window: {outside:,}"
                ax.set_title(f"{algorithm} | step {step:,}\n" + text.replace("\n", " | "), color=colors[algorithm], fontsize=9.5)
                if col == 0:
                    ax.set_ylabel("y")
                if row == 2:
                    ax.set_xlabel("x")
        label = "Zoom: x,y in [-2.6,2.6]" if zoom else "Shared full view: every saved point is in frame"
        fig.suptitle(f"{label}\nGray: real points | color: generated points | circles: radius 0.24", fontsize=14)
        save(fig, "samples-zoom" if zoom else "samples-full")

    # 4. Higher-resolution energy in the region around the eight true modes.
    local_axis = np.linspace(-zoom_bound, zoom_bound, 161, dtype=np.float32)
    xx, yy = np.meshgrid(local_axis, local_axis)
    local_grid = torch.from_numpy(np.stack([xx.ravel(), yy.ravel()], axis=1))
    arrays["zoom_grid_axis"] = local_axis
    for algorithm in ALGORITHMS:
        for step in SNAPSHOT_STEPS:
            loaded = load_checkpoint(algorithm, step, out)
            with torch.no_grad():
                vals = torch.cat([energy(loaded["autoencoder"], batch) for batch in local_grid.split(2048)]).numpy()
            arrays[f"{algorithm}_step{step}_energy_zoom"] = vals.reshape(161, 161)
    max_energy = max(float(arrays[f"{a}_step{s}_energy_zoom"].max()) for a in ALGORITHMS for s in SNAPSHOT_STEPS)
    norm = Normalize(vmin=0, vmax=max_energy)
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 10.6), constrained_layout=True)
    for row, algorithm in enumerate(ALGORITHMS):
        for col, step in enumerate(SNAPSHOT_STEPS):
            ax = axes[row, col]
            values = arrays[f"{algorithm}_step{step}_energy_zoom"]
            im = ax.pcolormesh(local_axis, local_axis, values, shading="auto", cmap="viridis", norm=norm, rasterized=True)
            ax.scatter(centers[:, 0], centers[:, 1], color="white", marker="+", s=55, linewidths=1.2)
            for cx, cy in centers:
                ax.add_patch(Circle((cx, cy), near_radius, fill=False, edgecolor="white", linewidth=0.7, linestyle="--", alpha=0.8))
            ax.set(xlim=(-zoom_bound, zoom_bound), ylim=(-zoom_bound, zoom_bound), aspect="equal", title=f"{algorithm} | step {step:,}")
            if col == 0:
                ax.set_ylabel("y")
            if row == 2:
                ax.set_xlabel("x")
    fig.colorbar(im, ax=axes, shrink=0.82, label="AE residual norm (same linear scale)")
    fig.suptitle("Energy around the real modes | x,y in [-2.6,2.6]\nWhite crosses: centers; dashed circles: radius 0.24", fontsize=14)
    save(fig, "energy-surfaces")
    np.savez_compressed(out / "training-snapshots.npz", **arrays)

    def read_history(algorithm):
        with (out / f"training-{algorithm.lower()}-history.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        return {key: np.array([float(row[key]) if row[key] else np.nan for row in rows]) for key in rows[0] if key != "algorithm"}

    histories = {algorithm: read_history(algorithm) for algorithm in ALGORITHMS}

    def trace(ax, x, y, color, label):
        ax.plot(x, y, color=color, alpha=0.17, linewidth=0.55)
        ax.plot(x.reshape(-1, 16).mean(axis=1), y.reshape(-1, 16).mean(axis=1), color=color, linewidth=1.5, label=label)

    # 5. Raw per-step curves plus epoch means; no discarded steps.
    fig, axes = plt.subplots(3, 2, figsize=(13.3, 10.4), constrained_layout=True)
    for row, algorithm in enumerate(ALGORITHMS):
        h = histories[algorithm]
        trace(axes[row, 0], h["step"], h["real_energy_D_before"], "#2469a2", "real (before D)")
        trace(axes[row, 0], h["step"], h["fake_energy_G_before"], "#d56e25", "fake (before G)")
        trace(axes[row, 1], h["step"], h["D_loss"], "#16836b", "D loss")
        trace(axes[row, 1], h["step"], h["G_loss"], "#d56e25", "G loss")
        for col, label in enumerate(("Energy", "Objective")):
            ax = axes[row, col]
            ax.set(title=f"{algorithm} | {label}", xlabel="Adversarial update", ylabel=label, xlim=(1, 4096))
            ax.legend(loc="upper right")
            ax.grid(alpha=0.15)
    fig.suptitle("Every update (faint) and each 16-step epoch mean (solid)\nEBGAN/MAGAN: D then G; BEGAN: both gradients before either step", fontsize=13)
    save(fig, "histories")

    # 6. Margin, k, and Mglobal, aligned to the actual controls used by each step.
    fig, axes = plt.subplots(3, 1, figsize=(11.8, 10.2), constrained_layout=True)
    for algorithm in ("EBGAN", "MAGAN"):
        h = histories[algorithm]
        axes[0].step(h["step"], h["margin_next"], where="post", color=colors[algorithm], label=algorithm)
    axes[0].set(ylabel="Margin after update", title="MAGAN checks three conditions every 16 steps")
    axes[0].legend()
    h = histories["BEGAN"]
    axes[1].plot(h["step"], h["k_next"], color=colors["BEGAN"])
    axes[1].set(ylabel="k after update", title="BEGAN: k <- clip(k + 0.001 * (0.5*real - fakeG), 0, 1)")
    trace(axes[2], h["step"], h["M_global"], colors["BEGAN"], "M_global")
    for step in (1024, 4096):
        value = float(h["M_global"][step - 1])
        axes[2].plot(step, value, "o", color="#ba3b35", markersize=4)
        axes[2].annotate(f"{step}: {value:.6f}", (step, value), xytext=(-7 if step == 4096 else 7, 14), textcoords="offset points", ha="right" if step == 4096 else "left", fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    axes[2].set(ylabel="M_global", title="BEGAN pre-update batch: real + abs(0.5*real - fakeG)")
    for ax in axes:
        ax.set(xlim=(0, 4160), xlabel="Adversarial update")
        ax.grid(alpha=0.15)
    fig.suptitle("Controller history | all 4,096 updates", fontsize=14)
    save(fig, "controls")

    # 7. Nearest-center assignments and near-circle counts are visibly separate.
    fig, axes = plt.subplots(3, 2, figsize=(12.9, 10.5), constrained_layout=True)
    for row, algorithm in enumerate(ALGORITHMS):
        m = metrics["runs"][algorithm]["snapshots"]["4096"]
        counts = [m["nearest_center_counts"], m["within_3sigma_counts"]]
        ymax = max(650, max(counts[0]) * 1.17)
        for col in range(2):
            ax = axes[row, col]
            ax.bar(np.arange(8), counts[col], color=colors[algorithm], alpha=0.88)
            for mode, value in enumerate(counts[col]):
                ax.text(mode, value + ymax * 0.025, str(value), ha="center", va="bottom", fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.95})
            ax.axhline(512, color="#687483", linestyle="--", linewidth=0.9)
            ax.set(xticks=np.arange(8), ylim=(0, ymax), xlabel="Mode ID (0..7)", ylabel="Generated-point count")
            ax.set_title(f"{algorithm}: " + ("all nearest-center assignments" if col == 0 else "distance <= 0.24 only"))
            ax.text(0.99, 0.97, f"sum = {sum(counts[col]):,}", transform=ax.transAxes, ha="right", va="top", fontsize=10)
    fig.suptitle("Step 4,096 | 4,096 latent samples\nDashed line: 512 points per mode for equal allocation", fontsize=14)
    save(fig, "mode-counts")

    # 8. Final distances and the two saved BEGAN states near mode 3.
    fig, axes = plt.subplots(2, 2, figsize=(12.9, 9.6), constrained_layout=True)
    distance_max = max(float(arrays[f"{a}_step4096_distances"].max()) for a in ALGORITHMS)
    for algorithm in ALGORITHMS:
        d = np.sort(arrays[f"{algorithm}_step4096_distances"])
        y = np.r_[0.0, np.arange(1, len(d) + 1) / len(d), 1.0]
        x_cdf = np.r_[0.0, d, distance_max * 1.04]
        for ax in axes[0]:
            ax.step(x_cdf, y, where="post", color=colors[algorithm], linewidth=1.6, label=algorithm)
    for col, ax in enumerate(axes[0]):
        ax.axvline(near_radius, color="#687483", linestyle="--", linewidth=1)
        ax.set(xlim=(0, distance_max * 1.04 if col == 0 else 0.65), ylim=(0, 1.03), xlabel="Distance to nearest center", ylabel="Fraction at or below distance", title="Final distances: full range" if col == 0 else "Final distances: zoom")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.15)
    center = centers[3]
    for col, step in enumerate((1024, 4096)):
        ax = axes[1, col]
        selected_real = data[arrays["labels"] == 3]
        p = arrays[f"BEGAN_step{step}_samples"]
        ax.scatter(selected_real[:, 0], selected_real[:, 1], s=7, color="#aeb7c1", alpha=0.5, linewidths=0, label="real mode 3")
        ax.scatter(p[:, 0], p[:, 1], s=3, color=colors["BEGAN"], alpha=0.5, linewidths=0, label="all 4,096 generated")
        ax.add_patch(Circle(center, near_radius, fill=False, edgecolor="#2a3441", linewidth=1.4, linestyle="--"))
        ax.scatter([center[0]], [center[1]], marker="+", s=90, color="#172432", linewidths=1.4)
        m = metrics["runs"]["BEGAN"]["snapshots"][str(step)]
        ax.set(xlim=(center[0] - 0.42, center[0] + 0.42), ylim=(center[1] - 0.42, center[1] + 0.42), aspect="equal", xlabel="x", ylabel="y")
        ax.set_title(f"BEGAN step {step:,}: {m['within_3sigma_count']:,}/4,096 inside radius 0.24\nM_eval = {m['M_global_eval']:.6f}")
        ax.grid(alpha=0.15)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Distance and concentration | mode 3 is the fourth center (135 degrees)", fontsize=14)
    save(fig, "distances")

    _write_json(out / "training-figure-index.json", {
        "figures": produced, "webp_figures": [name.replace(".png", ".webp") for name in produced], "full_view": metrics["plot_bounds"], "zoom_view": [-zoom_bound, zoom_bound],
        "mode_ids": "0..7", "near_radius": near_radius,
        "energy_zoom_grid": [161, 161], "energy_zoom_max": max_energy,
        "sample_window_counts": {
            algorithm: {str(step): int((np.abs(arrays[f"{algorithm}_step{step}_samples"]).max(axis=1) > zoom_bound).sum()) for step in SNAPSHOT_STEPS}
            for algorithm in ALGORITHMS
        },
    })
    print(json.dumps({"figures": produced, "output_dir": str(out), "figure_dir": str(target) if target else None}), flush=True)
    return produced


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--figure-dir", type=Path)
    args = parser.parse_args()
    if args.plot_only:
        plot_training(args.output_dir, args.figure_dir)
    else:
        run_training(args.output_dir)
