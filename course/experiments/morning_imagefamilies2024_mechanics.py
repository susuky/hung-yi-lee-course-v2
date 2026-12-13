"""Small, inspectable experiments for generative world models (2024).
Run: python morning_imagefamilies2024_mechanics.py
The image-pair codebook is fitted by k-means to measured centroid displacements.
Genie uses neural latent-action learning; its published measurements are cited in the lesson.
"""
from pathlib import Path
import copy
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = [[1, 0], [1, 1], [0, 1], [-1, 1],
              [-1, 0], [-1, -1], [0, -1], [1, -1]]


def default_config():
    return {
        "seed": 17, "image_side": 32, "step": 1,
        "directions": copy.deepcopy(DIRECTIONS),
        "pairs_per_direction": 12, "codebook_size": 8,
        "rollout_steps": 4, "rollout_starts": [[6, 8], [15, 20]],
        "desired_direction": [1, 0],
        "ring_states": 6, "ring_rollout_steps": 6,
        "mse_inferred": 0.01, "mse_random": 0.04, "mse_scale": 10.0,
        "gaia_frames": 26, "gaia_fps": 6.25,
        "gaia_height": 288, "gaia_width": 512, "gaia_stride": 16,
        "gaia_text_tokens": 32, "gaia_actions": 2, "gaia_vocabulary": 8192,
        "mask_frames": 3, "mask_text": 2, "mask_images": 4, "mask_actions": 2,
        "latent_side": 32, "latent_channels": 4, "dit_patch_sizes": [2, 4, 8],
        "gan_theta": 2.0, "gan_alpha_bar": 0.64, "gan_noise": 1.0,
        "gan_learning_rate": 0.1,
    }


def sprite(point, side):
    """A cross-shaped sprite, in x-right/y-up coordinates, represented by an array."""
    x, y = map(int, point)
    image = np.zeros((side, side), dtype=float)
    image[y, x] = 4.0
    image[y - 1, x] = image[y + 1, x] = 1.0
    image[y, x - 1] = image[y, x + 1] = 1.0
    return image


def centroid(image):
    yy, xx = np.indices(image.shape)
    mass = image.sum()
    return np.array([(xx * image).sum() / mass, (yy * image).sum() / mass])


def kmeans(data, k):
    """Farthest-point initialization, followed by standard assignment/mean updates."""
    chosen = [0]
    centers = [data[0].copy()]
    while len(centers) < k:
        distances = ((data[:, None, :] - np.array(centers)[None, :, :]) ** 2).sum(2)
        index = int(np.argmax(distances.min(axis=1)))
        chosen.append(index)
        centers.append(data[index].copy())
    centers = np.array(centers)
    history = []
    for iteration in range(30):
        distance = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = distance.argmin(axis=1)
        updated = np.array([data[labels == j].mean(axis=0) for j in range(k)])
        loss = float(((data - updated[labels]) ** 2).sum(axis=1).mean())
        history.append({"iteration": iteration + 1, "mean_squared_displacement_error": loss})
        if np.array_equal(updated, centers):
            centers = updated
            break
        centers = updated
    labels = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    return centers, labels, history, chosen


def learn_codes(c):
    rng = np.random.default_rng(c["seed"])
    side, step = c["image_side"], c["step"]
    directions = np.array(c["directions"], dtype=int) * step
    margin = int(np.max(np.abs(directions))) + 2
    pairs = []
    for direction in directions:
        for _ in range(c["pairs_per_direction"]):
            start = rng.integers(margin, side - margin, size=2)
            end = start + direction
            before, after = sprite(start, side), sprite(end, side)
            x0, x1 = centroid(before), centroid(after)
            pairs.append({"before": x0.tolist(), "after": x1.tolist(),
                          "measured_delta": (x1 - x0).tolist()})
    order = rng.permutation(len(pairs))
    pairs = [pairs[int(i)] for i in order]
    deltas = np.array([p["measured_delta"] for p in pairs])
    centers, labels, history, initial_rows = kmeans(deltas, c["codebook_size"])
    for row, label in zip(pairs, labels):
        row["code"] = int(label)
        predicted = np.array(row["before"]) + centers[label]
        row["predicted_after"] = predicted.tolist()
        row["squared_position_error"] = float(((predicted - row["after"]) ** 2).sum())
    codebook = []
    for j, center in enumerate(centers):
        members = np.unique(deltas[labels == j], axis=0)
        codebook.append({"id": j, "vector": center.tolist(), "count": int((labels == j).sum()),
                         "distinct_measured_deltas": members.tolist()})
    desired = np.array(c["desired_direction"]) * step
    chosen = int(((centers - desired) ** 2).sum(axis=1).argmin())
    rollouts = []
    for start in c["rollout_starts"]:
        start = np.array(start, dtype=float)
        positions = [start + t * centers[chosen] for t in range(c["rollout_steps"] + 1)]
        rollouts.append({"start": start.tolist(), "positions": [p.tolist() for p in positions]})
    # Rename every ID and its decoder entry together.
    permutation = np.roll(np.arange(len(centers)), -1)
    renamed_centers = np.empty_like(centers)
    renamed_centers[permutation] = centers
    renamed_labels = permutation[labels]
    before_rename = centers[labels]
    after_rename = renamed_centers[renamed_labels]
    return {
        "pairs": pairs, "pair_count": len(pairs), "image_side": side,
        "codebook": codebook, "history": history, "initial_rows": initial_rows,
        "bits_per_fixed_length_id": math.ceil(math.log2(c["codebook_size"])),
        "mean_squared_displacement_error": float(((deltas - before_rename) ** 2).sum(axis=1).mean()),
        "chosen_code": chosen, "chosen_vector": centers[chosen].tolist(), "rollouts": rollouts,
        "id_permutation_old_to_new": permutation.tolist(),
        "renamed_codebook": renamed_centers.tolist(),
        "max_reconstruction_change_after_rename": float(np.max(np.abs(before_rename - after_rename))),
    }


def ring_actions(c):
    n = c["ring_states"]
    rows = []
    for state in range(n):
        for direction in [1, -1]:
            global_code = 0 if direction == 1 else 1
            context_code = global_code ^ (state % 2)
            target = (state + direction) % n
            reconstructed_global = (state + (1 if global_code == 0 else -1)) % n
            decoded_global_code = context_code ^ (state % 2)
            reconstructed_context = (state + (1 if decoded_global_code == 0 else -1)) % n
            rows.append({"state": state, "direction": direction, "target": target,
                         "global_code": global_code, "context_code": context_code,
                         "global_reconstruction": reconstructed_global,
                         "context_reconstruction": reconstructed_context})
    directions_by_code = {
        "global": [[1 if code == 0 else -1 for code in [0, 1]] for state in range(n)],
        "context": [[1 if (code ^ (state % 2)) == 0 else -1 for code in [0, 1]]
                    for state in range(n)],
    }
    trajectories = {}
    for name in ["global", "context"]:
        positions = [0]
        actions = []
        for _ in range(c["ring_rollout_steps"]):
            direction = directions_by_code[name][positions[-1]][0]
            actions.append(direction)
            positions.append((positions[-1] + direction) % n)
        trajectories[name] = {"positions": positions, "directions": actions}
    return {
        "states": n, "transition_count": len(rows), "rows": rows,
        "global_reconstruction_accuracy": sum(r["target"] == r["global_reconstruction"] for r in rows) / len(rows),
        "context_reconstruction_accuracy": sum(r["target"] == r["context_reconstruction"] for r in rows) / len(rows),
        "directions_by_state_and_code": directions_by_code, "repeat_code_zero": trajectories,
    }


def psnr(mse, peak=1.0):
    return 10 * math.log10(peak ** 2 / mse)


def control_metric(c):
    inferred, random = c["mse_inferred"], c["mse_random"]
    cases = [
        ("原始誤差", inferred, random),
        (f"兩種 MSE 都乘 {c['mse_scale']:g}", inferred * c["mse_scale"], random * c["mse_scale"]),
        ("兩種動作相同誤差", inferred, inferred),
    ]
    rows = []
    for name, a, b in cases:
        rows.append({"name": name, "mse_inferred": a, "mse_random": b,
                     "psnr_inferred_db": psnr(a), "psnr_random_db": psnr(b),
                     "delta_psnr_db": psnr(a) - psnr(b),
                     "ratio_formula_db": 10 * math.log10(b / a)})
    return {"peak": 1.0, "evaluation_frame": 4, "cases": rows}


def gaia_sequence(c):
    h, w = c["gaia_height"] // c["gaia_stride"], c["gaia_width"] // c["gaia_stride"]
    image_tokens = h * w
    per_time = c["gaia_text_tokens"] + image_tokens + c["gaia_actions"]
    bits = math.ceil(math.log2(c["gaia_vocabulary"]))
    raw_bits = c["gaia_height"] * c["gaia_width"] * 3 * 8
    encoded_bits = image_tokens * bits
    labels, types, image_positions = [], [], []
    for t in range(c["mask_frames"]):
        for i in range(c["mask_text"]):
            labels.append(f"c{t}.{i}")
            types.append("text")
        for i in range(c["mask_images"]):
            image_positions.append(len(labels))
            labels.append(f"z{t}.{i}")
            types.append("image")
        for i in range(c["mask_actions"]):
            labels.append(f"a{t}.{i}")
            types.append("action")
    visibility = [[int(j < target) for j in range(len(labels))] for target in image_positions]
    checks = []
    reduced_size = c["mask_text"] + c["mask_images"] + c["mask_actions"]
    for t in range(c["mask_frames"]):
        target = t * reduced_size + c["mask_text"]
        own_action = t * reduced_size + c["mask_text"] + c["mask_images"]
        checks.append({"target": labels[target], "same_time_action_visible": own_action < target,
                       "previous_action_visible": (own_action - reduced_size < target) if t > 0 else None})
    return {
        "grid": [h, w], "image_tokens_per_time": image_tokens,
        "text_tokens_per_time": c["gaia_text_tokens"], "action_tokens_per_time": c["gaia_actions"],
        "tokens_per_time": per_time, "time_steps": c["gaia_frames"],
        "total_input_positions": c["gaia_frames"] * per_time,
        "predicted_image_positions": c["gaia_frames"] * image_tokens,
        "conditioning_positions": c["gaia_frames"] * (c["gaia_text_tokens"] + c["gaia_actions"]),
        "bits_per_image_id": bits, "raw_image_bits": raw_bits, "image_code_bits": encoded_bits,
        "raw_to_code_bit_ratio": raw_bits / encoded_bits,
        "reduced_mask": {"labels": labels, "types": types, "image_positions": image_positions,
                         "target_labels": [labels[i] for i in image_positions], "visible": visibility,
                         "causal_checks": checks},
    }


def interpolate_clock(c):
    n, rate = c["gaia_frames"], c["gaia_fps"]
    stages = []
    for level in range(3):
        factor = 2 ** level
        count = factor * (n - 1) + 1
        fps = factor * rate
        stages.append({"level": level, "frames": count, "fps": fps,
                       "endpoint_span_seconds": (count - 1) / fps,
                       "times": [i / fps for i in range(count)]})
    return {"stages": stages, "interval_count_at_start": n - 1}


def dit_shapes(c):
    side, channels = c["latent_side"], c["latent_channels"]
    return [{"latent_shape": [side, side, channels], "patch": p,
             "tokens": (side // p) ** 2, "raw_input_width": p * p * channels,
             "noise_and_covariance_output_width": p * p * channels * 2}
            for p in c["dit_patch_sizes"]]


def diffusion_gan(c):
    theta, a, noise = c["gan_theta"], math.sqrt(c["gan_alpha_bar"]), c["gan_noise"]
    b = math.sqrt(1 - c["gan_alpha_bar"])

    def values(parameter):
        y = a * parameter + b * noise
        d = 1 / (1 + math.exp(-y))
        return y, d, math.log1p(math.exp(-y))

    y, d, loss = values(theta)
    gradient = -a * (1 - d)
    epsilon = 1e-5
    finite_difference = (values(theta + epsilon)[2] - values(theta - epsilon)[2]) / (2 * epsilon)
    new_theta = theta - c["gan_learning_rate"] * gradient
    return {
        "theta": theta, "sqrt_alpha_bar": a, "sqrt_one_minus_alpha_bar": b,
        "fixed_noise": noise, "noised_fake": y, "discriminator": d, "generator_loss": loss,
        "analytic_gradient": gradient, "finite_difference": finite_difference,
        "updated_theta": new_theta, "updated_loss": values(new_theta)[2],
    }


def compute(config=None):
    c = default_config() if config is None else copy.deepcopy(config)
    return {"config": c, "learned_codes": learn_codes(c), "ring": ring_actions(c),
            "control_metric": control_metric(c), "gaia": gaia_sequence(c),
            "clock": interpolate_clock(c), "dit": dit_shapes(c), "diffusion_gan": diffusion_gan(c)}


def run(config=None, output_dir=None, figure_dir=None):
    output_dir = ROOT / "experiments/morning_imagefamilies2024" if output_dir is None else Path(output_dir)
    figure_dir = ROOT / "assets/diagrams/morning-imagefamilies2024" if figure_dir is None else Path(figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    result = compute(config)
    from morning_imagefamilies2024_plot import make_figures
    paths = make_figures(result, figure_dir)
    result["figures"] = {name: str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).replace("\\", "/")
                         for name, path in paths.items()}
    (output_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    r = run()
    print(json.dumps({
        "pairs": r["learned_codes"]["pair_count"], "codebook": r["learned_codes"]["codebook"],
        "code_fit_error": r["learned_codes"]["mean_squared_displacement_error"],
        "rollout_code": r["learned_codes"]["chosen_code"],
        "ring": r["ring"]["repeat_code_zero"], "control_metric": r["control_metric"],
        "gaia": {k: v for k, v in r["gaia"].items() if k != "reduced_mask"},
        "clock": [{k: v for k, v in s.items() if k != "times"} for s in r["clock"]["stages"]],
        "dit": r["dit"], "diffusion_gan": r["diffusion_gan"], "figures": r["figures"],
    }, ensure_ascii=False, indent=2))
