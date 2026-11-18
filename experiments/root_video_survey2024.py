"""Small, editable experiments for the 2024 video diffusion survey lesson."""
from pathlib import Path
import json
import math
import numpy as np

DEFAULTS = {
    "seed": 11, "noise_sigma": 0.3, "train_clips": 512, "test_clips": 128,
    "trajectory_frames": 12, "shared_rho": 0.75, "noise_samples": 8192,
    "split_frames": 64, "split_window": 16, "split_stride": 8,
    "long_frames": 256, "clip_frames": 16, "overlap": 4,
    "denoising_steps": 20, "parallel_jobs": 4, "bridge_intervals": 64,
    "drift_sigma": 0.1, "drift_trials": 10000, "fps": 25,
    "audio_lag_frames": 2, "metric_trials": 400,
}
def to_lists(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, dict): return {k: to_lists(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [to_lists(x) for x in v]
    return v

def temporal_fit(cfg):
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["trajectory_frames"]
    t = np.arange(n) - (n - 1) / 2
    def make(count):
        b = rng.uniform(-2, 2, (count, 1))
        v = rng.normal(0, 0.2, (count, 1))
        clean = b + v * t
        noisy = clean + rng.normal(0, cfg["noise_sigma"], clean.shape)
        return clean, noisy
    def design(y, temporal):
        if temporal:
            x = np.stack([y[:, :-2], y[:, 1:-1], y[:, 2:]], axis=-1).reshape(-1, 3)
        else: x = y[:, 1:-1].reshape(-1, 1)
        return np.column_stack([x, np.ones(len(x))])
    train_clean, train_noisy = make(cfg["train_clips"])
    test_clean, test_noisy = make(cfg["test_clips"])
    target = train_clean[:, 1:-1].ravel()
    one = np.linalg.lstsq(design(train_noisy, False), target, rcond=None)[0]
    three = np.linalg.lstsq(design(train_noisy, True), target, rcond=None)[0]
    def score(clean, noisy):
        truth = clean[:, 1:-1]
        pred_one = (design(noisy, False) @ one).reshape(truth.shape)
        pred_three = (design(noisy, True) @ three).reshape(truth.shape)
        return {
            "noisy_mse": np.mean((noisy[:, 1:-1] - truth) ** 2),
            "single_frame_mse": np.mean((pred_one - truth) ** 2),
            "three_frame_mse": np.mean((pred_three - truth) ** 2),
            "example": {"clean": clean[0], "noisy": noisy[0],
                        "single": pred_one[0], "temporal": pred_three[0]},
        }
    order = np.tile(np.arange(n), (len(test_clean), 1))
    order[:, 1:-1] = np.argsort(rng.random((len(test_clean), n - 2)), axis=1) + 1
    shuffled_clean = np.take_along_axis(test_clean, order, axis=1)
    shuffled_noisy = np.take_along_axis(test_noisy, order, axis=1)
    return {"single_weights": one, "temporal_weights": three,
            "train": score(train_clean, train_noisy),
            "test": score(test_clean, test_noisy),
            "shuffled_test": score(shuffled_clean, shuffled_noisy),
            "noise_sigma": cfg["noise_sigma"], "train_clips": len(train_clean),
            "test_clips": len(test_clean), "frames": n}

def shared_noise(cfg):
    rng = np.random.default_rng(cfg["seed"] + 1)
    n, samples = cfg["trajectory_frames"], cfg["noise_samples"]
    base = rng.normal(size=(1, samples))
    residual = rng.normal(size=(n, samples))
    rows = []
    for rho in sorted(set([0., 0.25, 0.5, cfg["shared_rho"], 1.])):
        noise = np.sqrt(rho) * base + np.sqrt(1 - rho) * residual
        corr = np.corrcoef(noise)
        rows.append({"rho": rho, "mean_variance": np.var(noise, axis=1).mean(),
                     "mean_cross_frame_correlation": corr[~np.eye(n, dtype=bool)].mean(),
                     "adjacent_difference_variance": np.var(np.diff(noise, axis=0)),
                     "expected_difference_variance": 2 * (1 - rho),
                     "preview": noise[:, :40]})
    return {"rows": rows, "samples": samples, "frames": n,
            "chosen_rho": cfg["shared_rho"]}

def clip_split(cfg):
    total, size, stride = cfg["split_frames"], cfg["split_window"], cfg["split_stride"]
    windows = [list(range(s, s + size)) for s in range(0, total - size + 1, stride)]
    train = windows[::2]
    test = windows[1::2]
    train_ids = set(x for w in train for x in w)
    test_ids = set(x for w in test for x in w)
    overlap = train_ids & test_ids
    return {"total_frames": total, "window": size, "stride": stride,
            "windows": windows, "train_clip_indices": list(range(0, len(windows), 2)),
            "test_clip_indices": list(range(1, len(windows), 2)),
            "train_distinct_frames": len(train_ids), "test_distinct_frames": len(test_ids),
            "overlapping_frames": len(overlap),
            "test_frame_overlap_fraction": len(overlap) / len(test_ids),
            "split_by_source_video_shared_frame_ids": 0}

def long_schedules(cfg):
    total, size, overlap = cfg["long_frames"], cfg["clip_frames"], cfg["overlap"]
    windows, start = [], 0
    while True:
        stop = min(start + size, total)
        windows.append([start, stop])
        if stop == total: break
        start = stop - overlap
    coverage = np.zeros(total, dtype=int)
    for a, b in windows: coverage[a:b] += 1
    intervals = cfg["bridge_intervals"]
    ranges, levels = [(0, intervals)], []
    while ranges:
        mids, next_ranges = [], []
        for a, b in ranges:
            if b - a > 1:
                m = (a + b) // 2
                mids.append(m)
                next_ranges.extend([(a, m), (m, b)])
        if not mids: break
        levels.append(mids)
        ranges = next_ranges
    steps, workers = cfg["denoising_steps"], cfg["parallel_jobs"]
    return {"windows": windows, "coverage": coverage,
            "unique_frames": total, "predicted_frame_positions": int(coverage.sum()),
            "window_count": len(windows), "overlap": overlap, "clip_frames": size,
            "steps": steps, "parallel_jobs": workers,
            "window_work_calls": len(windows) * steps,
            "window_parallel_call_rounds": math.ceil(len(windows) / workers) * steps,
            "hierarchy_intervals": intervals, "hierarchy_levels": levels,
            "hierarchy_jobs": sum(map(len, levels)),
            "hierarchy_critical_rounds": len(levels) * steps,
            "hierarchy_finite_worker_rounds": sum(math.ceil(len(x) / workers) for x in levels) * steps,
            "hierarchy_work_calls": sum(map(len, levels)) * steps}

def drift_bridge(cfg):
    rng = np.random.default_rng(cfg["seed"] + 2)
    n, sigma = cfg["bridge_intervals"], cfg["drift_sigma"]
    increments = rng.normal(0, sigma, (cfg["drift_trials"], n))
    walks = np.column_stack([np.zeros(len(increments)), increments.cumsum(axis=1)])
    t = np.arange(n + 1)
    bridge = walks - (t / n)[None, :] * walks[:, -1:]
    return {"time": t, "sigma": sigma, "trials": len(walks),
            "walk_std": walks.std(axis=0), "bridge_std": bridge.std(axis=0),
            "walk_expected_std": sigma * np.sqrt(t),
            "bridge_expected_std": sigma * np.sqrt(t * (1 - t / n)),
            "walk_examples": walks[:4], "bridge_examples": bridge[:4],
            "endpoint_walk_variance": np.var(walks[:, -1]),
            "midpoint_bridge_variance": np.var(bridge[:, n // 2]),
            "endpoint_bridge_max_absolute": np.abs(bridge[:, -1]).max()}

def co_denoising(cfg):
    starts = [0, 2, 4]
    candidates = np.array([[.1, .2, .2, .4], [.8, .6, .5, .7], [.9, .3, .2, .1]])
    a = np.array([1., 2., 2., 1.])
    numerator, denominator = np.zeros(8), np.zeros(8)
    for s, local in zip(starts, candidates):
        numerator[s:s+4] += a * local
        denominator[s:s+4] += a
    merged = numerator / denominator
    objective = lambda z: sum(np.sum(a * (z[s:s+4] - local) ** 2)
                              for s, local in zip(starts, candidates))
    shifted = merged.copy()
    shifted[2] += .1
    return {"starts": starts, "candidates": candidates, "squared_weights": a,
            "numerator": numerator, "denominator": denominator, "merged": merged,
            "weighted_loss_at_solution": objective(merged),
            "weighted_loss_after_one_coordinate_shift": objective(shifted)}

def motion_alignment(cfg):
    first = np.zeros((12, 12))
    first[4:6, 2:4] = 1
    next_frame = np.zeros_like(first)
    next_frame[:, 2:] = first[:, :-2]
    next_frame[:, :2] = .3
    warped = np.zeros_like(first)
    warped[:, 2:] = first[:, :-2]
    valid = np.ones_like(first, dtype=bool)
    valid[:, :2] = False
    return {"first": first, "next": next_frame, "warped": warped, "valid": valid,
            "horizontal_motion_pixels": 2,
            "unwarped_mse": np.mean((next_frame - first) ** 2),
            "warped_unmasked_mse": np.mean((next_frame - warped) ** 2),
            "warped_visible_mse": np.mean((next_frame - warped)[valid] ** 2),
            "frozen_unwarped_mse": 0.,
            "frozen_motion_aligned_mse": np.mean((first - warped)[valid] ** 2),
            "newly_visible_pixels": int((~valid).sum()), "visible_pixels": int(valid.sum())}

def psd_sqrt(matrix):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T

def gaussian_distance(x, y):
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    mx, my = x.mean(axis=0), y.mean(axis=0)
    cx, cy = np.atleast_2d(np.cov(x, rowvar=False)), np.atleast_2d(np.cov(y, rowvar=False))
    root = psd_sqrt(cx)
    value = np.sum((mx - my) ** 2) + np.trace(cx + cy - 2 * psd_sqrt(root @ cy @ root))
    return float(max(value, 0.))

def distribution_metrics(cfg):
    corners = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    axes = np.array([[-np.sqrt(2), 0.], [np.sqrt(2), 0.],
                     [0., -np.sqrt(2)], [0., np.sqrt(2)]])
    starts = np.array([-1., -.3, .3, 1.])
    right = np.column_stack([starts, np.ones(4)])
    left = np.column_stack([starts, -np.ones(4)])
    real = np.vstack([right, left])
    swapped = np.vstack([left, right])
    rng = np.random.default_rng(cfg["seed"] + 3)
    sample_bias = []
    for n in [8, 32, 128, 512]:
        a, b = rng.normal(size=(2, cfg["metric_trials"], n))
        distances = (a.mean(axis=1)-b.mean(axis=1))**2 + (a.std(axis=1, ddof=1)-b.std(axis=1, ddof=1))**2
        sample_bias.append({"n": n, "trials": cfg["metric_trials"], "mean": distances.mean(),
                            "p10": np.quantile(distances, .1), "p90": np.quantile(distances, .9)})
    return {
        "one_dimension_reference": [-1, 0, 1], "one_dimension_generated": [1, 3, 5],
        "one_dimension_distance": gaussian_distance(np.array([-1,0,1])[:,None],
                                                     np.array([1,3,5])[:,None]),
        "corners": corners, "axes": axes, "corners_covariance": np.cov(corners, rowvar=False),
        "axes_covariance": np.cov(axes, rowvar=False),
        "same_moments_distance": gaussian_distance(corners, axes),
        "x_fourth_moments": [np.mean(corners[:,0]**4), np.mean(axes[:,0]**4)],
        "reference_features": real, "swapped_features": swapped,
        "unconditional_distance": gaussian_distance(real, swapped),
        "right_condition_distance": gaussian_distance(right, left),
        "left_condition_distance": gaussian_distance(left, right),
        "reference_direction_accuracy": 1., "swapped_direction_accuracy": 0.,
        "both_mean_absolute_velocity": 1., "sample_bias": sample_bias,
        "feature_definition": "Teaching features: initial position and signed velocity; covariance uses n-1."
    }

def audio_alignment(cfg):
    audio = np.zeros(12)
    audio[[2, 6]] = 1
    jaw = np.zeros_like(audio)
    lag = cfg["audio_lag_frames"]
    if lag > 0: jaw[lag:] = audio[:-lag]
    elif lag < 0: jaw[:lag] = audio[-lag:]
    else: jaw = audio.copy()
    correlations = []
    for shift in range(-5, 6):
        if shift > 0: a, j = audio[:-shift], jaw[shift:]
        elif shift < 0: a, j = audio[-shift:], jaw[:shift]
        else: a, j = audio, jaw
        norm = np.linalg.norm(a) * np.linalg.norm(j)
        correlations.append({"lag_frames": shift, "dot": np.dot(a,j),
                             "cosine": np.dot(a,j)/norm if norm else 0.})
    best = max(correlations, key=lambda x: x["cosine"])
    return {"audio": audio, "jaw": jaw, "fps": cfg["fps"],
            "correlations": correlations, "best_lag_frames": best["lag_frames"],
            "best_lag_ms": best["lag_frames"] / cfg["fps"] * 1000,
            "audio_events": int(audio.sum()), "jaw_events": int(jaw.sum())}

def world_metrics(cfg):
    time = np.arange(10)
    real = time.astype(float)
    generated = real.copy()
    generated[5] = cfg.get("jump_value", 25)
    speed = np.abs(np.diff(generated))
    outliers = speed > 10
    return {"time": time, "real_positions": real, "generated_positions": generated,
            "speeds": speed, "threshold": 10, "outlier_count": int(outliers.sum()),
            "speed_count": len(speed), "outlier_fraction": outliers.mean(),
            "filtered_speeds": speed[~outliers],
            "filtered_speed_wasserstein": float(np.abs(speed[~outliers] - 1).mean()),
            "units": "positions in metres, one second between observations"}

def run_all(overrides=None):
    cfg = {**DEFAULTS, **(overrides or {})}
    return to_lists({"config": cfg, "temporal": temporal_fit(cfg), "noise": shared_noise(cfg),
                    "split": clip_split(cfg), "schedules": long_schedules(cfg),
                    "drift": drift_bridge(cfg), "merge": co_denoising(cfg),
                    "motion": motion_alignment(cfg), "metrics": distribution_metrics(cfg),
                    "audio": audio_alignment(cfg), "world": world_metrics(cfg)})

def save_results(results, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path

if __name__ == "__main__":
    result = run_all()
    target = save_results(result, "experiments/output/root-video-survey2024/results.json")
    print(target)
