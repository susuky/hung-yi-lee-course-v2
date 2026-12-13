"""DDIM sampling with an analytic Gaussian denoiser and paired initial samples.

Run:
  .qa/torch-env/Scripts/python.exe experiments/morning_sampling2026_ddim.py

Data: x0 ~ N(0,1); epsilon*(x_t,t)=sqrt(1-abar_t)*x_t.
No fitted network is used. Every Monte Carlo row runs the stated sampler.
"""
import json
import math
from pathlib import Path
import numpy as np

OUT = Path("experiments/output/morning-sampling2026")
OUT.mkdir(parents=True, exist_ok=True)
SEED_INITIAL = 20261111
SEED_NOISE = 20261311
SAMPLES = 50000
T = 1000
betas = np.linspace(1e-4, 0.02, T, dtype=np.float64)
abar = np.r_[1.0, np.cumprod(1.0 - betas)]
initial = np.random.default_rng(SEED_INITIAL).standard_normal(SAMPLES)
hist_edges = np.linspace(-4.0, 4.0, 121)


def grid(nfe):
    """nfe equal-time intervals, including t=T and the clean endpoint s=0."""
    times = np.rint(np.linspace(T, 0, nfe + 1)).astype(int)
    assert len(np.unique(times)) == nfe + 1
    assert times[0] == T and times[-1] == 0
    return times


def coefficients(a, s, t, eta):
    a_s, a_t = float(a[s]), float(a[t])
    sigma2 = eta * eta * (1.0 - a_s) / (1.0 - a_t) * (1.0 - a_t / a_s)
    direction2 = 1.0 - a_s - sigma2
    assert direction2 > -1e-12
    direction = math.sqrt(max(0.0, direction2))
    c = math.sqrt(1.0 - a_t)
    # xhat0 = sqrt(a_t)*xt for the exact conditional-mean denoiser.
    b = math.sqrt(a_s * a_t) + direction * c
    return {
        "s": int(s), "t": int(t), "abar_s": a_s, "abar_t": a_t,
        "eta": float(eta), "sigma2": sigma2, "direction_coefficient": direction,
        "epsilon_coefficient": c, "linear_coefficient_B": b,
        "true_reverse_variance": 1.0 - a_t / a_s,
    }


def noise_at(t, seed=SEED_NOISE):
    # The same current time t receives the same z vector across eta / grids.
    return np.random.default_rng(np.random.SeedSequence([seed, int(t)])).standard_normal(SAMPLES)


def run_ddim(a, times, eta, initial_x=initial, noise_seed=SEED_NOISE):
    x = initial_x.copy()
    variance = 1.0
    path = [{"t": int(times[0]), "exact_variance": variance, "first_x": x[:5].tolist()}]
    coef_rows = []
    for t, s in zip(times[:-1], times[1:]):
        c = coefficients(a, s, t, eta)
        epsilon_pred = math.sqrt(1.0 - a[t]) * x
        xhat0 = (x - math.sqrt(1.0 - a[t]) * epsilon_pred) / math.sqrt(a[t])
        x = math.sqrt(a[s]) * xhat0 + c["direction_coefficient"] * epsilon_pred
        if c["sigma2"] > 0.0:
            x += math.sqrt(c["sigma2"]) * noise_at(t, noise_seed)
        variance = c["linear_coefficient_B"] ** 2 * variance + c["sigma2"]
        path.append({"t": int(s), "exact_variance": variance, "first_x": x[:5].tolist()})
        coef_rows.append(c)
    counts, _ = np.histogram(x, bins=hist_edges)
    row = {
        "eta": float(eta), "nfe": len(times) - 1, "times": times.tolist(),
        "exact_variance": variance, "sample_mean": float(x.mean()),
        "sample_variance_ddof0": float(x.var()), "first_x0": x[:5].tolist(),
        "path": path, "hist_counts": counts.tolist(),
        "hist_outside": int(SAMPLES - counts.sum()),
    }
    if len(times) <= 21:
        row["coefficients"] = coef_rows
    if eta == 0.0:
        angles = np.arccos(np.sqrt(a[times]))
        angle_factor = float(np.prod(np.cos(np.diff(angles))))
        assert np.isclose(angle_factor ** 2, variance, rtol=1e-10, atol=1e-12)
        assert np.allclose(x, angle_factor * initial_x, rtol=1e-10, atol=1e-10)
        row["angle_factor"] = angle_factor
    return row, x


def exact_reverse(a, times, last_noise=True):
    x = initial.copy()
    variance = 1.0
    for t, s in zip(times[:-1], times[1:]):
        rho = math.sqrt(a[t] / a[s])
        sigma2 = 1.0 - a[t] / a[s] if (s != 0 or last_noise) else 0.0
        x = rho * x + math.sqrt(sigma2) * noise_at(t)
        variance = rho * rho * variance + sigma2
    return {
        "n_steps": len(times) - 1, "last_noise": bool(last_noise),
        "exact_variance": float(variance), "sample_mean": float(x.mean()),
        "sample_variance_ddof0": float(x.var()), "first_x0": x[:5].tolist(),
    }


rows = []
selected_samples = {}
for nfe in (1, 2, 5, 10, 20, 50, 100, 1000):
    for eta in (0.0, 0.5, 1.0):
        row, xs = run_ddim(abar, grid(nfe), eta)
        rows.append(row)
        if nfe in (5, 20, 1000):
            selected_samples[f"eta{eta:g}-nfe{nfe}"] = xs[:200].tolist()
        if eta == 1.0:
            for t, s in zip(grid(nfe)[:-1], grid(nfe)[1:]):
                c = coefficients(abar, s, t, eta)
                assert np.isclose(c["linear_coefficient_B"], math.sqrt(abar[t] / abar[s]), rtol=1e-10)
for t in (1, 2, 100, 500, 1000):
    c = coefficients(abar, t - 1, t, 1.0)
    posterior_variance = betas[t - 1] * (1.0 - abar[t - 1]) / (1.0 - abar[t])
    assert np.isclose(c["sigma2"], posterior_variance, rtol=1e-11, atol=1e-15)

small_beta = np.array([0.05, 0.1, 0.6])
small_abar = np.r_[1.0, np.cumprod(1.0 - small_beta)]
small_times = np.array([3, 2, 1, 0])
small_ddim = [run_ddim(small_abar, small_times, eta)[0] for eta in (0.0, 0.5, 1.0)]
small_full = exact_reverse(small_abar, small_times, last_noise=True)
small_mean_last = exact_reverse(small_abar, small_times, last_noise=False)
assert np.isclose(small_full["exact_variance"], 1.0)
assert np.isclose(small_mean_last["exact_variance"], 0.95)

# A concrete two-jump path, using z=0.5 for both updates.
manual = []
for eta in (0.0, 0.5, 1.0):
    x = 0.7
    steps = []
    for t, s in ((500, 100), (100, 0)):
        c = coefficients(abar, s, t, eta)
        eps = math.sqrt(1.0 - abar[t]) * x
        xhat0 = math.sqrt(abar[t]) * x
        z = 0.5
        y = math.sqrt(abar[s]) * xhat0 + c["direction_coefficient"] * eps + math.sqrt(c["sigma2"]) * z
        steps.append({**c, "xt": x, "epsilon_pred": eps, "xhat0": xhat0, "z": z, "xs": y})
        x = y
    manual.append({"eta": eta, "steps": steps, "x0": x})

det_a, x_a = run_ddim(abar, grid(20), 0.0)
det_b, x_b = run_ddim(abar, grid(20), 0.0, noise_seed=SEED_NOISE + 1)
stoch_a, x_c = run_ddim(abar, grid(20), 0.5)
stoch_b, x_d = run_ddim(abar, grid(20), 0.5, noise_seed=SEED_NOISE + 1)

angle = np.arccos(np.sqrt(abar))
geometry = {
    "times": [0, 100, 500, 1000],
    "angles_radians": angle[[0, 100, 500, 1000]].tolist(),
    "unit_vectors": [[float(math.sqrt(abar[t])), float(math.sqrt(1.0 - abar[t]))] for t in (0, 100, 500, 1000)],
    "jump_500_100_factor": float(math.cos(angle[500] - angle[100])),
}
result = {
    "settings": {
        "numpy": np.__version__, "dtype": "float64", "data": "x0 ~ N(0,1)",
        "denoiser": "epsilon_star(x_t,t) = sqrt(1-abar_t)*x_t",
        "trained_network": False, "beta_start": 1e-4, "beta_end": 0.02, "T": T,
        "samples_per_sampler": SAMPLES, "initial_seed": SEED_INITIAL, "noise_seed": SEED_NOISE,
        "noise_pairing": "SeedSequence([noise_seed,current_t]); same time uses same noise vector",
        "grid": "rint(linspace(T,0,nfe+1)); abar[0]=1 and abar[t]=prod(1-beta[0:t])",
        "endpoint": "DDIM s=0 returns xhat0 with zero extra noise",
    },
    "initial": {"mean": float(initial.mean()), "variance_ddof0": float(initial.var()), "first_five": initial[:5].tolist()},
    "abar_at": {str(t): float(abar[t]) for t in (0, 1, 2, 100, 500, 1000)},
    "ddim": rows,
    "exact_marginal_reverse": [exact_reverse(abar, grid(nfe)) for nfe in (1, 5, 20, 1000)],
    "mean_only_all_1000": {
        "coefficient": float(math.sqrt(abar[-1])), "exact_variance": float(abar[-1]),
        "sample_variance_ddof0": float((math.sqrt(abar[-1]) * initial).var()),
    },
    "same_initial_different_noise_seed": {
        "nfe": 20, "eta0_max_abs_difference": float(np.max(np.abs(x_a - x_b))),
        "eta0p5_mean_squared_difference": float(np.mean((x_c - x_d) ** 2)),
        "eta0p5_first_seed": x_c[:5].tolist(), "eta0p5_second_seed": x_d[:5].tolist(),
    },
    "small_schedule": {
        "beta": small_beta.tolist(), "abar": small_abar.tolist(), "ddim": small_ddim,
        "fixed_beta_continuous_decoder": small_full, "fixed_beta_mean_last": small_mean_last,
        "mean_only_variance": float(small_abar[-1]),
    },
    "manual_two_jump_path": manual,
    "geometry": geometry,
    "hist_edges": hist_edges.tolist(),
    "selected_first_200_samples": selected_samples,
}
(OUT / "ddim.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({
    "result": str(OUT / "ddim.json"), "rows": len(rows),
    "table": [{k: r[k] for k in ("nfe", "eta", "exact_variance", "sample_variance_ddof0")} for r in rows],
    "small_schedule": [{k:r[k] for k in ("eta","exact_variance","sample_variance_ddof0")} for r in small_ddim],
    "fixed_beta_variance": small_full["exact_variance"],
    "mean_last_variance": small_mean_last["exact_variance"],
}, ensure_ascii=False, indent=2))
