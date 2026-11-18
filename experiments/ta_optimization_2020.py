r"""Executable examples for the 2020 TA Optimization lesson.

Run from the project root:
    .qa\torch-env\Scripts\python.exe experiments\ta_optimization_2020.py
Each function returns the inputs and numerical results used in the lesson.
"""
from pathlib import Path
import json
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/ta-optimization-2020"
FIG = ROOT / "assets/figures/ta-optimization-2020"
COLORS = ["#163f5c", "#c66137", "#187b75", "#806299"]
torch.set_num_threads(1)


def rare_gradient():
    beta = 0.999
    previous_v = 1.0
    spike = 100000.0
    spike_v = beta * previous_v + (1 - beta) * spike**2
    next_v = beta * spike_v + (1 - beta)
    elapsed = np.arange(0, 6001, 50)
    v = 1 + (spike_v - 1) * beta**elapsed
    return {
        "beta2": beta, "beta1": 0, "eta": 1.0, "bias_correction": False,
        "previous_v": previous_v, "spike_gradient": spike,
        "spike_v": spike_v, "spike_movement": spike / math.sqrt(spike_v),
        "next_v": next_v, "next_movement": 1 / math.sqrt(next_v),
        "movement_bound": 1 / math.sqrt(1 - beta),
        "memory_after_1000": beta**1000,
        "half_life": math.log(0.5) / math.log(beta),
        "elapsed_after_spike": elapsed.tolist(),
        "adam_coefficient": (1 / np.sqrt(v)).tolist(),
        "amsgrad_coefficient": [1 / math.sqrt(spike_v)] * len(elapsed),
    }


def amsgrad_bias_example():
    beta2 = 0.9
    p = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([p], lr=1.0, betas=(0.0, beta2), eps=0, amsgrad=True)
    rows = []
    for t, g in enumerate([10.0, 0.0], 1):
        p.grad = torch.full_like(p, g)
        opt.step()
        state = opt.state[p]
        v, vmax = float(state["exp_avg_sq"]), float(state["max_exp_avg_sq"])
        corrected = vmax / (1 - beta2**t)
        rows.append({"t": t, "g": g, "v": v, "vmax": vmax,
                     "bias_corrected_max": corrected,
                     "coefficient_without_debias": 1 / math.sqrt(vmax),
                     "coefficient_with_debias": 1 / math.sqrt(corrected),
                     "torch_theta": float(p.detach())})
    return {"beta1": 0, "beta2": beta2, "lr": 1.0, "eps": 0, "rows": rows}


def linear_counterexample(steps=3000):
    # Reddi et al.: f_t(x)=3x,-x,-x, repeated; x in [-1,1].
    # All methods use alpha_t=.1/sqrt(t), beta1=0, no debias and eps=0.
    beta2, initial_alpha = 0.1, 0.1
    values = {"sgd": 0.0, "adam": 0.0, "amsgrad": 0.0}
    regrets = {name: 0.0 for name in values}
    v = vmax = 0.0
    samples, first = [], []
    for t in range(1, steps + 1):
        g = 3.0 if (t - 1) % 3 == 0 else -1.0
        alpha = initial_alpha / math.sqrt(t)
        v = beta2 * v + (1 - beta2) * g * g
        vmax = max(vmax, v)
        for name in values:
            regrets[name] += g * (values[name] - (-1))
            divisor = 1 if name == "sgd" else math.sqrt(v if name == "adam" else vmax)
            values[name] = float(np.clip(values[name] - alpha * g / divisor, -1, 1))
        if t <= 6:
            first.append({"t": t, "g": g, "alpha": alpha, "v": v, "vmax": vmax, **values})
        if t % 3 == 0:
            samples.append({"t": t, **values})
    return {
        "C": 3, "beta2": beta2, "steps": steps, "alpha": initial_alpha,
        "optimal_fixed_x": -1, "final_x": values,
        "average_regret": {k: v / steps for k, v in regrets.items()},
        "first_six": first, "every_third_update": samples,
    }


def swats_projection():
    gradient = np.array([1.0, 2.0])
    adam_step = np.array([-0.2, -0.1])
    gamma = float(adam_step @ adam_step / -(adam_step @ gradient))
    sgd_step = -gamma * gradient
    projected = float(sgd_step @ adam_step / (adam_step @ adam_step)) * adam_step
    least_squares_gamma = float(-(adam_step @ gradient) / (gradient @ gradient))
    beta2, ema = 0.9, 0.0
    rows = []
    for t in [1, 2]:
        ema = beta2 * ema + (1 - beta2) * gamma
        corrected = ema / (1 - beta2**t)
        rows.append({"t": t, "gamma": gamma, "ema": ema, "corrected_ema": corrected,
                     "switch": t > 1 and abs(corrected - gamma) < 1e-9})
    beta1 = 0.9
    sgdm_lr = (1 - beta1) * rows[-1]["corrected_ema"]
    return {
        "gradient": gradient.tolist(), "adam_step": adam_step.tolist(),
        "gamma": gamma, "sgd_step": sgd_step.tolist(),
        "projection_on_adam_step": projected.tolist(),
        "least_squares_gamma": least_squares_gamma, "ema_beta2": beta2,
        "ema_rows": rows, "sgdm_beta1": beta1, "sgdm_lr": sgdm_lr,
        "first_sgdm_step_with_zero_buffer": (-sgdm_lr * gradient).tolist(),
    }


def adabound_bounds(t, final_lr=0.1, gamma=0.001):
    return (final_lr * (1 - 1 / (gamma * t + 1)),
            final_lr * (1 + 1 / (gamma * t)))


def adabound_examples():
    times = np.unique(np.round(np.geomspace(1, 100000, 120)).astype(int))
    curves = [{"t": int(t), "lower": adabound_bounds(t)[0],
               "upper": adabound_bounds(t)[1]} for t in times]
    rows = [{"t": t, "lower": adabound_bounds(t)[0], "upper": adabound_bounds(t)[1]}
            for t in [1, 10, 100, 1000, 10000, 100000]]
    coefficients = np.array([0.0001, 0.1, 10.0])
    moment = np.array([10.0, 1.0, 0.01])
    lower, upper = adabound_bounds(1000)
    clipped = np.clip(coefficients, lower, upper)
    # Isolate the effect of where bias correction is placed: t=1, eps=0.
    g, beta1, beta2, lr = 1e-6, 0.9, 0.999, 0.001
    m, v = (1 - beta1) * g, (1 - beta2) * g * g
    mhat, vhat = m / (1 - beta1), v / (1 - beta2)
    low1, up1 = adabound_bounds(1)
    lecture_coef = float(np.clip(lr / math.sqrt(vhat), low1, up1))
    author_coef = float(np.clip(lr * math.sqrt(1 - beta2) /
                               ((1 - beta1) * math.sqrt(v)), low1, up1))
    return {
        "final_lr": 0.1, "gamma": 0.001, "rows": rows, "curves": curves,
        "raw_coefficients": coefficients.tolist(), "moment": moment.tolist(),
        "clipped_coefficients": clipped.tolist(),
        "raw_displacements": (-coefficients * moment).tolist(),
        "clipped_displacements": (-clipped * moment).tolist(),
        "bias_location_case": {
            "t": 1, "g": g, "m": m, "mhat": mhat, "v": v, "vhat": vhat, "eps": 0,
            "lecture_coefficient_on_mhat": lecture_coef,
            "author_coefficient_on_m": author_coef,
            "lecture_displacement": -lecture_coef * mhat,
            "author_displacement": -author_coef * m,
        },
    }


def triangular(t, base=0.001, peak=0.01, half_cycle=4):
    phase = t % (2 * half_cycle)
    height = phase / half_cycle if phase <= half_cycle else (2 * half_cycle - phase) / half_cycle
    return base + (peak - base) * height


def cosine_restart(t, base=0.001, peak=0.01, period=8):
    return base + 0.5 * (peak - base) * (1 + math.cos(math.pi * (t % period) / period))


def onecycle_three(t, base=0.001, peak=0.01, end=0.00001):
    if t <= 6:
        return base + (peak - base) * t / 6
    if t <= 12:
        return peak + (base - peak) * (t - 6) / 6
    return base + (end - base) * (t - 12) / 8


def schedules():
    dense = np.linspace(0, 20, 401)
    rows = [{"t": t, "triangular": triangular(t),
             "cosine_restart": cosine_restart(t), "onecycle_three": onecycle_three(t)}
            for t in [0, 2, 4, 6, 7, 8, 12, 20]]
    p = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([p], lr=0.001)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.01, total_steps=21, pct_start=1/3, anneal_strategy="linear",
        cycle_momentum=False, div_factor=10, final_div_factor=100, three_phase=True)
    torch_lrs = []
    for t in range(21):
        torch_lrs.append(opt.param_groups[0]["lr"])
        p.grad = torch.zeros_like(p)
        opt.step()
        if t < 20:
            scheduler.step()
    difference = max(abs(torch_lrs[t] - onecycle_three(t)) for t in range(21))
    assert difference < 1e-12
    p2 = torch.tensor([4.0], dtype=torch.float64, requires_grad=True)
    opt2 = torch.optim.SGD([p2], lr=0.1, momentum=0.9)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt2, T_0=3, eta_min=0.01)
    restart_rows = []
    for update in range(1, 7):
        state = opt2.state[p2]
        before_buffer = float(state["momentum_buffer"]) if "momentum_buffer" in state else 0.0
        before_p = float(p2.detach())
        used_lr = opt2.param_groups[0]["lr"]
        p2.grad = p2.detach().clone()
        opt2.step()
        sched2.step(update)
        restart_rows.append({"update": update, "before_theta": before_p,
            "used_lr": used_lr, "before_buffer": before_buffer,
            "after_theta": float(p2.detach()), "after_buffer": float(opt2.state[p2]["momentum_buffer"]),
            "next_lr": opt2.param_groups[0]["lr"]})
    return {
        "rows": rows, "dense_t": dense.tolist(),
        "triangular": [triangular(t) for t in dense],
        "cosine_restart": [cosine_restart(t) for t in dense],
        "onecycle_three": [onecycle_three(t) for t in dense],
        "torch_onecycle_lrs": torch_lrs, "torch_onecycle_max_abs_difference": difference,
        "sgdr_momentum_rows": restart_rows,
    }


def radam_rho(t, beta2=0.999):
    rho_inf = 2 / (1 - beta2) - 1
    rho = rho_inf - 2 * t * beta2**t / (1 - beta2**t)
    r = math.sqrt((rho - 4) * (rho - 2) * rho_inf /
                  ((rho_inf - 4) * (rho_inf - 2) * rho)) if rho > 4 else None
    return rho, r


def radam_examples():
    beta1, beta2, lr, g = 0.9, 0.999, 0.1, 2.0
    states = {"lecture_gt4": 10.0, "torch_gt5": 10.0, "author_default_ge5": 10.0}
    m = v = 0.0
    p = torch.tensor([10.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.RAdam([p], lr=lr, betas=(beta1, beta2), eps=0, weight_decay=0)
    rows = []
    for t in range(1, 11):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        mhat, vhat = m / (1 - beta1**t), v / (1 - beta2**t)
        rho, r = radam_rho(t, beta2)
        states["lecture_gt4"] -= lr * mhat * (r / math.sqrt(vhat) if rho > 4 else 1)
        states["torch_gt5"] -= lr * mhat * (r / math.sqrt(vhat) if rho > 5 else 1)
        if rho >= 5:
            states["author_default_ge5"] -= lr * mhat * r / math.sqrt(vhat)
        p.grad = torch.full_like(p, g)
        opt.step()
        rows.append({"t": t, "rho": rho, "r": r, **states, "torch_actual": float(p.detach())})
    difference = max(abs(row["torch_gt5"] - row["torch_actual"]) for row in rows)
    assert difference < 1e-12
    times = np.unique(np.r_[np.arange(1, 11), np.round(np.geomspace(11, 5000, 120)).astype(int)])
    curve = [{"t": int(t), "rho": radam_rho(int(t))[0], "r": radam_rho(int(t))[1]} for t in times]
    return {"beta1": beta1, "beta2": beta2, "lr": lr, "gradient": g,
            "rho_infinity": 2 / (1 - beta2) - 1, "rows": rows,
            "torch_max_abs_difference": difference, "curve": curve}


def lookahead_examples(k=5, alpha=0.5, lr=0.4, x0=4.0, gradient_noise_variance=1.0):
    q = 1 - lr
    a = 1 - alpha + alpha * q**k
    s_k = lr**2 * gradient_noise_variance * sum(q**(2*j) for j in range(k))
    sgd_variance = lr**2 * gradient_noise_variance / (1 - q*q)
    lookahead_variance = alpha**2 * s_k / (1 - a*a)
    fast, slow = x0, x0
    inner = []
    for j in range(1, k + 1):
        fast *= q
        inner.append({"inner_step": j, "fast": fast, "slow_before_sync": slow})
    slow_after = slow + alpha * (fast - slow)
    dynamics = []
    for block in range(61):
        updates = block * k
        mean_sgd, mean_la = x0 * q**updates, x0 * a**block
        var_sgd = sgd_variance * (1 - q**(2*updates))
        var_la = lookahead_variance * (1 - a**(2*block))
        dynamics.append({"updates": updates, "sgd_mean": mean_sgd, "la_mean": mean_la,
            "sgd_variance": var_sgd, "la_variance": var_la,
            "sgd_expected_loss": 0.5 * (mean_sgd**2 + var_sgd),
            "la_expected_loss": 0.5 * (mean_la**2 + var_la)})
    return {"k": k, "alpha": alpha, "lr": lr, "x0": x0,
            "gradient_noise_variance": gradient_noise_variance,
            "q": q, "block_contraction": a, "inner_noise_variance": s_k,
            "sgd_stationary_variance": sgd_variance,
            "lookahead_stationary_variance": lookahead_variance,
            "inner": inner, "fast_endpoint": fast, "slow_after_sync": slow_after,
            "fast_endpoint_loss": 0.5 * fast*fast,
            "slow_after_sync_loss": 0.5 * slow_after*slow_after,
            "dynamics": dynamics}


def nesterov_examples(steps=20):
    beta, lr = 0.9, 0.1
    theta, velocity = 1.0, 0.0
    heavy, heavy_velocity = 1.0, 0.0
    p = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([p], lr=lr, momentum=beta, nesterov=True, dampening=0)
    rows = []
    for t in range(1, steps + 1):
        look_position = theta - beta * velocity
        velocity = beta * velocity + lr * look_position
        theta -= velocity
        y = theta - beta * velocity
        heavy_velocity = beta * heavy_velocity + lr * heavy
        heavy -= heavy_velocity
        p.grad = p.detach().clone()
        opt.step()
        rows.append({"t": t, "gradient_position": look_position, "velocity": velocity,
            "explicit_theta": theta, "reparameterized_y": y,
            "torch_parameter": float(p.detach()), "heavy_ball_theta": heavy})
    difference = max(abs(row["reparameterized_y"] - row["torch_parameter"]) for row in rows)
    assert difference < 1e-12
    crossing_theta, crossing_velocity = 0.2, 0.3
    crossing_look = crossing_theta - beta * crossing_velocity
    crossing_new_v = beta * crossing_velocity + lr * crossing_look
    return {"beta": beta, "lr": lr, "rows": rows, "torch_max_abs_difference": difference,
        "crossing_example": {"theta": crossing_theta, "old_velocity": crossing_velocity,
            "look_position": crossing_look, "new_velocity": crossing_new_v,
            "nag_theta": crossing_theta - crossing_new_v,
            "heavy_ball_theta": crossing_theta - beta * crossing_velocity - lr * crossing_theta}}


def nadam_examples():
    beta1, beta2, lr = 0.9, 0.999, 0.1
    m = v = 0.0
    adam_theta = nadam_theta = 1.0
    rows = []
    for t, g in enumerate([2.0, -1.0, -1.0, 2.0], 1):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g*g
        mhat, vhat = m / (1 - beta1**t), v / (1 - beta2**t)
        bar = beta1 * m / (1 - beta1**(t + 1)) + (1 - beta1) * g / (1 - beta1**t)
        adam_displacement, nadam_displacement = -lr*mhat/math.sqrt(vhat), -lr*bar/math.sqrt(vhat)
        adam_theta += adam_displacement
        nadam_theta += nadam_displacement
        rows.append({"t": t, "g": g, "m": m, "mhat": mhat, "vhat": vhat, "nadam_bar": bar,
                     "adam_displacement": adam_displacement, "nadam_displacement": nadam_displacement,
                     "adam_theta": adam_theta, "nadam_theta": nadam_theta})
    return {"beta1": beta1, "beta2": beta2, "lr": lr, "variant": "lecture constant beta1, eps=0",
            "rows": rows}


def weight_decay_examples():
    lr, decay = 0.1, 0.1
    histories = {}
    for name in ["Adam_L2", "AdamW", "SGD_L2", "SGDM_L2", "SGDW"]:
        p = torch.tensor([1.0, 10.0], dtype=torch.float64, requires_grad=True)
        if name == "Adam_L2":
            opt = torch.optim.Adam([p], lr=lr, weight_decay=decay, eps=0,
                                   decoupled_weight_decay=False)
        elif name == "AdamW":
            opt = torch.optim.AdamW([p], lr=lr, weight_decay=decay, eps=1e-8)
        else:
            opt = torch.optim.SGD([p], lr=lr, momentum=0.9 if name in ["SGDM_L2", "SGDW"] else 0,
                                  weight_decay=0 if name == "SGDW" else decay)
        rows = []
        for t in range(1, 3):
            p.grad = torch.zeros_like(p)
            if name == "SGDW":
                with torch.no_grad():
                    p.mul_(1 - lr * decay)
            opt.step()
            state = opt.state[p]
            rows.append({"t": t, "theta": p.detach().tolist(),
                         "momentum": state.get("exp_avg", state.get("momentum_buffer", torch.zeros_like(p))).tolist(),
                         "second_moment": state.get("exp_avg_sq", torch.zeros_like(p)).tolist()})
        histories[name] = rows
    expected = [0.99**2, 10 * 0.99**2]
    assert max(abs(a - b) for a, b in zip(histories["AdamW"][-1]["theta"], expected)) < 1e-12
    return {"lr": lr, "decay": decay, "initial_theta": [1, 10],
            "data_gradient": [0, 0], "histories": histories,
            "wrong_slide_sign_single_step": [1.01, 10.1]}


def noise_examples(steps=80, seed=2020):
    c, gamma, lr = 0.01, 0.55, 0.05
    rows = []
    for t in [0, 1, 9, 99, 999]:
        variance = c / (1 + t)**gamma
        rows.append({"t": t, "paper_variance": variance, "paper_std": math.sqrt(variance),
                     "slide_std_if_same_c": variance, "slide_variance_if_same_c": variance**2})
    rng = np.random.default_rng(seed)
    x = 0.0
    trajectory = [{"t": 0, "x": 0.0, "loss": 1.0, "noise": 0.0}]
    for t in range(steps):
        std = math.sqrt(c / (1 + t)**gamma)
        noise = float(rng.normal(0, std))
        gradient = 4 * x * (x*x - 1)
        x -= lr * (gradient + noise)
        trajectory.append({"t": t + 1, "x": x, "loss": (x*x - 1)**2, "noise": noise})
    return {"c": c, "gamma": gamma, "lr": lr, "seed": seed, "rows": rows,
            "double_well_loss": "(x*x-1)**2", "initial_x": 0,
            "no_noise_final_x": 0, "no_noise_final_loss": 1,
            "noisy_final_x": x, "noisy_final_loss": (x*x - 1)**2,
            "trajectory": trajectory,
            "quadratic_at_zero_expected_loss_after_one_step": 0.5 * lr**2 * c}


def create_results():
    return {
        "environment": {"python_device": "CPU", "torch": torch.__version__, "numpy": np.__version__},
        "rare_gradient": rare_gradient(), "amsgrad_bias": amsgrad_bias_example(), "linear_counterexample": linear_counterexample(),
        "swats": swats_projection(), "adabound": adabound_examples(), "schedules": schedules(),
        "radam": radam_examples(), "lookahead": lookahead_examples(),
        "nesterov": nesterov_examples(), "nadam": nadam_examples(),
        "weight_decay": weight_decay_examples(), "noise": noise_examples(),
    }


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / (name + ".png"), dpi=160, facecolor="white")
    plt.close(fig)


def make_figures(r):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    rare = r["rare_gradient"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.semilogy(rare["elapsed_after_spike"], rare["adam_coefficient"], label="Adam", color=COLORS[0])
    ax.semilogy(rare["elapsed_after_spike"], rare["amsgrad_coefficient"], label="AMSGrad (no debias)", color=COLORS[1])
    ax.set(xlabel="Updates after the large gradient", ylabel="Coefficient eta / sqrt(v)",
           title="What remains after one large gradient?")
    ax.legend()
    save_figure(fig, "memory-after-spike")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    sample = r["linear_counterexample"]["every_third_update"]
    for i, name in enumerate(["sgd", "adam", "amsgrad"]):
        ax.plot([row["t"] for row in sample], [row[name] for row in sample], label=name.upper(), color=COLORS[i])
    ax.axhline(-1, ls=":", color="gray", label="Best fixed x = -1")
    ax.set(xlabel="Update (one point every 3 steps)", ylabel="x", ylim=(-1.1, 1.1),
           title="Repeated gradients [3, -1, -1]")
    ax.legend()
    save_figure(fig, "adam-linear-counterexample")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    curve = r["adabound"]["curves"]
    t = np.array([row["t"] for row in curve])
    lower = np.array([row["lower"] for row in curve])
    upper = np.array([row["upper"] for row in curve])
    ax.fill_between(t, lower, upper, color=COLORS[0], alpha=0.13, label="Allowed coefficient")
    ax.loglog(t, lower, color=COLORS[0], label="Lower bound")
    ax.loglog(t, upper, color=COLORS[1], label="Upper bound")
    ax.axhline(0.1, ls=":", color=COLORS[2], label="Final coefficient 0.1")
    ax.set(xlabel="t", ylabel="Coefficient", title="AdaBound: two bounds approach the same value")
    ax.legend()
    save_figure(fig, "adabound-bounds")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    s = r["schedules"]
    for ax, key, title, color in zip(axes, ["triangular", "cosine_restart", "onecycle_three"],
                                    ["Triangular (half-cycle = 4)", "Cosine restarts (period = 8)", "One cycle, three phases"], COLORS):
        ax.plot(s["dense_t"], s[key], color=color)
        ax.set(xlabel="Schedule position", title=title)
    axes[0].set_ylabel("Learning rate")
    save_figure(fig, "learning-rate-schedules")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    rows, curve = r["radam"]["rows"], r["radam"]["curve"]
    axes[0].plot([x["t"] for x in rows], [x["rho"] for x in rows], marker="o", color=COLORS[0])
    axes[0].axhline(4, ls=":", label="Lecture: > 4", color=COLORS[1])
    axes[0].axhline(5, ls="--", label="PyTorch: > 5", color=COLORS[2])
    axes[0].set(xlabel="Update", ylabel="rho", title="The first adaptive update")
    axes[0].legend()
    axes[1].semilogx([x["t"] for x in curve if x["r"] is not None],
                     [x["r"] for x in curve if x["r"] is not None], color=COLORS[0])
    axes[1].set(xlabel="Update", ylabel="r", title="Rectification grows gradually", ylim=(0, 1.05))
    save_figure(fig, "radam-rectification")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    l = r["lookahead"]
    inner = l["inner"]
    axes[0].plot([0] + [x["inner_step"] for x in inner], [l["x0"]] + [x["fast"] for x in inner],
                 marker="o", label="Fast SGD steps", color=COLORS[0])
    axes[0].plot([l["k"], l["k"]], [l["fast_endpoint"], l["slow_after_sync"]],
                 "--", color=COLORS[1], label="Interpolate, then reset fast")
    axes[0].scatter([l["k"]], [l["slow_after_sync"]], color=COLORS[1], s=60)
    axes[0].set(xlabel="Gradient evaluations", ylabel="Parameter", title="One block without noise")
    axes[0].legend(fontsize=8)
    d = l["dynamics"][1:]
    for key, label, color in [("sgd_expected_loss", "SGD", COLORS[0]), ("la_expected_loss", "Lookahead", COLORS[1])]:
        axes[1].semilogy([x["updates"] for x in d], [x[key] for x in d], label=label, color=color)
    axes[1].set(xlabel="Gradient evaluations", ylabel="Expected x^2 / 2", title="With unit gradient-noise variance")
    axes[1].legend()
    save_figure(fig, "lookahead-bias-and-variance")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    rows = r["nesterov"]["rows"]
    for key, label, color, style in [
        ("explicit_theta", "Explicit NAG theta", COLORS[0], "-"),
        ("reparameterized_y", "Stored y = theta - beta*m", COLORS[1], "-"),
        ("torch_parameter", "PyTorch SGD nesterov", COLORS[2], ":"),
        ("heavy_ball_theta", "Heavy-ball theta", COLORS[3], "--")]:
        ax.plot([0] + [x["t"] for x in rows], [1] + [x[key] for x in rows],
                label=label, color=color, ls=style)
    ax.set(xlabel="Update", ylabel="Parameter", title="Match the parameter convention before comparing")
    ax.legend(fontsize=9)
    save_figure(fig, "nesterov-parameter-conventions")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    histories = r["weight_decay"]["histories"]
    names = ["Adam_L2", "AdamW", "SGD_L2", "SGDM_L2", "SGDW"]
    for j, ax in enumerate(axes):
        ratios = [histories[name][-1]["theta"][j] / [1, 10][j] for name in names]
        ax.bar(range(len(names)), ratios, color=[COLORS[0], COLORS[1], COLORS[2], COLORS[0], COLORS[1]])
        ax.set_xticks(range(len(names)), ["Adam + L2", "AdamW", "SGD + L2", "SGDM + L2", "SGDW"], rotation=25)
        for x, value in enumerate(ratios):
            ax.text(x, value + 0.02, f"{value:.4f}", ha="center", fontsize=9)
        ax.set(ylim=(0, 1.08), ylabel="Remaining fraction after 2 steps",
               title=f"Initial weight = {[1, 10][j]}")
    save_figure(fig, "weight-decay-states")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    n = r["noise"]
    path = n["trajectory"]
    axes[0].plot([x["t"] for x in path], [x["x"] for x in path], color=COLORS[1], label="Annealed noise")
    axes[0].axhline(0, color=COLORS[0], ls="--", label="No noise")
    axes[0].set(xlabel="Update", ylabel="x", title="Start exactly at x = 0")
    axes[0].legend()
    axes[1].plot([x["t"] for x in path], [x["loss"] for x in path], color=COLORS[1])
    axes[1].axhline(1, color=COLORS[0], ls="--")
    axes[1].set(xlabel="Update", ylabel="(x^2 - 1)^2", title="One seeded path in a double well")
    save_figure(fig, "annealed-gradient-noise")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = create_results()
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_figures(results)
    print(json.dumps({
        "torch": results["environment"]["torch"],
        "rare_spike_movement": results["rare_gradient"]["spike_movement"],
        "counterexample_final_x": results["linear_counterexample"]["final_x"],
        "swats_gamma": results["swats"]["gamma"],
        "radam_t5": results["radam"]["rows"][4],
        "lookahead_stationary_variance": results["lookahead"]["lookahead_stationary_variance"],
        "nesterov_torch_max_difference": results["nesterov"]["torch_max_abs_difference"],
        "noise_final_loss": results["noise"]["noisy_final_loss"],
        "figures": len(list(FIG.glob("*.png"))),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
