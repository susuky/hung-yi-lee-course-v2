"""Reproducible examples for gradient-optimization and adaptive-optimizers.

Run from the project root:
  .qa/torch-env/Scripts/python.exe experiments/math_gradient_examples.py
All tensors use float64. Source lecture indices start at zero; the
optimizer examples below count updates with t=1,2,... .
"""
from __future__ import annotations
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/math-gradient"
FIG = ROOT / "assets/diagrams/math-gradient"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
checks = []
groups = {}


def serial(value):
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    return value


def close(name, actual, expected, atol=1e-10, rtol=1e-10):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    error = float(np.max(np.abs(a-b))) if a.size else 0.0
    ok = bool(np.allclose(a, b, atol=atol, rtol=rtol))
    checks.append({"name": name, "passed": ok, "max_abs_error": error,
                   "atol": atol, "rtol": rtol})
    assert ok, (name, actual, expected, error)


def truth(name, condition):
    ok = bool(condition)
    checks.append({"name": name, "passed": ok})
    assert ok, name


def bilinear_np(w):
    return (1-w[0]*w[1])**2


def bilinear_t(w):
    return (1-w[0]*w[1]).square()


def gd_path(w0, rate, hessian, steps):
    w = np.asarray(w0, dtype=float).copy()
    rows = [w.copy()]
    for _ in range(steps):
        w -= rate*(hessian @ w)
        rows.append(w.copy())
    return np.asarray(rows)


# 1. A scalar recurrence gives the entire trajectory, including the boundary.
scalar = []
for eta in [.1, .75, 1., 1.1]:
    p = torch.tensor(1., requires_grad=True)
    opt = torch.optim.SGD([p], lr=eta)
    trajectory = [p.item()]
    for _ in range(6):
        opt.zero_grad()
        p.square().backward()
        opt.step()
        trajectory.append(p.item())
    exact = (1-2*eta)**np.arange(7)
    close(f"scalar torch vs recurrence eta={eta}", trajectory, exact)
    scalar.append({"eta": eta, "multiplier": 1-2*eta,
                   "weights": trajectory, "loss": np.square(trajectory)})
groups["scalar_step"] = {"loss": "w^2", "initial_weight": 1., "cases": scalar,
                         "converges_from_nonzero": "0 < eta < 1"}

# 2. A flat loss curve can coexist with a large, changing gradient.
H = np.diag([2., 200.])
ravine = []
for eta in [.005, .01, .011]:
    path = gd_path([1, 1], eta, H, 8)
    exact = np.power(np.array([1-2*eta, 1-200*eta]), np.arange(9)[:, None])
    close(f"ravine closed form eta={eta}", path, exact)
    ravine.append({"eta": eta, "weights": path,
                   "loss": path[:, 0]**2+100*path[:, 1]**2,
                   "gradient_norm": np.linalg.norm(path @ H, axis=1)})
plateau = gd_path([0, 1], .01, H, 8)
close("plateau loss is exactly 100", np.sum(plateau**2*[1, 100], axis=1), 100)
close("plateau gradient norm is exactly 200", np.linalg.norm(plateau @ H, axis=1), 200)
w = np.array([1., 1.])
preconditioned = w-.5*np.diag([1., .01]) @ (H @ w)
close("diagonal preconditioner reaches quadratic minimum", preconditioned, [0, 0])
eta_opt = 2/(2+200)
groups["ravine"] = {"hessian": H, "condition_number": 100,
    "cases": ravine, "flat_loss_case_weights": plateau,
    "optimal_constant_gd_eta": eta_opt,
    "optimal_spectral_contraction": 99/101,
    "eta_1e-7_after_100000_updates": (1-2e-7)**100000,
    "preconditioner": np.diag([1., .01]), "preconditioned_next": preconditioned}

# 3. For a quadratic, the second-order decrease is exact, including overshoot.
quadratic = []
for eta in [.005, .01, .011]:
    g = H @ w
    first = -eta*(g @ g)
    second = .5*eta**2*(g @ H @ g)
    actual = .5*((w-eta*g) @ H @ (w-eta*g))-.5*(w @ H @ w)
    close(f"quadratic loss change eta={eta}", first+second, actual)
    quadratic.append({"eta": eta, "linear_term": first, "curvature_term": second,
                      "actual_loss_change": actual})
groups["quadratic_decrease"] = {"weight": w, "gradient": H @ w, "cases": quadratic}

# 4. Compute the lecture's exact gradient/Hessian and finite differences.
saddle = []
for point in [[0., 0.], [.3, -.7], [1., 1.], [10., .1]]:
    p = torch.tensor(point, requires_grad=True)
    g = torch.autograd.grad(bilinear_t(p), p)[0].detach().numpy()
    ht = torch.autograd.functional.hessian(bilinear_t, p).numpy()
    a, b = point
    gm = np.array([-2*b*(1-a*b), -2*a*(1-a*b)])
    hm = np.array([[2*b*b, -2+4*a*b], [-2+4*a*b, 2*a*a]])
    close(f"bilinear gradient {point}", g, gm)
    close(f"bilinear hessian {point}", ht, hm)
    h = 1e-5
    fd = np.array([(bilinear_np(np.array(point)+h*np.eye(2)[j])-
                    bilinear_np(np.array(point)-h*np.eye(2)[j]))/(2*h) for j in range(2)])
    close(f"bilinear finite difference {point}", fd, gm, atol=2e-8)
    saddle.append({"weight": point, "loss": bilinear_np(point),
                   "gradient": g, "hessian": ht, "eigenvalues": np.linalg.eigvalsh(ht)})
directions = []
for eps in [.01, .1, .5, 1., 2.]:
    down = bilinear_np([eps, eps])
    up = bilinear_np([eps, -eps])
    close(f"negative curvature exact epsilon={eps}", down, 1-2*eps**2+eps**4)
    close(f"positive curvature exact epsilon={eps}", up, 1+2*eps**2+eps**4)
    directions.append({"epsilon": eps, "along_1_1": down, "along_1_minus1": up,
                       "second_order_down": 1-2*eps**2, "remainder": eps**4})
close("saddle eigenvalues", saddle[0]["eigenvalues"], [-2, 2])
groups["saddle_and_taylor"] = {"points": saddle, "direction_steps": directions,
    "negative_direction_lower_loss_interval": "0 < |epsilon| < sqrt(2)"}

# 5. A low-dimensional slice and zero Hessian need the appropriate directions.
zero_hessian = []
for name, fn, value in [
    ("x^4", lambda x: x[0]**4, 1e-4),
    ("-x^4", lambda x: -x[0]**4, -1e-4),
    ("x^4-y^4", lambda x: x[0]**4-x[1]**4, None)]:
    p = torch.zeros(2, requires_grad=True)
    ht = torch.autograd.functional.hessian(fn, p).numpy()
    close(f"zero Hessian {name}", ht, np.zeros((2, 2)))
    zero_hessian.append({"function": name, "hessian_at_origin": ht,
                          "at_0.1_0": fn(torch.tensor([.1, 0])).item(),
                          "at_0_0.1": fn(torch.tensor([0, .1])).item()})
slice_h = np.diag([2., 2., -2.])
groups["slices_and_zero_eigenvalues"] = {"function": "x^2+y^2-z^2",
    "slice_z0_hessian": slice_h[:2, :2], "full_hessian": slice_h,
    "full_eigenvalues": np.linalg.eigvalsh(slice_h),
    "at_0_0_0.1": -.01, "higher_order_examples": zero_hessian}

# 6. Enumerate every possible sample; compare with the finite-population formula.
per_example = np.array([-3., -1., 1., 3.])
N = len(per_example)
population_variance = np.var(per_example)
variance = []
for B in [1, 2, 4]:
    no_replace = np.array([np.mean(per_example[list(idx)])
                          for idx in itertools.combinations(range(N), B)])
    with_replace = np.array([np.mean(per_example[list(idx)])
                            for idx in itertools.product(range(N), repeat=B)])
    formula = population_variance/B*(N-B)/(N-1)
    close(f"without replacement variance B={B}", no_replace.var(), formula)
    close(f"with replacement variance B={B}", with_replace.var(), population_variance/B)
    close(f"unbiased minibatch B={B}", no_replace.mean(), per_example.mean())
    variance.append({"batch_size": B, "means_without_replacement": no_replace,
                     "variance_without_replacement": no_replace.var(),
                     "variance_with_replacement": with_replace.var(),
                     "formula_without_replacement": formula})
groups["batch_gradient_variance"] = {"per_example_gradients": per_example,
    "full_gradient": per_example.mean(), "population_variance": population_variance,
    "cases": variance, "sampling_condition": "uniform batches at one fixed parameter"}

# 7. A minibatch can move at the full-loss minimum; order changes later gradients.
def one_epoch(order):
    theta = 0.
    rows = []
    for target in order:
        gradient = theta-target
        theta -= .1*gradient
        rows.append({"target": target, "gradient": gradient, "weight_after": theta,
                     "full_loss_after": .5*(theta*theta+1)})
    return rows
forward, reverse = one_epoch([1, -1]), one_epoch([-1, 1])
close("shuffle order forward", forward[-1]["weight_after"], -.01)
close("shuffle order reverse", reverse[-1]["weight_after"], .01)
close("noise can increase full loss at its minimum", forward[0]["full_loss_after"], .505)
groups["batch_order_and_noise"] = {"per_example_loss": "0.5*(w-a)^2, a in {-1,+1}",
    "full_loss": "0.5*(w^2+1)", "full_batch_next_from_zero": 0,
    "initial_full_loss": .5, "order_1_minus1": forward, "order_minus1_1": reverse,
    "updates_per_epoch_N20": [{"B": B, "updates": math.ceil(20/B)} for B in [1, 5, 20]]}

# 8. Expand momentum and check the corresponding constant-rate Torch optimizer.
gradients = np.array([1., 1., 0., -1.])
momentum_rows = []
velocity, theta = 0., 0.
p = torch.tensor(0., requires_grad=True)
sgd = torch.optim.SGD([p], lr=.1, momentum=.9)
for t, gradient in enumerate(gradients, 1):
    velocity = .9*velocity-.1*gradient
    theta += velocity
    expanded = -.1*sum(.9**(t-k)*gradients[k-1] for k in range(1, t+1))
    p.grad = torch.tensor(gradient)
    sgd.step()
    close(f"momentum expanded t={t}", velocity, expanded)
    close(f"momentum torch t={t}", theta, p.item())
    momentum_rows.append({"t": t, "gradient": gradient, "movement": velocity, "weight": theta})
close("old motion continues at zero current gradient", momentum_rows[2]["movement"], -.171)
groups["momentum_history"] = {"beta": .9, "eta": .1, "initial_movement": 0.,
    "rows": momentum_rows, "zero_gradient_zero_buffer_next": 0.}

# 9. When learning rates vary, putting the rate inside the buffer changes history.
rates = [.1, .01, .01]
raw_buffer, movement = 0., 0.
torch_style, lecture_style = 0., 0.
rate_rows = []
p = torch.tensor(0., requires_grad=True)
sgd = torch.optim.SGD([p], lr=rates[0], momentum=.9)
for t, eta in enumerate(rates, 1):
    raw_buffer = .9*raw_buffer+1
    torch_style -= eta*raw_buffer
    movement = .9*movement-eta
    lecture_style += movement
    p.grad = torch.tensor(1.)
    sgd.param_groups[0]["lr"] = eta
    sgd.step()
    close(f"scheduled torch momentum t={t}", p.item(), torch_style)
    rate_rows.append({"t": t, "lr": eta, "raw_gradient_buffer": raw_buffer,
                      "torch_weight": torch_style, "lecture_movement": movement,
                      "lecture_weight": lecture_style})
groups["momentum_schedule_conventions"] = {"gradient_each_step": 1., "beta": .9,
    "rows": rate_rows, "fixed_lr_equivalence": "movement = -eta * raw_gradient_buffer"}

# 10. Equal functions can have very different parameter-coordinate curvature.
sharpness = []
for a, b in [(1., 1.), (10., .1)]:
    h = np.array([[2*b*b, 2*a*b], [2*a*b, 2*a*a]])
    vals = np.linalg.eigvalsh(h)
    close(f"same product at {(a,b)}", a*b, 1)
    close(f"zero eigenvalue at {(a,b)}", vals[0], 0., atol=1e-12)
    sharpness.append({"weight": [a, b], "network_multiplier": a*b, "loss": 0.,
                      "hessian": h, "eigenvalues": vals,
                      "loss_after_w1_plus_0.01": bilinear_np([a+.01, b]),
                      "loss_after_w2_plus_0.01": bilinear_np([a, b+.01])})
close("curvature at (10,0.1)", sharpness[1]["eigenvalues"][1], 200.02)
groups["flatness_coordinates"] = {"network": "y=w1*w2*x", "cases": sharpness}

# 11. Coefficient and actual displacement are separate quantities in the update.
g = np.array([2., 20.])
sigma = abs(g)
coefficient = .1/sigma
displacement = -coefficient*g
close("normalized first step", displacement, [-.1, -.1])
eps_demo = {"gradient": 1e-12, "square_average": 1e-24, "epsilon": 1e-8, "lr": .1}
eps_demo["sqrt_then_epsilon_update"] = -.1*1e-12/(math.sqrt(1e-24)+1e-8)
eps_demo["epsilon_inside_sqrt_update"] = -.1*1e-12/math.sqrt(1e-24+1e-8)
groups["coordinate_normalization"] = {"gradient": g, "sigma": sigma,
    "effective_coefficient": coefficient, "actual_displacement": displacement,
    "epsilon_placement": eps_demo, "zero_gradient_with_positive_epsilon_update": 0.}

# 12. Historical RMS uses a mean; standard AdaGrad uses the accumulated sum.
grads = np.array([2., 2., 0., 2.])
sums, theta_sum, theta_mean, theta_scheduled = 0., 0., 0., 0.
adagrad_rows = []
p = torch.tensor(0., requires_grad=True)
ada = torch.optim.Adagrad([p], lr=.1, eps=0., lr_decay=0., initial_accumulator_value=0.)
for t, gradient in enumerate(grads, 1):
    sums += gradient**2
    standard = -.1*gradient/math.sqrt(sums)
    historical = -.1*gradient/math.sqrt(sums/t)
    scheduled = -(.1/math.sqrt(t))*gradient/math.sqrt(sums/t)
    theta_sum += standard
    theta_mean += historical
    theta_scheduled += scheduled
    p.grad = torch.tensor(gradient)
    ada.step()
    close(f"AdaGrad torch t={t}", p.item(), theta_sum)
    close(f"mean RMS step sqrt(t) relation t={t}", historical, math.sqrt(t)*standard)
    close(f"mean RMS with eta/sqrt(t) t={t}", theta_scheduled, theta_sum)
    adagrad_rows.append({"t": t, "gradient": gradient, "sum_g2": sums, "mean_g2": sums/t,
                        "standard_update": standard, "historical_mean_update": historical,
                        "standard_weight": theta_sum, "historical_mean_weight": theta_mean})
groups["adagrad_sum_vs_historical_mean"] = {"eta": .1, "epsilon": 0.,
    "initial_sum": 0., "rows": adagrad_rows}

# 13. RMSProp initial conditions and adaptation to a change in gradient scale.
rms_rows, v0, vf = [], 0., None
p = torch.tensor(0., requires_grad=True)
rms = torch.optim.RMSprop([p], lr=.1, alpha=.9, eps=0., momentum=0., centered=False)
theta0, thetaf = 0., 0.
for t, gradient in enumerate([2., 2., .2, .2], 1):
    v0 = .9*v0+.1*gradient**2
    vf = gradient**2 if vf is None else .9*vf+.1*gradient**2
    delta0, deltaf = -.1*gradient/math.sqrt(v0), -.1*gradient/math.sqrt(vf)
    theta0 += delta0
    thetaf += deltaf
    p.grad = torch.tensor(gradient)
    rms.step()
    close(f"RMSProp zero initialized torch t={t}", p.item(), theta0)
    rms_rows.append({"t": t, "g": gradient, "zero_initialized_v": v0,
                     "lecture_first_square_v": vf, "zero_initialized_update": delta0,
                     "lecture_first_square_update": deltaf})
scale_grads = np.array([.1]*100+[10.]*5+[.1]*100)
scale_history = {"rms_mean": np.sqrt(np.cumsum(scale_grads**2)/np.arange(1, 206))}
for alpha in [.9, .99]:
    v, rows = scale_grads[0]**2, [scale_grads[0]**2]
    for gradient in scale_grads[1:]:
        v = alpha*v+(1-alpha)*gradient**2
        rows.append(v)
    scale_history[f"rmsprop_alpha_{alpha}"] = np.sqrt(rows)
groups["rmsprop_initialization_and_memory"] = {"alpha": .9, "eta": .1,
    "rows": rms_rows, "scale_change_gradients": scale_grads,
    "history": scale_history, "selected_steps": [
        {"t": t, "gradient": scale_grads[t-1],
         **{name: arr[t-1] for name, arr in scale_history.items()}}
        for t in [1, 100, 101, 105, 106, 115, 150, 205]]}

# 14. Adam's first and second moments are checked against real optimizer updates.
adam_grads = np.array([2., -1., 0., 3.])
adam_rows, m, v, theta = [], 0., 0., 0.
p = torch.tensor(0., requires_grad=True)
adam = torch.optim.Adam([p], lr=.1, betas=(.9, .999), eps=0.)
for t, gradient in enumerate(adam_grads, 1):
    m = .9*m+.1*gradient
    v = .999*v+.001*gradient**2
    mh, vh = m/(1-.9**t), v/(1-.999**t)
    delta = -.1*mh/math.sqrt(vh)
    theta += delta
    p.grad = torch.tensor(gradient)
    adam.step()
    close(f"Adam hand calculation vs torch t={t}", p.item(), theta)
    adam_rows.append({"t": t, "g": gradient, "m": m, "v": v, "m_hat": mh,
                      "v_hat": vh, "update": delta, "weight": theta})
close("Adam corrected first update", adam_rows[0]["update"], -.1)
raw_first = -.1*(.1*2)/math.sqrt(.001*4)
close("uncorrected first-step amplification", raw_first/(-.1), math.sqrt(10))
cancel_m = .9*(.1*1)+.1*(-1)
cancel_v = .999*(.001*1)+.001*1
groups["adam_bias_correction"] = {"betas": [.9, .999], "eta": .1, "epsilon": 0.,
    "rows": adam_rows, "uncorrected_first_update": raw_first,
    "alternating_1_minus1": {"m2": cancel_m, "v2": cancel_v,
        "m_hat2": cancel_m/(1-.9**2), "v_hat2": cancel_v/(1-.999**2),
        "second_update": -.1*(cancel_m/(1-.9**2))/math.sqrt(cancel_v/(1-.999**2))}}

# 15. Correcting the zero initialization leaves finite-sample variability.
beta, mean_g2, var_g2 = .9, 2.5, 2.25
ema_variance = []
for t in [1, 2, 4, 8]:
    weights = (1-beta)*beta**np.arange(t-1, -1, -1)/(1-beta**t)
    samples = np.array(list(itertools.product([1., 4.], repeat=t)))
    estimates = samples @ weights
    close(f"EMA unbiased second moment t={t}", estimates.mean(), mean_g2)
    close(f"EMA finite sample variance t={t}", estimates.var(), var_g2*np.sum(weights**2))
    ema_variance.append({"updates": t, "normalized_weights": weights,
                         "mean_v_hat": estimates.mean(), "variance_v_hat": estimates.var(),
                         "standard_deviation_v_hat": estimates.std()})
groups["warmup_statistical_example"] = {"gradient_distribution": "g=1 or 2, probability 1/2 each",
    "independent_draws": True, "beta": beta, "true_second_moment": mean_g2,
    "true_variance_of_squared_gradient": var_g2, "rows": ema_variance}

# 16. Record schedule values against optimizer-update count.
warmup, dmodel = 4, 4
schedule = [{"update": t, "warmup_branch": .5*t*warmup**(-1.5),
             "decay_branch": .5*t**(-.5),
             "lr": .5*min(t**(-.5), t*warmup**(-1.5))}
            for t in range(1, 17)]
close("Noam learning-rate peak", schedule[3]["lr"], .25)
close("Noam learning-rate at update sixteen", schedule[15]["lr"], .125)
groups["learning_rate_schedule"] = {"d_model": dmodel, "warmup_updates": warmup, "rows": schedule}

# 17. Constant-rate stochastic GD has a calculable noise floor on one quadratic.
noise_rows, variance_constant, variance_decay = [], 0., 0.
for t in range(1, 101):
    variance_constant = .9**2*variance_constant+.1**2
    eta = 1/t
    variance_decay = (1-eta)**2*variance_decay+eta**2
    close(f"running-mean variance t={t}", variance_decay, 1/t)
    if t in [1, 2, 5, 10, 50, 100]:
        noise_rows.append({"t": t, "constant_eta": .1, "constant_variance": variance_constant,
                           "decay_eta": eta, "decay_variance": variance_decay,
                           "constant_expected_loss": .5*variance_constant,
                           "decay_expected_loss": .5*variance_decay})
groups["stochastic_step_floor"] = {"objective": "L(w)=0.5*w^2",
    "gradient": "g=w+xi", "xi": "independent +/-1 with equal probabilities",
    "initial_weight": 0., "constant_eta": .1, "stationary_variance": .1/(2-.1),
    "rows": noise_rows}

# 18. Train one tiny data-defined regression, and resume Adam from real state.
X = torch.tensor([[1., 10.], [1., -10.], [-1., 10.], [-1., -10.]])
target_w = torch.tensor([2., -.5])
y = X @ target_w
def regression_loss(p):
    return .5*((X @ p-y)**2).mean()
close("data-defined Hessian", (X.T @ X/len(X)).numpy(), np.diag([1., 100.]))
training = []
for name, opt_cls, lr, kwargs in [
    ("SGD", torch.optim.SGD, .01, {}),
    ("Adam", torch.optim.Adam, .1, {"betas": (.9, .999), "eps": 1e-8}),
    ("RMSprop", torch.optim.RMSprop, .05, {"alpha": .9, "eps": 1e-8})]:
    p = torch.zeros(2, requires_grad=True)
    opt = opt_cls([p], lr=lr, **kwargs)
    records = [{"update": 0, "weight": p.detach().numpy().copy(), "loss": regression_loss(p).item()}]
    for t in range(1, 401):
        opt.zero_grad()
        regression_loss(p).backward()
        gradnorm = p.grad.norm().item()
        before = p.detach().clone()
        opt.step()
        if t in [1, 5, 20, 100, 400]:
            records.append({"update": t, "weight": p.detach().numpy().copy(),
                            "loss": regression_loss(p).item(), "gradient_norm_before": gradnorm,
                            "update_norm": (p.detach()-before).norm().item()})
    training.append({"optimizer": name, "learning_rate": lr, "records": records})
close("SGD data-defined regression closed form", training[0]["records"][-1]["weight"],
      [2-2*.99**400, -.5])
def advance(p, opt, steps):
    rows = []
    for _ in range(steps):
        opt.zero_grad()
        regression_loss(p).backward()
        opt.step()
        rows.append(p.detach().numpy().copy())
    return rows
p = torch.zeros(2, requires_grad=True)
opt = torch.optim.Adam([p], lr=.1)
first5 = advance(p, opt, 5)
saved_weight = p.detach().clone()
saved_state = copy.deepcopy(opt.state_dict())
continued = advance(p, opt, 7)
resumed_p = saved_weight.clone().requires_grad_()
resumed_opt = torch.optim.Adam([resumed_p], lr=.1)
resumed_opt.load_state_dict(copy.deepcopy(saved_state))
resumed = advance(resumed_p, resumed_opt, 7)
reset_p = saved_weight.clone().requires_grad_()
reset_opt = torch.optim.Adam([reset_p], lr=.1)
reset = advance(reset_p, reset_opt, 7)
close("full Adam state resumes exact trajectory", resumed, continued, atol=0., rtol=0.)
truth("reset optimizer state changes next update", not np.allclose(reset[0], continued[0]))
groups["regression_and_optimizer_resume"] = {"X": X, "y": y, "optimal_weight": target_w,
    "loss_definition": "0.5 * mean squared error", "training": training,
    "checkpoint_after_updates": 5, "checkpoint_weight": saved_weight,
    "checkpoint_step": saved_state["state"][0]["step"],
    "checkpoint_exp_avg": saved_state["state"][0]["exp_avg"],
    "checkpoint_exp_avg_sq": saved_state["state"][0]["exp_avg_sq"],
    "continued": continued, "resumed": resumed, "reset": reset,
    "first_next_weight_difference_reset_minus_continued": np.array(reset[0])-continued[0]}

# 19. Multiplying the whole loss by a positive constant rescales both Adam moments.
scale_runs = []
for multiplier in [1., 100.]:
    p = torch.zeros(2, requires_grad=True)
    opt = torch.optim.Adam([p], lr=.1, eps=0.)
    rows = []
    for _ in range(12):
        opt.zero_grad()
        (multiplier*regression_loss(p)).backward()
        opt.step()
        rows.append(p.detach().numpy().copy())
    scale_runs.append({"loss_multiplier": multiplier, "weights": rows})
close("Adam positive loss scaling with epsilon zero", scale_runs[0]["weights"], scale_runs[1]["weights"])
groups["adam_loss_rescaling"] = {"epsilon": 0., "weight_decay": 0., "runs": scale_runs}

# Exact plots for the lessons, distinct from original video frames.
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
figures = []
def save_figure(fig, stem):
    svg = FIG / f"{stem}.svg"
    png = OUT / f"{stem}.png"
    fig.savefig(svg, bbox_inches="tight")
    fig.savefig(png, dpi=145, bbox_inches="tight")
    plt.close(fig)
    figures.append({"svg": svg.relative_to(ROOT).as_posix(),
                    "preview": png.relative_to(ROOT).as_posix()})

fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), constrained_layout=True)
z = np.linspace(-1.4, 1.4, 250)
a, b = np.meshgrid(z, z)
axes[0].contour(a, b, (1-a*b)**2, levels=[.1, .3, .6, 1., 1.5, 2.5, 4.], colors="#b4bbc6")
axes[0].plot(z, z, color="#116b66", label="(epsilon, epsilon)")
axes[0].plot(z, -z, color="#bc4e30", label="(epsilon, -epsilon)")
axes[0].scatter([0], [0], color="#151b24", zorder=4)
axes[0].set(xlabel="w1", ylabel="w2", title="Same zero gradient, different directions", aspect="equal")
axes[0].legend(fontsize=9)
e = np.linspace(-1.2, 1.2, 250)
axes[1].plot(e, (1-e**2)**2, color="#116b66", label="L(epsilon, epsilon)")
axes[1].plot(e, (1+e**2)**2, color="#bc4e30", label="L(epsilon, -epsilon)")
axes[1].axhline(1, color="#777", lw=1, ls=":")
axes[1].set(xlabel="epsilon", ylabel="Loss", title="At epsilon=0.1: 0.9801 versus 1.0201")
axes[1].legend(fontsize=9)
save_figure(fig, "saddle-directions")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), constrained_layout=True)
for eta, color in [(.005, "#116b66"), (.01, "#bc4e30"), (.011, "#6558a8")]:
    pth = gd_path([1, 1], eta, H, 25)
    if eta < .011:  # Close view; the divergent run remains on the loss panel.
        axes[0].plot(pth[:, 0], pth[:, 1], ".-", color=color, label=f"eta={eta}")
    axes[1].semilogy(np.arange(26), pth[:, 0]**2+100*pth[:, 1]**2, color=color, label=f"eta={eta}")
axes[0].set(xlabel="w1", ylabel="w2", ylim=(-1.12, 1.12), title="Stable and boundary trajectories")
axes[0].annotate("start", xy=(1, 1), xytext=(.88, .62), arrowprops={"arrowstyle": "->", "color": "#555"})
axes[1].set(xlabel="Optimizer updates", ylabel="Loss", title="A narrower stable range")
axes[0].legend(); axes[1].legend()
save_figure(fig, "ravine-trajectories")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), constrained_layout=True)
for name, values in scale_history.items():
    axes[0].plot(np.arange(1, 206), values, label=name.replace("_", " "))
axes[0].plot(np.arange(1, 206), abs(scale_grads), color="#777", ls=":", label="current |g|")
axes[0].set(xlabel="Update", ylabel="Gradient RMS", title="Five steep gradients after 100 small ones")
axes[0].legend(fontsize=8)
axes[1].plot([r["update"] for r in schedule], [r["lr"] for r in schedule], ".-", color="#116b66")
axes[1].axvline(4, color="#777", ls=":")
axes[1].set(xlabel="Optimizer update", ylabel="Learning rate",
            title="d_model=4, warmup=4; peak = 0.25")
save_figure(fig, "adaptive-memory-and-schedule")

summary = {"script": Path(__file__).relative_to(ROOT).as_posix(),
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "runtime": {"torch": torch.__version__, "numpy": np.__version__,
                "dtype": "float64", "torch_cpu_threads": 2},
    "source_videos": ["QW6uINn7uGk", "zzbr1h9sF54", "HYUXEeh3kwY"],
    "groups": groups, "figures": figures, "checks": checks,
    "group_count": len(groups), "check_count": len(checks),
    "all_passed": all(x["passed"] for x in checks)}
(OUT/"results.json").write_text(json.dumps(serial(summary), ensure_ascii=False, indent=2,
                                         allow_nan=False)+"\n", encoding="utf-8")
print(json.dumps({"groups": len(groups), "checks": len(checks),
                  "all_passed": summary["all_passed"], "figures": figures,
                  "result": "experiments/output/math-gradient/results.json"}, ensure_ascii=False), flush=True)
