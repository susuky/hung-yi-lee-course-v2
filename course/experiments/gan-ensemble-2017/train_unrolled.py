"""Unrolled GAN from the course-linked 2017 demo, ported to explicit PyTorch functions."""
from __future__ import annotations
from pathlib import Path
import argparse, copy, csv, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
DEFAULT = dict(seed=2017, steps=25000, batch_size=512, latent_dim=256,
               hidden=128, modes=8, radius=1.0, sigma=0.01,
               d_learning_rate=1e-4, g_learning_rate=1e-3,
               beta1=0.5, beta2=0.999, epsilon=1e-8,
               orthogonal_gain=1.4, eval_samples=4096, cpu_threads=2)
SNAPSHOTS = [0, 5000, 10000, 15000, 20000, 25000]


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(in_dim, hidden), nn.Linear(hidden, hidden),
            nn.Linear(hidden, out_dim)])

    def forward(self, x):
        return apply(list(self.parameters()), x)


def apply(params, x):
    x = torch.tanh(F.linear(x, params[0], params[1]))
    x = torch.tanh(F.linear(x, params[2], params[3]))
    return F.linear(x, params[4], params[5])


def initial_parameters(config, dtype=torch.float32):
    with torch.random.fork_rng():
        torch.manual_seed(config["seed"])
        g = MLP(config["latent_dim"], config["hidden"], 2).to(dtype)
        d = MLP(2, config["hidden"], 1).to(dtype)
        for network in [g, d]:
            for layer in network.layers:
                nn.init.orthogonal_(layer.weight, gain=config["orthogonal_gain"])
                nn.init.zeros_(layer.bias)
    return ([p.detach().clone().requires_grad_() for p in g.parameters()],
            [p.detach().clone().requires_grad_() for p in d.parameters()])


def adam_state(params):
    return dict(step=0, m=[torch.zeros_like(p) for p in params],
                v=[torch.zeros_like(p) for p in params])


def adam_update(params, grads, state, learning_rate, config):
    """Keras/TF 2017 Adam: bias-corrected rate; epsilon outside sqrt of raw v."""
    t = state["step"] + 1
    b1, b2, eps = config["beta1"], config["beta2"], config["epsilon"]
    rate = learning_rate * math.sqrt(1.0 - b2 ** t) / (1.0 - b1 ** t)
    ms = [b1 * m + (1.0 - b1) * grad for m, grad in zip(state["m"], grads)]
    vs = [b2 * v + (1.0 - b2) * grad.square() for v, grad in zip(state["v"], grads)]
    updated = [p - rate * m / (v.sqrt() + eps) for p, m, v in zip(params, ms, vs)]
    return updated, dict(step=t, m=ms, v=vs)


def detach_state(state):
    return dict(step=state["step"], m=[x.detach() for x in state["m"]],
                v=[x.detach() for x in state["v"]])


def discriminator_loss(d_params, real, fake):
    # This is -f in the minimax paper, averaged over each equal-sized batch.
    return F.softplus(-apply(d_params, real)).mean() + F.softplus(apply(d_params, fake)).mean()


def virtual_discriminator(g_params, d_params, d_state, real, latent, unroll_steps, config):
    fake = apply(g_params, latent)
    virtual = d_params
    state = d_state
    for _ in range(unroll_steps):
        loss = discriminator_loss(virtual, real, fake)
        gradient = torch.autograd.grad(loss, virtual, create_graph=True)
        virtual, state = adam_update(virtual, gradient, state,
                                    config["d_learning_rate"], config)
    return virtual, state, fake


def generator_objective(g_params, d_params, d_state, real, latent, unroll_steps, config):
    virtual, _, fake = virtual_discriminator(g_params, d_params, d_state, real,
                                            latent, unroll_steps, config)
    return -discriminator_loss(virtual, real, fake)


def gradients(g_params, d_params, d_state, real, latent, unroll_steps, config):
    # Both real updates use the same pre-update G and D. Virtual updates are discarded.
    fake = apply(g_params, latent)
    d_loss = discriminator_loss(d_params, real, fake.detach())
    d_grads = torch.autograd.grad(d_loss, d_params)
    g_loss = generator_objective(g_params, d_params, d_state, real, latent,
                                 unroll_steps, config)
    g_grads = torch.autograd.grad(g_loss, g_params)
    return d_grads, g_grads, float(d_loss.detach()), float(g_loss.detach())


def paired_step(g_params, d_params, g_state, d_state, real, latent, unroll_steps, config):
    dg, gg, dl, gl = gradients(g_params, d_params, d_state, real, latent, unroll_steps, config)
    new_g, new_gs = adam_update(g_params, gg, g_state, config["g_learning_rate"], config)
    new_d, new_ds = adam_update(d_params, dg, d_state, config["d_learning_rate"], config)
    stats = dict(d_loss=dl, g_loss=gl,
                 d_gradient_norm=math.sqrt(sum(float(x.detach().square().sum()) for x in dg)),
                 g_gradient_norm=math.sqrt(sum(float(x.detach().square().sum()) for x in gg)))
    return ([x.detach().requires_grad_() for x in new_g],
            [x.detach().requires_grad_() for x in new_d],
            detach_state(new_gs), detach_state(new_ds), stats)


def centers(config, endpoint=False):
    theta = np.linspace(0, 2 * np.pi, config["modes"], endpoint=endpoint)
    return np.column_stack([np.sin(theta), np.cos(theta)]) * config["radius"]


def next_batch(config, real_rng, latent_rng, dtype=torch.float32):
    n = config["batch_size"]
    c = torch.as_tensor(centers(config), dtype=dtype)
    indices = torch.randint(config["modes"], (n,), generator=real_rng)
    real = c[indices] + config["sigma"] * torch.randn(n, 2, generator=real_rng, dtype=dtype)
    latent = torch.randn(n, config["latent_dim"], generator=latent_rng, dtype=dtype)
    return real, latent


def shared_eval(config):
    latent_rng = torch.Generator().manual_seed(config["seed"] + 300)
    eval_z = torch.randn(config["eval_samples"], config["latent_dim"], generator=latent_rng)
    real_rng = torch.Generator().manual_seed(config["seed"] + 400)
    c = torch.as_tensor(centers(config), dtype=torch.float32)
    real = c[torch.arange(config["eval_samples"]) % config["modes"]]
    real = real + config["sigma"] * torch.randn(len(real), 2, generator=real_rng)
    return eval_z, real


def measure(samples, config):
    x = np.asarray(samples, dtype=np.float64)
    c = centers(config)
    all_dist = np.linalg.norm(x[:, None, :] - c[None, :, :], axis=2)
    nearest = np.argmin(all_dist, axis=1)
    distances = all_dist[np.arange(len(x)), nearest]
    close = distances <= 3.0 * config["sigma"]
    counts = np.bincount(nearest, minlength=config["modes"])
    near_counts = np.bincount(nearest[close], minlength=config["modes"])
    probs = counts / len(x)
    nonzero = probs > 0
    kl = float(np.sum(probs[nonzero] * np.log(probs[nonzero] * config["modes"])))
    return dict(count=len(x), nearest_counts=counts.tolist(),
                within_3sigma_counts=near_counts.tolist(),
                within_3sigma_count=int(close.sum()),
                within_3sigma_fraction=float(close.mean()),
                modes_with_near_samples=int((near_counts > 0).sum()),
                radius=3.0 * config["sigma"], distance_mean=float(distances.mean()),
                distance_median=float(np.median(distances)),
                distance_p90=float(np.quantile(distances, .9)),
                distance_max=float(distances.max()),
                nearest_mode_kl_to_uniform=kl,
                outside_zoom=int((np.abs(x) > 1.3).any(axis=1).sum()))


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def validation(output_dir=OUTPUT):
    """Directional finite differences check the gradient through virtual Adam."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(DEFAULT, latent_dim=8, hidden=16, batch_size=32)
    gp, dp = initial_parameters(cfg, torch.float64)
    ds = adam_state(dp)
    rr = torch.Generator().manual_seed(cfg["seed"] + 100)
    zr = torch.Generator().manual_seed(cfg["seed"] + 200)
    real, latent = next_batch(cfg, rr, zr, torch.float64)
    direction_rng = torch.Generator().manual_seed(12017)
    direction = [torch.randn(p.shape, generator=direction_rng, dtype=p.dtype) for p in gp]
    norm = math.sqrt(sum(float(x.square().sum()) for x in direction))
    direction = [x / norm for x in direction]
    rows = []
    for k in [0, 1, 2]:
        loss = generator_objective(gp, dp, ds, real, latent, k, cfg)
        full = torch.autograd.grad(loss, gp)
        derivative = sum(float((g * v).sum()) for g, v in zip(full, direction))
        h = 1e-5
        plus = [(p.detach() + h * v).requires_grad_() for p, v in zip(gp, direction)]
        minus = [(p.detach() - h * v).requires_grad_() for p, v in zip(gp, direction)]
        right = float(generator_objective(plus, dp, ds, real, latent, k, cfg).detach())
        left = float(generator_objective(minus, dp, ds, real, latent, k, cfg).detach())
        finite = (right - left) / (2 * h)
        error = abs(derivative - finite)
        assert error < 2e-7, (k, derivative, finite, error)
        vd, _, _ = virtual_discriminator(gp, dp, ds, real, latent, k, cfg)
        partial_loss = -discriminator_loss([p.detach() for p in vd], real, apply(gp, latent))
        partial = torch.autograd.grad(partial_loss, gp)
        partial_dir = sum(float((g * v).sum()) for g, v in zip(partial, direction))
        rows.append(dict(unrolling_steps=k, autograd=derivative, finite_difference=finite,
                         absolute_error=error, direct_term=partial_dir,
                         response_term=derivative-partial_dir))
    assert ds["step"] == 0 and all(torch.count_nonzero(x) == 0 for x in ds["m"] + ds["v"])
    old = centers(cfg, endpoint=True)
    actual = centers(cfg)
    assert len(np.unique(np.round(old, 12), axis=0)) == 7
    assert len(np.unique(np.round(actual, 12), axis=0)) == 8
    # A single scalar Adam update can be calculated independently with Python floats.
    p = [torch.tensor([.7], dtype=torch.float64)]
    g = [torch.tensor([-.3], dtype=torch.float64)]
    updated, state = adam_update(p, g, adam_state(p), .001, cfg)
    hand = .7 - .001 * math.sqrt(.001) / .5 * (-.15) / (math.sqrt(.00009) + 1e-8)
    assert abs(float(updated[0]) - hand) < 1e-14
    record = dict(status="pass", directional_gradients=rows,
                  virtual_steps_preserve_real_optimizer_state=True,
                  original_demo_component_count=8, original_demo_unique_centers=7,
                  current_experiment_unique_centers=8,
                  scalar_adam=dict(computed=float(updated[0]), hand=hand),
                  epsilon_convention="lr*sqrt(1-beta2**t)/(1-beta1**t)*m/(sqrt(v)+epsilon)")
    save_json(output_dir / "training-validation.json", record)
    return record


def train(config=None, output_dir=OUTPUT):
    cfg = dict(DEFAULT if config is None else config)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    snapshots = sorted(set([x for x in SNAPSHOTS if x <= cfg["steps"]] + [cfg["steps"]]))
    gp0, dp0 = initial_parameters(cfg)
    eval_z, real_eval = shared_eval(cfg)
    torch.save(dict(config=cfg, eval_z=eval_z, real_eval=real_eval,
                    initial_g=[p.detach() for p in gp0],
                    initial_d=[p.detach() for p in dp0]),
               out / "training-streams.pt")
    save_json(out / "training-config.json", dict(
        **cfg, unrolling_steps=[0, 1, 2], snapshots=snapshots,
        real_seed=cfg["seed"]+100, latent_seed=cfg["seed"]+200,
        eval_latent_seed=cfg["seed"]+300, eval_real_seed=cfg["seed"]+400,
        data_geometry="8 distinct centers, np.linspace endpoint=False",
        virtual_batch="same real and latent minibatch at every virtual step",
        update_order="G and D gradients from pre-update parameters, then both real Adam updates",
        real_optimizer_updates_per_paired_step=1,
        virtual_optimizer_state="copy current Adam moments and timestep, differentiate through K updates, discard",
        objective="G minimizes f=-BCE, D minimizes BCE; minimax/saturating generator",
        source="course-linked poolio demo, 2017-04-17; real data endpoint corrected"))
    bundle = dict(config=cfg, runs={})
    sample_arrays = {"centers":centers(cfg), "real_eval":real_eval.numpy(), "eval_z":eval_z.numpy()}
    summary = dict(status="running", config=cfg, runs={})
    start_all = time.perf_counter()
    for k in [0, 1, 2]:
        start = time.perf_counter()
        gp = [p.detach().clone().requires_grad_() for p in gp0]
        dp = [p.detach().clone().requires_grad_() for p in dp0]
        gs, ds = adam_state(gp), adam_state(dp)
        rr = torch.Generator().manual_seed(cfg["seed"] + 100)
        zr = torch.Generator().manual_seed(cfg["seed"] + 200)
        bundle["runs"][str(k)] = {}
        metrics = {}
        summary["runs"][str(k)] = dict(snapshots=metrics)
        def snapshot(step):
            with torch.no_grad():
                samples = apply(gp, eval_z).numpy().copy()
            metrics[str(step)] = measure(samples, cfg)
            sample_arrays[f"k{k}_step{step}"] = samples
            bundle["runs"][str(k)][str(step)] = dict(
                g=[p.detach().clone() for p in gp], d=[p.detach().clone() for p in dp],
                g_state=copy.deepcopy(gs), d_state=copy.deepcopy(ds),
                real_rng_state=rr.get_state(), latent_rng_state=zr.get_state())
            torch.save(bundle, out / "training-checkpoints.pt")
            np.savez_compressed(out / "training-snapshots.npz", **sample_arrays)
            save_json(out / "training-summary.json", summary)
            print(json.dumps(dict(event="snapshot", k=k, step=step, **metrics[str(step)])), flush=True)
        snapshot(0)
        with (out / f"training-k{k}-history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["step","d_loss","g_loss","d_gradient_norm","g_gradient_norm"])
            writer.writeheader()
            for step in range(1, cfg["steps"] + 1):
                real, latent = next_batch(cfg, rr, zr)
                if step == 1 and k == 0:
                    torch.save(dict(real=real, latent=latent), out / "training-first-batch.pt")
                gp, dp, gs, ds, stats = paired_step(gp, dp, gs, ds, real, latent, k, cfg)
                if not all(math.isfinite(v) for v in stats.values()):
                    raise FloatingPointError((k, step, stats))
                writer.writerow(dict(step=step, **stats))
                if step % 1000 == 0:
                    f.flush()
                    print(json.dumps(dict(event="progress", k=k, step=step,
                                          seconds=time.perf_counter()-start, **stats)), flush=True)
                if step in snapshots:
                    snapshot(step)
        summary["runs"][str(k)]["seconds"] = time.perf_counter() - start
        summary["runs"][str(k)]["real_d_updates"] = ds["step"]
        summary["runs"][str(k)]["real_g_updates"] = gs["step"]
        save_json(out / "training-summary.json", summary)
    summary["status"] = "complete"
    summary["total_seconds"] = time.perf_counter() - start_all
    save_json(out / "training-summary.json", summary)
    print(json.dumps(dict(event="complete", seconds=summary["total_seconds"])), flush=True)
    return summary


def load_checkpoint(unrolling_steps=0, step=25000, output_dir=OUTPUT):
    bundle = torch.load(Path(output_dir) / "training-checkpoints.pt", map_location="cpu", weights_only=True)
    cfg = bundle["config"]
    state = bundle["runs"][str(unrolling_steps)][str(step)]
    g = MLP(cfg["latent_dim"], cfg["hidden"], 2)
    d = MLP(2, cfg["hidden"], 1)
    g.load_state_dict(dict(zip(g.state_dict(), state["g"])))
    d.load_state_dict(dict(zip(d.state_dict(), state["d"])))
    g.eval(); d.eval()
    return dict(generator=g, discriminator=d,
                metadata=dict(config=cfg, unrolling_steps=unrolling_steps, step=step),
                g_state=state["g_state"], d_state=state["d_state"],
                real_rng_state=state["real_rng_state"], latent_rng_state=state["latent_rng_state"])


def generate_samples(unrolling_steps=0, step=25000, z=None, output_dir=OUTPUT):
    model = load_checkpoint(unrolling_steps, step, output_dir)
    if z is None:
        z = torch.load(Path(output_dir) / "training-streams.pt", map_location="cpu", weights_only=True)["eval_z"]
    with torch.no_grad():
        return model["generator"](torch.as_tensor(z, dtype=torch.float32)).numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--steps", type=int, default=DEFAULT["steps"])
    args = parser.parse_args()
    if args.validate:
        torch.set_num_threads(2)
        print(json.dumps(validation(), ensure_ascii=False, indent=2), flush=True)
    if args.train:
        train(dict(DEFAULT, steps=args.steps))
    if not args.validate and not args.train:
        parser.print_help()
