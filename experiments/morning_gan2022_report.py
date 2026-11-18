"""ML2022 HW6: five-layer critic activation gradients on Crypko images.
Run from the course project root.  Default: CPU, 320 retained training images.
"""
import argparse, copy, json, math, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]

def initialize(m):
    name = m.__class__.__name__
    if "Conv" in name:
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif "BatchNorm" in name:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)

class Generator(nn.Module):
    """2022 notebook architecture; feature_dim is reduced for the CPU example."""
    def __init__(self, z_dim=100, feature_dim=8):
        super().__init__()
        f = feature_dim
        self.linear = nn.Sequential(
            nn.Linear(z_dim, 8*f*4*4, bias=False),
            nn.BatchNorm1d(8*f*4*4), nn.ReLU())
        def up(a, b):
            return nn.Sequential(
                nn.ConvTranspose2d(a, b, 5, 2, 2, output_padding=1, bias=False),
                nn.BatchNorm2d(b), nn.ReLU())
        self.image = nn.Sequential(
            up(8*f, 4*f), up(4*f, 2*f), up(2*f, f),
            nn.ConvTranspose2d(f, 3, 5, 2, 2, output_padding=1, bias=False), nn.Tanh())
        self.apply(initialize)
    def forward(self, z):
        h = self.linear(z)
        return self.image(h.reshape(len(z), -1, 4, 4))

class Critic(nn.Module):
    """The five Conv2d layers of the 2022 notebook, without sigmoid or BN."""
    def __init__(self, feature_dim=8):
        super().__init__()
        f = feature_dim
        widths = [3, f, 2*f, 4*f, 8*f]
        self.convs = nn.ModuleList(
            [nn.Conv2d(widths[i], widths[i+1], 4, 2, 1) for i in range(4)]
            + [nn.Conv2d(8*f, 1, 4, 1, 0)])
        self.apply(initialize)
    def forward(self, x, return_activations=False):
        activations = []
        for i, conv in enumerate(self.convs):
            x = conv(x)
            if i < 4:
                x = torch.nn.functional.leaky_relu(x, 0.2, inplace=False)
            activations.append(x)
        score = x.reshape(-1)
        return (score, activations) if return_activations else score

def load_images(paths):
    rows = []
    for path in paths:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB").resize(
                (64, 64), Image.Resampling.BILINEAR), dtype=np.float32)/255.0
        rows.append(torch.from_numpy(arr.copy()).permute(2, 0, 1)*2-1)
    return torch.stack(rows)

def penalty(critic, real, fake, alpha):
    mixed = (alpha*real.detach() + (1-alpha)*fake.detach()).requires_grad_(True)
    score = critic(mixed)
    grad = torch.autograd.grad(score.sum(), mixed, create_graph=True)[0]
    norms = grad.flatten(1).norm(p=2, dim=1)
    return (norms-1).square().mean(), norms

def activation_profile(critic, real):
    """Mean per-image L2 norm, for the mean-reduced real-data critic loss."""
    critic.eval()
    real = real.detach().requires_grad_(True)
    score, activations = critic(real, return_activations=True)
    real_loss = -score.mean()
    gradients = torch.autograd.grad(real_loss, activations)
    norms = [g.flatten(1).norm(p=2, dim=1).mean().item() for g in gradients]
    score2 = critic(real)
    input_grad = torch.autograd.grad(score2.sum(), real)[0]
    input_norms = input_grad.flatten(1).norm(p=2, dim=1)
    critic.train()
    return {
        "activation_shapes": [list(a.shape) for a in activations],
        "activation_gradient_norms": norms,
        "input_score_gradient_mean": input_norms.mean().item(),
        "input_score_gradient_min": input_norms.min().item(),
        "input_score_gradient_max": input_norms.max().item(),
        "expected_last_activation_gradient": 1/len(real),
        "last_activation_difference": abs(norms[-1]-1/len(real)),
        "real_loss": real_loss.item(),
    }

def save_grid(images, path, columns=8):
    pixels = ((images.detach().cpu().clamp(-1, 1)+1)*127.5).round().byte()
    rows = math.ceil(len(pixels)/columns)
    canvas = Image.new("RGB", (columns*64, rows*64), "white")
    for i, p in enumerate(pixels):
        canvas.paste(Image.fromarray(p.permute(1, 2, 0).numpy()),
                     ((i % columns)*64, (i//columns)*64))
    canvas.save(path)

def scalar_chain():
    rows = []
    for scale in [0.1, 1.0, 2.0]:
        x = torch.ones((), dtype=torch.float64, requires_grad=True)
        activations = []
        for _ in range(4):
            x = x*scale
            activations.append(x)
        actual = torch.autograd.grad(-x, activations)
        expected = [scale**(3-i) for i in range(4)]
        rows.append({"weight_each_layer": scale,
                     "absolute_gradient": [abs(g.item()) for g in actual],
                     "expected": expected})
    return rows

def run(args):
    started = time.time()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = ROOT/args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.data_dir:
        data_dir = Path(args.data_dir)
        paths = sorted(data_dir.glob("*.jpg"))
        data_source = str(data_dir)
    else:
        manifest = json.loads((ROOT/"datasets/gan-workshop/manifest.json")
                              .read_text(encoding="utf-8"))
        paths = [ROOT/p for p in manifest["train"]]
        data_source = "datasets/gan-workshop/manifest.json: train"
    if args.limit:
        paths = paths[:args.limit]
    if len(paths) < args.batch_size:
        raise ValueError("Use at least one complete batch of JPEG images.")
    if args.batch_size < 2:
        raise ValueError("Generator BatchNorm1d needs batch_size >= 2 in training.")
    device = torch.device(args.device)
    G0 = Generator(args.z_dim, args.feature_dim).to(device)
    D0 = Critic(args.feature_dim).to(device)
    G_state, D_state = copy.deepcopy(G0.state_dict()), copy.deepcopy(D0.state_dict())
    probe_paths = paths[:args.batch_size]
    real_probe = load_images(probe_paths).to(device)
    schedule_rng = torch.Generator().manual_seed(args.seed+1)
    order, cursor, schedule = torch.randperm(len(paths), generator=schedule_rng), 0, []
    for _ in range(args.steps):
        if cursor+args.batch_size > len(paths):
            order = torch.randperm(len(paths), generator=schedule_rng)
            cursor = 0
        schedule.append(order[cursor:cursor+args.batch_size].tolist())
        cursor += args.batch_size
    fixed_rng = torch.Generator().manual_seed(args.seed+2)
    fixed_z = torch.randn(32, args.z_dim, generator=fixed_rng).to(device)
    # Same optimizer and learning rate in all arms, to isolate the constraint.
    arms = [("clip-0.001", 0.001), ("clip-0.01", 0.01),
            ("clip-0.1", 0.1), ("gp-10", None)]
    result = {
        "source": "ML2022 HW6, notebook cells 13/14; report PDF page 19",
        "torch_version": torch.__version__, "device": str(device),
        "config": vars(args), "data_source": data_source,
        "training_image_count": len(paths),
        "probe_images": [str(p.relative_to(ROOT)).replace("\\", "/")
                         if p.is_relative_to(ROOT) else str(p) for p in probe_paths],
        "measurement": {
            "loss": "L_real = -mean_i D(x_i)",
            "activation": "post-LeakyReLU outputs of conv1..4, then raw conv5 output",
            "norm": "mean_i ||d L_real / d h_layer,i||_2",
            "input_norm": "mean_i ||d D(x_i) / d x_i||_2",
            "x_axis": "conv1 (input side) to conv5 (score side)",
            "plot_y_axis": "logarithmic scale of positive norms",
            "optimizer": "RMSprop lr=0.00005, all four arms",
        },
        "scalar_chain": scalar_chain(), "arms": [],
    }
    for label, clip_value in arms:
        arm_start = time.time()
        G, D = Generator(args.z_dim, args.feature_dim).to(device), Critic(args.feature_dim).to(device)
        G.load_state_dict(G_state); D.load_state_dict(D_state)
        G.train(); D.train()
        opt_G = torch.optim.RMSprop(G.parameters(), lr=5e-5)
        opt_D = torch.optim.RMSprop(D.parameters(), lr=5e-5)
        noise_rng = torch.Generator().manual_seed(args.seed+3)
        profiles = [{"step": 0, **activation_profile(D, real_probe)}]
        history, G_updates = [], 0
        for index, indices in enumerate(schedule):
            step = index+1
            real = load_images([paths[i] for i in indices]).to(device)
            z = torch.randn(args.batch_size, args.z_dim, generator=noise_rng).to(device)
            alpha = torch.rand(args.batch_size, 1, 1, 1, generator=noise_rng).to(device)
            opt_D.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake = G(z)
            adv = D(fake).mean()-D(real).mean()
            gp = torch.zeros((), device=device)
            mixed_norm_mean = None
            if clip_value is None:
                gp, mixed_norms = penalty(D, real, fake, alpha)
                mixed_norm_mean = mixed_norms.mean().item()
            D_loss = adv+args.gp_lambda*gp
            D_loss.backward(); opt_D.step()
            if clip_value is not None:
                with torch.no_grad():
                    for p in D.parameters():
                        p.clamp_(-clip_value, clip_value)
            G_loss = None
            if step % args.n_critic == 0:
                for p in D.parameters(): p.requires_grad_(False)
                opt_G.zero_grad(set_to_none=True)
                z_g = torch.randn(args.batch_size, args.z_dim, generator=noise_rng).to(device)
                loss_G = -D(G(z_g)).mean()
                loss_G.backward(); opt_G.step()
                for p in D.parameters(): p.requires_grad_(True)
                G_loss = loss_G.item()
                G_updates += 1
            history.append({"step": step, "adversarial_D_loss": adv.item(),
                            "penalty_unweighted": gp.item(), "mixed_input_gradient_mean": mixed_norm_mean,
                            "total_D_loss": D_loss.item(),
                            "G_loss": G_loss})
            if step in sorted(set([1, 20, args.steps//2, args.steps])):
                profiles.append({"step": step, **activation_profile(D, real_probe)})
        G.eval()
        with torch.no_grad(): samples = G(fixed_z)
        image_path = out/f"{label}-samples.png"
        save_grid(samples, image_path)
        checkpoint = out/f"{label}-last.pt"
        torch.save({"G": G.state_dict(), "D": D.state_dict(),
                    "opt_G": opt_G.state_dict(), "opt_D": opt_D.state_dict(),
                    "D_updates": args.steps, "G_updates": G_updates,
                    "config": vars(args), "clip_value": clip_value}, checkpoint)
        row = {"label": label, "clip_value": clip_value,
               "D_updates": args.steps, "G_updates": G_updates,
               "profiles": profiles, "history": history,
               "samples": str(image_path.relative_to(ROOT)).replace("\\", "/"),
               "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
               "D_parameter_abs_max": max(p.abs().max().item() for p in D.parameters()),
               "elapsed_seconds": round(time.time()-arm_start, 3)}
        result["arms"].append(row)
        print(json.dumps({"label": label, "final_profile": profiles[-1],
                          "G_updates": G_updates,
                          "elapsed_seconds": row["elapsed_seconds"]}), flush=True)
    result["elapsed_seconds"] = round(time.time()-started, 3)
    (out/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    print(json.dumps({"results": str((out/"results.json").relative_to(ROOT)),
                      "elapsed_seconds": result["elapsed_seconds"]}), flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", help="Directory directly containing the training JPGs")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--feature-dim", type=int, default=8)
    p.add_argument("--z-dim", type=int, default=100)
    p.add_argument("--n-critic", type=int, default=5)
    p.add_argument("--gp-lambda", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=2022)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="experiments/output/morning-gan2022")
    run(p.parse_args())
