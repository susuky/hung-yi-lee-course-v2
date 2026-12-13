"""DLHLP 2020 voice conversion: IN/AdaIN on synthetic acoustic features.
Run: python experiments/voice_conversion_2020.py --steps 1200
The generated sounds are synthetic harmonic tones, not recordings of speakers.
"""
from pathlib import Path
import argparse, json, math, wave
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/voice-conversion-2020"
FIG = ROOT / "assets/figures/voice-conversion-2020"
AUDIO = ROOT / "assets/audio/voice-conversion-2020"
for p in (OUT, FIG, AUDIO):
    p.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110})
torch.set_num_threads(4)

def norm_time(x, eps=1e-5):
    return (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + eps)

def content_batch(n, generator, length=64):
    t = torch.linspace(0, 1, length)
    f = torch.rand(n, 4, 1, generator=generator) * 3 + 1
    ph = torch.rand(n, 4, 1, generator=generator) * (2 * math.pi)
    z = torch.sin(2 * math.pi * f * t + ph) + .35 * torch.cos(2 * math.pi * (f + 2) * t - ph)
    return norm_time(z, 1e-8)

def random_batch(n, generator):
    z = content_batch(n, generator)
    a = .6 + 1.2 * torch.rand(n, 4, 1, generator=generator)
    b = -1.2 + 2.4 * torch.rand(n, 4, 1, generator=generator)
    return a * z + b

class TinyVC(nn.Module):
    def __init__(self, use_in):
        super().__init__()
        self.use_in = use_in
        self.content_net = nn.Sequential(nn.Conv1d(4, 16, 3, padding=1), nn.Tanh(),
                                         nn.Conv1d(16, 4, 3, padding=1))
        self.style_net = nn.Sequential(nn.Linear(8, 24), nn.Tanh(), nn.Linear(24, 8))
        with torch.no_grad():
            self.style_net[-1].weight.mul_(.05)
            self.style_net[-1].bias.zero_()
            self.style_net[-1].bias[:4].fill_(1.)
            self.content_net[-1].weight.mul_(.05)
            self.content_net[-1].bias.zero_()

    def encode_content(self, x):
        base = norm_time(x) if self.use_in else x
        z = base + self.content_net(base)
        return norm_time(z) if self.use_in else z

    def encode_style(self, ref):
        stats = torch.cat([ref.mean(-1), ref.std(-1, unbiased=False)], dim=1)
        return self.style_net(stats)

    def decode(self, z, style):
        gamma, beta = style.chunk(2, dim=1)
        return gamma[:, :, None] * z + beta[:, :, None]

    def forward(self, x, ref):
        return self.decode(self.encode_content(x), self.encode_style(ref))

def train_model(use_in, steps):
    torch.manual_seed(2020)
    model = TinyVC(use_in)
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(41)
    history = []
    for i in range(steps):
        x = random_batch(32, rng)
        y = model(x, x)
        loss = (y - x).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i == 0 or (i + 1) % 40 == 0:
            history.append([i + 1, float(loss.detach())])
    return model.eval(), history

def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    return str((FIG / name).relative_to(ROOT)).replace("\\", "/")

def mse(x, y):
    return float((x - y).square().mean())

def synthesize(features, seconds=2.4, sr=16000):
    """Map four artificial feature tracks to a harmonic sound with pitch and timbre."""
    x = np.asarray(features)
    n = round(seconds * sr)
    axis = np.linspace(0, 1, n)
    u = np.stack([np.interp(axis, np.linspace(0, 1, x.shape[1]), row) for row in x])
    f0 = 170 * np.exp(.22 * u[0])
    phase = 2 * np.pi * np.cumsum(f0) / sr
    tilt = np.clip(1.5 + .25 * u[1], .7, 2.5)
    formant = np.clip(950 + 180 * u[2], 300, 1800)
    amp = .75 + .20 * np.tanh(u[3])
    y = np.zeros(n)
    for k in range(1, 13):
        harmonic_amp = k ** (-tilt) * (.3 + np.exp(-.5 * ((k * f0 - formant) / 260) ** 2))
        y += harmonic_amp * np.sin(k * phase)
    envelope = np.minimum(axis / .04, 1) * np.minimum((1 - axis) / .05, 1)
    y *= amp * np.clip(envelope, 0, 1)
    y = .75 * y / max(np.max(np.abs(y)), 1e-9)
    return y, f0

def write_wav(name, y, sr=16000):
    p = AUDIO / name
    with wave.open(str(p), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr)
        f.writeframes(np.round(y * 32767).astype("<i2").tobytes())
    return {"path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "duration_seconds": len(y) / sr, "sample_rate": sr,
            "type": "custom_synthetic_harmonic_sound", "peak": float(np.max(np.abs(y)))}

def run(steps=1200):
    torch.manual_seed(2020)
    results = {"seed": 2020, "steps_per_model": steps, "batch_size": 32,
               "device": "cpu", "training": "reconstruction only; independent synthetic utterances",
               "test": "new content sequences and reference utterances from seed 733"}
    # A four-number example with population variance.
    x = torch.tensor([[[1., 3., 5., 7.]]], dtype=torch.float64)
    z = norm_time(x, 0.)
    y = 2 * z + 10
    results["hand_example"] = {"input": x.flatten().tolist(), "mean": 4., "variance": 5.,
                              "normalized": z.flatten().tolist(), "gamma": 2., "beta": 10.,
                              "adain": y.flatten().tolist(), "output_mean": float(y.mean()),
                              "output_variance": float(y.var(unbiased=False))}
    scaled = 3 * x + 8
    results["in_positive_affine_max_error"] = float((norm_time(x, 0.) - norm_time(scaled, 0.)).abs().max())
    # Time order can still carry the label after IN: increasing vs decreasing.
    increasing = torch.tensor([[-1., 0., 1.]]).view(1, 1, 3)
    decreasing = increasing.flip(-1)
    results["remaining_order_information"] = {
        "first_moment_equal": bool(torch.allclose(norm_time(increasing).mean(-1), norm_time(decreasing).mean(-1))),
        "last_minus_first": [float((norm_time(v)[..., -1]-norm_time(v)[..., 0]).item()) for v in (increasing, decreasing)],
        "mean_pool_after_in_max_abs": float(norm_time(torch.randn(12, 4, 64)).mean(-1).abs().max())}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    for a, values, title in zip(ax, [x.flatten(), z.flatten(), y.flatten()], ["Input", "IN over time", "AdaIN: gamma=2, beta=10"]):
        a.plot(range(1, 5), values, "o-", lw=2); a.set_title(title); a.set_xlabel("Time frame")
        a.axhline(float(values.mean()), ls="--", color="#d77725", label=f"mean={float(values.mean()):.1f}")
        a.legend()
    savefig(fig, "01-in-adain-hand.png")

    models, histories = {}, {}
    for name, flag in [("raw_ae", False), ("in_adain", True)]:
        models[name], histories[name] = train_model(flag, steps)
        torch.save({"state_dict": models[name].state_dict(), "use_in": flag, "steps": steps,
                    "seed": 2020}, OUT / (name + ".pt"))
    results["parameters_per_model"] = sum(p.numel() for p in models["in_adain"].parameters())

    rng = torch.Generator().manual_seed(733)
    z_source, z_ref = content_batch(128, rng), content_batch(128, rng)
    a_source = torch.tensor([.8, 1.4, .7, 1.2]).view(1, 4, 1)
    b_source = torch.tensor([-.9, .7, -.4, .3]).view(1, 4, 1)
    a_target = torch.tensor([1.5, .7, 1.3, .9]).view(1, 4, 1)
    b_target = torch.tensor([.9, -.6, .8, -.4]).view(1, 4, 1)
    source = a_source * z_source + b_source
    reference = a_target * z_ref + b_target
    truth = a_target * z_source + b_target
    with torch.no_grad():
        outputs = {name: model(source, reference) for name, model in models.items()}
        results["metrics"] = {}
        for name, model in models.items():
            source_recon = model(source, source)
            target_recon = model(reference, reference)
            swapped_content = norm_time(outputs[name])
            results["metrics"][name] = {
                "source_reconstruction_mse": mse(source_recon, source),
                "reference_reconstruction_mse": mse(target_recon, reference),
                "conversion_mse": mse(outputs[name], truth),
                "content_normalized_mse": mse(swapped_content, z_source),
                "speaker_mean_mse": mse(outputs[name].mean(-1), b_target[0, :, 0].expand(128, -1)),
                "speaker_std_mse": mse(outputs[name].std(-1, unbiased=False), a_target[0, :, 0].expand(128, -1))}
        results["identity_shortcut"] = {"reconstruction_mse": 0., "conversion_mse": mse(source, truth)}
        results["content_invariance_mse"] = mse(models["in_adain"].encode_content(source),
                                                 models["in_adain"].encode_content(truth))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for name, h in histories.items():
        h = np.array(h); ax[0].semilogy(h[:, 0], h[:, 1], label=name, lw=2)
    ax[0].set(xlabel="Update", ylabel="Reconstruction MSE", title="Both models optimize reconstruction"); ax[0].legend()
    labels = ["Copy input", "Raw AE", "IN + AdaIN"]
    conv = [results["identity_shortcut"]["conversion_mse"]] + [results["metrics"][n]["conversion_mse"] for n in models]
    ax[1].bar(labels, conv, color=["#777777", "#d77725", "#167e9b"])
    ax[1].set(ylabel="Conversion MSE", title="Reference changes, source content stays")
    for k, v in enumerate(conv): ax[1].text(k, v + .04, f"{v:.4f}", ha="center")
    savefig(fig, "02-reconstruction-conversion.png")

    fig, axs = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    for c, ax in enumerate(axs):
        ax.plot(source[0, c], color="#777777", alpha=.6, label="Source")
        ax.plot(truth[0, c], color="#333333", lw=2, label="Target truth")
        ax.plot(outputs["raw_ae"][0, c], color="#d77725", ls="--", label="Raw AE")
        ax.plot(outputs["in_adain"][0, c], color="#167e9b", ls=":", lw=2, label="IN + AdaIN")
        ax.set_ylabel(f"Channel {c+1}")
    axs[0].legend(ncol=4, fontsize=9); axs[0].set_title("Same content, different channel mean and scale")
    axs[-1].set_xlabel("Time frame")
    savefig(fig, "03-feature-conversion.png")

    with torch.no_grad():
        m = models["in_adain"]
        h = m.encode_content(source[:1])
        e0, e1 = m.encode_style(source[:1]), m.encode_style(reference[:1])
        alphas = [0., .25, .5, .75, 1.]
        interpolated = [m.decode(h, (1-a)*e0+a*e1) for a in alphas]
        results["interpolation"] = [{"alpha": a, "channel_mean": v.mean(-1).flatten().tolist(),
                                     "channel_std": v.std(-1, unbiased=False).flatten().tolist()}
                                    for a, v in zip(alphas, interpolated)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    colors = plt.cm.viridis(np.linspace(.1, .9, len(alphas)))
    for a, v, color in zip(alphas, interpolated, colors):
        ax[0].plot(v[0, 0], color=color, label=f"alpha={a:g}")
    ax[0].set(xlabel="Time frame", ylabel="Channel 1", title="Interpolate the style code"); ax[0].legend(fontsize=8)
    means = np.array([r["channel_mean"] for r in results["interpolation"]])
    for c in range(4): ax[1].plot(alphas, means[:, c], "o-", label=f"Channel {c+1}")
    ax[1].set(xlabel="alpha", ylabel="Output mean", title="Linear AdaIN head, fixed content"); ax[1].legend(fontsize=8)
    savefig(fig, "04-style-interpolation.png")

    # Different temporal order survives channel mean/variance removal.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for values, name in [(increasing, "Increasing"), (decreasing, "Decreasing")]:
        ax[0].plot(norm_time(values).flatten(), "o-", label=name)
    ax[0].set(xlabel="Time index", ylabel="Normalized feature", title="Same mean and variance; different order"); ax[0].legend()
    ax[1].bar(["Without IN", "With IN"], [.658, .375], color=["#d77725", "#167e9b"])
    ax[1].set(ylim=(0, 1), ylabel="Speaker classification accuracy", title="Chou et al. 2019, Table 1")
    ax[1].text(0, .68, "65.8%", ha="center"); ax[1].text(1, .40, "37.5%", ha="center")
    savefig(fig, "05-what-in-retains.png")

    results["audio"] = []
    audio_features = {"toy-source.wav": source[0], "toy-reference.wav": reference[0],
                      "toy-converted.wav": outputs["in_adain"][0], "toy-interpolation-half.wav": interpolated[2][0]}
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.3), sharex=False)
    for name, values in audio_features.items():
        sound, f0 = synthesize(values.numpy())
        entry = write_wav(name, sound); entry["median_f0_hz"] = float(np.median(f0))
        results["audio"].append(entry)
        ax[0].plot(np.arange(len(f0))/16000, f0, label=name.replace("toy-", "").replace(".wav",""), alpha=.8)
    ax[0].set(ylabel="Synthesizer F0 (Hz)", title="Synthetic harmonic sounds generated from the four feature tracks"); ax[0].legend(fontsize=9)
    snd, _ = synthesize(outputs["in_adain"][0].numpy())
    ax[1].plot(np.arange(1200)/16000, snd[:1200], lw=.8)
    ax[1].set(xlabel="Time (s)", ylabel="Amplitude", title="Beginning of converted sound")
    savefig(fig, "06-synthetic-audio.png")

    results["figures"] = [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted(FIG.glob("*.png"))]
    results["history"] = histories
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in results.items() if k not in ("history",)}, ensure_ascii=False, indent=2))
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()
    run(args.steps)
