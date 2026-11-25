"""Run one auditable GAN batch using bundled real-image crops and loaded weights."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
from models import Generator, Discriminator, NOISE_DIM, encode_labels, discriminator_loss, generator_loss

ROOT = Path(__file__).resolve().parent

def run():
    torch.set_num_threads(2)
    torch.manual_seed(20171224)
    manifest = json.loads((ROOT / "data/manifest-full.json").read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in manifest}
    paths = sorted((ROOT / "data/nearest").glob("*.png"), key=lambda p: int(p.stem))[:8]
    labels = torch.tensor([rows[p.stem]["labels"] for p in paths])
    conditions = encode_labels(labels)
    real = torch.from_numpy(np.stack([
        np.asarray(Image.open(p).convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1
        for p in paths
    ]))
    # Explicitly choose a different observed color pair for each image.
    wrong_positions = [next(j for j in range(len(paths)) if not torch.equal(labels[i], labels[j]))
                       for i in range(len(paths))]
    wrong_conditions = conditions[wrong_positions]
    state = torch.load(ROOT / "outputs/mismatch.pt", map_location="cpu", weights_only=True)
    g, d = Generator(), Discriminator()
    g.load_state_dict(state["generator"]); d.load_state_dict(state["discriminator"])
    go = torch.optim.Adam(g.parameters(), lr=.0002, betas=(.5, .999))
    do = torch.optim.Adam(d.parameters(), lr=.0002, betas=(.5, .999))
    g_before = next(g.parameters()).detach().clone()
    d_before = next(d.parameters()).detach().clone()

    g.eval(); d.train()
    for p in d.parameters(): p.requires_grad_(True)
    go.zero_grad(set_to_none=True); do.zero_grad(set_to_none=True)
    with torch.no_grad():
        fake = g(torch.randn(len(paths), NOISE_DIM), conditions)
    rs, fs, ws = d(real, conditions), d(fake, conditions), d(real, wrong_conditions)
    dl = discriminator_loss(rs, fs, ws)
    dl.backward()
    g_grad_in_d_step = any(p.grad is not None for p in g.parameters())
    do.step()
    d_after_own_step = next(d.parameters()).detach().clone()
    d_delta = float((d_after_own_step - d_before).norm())

    d.eval(); g.train()
    do.zero_grad(set_to_none=True)
    for p in d.parameters(): p.requires_grad_(False)
    g_losses, g_grad_norms = [], []
    for _ in range(2):
        go.zero_grad(set_to_none=True)
        gl = generator_loss(d(g(torch.randn(len(paths), NOISE_DIM), conditions), conditions))
        gl.backward()
        g_grad_norms.append(float(next(g.parameters()).grad.norm()))
        go.step()
        g_losses.append(float(gl.detach()))
    d_change_in_g_steps = float((next(d.parameters()).detach() - d_after_own_step).abs().max())
    result = {
        "purpose": "One D update and two G updates on eight bundled real images; checkpoint files stay unchanged.",
        "source_image_ids": [p.stem for p in paths],
        "source_labels": labels.tolist(),
        "wrong_labels": labels[wrong_positions].tolist(),
        "batch_size": len(paths),
        "initial_checkpoint": "outputs/mismatch.pt",
        "seed": 20171224,
        "fresh_optimizer_state": True,
        "d_loss": float(dl.detach()),
        "d_components": {"real": float(.5 * (rs - 1).square().mean().detach()),
                         "fake": float(.25 * fs.square().mean().detach()),
                         "wrong_text": float(.25 * ws.square().mean().detach())},
        "g_losses": g_losses,
        "g_first_parameter_gradient_norms": g_grad_norms,
        "g_received_gradient_in_d_step": g_grad_in_d_step,
        "d_received_gradient_in_g_steps": any(p.grad is not None for p in d.parameters()),
        "g_first_parameter_change_norm": float((next(g.parameters()).detach() - g_before).norm()),
        "d_first_parameter_change_norm": d_delta,
        "d_parameter_change_during_g_steps": d_change_in_g_steps
    }
    (ROOT / "outputs/fresh-batch.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
