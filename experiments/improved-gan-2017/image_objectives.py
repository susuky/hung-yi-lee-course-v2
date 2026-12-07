"""Small, executable loss/update examples for paired and unpaired translation."""
from __future__ import annotations
import json
from pathlib import Path
import random
import torch
from torch import nn

def set_grad(module, value):
    for p in module.parameters():
        p.requires_grad_(value)

def paired_step(G, D, opt_g, opt_d, condition, target, lambda_l1=100.0):
    """D reads [condition, image]; G uses a fresh D forward after D's update."""
    bce = nn.BCEWithLogitsLoss()
    fake = G(condition)
    opt_d.zero_grad(set_to_none=True)
    real_logits = D(torch.cat([condition, target], dim=1))
    fake_logits = D(torch.cat([condition, fake.detach()], dim=1))
    d_real = bce(real_logits, torch.ones_like(real_logits))
    d_fake = bce(fake_logits, torch.zeros_like(fake_logits))
    loss_d = 0.5 * (d_real + d_fake)
    loss_d.backward()
    opt_d.step()

    set_grad(D, False)
    opt_g.zero_grad(set_to_none=True)
    fake_logits = D(torch.cat([condition, fake], dim=1))
    g_adv = bce(fake_logits, torch.ones_like(fake_logits))
    g_l1 = (fake - target).abs().mean()
    loss_g = g_adv + lambda_l1 * g_l1
    loss_g.backward()
    opt_g.step()
    set_grad(D, True)
    return {
        "d_real": float(d_real.detach()), "d_fake": float(d_fake.detach()),
        "d_total": float(loss_d.detach()), "g_adversarial": float(g_adv.detach()),
        "l1": float(g_l1.detach()), "g_total": float(loss_g.detach()),
    }

class ImagePool:
    """CycleGAN-style history: after filling, use an old fake with probability 1/2."""
    def __init__(self, capacity=50, seed=0):
        self.capacity = capacity
        self.images = []
        self.rng = random.Random(seed)

    def query(self, batch):
        if self.capacity == 0:
            return batch.detach()
        output = []
        for sample in batch.detach():
            image = sample.unsqueeze(0)
            if len(self.images) < self.capacity:
                self.images.append(image.clone())
                output.append(image)
            elif self.rng.random() > 0.5:
                index = self.rng.randrange(self.capacity)
                old = self.images[index].clone()
                self.images[index] = image.clone()
                output.append(old)
            else:
                output.append(image)
        return torch.cat(output, dim=0)

def cycle_step(G, F, D_x, D_y, opt_gf, opt_dx, opt_dy, x, y,
               pool_x, pool_y, lambda_cycle=10.0):
    """G:X->Y, F:Y->X, two LSGAN terms and both L1 cycles."""
    set_grad(D_x, False)
    set_grad(D_y, False)
    opt_gf.zero_grad(set_to_none=True)
    fake_y = G(x)
    fake_x = F(y)
    recovered_x = F(fake_y)
    recovered_y = G(fake_x)
    adv_y = ((D_y(fake_y) - 1) ** 2).mean()
    adv_x = ((D_x(fake_x) - 1) ** 2).mean()
    cycle_x = (recovered_x - x).abs().mean()
    cycle_y = (recovered_y - y).abs().mean()
    loss_gf = adv_y + adv_x + lambda_cycle * (cycle_x + cycle_y)
    loss_gf.backward()
    opt_gf.step()
    set_grad(D_x, True)
    set_grad(D_y, True)

    def update_d(discriminator, optimizer, real, fake):
        optimizer.zero_grad(set_to_none=True)
        loss = 0.5 * (((discriminator(real) - 1) ** 2).mean()
                      + discriminator(fake.detach()).square().mean())
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    d_x = update_d(D_x, opt_dx, x, pool_x.query(fake_x))
    d_y = update_d(D_y, opt_dy, y, pool_y.query(fake_y))
    return {
        "g_to_y_adversarial": float(adv_y.detach()),
        "f_to_x_adversarial": float(adv_x.detach()),
        "cycle_x_l1": float(cycle_x.detach()), "cycle_y_l1": float(cycle_y.detach()),
        "gf_total": float(loss_gf.detach()), "d_x": d_x, "d_y": d_y,
        "pool_x_size": len(pool_x.images), "pool_y_size": len(pool_y.images),
    }

def generator():
    # Small network for checking the update path; this is not the paper's U-Net.
    return nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(8, 1, 3, padding=1), nn.Tanh())

def discriminator(channels=1):
    return nn.Sequential(nn.Conv2d(channels, 8, 4, stride=2, padding=1),
                         nn.LeakyReLU(0.2),
                         nn.Conv2d(8, 1, 3, padding=1))

def run():
    torch.set_num_threads(2)
    torch.manual_seed(170505)
    x = torch.linspace(-1, 1, 16).view(1, 1, 1, 16).expand(2, 1, 16, 16).clone()
    y = x.transpose(2, 3).flip(3).clone()
    G, D = generator(), discriminator(2)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    paired = [paired_step(G, D, opt_g, opt_d, x, y) for _ in range(3)]

    torch.manual_seed(170519)
    G, F, D_x, D_y = generator(), generator(), discriminator(), discriminator()
    opt_gf = torch.optim.Adam(list(G.parameters()) + list(F.parameters()), lr=2e-4, betas=(0.5, 0.999))
    opt_dx = torch.optim.Adam(D_x.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_dy = torch.optim.Adam(D_y.parameters(), lr=2e-4, betas=(0.5, 0.999))
    pool_x, pool_y = ImagePool(50, 31), ImagePool(50, 73)
    cycle = [cycle_step(G, F, D_x, D_y, opt_gf, opt_dx, opt_dy, x, y,
                        pool_x, pool_y) for _ in range(3)]
    return {
        "purpose": "Executed loss and gradient paths on two 16x16 synthetic inputs",
        "paired": paired, "cycle": cycle, "shape": list(x.shape),
        "all_critic_parameters_restored": all(p.requires_grad for m in [D,D_x,D_y] for p in m.parameters()),
    }

if __name__ == "__main__":
    result = run()
    path = Path(__file__).resolve().parent / "outputs" / "image-objective-results.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
