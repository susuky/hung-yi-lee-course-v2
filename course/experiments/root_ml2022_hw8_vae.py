"""2022 HW8 VAE mechanics, run on the available 2023 TA face release."""
from pathlib import Path
import copy
import json
import time
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/ml2023-hw08"
SEED = 48763

class OfficialVAE(nn.Module):
    """Same layer shapes and ReLU heads as the 2022 official Notebook, 16th cell (index 15)."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(12, 24, 4, 2, 1), nn.ReLU())
        self.enc_out_1 = nn.Sequential(nn.Conv2d(24, 48, 4, 2, 1), nn.ReLU())
        self.enc_out_2 = nn.Sequential(nn.Conv2d(24, 48, 4, 2, 1), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(48, 24, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(24, 12, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(12, 3, 4, 2, 1), nn.Tanh())

    def encode(self, x):
        h = self.encoder(x)
        return self.enc_out_1(h), self.enc_out_2(h)

    def forward(self, x, generator=None, use_mean=False):
        mu, logvar = self.encode(x)
        eps = torch.randn(mu.shape, generator=generator, device=mu.device)
        z = mu if use_mean else mu + (.5 * logvar).exp() * eps
        return self.decoder(z), mu, logvar

def images(raw, ids):
    return torch.from_numpy(np.array(raw[ids])).permute(0, 3, 1, 2).float().div(127.5).sub(1)

def terms(recon, x, mu, logvar, reduction):
    mse = (recon - x).square().mean()
    k = .5 * (mu.square() + logvar.exp() - 1 - logvar)
    kl = k.sum() if reduction == "sum" else k.mean()
    return mse + kl, mse, k

def array_stats(a):
    a = np.asarray(a)
    return {"min": float(a.min()), "mean": float(a.mean()), "max": float(a.max())}

def rank_positions(scores):
    order = np.argsort(-scores, kind="stable")
    positions = np.empty(len(order), dtype=np.int64)
    positions[order] = np.arange(1, len(order) + 1)
    return positions

def gradient_norm(loss, model):
    grads = torch.autograd.grad(loss, list(model.encoder.parameters()) +
                                list(model.enc_out_1.parameters()) +
                                list(model.enc_out_2.parameters()), retain_graph=True)
    return float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())

def reduction_demo(model, x):
    """Duplicate the exact observations/eps to isolate reduction, not new data."""
    generator = torch.Generator().manual_seed(SEED + 10)
    recon, mu, logvar = model(x, generator=generator)
    mse = (recon - x).square().mean()
    k = .5 * (mu.square() + logvar.exp() - 1 - logvar)
    rows = []
    for repeat in [1, 2, 4]:
        rr, xx = recon.repeat(repeat, 1, 1, 1), x.repeat(repeat, 1, 1, 1)
        mm, ll = mu.repeat(repeat, 1, 1, 1), logvar.repeat(repeat, 1, 1, 1)
        _, m, kk = terms(rr, xx, mm, ll, "sum")
        rows.append({"batch_size": len(xx), "pixels_per_image": int(x[0].numel()),
                     "latent_per_image": int(mu[0].numel()), "mse_mean": float(m.detach()),
                     "kl_sum": float(kk.sum().detach()), "kl_mean": float(kk.mean().detach())})
    return {"duplicated_batch": rows,
            "encoder_gradient_norms": {"mse_mean": gradient_norm(mse, model),
                                      "kl_sum": gradient_norm(k.sum(), model),
                                      "kl_mean": gradient_norm(k.mean(), model)},
            "initial_mu": array_stats(mu.detach().numpy()),
            "initial_logvar": array_stats(logvar.detach().numpy())}

@torch.inference_mode()
def validation(model, x, seed=SEED + 30):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    sums = {"mse": 0., "kl_per_latent": 0., "mu_mean": 0., "logvar_mean": 0.,
            "mu_zero_fraction": 0., "logvar_zero_fraction": 0.}
    for start in range(0, len(x), 64):
        batch = x[start:start + 64]
        recon, mu, logvar = model(batch, generator=g)
        _, mse, k = terms(recon, batch, mu, logvar, "sum")
        values = [mse, k.mean(), mu.mean(), logvar.mean(),
                  (mu == 0).float().mean(), (logvar == 0).float().mean()]
        for key, value in zip(sums, values):
            sums[key] += float(value) * len(batch)
    return {key: value / len(x) for key, value in sums.items()}

@torch.inference_mode()
def repeated_inference(model, raw, ids, out, draws=8):
    model.eval()
    # Fixed seeds define independent draws; score arrays retain the original IDs.
    x = images(raw, ids)
    all_scores = []
    selected = np.arange(min(8, len(ids)))
    sample_images = []
    average_reconstruction = torch.zeros_like(x)
    for draw in range(draws):
        g = torch.Generator().manual_seed(SEED + 100 + draw)
        scores, chosen = [], []
        for start in range(0, len(x), 64):
            batch = x[start:start + 64]
            recon, _, _ = model(batch, generator=g)
            average_reconstruction[start:start + len(batch)] += recon / draws
            scores.append((recon - batch).square().flatten(1).sum(1).sqrt().numpy())
            if start == 0:
                chosen.append(recon[selected].numpy())
        all_scores.append(np.concatenate(scores))
        sample_images.append(np.concatenate(chosen))
    mean_scores, mean_images, means, logvars = [], [], [], []
    for start in range(0, len(x), 64):
        batch = x[start:start + 64]
        mu, logvar = model.encode(batch)
        recon = model.decoder(mu)
        mean_scores.append((recon - batch).square().flatten(1).sum(1).sqrt().numpy())
        means.append(mu.numpy())
        logvars.append(logvar.numpy())
        if start == 0:
            mean_images.append(recon[selected].numpy())
    samples = np.stack(all_scores)
    at_mu = np.concatenate(mean_scores)
    score_of_mean_image = (average_reconstruction - x).square().flatten(1).sum(1).sqrt().numpy()
    mc_mean = samples.mean(0)
    first, second = samples[0], samples[1]
    p1, p2 = rank_positions(first), rank_positions(second)
    top_n = 20
    top1 = np.argsort(-first, kind="stable")[:top_n]
    top2 = np.argsort(-second, kind="stable")[:top_n]
    largest = np.argsort(-np.abs(p1 - p2), kind="stable")[:8]
    examples = [{"test_id": int(ids[i]), "score_draw1": float(first[i]),
                 "score_draw2": float(second[i]), "rank_draw1": int(p1[i]),
                 "rank_draw2": int(p2[i]), "score_mc_mean": float(mc_mean[i]),
                 "score_at_mu": float(at_mu[i])} for i in largest]
    np.savez(out / "inference-arrays.npz", ids=ids, score_samples=samples,
             score_at_mu=at_mu, score_of_mean_image=score_of_mean_image,
             reconstruction_mean_image=average_reconstruction[selected].numpy(),
             originals=x[selected].numpy(),
             reconstruction_samples=np.stack(sample_images),
             reconstruction_at_mu=np.concatenate(mean_images),
             mu=np.concatenate(means), logvar=np.concatenate(logvars),
             largest_rank_change_local_ids=largest,
             largest_rank_change_originals=x[largest].numpy())
    return {"draws": draws, "images": len(ids), "score_kind": "per-image L2",
            "score_draw1": array_stats(first), "score_mc_mean": array_stats(mc_mean),
            "score_at_mu": array_stats(at_mu),
            "score_of_mean_image": array_stats(score_of_mean_image),
            "mean_jensen_gap": float((mc_mean-score_of_mean_image).mean()),
            "mean_score_sd_across_draws": float(samples.std(0, ddof=1).mean()),
            "draw1_draw2_mean_absolute_score_change": float(np.abs(first-second).mean()),
            "draw1_draw2_mean_absolute_rank_change": float(np.abs(p1-p2).mean()),
            "draw1_draw2_max_rank_change": int(np.abs(p1-p2).max()),
            "top20_overlap": int(len(set(top1) & set(top2))),
            "top20_draw1_ids": ids[top1].tolist(),
            "top20_draw2_ids": ids[top2].tolist(), "largest_rank_changes": examples}

def run_experiment(output_dir, reduction="sum", epochs=12, n_train=1536,
                   n_valid=256, n_test=256, batch_size=64, threads=4):
    if reduction not in ("sum", "mean"):
        raise ValueError("reduction must be sum or mean")
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_train = np.load(DATA / "trainingset.npy", mmap_mode="r")
    raw_test = np.load(DATA / "testingset.npy", mmap_mode="r")
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(len(raw_train))
    train_ids, valid_ids = ids[:n_train], ids[n_train:n_train+n_valid]
    test_ids = np.random.default_rng(SEED + 1).permutation(len(raw_test))[:n_test]
    x_train, x_valid = images(raw_train, train_ids), images(raw_train, valid_ids)
    np.savez(out / "selected-indices.npz", train=train_ids, valid=valid_ids, test=test_ids)
    model = OfficialVAE()
    config = {"seed": SEED, "kl_reduction": reduction, "epochs": epochs,
              "n_train": n_train, "n_valid": n_valid, "n_test": n_test,
              "batch_size": batch_size, "learning_rate": .001, "threads": threads,
              "latent_shape": [48, 8, 8], "dataset": DATA.relative_to(ROOT).as_posix(),
              "source_notebook": "sources/notebooks/root-ml2022-hw8-official.ipynb",
              "parameters": sum(p.numel() for p in model.parameters()),
              "checkpoint_selection": "minimum mean training objective; also retain last",
              "mc_draws": 8}
    start_time = time.time()
    mechanics = reduction_demo(model, x_train[:16])
    history = [{"epoch": 0, "validation": validation(model, x_valid)}]
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    noise = torch.Generator().manual_seed(SEED + 20)
    shuffle = torch.Generator().manual_seed(SEED + 21)
    best_loss, best_epoch, best_state = float("inf"), None, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=shuffle)
        aggregate = np.zeros(3)
        for start in range(0, len(order), batch_size):
            batch = x_train[order[start:start+batch_size]]
            recon, mu, logvar = model(batch, generator=noise)
            loss, mse, k = terms(recon, batch, mu, logvar, reduction)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            aggregate += np.array([float(loss.detach()), float(mse.detach()),
                                   float(k.mean().detach())]) * len(batch)
        aggregate /= len(x_train)
        if aggregate[0] < best_loss:
            best_loss, best_epoch = float(aggregate[0]), epoch
            best_state = copy.deepcopy(model.state_dict())
        row = {"epoch": epoch, "train_objective": float(aggregate[0]),
               "train_mse": float(aggregate[1]), "train_kl_per_latent": float(aggregate[2]),
               "validation": validation(model, x_valid)}
        history.append(row)
        print(json.dumps({"reduction": reduction, **row}), flush=True)
    torch.save(model.state_dict(), out / "last-state.pt")
    torch.save(best_state, out / "best-training-state.pt")
    inference = repeated_inference(model, raw_test, test_ids, out, draws=8)
    best_model = OfficialVAE()
    best_model.load_state_dict(best_state)
    best_validation = validation(best_model, x_valid)
    result = {"config": config, "mechanics": mechanics, "history": history,
              "best_training_epoch": best_epoch, "last_epoch": epochs,
              "best_checkpoint_validation": best_validation,
              "inference_checkpoint": "last-state.pt", "inference": inference,
              "seconds": time.time() - start_time}
    (out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps({"finished": reduction, "seconds": result["seconds"],
                      "best_epoch": best_epoch, "last_validation": history[-1]["validation"],
                      "inference": inference}), flush=True)
    return result

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--reduction", choices=["sum", "mean"], default="sum")
    args = parser.parse_args()
    run_experiment(args.output, args.reduction)
