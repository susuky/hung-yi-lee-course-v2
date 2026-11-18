"""Small VQ autoencoder on real sklearn digits, CPU only.
Run: .qa/torch-env/Scripts/python.exe experiments/morning-visualtokens2026.py
The architecture and numeric probes are teaching examples based on VQ-VAE Eq. 3.
"""
from pathlib import Path
import argparse
import copy
import json
import math
import platform
import time
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]

def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

class SmallVQ(nn.Module):
    def __init__(self, size=16, dim=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, dim, 4, stride=2, padding=1))
        self.book = nn.Embedding(size, dim)
        nn.init.uniform_(self.book.weight, -1 / size, 1 / size)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(dim, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1), nn.Sigmoid())

    def quantize(self, ze):
        # Preserve row-major spatial order while putting channels last.
        vectors = ze.permute(0, 2, 3, 1).contiguous()
        flat = vectors.reshape(-1, self.book.embedding_dim)
        distances = ((flat[:, None, :] - self.book.weight[None, :, :]) ** 2).sum(-1)
        ids = distances.argmin(-1).reshape(vectors.shape[:-1])
        zq = self.book(ids).permute(0, 3, 1, 2).contiguous()
        return zq, ids, distances

    def forward(self, x):
        ze = self.encoder(x)
        zq, ids, distances = self.quantize(ze)
        straight_through = ze + (zq - ze).detach()
        return self.decoder(straight_through), ze, zq, ids, distances

    def decode_ids(self, ids):
        return self.decoder(self.book(ids).permute(0, 3, 1, 2).contiguous())

def losses(x, output, beta):
    xhat, ze, zq, _, _ = output
    rec = F.mse_loss(xhat, x)
    book = F.mse_loss(zq, ze.detach())
    commit = beta * F.mse_loss(ze, zq.detach())
    return rec, book, commit

@torch.no_grad()
def evaluate(model, x, beta):
    model.eval()
    output = model(x)
    values = losses(x, output, beta)
    counts = torch.bincount(output[3].flatten(), minlength=model.book.num_embeddings)
    return {"reconstruction_mse": values[0].item(),
            "codebook_mse": values[1].item(), "weighted_commitment_mse": values[2].item(),
            "active_codes": int((counts > 0).sum())}

@torch.enable_grad()
def mechanics():
    z = torch.tensor([1.2, .7], dtype=torch.float64, requires_grad=True)
    e = torch.tensor([1., 1.], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([1.5, .5], dtype=torch.float64)
    q = z + (e - z).detach()
    terms = [((q-target)**2).sum(), ((e-z.detach())**2).sum(),
             .25*((z-e.detach())**2).sum()]
    rows = []
    for name, loss in zip(["reconstruction", "codebook", "weighted_commitment"], terms):
        grads = torch.autograd.grad(loss, (z, e), retain_graph=True, allow_unused=True)
        rows.append({"term":name, "loss":loss.item(),
                     "encoder_gradient":None if grads[0] is None else grads[0].tolist(),
                     "codebook_gradient":None if grads[1] is None else grads[1].tolist()})
    total_grad = torch.autograd.grad(sum(terms), (z, e))
    feat = nn.Linear(2, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        feat.weight.copy_(torch.tensor([[1., 2.]], dtype=torch.float64))
    feat.requires_grad_(False)
    generated = torch.tensor([[1., 1.]], dtype=torch.float64, requires_grad=True)
    desired = torch.tensor([[1.5, .5]], dtype=torch.float64)
    feature_loss = F.mse_loss(feat(generated), feat(desired))
    feature_loss.backward()
    rvq_books = [np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]]),
                 np.array([[0.,0.],[.25,-.25],[-.25,.25],[.25,.25]])]
    residual, acc, rvq_rows = np.array([1.2,.7]), np.zeros(2), []
    for table in rvq_books:
        dist = ((table-residual)**2).sum(1)
        index = int(dist.argmin())
        acc = acc + table[index]
        residual = residual - table[index]
        rvq_rows.append({"index":index, "squared_distances":dist.tolist(),
                         "sum":acc.tolist(), "residual":residual.tolist(),
                         "squared_error":float(residual@residual)})
    return {"hand_vq":{"reduction":"sum", "terms":rows, "total_loss":sum(terms).item(),
                      "total_encoder_gradient":total_grad[0].tolist(),
                      "total_codebook_gradient":total_grad[1].tolist()},
            "frozen_feature":{"weight":feat.weight.tolist(), "loss":feature_loss.item(),
                              "generated_input_gradient":generated.grad.tolist(),
                              "feature_weight_gradient":None if feat.weight.grad is None else feat.weight.grad.tolist()},
            "rvq":rvq_rows}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--output", default="experiments/output/morning-visualtokens2026")
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    seed, beta = 2026, .25
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    digits = load_digits()
    indices = np.arange(len(digits.images))
    train_ids, temp_ids = train_test_split(
        indices, test_size=.30, random_state=seed, stratify=digits.target)
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=.50, random_state=seed, stratify=digits.target[temp_ids])
    save_json(out/"split.json", {"train":train_ids.tolist(), "validation":val_ids.tolist(),
                                 "test":test_ids.tolist(), "seed":seed})
    images = torch.tensor(digits.images[:,None]/16., dtype=torch.float32)
    train_x, val_x = images[train_ids], images[val_ids]
    loader = DataLoader(TensorDataset(train_x), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = SmallVQ()
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    config = {"seed":seed, "epochs":args.epochs, "batch_size":64, "beta":beta,
              "learning_rate":.002, "codebook_size":16, "embedding_dim":8,
              "input_shape":[1,8,8], "latent_shape":[8,4,4], "index_shape":[4,4],
              "split_sizes":[len(train_ids),len(val_ids),len(test_ids)],
              "selection":"lowest validation reconstruction MSE",
              "loss_reduction":"mean separately over each tensor",
              "labels_used_for":"stratified splits and figure captions",
              "versions":{"python":platform.python_version(),"torch":torch.__version__,
                          "numpy":np.__version__,"sklearn":sklearn.__version__}}
    save_json(out/"config.json", config)
    history = [{"epoch":0, "train":evaluate(model, train_x, beta),
                "validation":evaluate(model, val_x, beta)}]
    best_mse = history[0]["validation"]["reconstruction_mse"]
    best_epoch, best_state = 0, copy.deepcopy(model.state_dict())
    started = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        model.train()
        for (batch,) in loader:
            optimizer.zero_grad()
            values = losses(batch, model(batch), beta)
            sum(values).backward()
            optimizer.step()
        row = {"epoch":epoch, "train":evaluate(model, train_x, beta),
               "validation":evaluate(model, val_x, beta)}
        history.append(row)
        current = row["validation"]["reconstruction_mse"]
        if current < best_mse:
            best_mse, best_epoch, best_state = current, epoch, copy.deepcopy(model.state_dict())
        if epoch in {1,10,20,40,60,args.epochs}:
            print(json.dumps(row), flush=True)
    elapsed = time.perf_counter()-started
    save_json(out/"history.json", history)
    # Select and save using validation before examining any test reconstruction.
    selection = {"epoch":best_epoch, "validation_reconstruction_mse":best_mse,
                 "training_seconds":elapsed, "criterion":config["selection"]}
    save_json(out/"selection.json", selection)
    model.load_state_dict(best_state)
    torch.save({"state_dict":best_state,"config":config}, out/"model.pt")
    model.eval()
    with torch.no_grad():
        test_x = images[test_ids]
        xhat, ze, zq, codes, distances = model(test_x)
        per_mse = ((xhat-test_x)**2).mean((1,2,3))
        counts = torch.bincount(codes.flatten(), minlength=16)
        p = counts.double()/counts.sum()
        active_p = p[p>0]
        entropy = float(-(active_p*active_p.log2()).sum())
        selected = [int(np.flatnonzero(digits.target[test_ids]==label)[0]) for label in range(10)]
        worst = torch.argsort(per_mse, descending=True)[:3].tolist()
        # Follow the first preselected image, at latent row 1, column 1.
        pos, row, col = selected[0], 1, 1
        flat_index = pos*16+row*4+col
        chosen = int(codes[pos,row,col])
        second = int(distances[flat_index].argsort()[1])
        altered_codes = codes[pos:pos+1].clone()
        altered_codes[0,row,col] = second
        changed = model.decode_ids(altered_codes)
        baseline = model.decode_ids(codes[pos:pos+1])
        delta = changed-baseline
        trace = {"test_offset":pos,"dataset_index":int(test_ids[pos]),
                 "label":int(digits.target[test_ids[pos]]),"input_pixels_0_to_16":digits.images[test_ids[pos]].tolist(),
                 "input_normalized":test_x[pos,0].tolist(),"index_grid":codes[pos].tolist(),
                 "position_zero_based":[row,col],"encoder_vector":ze[pos,:,row,col].tolist(),
                 "all_squared_distances":distances[flat_index].tolist(),
                 "chosen_index":chosen,"chosen_embedding":model.book.weight[chosen].tolist(),
                 "reconstruction":xhat[pos,0].tolist(),"reconstruction_mse":per_mse[pos].item(),
                 "intervention":{"replacement_index":second,"reconstruction":changed[0,0].tolist(),
                                 "reconstruction_mse":F.mse_loss(changed,test_x[pos:pos+1]).item(),
                                 "baseline_reconstruction_mse":F.mse_loss(baseline,test_x[pos:pos+1]).item(),
                                 "max_pixel_change":delta.abs().max().item(),
                                 "changed_pixels_above_1e_7":int((delta.abs()>1e-7).sum())}}
        per_image = [{"test_offset":i,"dataset_index":int(ix),"label":int(digits.target[ix]),
                      "reconstruction_mse":per_mse[i].item()} for i,ix in enumerate(test_ids)]
        result = {"config":config,"selection":selection,"initial":history[0],
                  "test_reconstruction_mse":per_mse.mean().item(),
                  "code_counts":counts.tolist(),"total_test_tokens":int(counts.sum()),
                  "active_codes":int((counts>0).sum()),"entropy_bits":entropy,"perplexity":2**entropy,
                  "first_each_class_offsets":selected,"worst_three_offsets":worst,
                  "codebook":model.book.weight.tolist(),
                  "payload":{"fixed_width_index_bits":16*4,"fixed_width_index_bytes":8,
                             "index_int64_tensor_bytes":16*8,"raw_uint8_pixels_bytes":64,
                             "raw_fixed_5bit_pixels_bytes":40,
                             "shared_codebook_float32_bytes":16*8*4,
                             "model_parameters":sum(q.numel() for q in model.parameters())},
                  "mechanics":mechanics()}
        np.savez(out/"test-arrays.npz", inputs=test_x.numpy(), reconstructions=xhat.numpy(),
                 indices=codes.numpy(), dataset_indices=test_ids, labels=digits.target[test_ids],
                 mse=per_mse.numpy())
    save_json(out/"image-trace.json", trace)
    save_json(out/"test-per-image.json", per_image)
    save_json(out/"results.json", result)
    print(json.dumps({"selection":selection,"test_mse":result["test_reconstruction_mse"],
                      "active_codes":result["active_codes"],"perplexity":result["perplexity"],
                      "probe_dataset_index":trace["dataset_index"]}), flush=True)

if __name__ == "__main__":
    main()
