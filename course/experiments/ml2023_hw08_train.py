"""2023 HW8: paired reconstruction experiments on the TA's actual 64x64 faces.
The FC architecture follows the original video at 20:54. Training subsets,
validation selection, denoising noise, and diagnostic panels are this lesson's
settings. No Kaggle test labels are available in these two arrays.
"""
from pathlib import Path
import argparse
import copy
import csv
import json
import time
import numpy as np
import torch
from torch import nn

DEFAULT = dict(seed=48763, train_n=4096, valid_n=512, calibration_n=512,
               audit_n=512, epochs=24, batch_size=128, learning_rate=1e-3,
               latent_dim=3, denoise_sigma=0.15, audit_sigma=0.20, threads=4)

class FCAutoencoder(nn.Module):
    def __init__(self, latent_dim=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(64*64*3, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 12), nn.ReLU(),
            nn.Linear(12, latent_dim))
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 12), nn.ReLU(),
            nn.Linear(12, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 64*64*3), nn.Tanh())

    def forward(self, x):
        return self.decoder(self.encoder(x))

def tensor_images(array, indices):
    """Original HWC uint8 -> CHW float32 in [-1,1]; flatten only after permuting."""
    a = np.array(array[indices], dtype=np.float32, copy=True)
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().flatten(1).div_(127.5).sub_(1)

def image_array(flat):
    return flat.detach().cpu().numpy().reshape(-1, 3, 64, 64).transpose(0, 2, 3, 1)

def scores(model, x, batch=256):
    values = []
    model.eval()
    with torch.inference_mode():
        for part in x.split(batch):
            values.append((model(part)-part).square().mean(1).numpy())
    return np.concatenate(values)

def fit_one(x, valid, initial, config, sigma, output):
    model = FCAutoencoder(config["latent_dim"])
    model.load_state_dict(initial)
    opt = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    order_rng = torch.Generator().manual_seed(config["seed"]+1)
    noise_rng = torch.Generator().manual_seed(config["seed"]+2)
    history = []
    best_loss = float("inf")
    best_state = None
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        model.train()
        order = torch.randperm(len(x), generator=order_rng)
        total, count = 0.0, 0
        for ids in order.split(config["batch_size"]):
            target = x[ids]
            supplied = target
            if sigma:
                supplied = (target + sigma*torch.randn(target.shape, generator=noise_rng)).clamp(-1, 1)
            prediction = model(supplied)
            loss = (prediction-target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach())*len(ids)
            count += len(ids)
        valid_scores = scores(model, valid)
        value = float(valid_scores.mean())
        row = dict(epoch=epoch+1, train_online_mse=total/count, valid_clean_mse=value)
        history.append(row)
        if value < best_loss:
            best_loss = value
            best_epoch = epoch+1
            best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
        if (epoch+1) % 4 == 0 or epoch == 0:
            print(json.dumps(dict(stage="train", arm=output.name, **row)), flush=True)
    torch.save(model.state_dict(), output/"last.pt")
    model.load_state_dict(best_state)
    model.eval()
    torch.save(best_state, output/"best.pt")
    return model, dict(history=history, best_epoch=best_epoch,
                       best_valid_clean_mse=best_loss, noise_sigma=sigma,
                       steps=config["epochs"]*((len(x)+config["batch_size"]-1)//config["batch_size"]),
                       elapsed_seconds=time.perf_counter()-started)

def score_test(model, test, batch=256):
    values = []
    for start in range(0, len(test), batch):
        values.append(scores(model, tensor_images(test, slice(start,start+batch)), batch))
    return np.concatenate(values)

def pick_quantiles(values):
    order = np.argsort(values, kind="stable")
    ranks = [0, 1, 2, len(order)//2-1, len(order)//2, len(order)//2+1,
             len(order)-3, len(order)-2, len(order)-1]
    return order[ranks]

def save_csv(path, mse):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ID", "score"])
        for i, value in enumerate(mse):
            w.writerow([i, float(np.sqrt(float(value)*12288))])

def run(data_dir, output, config=None):
    config = {**DEFAULT, **(config or {})}
    data_dir, output = Path(data_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    train = np.load(data_dir/"trainingset.npy", mmap_mode="r")
    test = np.load(data_dir/"testingset.npy", mmap_mode="r")
    order = np.random.default_rng(config["seed"]).permutation(len(train))
    splits, cursor = {}, 0
    for role, key in [("train","train_n"),("valid","valid_n"),
                      ("calibration","calibration_n"),("audit","audit_n")]:
        splits[role] = order[cursor:cursor+config[key]]
        cursor += config[key]
    np.savez(output/"split-indices.npz", **splits)
    xs = {k:tensor_images(train, ids) for k,ids in splits.items()}
    initial_model = FCAutoencoder(config["latent_dim"])
    initial = copy.deepcopy(initial_model.state_dict())
    params = sum(p.numel() for p in initial_model.parameters())
    audit_rng = torch.Generator().manual_seed(config["seed"]+3)
    noisy_audit = (xs["audit"] + config["audit_sigma"]*
                   torch.randn(xs["audit"].shape, generator=audit_rng)).clamp(-1,1)
    result = dict(config=config, data=dict(train_shape=list(train.shape), test_shape=list(test.shape),
                   dtype=str(train.dtype), role_counts={k:len(v) for k,v in splits.items()},
                   first_indices={k:v[:8].tolist() for k,v in splits.items()},
                   test_label_status="not provided"), parameter_count=params,
                   input_features=12288, bottleneck=config["latent_dim"], arms={})
    arrays = dict(audit_original=image_array(xs["audit"][:12]),
                  audit_noisy=image_array(noisy_audit[:12]))
    for name, sigma in [("clean",0.0),("denoising",config["denoise_sigma"])]:
        folder = output/name
        folder.mkdir(exist_ok=True)
        model, metrics = fit_one(xs["train"], xs["valid"], initial, config, sigma, folder)
        clean_mse = scores(model, xs["audit"])
        cal_mse = scores(model, xs["calibration"])
        threshold = float(np.quantile(cal_mse, .95, method="higher"))
        with torch.inference_mode():
            restored = torch.cat([model(b) for b in noisy_audit.split(256)])
            clean_recon = model(xs["audit"][:12])
            z_train = torch.cat([model.encoder(b) for b in xs["train"].split(256)])
        restoration = (restored-xs["audit"]).square().mean(1).numpy()
        noisy_input_mse = (restored-noisy_audit).square().mean(1).numpy()
        test_mse = score_test(model, test)
        selected = pick_quantiles(test_mse)
        with torch.inference_mode():
            source = tensor_images(test, selected)
            rebuilt = model(source)
        arrays.update({name+"_audit_reconstruction":image_array(clean_recon),
                       name+"_audit_restored":image_array(restored[:12]),
                       name+"_test_original":image_array(source),
                       name+"_test_reconstruction":image_array(rebuilt),
                       name+"_test_ids":selected, name+"_test_mse":test_mse,
                       name+"_audit_mse":clean_mse, name+"_calibration_mse":cal_mse,
                       name+"_restoration_mse":restoration, name+"_noisy_input_mse":noisy_input_mse})
        save_csv(folder/"prediction.csv", test_mse)
        metrics.update(audit_clean_mse=float(clean_mse.mean()),
            noisy_restoration_mse=float(restoration.mean()),
            noisy_input_reconstruction_mse=float(noisy_input_mse.mean()),
            calibration_threshold_mse=threshold,
            calibration_exceed=int((cal_mse>threshold).sum()),
            audit_exceed=int((clean_mse>threshold).sum()),
            audit_n=len(clean_mse), selected_test_ids=selected.tolist(),
            selected_test_mse=test_mse[selected].tolist(),
            test_score_mse_quantiles=np.quantile(test_mse,[0,.25,.5,.75,1]).tolist(),
            test_exceed=int((test_mse>threshold).sum()),
            latent_train_mean=z_train.mean(0).tolist(),
            latent_train_std=z_train.std(0,correction=0).tolist())
        if name == "clean":
            with torch.inference_mode():
                base_z = model.encoder(xs["audit"][:3])
                sd = z_train.std(0,correction=0)
                edited = [base_z.clone() for _ in range(5)]
                edited[1][:,0] *= 2
                edited[2][:,1] *= 2
                edited[3][:,0] += 2*sd[0]
                edited[4][:,1] += 2*sd[1]
                decoded = [model.decoder(z) for z in edited]
                grid = []
                grid_z = []
                offsets = np.linspace(-2,2,5)
                for dy in offsets:
                    for dx in offsets:
                        z = base_z[:1].clone()
                        z[:,0] += float(dx)*sd[0]
                        z[:,1] += float(dy)*sd[1]
                        grid_z.append(z)
                        grid.append(model.decoder(z))
                blend = torch.linspace(0,1,7)[:,None]
                interpolation_z = (1-blend)*base_z[0]+blend*base_z[1]
                interpolation = model.decoder(interpolation_z)
            arrays["latent_edit_images"] = np.stack([image_array(v) for v in decoded])
            arrays["latent_edit_codes"] = torch.stack(edited).numpy()
            arrays["latent_grid_images"] = image_array(torch.cat(grid))
            arrays["latent_grid_codes"] = torch.cat(grid_z).numpy()
            arrays["latent_interpolation_images"] = image_array(interpolation)
            arrays["latent_interpolation_codes"] = interpolation_z.numpy()
            result["latent_report"] = dict(audit_rows=splits["audit"][:3].tolist(),
                labels=["original code","z[0] *= 2","z[1] *= 2",
                        "z[0] += 2 train SD","z[1] += 2 train SD"],
                original_codes=base_z.tolist(), train_sd=sd.tolist(),
                changed_codes=[z.tolist() for z in edited],
                image_change_mse_vs_unedited=[
                    (v-decoded[0]).square().mean(1).tolist() for v in decoded],
                grid_offsets=offsets.tolist(), fixed_other_coordinates=base_z[0,2:].tolist(),
                interpolation_t=blend[:,0].tolist())
        result["arms"][name] = metrics
        print(json.dumps(dict(stage="arm_complete", arm=name,
            best_epoch=metrics["best_epoch"], audit_mse=metrics["audit_clean_mse"],
            restoration_mse=metrics["noisy_restoration_mse"])), flush=True)
    mean_face = xs["train"].mean(0)
    mean_test = []
    for start in range(0,len(test),256):
        xx = tensor_images(test,slice(start,start+256))
        mean_test.append((xx-mean_face).square().mean(1).numpy())
    arrays["mean_face"] = image_array(mean_face[None])[0]
    arrays["mean_face_test_mse"] = np.concatenate(mean_test)
    mean_audit = (xs["audit"]-mean_face).square().mean(1)
    result["mean_face"] = dict(audit_clean_mse=float(mean_audit.mean()),
        test_mse_quantiles=np.quantile(arrays["mean_face_test_mse"],[0,.25,.5,.75,1]).tolist())
    result["audit_corruption_mse"] = float((noisy_audit-xs["audit"]).square().mean())
    top = {k:set(np.argsort(arrays[k+"_test_mse"])[-100:].tolist())
           for k in ["clean","denoising","mean_face"]}
    result["top100_overlap"] = {a+"__"+b:len(top[a]&top[b])
        for a,b in [("clean","denoising"),("clean","mean_face"),("denoising","mean_face")]}
    result["versions"] = dict(torch=torch.__version__,numpy=np.__version__,device="CPU float32")
    np.savez_compressed(output/"arrays.npz", **arrays)
    (output/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",
                                       encoding="utf-8")
    print(json.dumps(dict(stage="complete", path=str(output/"results.json"))),flush=True)
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="sources/data/ml2023-hw08")
    p.add_argument("--output", default="experiments/output/ml2023-hw08/default")
    p.add_argument("--denoise-sigma", type=float, default=DEFAULT["denoise_sigma"])
    p.add_argument("--epochs", type=int, default=DEFAULT["epochs"])
    args = p.parse_args()
    run(args.data,args.output,dict(denoise_sigma=args.denoise_sigma,epochs=args.epochs))
