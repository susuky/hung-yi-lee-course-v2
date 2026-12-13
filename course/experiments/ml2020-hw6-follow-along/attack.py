"""ML2020 HW6: attacks in RGB pixel coordinates (0..1), ImageNet V1 weights."""
from __future__ import annotations
import argparse
import csv
import json
import tarfile
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models

MEAN = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
STD = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
MODEL_NAMES = ("vgg16", "vgg19", "resnet50", "resnet101", "densenet121", "densenet169")

class PixelModel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.eval()
        self.base.requires_grad_(False)
        self.register_buffer("mean", MEAN.clone())
        self.register_buffer("std", STD.clone())
    def forward(self, pixels):
        return self.base((pixels - self.mean) / self.std)

def load_model(name, device="cpu"):
    weights = models.get_model_weights(name).IMAGENET1K_V1
    return PixelModel(models.get_model(name, weights=weights, progress=False)).to(device).eval()

def load_data(image_dir, labels_path=None, limit=None):
    image_dir = Path(image_dir)
    labels_path = Path(labels_path) if labels_path else image_dir.parent / "labels.csv"
    with labels_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda row: int(row["ImgId"]))
    if limit is not None:
        rows = rows[:limit]
    names = [f'{int(row["ImgId"]):03d}.png' for row in rows]
    raw = np.stack([np.array(Image.open(image_dir / name).convert("RGB")) for name in names])
    if raw.shape[1:] != (224, 224, 3):
        raise ValueError(f"HW6 expects 224x224 RGB images, got {raw.shape}.")
    pixels = torch.from_numpy(raw.copy()).permute(0, 3, 1, 2).float() / 255
    labels = torch.tensor([int(row["TrueLabel"]) for row in rows], dtype=torch.long)
    return pixels, labels, names, raw

def categories(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {int(row["CategoryId"]): row["CategoryName"].split(",")[0] for row in rows}

def gradient(model, pixels, labels, loss_name="ce"):
    image = pixels.detach().clone().requires_grad_(True)
    logits = model(image)
    loss = F.cross_entropy(logits, labels) if loss_name == "ce" else F.nll_loss(logits, labels)
    return torch.autograd.grad(loss, image)[0].detach(), logits.detach()

def fgsm(model, pixels, labels, epsilon_pixels=8):
    grad, _ = gradient(model, pixels, labels)
    return (pixels + epsilon_pixels / 255 * grad.sign()).clamp(0, 1).detach()

def ifgsm(model, pixels, labels, epsilon_pixels=8, alpha_pixels=2, steps=4):
    original = pixels.detach()
    current = original.clone()
    lower = (original - epsilon_pixels / 255).clamp(0, 1)
    upper = (original + epsilon_pixels / 255).clamp(0, 1)
    for _ in range(steps):
        grad, _ = gradient(model, current, labels)
        current = current + alpha_pixels / 255 * grad.sign()
        current = torch.minimum(torch.maximum(current, lower), upper).detach()
    return current

def legacy_normalized_fgsm(model, pixels, labels, epsilon_z):
    # Faithful numerical comparison with the original notebook:
    # NLLLoss receives logits, the step uses normalized coordinates, no clamp.
    z = ((pixels - model.mean) / model.std).detach().requires_grad_(True)
    logits = model.base(z)
    grad = torch.autograd.grad(F.nll_loss(logits, labels), z)[0]
    attacked = (z + epsilon_z * grad.sign()).detach() * model.std + model.mean
    clean_correct = logits.argmax(1).eq(labels).view(-1, 1, 1, 1)
    return torch.where(clean_correct, attacked, pixels), logits.detach()

def png_array(pixels):
    return pixels.detach().cpu().clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()

def pixels_from_array(arrays):
    return torch.from_numpy(arrays.copy()).permute(0, 3, 1, 2).float() / 255

def write_pngs(pixels, names, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    arrays = png_array(pixels)
    for array, name in zip(arrays, names):
        Image.fromarray(array).save(output / name)
    # The next model evaluation uses the actual saved PNG files.
    return np.stack([np.array(Image.open(output / name).convert("RGB")) for name in names])

def predict(model, pixels, batch_size=8):
    result = []
    device = model.mean.device
    with torch.no_grad():
        for i in range(0, len(pixels), batch_size):
            result.append(model(pixels[i:i+batch_size].to(device)).cpu())
    return torch.cat(result)

def score(logits, labels, clean_logits):
    prediction = logits.argmax(1)
    clean_correct = clean_logits.argmax(1).eq(labels)
    correct = prediction.eq(labels)
    newly_wrong = clean_correct & ~correct
    return {
        "count": len(labels), "correct": int(correct.sum()),
        "error_count": int((~correct).sum()), "accuracy": float(correct.float().mean()),
        "error_rate_all": float((~correct).float().mean()),
        "clean_correct_count": int(clean_correct.sum()), "newly_wrong_count": int(newly_wrong.sum()),
        "conditional_attack_success": (float(newly_wrong.sum() / clean_correct.sum()) if clean_correct.any() else None),
        "predictions": prediction.tolist(),
    }

def distances(original_raw, adversarial_raw):
    delta = np.abs(adversarial_raw.astype(np.int16) - original_raw.astype(np.int16))
    per_image = delta.reshape(len(delta), -1).max(1)
    return {"average_linf": float(per_image.mean()), "largest_linf": int(per_image.max()),
            "mean_absolute_pixel_change": float(delta.mean()), "per_image_linf": per_image.tolist()}

def smooth(arrays, method="median", size=3, radius=1):
    filt = ImageFilter.MedianFilter(size) if method == "median" else ImageFilter.GaussianBlur(radius)
    return np.stack([np.array(Image.fromarray(a).filter(filt)) for a in arrays])

def archive_images(folder, names, archive_path):
    with tarfile.open(archive_path, "w:gz") as tar:
        for name in names:
            tar.add(Path(folder) / name, arcname=name)
    with tarfile.open(archive_path) as tar:
        members = tar.getnames()
    return {"members": len(members), "names_match": members == names,
            "root_only": all("/" not in n and "\\" not in n for n in members),
            "bytes": Path(archive_path).stat().st_size}

def tiny_math():
    # A common, input-dependent offset leaves softmax unchanged but alters -logit_y.
    x = torch.tensor([[.5, .25]], dtype=torch.float64, requires_grad=True)
    logits = torch.cat((x[:, :1], x[:, 1:], -x.sum(1, keepdim=True)), 1)
    shifted = logits + 10 * x[:, 1:]
    y = torch.tensor([0])
    losses = {"cross_entropy": F.cross_entropy(logits, y),
              "nll_of_log_softmax": F.nll_loss(logits.log_softmax(1), y),
              "nll_of_logits": F.nll_loss(logits, y),
              "cross_entropy_shifted": F.cross_entropy(shifted, y),
              "nll_of_logits_shifted": F.nll_loss(shifted, y)}
    values = {}
    for name, loss in losses.items():
        values[name] = {"value": float(loss.detach()),
                        "gradient": torch.autograd.grad(loss, x, retain_graph=True)[0].tolist()[0]}
    return {"logits": logits.detach().tolist()[0], "losses": values,
            "normalized_epsilon_0_1_in_raw_pixels": (STD.flatten()*.1*255).tolist(),
            "normalized_epsilon_0_01_in_raw_pixels": (STD.flatten()*.01*255).tolist(),
            "mean_linf_example": (1 + 10 + 100) / 3}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input_images", type=Path)
    p.add_argument("output_images", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--model", choices=MODEL_NAMES, default="vgg16")
    p.add_argument("--method", choices=("fgsm", "ifgsm"), default="fgsm")
    p.add_argument("--epsilon", type=int, default=8, help="L-infinity budget in uint8 pixel units")
    p.add_argument("--alpha", type=float, default=2)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, help="Use a subset for an exploratory experiment")
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    pixels, labels, names, original_raw = load_data(args.input_images, args.labels, args.limit)
    model = load_model(args.model, args.device)
    for index in range(0, len(pixels), args.batch_size):
        x = pixels[index:index+args.batch_size].to(args.device)
        y = labels[index:index+args.batch_size].to(args.device)
        if args.method == "fgsm":
            attacked = fgsm(model, x, y, args.epsilon)
        else:
            attacked = ifgsm(model, x, y, args.epsilon, args.alpha, args.steps)
        write_pngs(attacked, names[index:index+args.batch_size], args.output_images)
    result = {"images": len(names), "model": args.model, "weights": "IMAGENET1K_V1",
              "method": args.method, "epsilon_pixels": args.epsilon,
              "alpha_pixels": args.alpha, "steps": args.steps,
              "seconds": time.perf_counter()-start}
    if args.archive:
        result["archive"] = archive_images(args.output_images, names, args.archive)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
