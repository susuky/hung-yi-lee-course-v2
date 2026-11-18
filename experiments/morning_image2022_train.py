"""Train the ML2022 HW3 CNN on a Food-11 directory and export its predictions."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.morning_image2022_examples import load_official_class, seed_all
from torch.utils.data import DataLoader


from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

class FoodImages(Dataset):
    def __init__(self, paths, transform, is_test=False):
        self.paths = [Path(p) for p in paths]
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as source:
            image = self.transform(source.convert("RGB"))
        label = -1 if self.is_test else int(path.stem.split("_", 1)[0])
        if not self.is_test:
            assert 0 <= label < 11
        return image, label, path.stem

from torchvision import transforms as T

train_tfm = T.Compose([
    T.RandomResizedCrop(128, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
    T.RandomHorizontalFlip(0.5),
    T.ColorJitter(brightness=0.15, contrast=0.15,
                  saturation=0.15, hue=0.025),
    T.ToTensor(),
])
valid_tfm = T.Compose([T.Resize((128, 128)), T.ToTensor()])

import torch
from torch.nn import functional as F

def train_epoch(model, loader, optimizer, device="cpu"):
    model.train()
    loss_sum, correct, count = 0.0, 0, 0
    for images, labels, *_ in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        n = labels.numel()
        loss_sum += loss.item() * n
        correct += (logits.argmax(1) == labels).sum().item()
        count += n
    return loss_sum / count, correct / count

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum, correct, count = 0.0, 0, 0
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.numel()
    return loss_sum / count, correct / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="sources/data/ml2022-hw03-mini")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="experiments/output/morning-image2022-train")
    args = parser.parse_args()
    data_dir, out = Path(args.data_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    seed_all(6666)

    paths = {split: sorted((data_dir / split).glob("*.jpg"))
             for split in ["training", "validation", "test"]}
    loaders = {
        "training": DataLoader(
            FoodImages(paths["training"], train_tfm),
            batch_size=args.batch_size, shuffle=True, num_workers=0),
        "validation": DataLoader(
            FoodImages(paths["validation"], valid_tfm),
            batch_size=args.batch_size, shuffle=False, num_workers=0),
        "test": DataLoader(
            FoodImages(paths["test"], valid_tfm, is_test=True),
            batch_size=args.batch_size, shuffle=False, num_workers=0),
    }
    Classifier = load_official_class(12, "Classifier")
    model = Classifier().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
    best_key, history = None, []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, loaders["training"], optimizer, args.device)
        valid_loss, valid_acc = evaluate(model, loaders["validation"], args.device)
        row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
               "validation_loss": valid_loss, "validation_accuracy": valid_acc}
        history.append(row)
        print(json.dumps(row), flush=True)
        key = (valid_acc, -valid_loss)
        if best_key is None or key > best_key:
            best_key = key
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "config": vars(args)}, out / "best.pt")

    checkpoint = torch.load(out / "best.pt", map_location=args.device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows = []
    with torch.no_grad():
        for images, _, image_ids in loaders["test"]:
            categories = model(images.to(args.device)).argmax(dim=1).tolist()
            rows.extend({"Id": image_id, "Category": category}
                        for image_id, category in zip(image_ids, categories))
    with (out / "submission.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Id", "Category"])
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "config": vars(args), "counts": {s: len(p) for s, p in paths.items()},
        "history": history, "best_epoch": checkpoint["epoch"],
        "test_rows": rows, "csv": (out / "submission.csv").as_posix(),
    }
    (out / "run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n",
                                 encoding="utf-8")
    print(json.dumps({"best_epoch": checkpoint["epoch"], "csv_rows": len(rows),
                      "output": out.as_posix()}), flush=True)


if __name__ == "__main__":
    main()
