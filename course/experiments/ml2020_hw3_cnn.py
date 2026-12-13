"""ML2020 HW3: follow Food-11 from images to a reloadable CNN and CSV.
The comparison suite uses only the supplied training/validation splits.
"""
from pathlib import Path
import argparse, csv, json, random, time, urllib.request, zipfile
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

CLASSES = ["Bread", "Dairy product", "Dessert", "Egg", "Fried food", "Meat",
           "Noodles/Pasta", "Rice", "Seafood", "Soup", "Vegetable/Fruit"]
DATA_URL = "https://drive.usercontent.google.com/download?id=1Zp5tXlrNfG1ei9PwoK302-svHgmV4Zk-&export=download&confirm=t"

def seed_everything(seed=2020):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def download_food11(out="data"):
    out = Path(out)
    archive = out / "food-11.zip"
    root = out / "food-11"
    out.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        req = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as response, archive.open("wb") as target:
            while True:
                block = response.read(4 * 1024 * 1024)
                if not block:
                    break
                target.write(block)
    if not (root / "training").exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)
    print(root.resolve())
    return root

def select_files(folder, per_class=0, seed=2020):
    files = sorted(Path(folder).glob("*.jpg"))
    if per_class == 0:
        return files
    rng = random.Random(seed)
    selected = []
    for category in range(11):
        group = [p for p in files if int(p.stem.split("_")[0]) == category]
        selected.extend(rng.sample(group, min(per_class, len(group))))
    return sorted(selected)

def image_tensor(image, size=32, mode="scale", augment=False):
    image = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    if augment:
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        image = image.rotate(random.uniform(-15, 15), resample=Image.Resampling.NEAREST)
    array = np.array(image, dtype=np.float32, copy=True)
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return tensor / 255.0 if mode == "scale" else tensor

class FoodDataset(Dataset):
    def __init__(self, files, size=32, mode="scale", augment=False, labeled=True):
        self.files = list(files)
        self.size, self.mode, self.augment, self.labeled = size, mode, augment, labeled
    def __len__(self):
        return len(self.files)
    def __getitem__(self, index):
        path = self.files[index]
        with Image.open(path) as image:
            x = image_tensor(image, self.size, self.mode, self.augment)
        value = int(path.stem.split("_")[0]) if self.labeled else int(path.stem)
        return x, value

class OriginalClassifier(nn.Module):
    """Architecture in the official 2020 linked notebook, with 128x128 input."""
    def __init__(self):
        super().__init__()
        layers = []
        previous = 3
        for channels in [64, 128, 256, 512, 512]:
            layers.extend([nn.Conv2d(previous, channels, 3, 1, 1),
                           nn.BatchNorm2d(channels), nn.ReLU(), nn.MaxPool2d(2, 2)])
            previous = channels
        self.cnn = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Linear(512 * 4 * 4, 1024), nn.ReLU(),
                                nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 11))
    def forward(self, x):
        return self.fc(self.cnn(x).flatten(1))

class PracticeCNN(nn.Module):
    """Four versus two convolution layers, with almost equal parameter counts."""
    def __init__(self, depth=4):
        super().__init__()
        channels = [16, 32, 64, 64] if depth == 4 else [16, 32]
        hidden = 37 if depth == 4 else 32
        layers, previous = [], 3
        for current in channels:
            layers.extend([nn.Conv2d(previous, current, 3, padding=1),
                           nn.BatchNorm2d(current), nn.ReLU(), nn.MaxPool2d(2)])
            previous = current
        side = 32 // (2 ** depth)
        self.cnn = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(previous * side * side, hidden),
                                nn.ReLU(), nn.Linear(hidden, 11))
    def forward(self, x):
        return self.fc(self.cnn(x))

class PracticeDNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 23),
                                    nn.ReLU(), nn.Linear(23, 11))
    def forward(self, x):
        return self.layers(x)

def make_model(name):
    return {"original": OriginalClassifier, "cnn4": lambda: PracticeCNN(4),
            "cnn2": lambda: PracticeCNN(2), "dnn": PracticeDNN}[name]()

def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def run_epoch(model, loader, device="cpu", optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    truth, predicted = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            batch_n = y.numel()
            total_loss += loss.item() * batch_n
            p = logits.argmax(1)
            correct += (p == y).sum().item()
            count += batch_n
            truth.extend(y.detach().cpu().tolist())
            predicted.extend(p.detach().cpu().tolist())
    return {"loss": total_loss / count, "accuracy": correct / count,
            "count": count, "truth": truth, "predicted": predicted}

def fit(train_files, val_files, out, name="cnn4", mode="scale", augment=False,
        epochs=12, batch_size=32, seed=2020, device="cpu"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    size = 128 if name == "original" else 32
    train = FoodDataset(train_files, size, mode, augment)
    val = FoodDataset(val_files, size, mode, False)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                              num_workers=0, generator=generator)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=0)
    model = make_model(name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    config = {"name": name, "size": size, "mode": mode, "augment": augment,
              "epochs": epochs, "batch_size": batch_size, "seed": seed, "lr": 0.001,
              "color_order": "RGB", "parameters": parameter_count(model)}
    history, best_accuracy = [], -1.0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, device, optimizer)
        va = run_epoch(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": tr["loss"], "train_accuracy": tr["accuracy"],
               "validation_loss": va["loss"], "validation_accuracy": va["accuracy"]}
        history.append(row)
        if va["accuracy"] > best_accuracy:
            best_accuracy = va["accuracy"]
            torch.save({"state_dict": model.state_dict(), "config": config,
                        "selected_epoch": epoch}, out / "model.pt")
        print(name, mode, "aug" if augment else "plain", json.dumps(row), flush=True)
    checkpoint = torch.load(out / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    final_val = run_epoch(model, val_loader, device)
    result = {"config": config, "history": history, "selected_epoch": checkpoint["selected_epoch"],
              "validation": final_val, "seconds": round(time.perf_counter() - started, 3),
              "train_files": [p.name for p in train_files], "validation_files": [p.name for p in val_files]}
    save_json(out / "results.json", result)
    return model, result

def load_model(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = make_model(config["name"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config

def predict_csv(data_dir, checkpoint_path, prediction_file, device="cpu", batch_size=32):
    model, config = load_model(checkpoint_path, device)
    files = sorted((Path(data_dir) / "testing").glob("*.jpg"), key=lambda p: int(p.stem))
    if not files:
        raise ValueError("Put numeric-name images in the supplied data_dir/testing folder.")
    dataset = FoodDataset(files, config["size"], config["mode"], False, labeled=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    rows = []
    with torch.no_grad():
        for x, ids in loader:
            predictions = model(x.to(device)).argmax(1).cpu().tolist()
            rows.extend(zip(ids.tolist(), predictions))
    path = Path(prediction_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Category"])
        writer.writerows(rows)
    return rows

def confusion_matrix(truth, predicted):
    matrix = np.zeros((11, 11), dtype=np.int64)
    for actual, guess in zip(truth, predicted):
        matrix[actual, guess] += 1
    totals = matrix.sum(1, keepdims=True)
    normalized = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals != 0)
    return matrix, normalized

def prepare_csv_demo(val_files, out):
    out = Path(out)
    (out / "testing").mkdir(parents=True, exist_ok=True)
    ids = [0, 1, 2, 10, 11, 20, 101, 102, 200, 1000, 1001]
    # Use one known validation image per class solely to exercise the CSV interface.
    picked = [next(p for p in val_files if int(p.stem.split("_")[0]) == c) for c in range(11)]
    mapping = []
    for numeric_id, source in zip(ids, picked):
        target = out / "testing" / (str(numeric_id) + ".jpg")
        target.write_bytes(source.read_bytes())
        mapping.append({"Id": numeric_id, "source_split": "validation",
                        "source_file": source.name, "demo_file": target.name})
    save_json(out / "filename-map.json", mapping)
    return mapping

def suite(data_dir, out="experiments/results/ml2020-hw3-cnn", epochs=12,
          train_per_class=30, val_per_class=20, seed=2020, device="cpu"):
    out = Path(out)
    training = select_files(Path(data_dir) / "training", train_per_class, seed)
    validation = select_files(Path(data_dir) / "validation", val_per_class, seed + 1)
    specs = [("cnn4", "cnn4", "scale", False), ("cnn2", "cnn2", "scale", False),
             ("dnn", "dnn", "scale", False), ("raw", "cnn4", "raw", False),
             ("augment", "cnn4", "scale", True)]
    results = {}
    for key, name, mode, augment in specs:
        _, result = fit(training, validation, out / key, name, mode, augment,
                        epochs=epochs, seed=seed, device=device)
        results[key] = result
    mapping = prepare_csv_demo(validation, out / "csv-demo")
    rows = predict_csv(out / "csv-demo", out / "cnn4/model.pt", out / "predict-demo.csv", device)
    results["csv_demo"] = {"mapping": mapping, "rows": [list(r) for r in rows]}
    results["data"] = {"training_count": len(training), "validation_count": len(validation),
                       "original_training_count": len(list((Path(data_dir) / "training").glob("*.jpg"))),
                       "original_validation_count": len(list((Path(data_dir) / "validation").glob("*.jpg"))),
                       "source_url": DATA_URL}
    save_json(out / "suite.json", results)
    return results

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    download = sub.add_parser("download")
    download.add_argument("--out", default="data")
    demo = sub.add_parser("demo")
    demo.add_argument("--data-dir", type=Path, required=True)
    demo.add_argument("--out", type=Path, default=Path("experiments/results/ml2020-hw3-cnn"))
    demo.add_argument("--epochs", type=int, default=12)
    demo.add_argument("--train-per-class", type=int, default=30)
    demo.add_argument("--val-per-class", type=int, default=20)
    demo.add_argument("--seed", type=int, default=2020)
    train = sub.add_parser("train")
    train.add_argument("data_dir", type=Path)
    train.add_argument("--out", type=Path, default=Path("hw3-model"))
    train.add_argument("--model", choices=["original", "cnn4", "cnn2", "dnn"], default="original")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--limit-per-class", type=int, default=0)
    train.add_argument("--combine-train-validation", action="store_true")
    predict = sub.add_parser("test")
    predict.add_argument("data_dir", type=Path)
    predict.add_argument("prediction_file", type=Path)
    predict.add_argument("--checkpoint", type=Path, default=Path("hw3-model/model.pt"))
    for command in [demo, train, predict]:
        command.add_argument("--device", default="cpu")
        command.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.action == "download":
        download_food11(args.out)
        return
    torch.set_num_threads(args.threads)
    if args.action == "demo":
        result = suite(args.data_dir, args.out, args.epochs, args.train_per_class,
                       args.val_per_class, seed=args.seed, device=args.device)
        print({k: v.get("validation", {}).get("accuracy") for k, v in result.items() if "config" in v})
    elif args.action == "train":
        train_files = select_files(args.data_dir / "training", args.limit_per_class)
        val_files = select_files(args.data_dir / "validation", args.limit_per_class, 2021)
        if args.combine_train_validation:
            # After model settings are chosen, use all allowed labeled data for a fixed number of epochs.
            seed_everything()
            size = 128 if args.model == "original" else 32
            files = train_files + val_files
            loader = DataLoader(FoodDataset(files, size, augment=True), args.batch_size,
                                shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(2020))
            model = make_model(args.model).to(args.device)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            for epoch in range(args.epochs):
                print(epoch + 1, run_epoch(model, loader, args.device, optimizer)["loss"], flush=True)
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "config": {"name": args.model,
                        "size": size, "mode": "scale", "color_order": "RGB"}}, args.out / "model.pt")
        else:
            fit(train_files, val_files, args.out, args.model, augment=True,
                epochs=args.epochs, batch_size=args.batch_size, device=args.device)
    else:
        rows = predict_csv(args.data_dir, args.checkpoint, args.prediction_file, args.device)
        print(f"Saved {len(rows)} predictions to {args.prediction_file}")

if __name__ == "__main__":
    main()
