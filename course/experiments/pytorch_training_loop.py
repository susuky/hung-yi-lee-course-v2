"""PyTorch 講義：用二維資料走完訓練、驗證、測試與存取。
執行：python experiments/pytorch_training_loop.py
需要：PyTorch。資料由固定亂數產生，預設使用 CPU。
"""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def make_model():
    return nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            n = y.size(0)
            loss_sum += loss.item() * n
            correct += (logits.argmax(dim=1) == y).sum().item()
            count += n
    return {"loss": loss_sum / count, "accuracy": correct / count, "count": count}


def check_tensor_examples():
    x = torch.arange(24.0).reshape(2, 3, 4)
    assert tuple(x.transpose(1, 2).shape) == (2, 4, 3)
    assert tuple(x.unsqueeze(1).shape) == (2, 1, 3, 4)
    assert tuple(x.squeeze(0).shape) == (2, 3, 4)
    assert tuple(x.flatten(start_dim=1).shape) == (2, 12)
    assert tuple(nn.Linear(4, 2)(x).shape) == (2, 3, 2)
    assert tuple(torch.cat([x, x], dim=1).shape) == (2, 6, 4)
    a = torch.tensor([[1.0, 0.0], [-1.0, 1.0]], requires_grad=True)
    a.square().sum().backward()
    torch.testing.assert_close(a.grad, torch.tensor([[2.0, 0.0], [-2.0, 2.0]]))
    return {"input": list(x.shape), "gradient": a.grad.tolist()}


def run(epochs, device, output):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    tensor_checks = check_tensor_examples()

    # 另用獨立 generator，讓資料與切分不受模型初始化的亂數影響。
    generator = torch.Generator().manual_seed(314)
    x = torch.randn(240, 2, generator=generator)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).long()
    order = torch.randperm(len(x), generator=generator)
    splits = {
        "train": order[:160],
        "validation": order[160:200],
        "test": order[200:],
    }
    datasets = {name: TensorDataset(x[idx], y[idx]) for name, idx in splits.items()}
    train_loader = DataLoader(
        datasets["train"], batch_size=32, shuffle=True,
        generator=torch.Generator().manual_seed(2718), num_workers=0,
    )
    validation_loader = DataLoader(datasets["validation"], batch_size=32, shuffle=False)
    test_loader = DataLoader(datasets["test"], batch_size=32, shuffle=False)

    model = make_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.15)
    initial = evaluate(model, validation_loader, criterion, device)
    best_loss = float("inf")
    best_state, best_epoch = None, None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum, train_count = 0.0, 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            n = y_batch.size(0)
            train_loss_sum += loss.item() * n
            train_count += n
        validation = evaluate(model, validation_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss_sum / train_count,
            "validation": validation,
        })
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test = evaluate(model, test_loader, criterion, device)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output)

    loaded = make_model().to(device)
    loaded.load_state_dict(torch.load(output, map_location=device, weights_only=True))
    loaded.eval()
    model.eval()
    with torch.no_grad():
        probe = x[splits["test"][:5]].to(device)
        torch.testing.assert_close(model(probe), loaded(probe))

    report = {
        "torch_version": torch.__version__,
        "device": str(device),
        "seed": 42,
        "data_seed": 314,
        "epochs": epochs,
        "parameters": sum(p.numel() for p in model.parameters()),
        "split_sizes": {name: len(idx) for name, idx in splits.items()},
        "initial_validation": initial,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "test": test,
        "checkpoint": str(output),
        "reload_predictions_match": True,
        "tensor_examples": tensor_checks,
        "history": history,
    }
    report_path = output.with_suffix(".json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    short = {k: v for k, v in report.items() if k != "history"}
    print(json.dumps(short, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=Path("experiments/output/pytorch-demo.pt"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs 需至少1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("這個環境沒有可用的 CUDA；可選 --device cpu")
    run(args.epochs, torch.device(args.device), args.output)
