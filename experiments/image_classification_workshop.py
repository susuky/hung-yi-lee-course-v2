"""ML2021 HW3 的小批次核對與可沿用的訓練工具。

在專案根目錄執行：
    python experiments/image_classification_workshop.py

只需要 PyTorch；使用自行產生的 RGB 張量與小型假資料。
原始 CNN 從保存的官方 notebook 第 9 號 cell 讀入。
真實 Food-11 資料可由原 notebook 的 DatasetFolder / DataLoader 接入
train_one_epoch、evaluate、make_pseudo_dataset 與 write_submission。
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "sources/code/ml2021-hw03.ipynb"
OUTPUT = ROOT / "experiments/output/image-classification-workshop"


def source_classifier():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"nn": nn}
    exec("".join(notebook["cells"][9]["source"]), namespace)
    return namespace["Classifier"]()


def train_one_epoch(model, loader, optimizer, device):
    """每筆等權；CrossEntropyLoss 接原始 logits 和 long 類別索引。"""
    model.train()
    loss_sum = 0.0
    correct = count = 0
    gradient_norms = []
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
        optimizer.step()
        n = labels.numel()
        loss_sum += loss.item() * n
        correct += (logits.argmax(1) == labels).sum().item()
        count += n
        gradient_norms.append(float(norm))
    if not count:
        raise ValueError("training loader is empty")
    return {
        "loss": loss_sum / count,
        "accuracy": correct / count,
        "correct": correct,
        "count": count,
        "gradient_norms_before_clipping": gradient_norms,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum = 0.0
    correct = count = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)
        logits = model(images)
        loss_sum += nn.functional.cross_entropy(
            logits, labels, reduction="sum"
        ).item()
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.numel()
    if not count:
        raise ValueError("validation loader is empty")
    return {
        "loss": loss_sum / count,
        "accuracy": correct / count,
        "correct": correct,
        "count": count,
    }


class PseudoDataset(Dataset):
    """保留圖像位置，把原先的 dummy label 換成模型選出的類別。"""

    def __init__(self, training_view, indices, labels):
        self.base = training_view
        self.indices = [int(i) for i in indices]
        self.labels = [int(y) for y in labels]
        if len(self.indices) != len(self.labels):
            raise ValueError("one label is required for each selected image")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        image, _ = self.base[self.indices[position]]
        return image, self.labels[position]


@torch.no_grad()
def make_pseudo_dataset(labeling_view, training_view, model, threshold=0.65, batch_size=128):
    """labeling_view 用固定 transform；training_view 可用隨機 augmentation。"""
    if len(labeling_view) != len(training_view):
        raise ValueError("the two views must contain the same images")
    if hasattr(labeling_view, "samples") and hasattr(training_view, "samples"):
        left = [str(path) for path, _ in labeling_view.samples]
        right = [str(path) for path, _ in training_view.samples]
        if left != right:
            raise ValueError("the two views must use identical image ordering")
    device = next(model.parameters(), None)
    if device is None:
        device = next(model.buffers(), torch.empty(0)).device
    else:
        device = device.device
    was_training = model.training
    model.eval()
    selected_indices, selected_labels, confidences = [], [], []
    offset = 0
    try:
        for images, _ in DataLoader(labeling_view, batch_size=batch_size, shuffle=False):
            probabilities = model(images.to(device)).softmax(dim=1)
            confidence, predicted = probabilities.max(dim=1)
            keep = confidence >= threshold
            positions = torch.where(keep)[0]
            selected_indices.extend((positions + offset).cpu().tolist())
            selected_labels.extend(predicted[keep].cpu().tolist())
            confidences.extend(confidence[keep].cpu().tolist())
            offset += len(images)
    finally:
        model.train(was_training)
    result = PseudoDataset(training_view, selected_indices, selected_labels)
    return result, {
        "threshold": threshold,
        "selected_indices": selected_indices,
        "pseudo_labels": selected_labels,
        "confidences": confidences,
        "selected": len(result),
        "total": len(labeling_view),
    }


def write_submission(template_path, predictions_by_id, output_path):
    """沿用 template 的 Id 字串與順序，檢查每張圖都恰好有一個預測。"""
    with Path(template_path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["Id", "Category"]:
            raise ValueError("template columns must be Id,Category")
        ids = [row["Id"] for row in reader]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate Id in template")
    if set(ids) != set(predictions_by_id):
        raise ValueError("prediction Ids do not match the template")
    if any(not isinstance(v, int) or not 0 <= v <= 10 for v in predictions_by_id.values()):
        raise ValueError("Category must be an integer between 0 and 10")
    with Path(output_path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Id", "Category"])
        writer.writerows((image_id, predictions_by_id[image_id]) for image_id in ids)
    return len(ids)


def rgb_fixture(count=7):
    """幾何色塊是程式核對用輸入；shape 和像素範圍與 ToTensor 後一致。"""
    axis = torch.linspace(0, 1, 128)
    vertical, horizontal = torch.meshgrid(axis, axis, indexing="ij")
    image = torch.stack([horizontal, vertical, (horizontal + vertical) / 2])
    images = torch.stack(
        [torch.roll(image, shifts=9 * i, dims=2) for i in range(count)]
    )
    return images, torch.arange(count, dtype=torch.long) % 11


def metric_counterexample():
    # 五批各 96/128 答對，最後一批 4/20 答對，共 484/660。
    correctness = torch.tensor(([True] * 96 + [False] * 32) * 5 + [True] * 4 + [False] * 16)
    labels = torch.zeros(660, dtype=torch.long)
    logits = torch.zeros(660, 11)
    logits[correctness, 0] = 2
    logits[~correctness, 1] = 2
    per_image_loss = nn.functional.cross_entropy(logits, labels, reduction="none")

    def summarize(order):
        batches = order.split(128)
        batch_acc = [correctness[index].float().mean().item() for index in batches]
        batch_loss = [per_image_loss[index].mean().item() for index in batches]
        return {
            "batch_sizes": [len(index) for index in batches],
            "unweighted_batch_accuracy": sum(batch_acc) / len(batches),
            "sample_accuracy": correctness[order].float().sum().item() / len(order),
            "unweighted_batch_loss": sum(batch_loss) / len(batches),
            "sample_loss": per_image_loss[order].double().mean().item(),
        }

    ordered = summarize(torch.arange(660))
    shuffled = {
        str(seed): summarize(torch.randperm(660, generator=torch.Generator().manual_seed(seed)))
        for seed in [0, 1]
    }
    assert abs(ordered["sample_accuracy"] - 484 / 660) < 1e-12
    assert abs(ordered["unweighted_batch_accuracy"] - (5 * 0.75 + 0.2) / 6) < 1e-7
    for row in shuffled.values():
        assert row["sample_accuracy"] == ordered["sample_accuracy"]
        assert abs(row["sample_loss"] - ordered["sample_loss"]) < 1e-12
    return {
        "correct": 484,
        "count": 660,
        "relative_weight_last_batch_per_image": 128 / 20,
        "ordered": ordered,
        "shuffled": shuffled,
    }


def run_checks(threads=2):
    torch.set_num_threads(threads)
    torch.manual_seed(20261110)
    device = torch.device("cpu")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    model = source_classifier().to(device)
    images, labels = rgb_fixture()
    shapes = []
    handles = []
    for name, module in list(model.cnn_layers.named_children()) + [
        ("flatten-to-fc", model.fc_layers[0]),
    ]:
        handles.append(module.register_forward_hook(
            lambda layer, inputs, output, name=name: shapes.append({
                "layer": name, "type": layer.__class__.__name__,
                "input": list(inputs[0].shape), "output": list(output.shape),
            })
        ))
    model.eval()
    with torch.no_grad():
        logits = model(images[:2])
        features = model.cnn_layers(images[:2])
    for handle in handles:
        handle.remove()
    shapes = shapes[:13]
    parameter_count = sum(p.numel() for p in model.parameters())
    first_fc_count = sum(p.numel() for p in model.fc_layers[0].parameters())
    assert parameter_count == 4634891
    assert first_fc_count == 4194560
    assert tuple(features.shape) == (2, 256, 8, 8)
    assert tuple(logits.shape) == (2, 11)
    assert torch.equal(logits.argmax(1), logits.softmax(1).argmax(1))
    assert images.dtype == torch.float32 and labels.dtype == torch.long
    assert images.min().item() == 0 and images.max().item() == 1

    # 驗證時沿用相同輸入；水平翻轉示範一個訓練用視角變化。
    flipped = images[0].flip(-1)
    assert torch.equal(flipped[:, :, 0], images[0, :, :, -1])
    assert not torch.equal(flipped, images[0])
    assert torch.equal(flipped.flip(-1), images[0])

    train_loader = DataLoader(TensorDataset(images[:4], labels[:4]), batch_size=2, shuffle=False)
    valid_loader = DataLoader(TensorDataset(images[4:], labels[4:]), batch_size=2, shuffle=False)
    before = model.cnn_layers[0].weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003, weight_decay=1e-5)
    training = train_one_epoch(model, train_loader, optimizer, device)
    weight_change = (model.cnn_layers[0].weight.detach() - before).abs().max().item()
    assert weight_change > 0
    assert training["count"] == 4
    assert all(torch.isfinite(torch.tensor(training["gradient_norms_before_clipping"])))
    buffers_before = {name: tensor.clone() for name, tensor in model.named_buffers()}
    validation = evaluate(model, valid_loader, device)
    assert validation["count"] == 3
    buffers_unchanged = all(
        torch.equal(buffers_before[name], tensor) for name, tensor in model.named_buffers()
    )
    assert buffers_unchanged

    # state_dict 的值複製，並從記憶體中的存檔重新載入。
    best_state = copy.deepcopy(model.state_dict())
    memory_file = io.BytesIO()
    torch.save(best_state, memory_file)
    memory_file.seek(0)
    reloaded = source_classifier().to(device)
    reloaded.load_state_dict(torch.load(memory_file, map_location=device, weights_only=True))
    reloaded.eval()
    with torch.no_grad():
        reload_error = (model(images[:2]) - reloaded(images[:2])).abs().max().item()
    assert reload_error == 0

    class LookupModel(nn.Module):
        def __init__(self):
            super().__init__()
            scores = torch.zeros(3, 11)
            scores[0, 7] = 4
            scores[2, 2] = 4
            self.register_buffer("scores", scores)

        def forward(self, x):
            return self.scores[x[:, 0].long()]

    dummy_dataset = TensorDataset(torch.arange(3).float().reshape(-1, 1), torch.zeros(3, dtype=torch.long))
    teacher = LookupModel()
    pseudo, pseudo_result = make_pseudo_dataset(dummy_dataset, dummy_dataset, teacher)
    assert pseudo.indices == [0, 2] and pseudo.labels == [7, 2]
    assert [pseudo[i][1] for i in range(len(pseudo))] == [7, 2]
    assert teacher.training
    pseudo_result["original_dummy_labels"] = dummy_dataset.tensors[1].tolist()
    pseudo_result["returned_training_labels"] = [pseudo[i][1] for i in range(len(pseudo))]
    pseudo_result["teacher_mode_restored"] = teacher.training

    template = OUTPUT / "template-fixture.csv"
    prediction_file = OUTPUT / "prediction-fixture.csv"
    template.write_text("Id,Category\n0002,0\n0000,0\n0001,0\n", encoding="utf-8")
    rows = write_submission(template, {"0000": 7, "0001": 2, "0002": 5}, prediction_file)
    with prediction_file.open(newline="", encoding="utf-8") as stream:
        actual_csv = list(csv.reader(stream))
    assert actual_csv == [["Id", "Category"], ["0002", "5"], ["0000", "7"], ["0001", "2"]]
    caught_missing_id = False
    try:
        write_submission(template, {"0000": 7}, OUTPUT / "invalid-fixture.csv")
    except ValueError:
        caught_missing_id = True
    assert caught_missing_id

    result = {
        "torch_version": torch.__version__, "device": str(device), "threads": threads,
        "source_notebook": NOTEBOOK.relative_to(ROOT).as_posix(),
        "source_model_cell_index": 9,
        "input_kind": "self-generated RGB tensor fixture",
        "model": {
            "parameters": parameter_count, "first_fc_parameters": first_fc_count,
            "first_fc_parameter_fraction": first_fc_count / parameter_count,
            "input_shape": list(images[:2].shape), "feature_shape": list(features.shape),
            "flatten_features": features[0].numel(), "logits_shape": list(logits.shape),
            "layers": shapes, "softmax_argmax_matches_logits": True,
        },
        "training": training,
        "maximum_first_conv_weight_change": weight_change,
        "validation": validation,
        "validation_batch_sizes": [2, 1],
        "batchnorm_buffers_unchanged_during_validation": buffers_unchanged,
        "save_reload_max_logit_error": reload_error,
        "metric_counterexample": metric_counterexample(),
        "pseudo_label_check": pseudo_result,
        "submission_check": {
            "rows": rows, "csv": actual_csv,
            "leading_zeros_and_template_order_preserved": True,
            "missing_id_rejected": caught_missing_id,
        },
        "passed": True,
    }
    path = OUTPUT / "checks.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "passed": True, "result": path.relative_to(ROOT).as_posix(),
        "parameters": parameter_count, "train_images": training["count"],
        "validation_images": validation["count"], "reload_error": reload_error,
        "weighted_accuracy": result["metric_counterexample"]["ordered"]["sample_accuracy"],
        "original_batch_mean_accuracy": result["metric_counterexample"]["ordered"]["unweighted_batch_accuracy"],
        "pseudo_labels": pseudo.labels,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=2)
    run_checks(parser.parse_args().threads)
