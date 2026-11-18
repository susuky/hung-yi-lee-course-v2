"""ML2021 HW4: real-feature checks and reusable corrected training helpers.

Run from the course project:
  .qa\\torch-env\\Scripts\\python.exe experiments/speaker_identification_workshop.py --threads 2
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, random_split

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "sources/code/ml2021-hw04.ipynb"
MINI = ROOT / "sources/data/ml2021-hw04-mini"
OUTPUT = ROOT / "experiments/output/speaker-identification-workshop"


def original_definitions():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = dict(globals())
    cells = [5, 7, 9, 11, 13, 20]
    for index in cells:
        source = "".join(notebook["cells"][index]["source"])
        tree = ast.parse(source)
        definitions = [node for node in tree.body
                       if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
        module = ast.Module(body=definitions, type_ignores=[])
        exec(compile(module, f"{NOTEBOOK.name}:cell{index}", "exec"), namespace)
    return namespace, cells


def records_from_metadata(data_dir):
    metadata = json.loads((Path(data_dir) / "metadata.json").read_text(encoding="utf-8"))
    return [
        dict(item, speaker=speaker)
        for speaker, items in metadata["speakers"].items()
        for item in items
    ]


def split_records(records, train_fraction=0.9, seed=2021):
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(records), generator=generator).tolist()
    cut = int(len(records) * train_fraction)
    return ([records[i] for i in order[:cut]],
            [records[i] for i in order[cut:]])


class SpeakerDataset(Dataset):
    """Separate instances give training and validation separate crop policies."""
    def __init__(self, data_dir, records, speaker2id=None,
                 segment_len=128, crop="random"):
        if crop not in {"random", "center", "full"}:
            raise ValueError("crop must be random, center, or full")
        if segment_len < 1:
            raise ValueError("segment_len must be positive")
        self.data_dir = Path(data_dir)
        self.records = list(records)
        self.speaker2id = speaker2id
        self.segment_len = segment_len
        self.crop = crop

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        mel = torch.load(self.data_dir / record["feature_path"],
                         map_location="cpu", weights_only=True).float()
        if mel.ndim != 2 or mel.shape[1] != 40 or len(mel) < 1:
            raise ValueError("expected a nonempty (time, 40) feature tensor")
        if self.crop != "full" and len(mel) > self.segment_len:
            max_start = len(mel) - self.segment_len
            start = (random.randint(0, max_start) if self.crop == "random"
                     else max_start // 2)
            mel = mel[start:start + self.segment_len]
        target = (self.speaker2id[record["speaker"]]
                  if self.speaker2id is not None else -1)
        return mel, int(target), record["feature_path"]


def collate_speakers(batch):
    mels, targets, paths = zip(*batch)
    lengths = torch.tensor([len(mel) for mel in mels], dtype=torch.long)
    padded = pad_sequence(mels, batch_first=True, padding_value=-20.0)
    return padded, lengths, torch.tensor(targets, dtype=torch.long), list(paths)


class MaskedClassifier(nn.Module):
    def __init__(self, d_model=80, n_spks=600, nhead=2, dropout=0.1):
        super().__init__()
        self.prenet = nn.Linear(40, d_model)
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256,
            dropout=dropout, batch_first=False)
        self.pred_layer = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, n_spks))

    def encoded_frames(self, mels, lengths):
        lengths = lengths.to(device=mels.device, dtype=torch.long)
        if (lengths.ndim != 1 or len(lengths) != len(mels)
                or (lengths <= 0).any() or (lengths > mels.shape[1]).any()):
            raise ValueError("lengths must describe every nonempty utterance")
        padding = torch.arange(mels.shape[1], device=mels.device)[None] >= lengths[:, None]
        encoded = self.encoder_layer(
            self.prenet(mels).transpose(0, 1),
            src_key_padding_mask=padding).transpose(0, 1)
        return encoded, padding

    def forward(self, mels, lengths):
        encoded, padding = self.encoded_frames(mels, lengths)
        valid = (~padding).unsqueeze(-1)
        pooled = (encoded * valid).sum(dim=1) / valid.sum(dim=1)
        return self.pred_layer(pooled)


class AttentivePool(nn.Module):
    """Single-head, weighted-mean version of the paper's pooling mechanism."""
    def __init__(self, d_model=80, hidden=64):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, hidden, bias=False), nn.ReLU(),
            nn.Linear(hidden, 1, bias=False))

    def forward(self, frames, padding):
        scores = self.score(frames).squeeze(-1)
        weights = scores.masked_fill(padding, float("-inf")).softmax(dim=1)
        return (frames * weights.unsqueeze(-1)).sum(dim=1), weights


class AMSoftmaxHead(nn.Module):
    def __init__(self, embedding_dim, n_spks, scale=30.0, margin=0.35):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_spks, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def forward(self, embedding, targets=None):
        cosine = F.linear(F.normalize(embedding, dim=1),
                          F.normalize(self.weight, dim=1))
        if targets is not None:
            cosine = cosine - self.margin * F.one_hot(
                targets, num_classes=self.weight.shape[0]).to(cosine.dtype)
        return self.scale * cosine


def train_one_epoch(model, loader, optimizer, device="cpu", scheduler=None):
    model.train()
    total_loss, correct, count = 0.0, 0, 0
    for mels, lengths, targets, _ in loader:
        mels, lengths, targets = mels.to(device), lengths.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(mels, lengths)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += float(loss.detach()) * len(targets)
        correct += int((logits.argmax(1) == targets).sum())
        count += len(targets)
    if count == 0:
        raise ValueError("empty training loader")
    return {"loss": total_loss / count, "accuracy": correct / count, "count": count}


@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    previous_mode = model.training
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    try:
        for mels, lengths, targets, _ in loader:
            mels, lengths, targets = mels.to(device), lengths.to(device), targets.to(device)
            logits = model(mels, lengths)
            total_loss += float(F.cross_entropy(logits, targets, reduction="sum"))
            correct += int((logits.argmax(1) == targets).sum())
            count += len(targets)
    finally:
        model.train(previous_mode)
    if count == 0:
        raise ValueError("empty validation loader")
    return {"loss": total_loss / count, "accuracy": correct / count, "count": count}


@torch.no_grad()
def predict(model, loader, device="cpu"):
    previous_mode = model.training
    model.eval()
    predictions = []
    try:
        for mels, lengths, _, paths in loader:
            indices = model(mels.to(device), lengths.to(device)).argmax(1).cpu().tolist()
            predictions.extend(zip(paths, indices))
    finally:
        model.train(previous_mode)
    return predictions


def write_predictions(path, predictions, id2speaker, expected_paths):
    by_path = {}
    for feature_path, index in predictions:
        if feature_path in by_path:
            raise ValueError("duplicate prediction filename")
        by_path[feature_path] = id2speaker[str(index)]
    expected_paths = list(expected_paths)
    if len(set(expected_paths)) != len(expected_paths):
        raise ValueError("duplicate filename in expected list")
    if set(by_path) != set(expected_paths):
        raise ValueError("prediction filenames differ from testdata.json")
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Id", "Category"])
        writer.writerows((name, by_path[name]) for name in expected_paths)


def max_difference(left, right):
    return float((left - right).abs().max())


def run_checks(threads=2):
    torch.set_num_threads(threads)
    torch.manual_seed(2021)
    random.seed(2021)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    original, cells = original_definitions()
    mapping = json.loads((MINI / "mapping.json").read_text(encoding="utf-8"))
    testdata = json.loads((MINI / "testdata.json").read_text(encoding="utf-8"))
    acquisition = json.loads((ROOT / "sources/notes/catalog-speaker-mini-data-acquisition.json").read_text(encoding="utf-8"))
    all_records = records_from_metadata(MINI)
    records = acquisition["selected_rows"]
    train_records, valid_records = split_records(all_records)
    train_names = {row["feature_path"] for row in train_records}
    valid_names = {row["feature_path"] for row in valid_records}
    test_names = [row["feature_path"] for row in testdata["utterances"]]
    ids = set(mapping["speaker2id"].values())
    assert ids == set(range(600))
    assert all(mapping["id2speaker"][str(index)] == speaker
               for speaker, index in mapping["speaker2id"].items())
    assert not train_names.intersection(valid_names)
    assert not (train_names | valid_names).intersection(test_names)
    assert len(set(test_names)) == len(test_names)

    raw_mels = [torch.load(MINI / row["feature_path"],
                          map_location="cpu", weights_only=True).float()
                for row in records]
    assert [list(x.shape) for x in raw_mels] == [[96, 40], [584, 40]]
    source_dataset = original["myDataset"](str(MINI))
    source_indices = [next(i for i, entry in enumerate(source_dataset.data)
                           if entry[0] == row["feature_path"]) for row in records]
    source_items = [source_dataset[i] for i in source_indices]
    source_batch = original["collate_batch"](source_items)
    source = original["Classifier"]().eval()
    model = MaskedClassifier().eval()
    model.load_state_dict(source.state_dict())
    fixed_dataset = SpeakerDataset(MINI, records, mapping["speaker2id"], crop="center")
    batch = collate_speakers([fixed_dataset[i] for i in range(len(fixed_dataset))])
    mels, lengths, targets, paths = batch
    alone = raw_mels[0].unsqueeze(0)
    alone_lengths = torch.tensor([96])
    with torch.no_grad():
        original_alone = source(alone)
        original_padded = source(mels)[:1]
        masked_frames, padding = model.encoded_frames(mels, lengths)
        masked_attention_raw_mean = model.pred_layer(masked_frames.mean(dim=1))[:1]
        corrected_alone = model(alone, alone_lengths)
        corrected_padded = model(mels, lengths)[:1]
        permutation = torch.randperm(96)
        permuted = source(alone[:, permutation])
        baseline_order_delta = max_difference(original_alone, permuted)
    padding_results = {
        "lengths": lengths.tolist(),
        "original_no_mask_raw_mean": max_difference(original_alone, original_padded),
        "attention_mask_only_raw_mean": max_difference(corrected_alone, masked_attention_raw_mean),
        "attention_mask_and_masked_mean": max_difference(corrected_alone, corrected_padded),
    }
    assert padding_results["attention_mask_and_masked_mean"] < 1e-5
    assert padding_results["original_no_mask_raw_mean"] > 1e-4
    assert padding_results["attention_mask_only_raw_mean"] > 1e-4
    assert baseline_order_delta < 1e-5

    long_index = source_indices[1]
    random.seed(2021)
    random_crops = [source_dataset[long_index][0] for _ in range(3)]
    crop_starts = [next(s for s in range(584 - 128 + 1)
                        if torch.equal(raw_mels[1][s:s + 128], crop))
                   for crop in random_crops]
    fixed_crops = [fixed_dataset[1][0] for _ in range(2)]
    assert torch.equal(fixed_crops[0], fixed_crops[1])
    assert len(set(crop_starts)) > 1

    drift_model = MaskedClassifier(dropout=0.0)
    drift_model.load_state_dict(source.state_dict())
    shared_best = drift_model.state_dict()
    frozen_best = copy.deepcopy(drift_model.state_dict())
    before = frozen_best["prenet.weight"].clone()
    optimizer = torch.optim.SGD(drift_model.parameters(), lr=0.1)
    loss = F.cross_entropy(drift_model(mels, lengths), targets)
    loss.backward()
    optimizer.step()
    shared_change = max_difference(before, shared_best["prenet.weight"])
    frozen_change = max_difference(before, frozen_best["prenet.weight"])
    assert shared_change > 0 and frozen_change == 0

    pool = AttentivePool(80)
    with torch.no_grad():
        pooled, weights = pool(masked_frames, padding)
    assert torch.allclose(weights.sum(1), torch.ones(len(weights)))
    assert float(weights.masked_select(padding).abs().max()) == 0
    toy_frames = torch.tensor([[[1., 0.], [3., 2.], [100., 100.]]])
    toy_scores = torch.tensor([[0., math.log(3.), float("-inf")]])
    toy_weights = toy_scores.softmax(1)
    toy_pool = (toy_frames * toy_weights.unsqueeze(-1)).sum(1)

    am = AMSoftmaxHead(2, 2, scale=10.0, margin=0.3)
    with torch.no_grad():
        am.weight.copy_(torch.tensor([[0.8, 0.6], [0.6, 0.8]]))
    embedding = torch.tensor([[1.0, 0.0]])
    label = torch.tensor([0])
    ordinary_logits = am(embedding)
    margin_logits = am(embedding, label)
    ce_plain = float(F.cross_entropy(ordinary_logits, label).detach())
    ce_margin = float(F.cross_entropy(margin_logits, label).detach())

    parameter = nn.Parameter(torch.tensor(1.0))
    warmup_optimizer = torch.optim.SGD([parameter], lr=1e-3)
    schedule = original["get_cosine_schedule_with_warmup"](
        warmup_optimizer, num_warmup_steps=1000, num_training_steps=70000)
    schedule_fn = schedule.lr_lambdas[0]
    initial_lr = warmup_optimizer.param_groups[0]["lr"]
    parameter.grad = torch.tensor(1.0)
    before_step = float(parameter.detach())
    warmup_optimizer.step()
    first_change = abs(float(parameter.detach()) - before_step)
    schedule.step()

    loader = DataLoader(fixed_dataset, batch_size=2, shuffle=False, collate_fn=collate_speakers)
    training_model = MaskedClassifier(dropout=0.0)
    training_model.load_state_dict(source.state_dict())
    mini_optimizer = torch.optim.AdamW(training_model.parameters(), lr=1e-4)
    mini_train = train_one_epoch(training_model, loader, mini_optimizer)
    mini_valid = evaluate(training_model, loader)
    assert training_model.training
    reversed_predictions = list(reversed(predict(training_model, loader)))
    csv_path = OUTPUT / "predictions-mini.csv"
    write_predictions(csv_path, reversed_predictions, mapping["id2speaker"], paths)
    csv_rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert [row["Id"] for row in csv_rows] == paths
    assert all(row["Category"] in mapping["speaker2id"] for row in csv_rows)
    duplicate_rejected = False
    try:
        write_predictions(OUTPUT / "should-not-exist.csv",
                          reversed_predictions + reversed_predictions[:1],
                          mapping["id2speaker"], paths)
    except ValueError:
        duplicate_rejected = True
    assert duplicate_rejected

    one_head = MaskedClassifier(nhead=1)
    result = {
        "torch": torch.__version__, "device": "cpu", "threads": threads,
        "source_notebook": str(NOTEBOOK.relative_to(ROOT)).replace("\\", "/"),
        "source_cell_indices": cells,
        "data": acquisition["metadata_summary"],
        "feature_files": [{**row, "shape": list(mel.shape),
                           "label": mapping["speaker2id"][row["speaker"]]}
                          for row, mel in zip(records, raw_mels)],
        "split_seed": 2021,
        "split": {"train": len(train_records), "valid": len(valid_records),
                  "train_speakers": len({row["speaker"] for row in train_records}),
                  "valid_speakers": len({row["speaker"] for row in valid_records}),
                  "valid_drop_last_bs32": len(valid_records) % 32,
                  "valid_drop_last_bs64": len(valid_records) % 64,
                  "training_drop_last_bs32": len(train_records) % 32,
                  "no_train_valid_test_filename_overlap": True},
        "shapes": {"source_padded": list(source_batch[0].shape),
                   "source_labels": list(source_batch[1].shape),
                   "source_labels_dtype": str(source_batch[1].dtype),
                   "output": list(source(mels).shape)},
        "parameters": {"source_two_heads": sum(p.numel() for p in source.parameters()),
                       "corrected_one_head": sum(p.numel() for p in one_head.parameters()),
                       "attention_projections": sum(p.numel() for p in source.encoder_layer.self_attn.parameters())},
        "source_dropout_argument_zero_actual": original["Classifier"](dropout=0).encoder_layer.dropout.p,
        "corrected_dropout_argument_zero_actual": MaskedClassifier(dropout=0).encoder_layer.dropout.p,
        "padding_max_abs_logit_differences": padding_results,
        "eval_permutation_max_abs_logit_difference": baseline_order_delta,
        "random_validation_crop_starts": crop_starts,
        "center_validation_crop_start": (584 - 128) // 2,
        "center_repeated_exact_match": True,
        "best_state_drift": {"shared_state_max_weight_change": shared_change,
                             "deepcopied_state_max_weight_change": frozen_change},
        "attention_pool": {"output_shape": list(pooled.shape),
                           "weight_sums": weights.sum(1).tolist(),
                           "padding_max_weight": 0.0,
                           "toy_weights": toy_weights.tolist(), "toy_pooled": toy_pool.tolist()},
        "am_softmax": {"cosine_logits_scaled": ordinary_logits.detach().tolist(),
                       "target_margin_logits": margin_logits.detach().tolist(),
                       "ce_without_margin": ce_plain, "ce_with_margin": ce_margin},
        "warmup": {"initial_optimizer_lr": initial_lr,
                   "first_optimizer_step_weight_change": first_change,
                   "lr_after_first_scheduler_step": warmup_optimizer.param_groups[0]["lr"],
                   "table": [{"completed_scheduler_steps": s, "lr": 1e-3 * schedule_fn(s)}
                             for s in [0, 1, 999, 1000, 35000, 70000]]},
        "mini_train": mini_train, "mini_valid_same_two_examples": mini_valid,
        "mini_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
        "csv_rows": csv_rows, "duplicate_filename_rejected": duplicate_rejected,
        "weighted_metric_toy": {"sample_losses": [1, 1, 10],
                               "sample_weighted_mean": 4.0,
                               "unweighted_batch_means_for_sizes_2_and_1": 5.5},
        "all_checks_passed": True,
    }
    (OUTPUT / "checks.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=2)
    run_checks(parser.parse_args().threads)
