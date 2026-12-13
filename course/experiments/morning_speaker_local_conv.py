r"""HW4: reproduce the 2023 Sigmoid head and examine a local convolution branch.

Checks use the project's saved, labeled 2022 features.
Run from project root:
  .qa\torch-env\Scripts\python.exe experiments/morning_speaker_local_conv.py check
  .qa\torch-env\Scripts\python.exe experiments/morning_speaker_local_conv.py train --data-dir Dataset
  .qa\torch-env\Scripts\python.exe experiments/morning_speaker_local_conv.py infer --data-dir Dataset
"""
from pathlib import Path
import argparse
import copy
import csv
import json
import math
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.speaker_identification_workshop import (
    MaskedClassifier, SpeakerDataset, collate_speakers,
    records_from_metadata, split_records, evaluate, predict, write_predictions,
)

DEFAULT_OUTPUT = ROOT / "experiments/output/morning-speaker-local-conv"


class LocalConv(nn.Module):
    """A per-frame-normalized local branch for the controlled HW4 experiment."""
    def __init__(self, d_model=80, kernel_size=17, dropout=0.1):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("Use an odd kernel size so both sides have equal padding.")
        self.pre_norm = nn.LayerNorm(d_model)
        self.pointwise_in = nn.Conv1d(d_model, 2 * d_model, 1)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size,
            padding=kernel_size // 2, groups=d_model,
        )
        self.channel_norm = nn.LayerNorm(d_model)
        self.pointwise_out = nn.Conv1d(d_model, d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, frames, padding, mask_before_depthwise=True):
        # frames: (B,T,D); Conv1d uses (B,D,T).
        x = self.pre_norm(frames).transpose(1, 2)
        x = F.glu(self.pointwise_in(x), dim=1)  # 2D -> D channels
        if mask_before_depthwise:
            x = x.masked_fill(padding[:, None, :], 0.0)
        x = self.depthwise(x)
        x = self.channel_norm(x.transpose(1, 2)).transpose(1, 2)
        x = F.silu(x)
        x = self.pointwise_out(x).transpose(1, 2)
        return self.dropout(x).masked_fill(padding[..., None], 0.0)


class LocalConvSpeaker(MaskedClassifier):
    def __init__(self, d_model=80, n_spks=600, nhead=2, dropout=0.1,
                 activation="sigmoid", local_conv=True, kernel_size=17):
        super().__init__(d_model=d_model, n_spks=n_spks, nhead=nhead, dropout=dropout)
        self.pred_layer[1] = {"sigmoid": nn.Sigmoid, "relu": nn.ReLU}[activation]()
        self.local = LocalConv(d_model, kernel_size, dropout) if local_conv else None

    def encoded_frames(self, mels, lengths):
        encoded, padding = super().encoded_frames(mels, lengths)
        if self.local is not None:
            encoded = encoded + self.local(encoded, padding)
        return encoded.masked_fill(padding[..., None], 0.0), padding


def model_config(args):
    return dict(d_model=80, n_spks=600, nhead=2, dropout=args.dropout,
                activation=args.activation, local_conv=not args.no_local_conv,
                kernel_size=args.kernel_size)


def maxdiff(a, b):
    return float((a - b).detach().abs().max())


def run_checks(output):
    torch.manual_seed(2023)
    random.seed(2023)
    data_dir = ROOT / "sources/data/ml2022-hw04-mini"
    rows = records_from_metadata(data_dir)
    available = [row for row in rows if (data_dir / row["feature_path"]).exists()]
    available.sort(key=lambda row: row["mel_len"])
    selected = [available[0], available[-1]]
    mapping = json.loads((data_dir / "mapping.json").read_text(encoding="utf-8"))
    dataset = SpeakerDataset(data_dir, selected, mapping["speaker2id"], crop="center")
    items = [dataset[0], dataset[1]]
    # Shorten the first real center crop to 96 frames for the padding experiment.
    items[0] = (items[0][0][:96], items[0][1], items[0][2])
    batch, lengths, targets, paths = collate_speakers(items)
    short = batch[:1, :int(lengths[0])]
    short_lengths = lengths[:1]
    cfg = dict(d_model=80, n_spks=600, nhead=2, dropout=0.0,
               activation="sigmoid", local_conv=False, kernel_size=17)
    sigmoid = LocalConvSpeaker(**cfg).eval()
    relu = LocalConvSpeaker(**dict(cfg, activation="relu")).eval()
    relu.load_state_dict(sigmoid.state_dict())
    conv = LocalConvSpeaker(**dict(cfg, local_conv=True)).eval()
    incompatible = conv.load_state_dict(sigmoid.state_dict(), strict=False)
    assert incompatible.missing_keys and all(k.startswith("local.") for k in incompatible.missing_keys)
    assert not incompatible.unexpected_keys
    with torch.no_grad():
        logits_sigmoid = sigmoid(batch, lengths)
        logits_relu = relu(batch, lengths)
        logits_alone = conv(short, short_lengths)
        logits_batched = conv(batch, lengths)[:1]
        frames_alone, pad_alone = MaskedClassifier.encoded_frames(conv, short, short_lengths)
        frames_batch, pad_batch = MaskedClassifier.encoded_frames(conv, batch, lengths)
        branch_alone = conv.local(frames_alone, pad_alone)
        branch_batch = conv.local(frames_batch, pad_batch)
        branch_leaky = conv.local(frames_batch, pad_batch, mask_before_depthwise=False)
        t = int(lengths[0])
        good_delta = (branch_batch[0, :t] - branch_alone[0]).abs().max(-1).values
        leaky_delta = (branch_leaky[0, :t] - branch_alone[0]).abs().max(-1).values
        leaky_frames = frames_batch + branch_leaky
        valid = (~pad_batch)[..., None]
        leaky_pooled = (leaky_frames * valid).sum(1) / valid.sum(1)
        leaky_logits = conv.pred_layer(leaky_pooled)[:1]
        permutation = torch.randperm(t)
        base_order_delta = maxdiff(sigmoid(short, short_lengths), sigmoid(short[:, permutation], short_lengths))
        conv_order_delta = maxdiff(conv(short, short_lengths), conv(short[:, permutation], short_lengths))
    assert maxdiff(logits_sigmoid, logits_relu) > 1e-4
    assert maxdiff(logits_alone, logits_batched) < 1e-5
    assert maxdiff(logits_alone, leaky_logits) > 1e-5
    assert base_order_delta < 1e-5 and conv_order_delta > 1e-5

    # Pointwise bias makes padded zeros nonzero again; mask after the gate.
    u = torch.tensor([[[1.0, 2.0]]])
    padded_u = F.pad(u, (0, 2))
    gated_alone = 0.5 * (u + 1)
    gated_padded = 0.5 * (padded_u + 1)
    kernel = torch.ones(1, 1, 3)
    toy_alone = F.conv1d(gated_alone, kernel, padding=1)
    toy_leaky = F.conv1d(gated_padded, kernel, padding=1)[..., :2]
    gated_padded[..., 2:] = 0
    toy_fixed = F.conv1d(gated_padded, kernel, padding=1)[..., :2]
    assert torch.equal(toy_alone, toy_fixed)
    gate_input = torch.tensor([[2.0, 4.0, 0.0, math.log(3)]])
    gate_output = F.glu(gate_input, dim=1)
    assert torch.allclose(gate_output, torch.tensor([[1.0, 3.0]]))

    # One real labeled batch: the classification loss reaches the new branch.
    conv.train()
    optimizer = torch.optim.AdamW(conv.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    before_loss = F.cross_entropy(conv(batch, lengths), targets)
    before_loss.backward()
    grad_norm = float(conv.local.depthwise.weight.grad.norm())
    before_weight = conv.local.depthwise.weight.detach().clone()
    optimizer.step()
    weight_change = maxdiff(before_weight, conv.local.depthwise.weight)
    assert grad_norm > 0 and weight_change > 0
    conv.eval()
    with torch.no_grad():
        after_loss = float(F.cross_entropy(conv(batch, lengths), targets))
    config_saved = dict(cfg, local_conv=True)
    checkpoint = output / "speaker-example.pt"
    torch.save({"model": conv.state_dict(), "model_config": config_saved,
                "speaker2id": mapping["speaker2id"], "data_year": 2022}, checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored = LocalConvSpeaker(**saved["model_config"]).eval()
    restored.load_state_dict(saved["model"])
    with torch.no_grad():
        reload_delta = maxdiff(conv(batch, lengths), restored(batch, lengths))
    assert reload_delta == 0
    loader = DataLoader(dataset, batch_size=2, collate_fn=collate_speakers)
    predictions = predict(restored, loader)
    csv_path = output / "predictions-two-2022-examples.csv"
    write_predictions(csv_path, list(reversed(predictions)), mapping["id2speaker"], paths)
    with csv_path.open(encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert [row["Id"] for row in csv_rows] == paths

    result = {
        "data_year": 2022, "data_source": "sources/data/ml2022-hw04-mini",
        "data_selection": [{**row, "label": mapping["speaker2id"][row["speaker"]]}
                           for row in selected],
        "torch": torch.__version__, "device": "cpu", "seed": 2023,
        "batch_shape": list(batch.shape), "lengths": lengths.tolist(),
        "short_example_rule": "first 96 frames of the first selected utterance center-128 crop",
        "activation": {"same_weights": True, "max_logit_difference": maxdiff(logits_sigmoid, logits_relu),
                       "sigmoid_first5": logits_sigmoid[0, :5].tolist(),
                       "relu_first5": logits_relu[0, :5].tolist()},
        "parameters": {"baseline": sum(p.numel() for p in sigmoid.parameters()),
                       "local_branch": sum(p.numel() for p in conv.local.parameters()),
                       "with_local_branch": sum(p.numel() for p in conv.parameters()),
                       "depthwise": sum(p.numel() for p in conv.local.depthwise.parameters()),
                       "dense_80x80_kernel17": 80 * 80 * 17 + 80},
        "glu": {"input": gate_input.tolist(), "output": gate_output.tolist()},
        "padding_toy": {"alone": toy_alone.flatten().tolist(),
                        "zero_before_pointwise_only": toy_leaky.flatten().tolist(),
                        "zero_after_gate": toy_fixed.flatten().tolist()},
        "padding": {"correct_max_logit_difference": maxdiff(logits_alone, logits_batched),
                    "unmasked_before_depthwise_max_logit_difference": maxdiff(logits_alone, leaky_logits),
                    "masked_frame_max_difference": good_delta.tolist(),
                    "unmasked_frame_max_difference": leaky_delta.tolist(),
                    "short_length": int(lengths[0]), "kernel_size": 17},
        "order": {"baseline_max_logit_difference": base_order_delta,
                  "local_conv_max_logit_difference": conv_order_delta},
        "one_update_same_two_examples": {
            "loss_before": float(before_loss.detach()), "loss_after": after_loss,
            "depthwise_gradient_norm": grad_norm, "depthwise_max_weight_change": weight_change},
        "checkpoint_reload_max_logit_difference": reload_delta,
        "csv_rows": csv_rows, "all_checks_passed": True,
    }
    (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def train(args, output):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    data_dir = Path(args.data_dir)
    mapping = json.loads((data_dir / "mapping.json").read_text(encoding="utf-8"))
    train_rows, valid_rows = split_records(records_from_metadata(data_dir), seed=args.seed)
    train_ds = SpeakerDataset(data_dir, train_rows, mapping["speaker2id"], crop="random")
    valid_ds = SpeakerDataset(data_dir, valid_rows, mapping["speaker2id"], crop="center")
    data_rng = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_speakers, num_workers=0, generator=data_rng)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate_speakers, num_workers=0, drop_last=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = model_config(args)
    model = LocalConvSpeaker(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    def lr_factor(step):
        if step < args.warmup:
            return step / max(1, args.warmup)
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    iterator = iter(train_loader)
    best = -1.0
    for step in range(1, args.steps + 1):
        try:
            mels, lengths, targets, _ = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            mels, lengths, targets, _ = next(iterator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(mels.to(device), lengths.to(device))
        loss = F.cross_entropy(logits, targets.to(device))
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % args.valid_every == 0 or step == args.steps:
            valid = evaluate(model, valid_loader, device)
            print(json.dumps({"step": step, "train_batch_loss": float(loss.detach()),
                              "validation": valid}), flush=True)
            if valid["accuracy"] > best:
                best = valid["accuracy"]
                torch.save({"model": copy.deepcopy(model.state_dict()),
                            "model_config": config, "speaker2id": mapping["speaker2id"],
                            "step": step, "valid_accuracy": best, "split_seed": args.seed,
                            "valid_crop": "center"}, output / "speaker-best.pt")


def infer(args, output):
    data_dir = Path(args.data_dir)
    mapping = json.loads((data_dir / "mapping.json").read_text(encoding="utf-8"))
    rows = json.loads((data_dir / "testdata.json").read_text(encoding="utf-8"))["utterances"]
    path = Path(args.checkpoint) if args.checkpoint else output / "speaker-best.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["speaker2id"] != mapping["speaker2id"]:
        raise ValueError("Use the mapping that belongs to this checkpoint.")
    model = LocalConvSpeaker(**saved["model_config"]).eval()
    model.load_state_dict(saved["model"])
    loader = DataLoader(SpeakerDataset(data_dir, rows, crop="full"), batch_size=1,
                        collate_fn=collate_speakers, num_workers=0)
    predictions = predict(model, loader)
    write_predictions(output / "output.csv", predictions, mapping["id2speaker"],
                      [row["feature_path"] for row in rows])
    print(json.dumps({"rows": len(rows), "csv": str(output / "output.csv")}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "train", "infer"])
    p.add_argument("--data-dir", default="Dataset")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p.add_argument("--checkpoint")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=87)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=70000)
    p.add_argument("--valid-every", type=int, default=2000)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--activation", choices=["sigmoid", "relu"], default="sigmoid")
    p.add_argument("--kernel-size", type=int, default=17)
    p.add_argument("--no-local-conv", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "check":
        r = run_checks(output)
        print(json.dumps({k: v for k, v in r.items() if k != "padding"}, ensure_ascii=False), flush=True)
    elif args.mode == "train":
        train(args, output)
    else:
        infer(args, output)


if __name__ == "__main__":
    main()
