"""Actual ML2023 HW4 data: compare Sigmoid/ReLU under one shared schedule."""
from pathlib import Path
import argparse
import copy
import csv
import json
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.morning_speaker_local_conv import LocalConvSpeaker
from experiments.speaker_identification_workshop import (
    collate_speakers, records_from_metadata, split_records,
)

def default_config():
    return dict(seed=87, speakers=20, train_per_speaker=16, valid_per_speaker=4,
                steps=400, batch_size=32, segment_len=128, warmup=20,
                learning_rate=0.001, weight_decay=0.01, valid_every=50, threads=4,
                data_dir="sources/data/root-ml2023-hw4/Dataset",
                output="experiments/output/root-ml2023-hw4/default")

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")

def source_definitions():
    nb = read_json(ROOT / "sources/notebooks/root-ml2023-hw4-yui-public-copy.ipynb")
    namespace = {}
    # Read class and scheduler cells only. No download or 70,000-step main cell.
    for index in (9, 11):
        exec(compile("".join(nb["cells"][index]["source"]),
                     f"saved_hw2023_notebook_cell_{index}", "exec"), namespace)
    return namespace

def audit_data(cfg):
    root = ROOT / cfg["data_dir"]
    metadata, mapping, test = [read_json(root / name) for name in
                              ("metadata.json", "mapping.json", "testdata.json")]
    train_lengths = [r["mel_len"] for rows in metadata["speakers"].values() for r in rows]
    test_lengths = [r["mel_len"] for r in test["utterances"]]
    old_root = ROOT / "sources/data/ml2022-hw04-mini"
    old_meta, old_map, old_test = [read_json(old_root / name) for name in
                                 ("metadata.json", "mapping.json", "testdata.json")]
    def train_table(meta):
        return {(speaker, r["feature_path"], r["mel_len"])
                for speaker, rows in meta["speakers"].items() for r in rows}
    new_rows, old_rows = train_table(metadata), train_table(old_meta)
    new_test = {(r["feature_path"], r["mel_len"]) for r in test["utterances"]}
    new_train_pairs = {(path, length) for speaker, path, length in new_rows}
    old_train_pairs = {(path, length) for speaker, path, length in old_rows}
    old_test_rows = {(r["feature_path"], r["mel_len"]) for r in old_test["utterances"]}
    def stats(lengths):
        return dict(min=int(min(lengths)), median=float(np.median(lengths)),
                    max=int(max(lengths)), below128=sum(t < 128 for t in lengths))
    return dict(year=2023, train_count=len(train_lengths), test_count=len(test_lengths),
                speakers=len(mapping["speaker2id"]), n_mels=metadata["n_mels"],
                train_length_stats=stats(train_lengths), test_length_stats=stats(test_lengths),
                train_lengths=train_lengths, test_lengths=test_lengths,
                speaker_counts=[len(v) for v in metadata["speakers"].values()],
                comparison_2022=dict(
                    split_matrix_2022_rows_2023_columns=[
                        [len(old_train_pairs & new_train_pairs), len(old_train_pairs & new_test)],
                        [len(old_test_rows & new_train_pairs), len(old_test_rows & new_test)]],
                    matrix_order=["train", "test"],
                    full_2022_records=len(old_train_pairs | old_test_rows),
                    full_2023_records=len(new_train_pairs | new_test),
                    shared_full_records=len((old_train_pairs | old_test_rows) & (new_train_pairs | new_test)),
                    train_record_intersection=len(new_rows & old_rows),
                    train_only_2023=len(new_rows - old_rows), train_only_2022=len(old_rows - new_rows),
                    test_record_intersection=len(new_test & old_test_rows),
                    test_only_2023=len(new_test - old_test_rows),
                    test_only_2022=len(old_test_rows - new_test),
                    speaker2id_equal=mapping["speaker2id"] == old_map["speaker2id"],
                    id2speaker_equal=mapping["id2speaker"] == old_map["id2speaker"]))

def prepare_data(cfg):
    torch.set_num_threads(cfg["threads"])
    root = ROOT / cfg["data_dir"]
    mapping = read_json(root / "mapping.json")
    records = records_from_metadata(root)
    all_train, all_valid = split_records(records, seed=cfg["seed"])
    tr_by, va_by = {}, {}
    for row in all_train:
        tr_by.setdefault(row["speaker"], []).append(row)
    for row in all_valid:
        va_by.setdefault(row["speaker"], []).append(row)
    eligible = sorted(s for s in tr_by
                      if len(tr_by[s]) >= cfg["train_per_speaker"]
                      and len(va_by.get(s, [])) >= cfg["valid_per_speaker"])
    selected = sorted(random.Random(cfg["seed"]).sample(eligible, cfg["speakers"]))
    tr_rng, va_rng = random.Random(cfg["seed"] + 21), random.Random(cfg["seed"] + 22)
    train, valid = [], []
    for s in selected:
        train.extend(tr_rng.sample(sorted(tr_by[s], key=lambda r:r["feature_path"]),
                                   cfg["train_per_speaker"]))
        valid.extend(va_rng.sample(sorted(va_by[s], key=lambda r:r["feature_path"]),
                                  cfg["valid_per_speaker"]))
    all_test = read_json(root / "testdata.json")["utterances"]
    test_indices = sorted(sorted(range(len(all_test)), key=lambda i:all_test[i]["mel_len"])[:8])
    test = [dict(all_test[i], source_index=i) for i in test_indices]
    cache = {r["feature_path"]: torch.load(root / r["feature_path"], map_location="cpu",
                                         weights_only=True).float()
             for r in train + valid + test}
    selection = dict(selected_speakers=selected,
                     selected_labels=[int(mapping["speaker2id"][s]) for s in selected],
                     eligible_speakers=len(eligible),
                     full_train_count=len(all_train), full_valid_count=len(all_valid),
                     train=train, valid=valid, test=test)
    output = ROOT / cfg["output"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "selection.json", selection)
    return dict(mapping=mapping, selection=selection, cache=cache, cfg=cfg)

def batch(data, rows, segment_len=None, fractions=None):
    items, starts = [], []
    for i, row in enumerate(rows):
        mel = data["cache"][row["feature_path"]]
        start = 0
        if segment_len is not None and len(mel) > segment_len:
            maximum = len(mel) - segment_len
            start = (maximum // 2 if fractions is None
                     else int(fractions[i] * (maximum + 1)))
            mel = mel[start:start + segment_len]
        label = int(data["mapping"]["speaker2id"][row["speaker"]]) if "speaker" in row else -1
        items.append((mel, label, row["feature_path"]))
        starts.append(start)
    return collate_speakers(items), starts

def make_schedule(data):
    cfg = data["cfg"]
    order_rng, crop_rng = random.Random(cfg["seed"] + 11), random.Random(cfg["seed"] + 12)
    n = len(data["selection"]["train"])
    pending, schedule = [], []
    for _ in range(cfg["steps"]):
        while len(pending) < cfg["batch_size"]:
            order = list(range(n))
            order_rng.shuffle(order)
            pending.extend(order)
        indices, pending = pending[:cfg["batch_size"]], pending[cfg["batch_size"]:]
        schedule.append(dict(indices=indices,
                             fractions=[crop_rng.random() for _ in indices]))
    write_json(ROOT / cfg["output"] / "schedule.json", schedule)
    return schedule

def model_config(activation):
    return dict(d_model=80, n_spks=600, nhead=2, dropout=0.1,
                activation=activation, local_conv=False, kernel_size=17)

def make_initial_state(cfg, definitions):
    torch.manual_seed(cfg["seed"])
    original = definitions["Classifier"]().eval()
    return {k:v.detach().clone() for k,v in original.state_dict().items()}

def make_model(state, activation):
    model = LocalConvSpeaker(**model_config(activation))
    model.load_state_dict(state)
    return model

def probe_initial(data, schedule, state, definitions):
    cfg = data["cfg"]
    rows = [data["selection"]["train"][i] for i in schedule[0]["indices"]]
    (mels, lengths, targets, paths), starts = batch(
        data, rows, cfg["segment_len"], schedule[0]["fractions"])
    result = dict(paths=paths, starts=starts, shape=list(mels.shape),
                  lengths=lengths.tolist(), targets=targets.tolist(), activations={})
    logits_by = {}
    for activation in ("sigmoid", "relu"):
        model = make_model(state, activation).eval()
        captured = {}
        def capture(module, inputs, output):
            output.retain_grad()
            captured["z"] = output
        hook = model.pred_layer[0].register_forward_hook(capture)
        logits = model(mels, lengths)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        z = captured["z"]
        result["activations"][activation] = dict(
            loss=float(loss.detach()), correct=int((logits.argmax(1) == targets).sum()),
            preactivation_min=float(z.detach().min()), preactivation_max=float(z.detach().max()),
            preactivation_gradient_norm=float(z.grad.norm()),
            first_head_weight_gradient_norm=float(model.pred_layer[0].weight.grad.norm()),
            prenet_weight_gradient_norm=float(model.prenet.weight.grad.norm()),
            first_logits=logits[0].detach().tolist(),
            preactivations=z.detach().tolist())
        logits_by[activation] = logits.detach()
        hook.remove()
    original = definitions["Classifier"]().eval()
    original.load_state_dict(state)
    equal_length = [r for r in data["selection"]["train"]
                    if len(data["cache"][r["feature_path"]]) >= cfg["segment_len"]][:8]
    (equal_mels, equal_lengths, _, _), _ = batch(data, equal_length, cfg["segment_len"])
    masked = make_model(state, "sigmoid").eval()
    with torch.no_grad():
        delta = (original(equal_mels) - masked(equal_mels, equal_lengths)).abs().max()
    result["original_forward_equal_length_max_difference"] = float(delta)
    result["original_forward_batch_shape"] = list(equal_mels.shape)
    result["max_logit_difference"] = float((logits_by["sigmoid"] - logits_by["relu"]).abs().max())
    result["parameter_count"] = sum(p.numel() for p in masked.parameters())
    write_json(ROOT / cfg["output"] / "initial-probe.json", result)
    return result

def evaluate(model, data, rows, segment_len, batch_size=32):
    model.eval()
    loss_sum, correct, predictions = 0.0, 0, []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            subset = rows[start:start + batch_size]
            (mels, lengths, targets, paths), _ = batch(data, subset, segment_len)
            logits = model(mels, lengths)
            loss_sum += float(F.cross_entropy(logits, targets, reduction="sum"))
            pred = logits.argmax(1)
            correct += int((pred == targets).sum())
            predictions.extend(dict(path=p, target=int(t), prediction=int(y))
                               for p,t,y in zip(paths, targets, pred))
    return dict(loss=loss_sum / len(rows), correct=correct, count=len(rows),
                accuracy=correct / len(rows), predictions=predictions)

def train_arms(data, schedule, initial_state, definitions):
    cfg = data["cfg"]
    results = {}
    for activation in ("sigmoid", "relu"):
        model = make_model(initial_state, activation)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                      weight_decay=cfg["weight_decay"])
        scheduler = definitions["get_cosine_schedule_with_warmup"](
            optimizer, cfg["warmup"], cfg["steps"])
        initial_valid = evaluate(model, data, data["selection"]["valid"], cfg["segment_len"])
        validations = [dict(step=0, **initial_valid)]
        best = dict(step=0, **initial_valid)
        best_state = copy.deepcopy(model.state_dict())
        train_trace = []
        for step, draw in enumerate(schedule, 1):
            rows = [data["selection"]["train"][i] for i in draw["indices"]]
            (mels, lengths, targets, _), _ = batch(data, rows, cfg["segment_len"], draw["fractions"])
            model.train()
            torch.manual_seed(cfg["seed"] + 2000 + step)
            optimizer.zero_grad(set_to_none=True)
            logits = model(mels, lengths)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            rate = optimizer.param_groups[0]["lr"]
            gradient = float(model.pred_layer[0].weight.grad.norm())
            optimizer.step()
            scheduler.step()
            train_trace.append(dict(step=step, loss=float(loss.detach()), learning_rate=rate,
                                    correct=int((logits.argmax(1) == targets).sum()),
                                    count=len(targets), head_gradient_norm=gradient))
            if step % cfg["valid_every"] == 0 or step == cfg["steps"]:
                valid = dict(step=step, **evaluate(
                    model, data, data["selection"]["valid"], cfg["segment_len"]))
                validations.append(valid)
                print(activation, step, "valid", valid["correct"], "/", valid["count"],
                      "CE", round(valid["loss"], 6), flush=True)
                if (valid["correct"], -valid["loss"]) > (best["correct"], -best["loss"]):
                    best, best_state = valid, copy.deepcopy(model.state_dict())
        path = ROOT / cfg["output"] / f"{activation}-best.pt"
        torch.save(dict(model=best_state, model_config=model_config(activation),
                        speaker2id=data["mapping"]["speaker2id"],
                        data_year=2023, training_config=cfg, best_step=best["step"]), path)
        results[activation] = dict(best=best, validation=validations, train=train_trace,
                                   checkpoint=path.relative_to(ROOT).as_posix())
    write_json(ROOT / cfg["output"] / "training.json", results)
    return results

def load_best(arm):
    saved = torch.load(ROOT / arm["checkpoint"], map_location="cpu", weights_only=True)
    model = LocalConvSpeaker(**saved["model_config"]).eval()
    model.load_state_dict(saved["model"])
    return model

def compare_full_and_center(data, training):
    chosen = []
    for speaker in data["selection"]["selected_speakers"][:8]:
        rows = [r for r in data["selection"]["valid"] if r["speaker"] == speaker]
        chosen.append(min(rows, key=lambda r:r["mel_len"]))
    results = {}
    for activation, arm in training.items():
        model = load_best(arm)
        per_utterance = []
        for row in chosen:
            center = evaluate(model, data, [row], data["cfg"]["segment_len"], 1)
            full = evaluate(model, data, [row], None, 1)
            per_utterance.append(dict(**row,
                target=int(data["mapping"]["speaker2id"][row["speaker"]]),
                center_loss=center["loss"], full_loss=full["loss"],
                center_prediction=center["predictions"][0]["prediction"],
                full_prediction=full["predictions"][0]["prediction"]))
        results[activation] = per_utterance
    write_json(ROOT / data["cfg"]["output"] / "full-vs-center.json", results)
    return results

def predict_test(data, training):
    result = {}
    rows = data["selection"]["test"]
    for activation, arm in training.items():
        model = load_best(arm)
        predictions = []
        with torch.no_grad():
            for row in rows:
                (mels, lengths, _, _), _ = batch(data, [row], None)
                logits = model(mels, lengths)
                label = int(logits.argmax(1))
                predictions.append(dict(path=row["feature_path"], source_index=row["source_index"],
                    length=int(lengths[0]), prediction=label,
                    speaker=data["mapping"]["id2speaker"][str(label)]))
        path = ROOT / data["cfg"]["output"] / f"{activation}-eight-test-examples.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Id", "Category"])
            writer.writerows((r["path"], r["speaker"]) for r in predictions)
        result[activation] = dict(csv=path.relative_to(ROOT).as_posix(), rows=predictions)
    write_json(ROOT / data["cfg"]["output"] / "test-predictions.json", result)
    return result

def finish(cfg, audit, data, probe, training, full, predictions):
    result = dict(config=cfg, torch=str(torch.__version__), numpy=np.__version__,
                  audit=audit, selection=data["selection"], initial_probe=probe,
                  training=training, full_vs_center=full, test_predictions=predictions)
    write_json(ROOT / cfg["output"] / "results.json", result)
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--segment-len", type=int, default=128)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--output", default=default_config()["output"])
    args = parser.parse_args()
    cfg = default_config()
    cfg.update(segment_len=args.segment_len, steps=args.steps, output=args.output)
    definitions = source_definitions()
    audit = audit_data(cfg)
    data = prepare_data(cfg)
    schedule = make_schedule(data)
    state = make_initial_state(cfg, definitions)
    probe = probe_initial(data, schedule, state, definitions)
    training = train_arms(data, schedule, state, definitions)
    full = compare_full_and_center(data, training)
    predictions = predict_test(data, training)
    finish(cfg, audit, data, probe, training, full, predictions)

if __name__ == "__main__":
    main()
