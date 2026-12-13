"""ML2021 HW4 English: the same code cells as the follow-along notebook.
Run from the project root with the CPU PyTorch environment.
"""

# %%
from pathlib import Path
import sys, json, math, random, csv
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path.cwd()
if ROOT.name in {"notebooks", "experiments"}:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "experiments"))
from speaker_identification_workshop import (
    MINI, original_definitions, records_from_metadata,
    SpeakerDataset, collate_speakers, MaskedClassifier,
)

SEGMENT_LEN = 128
D_MODEL = 80
TRAIN_STEPS = 6
WARMUP_STEPS = 2
SEED = 2021
torch.set_num_threads(2)
random.seed(SEED)
torch.manual_seed(SEED)
OUT = ROOT / "experiments/output/speaker-hw4-english-2021"
OUT.mkdir(parents=True, exist_ok=True)
results = {"torch": torch.__version__, "device": "cpu",
           "segment_len": SEGMENT_LEN, "d_model": D_MODEL,
           "train_steps": TRAIN_STEPS, "seed": SEED}
print(results)

# %%
mapping = json.loads((MINI / "mapping.json").read_text(encoding="utf-8"))
all_records = records_from_metadata(MINI)
available = {p.name for p in MINI.glob("*.pt")}
selected = sorted(
    [r for r in all_records if r["feature_path"] in available],
    key=lambda r: r["mel_len"],
)
official, official_cells = original_definitions()
original_dataset = official["myDataset"](str(MINI), segment_len=SEGMENT_LEN)
indices = [next(i for i, r in enumerate(all_records)
                if r["feature_path"] == chosen["feature_path"])
           for chosen in selected]
random.seed(SEED)
original_items = [original_dataset[i] for i in indices]
dataset_rows = []
for record, index, (mel, target) in zip(selected, indices, original_items):
    dataset_rows.append({
        "index": index, "path": record["feature_path"],
        "speaker": record["speaker"], "raw_frames": record["mel_len"],
        "class_id": target.item(), "after_crop": list(mel.shape),
        "target_shape": list(target.shape), "target_dtype": str(target.dtype),
    })
results["dataset"] = {"total": len(original_dataset), "rows": dataset_rows}
print(json.dumps(results["dataset"], ensure_ascii=False, indent=2))

# %%
original_mels, original_labels = official["collate_batch"](original_items)
dataset = SpeakerDataset(MINI, selected, mapping["speaker2id"],
                         segment_len=SEGMENT_LEN, crop="center")
mels, lengths, labels, paths = collate_speakers([dataset[i] for i in range(len(dataset))])
results["batch"] = {
    "official_mels": list(original_mels.shape),
    "official_labels": original_labels.tolist(),
    "official_label_shape": list(original_labels.shape),
    "mels": list(mels.shape), "lengths": lengths.tolist(),
    "labels": labels.tolist(), "label_dtype": str(labels.dtype),
    "center_starts": [max(0, (r["mel_len"] - SEGMENT_LEN) // 2) for r in selected],
    "padding_frames": int(mels.shape[1] * len(lengths) - lengths.sum()),
}
print(json.dumps(results["batch"], ensure_ascii=False, indent=2))
if results["batch"]["padding_frames"]:
    print("第一句補齊區第一個值：", mels[0, lengths[0], 0].item())

# %%
attention_rows = [
    {"frames": t, "score_elements": 2 * 2 * t * t,
     "float32_mib": 2 * 2 * t * t * 4 / 1024**2}
    for t in [64, 128, 256]
]
results["attention_size"] = attention_rows
for row in attention_rows:
    print(row)

# %%
x = torch.arange(12).reshape(2, 3, 2)
permuted = x.permute(1, 0, 2)
reshaped = x.reshape(3, 2, 2)
results["axis"] = {
    "input": x.tolist(), "permuted": permuted.tolist(),
    "reshaped": reshaped.tolist(),
    "x_1_0_0": x[1, 0, 0].item(),
    "permuted_0_1_0": permuted[0, 1, 0].item(),
    "reshaped_0_1_0": reshaped[0, 1, 0].item(),
}
print("x =", x.tolist())
print("permute 第一個時間點 =", permuted[0].tolist())
print("reshape 第一個切面 =", reshaped[0].tolist())
print("同一個元素：", results["axis"]["x_1_0_0"],
      results["axis"]["permuted_0_1_0"], results["axis"]["reshaped_0_1_0"])

# %%
torch.manual_seed(SEED)
model = MaskedClassifier(d_model=D_MODEL, n_spks=600, nhead=2, dropout=0.1)
model.eval()
shape_trace = []
def record_shape(name):
    def hook(module, args, output):
        shape_trace.append({"module": name, "input": list(args[0].shape),
                            "output": list(output.shape)})
    return hook
hooks = [getattr(model, name).register_forward_hook(record_shape(name))
         for name in ["prenet", "encoder_layer", "pred_layer"]]
with torch.no_grad():
    logits = model(mels, lengths)
for handle in hooks:
    handle.remove()
results["shape_trace"] = shape_trace
print(json.dumps(shape_trace, indent=2))
print("final logits =", tuple(logits.shape))

# %%
def parameter_count(module):
    return sum(p.numel() for p in module.parameters())

parameter_rows = []
for width, heads in [(80, 2), (80, 1), (40, 2)]:
    candidate = MaskedClassifier(d_model=width, n_spks=600, nhead=heads)
    parameter_rows.append({"d_model": width, "heads": heads,
                           "parameters": parameter_count(candidate),
                           "attention_parameters": parameter_count(candidate.encoder_layer.self_attn)})
base = MaskedClassifier(d_model=80, n_spks=600, nhead=2)
body_count = parameter_count(base) - parameter_count(base.pred_layer)
plain_head = nn.Linear(80, 600)
statistics_head = nn.Sequential(nn.Linear(160, 80), nn.ReLU(), nn.Linear(80, 600))
results["parameters"] = {
    "models": parameter_rows, "plain_linear_head": body_count + parameter_count(plain_head),
    "statistics_head": body_count + parameter_count(statistics_head),
}
print(json.dumps(results["parameters"], indent=2))

# %%
toy_logits = torch.tensor([[2., 1., 0.], [0., 2., 1.]], dtype=torch.float64,
                          requires_grad=True)
toy_targets = torch.tensor([0, 2])
probabilities = toy_logits.softmax(dim=1)
individual_losses = F.cross_entropy(toy_logits, toy_targets, reduction="none")
loss = individual_losses.mean()
loss.backward()
manual_gradient = (probabilities.detach() - F.one_hot(toy_targets, 3)) / len(toy_targets)
predicted = toy_logits.argmax(dim=1)
results["cross_entropy"] = {
    "probabilities": probabilities.detach().tolist(),
    "per_sample_loss": individual_losses.detach().tolist(),
    "mean_loss": loss.item(), "predictions": predicted.tolist(),
    "accuracy": (predicted == toy_targets).double().mean().item(),
    "gradient": toy_logits.grad.tolist(),
    "manual_gradient_max_difference": (manual_gradient - toy_logits.grad).abs().max().item(),
}
print(json.dumps(results["cross_entropy"], indent=2))

# %%
toy_frames = torch.tensor([[[1., 0.], [3., 2.], [-20., -20.]],
                           [[0., 0.], [4., 2.], [-20., -20.]]])
toy_lengths = torch.tensor([2, 2])
valid = (torch.arange(toy_frames.shape[1])[None, :] < toy_lengths[:, None]).unsqueeze(-1)
count = toy_lengths[:, None]
means = (toy_frames * valid).sum(dim=1) / count
variances = (((toy_frames - means[:, None, :]) ** 2) * valid).sum(dim=1) / count
stds = variances.sqrt()
statistics = torch.cat([means, stds], dim=1)
results["statistics_pooling"] = {
    "means": means.tolist(), "stds": stds.tolist(), "concatenated": statistics.tolist(),
    "torch_std_valid_frames": torch.stack([row[:2].std(dim=0, correction=0)
                                          for row in toy_frames]).tolist(),
}
print(json.dumps(results["statistics_pooling"], indent=2))

# %%
mode_rows = []
for training, grad_enabled in [(True, True), (True, False), (False, True), (False, False)]:
    model.train(training)
    with torch.set_grad_enabled(grad_enabled):
        torch.manual_seed(31)
        first = model(mels, lengths)
        torch.manual_seed(32)
        second = model(mels, lengths)
    mode_rows.append({
        "mode": "train" if training else "eval", "grad_enabled": grad_enabled,
        "output_requires_grad": first.requires_grad,
        "different_seed_max_difference": (first.detach() - second.detach()).abs().max().item(),
    })
results["modes"] = mode_rows
print(json.dumps(mode_rows, indent=2))

# %%
small_loader = DataLoader(list(range(5)), batch_size=2, shuffle=False, drop_last=True)
iterator = iter(small_loader)
pass_number = 1
iterator_rows = []
for step in range(1, 7):
    try:
        batch = next(iterator)
    except StopIteration:
        pass_number += 1
        iterator = iter(small_loader)
        batch = next(iterator)
    iterator_rows.append({"step": step, "pass": pass_number, "indices": batch.tolist()})
official_train_size = int(69438 * 0.9)
batches_per_pass = official_train_size // 32
results["iterator"] = {
    "toy_steps": iterator_rows, "official_train_size": official_train_size,
    "official_batches_per_pass": batches_per_pass, "official_tail": official_train_size % 32,
    "70000_steps": {"complete_passes": 70000 // batches_per_pass,
                    "next_pass_batches": 70000 % batches_per_pass},
}
print(json.dumps(results["iterator"], indent=2))

# %%
torch.manual_seed(SEED)
model = MaskedClassifier(d_model=D_MODEL, n_spks=600, nhead=2, dropout=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = official["get_cosine_schedule_with_warmup"](
    optimizer, num_warmup_steps=WARMUP_STEPS, num_training_steps=TRAIN_STEPS,
)
optimizer.zero_grad()
update_rows = []
model.eval()
with torch.no_grad():
    initial_eval_loss = F.cross_entropy(model(mels, lengths), labels).item()
model.train()
for step in range(1, TRAIN_STEPS + 1):
    lr_used = optimizer.param_groups[0]["lr"]
    before = model.prenet.weight.detach().clone()
    train_logits = model(mels, lengths)
    train_loss = F.cross_entropy(train_logits, labels)
    train_loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    model.eval()
    with torch.no_grad():
        fixed_loss = F.cross_entropy(model(mels, lengths), labels).item()
    model.train()
    update_rows.append({
        "step": step, "lr_used": lr_used, "next_lr": optimizer.param_groups[0]["lr"],
        "train_loss": train_loss.item(), "fixed_pair_eval_loss": fixed_loss,
        "prenet_max_weight_change": (model.prenet.weight.detach() - before).abs().max().item(),
    })
results["updates"] = {"initial_fixed_pair_eval_loss": initial_eval_loss, "rows": update_rows}
print(json.dumps(results["updates"], indent=2))

# %%
checkpoint_path = OUT / "pair-model.pt"
torch.save({"model": model.state_dict(), "d_model": D_MODEL, "n_spks": 600,
            "nhead": 2, "dropout": 0.1}, checkpoint_path)
saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
restored = MaskedClassifier(d_model=saved["d_model"], n_spks=saved["n_spks"],
                            nhead=saved["nhead"], dropout=saved["dropout"])
restored.load_state_dict(saved["model"])
restored.eval()
model.eval()
with torch.no_grad():
    reload_difference = (restored(mels, lengths) - model(mels, lengths)).abs().max().item()
inference_rows = []
csv_rows = [["Id", "Category"]]
with torch.no_grad():
    for record in selected:
        whole = torch.load(MINI / record["feature_path"], map_location="cpu",
                           weights_only=True).float()
        scores = restored(whole[None], torch.tensor([len(whole)]))
        class_id = scores.argmax(dim=1).item()
        speaker_name = mapping["id2speaker"][str(class_id)]
        inference_rows.append({"path": record["feature_path"], "frames": len(whole),
                               "logits_shape": list(scores.shape), "class_id": class_id,
                               "speaker": speaker_name})
        csv_rows.append([record["feature_path"], speaker_name])
csv_path = OUT / "pair-predictions.csv"
with csv_path.open("w", encoding="utf-8", newline="") as handle:
    csv.writer(handle).writerows(csv_rows)
results["inference"] = {"reload_max_difference": reload_difference, "rows": inference_rows,
                        "csv": str(csv_path.relative_to(ROOT))}
print(json.dumps(results["inference"], ensure_ascii=False, indent=2))
print(csv_path.read_text(encoding="utf-8"))

# %%
result_path = OUT / "results.json"
result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果：", result_path.relative_to(ROOT))
print("模型：", checkpoint_path.relative_to(ROOT))
print("CSV：", csv_path.relative_to(ROOT))
