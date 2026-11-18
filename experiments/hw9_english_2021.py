# ML2021 HW9 English companion. Run from the repository root.

# %%
from pathlib import Path
import sys, json, platform
import numpy as np
import torch
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image as DisplayImage, display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "sources/code/ml2021-hw09.ipynb").exists())
sys.path.insert(0, str(ROOT / "experiments"))
from explainable_ai_workshop import load_official_classifier, load_rgb

torch.set_num_threads(2)
torch.manual_seed(16)
np.random.seed(16)
IMAGE_INDEX = 0
TARGET_CLASS = 5
BERT_LAYER = 3
BERT_HEAD = 3
MASK_SENTENCES = ["我今天喝了一杯[MASK]。", "我今天吃了一碗[MASK]。"]
OUT = ROOT / "experiments/output/hw9-english-2021"
FIG = ROOT / "assets/experiments/hw9-english-2021"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
results = {"environment": {"python": platform.python_version(), "torch": torch.__version__},
           "config": {"image_index": IMAGE_INDEX, "target_class": TARGET_CLASS,
                      "bert_layer": BERT_LAYER, "bert_head": BERT_HEAD,
                      "mask_sentences": MASK_SENTENCES}}
print(results["config"])


# %%
original_names = ["8_6.jpg", "6_8.jpg", "8_7.jpg", "8_5.jpg", "3_0.jpg",
                  "1_2.jpg", "5_4.jpg", "9_9.jpg", "1_1.jpg", "2_3.jpg"]
def original_sort_key(name):
    return int(name.replace(".jpg", "")) + 1000000 * int(name.split("_")[0])
ordered_names = sorted(original_names, key=original_sort_key)
results["image_order"] = [
    {"image_id": i, "filename": name, "label": int(name.split("_")[0]),
     "sort_key": original_sort_key(name)}
    for i, name in enumerate(ordered_names)]
print(json.dumps(results["image_order"], ensure_ascii=False, indent=2))


# %%
toy_hwc = torch.arange(12).reshape(1, 2, 2, 3)
toy_nchw = toy_hwc.permute(0, 3, 1, 2)
toy_reshaped = toy_hwc.reshape(1, 3, 2, 2)
results["toy_layout"] = {
    "hwc": toy_hwc.tolist(),
    "permuted_red": toy_nchw[0, 0].tolist(),
    "reshaped_red": toy_reshaped[0, 0].tolist(),
    "roundtrip_equal": bool(torch.equal(toy_nchw.permute(0, 2, 3, 1), toy_hwc))}
print(json.dumps(results["toy_layout"], indent=2))


# %%
image_paths = [
    "sources/data/ml2021-hw09/hw3-validation/01-1_0.jpg",
    "sources/data/ml2021-hw09/hw3-validation/06-6_0.jpg",
    "sources/data/ml2021-hw09/hw3-validation/08-8_0.jpg"]
classifier, epoch = load_official_classifier()
x = load_rgb(ROOT / image_paths[IMAGE_INDEX])
bhwc = x.permute(0, 2, 3, 1).numpy()

def predict_logits(array_bhwc):
    batch = torch.as_tensor(array_bhwc, dtype=torch.float32).permute(0, 3, 1, 2)
    with torch.no_grad():
        return classifier(batch).numpy()

with torch.no_grad():
    direct = classifier(x)
    wrong_layout = classifier(torch.as_tensor(bhwc.copy()).reshape(x.shape))
adapter_logits = predict_logits(bhwc)
adapter_probabilities = torch.from_numpy(adapter_logits).softmax(-1)
results["adapter"] = {
    "image": image_paths[IMAGE_INDEX], "epoch": epoch, "nchw": list(x.shape),
    "bhwc": list(bhwc.shape), "logits": adapter_logits[0].tolist(),
    "probabilities": adapter_probabilities[0].tolist(),
    "direct_adapter_max_difference": float(np.max(np.abs(direct.numpy() - adapter_logits))),
    "probability_sum": float(adapter_probabilities.sum()),
    "predicted_class": int(direct.argmax(-1)),
    "wrong_reshape_predicted_class": int(wrong_layout.argmax(-1)),
    "wrong_reshape_logit_max_difference": float((direct - wrong_layout).abs().max())}
print(json.dumps(results["adapter"], ensure_ascii=False, indent=2))


# %%
def ce_input_grad(batch):
    z = batch.detach().clone().requires_grad_(True)
    labels = torch.full((len(z),), TARGET_CLASS, dtype=torch.long)
    loss = F.cross_entropy(classifier(z), labels, reduction="mean")
    grad, = torch.autograd.grad(loss, z)
    return float(loss.detach()), grad.detach()

loss_one, grad_one = ce_input_grad(x)
loss_two, grad_two = ce_input_grad(x.repeat(2, 1, 1, 1))
def display_saliency(grad):
    scalar_map = grad.abs().amax(dim=1)
    low = scalar_map.amin(dim=(1, 2), keepdim=True)
    high = scalar_map.amax(dim=(1, 2), keepdim=True)
    return (scalar_map - low) / (high - low)
saliency_one = display_saliency(grad_one)
saliency_two = display_saliency(grad_two)
results["batch_gradient"] = {
    "target_class": TARGET_CLASS, "loss_single": loss_one, "loss_duplicate_batch": loss_two,
    "single_max_abs_gradient": float(grad_one.abs().max()),
    "duplicate_max_abs_gradient": float(grad_two[0].abs().max()),
    "twice_duplicate_vs_single_max_difference": float((2 * grad_two[0] - grad_one[0]).abs().max()),
    "normalized_map_max_difference": float((saliency_two[0] - saliency_one[0]).abs().max())}
print(json.dumps(results["batch_gradient"], indent=2))


# %%
captured = {}
handles = []
for index in [6, 23]:
    def capture(_module, _inputs, output, index=index):
        captured[index] = output.detach()
    handles.append(classifier.cnn[index].register_forward_hook(capture))
with torch.no_grad():
    classifier(x)
for handle in handles:
    handle.remove()
results["hooks"] = [
    {"module_index": i, "module": str(classifier.cnn[i]),
     "shape": list(captured[i].shape), "channel0_min": float(captured[i][0, 0].min()),
     "channel0_max": float(captured[i][0, 0].max())}
    for i in [6, 23]]
print(json.dumps(results["hooks"], indent=2))


# %%
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), constrained_layout=True)
axes[0].imshow(x[0].permute(1, 2, 0))
axes[0].set_title("Input: HW3 validation")
axes[1].imshow(saliency_one[0], cmap="hot", vmin=0, vmax=1)
axes[1].set_title("CE mean, batch = 1")
axes[2].imshow(saliency_two[0], cmap="hot", vmin=0, vmax=1)
axes[2].set_title("CE mean, batch = 2")
for ax in axes:
    ax.axis("off")
saliency_path = FIG / "batch-gradient.png"
fig.savefig(saliency_path, dpi=140)
plt.close(fig)
display(DisplayImage(filename=str(saliency_path)))


# %%
import transformers
from transformers import BertTokenizerFast, BertForMaskedLM
bert_dir = ROOT / "sources/code/ml2021-hw09-bert-base-chinese"
tokenizer = BertTokenizerFast.from_pretrained(bert_dir, local_files_only=True)
masked_model, loading_info = BertForMaskedLM.from_pretrained(
    bert_dir, local_files_only=True, attn_implementation="eager", output_loading_info=True)
masked_model.eval()
masked_model.requires_grad_(False)
results["environment"]["transformers"] = transformers.__version__
results["mlm_loading"] = {
    "model": "google-bert/bert-base-chinese",
    "hidden_size": masked_model.config.hidden_size, "vocab_size": masked_model.config.vocab_size,
    "missing_keys": loading_info["missing_keys"],
    "unexpected_keys": loading_info["unexpected_keys"]}
print(json.dumps(results["mlm_loading"], ensure_ascii=False, indent=2))


# %%
encoded = tokenizer(MASK_SENTENCES, padding=True, return_tensors="pt")
with torch.no_grad():
    bert_out = masked_model(**encoded, output_hidden_states=True, output_attentions=True)
mask_positions = [torch.where(row == tokenizer.mask_token_id)[0].item()
                  for row in encoded["input_ids"]]
token_rows = [tokenizer.convert_ids_to_tokens(row.tolist()) for row in encoded["input_ids"]]
results["bert_shapes"] = {
    "tokens": token_rows, "mask_positions": mask_positions,
    "input_ids": list(encoded["input_ids"].shape), "logits": list(bert_out.logits.shape),
    "hidden_state_count": len(bert_out.hidden_states),
    "one_hidden_state": list(bert_out.hidden_states[-1].shape),
    "attention_layer_count": len(bert_out.attentions),
    "one_attention_layer": list(bert_out.attentions[0].shape)}
print(json.dumps(results["bert_shapes"], ensure_ascii=False, indent=2))


# %%
head = masked_model.cls.predictions
with torch.no_grad():
    hidden = bert_out.hidden_states[-1]
    dense = head.transform.dense(hidden)
    activated = head.transform.transform_act_fn(dense)
    normalized = head.transform.LayerNorm(activated)
    manual_logits = head.decoder(normalized)
results["mlm_head"] = {
    "hidden_shape": list(hidden.shape), "dense_shape": list(dense.shape),
    "normalized_shape": list(normalized.shape),
    "decoder_weight_shape": list(head.decoder.weight.shape),
    "decoder_bias_shape": list(head.decoder.bias.shape),
    "output_shape": list(manual_logits.shape),
    "manual_vs_forward_max_difference": float((manual_logits - bert_out.logits).abs().max()),
    "decoder_tied_to_input_embeddings": bool(
        head.decoder.weight.data_ptr() == masked_model.bert.embeddings.word_embeddings.weight.data_ptr())}
print(json.dumps(results["mlm_head"], indent=2))


# %%
mask_results = []
for row, pos in enumerate(mask_positions):
    logits = bert_out.logits[row, pos]
    probabilities = logits.softmax(-1)
    values, ids = probabilities.topk(5)
    candidates = [{"token_id": int(i), "token": tokenizer.convert_ids_to_tokens(int(i)),
                   "logit": float(logits[i]), "probability": float(p)}
                  for p, i in zip(values, ids)]
    mask_results.append({
        "sentence": MASK_SENTENCES[row], "mask_position": pos,
        "probability_sum": float(probabilities.sum()),
        "top5_probability_sum": float(values.sum()), "top5": candidates})
results["mask_predictions"] = mask_results
print(json.dumps(mask_results, ensure_ascii=False, indent=2))


# %%
attention = bert_out.attentions[BERT_LAYER - 1][:, BERT_HEAD - 1]
attention_results = []
for row, pos in enumerate(mask_positions):
    weights = attention[row, pos]
    values, ids = weights.topk(5)
    attention_results.append({
        "sentence": MASK_SENTENCES[row], "query_position": pos,
        "layer": BERT_LAYER, "head": BERT_HEAD, "row_sum": float(weights.sum()),
        "top5_keys": [{"position": int(i), "token": token_rows[row][int(i)], "weight": float(w)}
                      for w, i in zip(values, ids)]})
results["mask_attention"] = attention_results
print(json.dumps(attention_results, ensure_ascii=False, indent=2))


# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
for row, prediction in enumerate(mask_results):
    labels = [c["token"] for c in prediction["top5"]]
    values = [c["probability"] for c in prediction["top5"]]
    axes[row, 0].barh(labels[::-1], values[::-1], color="#267b73")
    axes[row, 0].set_xlim(0, 1)
    axes[row, 0].set_xlabel("全詞表 softmax 機率")
    axes[row, 0].set_title(prediction["sentence"])
    weights = attention[row, mask_positions[row]].numpy()
    axes[row, 1].bar(np.arange(len(weights)), weights, color="#6d5fa4")
    axes[row, 1].set_xticks(np.arange(len(weights)), token_rows[row], rotation=50)
    axes[row, 1].set_ylim(0, 1)
    axes[row, 1].set_ylabel("attention weight")
    axes[row, 1].set_title(f"Layer {BERT_LAYER}, head {BERT_HEAD}: [MASK] → key")
mask_path = FIG / "mask-prediction-and-attention.png"
fig.savefig(mask_path, dpi=140)
plt.close(fig)
display(DisplayImage(filename=str(mask_path)))


# %%
results["figures"] = [
    str(saliency_path.relative_to(ROOT)).replace("\\", "/"),
    str(mask_path.relative_to(ROOT)).replace("\\", "/")]
result_path = OUT / "results.json"
result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(result_path.relative_to(ROOT))
