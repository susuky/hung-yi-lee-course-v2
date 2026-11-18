"""2024 HW7: Marian token attribution on the official saved model.

The calculations mirror Inseq 0.5.0: probability target, embedding-gradient
L2 norm, L1 normalization over source tokens, and cross-attention averaged
over six layers and eight heads. Logit gradients and interventions are
additional experiments whose targets and prefixes are saved explicitly.
"""
from pathlib import Path
import json
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "sources/models/genai2024-hw7-opus-mt-zh-en"
DEFAULT = {
    "source_text": "我喜歡機器學習和人工智慧。",
    "focus_target": "machine",
    "num_beams": 6,
    "max_new_tokens": 32,
    "epsilon_values": [0.001, 0.01, 0.1, 0.5],
    "threads": 4,
}

def clean_token(token):
    return token.replace("▁", "")

def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def load_model(threads=4):
    torch.set_num_threads(threads)
    # SentencePiece's Windows file loader failed on this project's Chinese path.
    # Reading the same local bytes preserves the original tokenizer model.
    import sentencepiece as spm
    import transformers.models.marian.tokenization_marian as marian_tokenizer
    original_loader = marian_tokenizer.load_spm
    def load_bytes(filename, sp_model_kwargs=None):
        return spm.SentencePieceProcessor(
            model_proto=Path(filename).read_bytes(), **(sp_model_kwargs or {}))
    marian_tokenizer.load_spm = load_bytes
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    finally:
        marian_tokenizer.load_spm = original_loader
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float32,
        attn_implementation="eager").eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model

def scaled_embeddings(model, input_ids):
    encoder = model.model.encoder
    return (encoder.embed_tokens(input_ids) * encoder.embed_scale).detach()

def norm_column(gradient):
    magnitudes = gradient[0].norm(p=2, dim=-1)
    return magnitudes, magnitudes / magnitudes.sum()

def matrices(tokenizer, model, config):
    encoded = tokenizer(config["source_text"], return_tensors="pt")
    with torch.no_grad():
        sequence = model.generate(
            **encoded, do_sample=False, num_beams=config["num_beams"],
            max_new_tokens=config["max_new_tokens"])
    target_ids = sequence[:, 1:]
    embeddings = scaled_embeddings(model, encoded["input_ids"]).requires_grad_(True)
    result = model(
        inputs_embeds=embeddings, attention_mask=encoded["attention_mask"],
        decoder_input_ids=sequence[:, :-1], output_attentions=True, use_cache=False)
    chosen_logits = result.logits.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    probabilities = result.logits.softmax(-1).gather(
        -1, target_ids.unsqueeze(-1)).squeeze(-1)
    raw, saliency, logit_saliency = [], [], []
    for step in range(target_ids.shape[1]):
        grad = torch.autograd.grad(probabilities[0, step], embeddings, retain_graph=True)[0]
        magnitude, normalized = norm_column(grad)
        raw.append(magnitude.tolist())
        saliency.append(normalized.tolist())
        logit_grad = torch.autograd.grad(chosen_logits[0, step], embeddings, retain_graph=True)[0]
        logit_saliency.append(norm_column(logit_grad)[1].tolist())
    # [layers, heads, target positions, source positions]
    cross = torch.stack(result.cross_attentions)[:, 0].detach()
    source_ids = encoded["input_ids"][0].tolist()
    generated_ids = target_ids[0].tolist()
    return {
        "source_text": config["source_text"],
        "input_ids": source_ids,
        "source_tokens": tokenizer.convert_ids_to_tokens(source_ids),
        "target_ids": generated_ids,
        "target_tokens": tokenizer.convert_ids_to_tokens(generated_ids),
        "decoder_start_id": int(sequence[0, 0]),
        "generated_text": tokenizer.decode(sequence[0], skip_special_tokens=True),
        "probabilities": probabilities[0].detach().tolist(),
        "chosen_logits": chosen_logits[0].detach().tolist(),
        "saliency_raw_columns": raw,
        "saliency_raw_norm_sums": [sum(column) for column in raw],
        "saliency_columns": saliency,
        "logit_saliency_columns": logit_saliency,
        "attention_columns": cross.mean((0, 1)).tolist(),
        "cross_attention_shape": list(cross.shape),
        "cross_attention_by_layer_head": cross.tolist(),
    }

def focus_details(tokenizer, model, data, config):
    labels = [clean_token(token) for token in data["target_tokens"]]
    step = labels.index(config["focus_target"])
    target = data["target_ids"][step]
    source = torch.tensor([data["input_ids"]])
    prefix = torch.tensor([[data["decoder_start_id"]] + data["target_ids"][:step]])
    embedding = scaled_embeddings(model, source).requires_grad_(True)
    def score(embedded):
        output = model(inputs_embeds=embedded, attention_mask=torch.ones(embedded.shape[:2], dtype=torch.long),
                       decoder_input_ids=prefix, use_cache=False)
        return output.logits[0, -1].softmax(-1)[target]
    baseline = score(embedding)
    gradient = torch.autograd.grad(baseline, embedding)[0]
    norms = gradient[0].norm(dim=-1)
    position = int(norms.argmax())
    direction = torch.zeros_like(embedding)
    direction[0, position] = gradient[0, position] / norms[position]
    finite = []
    for epsilon in config["epsilon_values"]:
        with torch.no_grad():
            plus = float(score(embedding + epsilon * direction))
            minus = float(score(embedding - epsilon * direction))
        finite.append({
            "epsilon": epsilon, "probability_plus": plus, "probability_minus": minus,
            "actual_plus_change": plus - float(baseline.detach()),
            "linear_plus_change": epsilon * float(norms[position]),
            "central_difference": (plus - minus) / (2 * epsilon),
        })
    deletions = []
    for index, token_id in enumerate(data["input_ids"]):
        if token_id == tokenizer.eos_token_id:
            continue
        kept = data["input_ids"][:index] + data["input_ids"][index+1:]
        changed_ids = torch.tensor([kept])
        with torch.no_grad():
            output = model(input_ids=changed_ids, attention_mask=torch.ones_like(changed_ids),
                           decoder_input_ids=prefix, use_cache=False)
            after = float(output.logits[0, -1].softmax(-1)[target])
            generated = model.generate(
                input_ids=changed_ids, attention_mask=torch.ones_like(changed_ids),
                num_beams=config["num_beams"], do_sample=False,
                max_new_tokens=config["max_new_tokens"])
        deletions.append({
            "source_index": index, "removed_id": token_id,
            "removed_token": data["source_tokens"][index],
            "remaining_ids": kept,
            "display_text": tokenizer.decode(kept, skip_special_tokens=True),
            "fixed_prefix_probability": after,
            "drop": float(baseline.detach()) - after,
            "new_translation": tokenizer.decode(generated[0], skip_special_tokens=True),
        })
    return {
        "target_index": step, "target_id": target, "target_token": data["target_tokens"][step],
        "decoder_prefix_ids": prefix[0].tolist(),
        "decoder_prefix_text": tokenizer.decode(prefix[0], skip_special_tokens=True),
        "baseline_probability": float(baseline.detach()),
        "full_teacher_forcing_probability": data["probabilities"][step],
        "direction_source_index": position, "direction_source_token": data["source_tokens"][position],
        "probability_gradient_norm": float(norms[position]),
        "finite_differences": finite, "deletions": deletions,
    }

def original_comparison(data):
    original = json.loads((ROOT / "sources/data/genai2024-hw7-original-matrices.json").read_text(encoding="utf-8"))
    comparisons = {}
    for name, key in [("marian_saliency", "saliency_columns"), ("marian_attention", "attention_columns")]:
        table = next(row for row in original if row["name"] == name)["tables"][0]
        source_tokens = [row[0] for row in table[1:]]
        target_tokens = table[0][1:]
        aligned = (source_tokens == [clean_token(x) for x in data["source_tokens"]]
                   and target_tokens == [clean_token(x) for x in data["target_tokens"]])
        row = {"same_token_axes": aligned, "reference_precision": "3 decimals"}
        if aligned:
            differences = [abs(float(table[i+1][j+1]) - data[key][j][i])
                           for i in range(len(source_tokens)) for j in range(len(target_tokens))]
            row.update(max_absolute_difference=max(differences),
                       entries_compared=len(differences),
                       within_three_decimal_rounding=all(v <= 0.000501 for v in differences))
        comparisons[name] = row
    return comparisons

def run(config=None, output_dir=None):
    config = dict(DEFAULT if config is None else config)
    tokenizer, model = load_model(config["threads"])
    data = matrices(tokenizer, model, config)
    data["focus"] = focus_details(tokenizer, model, data, config)
    data["original_comparison"] = original_comparison(data)
    data["config"] = config
    data["model"] = "Helsinki-NLP/opus-mt-zh-en"
    data["model_path"] = str(MODEL.relative_to(ROOT))
    data["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    data["scope"] = {
        "saliency_target": "full-vocabulary probability of the observed next target token",
        "saliency_input": "scaled encoder embedding; L2 over embedding coordinates, L1 over source positions",
        "attention": "mean over all decoder cross-attention layers and heads",
        "deletion": "remove one original source token id, retain EOS; fixed decoder prefix for score; fresh generation separately",
    }
    if output_dir is not None:
        save_json(data, Path(output_dir) / "translation-results.json")
    return data
