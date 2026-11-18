"""本機文字替換實驗：固定資料與 WordNet 候選，比較兩種靜態排序。"""
from pathlib import Path
import argparse
import json
import time
import platform
import numpy as np
import torch
import nltk
import transformers
from nltk.corpus import wordnet as wn, stopwords
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForMaskedLM

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/nlp-attacks2022"
CLASSIFIER = ROOT / "sources/models/nlp-attacks2022-distilbert-sst2"
MLM = ROOT / "sources/models/nlp-attacks2022-bert-base-uncased"
DEFAULT = dict(seed=2022, threads=4, n_examples=64, max_edits=2,
               candidate_cap=8, max_length=128, batch_size=32,
               ranking="weighted")

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def coarse(tag):
    return {"J": "a", "N": "n", "V": "v", "R": "r"}.get(tag[:1])

def candidates_for(words, cap):
    tags = nltk.pos_tag(words)
    stop = set(stopwords.words("english"))
    positions = []
    for i, (word, tag) in enumerate(tags):
        pos = coarse(tag)
        if pos is None or not word.isalpha() or word.lower() in stop:
            continue
        pool = sorted({lem.name().lower() for syn in wn.synsets(word.lower(), pos=pos)
                       for lem in syn.lemmas()
                       if lem.name().isalpha() and lem.name().lower() != word.lower()
                       and lem.name().lower() not in stop})
        allowed = []
        for candidate in pool:
            replaced = words.copy()
            replaced[i] = candidate
            new_tag = nltk.pos_tag(replaced)[i][1]
            if coarse(new_tag) == pos:
                allowed.append(candidate)
        if allowed:
            positions.append(dict(position=i, word=word, tag=tag,
                                  coarse_pos=pos, before_cap=allowed, candidates=allowed[:cap]))
    return positions

class Predictor:
    def __init__(self, config):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            CLASSIFIER, local_files_only=True).eval()
        self.calls = []
    def predict(self, texts, purpose):
        outputs = []
        for start in range(0, len(texts), self.config["batch_size"]):
            batch = texts[start:start + self.config["batch_size"]]
            encoded = self.tokenizer(batch, padding=True, truncation=True,
                                     max_length=self.config["max_length"], return_tensors="pt")
            with torch.no_grad():
                logits = self.model(**encoded).logits
                probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
            outputs.extend(probabilities.tolist())
            self.calls.append(dict(purpose=purpose, count=len(batch),
                                   nonpad_tokens=encoded["attention_mask"].sum(1).tolist()))
        return np.asarray(outputs, dtype=float)

def attack_one(row, clean_probability, predictor, config):
    words = row["sentence"].split()
    text = " ".join(words)
    label = int(row["label"])
    record = dict(idx=int(row["idx"]), original_text=text, label=label,
                  clean_probabilities=clean_probability.tolist(),
                  clean_prediction=int(clean_probability.argmax()),
                  clean_correct=bool(clean_probability.argmax() == label),
                  words=words, positions=[], steps=[],
                  final_text=text, final_probabilities=clean_probability.tolist(),
                  final_prediction=int(clean_probability.argmax()), flipped=False)
    if not record["clean_correct"]:
        return record
    positions = candidates_for(words, config["candidate_cap"])
    masked = [" ".join(words[:i] + ["[UNK]"] + words[i+1:]) for i in range(len(words))]
    masked_probs = predictor.predict(masked, f"row{row['idx']}:saliency")
    saliency = clean_probability[label] - masked_probs[:, label]
    weights = np.exp(saliency - saliency.max())
    weights /= weights.sum()
    record["saliency"] = saliency.tolist()
    record["saliency_weights"] = weights.tolist()
    record["unknown_probabilities"] = masked_probs.tolist()
    trial_texts, mapping = [], []
    for position_index, item in enumerate(positions):
        i = item["position"]
        for candidate in item["candidates"]:
            trial_texts.append(" ".join(words[:i] + [candidate] + words[i+1:]))
            mapping.append((position_index, candidate))
        item["candidate_results"] = []
    trial_probs = predictor.predict(trial_texts, f"row{row['idx']}:candidates")
    for (position_index, candidate), prob in zip(mapping, trial_probs):
        positions[position_index]["candidate_results"].append(
            dict(candidate=candidate, probabilities=prob.tolist(),
                 drop=float(clean_probability[label] - prob[label])))
    for item in positions:
        # Max drop; stable alphabetic tie choice follows saved candidate order.
        best = max(item["candidate_results"], key=lambda x: x["drop"])
        i = item["position"]
        item.update(best=best, saliency=float(saliency[i]), weight=float(weights[i]),
                    weighted_score=float(weights[i] * best["drop"]))
        item["ranking_score"] = item["weighted_score"] if config["ranking"] == "weighted" else item["saliency"]
    positions.sort(key=lambda item: (-item["ranking_score"], item["position"]))
    record["positions"] = positions
    current = words.copy()
    for item in positions[:config["max_edits"]]:
        i, replacement = item["position"], item["best"]["candidate"]
        current[i] = replacement
        sentence = " ".join(current)
        probability = predictor.predict([sentence], f"row{row['idx']}:step")[0]
        step = dict(edit=len(record["steps"]) + 1, position=i, before=words[i],
                    after=replacement, ranking_score=item["ranking_score"], text=sentence,
                    probabilities=probability.tolist(), prediction=int(probability.argmax()))
        record["steps"].append(step)
        record.update(final_text=sentence, final_probabilities=probability.tolist(),
                      final_prediction=int(probability.argmax()),
                      flipped=bool(probability.argmax() != label))
        if record["flipped"]:
            break
    return record

def gradient_and_mlm(predictor):
    tok, model = predictor.tokenizer, predictor.model
    sentence = "I highly recommend it."
    inputs = tok(sentence, return_tensors="pt")
    tokens = tok.convert_ids_to_tokens(inputs["input_ids"][0])
    position = tokens.index("recommend")
    emb = model.get_input_embeddings()(inputs["input_ids"]).detach().requires_grad_(True)
    logits = model(inputs_embeds=emb, attention_mask=inputs["attention_mask"]).logits
    target = torch.tensor([1])
    loss = torch.nn.functional.cross_entropy(logits, target)
    gradient, = torch.autograd.grad(loss, emb)
    baseline = float(loss.detach())
    rows = []
    for candidate in ["recommend", "enjoy", "doubt", "appreciate", "prefer", "hate"]:
        ids = tok(candidate, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError(f"Gradient example requires one token: {candidate}")
        new_vector = model.get_input_embeddings().weight[ids[0]].detach()
        delta = new_vector - emb[0, position].detach()
        estimate = float(torch.dot(gradient[0, position].detach(), delta))
        curve = []
        with torch.no_grad():
            for t in [0.0, 0.1, 0.25, 0.5, 1.0]:
                probe = emb.detach().clone()
                probe[0, position] += t * delta
                z = model(inputs_embeds=probe, attention_mask=inputs["attention_mask"]).logits
                actual = float(torch.nn.functional.cross_entropy(z, target))
                curve.append(dict(t=t, actual_loss=actual, linear_loss=baseline+t*estimate))
        rows.append(dict(candidate=candidate, candidate_id=ids[0], gradient_dot_delta=estimate,
                         exact_loss_change=curve[-1]["actual_loss"]-baseline, curve=curve))
    grad_result = dict(sentence=sentence, target_label=1, tokens=tokens, position=position,
                       baseline_loss=baseline, gradient_norm=float(gradient[0, position].norm()),
                       candidates=rows)
    mlm_tok = AutoTokenizer.from_pretrained(MLM, local_files_only=True)
    mlm_model = AutoModelForMaskedLM.from_pretrained(MLM, local_files_only=True).eval()
    mlm_inputs = mlm_tok(sentence, return_tensors="pt")
    mlm_tokens = mlm_tok.convert_ids_to_tokens(mlm_inputs["input_ids"][0])
    at = mlm_tokens.index("recommend")
    versions = {}
    for kind in ["masked", "unmasked"]:
        ids = mlm_inputs["input_ids"].clone()
        if kind == "masked":
            ids[0, at] = mlm_tok.mask_token_id
        with torch.no_grad():
            logits = mlm_model(input_ids=ids, attention_mask=mlm_inputs["attention_mask"]).logits[0, at]
            probabilities = torch.softmax(logits, -1)
            scores, indices = torch.topk(probabilities, 10)
        choices = []
        texts = []
        for score, index in zip(scores.tolist(), indices.tolist()):
            word = mlm_tok.convert_ids_to_tokens(index)
            texts.append(f"I highly {word} it.")
            choices.append(dict(token=word, token_id=index, probability=score))
        predictions = predictor.predict(texts, f"MLM:{kind}:candidate_sentiment")
        for choice, p in zip(choices, predictions):
            choice["sentiment_probabilities"] = p.tolist()
        versions[kind] = dict(input_tokens=mlm_tok.convert_ids_to_tokens(ids[0]), top10=choices,
                              top10_mass=float(scores.sum()))
    del mlm_model
    tokenization = []
    for word in ["recommend", "recommended", "recommendation", "inordinately", "dexterous", "dextrous", "lazy", "faineant", "short", "light", "movie", "pic"]:
        word_ids = tok(word, add_special_tokens=False)["input_ids"]
        tokenization.append(dict(word=word, ids=word_ids, tokens=tok.convert_ids_to_tokens(word_ids)))
    return dict(gradient=grad_result, mlm=dict(sentence=sentence, position=at, versions=versions),
                tokenization=tokenization,
                probe_forward_counts=dict(classifier_gradient=1, classifier_interpolation=30, mlm=2))

def run(output, **overrides):
    config = dict(DEFAULT)
    config.update(overrides)
    if config["ranking"] not in {"weighted", "saliency"}:
        raise ValueError("ranking must be weighted or saliency")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    nltk.data.path.insert(0, str(DATA/"nltk_data"))
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    records = json.loads((DATA/"selected-validation-64.json").read_text(encoding="utf-8"))[:config["n_examples"]]
    start = time.perf_counter()
    predictor = Predictor(config)
    texts = [" ".join(row["sentence"].split()) for row in records]
    token_lengths = [len(predictor.tokenizer(x)["input_ids"]) for x in texts]
    if max(token_lengths) > config["max_length"]:
        raise ValueError("Selected examples exceed max_length; increase it to retain all words.")
    clean = predictor.predict(texts, "clean")
    examples = []
    for row, prob in zip(records, clean):
        example = attack_one(row, prob, predictor, config)
        examples.append(example)
        print(json.dumps(dict(idx=row["idx"], clean=example["clean_correct"],
                              flip=example["flipped"], edits=len(example["steps"])), ensure_ascii=False), flush=True)
    write_json(output/"examples.json", examples)
    probes = gradient_and_mlm(predictor)
    write_json(output/"probes.json", probes)
    correct = sum(x["clean_correct"] for x in examples)
    flipped = sum(x["flipped"] for x in examples)
    final_correct = sum(x["final_prediction"] == x["label"] for x in examples)
    summary = dict(n=len(examples), clean_correct=correct, attempted=correct, raw_flips=flipped,
                   conditional_flip_rate=flipped/correct if correct else None,
                   final_correct=final_correct, final_accuracy=final_correct/len(examples),
                   candidate_positions=sum(len(x["positions"]) for x in examples),
                   candidate_sentences=sum(len(p["candidate_results"]) for x in examples for p in x["positions"]),
                   substitutions=sum(len(x["steps"]) for x in examples),
                   fresh_classifier_batches=len(predictor.calls),
                   fresh_classifier_sentences=sum(x["count"] for x in predictor.calls),
                   max_original_token_length=max(token_lengths),
                   classifier_probe_forwards=31, mlm_probe_forwards=2,
                   fresh_classifier_forwards_total=len(predictor.calls)+31,
                   fresh_model_forwards_total=len(predictor.calls)+33)
    results = dict(config=config, dataset="SST-2 validation first 64 saved rows",
                   indices=[int(x["idx"]) for x in records], summary=summary,
                   examples_path="examples.json", probes_path="probes.json",
                   elapsed_seconds=time.perf_counter()-start,
                   versions=dict(python=platform.python_version(), torch=torch.__version__,
                                 nltk=nltk.__version__, transformers=transformers.__version__))
    write_json(output/"model-calls.json", predictor.calls)
    write_json(output/"results.json", results)
    print(json.dumps(results, ensure_ascii=False), flush=True)
    return results, examples, probes

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"experiments/output/nlp-attacks2022/default")
    parser.add_argument("--ranking", choices=["weighted", "saliency"], default="weighted")
    args = parser.parse_args()
    run(args.output, ranking=args.ranking)
