"""MultiBERT 2020: frozen real encoder, English POS, language probes and sentence retrieval.

Data: UD v2.5 (English EWT/German GSD/Traditional Chinese GSD);
LASER Tatoeba v1 German-English.  All selections and training budgets are fixed.
Run from the repository root with .qa/torch-env/Scripts/python.exe.
"""
from pathlib import Path
import csv
import json
import math
import time

import numpy as np
import torch
from torch import nn
from transformers import BertModel, BertTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/multilingual-bert-2020"
ASSETS = ROOT / "assets/experiments/multilingual-bert-2020"
MODEL_DIR = ROOT / "sources/models/multibert2020-cased"
UD_DIR = ROOT / "sources/datasets/multibert2020-ud25"
TAT_DIR = ROOT / "sources/datasets/multibert2020-tatoeba-v1"
SEED = 2020
LAYERS = [0, 6, 8, 12]
POS_LAYERS = [0, 6, 12]
UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN",
        "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]
UD_COUNTS = {"en": {"train": 240, "dev": 60, "test": 80},
             "de": {"train": 120, "dev": 0, "test": 80},
             "zh": {"train": 120, "dev": 0, "test": 80}}
POS_STEPS = 500
LANG_STEPS = 400
POS_ALPHA = [-1.0, 0.0, 0.5, 1.0, 2.0]
RETRIEVAL_CALIBRATION = 128
RETRIEVAL_TEST = 128
RIDGE_LAMBDA = 1.0
torch.set_num_threads(2)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def tokenizer():
    # Same public vocabulary and cased tokenizer setting; build WordPiece directly.
    return BertTokenizerFast(vocab_file=str(MODEL_DIR / "vocab.txt"), do_lower_case=False)


def read_conllu(path):
    records = []
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        record = {"id": "", "text": "", "words": [], "upos": []}
        for line in block.splitlines():
            if line.startswith("# sent_id = "):
                record["id"] = line.split(" = ", 1)[1]
            elif line.startswith("# text = "):
                record["text"] = line.split(" = ", 1)[1]
            elif line and not line.startswith("#"):
                cells = line.split("\t")
                # UD range IDs are multiword surface forms; decimal IDs are empty nodes.
                if cells[0].isdigit():
                    record["words"].append(cells[1])
                    record["upos"].append(cells[3])
        if record["words"]:
            records.append(record)
    return records


def select_data():
    tok = tokenizer()
    rng = np.random.default_rng(SEED)
    data = {"ud": {}, "tatoeba": {}}
    bases = {"en": "en_ewt", "de": "de_gsd", "zh": "zh_gsd"}
    for lang, counts in UD_COUNTS.items():
        data["ud"][lang] = {}
        used = set()
        for split, count in counts.items():
            if count == 0:
                continue
            original = read_conllu(UD_DIR / lang / f"{bases[lang]}-ud-{split}.conllu")
            eligible = []
            for rec in original:
                key = tuple(rec["words"])
                if not 5 <= len(key) <= 32 or key in used or any(x not in UPOS for x in rec["upos"]):
                    continue
                ids = tok(rec["words"], is_split_into_words=True)["input_ids"]
                if len(ids) <= 96:
                    eligible.append(rec)
            picked = []
            for idx in rng.permutation(len(eligible)):
                rec = eligible[int(idx)]
                key = tuple(rec["words"])
                if key in used:
                    continue
                used.add(key)
                picked.append(rec)
                if len(picked) == count:
                    break
            data["ud"][lang][split] = picked
    de = (TAT_DIR / "tatoeba.deu-eng.deu").read_text(encoding="utf-8").splitlines()
    en = (TAT_DIR / "tatoeba.deu-eng.eng").read_text(encoding="utf-8").splitlines()
    eligible = []
    used_de, used_en = set(), set()
    for idx in rng.permutation(len(de)):
        i = int(idx)
        if de[i] in used_de or en[i] in used_en:
            continue
        if max(len(tok(de[i])["input_ids"]), len(tok(en[i])["input_ids"])) > 96:
            continue
        used_de.add(de[i]); used_en.add(en[i])
        eligible.append({"source_line_1_based": i + 1, "de": de[i], "en": en[i]})
        if len(eligible) == RETRIEVAL_CALIBRATION + RETRIEVAL_TEST:
            break
    data["tatoeba"]["calibration"] = eligible[:RETRIEVAL_CALIBRATION]
    data["tatoeba"]["test"] = eligible[RETRIEVAL_CALIBRATION:]
    data["selection"] = {
        "seed": SEED, "ud_release": "r2.5", "ud_words": [5, 32], "max_wordpieces_with_special": 96,
        "ud_sampling_order": "en train/dev/test; de train/test; zh train/test, one fixed RNG",
        "duplicate_rule": "same word tuple excluded within a language across selected splits",
        "tatoeba_duplicate_rule": "both English and German exact strings unique across calibration/test",
        "tatoeba_pairing_used_for": "ridge projection on calibration; rank evaluation on test",
        "pos_supervision": f"English train UPOS only; fixed {POS_STEPS} updates",
        "language_supervision": "known language labels of first 120 training sentences per language",
        "target_train_pos_used": False,
    }
    save_json(OUT / "dataset.json", data)
    return data


def encode_features(rebuild=False):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "features.pt"
    if path.exists() and not rebuild:
        return torch.load(path, map_location="cpu", weights_only=True)
    data = select_data()
    tok = tokenizer()
    model = BertModel.from_pretrained(MODEL_DIR, local_files_only=True,
                                     add_pooling_layer=False, attn_implementation="eager")
    model.eval().requires_grad_(False)
    start = time.monotonic()
    cache = {"ud": {}, "tatoeba": {}, "model": {
        "name": "google-bert/bert-base-multilingual-cased", "layers": LAYERS,
        "encoder_parameters": sum(p.numel() for p in model.parameters()),
        "hidden_size": 768, "vocabulary_size": tok.vocab_size, "do_lower_case": False,
        "mode": "eval, frozen, no pooler", "batch_size": 8,
        "ud_pooling": "mean of each UD word's WordPieces; sentence mean of word vectors",
        "retrieval_pooling": "mean of all non-special WordPiece hidden states",
    }}
    for lang, splits in data["ud"].items():
        cache["ud"][lang] = {}
        for split, records in splits.items():
            word_features = {l: [] for l in LAYERS}
            for offset in range(0, len(records), 8):
                batch = records[offset:offset + 8]
                tokenized = tok([x["words"] for x in batch], is_split_into_words=True,
                                padding=True, return_tensors="pt")
                with torch.no_grad():
                    hidden = model(**tokenized, output_hidden_states=True).hidden_states
                for j, rec in enumerate(batch):
                    ids = tokenized.word_ids(j)
                    for layer in LAYERS:
                        pooled = torch.stack([hidden[layer][j, [k for k, wid in enumerate(ids) if wid == w]].mean(0)
                                              for w in range(len(rec["words"]))])
                        word_features[layer].append(pooled.cpu())
            cache["ud"][lang][split] = {
                "word_features": word_features,
                "labels": [torch.tensor([UPOS.index(t) for t in r["upos"]]) for r in records],
                "sentence_features": {l: torch.stack([x.mean(0) for x in word_features[l]]) for l in LAYERS},
            }
            print(f"ENCODED UD {lang}/{split}: {len(records)}", flush=True)
    for split, pairs in data["tatoeba"].items():
        cache["tatoeba"][split] = {}
        for lang in ["de", "en"]:
            accum = {l: [] for l in LAYERS}
            for offset in range(0, len(pairs), 8):
                batch = pairs[offset:offset + 8]
                tokenized = tok([p[lang] for p in batch], padding=True,
                                return_special_tokens_mask=True, return_tensors="pt")
                special = tokenized.pop("special_tokens_mask")
                content = tokenized["attention_mask"].bool() & ~special.bool()
                with torch.no_grad():
                    hidden = model(**tokenized, output_hidden_states=True).hidden_states
                for layer in LAYERS:
                    x = (hidden[layer] * content[:, :, None]).sum(1) / content.sum(1)[:, None]
                    accum[layer].extend(x.cpu().unbind(0))
            cache["tatoeba"][split][lang] = {l: torch.stack(accum[l]) for l in LAYERS}
            print(f"ENCODED Tatoeba {split}/{lang}: {len(pairs)}", flush=True)
    cache["elapsed_seconds"] = time.monotonic() - start
    torch.save(cache, path)
    save_json(OUT / "feature-info.json", {"model": cache["model"], "elapsed_seconds": cache["elapsed_seconds"],
                                         "ud_sentence_count": sum(len(v) for s in data["ud"].values() for v in s.values()),
                                         "tatoeba_sentence_count": 2 * sum(len(v) for v in data["tatoeba"].values())})
    return cache


def train_linear(x, y, classes, steps, seed, lr):
    torch.manual_seed(seed)
    model = nn.Linear(x.shape[1], classes)
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed + 100)
    history = []
    for update in range(1, steps + 1):
        ids = torch.randint(len(x), (min(128, len(x)),), generator=rng)
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x[ids]), y[ids])
        loss.backward()
        opt.step()
        if update == 1 or update % 50 == 0 or update == steps:
            with torch.no_grad():
                logits = model(x)
                history.append({"update": update, "train_ce": float(nn.functional.cross_entropy(logits, y)),
                                "train_accuracy": float((logits.argmax(-1) == y).float().mean())})
    return model.eval(), initial, history


def score_classifier(model, x, y):
    with torch.no_grad():
        logits = model(x)
        prediction = logits.argmax(-1)
        confusion = torch.bincount(y * logits.shape[1] + prediction,
                                   minlength=logits.shape[1] ** 2).reshape(logits.shape[1], -1)
        return {"accuracy": float((prediction == y).float().mean()),
                "correct": int((prediction == y).sum()), "total": len(y),
                "cross_entropy": float(nn.functional.cross_entropy(logits, y)),
                "confusion": confusion.tolist()}, logits


def run_pos(cache):
    output = {}
    saved = {}
    for layer in POS_LAYERS:
        train = cache["ud"]["en"]["train"]
        x = torch.cat(train["word_features"][layer])
        y = torch.cat(train["labels"])
        model, initial, history = train_linear(x, y, len(UPOS), POS_STEPS, SEED + layer, 0.003)
        torch.save({"state_dict": model.state_dict(), "initial_state_dict": initial,
                    "layer": layer, "upos": UPOS, "updates": POS_STEPS, "seed": SEED + layer,
                    "architecture": [768, len(UPOS)]}, OUT / f"pos-layer{layer}.pt")
        train_stats, _ = score_classifier(model, x, y)
        means = {lang: torch.cat(cache["ud"][lang]["train"]["word_features"][layer]).mean(0)
                 for lang in ["en", "de", "zh"]}
        stats = {"history": history, "parameters": sum(p.numel() for p in model.parameters()),
                 "train": train_stats, "dev": {}, "test": {}, "shift": {}}
        dev = cache["ud"]["en"]["dev"]
        stats["dev"], _ = score_classifier(model, torch.cat(dev["word_features"][layer]), torch.cat(dev["labels"]))
        saved[layer] = {"means": means, "predictions": {}}
        for lang in ["en", "de", "zh"]:
            test = cache["ud"][lang]["test"]
            tx = torch.cat(test["word_features"][layer]); ty = torch.cat(test["labels"])
            stats["test"][lang], logits = score_classifier(model, tx, ty)
            saved[layer]["predictions"][lang] = {"baseline_logits": logits, "labels": ty, "shift_logits": {}}
            stats["shift"][lang] = []
            delta = means["en"] - means[lang]
            for alpha in POS_ALPHA:
                shifted, logits = score_classifier(model, tx + alpha * delta, ty)
                shifted["alpha"] = alpha
                stats["shift"][lang].append(shifted)
                saved[layer]["predictions"][lang]["shift_logits"][alpha] = logits
        # A fixed first Chinese word verifies shift = a constant linear-head logit bias.
        zh_x = cache["ud"]["zh"]["test"]["word_features"][layer][0][0]
        delta = means["en"] - means["zh"]
        with torch.no_grad():
            direct = model(zh_x + delta) - model(zh_x)
            bias = model.weight @ delta
        stats["linear_shift_identity"] = {"max_abs_error": float((direct - bias).abs().max()),
                                          "delta_norm": float(delta.norm()),
                                          "logit_bias": bias.tolist()}
        output[str(layer)] = stats
    torch.save(saved, OUT / "pos-predictions.pt")
    save_json(OUT / "pos-results.json", output)
    return output


def run_language(cache):
    output, saved = {}, {}
    for layer in POS_LAYERS:
        train = [cache["ud"][lang]["train"]["sentence_features"][layer][:120] for lang in ["en", "de", "zh"]]
        test = [cache["ud"][lang]["test"]["sentence_features"][layer] for lang in ["en", "de", "zh"]]
        means = torch.stack([x.mean(0) for x in train])
        train_y = torch.repeat_interleave(torch.arange(3), torch.tensor([len(x) for x in train]))
        test_y = torch.repeat_interleave(torch.arange(3), torch.tensor([len(x) for x in test]))
        output[str(layer)] = {}; saved[layer] = {"means": means}
        for centered in [False, True]:
            name = "centered" if centered else "raw"
            x = torch.cat([a - means[i] if centered else a for i, a in enumerate(train)])
            tx = torch.cat([a - means[i] if centered else a for i, a in enumerate(test)])
            model, initial, history = train_linear(x, train_y, 3, LANG_STEPS, SEED + 200 + layer, 0.003)
            stats, logits = score_classifier(model, tx, test_y)
            train_stats, _ = score_classifier(model, x, train_y)
            output[str(layer)][name] = {"test": stats, "train": train_stats, "history": history,
                                        "parameters": sum(p.numel() for p in model.parameters())}
            torch.save({"state_dict": model.state_dict(), "initial_state_dict": initial,
                        "layer": layer, "centered": centered, "means": means,
                        "updates": LANG_STEPS, "architecture": [768, 3]},
                       OUT / f"language-layer{layer}-{name}.pt")
            saved[layer][name] = {"logits": logits, "labels": test_y}
    torch.save(saved, OUT / "language-predictions.pt")
    save_json(OUT / "language-results.json", output)
    return output


def run_centered_mlp(cache):
    """Test information beyond the centered class means using a fixed 32-unit ReLU probe."""
    output, saved = {}, {}
    for layer in POS_LAYERS:
        train = [cache["ud"][lang]["train"]["sentence_features"][layer][:120] for lang in ["en", "de", "zh"]]
        test = [cache["ud"][lang]["test"]["sentence_features"][layer] for lang in ["en", "de", "zh"]]
        means = torch.stack([x.mean(0) for x in train])
        x = torch.cat([a - means[i] for i, a in enumerate(train)])
        tx = torch.cat([a - means[i] for i, a in enumerate(test)])
        y = torch.repeat_interleave(torch.arange(3), 120)
        ty = torch.repeat_interleave(torch.arange(3), 80)
        torch.manual_seed(SEED + 500 + layer)
        model = nn.Sequential(nn.Linear(768, 32), nn.ReLU(), nn.Linear(32, 3))
        initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        rng = torch.Generator().manual_seed(SEED + 600 + layer)
        history = []
        for step in range(1, LANG_STEPS + 1):
            ids = torch.randint(len(x), (128,), generator=rng)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
            if step == 1 or step % 50 == 0:
                with torch.no_grad():
                    z = model(x)
                    history.append({"update": step, "train_ce": float(nn.functional.cross_entropy(z, y)),
                                    "train_accuracy": float((z.argmax(-1) == y).float().mean())})
        model.eval()
        stats, logits = score_classifier(model, tx, ty)
        tr, _ = score_classifier(model, x, y)
        output[str(layer)] = {"test": stats, "train": tr, "history": history,
                              "parameters": sum(p.numel() for p in model.parameters())}
        saved[layer] = {"logits": logits, "labels": ty}
        torch.save({"state_dict": model.state_dict(), "initial_state_dict": initial,
                    "layer": layer, "means": means, "updates": LANG_STEPS,
                    "architecture": [768, 32, 3], "activation": "ReLU"},
                   OUT / f"language-layer{layer}-centered-mlp.pt")
    torch.save(saved, OUT / "language-mlp-predictions.pt")
    save_json(OUT / "language-mlp-results.json", output)
    return output


def normalize(x):
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-12)


def retrieval_metrics(queries, candidates):
    scores = normalize(queries) @ normalize(candidates).T
    # Stable sorting makes ties reproducible by candidate index.
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    ranks = (order == torch.arange(len(queries))[:, None]).nonzero()[:, 1] + 1
    return {"top1": float((ranks == 1).double().mean()), "top5": float((ranks <= 5).double().mean()),
            "mrr": float((1.0 / ranks.double()).mean()), "mean_rank": float(ranks.double().mean()),
            "ranks": ranks.tolist(), "top_indices": order[:, :5].tolist()}, scores


def run_retrieval(cache):
    output, saved = {}, {}
    for layer in LAYERS:
        cal = cache["tatoeba"]["calibration"]
        test = cache["tatoeba"]["test"]
        src, tgt = cal["de"][layer].double(), cal["en"][layer].double()
        mu_src, mu_tgt = src.mean(0), tgt.mean(0)
        x, y = src - mu_src, tgt - mu_tgt
        # Dual closed form for min ||XW-Y||_F^2 + lambda||W||_F^2.
        dual = torch.linalg.solve(x @ x.T + RIDGE_LAMBDA * torch.eye(len(x), dtype=x.dtype), y)
        w = x.T @ dual
        de, en = test["de"][layer].double(), test["en"][layer].double()
        routes = {
            "raw": (de, en),
            "centered": (de - mu_src, en - mu_tgt),
            "paired_ridge": ((de - mu_src) @ w, en - mu_tgt),
        }
        output[str(layer)] = {}; saved[layer] = {"mu_de": mu_src, "mu_en": mu_tgt, "projection": w}
        for name, (q, c) in routes.items():
            stats, scores = retrieval_metrics(q, c)
            output[str(layer)][name] = stats
            saved[layer][name + "_scores"] = scores
        residual = x.T @ (x @ w - y) + RIDGE_LAMBDA * w
        output[str(layer)]["ridge"] = {"lambda": RIDGE_LAMBDA, "parameters": w.numel(),
                                      "calibration_mse": float(((x @ w - y) ** 2).mean()),
                                      "normal_equation_max_abs": float(residual.abs().max())}
    torch.save(saved, OUT / "retrieval-projections.pt")
    save_json(OUT / "retrieval-results.json", output)
    return output


def arithmetic():
    matrix = torch.tensor([[.7,.6,.2,.1,.5,.3,.4],[.5,.6,.7,.8,.1,.2,.3],
                           [.1,.3,.6,.5,.7,.2,.4],[.5,.8,.7,.6,.1,.3,.1],
                           [.1,.7,.8,.6,.4,.2,.3],[.3,.1,.5,.8,.7,.9,.2],
                           [.5,.8,.3,.6,.9,.4,.7]], dtype=torch.float64)
    orders = torch.argsort(matrix, dim=1, descending=True, stable=True)
    ranks = (orders == torch.arange(7)[:, None]).nonzero()[:, 1] + 1
    from fractions import Fraction
    exact = sum((Fraction(1, int(r)) for r in ranks), Fraction(0)) / 7
    p = torch.tensor([.9, .09, .01], dtype=torch.float64)
    q = p.pow(.7); q /= q.sum()
    # Course v1 NLI test table: average omits English.
    last6 = [69.34,74.73,63.91,61.52,72.95,51.00,69.46,48.94,57.23,40.76,69.96]
    mds = [69.72,74.57,64.53,62.02,72.42,51.28,69.56,49.90,57.45,43.07,70.16]
    result = {"slide_matrix": matrix.tolist(), "ranks": ranks.tolist(), "mrr_fraction": str(exact),
              "mrr": float(exact), "top1": float((ranks == 1).double().mean()),
              "mean_rank": float(ranks.double().mean()),
              "reciprocal_mean_rank": float(1 / ranks.double().mean()),
              "sampling_original": p.tolist(), "sampling_smoothed": q.tolist(),
              "sampling_ratio_1000": 1000 ** .7,
              "nli_last6": last6, "nli_mds": mds,
              "nli_average_last6": float(np.mean(last6)), "nli_average_mds": float(np.mean(mds)),
              "nli_average_gain": float(np.mean(np.array(mds) - last6)),
              "nli_chinese_gain": mds[-1] - last6[-1],
              "conversion_rate": {"target_only": 9, "shared": 3, "source_only": 2,
                                  "rate": 9 / (14 - 3)}}
    save_json(OUT / "arithmetic.json", result)
    return result


def export_examples(cache, pos, retrieval):
    data = json.loads((OUT / "dataset.json").read_text(encoding="utf-8"))
    pred = torch.load(OUT / "pos-predictions.pt", weights_only=True)
    zh = data["ud"]["zh"]["test"]
    base = pred[6]["predictions"]["zh"]["baseline_logits"].argmax(-1)
    shifted = pred[6]["predictions"]["zh"]["shift_logits"][1.0].argmax(-1)
    label = pred[6]["predictions"]["zh"]["labels"]
    samples = []; offset = 0
    for i, sentence in enumerate(zh):
        n = len(sentence["words"])
        samples.append({"sentence_index": i, "id": sentence["id"], "text": sentence["text"],
                        "words": sentence["words"], "truth": sentence["upos"],
                        "raw": [UPOS[int(t)] for t in base[offset:offset+n]],
                        "shifted": [UPOS[int(t)] for t in shifted[offset:offset+n]],
                        "raw_correct": int((base[offset:offset+n] == label[offset:offset+n]).sum()),
                        "shifted_correct": int((shifted[offset:offset+n] == label[offset:offset+n]).sum())})
        offset += n
    # Explicit selection rules: largest net improvement and largest net decline.
    ranked = sorted(samples, key=lambda s: (s["shifted_correct"] - s["raw_correct"], -s["sentence_index"]))
    chosen = {"largest_decline": ranked[0], "largest_gain": ranked[-1], "first_sentence": samples[0]}
    pairs = data["tatoeba"]["test"]
    routes = retrieval["8"]
    retrieval_examples = []
    for i in range(len(pairs)):
        retrieval_examples.append({"query": pairs[i]["de"], "reference": pairs[i]["en"], "index": i,
                                   **{r: {"rank": routes[r]["ranks"][i],
                                          "top_candidate": pairs[routes[r]["top_indices"][i][0]]["en"]}
                                      for r in ["raw", "centered", "paired_ridge"]}})
    save_json(OUT / "examples.json", {"pos": chosen, "retrieval": retrieval_examples})
    with (OUT / "pos-test-predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f); writer.writerow(["layer","language","sentence_id","word","gold","raw","shift_alpha1"])
        for layer in POS_LAYERS:
            for lang in ["en","de","zh"]:
                p = pred[layer]["predictions"][lang]
                raw, shifted = p["baseline_logits"].argmax(-1), p["shift_logits"][1.0].argmax(-1)
                k = 0
                for rec in data["ud"][lang]["test"]:
                    for word, label in zip(rec["words"], rec["upos"]):
                        writer.writerow([layer,lang,rec["id"],word,label,UPOS[int(raw[k])],UPOS[int(shifted[k])]])
                        k += 1
    return chosen


def run(rebuild_features=False, make_figures=True):
    started = time.monotonic()
    cache = encode_features(rebuild_features)
    pos = run_pos(cache)
    language = run_language(cache)
    language_mlp = run_centered_mlp(cache)
    retrieval = run_retrieval(cache)
    calc = arithmetic()
    examples = export_examples(cache, pos, retrieval)
    result = {"configuration": {"seed": SEED, "layers": LAYERS, "pos_layers": POS_LAYERS,
                                "pos_steps": POS_STEPS, "language_steps": LANG_STEPS,
                                "pos_alpha": POS_ALPHA, "ridge_lambda": RIDGE_LAMBDA,
                                "ud_counts": UD_COUNTS, "tatoeba_calibration": RETRIEVAL_CALIBRATION,
                                "tatoeba_test": RETRIEVAL_TEST, "test_used_for_selection": False},
              "model": cache["model"], "pos": pos, "language": language, "language_mlp": language_mlp, "retrieval": retrieval,
              "arithmetic": calc, "selected_pos_examples": examples,
              "elapsed_seconds": time.monotonic() - started}
    save_json(OUT / "results.json", result)
    if make_figures:
        from multilingual_bert_2020_figures import render
        render(result, cache)
    print(json.dumps({"phase":"complete","pos":{l:{k:v["accuracy"] for k,v in z["test"].items()} for l,z in pos.items()},
                      "retrieval_layer8":{k:v.get("mrr") for k,v in retrieval["8"].items()},
                      "seconds":result["elapsed_seconds"]}), flush=True)
    return result


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--features-only", action="store_true")
    p.add_argument("--rebuild-features", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args()
    if a.features_only:
        encode_features(a.rebuild_features)
    else:
        run(a.rebuild_features, not a.no_figures)
