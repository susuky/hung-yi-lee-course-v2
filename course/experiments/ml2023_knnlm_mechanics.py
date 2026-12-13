"""Frozen-Qwen next-token kNN experiment for the 2023 KNN-LM lecture.
Run from the project root. Corpus sentences are authored for this lesson.
All hyperparameters are selected with tune queries; test queries are evaluated once.
"""
from pathlib import Path
import argparse, json, time
import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "sources/models/genai2024-hw2-qwen2.5-0.5b-instruct"

def default_config():
    return {"k": 3, "temperatures": [1.0, 4.0, 16.0, 64.0, 256.0],
            "lambdas": [0.0, 0.25, 0.5, 0.75, 0.9],
            "threads": 2, "batch_size": 4}

def make_corpus():
    names = ["Aster", "Birch", "Cedar", "Dahlia", "Elm", "Fern",
             "Ginkgo", "Hazel", "Iris", "Juniper", "Kalmia", "Lotus"]
    colors = ["red", "blue", "green", "yellow", "purple", "orange",
              "yellow", "green", "orange", "purple", "blue", "red"]
    facts = [{"id": i, "box": name, "answer": " " + color}
             for i, (name, color) in enumerate(zip(names, colors))]
    templates = {
        "store": ["The color assigned to the {box} box is",
                  "Warehouse note: the {box} box has the color"],
        "tune": ["The recorded color of the {box} box is"],
        "test": ["From the warehouse register, the {box} box has the color"]}
    splits = {s: [{**f, "prefix": t.format(**f), "template": j}
                   for f in facts for j, t in enumerate(ts)]
              for s, ts in templates.items()}
    return {"origin": "Handwritten fictional warehouse facts for this lesson.",
            "facts": facts, "templates": templates, "splits": splits,
            "scope": "The same 12 facts occur in the datastore and queries. "
                     "Tune/test use different prefix strings; all values are next tokens."}

def extract(config, corpus, outdir):
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(config["threads"])
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float32,
        attn_implementation="eager").eval()
    model.requires_grad_(False)
    captured = {}
    def before_mlp(module, args):
        captured["key"] = args[0].detach()
    hook = model.model.layers[-1].mlp.register_forward_pre_hook(before_mlp)
    arrays = {}
    for split, rows in corpus["splits"].items():
        keys, probs, lengths, targets = [], [], [], []
        for row in rows:
            ids = tok.encode(row["answer"], add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Expected a single-token value: {row['answer']!r} -> {ids}")
            targets.append(ids[0])
        for start in range(0, len(rows), config["batch_size"]):
            part = rows[start:start+config["batch_size"]]
            inp = tok([r["prefix"] for r in part], return_tensors="pt",
                      padding=True, add_special_tokens=False)
            last = inp["attention_mask"].sum(1) - 1
            with torch.inference_mode():
                output = model(**inp, use_cache=False)
                rowids = torch.arange(len(part))
                key = captured["key"][rowids, last]
                logits = output.logits[rowids, last].double()
                probabilities = logits.softmax(-1)
            keys.append(key.cpu().numpy())
            probs.append(probabilities.cpu().numpy())
            lengths.extend((last+1).tolist())
        arrays[split+"_keys"] = np.concatenate(keys)
        arrays[split+"_probs"] = np.concatenate(probs)
        arrays[split+"_target_ids"] = np.array(targets, dtype=np.int64)
        arrays[split+"_lengths"] = np.array(lengths, dtype=np.int64)
    hook.remove()
    np.savez_compressed(outdir / "forward-arrays.npz", **arrays)
    corpus["token_values"] = {f["answer"]: tok.encode(f["answer"], add_special_tokens=False)[0]
                              for f in corpus["facts"]}
    metadata = {
        "torch": torch.__version__, "transformers": transformers.__version__,
        "model": str(MODEL.relative_to(ROOT)), "model_class": type(model).__name__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "key_location": "Input to model.model.layers[-1].mlp; after post_attention_layernorm",
        "dimension": int(arrays["store_keys"].shape[1]),
        "dtype": "float32 model/keys; float64 softmax/distance accumulation",
        "prompt": "Raw completion prefixes, no chat template and no added special tokens",
        "attention": "eager", "distance": "squared Euclidean via scipy cdist"}
    del model
    return arrays, metadata, tok

def knn_distributions(arrays, split, k, temperature):
    dist = cdist(arrays[split+"_keys"].astype(np.float64),
                 arrays["store_keys"].astype(np.float64), metric="sqeuclidean")
    nn = np.argsort(dist, axis=1, kind="stable")[:, :k]
    selected = np.take_along_axis(dist, nn, axis=1)
    scaled = -selected / temperature
    weights = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    p = np.zeros_like(arrays[split+"_probs"])
    values = arrays["store_target_ids"][nn]
    for i in range(len(nn)):
        np.add.at(p[i], values[i], weights[i])
    return p, nn, selected, weights

def summary(probs, gold):
    pg = probs[np.arange(len(gold)), gold]
    nll = -np.log(pg)
    return {"count": len(gold), "mean_nll": float(nll.mean()),
            "perplexity": float(np.exp(nll.mean())),
            "correct": int((probs.argmax(1) == gold).sum()),
            "gold_probabilities": pg.tolist(),
            "predicted_token_ids": probs.argmax(1).tolist()}

def evaluate(config, corpus, arrays, tok):
    candidates = []
    for temp in config["temperatures"]:
        pknn, _, _, _ = knn_distributions(arrays, "tune", config["k"], temp)
        for lam in config["lambdas"]:
            mixed = (1-lam)*arrays["tune_probs"] + lam*pknn
            met = summary(mixed, arrays["tune_target_ids"])
            candidates.append({"temperature": temp, "lambda": lam, **met})
    chosen = min(candidates, key=lambda x: (x["mean_nll"], x["lambda"], x["temperature"]))
    output = {"selection_split": "tune", "selection_metric": "mean next-token NLL",
              "tie_break": "smaller lambda, then smaller temperature",
              "chosen": {k: chosen[k] for k in ["temperature", "lambda", "mean_nll", "perplexity", "correct"]},
              "tune_candidates": candidates, "splits": {}}
    for split in ["tune", "test"]:
        pknn, nn, dist, weights = knn_distributions(arrays, split, config["k"], chosen["temperature"])
        lm = arrays[split+"_probs"]
        mix = (1-chosen["lambda"])*lm + chosen["lambda"]*pknn
        details = []
        for i, row in enumerate(corpus["splits"][split]):
            top_lm = np.argsort(lm[i])[-5:][::-1]
            top_mix = np.argsort(mix[i])[-5:][::-1]
            gold = int(arrays[split+"_target_ids"][i])
            details.append({
                **row, "gold_token_id": gold, "lm_gold_probability": float(lm[i, gold]),
                "knn_gold_probability": float(pknn[i, gold]), "mixed_gold_probability": float(mix[i, gold]),
                "lm_argmax": tok.decode([int(lm[i].argmax())]),
                "mixed_argmax": tok.decode([int(mix[i].argmax())]),
                "lm_top5": [{"token_id": int(t), "text": tok.decode([int(t)]), "probability": float(lm[i,t])} for t in top_lm],
                "mixed_top5": [{"token_id": int(t), "text": tok.decode([int(t)]), "probability": float(mix[i,t])} for t in top_mix],
                "neighbors": [{"store_index": int(j), "fact_id": corpus["splits"]["store"][j]["id"],
                               "prefix": corpus["splits"]["store"][j]["prefix"],
                               "value": corpus["splits"]["store"][j]["answer"],
                               "squared_distance": float(d), "weight": float(w)}
                              for j,d,w in zip(nn[i],dist[i],weights[i])],
                "probability_sum": float(mix[i].sum())})
        output["splits"][split] = {"lm": summary(lm, arrays[split+"_target_ids"]),
                                  "mixture": summary(mix, arrays[split+"_target_ids"]),
                                  "details": details}
    return output

def toy():
    d = np.array([3.,4.,5.])
    w = np.exp(-d);w /= w.sum()
    lm = np.array([.20,.50,.30])
    knn = np.array([w[0]+w[2],w[1],0.])
    mixed = .6*lm+.4*knn
    return {"labels":["Hawaii","Illinois","other"],"distances":d.tolist(),
            "weights":w.tolist(),"lm":lm.tolist(),"knn":knn.tolist(),
            "lambda":.4,"mixture":mixed.tolist(),
            "kernel_note":"Distances are explicitly supplied scalar kernel inputs in this toy."}

def run(output, config):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    corpus = make_corpus()
    arrays, metadata, tok = extract(config, corpus, output)
    result = {"config":config,"runtime":metadata,"corpus":corpus,"toy":toy(),
              "evaluation":evaluate(config,corpus,arrays,tok),"elapsed_seconds":time.time()-start}
    (output/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    (output/"corpus.json").write_text(json.dumps(corpus,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(output),"elapsed":result["elapsed_seconds"],
                      "chosen":result["evaluation"]["chosen"],
                      "test":{k:v for k,v in result["evaluation"]["splits"]["test"].items() if k!="details"}},ensure_ascii=False),flush=True)
    return result

if __name__ == "__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output",default=str(ROOT/"experiments/output/ml2023-knnlm/default"))
    ap.add_argument("--k",type=int,default=3);args=ap.parse_args()
    cfg=default_config();cfg["k"]=args.k;run(args.output,cfg)
