"""Fresh bert-base-chinese inference for the original 2023 ten Apple sentences."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from transformers import BertModel, BertTokenizerFast
from ml2023_hw9_mechanics import (
    ROOT, original_sentences, original_word_indices, source_functions,
    matrices, group_summary, euclidean_distance, cosine_similarity, write_json,
)

MODEL = ROOT / "sources/code/ml2021-hw09-bert-base-chinese"
QUERIES = ["這顆蘋果吃起來很甜", "蘋果推出新的手機"]

def retrieval(vectors, query, source_ids, top_k):
    corpus = vectors[np.asarray(source_ids)]
    unit = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
    scores = unit @ (query / np.linalg.norm(query))
    order = np.argsort(-scores, kind="stable")[:top_k]
    rows = [{"corpus_row": int(i), "sentence_id": int(source_ids[i]),
             "category": "fruit" if source_ids[i] < 5 else "company",
             "cosine": float(scores[i])} for i in order]
    counts = {name: sum(r["category"] == name for r in rows) for name in ["fruit", "company"]}
    return {"rows": rows, "counts": counts, "returned": len(rows)}

def run(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = BertTokenizerFast.from_pretrained(MODEL, local_files_only=True)
    model = BertModel.from_pretrained(
        MODEL, local_files_only=True, output_hidden_states=True,
        attn_implementation="eager").eval().requires_grad_(False)
    sentences = original_sentences()
    word_indices = original_word_indices()
    encodings = [tokenizer(s, return_tensors="pt", return_offsets_mapping=True,
                           return_special_tokens_mask=True) for s in sentences]
    outputs, token_records = [], []
    with torch.inference_mode():
        for sentence_id, encoding in enumerate(encodings):
            model_input = {k: v for k, v in encoding.items()
                           if k not in ["offset_mapping", "special_tokens_mask"]}
            result = model(**model_input)
            outputs.append(result)
            tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"][0])
            selected = {}
            for char in ["蘋", "果"]:
                word_id = word_indices[char][sentence_id]
                span = encoding.word_to_tokens(word_id)
                selected[char] = {"word_index": int(word_id), "token_index": int(span.start),
                                  "token": tokens[span.start],
                                  "offset": encoding["offset_mapping"][0, span.start].tolist()}
            token_records.append({"id": sentence_id, "sentence": sentences[sentence_id],
                                  "tokens": tokens, "selected": selected,
                                  "special_mask": encoding["special_tokens_mask"][0].tolist()})

    selected_vectors = {}
    for char in ["蘋", "果"]:
        selected_vectors[char] = np.stack([
            np.stack([h[0, token_records[i]["selected"][char]["token_index"]].numpy()
                      for h in out.hidden_states])
            for i, out in enumerate(outputs)], axis=1).astype(np.float64)
    selected_vectors["平均"] = (selected_vectors["蘋"] + selected_vectors["果"]) / 2
    layer, pool = int(config["layer"]), str(config["pool"])
    selected = selected_vectors[pool][layer]
    selected_matrices = matrices(selected)
    ns = source_functions(62, ["euclidean_distance", "cosine_similarity",
                               "get_select_embedding"], {})
    original_vectors = np.stack([ns["get_select_embedding"](
        outputs[i], encodings[i], word_indices["蘋"][i]) for i in range(10)])
    original_zero = {
        name: pairwise_distances(selected, metric=ns[name]).tolist()
        for name in ["euclidean_distance", "cosine_similarity"]}
    callable_distances = pairwise_distances(selected, metric=euclidean_distance)
    callable_similarities = pairwise_distances(selected, metric=cosine_similarity)

    summaries = []
    for name, arr in selected_vectors.items():
        for current_layer in range(13):
            m = matrices(arr[current_layer])
            cosine = m["cosine"].copy()
            distance = m["euclidean"].copy()
            np.fill_diagonal(cosine, -np.inf)
            np.fill_diagonal(distance, np.inf)
            summaries.append({
                "pool": name, "layer": current_layer,
                "cosine": group_summary(m["cosine"], "cosine similarity"),
                "euclidean": group_summary(m["euclidean"], "Euclidean distance"),
                "nearest_cosine": np.argmax(cosine, axis=1).tolist(),
                "nearest_euclidean": np.argmin(distance, axis=1).tolist(),
                "neighbor_order_agreement": int((np.argmax(cosine, axis=1) ==
                                                np.argmin(distance, axis=1)).sum()),
                "norms": np.linalg.norm(arr[current_layer], axis=1).tolist(),
                "identity_max_error": m["identity_max_error"]})

    sentence_id = int(config["pca_sentence"])
    full_vectors = outputs[sentence_id].hidden_states[layer][0].numpy().astype(np.float64)
    visible = np.asarray(token_records[sentence_id]["special_mask"]) == 0
    all_pca = PCA(n_components=2, svd_solver="full").fit(full_vectors)
    visible_pca = PCA(n_components=2, svd_solver="full").fit(full_vectors[visible])
    xy_all = all_pca.transform(full_vectors)
    xy_visible = visible_pca.transform(full_vectors)
    full_distance = cdist(full_vectors[visible], full_vectors[visible])
    all_distance = cdist(xy_all[visible], xy_all[visible])
    visible_distance = cdist(xy_visible[visible], xy_visible[visible])
    tri = np.triu_indices(int(visible.sum()), 1)
    pca = {
        "input": sentences[sentence_id], "sentence_id": sentence_id, "layer": layer,
        "model": "bert-base-chinese pretrained; original2023 embedding-analysis model",
        "tokens": token_records[sentence_id]["tokens"],
        "special_mask": (~visible).astype(int).tolist(),
        "full_shape": list(full_vectors.shape), "visible_count": int(visible.sum()),
        "all_token_fit": {"coordinates": xy_all.tolist(),
                          "explained_variance_ratio": all_pca.explained_variance_ratio_.tolist()},
        "visible_token_fit": {"coordinates": xy_visible.tolist(),
                              "explained_variance_ratio": visible_pca.explained_variance_ratio_.tolist()},
        "mean_vector_l2_difference": float(np.linalg.norm(all_pca.mean_ - visible_pca.mean_)),
        "visible_pair_count": len(tri[0]),
        "projected_distance_rmse_between_fits": float(np.sqrt(np.mean(
            (all_distance[tri] - visible_distance[tri]) ** 2))),
        "mean_visible_pair_distances": {"768_dimensions": float(full_distance[tri].mean()),
                                        "all_token_fit_2d": float(all_distance[tri].mean()),
                                        "visible_token_fit_2d": float(visible_distance[tri].mean())}
    }
    query_records = []
    with torch.inference_mode():
        for query in QUERIES:
            encoding = tokenizer(query, return_tensors="pt")
            out = model(**encoding)
            first = encoding.char_to_token(query.index("蘋"))
            second = encoding.char_to_token(query.index("蘋") + 1)
            positions = {"蘋": first, "果": second}
            if pool == "平均":
                q = out.hidden_states[layer][0, [first, second]].numpy().astype(np.float64).mean(axis=0)
            else:
                q = out.hidden_states[layer][0, positions[pool]].numpy().astype(np.float64)
            balanced = list(range(10))
            extra_fruit_copies = list(range(10)) + list(range(5))
            query_records.append({
                "text": query, "token_positions": positions,
                "balanced_corpus": retrieval(selected, q, balanced, int(config["top_k"])),
                "extra_fruit_copies": retrieval(selected, q, extra_fruit_copies, int(config["top_k"])),
                "vector": q.tolist()})

    np.savez_compressed(output / "bert-vectors.npz",
                        first=selected_vectors["蘋"], second=selected_vectors["果"],
                        mean=selected_vectors["平均"], pca_vectors=full_vectors)
    # Query vectors stay in the NPZ; JSON keeps readable texts, ranks and metadata.
    np.savez_compressed(output / "query-vectors.npz",
                        vectors=np.asarray([q.pop("vector") for q in query_records]))
    result = {
        "config": dict(config), "model": str(MODEL.relative_to(ROOT)),
        "model_role": "Actual pretrained bert-base-chinese, matching official2023 cell58",
        "parameters": sum(p.numel() for p in model.parameters()),
        "hidden_states": 13, "token_records": token_records,
        "original_cell62_layer12_difference": float(np.max(np.abs(
            original_vectors - selected_vectors["蘋"][12]))),
        "todo_original_matrices": original_zero,
        "filled_callable_max_error": {
            "euclidean": float(np.max(np.abs(callable_distances-selected_matrices["euclidean"]))),
            "cosine": float(np.max(np.abs(callable_similarities-selected_matrices["cosine"])))},
        "selected_matrices": {k: v.tolist() if isinstance(v, np.ndarray) else v
                              for k, v in selected_matrices.items()},
        "summaries": summaries, "pca": pca,
        "retrieval": {"queries": query_records,
                      "corpus_metadata": "Author assigned fruit/company labels from original ten sentences",
                      "balanced_rows": 10, "balanced_fruit_rows": 5,
                      "copied_rows": 15, "copied_fruit_rows": 10,
                      "copies": "Append one copy of each fruit sentence; vectors and query unchanged",
                      "mode": "Local cosine nearest tokens; not the historical exBERT/Wizard of Oz query"}
    }
    write_json(output / "bert-results.json", result)
    print(f"BERT: 10 original sentences; 13 layers; pool={pool}; layer={layer}; PCA tokens={len(full_vectors)}", flush=True)
    return result
