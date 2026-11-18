"""CPU retrieval on the first 16 chapters of the official 2025 HW2 corpus.
Run from the project root:
  .qa/torch-env/Scripts/python.exe sources/code/morning-rag2025/run_retrieval.py
Inputs are saved beside this script; no generation endpoint is called.
"""
from pathlib import Path
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json, re, time, math, platform, importlib.metadata as metadata
import numpy as np
import torch
import torch.nn.functional as F
import jieba
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModel

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(0)
jieba.setLogLevel(30)

def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def rank(scores):
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))

def rrf_scores(rankings, count, constant=60):
    scores = np.zeros(count, dtype=np.float64)
    for ranking in rankings:
        for position, doc_id in enumerate(ranking, 1):
            scores[doc_id] += 1.0 / (constant + position)
    return scores

def chunks_for(text, chapter_bounds, size, stride):
    chunks = []
    for start in range(0, len(text), stride):
        end = min(start + size, len(text))
        chapter_ids = [c["chapter"] for c in chapter_bounds
                       if start < c["end"] and end > c["start"]]
        chunks.append({"id": f"char-{start}", "start": start, "end": end,
                       "chapters": chapter_ids, "text": text[start:end]})
    return chunks

@torch.inference_mode()
def embed(texts, prefix, tokenizer, model, label):
    raw_vectors, lengths = [], []
    before = time.perf_counter()
    for start in range(0, len(texts), 8):
        batch_texts = [prefix + t for t in texts[start:start+8]]
        batch = tokenizer(batch_texts, max_length=512, padding=True,
                          truncation=True, return_tensors="pt")
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"]
        hidden = hidden.masked_fill(~mask[..., None].bool(), 0.0)
        pooled = hidden.sum(dim=1) / mask.sum(dim=1)[..., None]
        raw_vectors.append(pooled.cpu())
        lengths.extend(mask.sum(dim=1).tolist())
        if (start // 8) % 10 == 0 or start + 8 >= len(texts):
            print(label, min(start+8, len(texts)), "/", len(texts), flush=True)
    raw = torch.cat(raw_vectors).numpy()
    normalized = F.normalize(torch.from_numpy(raw), p=2, dim=1).numpy()
    return raw, normalized, lengths, time.perf_counter() - before

def main():
    started = time.perf_counter()
    full_text = (ROOT / "data/hongloumeng_fulltext.txt").read_text(encoding="utf-8")
    headings = list(re.finditer(r"^第[^\n]{1,12}回[^\n]*", full_text, flags=re.M))
    cutoff = headings[16].start()
    text = full_text[:cutoff]
    chapters = [{"chapter": i+1, "title": headings[i].group(),
                 "start": headings[i].start(),
                 "end": headings[i+1].start()} for i in range(16)]
    public = [json.loads(s) for s in (ROOT / "data/test_public.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    queries = [{"public_index_zero_based": i, **q} for i, q in enumerate(public)
               if 1 <= q["golden_passage_index"] <= 16]
    for q in queries:
        q["jieba_tokens"] = list(jieba.cut(q["query"]))
    save_json(OUT / "inputs.json", {"corpus_characters": len(text), "full_book_characters": len(full_text),
        "scope": "continuous chapters 1 through 16; selected by chapter boundary, not retrieved evidence",
        "chapters": chapters, "queries": queries})
    (OUT / "corpus-first-16-chapters.txt").write_text(text, encoding="utf-8")
    print("INPUT", len(text), "characters", len(queries), "public questions", flush=True)

    model_path = ROOT / "model-e5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).eval()
    query_raw, query_vectors, query_lengths, query_seconds = embed(
        [q["query"] for q in queries], "query: ", tokenizer, model, "queries")
    np.save(OUT / "query-vectors.npy", query_vectors)
    configs = []
    for size, stride in [(512, 512), (512, 384)]:
        name = f"size{size}-stride{stride}"
        chunks = chunks_for(text, chapters, size, stride)
        texts = [c["text"] for c in chunks]
        full_token_lengths = [len(x) for x in tokenizer(
            ["passage: " + t for t in texts], truncation=False, add_special_tokens=True)["input_ids"]]
        tokenized = [list(jieba.cut(t)) for t in texts]
        bm_before = time.perf_counter()
        bm25 = BM25Okapi(tokenized)
        bm_index_seconds = time.perf_counter() - bm_before
        raw, vectors, lengths, dense_seconds = embed(texts, "passage: ", tokenizer, model, name)
        np.save(OUT / f"{name}-document-vectors.npy", vectors)
        np.save(OUT / f"{name}-document-raw-vectors.npy", raw)
        for i,c in enumerate(chunks):
            c["jieba_token_count"] = len(tokenized[i])
            c["e5_token_count_before_truncation"] = full_token_lengths[i]
            c["e5_token_count_encoded"] = lengths[i]
        save_json(OUT / f"{name}-chunks.json", chunks)
        dense = query_vectors @ vectors.T
        manual_cosine = (query_raw @ raw.T) / (
            np.linalg.norm(query_raw,axis=1)[:,None] * np.linalg.norm(raw,axis=1)[None,:])
        question_results = []
        query_before = time.perf_counter()
        for qi,q in enumerate(queries):
            sparse_scores = bm25.get_scores(q["jieba_tokens"])
            br, dr = rank(sparse_scores), rank(dense[qi])
            fusion_scores = rrf_scores([br, dr], len(chunks))
            methods = {}
            for method, scores, ranking in [
                ("bm25", sparse_scores, br), ("dense", dense[qi], dr),
                ("rrf", fusion_scores, rank(fusion_scores))]:
                first_chapter_rank = next(r for r,i in enumerate(ranking,1)
                                          if q["golden_passage_index"] in chunks[i]["chapters"])
                methods[method] = {
                    "first_gold_chapter_rank": first_chapter_rank,
                    "ranking": [{"id":chunks[i]["id"],"score":float(scores[i]),
                                 "chapters":chunks[i]["chapters"]}
                                for i in ranking],
                    "top_10": [{"rank":r,"score":float(scores[i]),**chunks[i]}
                               for r,i in enumerate(ranking[:10],1)]}
            question_results.append({"public_index_zero_based": q["public_index_zero_based"],
                "query":q["query"], "answer":q["answer"],
                "golden_passage_index":q["golden_passage_index"],"methods":methods})
        query_rank_seconds = time.perf_counter() - query_before
        chapter_metrics = {}
        for method in ["bm25","dense","rrf"]:
            ranks = [q["methods"][method]["first_gold_chapter_rank"] for q in question_results]
            chapter_metrics[method] = {
                "first_gold_chapter_ranks":ranks,
                "hit_at_1":sum(r<=1 for r in ranks),
                "hit_at_3":sum(r<=3 for r in ranks),
                "hit_at_5":sum(r<=5 for r in ranks),
                "hit_at_10":sum(r<=10 for r in ranks),
                "denominator":len(queries),
                "mean_reciprocal_first_gold_chapter_rank":sum(1/r for r in ranks)/len(ranks)}
        result = {"config":{"size_characters":size,"stride_characters":stride,
                "overlap_characters":size-stride,"chunk_count":len(chunks),
                "bm25_k1":1.5,"bm25_b":0.75,"bm25_epsilon":0.25,
                "rrf_constant":60,"rrf_candidate_count_each":len(chunks),
                "prefixes":{"query":"query: ","passage":"passage: "},
                "tokenizer_max_length":512,"batch_size":8,
                "tokenization_bm25":"jieba.cut defaults, including punctuation and whitespace",
                "dtype":"float32","device":"cpu","torch_threads":4},
            "token_lengths":{"min":min(full_token_lengths),"median":float(np.median(full_token_lengths)),
                "max":max(full_token_lengths),"truncated_chunks":sum(n>512 for n in full_token_lengths)},
            "normalization":{"max_abs_length_minus_one":float(np.max(np.abs(np.linalg.norm(vectors,axis=1)-1))),
                "max_abs_cosine_minus_normalized_dot":float(np.max(np.abs(manual_cosine-dense))),
                "raw_document_norm_min":float(np.min(np.linalg.norm(raw,axis=1))),
                "raw_document_norm_max":float(np.max(np.linalg.norm(raw,axis=1)))},
            "timing_seconds":{"bm25_index":bm_index_seconds,"dense_documents":dense_seconds,
                "query_embedding_once":query_seconds,"six_queries_rank_all_methods":query_rank_seconds},
            "chapter_metrics":chapter_metrics,"questions":question_results}
        save_json(OUT / f"{name}-results.json", result)
        configs.append({k:result[k] for k in ["config","token_lengths","normalization","timing_seconds","chapter_metrics"]})
        print("RESULT",name,json.dumps(chapter_metrics,ensure_ascii=False),flush=True)

    large_chunks = chunks_for(text, chapters, 1024, 1024)
    probe = max(large_chunks, key=lambda c:len(tokenizer("passage: "+c["text"],truncation=False)["input_ids"]))
    prefixed = "passage: "+probe["text"]
    full_ids = tokenizer(prefixed,truncation=False)["input_ids"]
    encoded = tokenizer(prefixed,max_length=512,truncation=True,return_offsets_mapping=True)
    last_char = max(end for start,end in encoded["offset_mapping"])
    save_json(OUT / "tokenizer-boundary-example.json", {
        "size_characters":1024,"prefix":"passage: ","source_chunk":probe,
        "full_token_count":len(full_ids),"encoded_token_count":len(encoded["input_ids"]),
        "last_visible_character_offset_in_original_chunk":max(0,last_char-len("passage: ")),
        "model_visible_text":prefixed[:last_char],
        "text_after_truncation_boundary":prefixed[last_char:]})
    cosine = lambda a,b:float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    bm25_tf = lambda tf,ratio: tf*2.5/(tf+1.5*(.25+.75*ratio))
    toy = {"cosine_apple_banana":cosine([2.8,5.2],[1.8,3.8]),
           "cosine_apple_car":cosine([2.8,5.2],[5.7,1.3]),
           "bm25_tf_length_factors":[{"tf":tf,"doc_length_over_average":ratio,
                                      "factor_before_idf":bm25_tf(tf,ratio)}
                                     for ratio in [1,2] for tf in [1,2,4]]}
    save_json(OUT / "summary.json",{"scope":{"book_characters":len(full_text),
         "first_16_chapters_characters":len(text),"public_indices_zero_based":[q["public_index_zero_based"] for q in queries]},
         "versions":{"python":platform.python_version(),"torch":torch.__version__,
           "transformers":metadata.version("transformers"),"numpy":np.__version__,
           "jieba":metadata.version("jieba"),"rank-bm25":metadata.version("rank-bm25")},
         "model_id":"intfloat/multilingual-e5-small","model_layers":12,"embedding_dimensions":384,
         "query_token_lengths":query_lengths,"configurations":configs,"calculated_examples":toy,
         "elapsed_seconds":time.perf_counter()-started})
    print("FINISHED",round(time.perf_counter()-started,3),"seconds",flush=True)

if __name__ == "__main__":
    main()
