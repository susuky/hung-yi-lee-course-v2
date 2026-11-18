"""2025 Spring Bonus: public Puyuma examples and transparent metric replays.
Run with .qa/torch-env/Scripts/python.exe. No model calls or competition files.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import ast
import csv
import io
import json
import math
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    "scores": {"pyu_zh_bleu": 40.0, "zh_pyu_bleu": 20.0,
               "pyu_zh_chrf": 60.0, "zh_pyu_chrf": 30.0},
    "test_counts": {"pyu_zh": 145, "zh_pyu": 60},
    "reference": "tratrima' ku za vurasi.",
    "delete_token": "ku", "repeat_token": "ku", "repeat_count": 2,
    "chrf_beta": 2, "char_order": 6,
    "morphology_reference": "puwa-terekuk-an",
    "morphology_hypotheses": ["terekuk", "puwa-terekuk", "puwa-terekuk-an"],
    "retrieval_query": "puwa-terekuk-an", "retrieval_k": 3, "duplicate_copies": 2,
}
PAIRS = [
    {"id": "slide03-greeting", "pyu": "‘inava u ziya?", "zh": "你好嗎？",
     "en": None, "origin": "Official bonus.pdf p3; original opening character U+2018"},
    {"id": "slide03-name", "pyu": "i Ulin ku ngadan.", "zh": "我的名字是 Ulin。",
     "en": None, "origin": "Official bonus.pdf p3"},
    {"id": "slide06-potato", "pyu": "tratrima' ku za vurasi.", "zh": "我要買地瓜。",
     "en": "I want to buy sweet potatoes.", "origin": "Official bonus.pdf p6"},
]
LEXICON = [
    {"id": "slide07-warm", "pyu": "sadeku", "zh": "暖和", "en": "warm",
     "origin": "Official bonus.pdf p7"},
    {"id": "slide07-rice", "pyu": "Kinaveras", "zh": "糯米飯", "en": None,
     "origin": "Official bonus.pdf p7"},
    {"id": "slide16-chicken", "pyu": "terekuk", "zh": "雞", "en": None,
     "origin": "Official bonus.pdf p16, morphology example"},
    {"id": "slide16-catch", "pyu": "puwa-terekuk", "zh": "抓雞", "en": None,
     "origin": "Official bonus.pdf p16, hyphens mark morpheme boundaries"},
    {"id": "slide16-coop", "pyu": "puwa-terekuk-an", "zh": "雞舍", "en": None,
     "origin": "Official bonus.pdf p16, hyphens mark morpheme boundaries"},
    {"id": "grammar26-motorcycle", "pyu": "otobay", "zh": "機車", "en": None,
     "origin": "鄧芳青 2016《卑南語語法概論》printed p26/viewer p48; 知本卑南語"},
]
PUBLIC_TEST_INPUTS = [
    {"src_lang": "pyu", "tgt_lang": "zh", "source_text": "ai, marepana'uwa ta ziya."},
    {"src_lang": "pyu", "tgt_lang": "zh",
     "source_text": "alamu uturik mapiya, ikalalup murung za kiyakarukarunan."},
    {"src_lang": "zh", "tgt_lang": "pyu", "source_text": "我沒有摩托車。"},
    {"src_lang": "zh", "tgt_lang": "pyu", "source_text": "這包米多少錢？"},
]
PAPER_ABLATION = [
    {"condition": "BOOK_all", "label": "整本文法書", "tokens_nltk": 99600,
     "eng_kgv": 34.4, "kgv_eng": 34.4},
    {"condition": "BOOK_para", "label": "書中雙語片段", "tokens_nltk": 18300,
     "eng_kgv": 30.8, "kgv_eng": 34.7},
    {"condition": "PARA_IGT_book", "label": "整理成例句＋詞素註解", "tokens_nltk": 22700,
     "eng_kgv": 33.7, "kgv_eng": 32.8},
    {"condition": "BOOK_nonpara", "label": "去除雙語片段的說明", "tokens_nltk": 81300,
     "eng_kgv": 22.6, "kgv_eng": 27.5},
]

def normalize_apostrophes(text):
    """Explicit teaching choice: keep the character, unify its shape."""
    return text.replace("‘", "'").replace("’", "'")

def token_ngrams(tokens, n):
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))

def bleu_detail(hypothesis, reference, tokenize="13a", smooth="exp",
                effective_order=False, max_order=4):
    metric = BLEU(tokenize=tokenize, smooth_method=smooth,
                  effective_order=effective_order, max_ngram_order=max_order)
    hyp_tokens = metric.tokenizer(hypothesis).split()
    ref_tokens = metric.tokenizer(reference).split()
    counts, totals, entries = [], [], []
    for n in range(1, max_order+1):
        h, r = token_ngrams(hyp_tokens, n), token_ngrams(ref_tokens, n)
        match = sum((h & r).values())
        counts.append(match); totals.append(sum(h.values()))
        entries.append([{"ngram": " ".join(g), "hyp": c, "ref": r[g],
                         "clipped": min(c, r[g])} for g, c in h.items()])
    c, rlen = len(hyp_tokens), len(ref_tokens)
    bp = math.exp(1-rlen/c) if 0 < c < rlen else (0.0 if c == 0 else 1.0)
    precisions, smoothing_factor = [], 1
    for match, total in zip(counts, totals):
        if total == 0:
            break
        if match:
            p = match/total
        elif smooth == "exp":
            smoothing_factor *= 2
            p = 1/(smoothing_factor*total)
        else:
            p = 0.0
        precisions.append(p)
    used = len(precisions) if effective_order else max_order
    ps = precisions + [0.0]*(used-len(precisions))
    manual = (100*bp*math.exp(sum(math.log(p) for p in ps)/used)
              if used and any(counts) and all(p > 0 for p in ps) else 0.0)
    score = metric.corpus_score([hypothesis], [[reference]])
    return {"hypothesis": hypothesis, "reference": reference, "tokenize": tokenize,
            "smooth": smooth, "effective_order": effective_order,
            "hyp_tokens": hyp_tokens, "ref_tokens": ref_tokens,
            "counts": counts, "totals": totals, "ngrams": entries,
            "precisions": score.precisions, "bp": bp, "sys_len": c, "ref_len": rlen,
            "score": score.score, "manual_score": manual,
            "absolute_error": abs(score.score-manual)}

def chrf_detail(hypothesis, reference, beta=2, char_order=6, whitespace=False):
    htext = hypothesis if whitespace else "".join(hypothesis.split())
    rtext = reference if whitespace else "".join(reference.split())
    rows = []
    for n in range(1, char_order+1):
        h = Counter(htext[i:i+n] for i in range(len(htext)-n+1))
        r = Counter(rtext[i:i+n] for i in range(len(rtext)-n+1))
        nh, nr, nm = sum(h.values()), sum(r.values()), sum((h & r).values())
        rows.append({"order": n, "hyp": nh, "ref": nr, "match": nm,
                     "precision": nm/nh if nh else 0, "recall": nm/nr if nr else 0})
    active = [x for x in rows if x["hyp"] and x["ref"]]
    p = sum(x["precision"] for x in active)/len(active) if active else 0.0
    r = sum(x["recall"] for x in active)/len(active) if active else 0.0
    f = 100*(1+beta*beta)*p*r/(beta*beta*p+r) if p+r else 0.0
    metric = CHRF(char_order=char_order, word_order=0, beta=beta,
                  whitespace=whitespace, lowercase=False, eps_smoothing=False)
    score = metric.corpus_score([hypothesis], [[reference]]).score
    return {"hypothesis": hypothesis, "reference": reference,
            "beta": beta, "char_order": char_order, "whitespace": whitespace,
            "rows": rows, "mean_precision": p, "mean_recall": r,
            "score": score, "manual_score": f, "absolute_error": abs(score-f)}

def aggregation(scores, counts):
    macro = sum(scores.values())/len(scores)
    means = {d: (scores[d+"_bleu"]+scores[d+"_chrf"])/2
             for d in ["pyu_zh", "zh_pyu"]}
    weighted = sum(means[d]*counts[d] for d in means)/sum(counts.values())
    return {"scores": scores, "test_counts": counts, "direction_means": means,
            "official_four_score_mean": macro,
            "count_weighted_comparison": weighted,
            "score_weights": {k: 1/len(scores) for k in scores}}

def make_bleu_candidates(cfg):
    tokens = cfg["reference"].split()
    deleted = tokens.copy()
    if cfg["delete_token"] in deleted:
        deleted.remove(cfg["delete_token"])
    repeated = tokens.copy()
    if cfg["repeat_token"] in repeated:
        i = repeated.index(cfg["repeat_token"])
        repeated[i:i+1] = [cfg["repeat_token"]]*cfg["repeat_count"]
    # Reverse lexical tokens while leaving the final punctuation as punctuation.
    metric = BLEU(tokenize="13a")
    ts = metric.tokenizer(cfg["reference"]).split()
    tail = ts[-1] if ts and ts[-1] in [".", "?", "!", "。", "？", "！"] else ""
    lexical = ts[:-1] if tail else ts
    reversed_text = " ".join(reversed(lexical)) + tail
    variants = [("原句", cfg["reference"]), ("刪掉一個詞", " ".join(deleted)),
                ("重複一個詞", " ".join(repeated)), ("反轉詞序", reversed_text)]
    return [{"label": label, **bleu_detail(hyp, cfg["reference"])}
            for label, hyp in variants]

def corpus_demo():
    # These are deliberately edited public sentences, not generated model outputs.
    pyu_refs = [x["pyu"] for x in PAIRS]
    zh_refs = [x["zh"] for x in PAIRS]
    pyu_hyps = [pyu_refs[0], "i Ulin ngadan.", "tratrima' ku ku za vurasi."]
    zh_hyps = [zh_refs[0], "我的名字是Ulin。", "我要地瓜。"]
    result = {}
    for direction, hyps, refs, tok in [
        ("zh_pyu", pyu_hyps, pyu_refs, "13a"),
        ("pyu_zh", zh_hyps, zh_refs, "zh")]:
        metric = BLEU(tokenize=tok, smooth_method="exp", effective_order=False)
        b = metric.corpus_score(hyps, [refs])
        per_sentence = [bleu_detail(h, r, tok, effective_order=True)["score"]
                        for h, r in zip(hyps, refs)]
        chrf = CHRF(beta=2, char_order=6, word_order=0).corpus_score(hyps, [refs]).score
        result[direction] = {"hypotheses": hyps, "references": refs, "tokenizer": tok,
                             "corpus_bleu": b.score, "chrf": chrf,
                             "counts": b.counts, "totals": b.totals,
                             "sys_len": b.sys_len, "ref_len": b.ref_len, "bp": b.bp,
                             "sentence_bleu_effective": per_sentence,
                             "mean_sentence_bleu": sum(per_sentence)/len(per_sentence)}
    scores = {f"{d}_{m}": result[d]["corpus_bleu" if m == "bleu" else "chrf"]
              for d in ["pyu_zh", "zh_pyu"] for m in ["bleu", "chrf"]}
    result["four_score_mean"] = sum(scores.values())/4
    return result

def orthography_demo():
    reference = PAIRS[0]["pyu"]
    variants = [("原字形", reference),
                ("開頭彎撇號改直撇號", normalize_apostrophes(reference)),
                ("刪除開頭撇號", reference[1:]),
                ("只改成大寫", reference.upper()),
                ("移除所有空白", "".join(reference.split()))]
    rows = []
    for label, hyp in variants:
        rows.append({"label": label, "hypothesis": hyp, "reference": reference,
                     "bleu13a": bleu_detail(hyp, reference, effective_order=True)["score"],
                     "chrf2": chrf_detail(hyp, reference)["score"],
                     "chrf2_both_apostrophes_normalized": chrf_detail(
                         normalize_apostrophes(hyp), normalize_apostrophes(reference))["score"]})
    chinese = [{"tokenizer": t, **bleu_detail("我要地瓜。", "我要買地瓜。", t)}
               for t in ["13a", "zh"]]
    short = [bleu_detail("terekuk", "terekuk", effective_order=e) for e in [False, True]]
    return {"apostrophes": rows, "chinese": chinese, "one_word_exact": short}

def search_features(text):
    text = "".join(normalize_apostrophes(text).lower().split())
    return {text[i:i+n] for n in [1, 2] for i in range(len(text)-n+1)}

def retrieval_score(query, term):
    q, t = search_features(query), search_features(term)
    return 2*len(q & t)/(len(q)+len(t)) if q or t else 0.0

def deduplicate_entries(entries):
    # Exact content tuples retain distinct meanings and spellings.
    seen, output = set(), []
    for entry in entries:
        key = (entry["pyu"], entry["zh"], entry.get("en"))
        if key not in seen:
            seen.add(key); output.append(entry.copy())
    return output

def retrieve(query, entries, src_lang, k):
    ranked = [(retrieval_score(query, row[src_lang]), i, row) for i, row in enumerate(entries)]
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return [{"score": s, **row} for s, _, row in ranked[:k] if s > 0]

def retrieval_demo(cfg):
    copies = [LEXICON[4].copy() for _ in range(cfg["duplicate_copies"])]
    entries = LEXICON + copies
    unique = deduplicate_entries(entries)
    raw = retrieve(cfg["retrieval_query"], entries, "pyu", cfg["retrieval_k"])
    cleaned = retrieve(cfg["retrieval_query"], unique, "pyu", cfg["retrieval_k"])
    return {"query": cfg["retrieval_query"], "k": cfg["retrieval_k"],
            "inserted_demo_duplicate_copies": cfg["duplicate_copies"],
            "raw_entry_count": len(entries), "unique_entry_count": len(unique),
            "raw_top_k": raw, "deduplicated_top_k": cleaned,
            "raw_unique_hits": len({(x["pyu"],x["zh"]) for x in raw}),
            "deduplicated_unique_hits": len({(x["pyu"],x["zh"]) for x in cleaned}),
            "synonym_queries": {q: retrieve(q, LEXICON, "zh", 2)
                                for q in ["摩托車", "機車"]}}

def build_prompt(source, src_lang, tgt_lang, k=3):
    words = retrieve(source, LEXICON, src_lang, k)
    examples = retrieve(source, PAIRS, src_lang, k)
    names = {"pyu": "卑南語", "zh": "繁體中文"}
    packet = {"source_text": source, "src_lang": src_lang, "tgt_lang": tgt_lang,
              "lexicon": words, "examples": examples}
    prompt = (f"請把以下{names[src_lang]}句子翻成{names[tgt_lang]}。最終只輸出譯文。\n"
              f"待譯句：{source}\n\n"
              "可參考的詞條與完整例句（每筆保留來源）：\n"
              + json.dumps({"詞條": words, "例句": examples}, ensure_ascii=False, indent=2)
              + f"\n\n待譯句：{source}\n{names[tgt_lang]}譯文：")
    return {**packet, "prompt": prompt}

def public_lookup_translator(job):
    """Exact known phrase lookup for replaying the file pipeline."""
    for pair in PAIRS:
        if job["source_text"] == pair[job["src_lang"]]:
            return pair[job["tgt_lang"]]
    raise KeyError(job["source_text"])

def run_jobs(jobs, translator):
    return {job["ID"]: translator(job) for job in jobs}

def submission_csv(original_jobs, answers_by_id):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["ID", "answer"])
    for job in original_jobs:
        writer.writerow([job["ID"], answers_by_id[job["ID"]]])
    return stream.getvalue()

def submission_demo():
    # IDs follow the slide's direction boundary for a six-row teaching fixture.
    jobs = [{"ID": base+i, "source_text": row[src], "src_lang": src, "tgt_lang": tgt,
             "public_pair": row["id"]}
            for src,tgt,base in [("zh","pyu",1),("pyu","zh",61)]
            for i,row in enumerate(PAIRS)]
    processing_order = list(reversed(jobs))
    answers = run_jobs(processing_order, public_lookup_translator)
    csv_text = submission_csv(jobs, answers)
    return {"kind": "six_public_phrase_lookup_rows",
            "jobs": jobs, "processing_ids": [j["ID"] for j in processing_order],
            "written_ids": [j["ID"] for j in jobs], "csv": csv_text,
            "reference_scope": "Slide examples replayed by exact lookup; these are not official test answers."}

def split_demo():
    rows = [dict(row) for row in PAIRS] + [dict(PAIRS[2])]
    naive_train, naive_valid = rows[:3], rows[3:]
    overlap = set((x["pyu"],x["zh"]) for x in naive_train) & set(
        (x["pyu"],x["zh"]) for x in naive_valid)
    unique = deduplicate_entries(rows)
    train, valid = unique[:2], unique[2:]
    return {"demo_rows": len(rows), "unique_pairs": len(unique),
            "naive_train_rows":len(naive_train),"naive_valid_rows":len(naive_valid),
            "naive_overlap": [list(x) for x in overlap],
            "grouped_train_ids":[x["id"] for x in train],
            "grouped_valid_ids":[x["id"] for x in valid],
            "bidirectional_train_samples":2*len(train),
            "bidirectional_valid_samples":2*len(valid)}

def nllb_language_check():
    path = ROOT/"sources/code/spring-bonus-puyuma2025/tokenization_nllb_4_49_0.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    codes = next(ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name)
                    and t.id=="FAIRSEQ_LANGUAGE_CODES" for t in n.targets))
    return {"transformers_source_version":"4.49.0", "language_script_codes":len(codes),
            "pyu_codes":[x for x in codes if x.startswith("pyu_")],
            "contains_zho_Hant":"zho_Hant" in codes,
            "example_austronesian_codes":[x for x in ["ind_Latn","jav_Latn","tgl_Latn","fij_Latn"] if x in codes]}

def run_all(config=None, output_dir=None):
    cfg = {**DEFAULTS, **(config or {})}
    output_dir = Path(output_dir or ROOT/"experiments/output/spring-bonus-puyuma2025")
    output_dir.mkdir(parents=True, exist_ok=True)
    morph = [chrf_detail(h,cfg["morphology_reference"],cfg["chrf_beta"],cfg["char_order"])
             for h in cfg["morphology_hypotheses"]]
    sensitivity = [{"beta": beta, "rows":[chrf_detail(h,cfg["morphology_reference"],beta,cfg["char_order"])
                    for h in cfg["morphology_hypotheses"]]} for beta in [1,2,3]]
    result = {
        "scope":"Public-source arithmetic and deterministic pipeline; no competition dataset/model inference.",
        "package":{"sacrebleu":sacrebleu.__version__},
        "config":cfg,"public_pairs":PAIRS,"public_lexicon":LEXICON,
        "aggregation":aggregation(cfg["scores"],cfg["test_counts"]),
        "bleu_candidates":make_bleu_candidates(cfg),
        "chrf_morphology":morph,"beta_sensitivity":sensitivity,
        "orthography":orthography_demo(),"corpus":corpus_demo(),
        "retrieval":retrieval_demo(cfg),"split":split_demo(),
        "submission":submission_demo(),"nllb":nllb_language_check(),
        "paper_ablation":{"source":"ICLR 2025 Aycock et al., Table 2, PDF p6",
                          "model":"Gemini-1.5-Flash-001","test_sentences_each_direction":100,
                          "metric":"chrF++","rows":PAPER_ABLATION,
                          "compared_with_whole_book":[
                              {"condition":row["condition"],
                               "token_reduction":1-row["tokens_nltk"]/PAPER_ABLATION[0]["tokens_nltk"],
                               "whole_book_divided_by_condition_tokens":PAPER_ABLATION[0]["tokens_nltk"]/row["tokens_nltk"],
                               "eng_kgv_difference":row["eng_kgv"]-PAPER_ABLATION[0]["eng_kgv"],
                               "kgv_eng_difference":row["kgv_eng"]-PAPER_ABLATION[0]["kgv_eng"]}
                              for row in PAPER_ABLATION[1:]]},
    }
    all_details=result["bleu_candidates"]+morph
    result["manual_metric_max_abs_error"]=max(x["absolute_error"] for x in all_details)
    (output_dir/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    (output_dir/"public-phrase-demo.csv").write_text(result["submission"]["csv"],encoding="utf-8")
    packets=[build_prompt(**x,k=cfg["retrieval_k"]) for x in
             [{"source":x["source_text"],"src_lang":x["src_lang"],"tgt_lang":x["tgt_lang"]}
              for x in PUBLIC_TEST_INPUTS]]
    (output_dir/"public-test-prompts.json").write_text(json.dumps(packets,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    r=run_all()
    print(json.dumps({"scores":r["aggregation"],"metric_max_error":r["manual_metric_max_abs_error"],
                      "bleu":[(x["label"],x["score"]) for x in r["bleu_candidates"]],
                      "chrf":[(x["hypothesis"],x["score"]) for x in r["chrf_morphology"]],
                      "corpus":{k:v if k=="four_score_mean" else
                                {f:v[f] for f in ["corpus_bleu","chrf","mean_sentence_bleu","counts","totals","bp"]}
                                for k,v in r["corpus"].items()},
                      "nllb":r["nllb"]},ensure_ascii=False,indent=2))
