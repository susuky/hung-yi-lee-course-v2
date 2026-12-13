"""2025 春季第一講的可重算算例。數據由本檔輸入計算。"""
from pathlib import Path
from itertools import product
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = {
    "digit_base": 10,
    "triple": [7, 8, 9],
    "languages": 7000,
    "tree": ["S", ["NP", "deep", "learning"], ["VP", "is", ["ADJV", "very", "powerful"]]],
    "target_phrase": "全世界最帥的人",
    "repeat_original": 10,
    "feedback_order": [0, 1, 2],
}

def lookup_example(base, triple):
    digits = range(base)
    flat = {(a, b, c): a+b+c for a, b, c in product(digits, repeat=3)}
    first = {(a, b): a+b for a, b in product(digits, repeat=2)}
    shared = {(s, d): s+d for s in range(2*base-1) for d in digits}
    second = shared.copy()
    separate_errors = shared_errors = 0
    for (a, b, c), answer in flat.items():
        separate_errors += second[first[a, b], c] != answer
        shared_errors += shared[shared[a, b], c] != answer
    a, b, c = triple
    intermediate = first[a, b]
    return {
        "base": base, "triple": triple,
        "entries": {"flat": len(flat), "first": len(first), "second": len(shared),
                    "two_tables": len(first)+len(shared), "shared": len(shared)},
        "lookups_per_input": {"flat": 1, "two_tables": 2, "shared": 2},
        "tested_inputs": len(flat), "separate_errors": int(separate_errors),
        "shared_errors": int(shared_errors),
        "trace": {"first_lookup": [a, b], "intermediate": intermediate,
                  "second_lookup": [intermediate, c], "answer": shared[intermediate, c]},
        "first_table": [[first[a, b] for b in digits] for a in digits],
        "shared_table": [[shared[s, d] for d in digits] for s in range(2*base-1)],
        "two_table_reduction": 1-(len(first)+len(shared))/len(flat),
        "shared_reduction": 1-len(shared)/len(flat),
    }

def serialize_tree(tree):
    if isinstance(tree, str):
        return [tree]
    return ["(", tree[0], *[token for child in tree[1:] for token in serialize_tree(child)], ")"]

def parse_tree(tokens):
    def read(i):
        if tokens[i] != "(":
            return tokens[i], i+1
        label = tokens[i+1]
        children = []
        j = i+2
        while tokens[j] != ")":
            child, j = read(j)
            children.append(child)
        return [label, *children], j+1
    result, end = read(0)
    assert end == len(tokens)
    return result

def tree_example(tree):
    tokens = serialize_tree(tree)
    depth = 0
    levels = []
    for token in tokens:
        depth += (token == "(") - (token == ")")
        levels.append(depth)
    restored = parse_tree(tokens)
    def leaves(node):
        return [node] if isinstance(node, str) else [word for child in node[1:] for word in leaves(child)]
    return {"tree": tree, "tokens": tokens, "serialized": " ".join(tokens),
            "depth_after_token": levels, "max_depth": max(levels),
            "restored": restored, "round_trip_equal": restored == tree,
            "leaf_words": leaves(tree)}

def language_example(n):
    sample_n = sorted({k for k in [2, 3, 10, 100, 1000, n] if k <= n})
    return {"languages": n, "directed_pairs": n*(n-1), "including_identity": n*n,
            "identity_pairs": n, "shared_model_count": 1,
            "curve": [{"languages": k, "pairs": k*(k-1)} for k in sample_n]}

def rule_example(phrase, repeat_original, feedback_order):
    original = "誰是"+phrase
    questions = [
        {"name": "原題", "text": original, "desired": 1},
        {"name": "改寫", "text": phrase+"是誰", "desired": 1},
        {"name": "其他人物", "text": "誰是美國總統", "desired": 0},
        {"name": "其他物件", "text": "誰是最帥的貓", "desired": 0},
        {"name": "無關問題", "text": "請解釋梯度下降", "desired": 0},
    ]
    rules = [
        ("只認原題", lambda q: q == original),
        ("辨認核心片語", lambda q: phrase in q),
        ("看到誰是就回答", lambda q: q.startswith("誰是")),
        ("每題都同一回答", lambda q: True),
    ]
    predictions = [[int(rule(q["text"])) for q in questions] for _, rule in rules]
    desired = [q["desired"] for q in questions]
    def consistent(indices):
        return [i for i, row in enumerate(predictions)
                if all(row[j] == desired[j] for j in indices)]
    stages = []
    observed = []
    for j in feedback_order:
        observed.append(j)
        kept = consistent(observed)
        stages.append({"question_index": j, "question": questions[j]["name"],
                       "observed": observed.copy(), "survivor_indices": kept,
                       "survivor_count": len(kept)})
    repeated = consistent([0]*repeat_original)
    return {"questions": questions, "rule_names": [name for name, _ in rules],
            "predictions": predictions, "desired": desired,
            "feedback_order": feedback_order, "stages": stages,
            "repeat_original": repeat_original,
            "repeated_survivor_indices": repeated, "repeated_survivor_count": len(repeated),
            "note": "1 表示輸出指定名字；0 表示沿用原本回應。四個規則為手工指定。"}

def s1_arithmetic():
    n, before, after = 30, 15, 17
    return {"source": "s1 arXiv:2501.19393v1 Table 1; AIME24",
            "questions": n, "correct_before": before, "correct_after": after,
            "percent_before": 100*before/n, "percent_after": 100*after/n,
            "percentage_point_change": 100*(after-before)/n,
            "relative_change": (after-before)/before}

def run(config=None, out_dir=None):
    cfg = json.loads(json.dumps(DEFAULT if config is None else config))
    result = {"config": cfg, "lookup": lookup_example(cfg["digit_base"], cfg["triple"]),
              "tree": tree_example(cfg["tree"]),
              "languages": language_example(cfg["languages"]),
              "rules": rule_example(cfg["target_phrase"], cfg["repeat_original"], cfg["feedback_order"]),
              "s1": s1_arithmetic()}
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result

if __name__ == "__main__":
    r = run(out_dir=ROOT/"experiments/output/spring-intro-genai2025")
    print(json.dumps({"entries": r["lookup"]["entries"],
                      "all_inputs": r["lookup"]["tested_inputs"],
                      "errors": [r["lookup"]["separate_errors"], r["lookup"]["shared_errors"]],
                      "tree_tokens": len(r["tree"]["tokens"]),
                      "pairs": r["languages"]["directed_pairs"],
                      "survivors": [s["survivor_count"] for s in r["rules"]["stages"]],
                      "s1": r["s1"]}, ensure_ascii=False, indent=2))
