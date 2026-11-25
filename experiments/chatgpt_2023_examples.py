"""2023 ChatGPT 三部曲的小實驗：條件抽樣、下一單位損失、回答評分、偵測器計數。"""
import json
import math
import random
from collections import Counter
from pathlib import Path

NEXT = {
    "": {"機": 0.6, "好": 0.4},
    "機": {"器": 0.8, "會": 0.2},
    "機器": {"學習": 1.0},
    "機器學習": {"。": 1.0},
    "機器學習。": {"<END>": 1.0},
    "機會": {"。": 1.0},
    "機會。": {"<END>": 1.0},
    "好": {"問題": 1.0},
    "好問題": {"。": 1.0},
    "好問題。": {"<END>": 1.0},
}

def generate(seed=None):
    rng = random.Random(seed)
    prefix, probability, steps = "", 1.0, []
    while True:
        distribution = NEXT[prefix]
        token = (max(distribution, key=distribution.get) if seed is None
                 else rng.choices(list(distribution), weights=list(distribution.values()))[0])
        probability *= distribution[token]
        steps.append({"input_prefix": prefix, "next_unit": token, "conditional_p": distribution[token]})
        if token == "<END>":
            return {"seed": seed, "text": prefix, "path_probability": round(probability, 6), "steps": steps}
        prefix += token

def char_f1(prediction, reference):
    overlap = sum((Counter(prediction) & Counter(reference)).values())
    precision = overlap / len(prediction)
    recall = overlap / len(reference)
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if overlap else 0.0,
            "exact_match": int(prediction == reference)}

def main():
    target_probabilities = [0.25, 0.5]
    tp, fp, tn, fn = 80, 90, 810, 20
    result = {
        "kind": "hand_specified_teaching_examples",
        "generation": [generate()] + [generate(seed) for seed in (0, 1, 7)],
        "target_sequence": {"probabilities": target_probabilities,
                            "sequence_probability": math.prod(target_probabilities),
                            "sum_negative_log_likelihood": -sum(math.log(p) for p in target_probabilities),
                            "mean_negative_log_likelihood": -sum(math.log(p) for p in target_probabilities) / 2},
        "answer_scoring": char_f1("玉山山", "玉山"),
        "detector": {"TP": tp, "FP": fp, "TN": tn, "FN": fn,
                     "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                     "false_positive_rate": fp / (fp + tn), "accuracy": (tp + tn) / (tp + fp + tn + fn)}
    }
    target = Path("sources/notes/20261120-chatgpt2023-experiment-results.json")
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
