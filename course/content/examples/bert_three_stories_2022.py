"""Numerical examples accompanying the BERT three-stories lesson."""
from collections import Counter
from itertools import groupby
from math import log
import json

def rank_scores(ranks):
    return {
        "mrr": sum(1 / r for r in ranks) / len(ranks),
        "top1": sum(r == 1 for r in ranks) / len(ranks),
        "inverse_mean_rank": len(ranks) / sum(ranks),
    }

def language_shift(h, source_mean, target_mean, alpha=1):
    return [x + alpha * (t - s) for x, s, t in zip(h, source_mean, target_mean)]

def collapse_runs(sequence):
    units, counts = [], []
    for unit, group in groupby(sequence):
        units.append(unit)
        counts.append(len(list(group)))
    return units, counts

def unit_span_to_time(counts, start, end, seconds_per_frame=0.02):
    """Unit indices include both endpoints; time interval is [start, end)."""
    return [
        seconds_per_frame * sum(counts[:start]),
        seconds_per_frame * sum(counts[:end + 1]),
    ]

def best_valid_span(start_probs, end_probs):
    score, start, end = max(
        (start_probs[s] * end_probs[e], s, e)
        for s in range(len(start_probs))
        for e in range(s, len(end_probs))
    )
    return {"start": start, "end": end, "joint_score": score}

def overlap_scores(gold, prediction):
    intersection = max(0, min(gold[1], prediction[1]) - max(gold[0], prediction[0]))
    gold_length = gold[1] - gold[0]
    predicted_length = prediction[1] - prediction[0]
    union = gold_length + predicted_length - intersection
    return {
        "overlap_seconds": intersection,
        "ff1": 2 * intersection / (gold_length + predicted_length),
        "aos": intersection / union,
    }

def paired_missing_candidates(visible):
    """One masked position in a sequence whose token counts are all even."""
    return sorted(token for token, count in Counter(visible).items() if count % 2)

def shuffle_missing_candidates(visible, block_length=4):
    """One known block, one masked position, distinct consecutive integers."""
    answers = []
    for lower in range(max(visible) - block_length + 1, min(visible) + 1):
        block = set(range(lower, lower + block_length))
        if set(visible).issubset(block):
            missing = block.difference(visible)
            if len(missing) == 1:
                answers.extend(missing)
    return sorted(set(answers))

def main():
    raw = [8, 8, 8, 2, 2, 5, 5, 5, 5, 5]
    units, counts = collapse_runs(raw)
    start_probs, end_probs = [0.1, 0.7, 0.2], [0.1, 0.2, 0.7]
    span = best_valid_span(start_probs, end_probs)
    mapping = {"A": "we", "T": "you", "C": "he", "G": "she"}
    result = {
        "rank_scores": rank_scores([1, 3, 2, 4]),
        "qa_overlap_f1": 2 * 1 * 0.75 / (1 + 0.75),
        "english_to_chinese": language_shift([2, 4], [1, 1], [3, 0]),
        "chinese_to_english": language_shift([4, 3], [3, 0], [1, 1]),
        "dna_mapping_AGAC": [mapping[c] for c in "AGAC"],
        "speech": {
            "raw_units": raw,
            "collapsed_units": units,
            "counts": counts,
            "valid_span": span,
            "time_seconds": unit_span_to_time(counts, span["start"], span["end"]),
            "span_loss": -log(start_probs[1]) - log(end_probs[2]),
            "three_minute_raw_frames": round(180 / 0.02),
        },
        "overlap": overlap_scores([1.0, 1.5], [1.2, 1.7]),
        "paired_one_missing": paired_missing_candidates([2, 9, 7, 2, 9, 2, 7]),
        "shuffle_unique": shuffle_missing_candidates([9, 11, 8]),
        "shuffle_ambiguous": shuffle_missing_candidates([9, 11, 10]),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
