"""Recompute the guide's invented scores and leaderboard example (Python stdlib)."""
import argparse
import csv
import json
from pathlib import Path

SCORES = [10, 10, 9.5, 9, 9, 8.5, 8, 8, 7.5, 7, 6.5, 6, 5, 0, 0]
TRUTH = [0, 1, 0, 1, 0, 1, 0, 1]
PREDICTIONS = {
    "A": [0, 1, 0, 1, 1, 0, 1, 0],
    "B": [0, 1, 1, 1, 0, 1, 1, 1],
    "C": [1, 0, 0, 1, 0, 1, 0, 1],
}
VALIDATION = {"A": 0.62, "B": 0.80, "C": 0.78}
PUBLIC = [0, 1, 2, 3]
PRIVATE = [4, 5, 6, 7]

def best_ten(scores):
    return sum(sorted(scores, reverse=True)[:10])

def name_matches(display_name, student_id):
    prefix, separator, suffix = display_name.partition("_")
    return separator == "_" and prefix == student_id

def accuracy(predictions, indices):
    return sum(predictions[i] == TRUTH[i] for i in indices) / len(indices)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("experiments/results/ml2021-course-guide"))
    parser.add_argument("--new-score", type=float, default=8.5,
                        help="Replace the last 0-point homework with this score.")
    args = parser.parse_args()
    if not 0 <= args.new_score <= 10:
        parser.error("--new-score must be between 0 and 10.")
    args.out.mkdir(parents=True, exist_ok=True)
    improved = SCORES.copy()
    improved[-1] = args.new_score
    selected = sorted(VALIDATION, key=VALIDATION.get, reverse=True)[:2]
    rows = []
    for name, predictions in PREDICTIONS.items():
        rows.append({
            "model": name,
            "validation_accuracy": VALIDATION[name],
            "public_accuracy": accuracy(predictions, PUBLIC),
            "private_accuracy": accuracy(predictions, PRIVATE),
            "selected_before_deadline": name in selected,
        })
        with (args.out / f"submission_{name}.csv").open(
                "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["id", "label"])
            writer.writerows(enumerate(predictions))
    result = {
        "description": "Author-created example; not a historical student result.",
        "scores": {
            "input": SCORES,
            "all_fifteen_sum": sum(SCORES),
            "best_ten": sorted(SCORES, reverse=True)[:10],
            "course_total": best_ten(SCORES),
            "first_violation_total": round(best_ten(SCORES) * 0.9, 2),
            "replacement": args.new_score,
            "improved_total": best_ten(improved),
            "all_fifteen_at_9_5": best_ten([9.5] * 15),
            "ten_perfect_five_zero": best_ten([10] * 10 + [0] * 5),
        },
        "display_names": {
            name: name_matches(name, "b93901106")
            for name in ["b93901106_pui pui", "b93901106_",
                         "b93901106 puipui", "puipui_b93901106"]
        },
        "leaderboard": {
            "truth": TRUTH,
            "public_ids": PUBLIC,
            "private_ids": PRIVATE,
            "predictions": PREDICTIONS,
            "selection_rule": "Choose the two highest validation scores.",
            "selected_before_deadline": selected,
            "rows": rows,
        },
        "daily_quota": {
            "limit_in_2021_course_page": 5,
            "attempt_numbers": list(range(1, 7)),
            "within_quota": [attempt <= 5 for attempt in range(1, 7)],
        },
    }
    target = args.out / "results.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("Saved:", target)

if __name__ == "__main__":
    main()
