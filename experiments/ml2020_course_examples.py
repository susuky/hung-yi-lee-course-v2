"""Worked examples for the 2020 course guide; Python standard library only."""
from pathlib import Path
import argparse
import csv
import json

SCORES = [10, 9.5, 8, 7, 10, 6, 9, 8.5, 0, 9, 7.5, 0, 10, 8, 0]
LABELS = [0, 0, 1, 1, 0, 1, 0, 1]
PREDICTIONS = {
    "A": [0, 0, 1, 1, 1, 0, 0, 0],
    "B": [0, 1, 1, 1, 0, 1, 1, 1],
    "C": [1, 0, 0, 1, 0, 1, 0, 1],
}
VALIDATION = {"A": 0.65, "B": 0.85, "C": 0.80}

def late_score(original, hours):
    return original * (0.985 ** hours) if hours <= 72 else 0.0

def top_ten(scores):
    chosen = sorted(scores, reverse=True)[:10]
    return {"selected": chosen, "total": sum(chosen)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-score", type=float, default=9)
    parser.add_argument("--late-hours", type=float, default=24)
    parser.add_argument("--original-score", type=float, default=10)
    parser.add_argument("--out", type=Path, default=Path("experiments/results/ml2020-course-guide"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    changed = SCORES.copy()
    changed[-1] = args.new_score
    predictions = {}
    for name, pred in PREDICTIONS.items():
        public = sum(x == y for x, y in zip(LABELS[:4], pred[:4])) / 4
        private = sum(x == y for x, y in zip(LABELS[4:], pred[4:])) / 4
        predictions[name] = {"validation": VALIDATION[name], "public": public, "private": private}
        with (args.out / ("submission_" + name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "label"])
            writer.writerows(enumerate(pred, start=1))
    selected = sorted(VALIDATION, key=VALIDATION.get, reverse=True)[:2]
    result = {
        "source": "Author-designed numeric examples; 2020 grading formulas from rule.pdf pages 23-25.",
        "loss_four_animals": {"labels": ["Cat", "Cat", "Dog", "Dog"], "all_dog_error_rate": 2 / 4, "matching_error_rate": 0 / 4},
        "scores": SCORES,
        "original_top_ten": top_ten(SCORES),
        "edited_hw15": args.new_score,
        "changed_top_ten": top_ten(changed),
        "late_score_selected": {"original": args.original_score, "hours": args.late_hours, "factor": late_score(1, args.late_hours), "score": late_score(args.original_score, args.late_hours)},
        "late_table": [{"hours": h, "factor": late_score(1, h), "score_from_10": late_score(10, h)} for h in [0, 1, 24, 48, 71.5, 72, 72.01, 73]],
        "remedy_example": {"unaffected_report": 6, "affected_competition_before_discount": 4, "discounted_competition": 4 * 0.8, "total": 6 + 4 * 0.8},
        "homework_example": {"public_simple": 1, "public_strong": 0, "private_simple": 1, "private_strong": 1, "report": 5, "total": 8},
        "test_labels_for_learning_example_only": LABELS,
        "predictions": predictions,
        "selected_by_validation": selected,
        "better_selected_private_accuracy": max(predictions[n]["private"] for n in selected),
        "remaining_regular_deadlines": [{"after": "2020-04-30", "remaining_hw": 9, "base_score_available": 90}, {"after": "2020-05-21", "remaining_hw": 6, "base_score_available": 60}, {"after": "2020-06-11", "remaining_hw": 3, "base_score_available": 30}],
    }
    (args.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
