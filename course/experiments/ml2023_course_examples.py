"""Recompute the numerical examples in the 2023 course guide."""
import json
from pathlib import Path

def accuracy(truth, prediction):
    return sum(a == b for a, b in zip(truth, prediction)) / len(truth)

scores = [10, 9.5, 9, 9, 8.5, 8, 8, 7.5, 7, 6, 5.5, 4, 3, 2, 0]
selected = sorted(scores, reverse=True)[:10]
truth = ["poki", "poki", "digi", "poki", "digi", "digi"]
prediction = ["poki", "digi", "digi", "digi", "digi", "poki"]
penalized_scores = scores.copy()
penalized_scores[0] = 0
result = {
    "scores": scores,
    "selected_best_ten": selected,
    "course_score": sum(selected),
    "all_fifteen_sum": sum(scores),
    "truth": truth,
    "prediction": prediction,
    "public_accuracy": accuracy(truth[:3], prediction[:3]),
    "private_accuracy": accuracy(truth[3:], prediction[3:]),
    "after_assignment_zero": sum(sorted(penalized_scores, reverse=True)[:10]),
    "after_first_violation": round(sum(sorted(penalized_scores, reverse=True)[:10]) * 0.9, 2),
}
output = Path(__file__).resolve().parents[1] / "sources/notes/20261120-ml2023-course-examples.json"
output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
