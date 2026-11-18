"""Explicit examples for the 2023-03 classroom questions."""
from pathlib import Path
import argparse, json

def set_scores(reference, prediction):
    reference, prediction = set(reference), set(prediction)
    matched = len(reference & prediction)
    precision = matched / len(prediction)
    recall = matched / len(reference)
    f1 = 2 * matched / (len(reference) + len(prediction))
    return dict(matched=matched, reference_count=len(reference),
                prediction_count=len(prediction), precision=precision, recall=recall, f1=f1)

def run():
    people = ["小林", "青禾公司", "新竹"]
    relation = [("小林", "任職", "青禾公司"), ("小林", "居住", "新竹")]
    predicted_people = ["小林", "青禾公司", "台北"]
    predicted_relation = [("青禾公司", "任職", "小林"), ("小林", "居住", "台北")]
    x = [0., 2., 8., 10.]
    mean = sum(x) / len(x)
    variance_mle = sum((v-mean)**2 for v in x) / len(x)
    return dict(
        source="Hand-defined examples prompted by live questions; no model inference.",
        entity_example=dict(sentence="小林任職青禾公司，住在新竹。",
            reference=people, prediction=predicted_people,
            scores=set_scores(people, predicted_people)),
        relation_example=dict(reference=relation, prediction=predicted_relation,
            scores=set_scores(relation, predicted_relation)),
        correct_entities_wrong_edges=dict(
            entity_scores=set_scores(people, people),
            relation_scores=set_scores(relation, [
                ("青禾公司", "任職", "小林"), ("新竹", "居住", "小林")])),
        single_gaussian=dict(data=x, count=len(x), mean=mean,
                             variance_mle=variance_mle, denominator=len(x)),
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
        default=Path("experiments/output/ml2023-largelm/live-questions/results.json"))
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
