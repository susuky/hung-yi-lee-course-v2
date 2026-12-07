"""Small, fully specified calculations accompanying the LAMOL lesson.

The teaching model is a shared linear autoregressive language model. Every
feature, starting parameter, random draw and update is exposed in the results.
"""
from __future__ import annotations

import json
import math
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np


def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


def pack_example(example, ans="ANS", eos="EOS"):
    prompt = list(example["prompt"])
    answer = list(example["answer"])
    cqa = prompt + [ans] + answer
    qa_targets = [None] * (len(prompt)) + answer + [eos]
    gen_input = [example["gen_token"]] + cqa
    gen_targets = cqa + [eos]
    return {
        "qa_input": cqa, "qa_targets": qa_targets,
        "qa_mask": [int(x is not None) for x in qa_targets],
        "lm_input": gen_input, "lm_targets": gen_targets,
        "lm_mask": [1] * len(gen_targets),
        "qa_positions": [{"position": i, "prefix": cqa[:i+1], "target": t,
                          "included": t is not None} for i, t in enumerate(qa_targets)],
        "lm_positions": [{"position": i, "prefix": gen_input[:i+1], "target": t,
                          "included": True} for i, t in enumerate(gen_targets)],
    }


def features(prefix, spec):
    last = prefix[-1]
    return np.asarray([1.0] + [float(prefix.count(c)) for c in spec["contexts"]]
                      + [float(last == t) for t in spec["input_tokens"]])


def model_rows(examples, spec):
    rows = {"qa": [], "lm": []}
    for ei, ex in enumerate(examples):
        packed = pack_example(ex)
        for head in ("qa", "lm"):
            for pos in packed[head + "_positions"]:
                if not pos["included"]:
                    continue
                rows[head].append({"example": ei, "position": pos["position"],
                                   "prefix": pos["prefix"], "target": pos["target"],
                                   "weight": spec["ans_weight"] if pos["target"] == "ANS" else 1.0})
    return rows


def loss_gradient(theta, examples, spec, lm_lambda, detailed=False):
    theta = np.asarray(theta, dtype=float)
    rows = model_rows(examples, spec)
    output = {}
    gradients = {}
    for head in ("qa", "lm"):
        denominator = sum(row["weight"] for row in rows[head])
        grad = np.zeros_like(theta)
        loss = 0.0
        details = []
        for row in rows[head]:
            phi = features(row["prefix"], spec)
            logits = phi @ theta
            prob = softmax(logits)
            target = spec["vocab"].index(row["target"])
            nll = -float(np.log(prob[target]))
            error = prob.copy()
            error[target] -= 1.0
            contribution = np.outer(phi, error) * row["weight"] / denominator
            loss += nll * row["weight"] / denominator
            grad += contribution
            if detailed:
                details.append(dict(row, features=phi.tolist(), logits=logits.tolist(),
                                    probabilities=prob.tolist(), nll=nll,
                                    weighted_nll=nll*row["weight"],
                                    contribution=contribution.tolist()))
        output[head] = {"loss": loss, "weight_sum": denominator, "target_count": len(rows[head]),
                        "gradient": grad.tolist()}
        if detailed:
            output[head]["rows"] = details
        gradients[head] = grad
    total_gradient = gradients["qa"] + lm_lambda * gradients["lm"]
    return dict(output, lm_lambda=lm_lambda, loss=output["qa"]["loss"] + lm_lambda*output["lm"]["loss"],
                gradient=total_gradient.tolist())


def filter_sample(logits, k, temperature, draw):
    scaled = np.asarray(logits, dtype=float) / temperature
    full = softmax(scaled)
    threshold = np.partition(scaled, -min(k, len(scaled)))[-min(k, len(scaled))]
    keep = scaled >= threshold
    probability = np.where(keep, np.exp(scaled-scaled.max()), 0.0)
    probability /= probability.sum()
    cumulative = np.cumsum(probability)
    choice = min(int(np.searchsorted(cumulative, draw, side="right")), len(scaled)-1)
    return {"scaled_logits": scaled.tolist(), "full_probabilities": full.tolist(),
            "keep": keep.tolist(), "filtered_probabilities": probability.tolist(),
            "cumulative": cumulative.tolist(), "draw": float(draw), "choice": choice}


def generate(theta, spec, gen_token, rng, k, temperature, max_tokens):
    prefix = [gen_token]
    steps = []
    output = []
    for i in range(max_tokens):
        phi = features(prefix, spec)
        logits = phi @ np.asarray(theta)
        sampled = filter_sample(logits, k, temperature, float(rng.random()))
        token = spec["vocab"][sampled["choice"]]
        steps.append(dict(sampled, position=i, prefix=list(prefix), features=phi.tolist(),
                          logits=logits.tolist(), token=token))
        if token == "EOS":
            break
        output.append(token)
        prefix.append(token)
    count = output.count("ANS")
    parsed = None
    if count == 1:
        split = output.index("ANS")
        parsed = {"gen_token": gen_token, "prompt": output[:split], "answer": output[split+1:]}
    return {"gen_token": gen_token, "tokens": output,
            "stop": "EOS" if steps[-1]["token"] == "EOS" else "length_limit",
            "ans_count": count, "accepted": count == 1, "parsed": parsed, "steps": steps}


def evaluate(theta, tasks, spec):
    evaluations = []
    for task in tasks:
        ex = task["example"]
        prefix = ex["prompt"] + ["ANS"]
        probs = softmax(features(prefix, spec) @ np.asarray(theta))
        pred = spec["vocab"][int(np.argmax(probs))]
        target = ex["answer"][0]
        evaluations.append({"task": task["name"], "target": target, "prediction": pred,
                            "correct": pred == target,
                            "target_probability": float(probs[spec["vocab"].index(target)]),
                            "probabilities": probs.tolist()})
    return evaluations


def quota(n_new, gamma, previous_tasks):
    requested = int(math.ceil(n_new * gamma))
    actual = requested - requested % previous_tasks
    return {"n_new": n_new, "gamma": gamma, "previous_tasks": previous_tasks,
            "unrounded": n_new*gamma, "ceil": requested,
            "attempts": actual, "per_old_task": actual // previous_tasks,
            "attempt_ratio": actual/n_new, "old_fraction_before_filter": actual/(n_new+actual)}


def sequential_experiment(config):
    spec = config["model"]
    branches = []
    for mode in ("qa_only", "qa_plus_lm", "lamol"):
        theta = np.asarray(spec["theta_initial"], dtype=float).copy()
        rng = np.random.default_rng(config["seed"])
        stages = []
        all_updates = []
        for i, task in enumerate(config["tasks"]):
            replay = []
            attempts = []
            allocation = None
            if i > 0 and mode == "lamol":
                allocation = quota(task["count"], config["gamma"], i)
                for old_task in config["tasks"][:i]:
                    for _ in range(allocation["per_old_task"]):
                        sample = generate(theta, spec, old_task["example"]["gen_token"], rng,
                                          config["top_k"], config["temperature"], config["max_tokens"])
                        attempts.append(sample)
                        if sample["accepted"]:
                            replay.append(sample["parsed"])
            batch = [task["example"] for _ in range(task["count"])] + replay
            lm_lambda = 0.0 if mode == "qa_only" else config["lm_lambda"]
            stage = {"task": task["name"], "index": i+1, "quota": allocation,
                     "new_count": task["count"], "replay_count": len(replay), "attempts": attempts,
                     "training_examples": batch, "before": evaluate(theta, config["tasks"], spec)}
            for step in range(config["steps_per_task"][i]):
                result = loss_gradient(theta, batch, spec, lm_lambda)
                grad = np.asarray(result["gradient"])
                next_theta = theta - config["learning_rate"] * grad
                all_updates.append({"task": task["name"], "step": step+1, "global_step": len(all_updates)+1,
                                    "qa_loss": result["qa"]["loss"], "lm_loss": result["lm"]["loss"],
                                    "loss": result["loss"], "qa_weight_sum": result["qa"]["weight_sum"],
                                    "lm_weight_sum": result["lm"]["weight_sum"],
                                    "theta_before": theta.tolist(), "gradient": grad.tolist(),
                                    "theta_after": next_theta.tolist(),
                                    "evaluation_after": evaluate(next_theta, config["tasks"], spec)})
                theta = next_theta
            stage["after"] = evaluate(theta, config["tasks"], spec)
            stages.append(stage)
        branches.append({"mode": mode, "stages": stages, "updates": all_updates,
                         "theta_final": theta.tolist(), "final": evaluate(theta, config["tasks"], spec)})
    return {"branches": branches, "parameter_count": int(np.asarray(spec["theta_initial"]).size)}


def distribution_profiles(gamma, tasks):
    r = gamma/(1+gamma)
    shared = [1.0]
    rows = [{"task": 1, "shared": [1.0], "task_specific": [1.0]}]
    for i in range(2, tasks+1):
        shared = [s*r for s in shared] + [1-r]
        task_specific = [r/(i-1)]*(i-1) + [1-r]
        rows.append({"task": i, "shared": shared, "task_specific": task_specific,
                     "first_shared": shared[0], "first_task_specific": task_specific[0],
                     "first_share_ratio": task_specific[0]/shared[0]})
    return {"gamma": gamma, "r": r, "rows": rows}


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def metric_example(prediction, reference):
    p, r = normalize(prediction).split(), normalize(reference).split()
    common = sum((Counter(p) & Counter(r)).values())
    precision = common/len(p) if p else 0.0
    recall = common/len(r) if r else 0.0
    f1 = 2*precision*recall/(precision+recall) if common else 0.0
    return {"prediction": prediction, "reference": reference, "normalized_prediction": p,
            "normalized_reference": r, "common": common, "precision": precision,
            "recall": recall, "nf1": f1, "em": float(prediction == reference),
            "normalized_em": float(p == r)}


def paper_calculations(tables, metric):
    rows = []
    for row in tables["table3"]["rows"]:
        values = np.asarray(row["scores"], dtype=float)
        rows.append(dict(row, sum=float(values.sum()), recomputed_mean=float(values.mean()),
                         recomputed_std_population=float(values.std(ddof=0)),
                         recomputed_std_sample=float(values.std(ddof=1)),
                         range=float(values.max()-values.min())))
    forward = tables["table4"]["scores"]
    reverse = tables["table6"]["scores"]
    orders = [{"method": m, "forward": a, "reverse": b, "reverse_minus_forward": b-a}
              for m, a, b in zip(tables["table4"]["methods"], forward, reverse)]
    classification = [dict(row, recomputed_mean=float(np.mean(row["scores"])))
                      for row in tables["table5"]["rows"]]
    return {"three_tasks": rows, "five_tasks": orders, "classification": classification,
            "multitask_minus_gen_3": 81.5-79.7,
            "task_minus_gen_forward": 74.3-73.1,
            "multitask_minus_task_forward_paper": 76.6-74.3,
            "multitask_minus_task_forward_video": 76.7-74.3,
            "task_minus_multitask_reverse": 76.9-76.6,
            "real05_minus_task20_forward": 74.5-74.3,
            "metric_example": metric_example(**metric)}


def calculate(config, tables):
    spec = config["model"]
    q2 = loss_gradient(spec["theta_initial"], config["q2_examples"], spec, config["lm_lambda"], detailed=True)
    q2["theta_initial"] = spec["theta_initial"]
    q2["theta_updated"] = (np.asarray(spec["theta_initial"]) - config["learning_rate"]*np.asarray(q2["gradient"])).tolist()
    q3in = config["q3"]
    q3 = filter_sample(np.log(q3in["probabilities"]), q3in["k"], q3in["temperature"], q3in["draw"])
    q3["tokens"] = q3in["tokens"]
    q3["selected_token"] = q3in["tokens"][q3["choice"]]
    q3["quota"] = quota(**q3in["quota"])
    q3["filter_examples"] = [{"tokens": ex, "ans_count": ex.count("ANS"), "accepted": ex.count("ANS")==1}
                             for ex in q3in["filter_examples"]]
    return {"variant": config["variant"], "Q01": pack_example(config["q1"]), "Q02": q2,
            "Q03": q3, "Q04": sequential_experiment(config),
            "Q05": distribution_profiles(**config["q5"]),
            "Q06": paper_calculations(tables, config["metric_example"])}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--tables", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    tables = json.loads(Path(args.tables).read_text(encoding="utf-8"))
    result = calculate(cfg, tables)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"variant": cfg["variant"], "groups": list(result)[1:],
                      "updates": sum(len(b["updates"]) for b in result["Q04"]["branches"]),
                      "parameters": result["Q04"]["parameter_count"]}, ensure_ascii=False))
