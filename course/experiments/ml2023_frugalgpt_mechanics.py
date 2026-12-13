"""FrugalGPT teaching arithmetic and replay of the author's exact-match metric."""
from pathlib import Path
import ast
import itertools
import json
import re
import string
import warnings
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["textsynth/gptj_6B", "ai21/j1-large", "openaichat/gpt-4"]
NAMES = ["GPT-J", "J1-L", "GPT-4"]
RATES = np.array([[.2, 5., 0.], [0., 30., .0003], [30., 60., 0.]])

def official_metric():
    path = ROOT / "sources/code/ml2023-frugalgpt/official-service-utils.py"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"normalize_answer", "exact_match_score", "evaluate"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {"re": re, "string": string}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns["normalize_answer"], ns["evaluate"]

normalize, exact_match = official_metric()

def cash(input_tokens, output_tokens, rates=RATES):
    rates = np.asarray(rates, dtype=float)
    return (rates[:, 0] * input_tokens + rates[:, 1] * output_tokens) / 1_000_000 + rates[:, 2]

def route(scores, correct, costs, order, thresholds):
    """Pay every consulted stage; accept its own answer at score >= threshold."""
    scores = np.asarray(scores)
    correct = np.asarray(correct)
    costs = np.asarray(costs)
    n = len(scores)
    active = np.ones(n, dtype=bool)
    selected = np.full(n, -1, dtype=int)
    paid = np.zeros(n)
    calls = np.zeros(n, dtype=int)
    consulted = np.zeros_like(scores, dtype=bool)
    for stage, model in enumerate(order):
        ids = np.flatnonzero(active)
        paid[ids] += costs[ids, model]
        calls[ids] += 1
        consulted[ids, model] = True
        accept = np.ones(len(ids), dtype=bool) if stage == len(order)-1 else scores[ids, model] >= thresholds[stage]
        accepted = ids[accept]
        selected[accepted] = model
        active[accepted] = False
    wins = correct[np.arange(n), selected]
    return {"selected": selected, "paid": paid, "calls": calls, "consulted": consulted,
            "correct": wins, "count": n, "correct_count": int(wins.sum()),
            "accuracy": float(wins.mean()), "cost_total": float(paid.sum()),
            "cost_mean": float(paid.mean()), "mean_calls": float(calls.mean())}

def serial(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [serial(v) for v in value]
    return value

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serial(value), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

def toy_cascade(thresholds=(.96, .37)):
    scores = np.array([[.98,.99,.99],[.97,.40,.90],[.40,.80,.95],[.30,.37,.90],
                       [.10,.20,.99],[.20,.10,.99],[.99,.70,.95],[.70,.30,.90]])
    correct = np.array([[1,1,1],[1,0,1],[0,1,1],[0,1,1],
                        [0,0,1],[0,0,0],[0,1,1],[1,0,0]], dtype=int)
    costs = np.tile([1.,4.,10.], (8,1))
    routed = route(scores, correct, costs, (0,1,2), thresholds)
    mpi = ((1-correct).T @ correct) / len(correct)
    return {"scores": scores, "correct_by_model": correct, "cost_by_model": costs,
            "thresholds": list(thresholds), "route": routed,
            "reach_count": routed["consulted"].sum(axis=0),
            "stop_count": np.bincount(routed["selected"], minlength=3),
            "mpi_row_wrong_column_right": mpi,
            "best_individual_correct": int(correct[:,2].sum()),
            "oracle_any_correct": int(correct.max(axis=1).sum()),
            "all_last_cost": float(costs[:,2].sum()),
            "cost_saving_fraction": 1-routed["cost_total"]/costs[:,2].sum(),
            "expensive_wrong_count": int((1-correct[:,2]).sum()),
            "expensive_wrong_cheap_right_count": int(((1-correct[:,2])*correct[:,0]).sum())}

def prompt_costs(shared=400, question=40, answer=20, count=3, selected_shared=200):
    rows = []
    for name, shared_tokens, together in [
        ("每題分開", shared, False), ("只留部分範例", selected_shared, False),
        ("共用一次範例", shared, True), ("範例挑選＋合併問題", selected_shared, True)]:
        inputs = shared_tokens*(1 if together else count)+question*count
        outputs = answer*count
        cost = float(cash(inputs, outputs)[2])
        rows.append({"name": name, "input_tokens": inputs, "output_tokens": outputs,
                     "input_cost": inputs*30/1_000_000, "output_cost": outputs*60/1_000_000,
                     "cost": cost, "requests": 1 if together else count})
    return {"settings": dict(shared=shared,question=question,answer=answer,count=count,selected_shared=selected_shared),
            "rows": rows, "shared_input_tokens_saved": (count-1)*shared}

def reference_numbers():
    return {"historical_gpt4_1000_in_1000_out": float(cash(1000,1000)[2]),
            "short_input_200_output_10": cash(200,10),
            "long_input_10000_output_10": cash(10000,10),
            "paper_case_accuracy_gain_pp": (0.872-0.857)*100,
            "paper_case_cost_saving": 1-6.5/33.1,
            "table3_reported_savings": [.983,.733,.592],
            "table3_displayed_cost_recalculation": [1-.6/33.1,1-2.6/9.7,1-29.6/72.5],
            "metric_examples": [{"answer": s, "gold": "up", "normalized": normalize(s),
                                  "correct": exact_match(s,"up")} for s in [" UP. ", "The up", "price up", "up or down"]]}

def run_mechanics(thresholds=(.96,.37)):
    return serial({"toy": toy_cascade(thresholds), "prompt_costs": prompt_costs(),
                   "reference": reference_numbers()})

if __name__ == "__main__":
    out = ROOT / "experiments/output/ml2023-frugalgpt/default/mechanics.json"
    result = run_mechanics()
    save(out, result)
    print(json.dumps({"toy_correct": result["toy"]["route"]["correct_count"],
                      "toy_cost": result["toy"]["route"]["cost_total"],
                      "prompt_costs": result["prompt_costs"]["rows"]}, ensure_ascii=False))
