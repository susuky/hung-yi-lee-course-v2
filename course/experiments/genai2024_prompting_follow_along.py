# %%
from pathlib import Path
from collections import Counter
from decimal import Decimal
import json
import random

results = {}
results["prompt_version_gain_pp"] = {"2023-06": 88 - 72, "2024-02": 89 - 85}
results["blue_golf_balls"] = 16 // 2 // 2
print(json.dumps(results, ensure_ascii=False, indent=2))

# %%
old_gold = ["正面", "負面", "正面", "負面"]
swap = {"正面": "負面", "負面": "正面"}
new_gold = [swap[x] for x in old_gold]
prediction = new_gold.copy()
accuracy = lambda pred, gold: sum(p == g for p, g in zip(pred, gold)) / len(gold)
results["flipped_labels"] = {
    "old_gold_accuracy": accuracy(prediction, old_gold),
    "new_rule_accuracy": accuracy(prediction, new_gold),
    "prediction": prediction
}
print(json.dumps(results["flipped_labels"], ensure_ascii=False, indent=2))

# %%
heads, legs = 35, 94
rabbits = (legs - 2 * heads) // 2
chickens = heads - rabbits
results["chicken_rabbit"] = {
    "chickens": chickens, "rabbits": rabbits,
    "check_heads": chickens + rabbits, "check_legs": 2 * chickens + 4 * rabbits,
    "wrong_20_each_heads": 20 + 20, "wrong_20_each_legs": 2 * 20 + 4 * 20
}
results["multiplication"] = 533215 * 251349
print(json.dumps({"chicken_rabbit": results["chicken_rabbit"], "multiplication": results["multiplication"]}, ensure_ascii=False, indent=2))

# %%
rng = random.Random(2024)
symbols = ["學", "車", "其他符號"]
weights = [0.5, 0.25, 0.25]
draws = rng.choices(symbols, weights=weights, k=10000)
counts = Counter(draws)
results["sampling"] = {
    "specified_distribution": dict(zip(symbols, weights)),
    "first_12_draws": draws[:12],
    "counts_10000": dict(counts),
    "empirical_frequencies": {k: counts[k] / len(draws) for k in symbols}
}
print(json.dumps(results["sampling"], ensure_ascii=False, indent=2))

# %%
answers = [3, 5, 3]
votes = Counter(answers)
winner, count = votes.most_common(1)[0]
results["self_consistency"] = {"answers": answers, "votes": dict(votes), "winner": winner, "winning_votes": count}
print(json.dumps(results["self_consistency"], ensure_ascii=False, indent=2))

# %%
demo_rate = Decimal("31.5")
trace = []
trace.append({"role": "assistant", "tool": "search", "query": "美元台幣匯率"})
trace.append({"role": "tool", "result": {"usd_twd_rate": str(demo_rate), "source": "課堂示意值"}})
amount_usd = Decimal("5")
trace.append({"role": "assistant", "tool": "calculator", "expression": f"{amount_usd} * {demo_rate}"})
amount_twd = amount_usd * demo_rate
trace.append({"role": "tool", "result": str(amount_twd)})
trace.append({"role": "assistant", "text": f"依示意匯率，5 美元可換 {amount_twd} 元新臺幣。"})
results["tool_loop"] = trace
print(json.dumps(trace, ensure_ascii=False, indent=2))

# %%
unit = "哈哈哈"
text = unit * 100
results["repetition"] = {"units": len(text) // len(unit), "characters": len(text), "ha_count": text.count("哈"), "preview": text[:30]}
print(json.dumps(results["repetition"], ensure_ascii=False, indent=2))

# %%
fibonacci = [0, 1]
for i in range(2, 51):
    fibonacci.append(fibonacci[i - 1] + fibonacci[i - 2])
results["fibonacci_indexing"] = {
    "F0": fibonacci[0], "F1": fibonacci[1],
    "50th_item_when_first_is_0": fibonacci[49],
    "F50": fibonacci[50],
    "first_10_items": fibonacci[:10]
}
print(json.dumps(results["fibonacci_indexing"], ensure_ascii=False, indent=2))

# %%
children = {"root": ["A", "B", "C"], "A": ["A1", "A2"], "C": ["C1", "C2"], "C1": ["C1a", "C1b"]}
accept = {"A": True, "A1": False, "A2": False, "B": False, "C": True, "C1": True, "C1a": True, "C1b": False, "C2": False}
visits = []
def search(node, path):
    for candidate in children.get(node, []):
        visits.append({"node": candidate, "accepted": accept[candidate]})
        if not accept[candidate]:
            continue
        next_path = path + [candidate]
        if candidate == "C1a":
            return next_path
        found = search(candidate, next_path)
        if found is not None:
            return found
    return None

results["tree_search"] = {"visited": visits, "solution_path": search("root", [])}
print(json.dumps(results["tree_search"], ensure_ascii=False, indent=2))
output_dir = Path("results/genai2024-prompting")
output_dir.mkdir(parents=True, exist_ok=True)
(output_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
