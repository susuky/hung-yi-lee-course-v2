"""Worked examples for the 2025 Context Engineering lecture.
Run: python experiments/context_engineering_2025_examples.py
The tool calls are a scripted replay; the dispatcher actually runs Python.
Token budgets, repeated scores, memory records and streams are teaching data.
"""
from pathlib import Path
from datetime import datetime, timezone
from fractions import Fraction
from statistics import mean
import json
import math

from agent_context_workflow import context_budget, trajectory_inputs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/context-engineering-2025"

def multiply(a, b):
    return a * b

def divide(a, b):
    return a / b

TOOLS = {"multiply": multiply, "divide": divide}

def replay_tool_calls():
    messages = []
    first = {"name": "multiply", "arguments": {"a": 111, "b": 222}}
    result1 = TOOLS[first["name"]](**first["arguments"])
    messages.extend([{"role": "assistant", "call": first}, {"role": "tool", "result": result1}])
    second = {"name": "divide", "arguments": {"a": result1, "b": 777}}
    result2 = TOOLS[second["name"]](**second["arguments"])
    messages.extend([{"role": "assistant", "call": second}, {"role": "tool", "result": result2}])
    exact = Fraction(111 * 222, 777)
    return {"scope": "Scripted call selection; actual Python tool execution.",
            "messages": messages, "exact_fraction": str(exact), "answer": result2,
            "lecture_unexecuted_text": 32.2581}

def percentile(values, q):
    """Linear interpolation at zero-based position (n-1)*q."""
    data = sorted(values)
    index = (len(data) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    return data[lo] + (data[hi] - data[lo]) * (index - lo)

def repeated_scores():
    # Each row is repeated runs of ONE instruction, not different questions.
    cases = {"full": list(range(80, 101, 2)),
             "sharded": list(range(0, 101, 10))}
    result = {}
    for name, scores in cases.items():
        p10, p90 = percentile(scores, .1), percentile(scores, .9)
        result[name] = {"scores": scores, "runs_of_one_instruction": len(scores),
                        "mean": mean(scores), "p10": p10, "p90_aptitude": p90,
                        "unreliability_p90_minus_p10": p90-p10}
    return result

def minmax(values):
    lo, hi = min(values), max(values)
    return [(x-lo)/(hi-lo) for x in values]

def memory_ranking():
    records = [
        {"id": "A", "text": "剛整理桌面", "hours_since_access": 1, "importance": 1, "cosine_relevance": .1},
        {"id": "B", "text": "目前任務的交件期限", "hours_since_access": 24, "importance": 8, "cosine_relevance": .9},
        {"id": "C", "text": "以前一次重要聚會", "hours_since_access": 72, "importance": 9, "cosine_relevance": .3},
    ]
    recency = [.995 ** r["hours_since_access"] for r in records]
    nr = minmax(recency)
    ni = minmax([r["importance"] for r in records])
    ns = minmax([r["cosine_relevance"] for r in records])
    for i, r in enumerate(records):
        r.update(raw_recency=recency[i], normalized_recency=nr[i],
                 normalized_importance=ni[i], normalized_relevance=ns[i],
                 score=nr[i]+ni[i]+ns[i])
    return {"scope": "Hypothetical records and importance/relevance values.",
            "normalization_pool": "The three records A/B/C; each criterion independently.",
            "weights": [1, 1, 1], "records": records,
            "rank": [r["id"] for r in sorted(records, key=lambda x: x["score"], reverse=True)]}

def streaming_example():
    feedback = [1, 0, 1, 1, 0, 1]
    memory, cumulative = [], []
    for t, value in enumerate(feedback, 1):
        if value == 1:
            memory.append(f"example_{t}")
        cumulative.append(sum(feedback[:t])/t)
    return {"hypothetical_binary_feedback": feedback,
            "cumulative_accuracy": cumulative,
            "correct_examples_in_memory": memory}

def split_contexts():
    base, restaurant, hotel, report = 2000, 12000, 10000, 300
    final_contexts = {"lead": base+2*report,
                      "restaurant_agent": base+restaurant,
                      "hotel_agent": base+hotel}
    return {"scope": "Hypothetical final context snapshots, not cumulative billed tokens.",
            "single_agent_final": base+restaurant+hotel,
            "split_final_contexts": final_contexts,
            "split_largest_final": max(final_contexts.values()),
            "split_sum_of_final_snapshots": sum(final_contexts.values())}

def local_date_examples():
    inputs = [
        "2025-09-19T00:30:00+08:00",
        "2025-09-19T12:00:00+08:00",
        "2025-09-19T23:30:00-07:00",
    ]
    return [{"input": s,
             "required_local_date": datetime.fromisoformat(s).date().isoformat(),
             "utc_instant": datetime.fromisoformat(s).astimezone(timezone.utc).isoformat(),
             "utc_calendar_date": datetime.fromisoformat(s).astimezone(timezone.utc).date().isoformat()}
            for s in inputs]

def make_plot(scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure_dir = ROOT / "assets/diagrams/context-engineering-2025"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 3.7), dpi=150)
    for y, (name, row) in enumerate(scores.items()):
        color = "#17665d" if name == "full" else "#b4502e"
        ax.hlines(y, row["p10"], row["p90_aptitude"], color=color, linewidth=11, alpha=.25)
        ax.scatter(row["scores"], [y]*len(row["scores"]), s=28, color=color, zorder=3)
        ax.scatter([row["mean"]], [y], marker="D", color="#182f3c", s=85, zorder=4)
        ax.annotate(f'p10={row["p10"]:g}, p90={row["p90_aptitude"]:g}; width={row["unreliability_p90_minus_p10"]:g}',
                    (4, y+.21), color="#182f3c", fontsize=11)
    ax.set_yticks([0, 1], ["Full instruction", "Sharded instruction"])
    ax.invert_yaxis()
    ax.set_xlim(-3, 103)
    ax.set_ylim(1.5, -.55)
    ax.set_xlabel("Score for 11 repeated runs of the same instruction")
    ax.set_title("Constructed teaching data: dots = runs, diamond = mean, band = p10–p90", fontsize=11)
    ax.grid(axis="x", alpha=.18)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    for suffix in ["png", "svg"]:
        fig.savefig(figure_dir / f"repeated-scores.{suffix}", bbox_inches="tight")
    plt.close(fig)

def main():
    scores = repeated_scores()
    result = {
        "scope": "Constructed teaching examples; original lecture arithmetic is labeled. Fixed model requests are replayed, with Python executing tools.",
        "historical_prompt_percentage_points": {"2023": 88-72, "2024": 89-85},
        "tool_execution": replay_tool_calls(),
        "snake_interval": {"old_ms": 100, "new_ms": 150, "old_updates_per_second": 1000/100,
                           "new_updates_per_second": 1000/150, "interval_increase_fraction": (150-100)/100,
                           "update_frequency_decrease_fraction": 1-(1000/150)/(1000/100)},
        "repeated_scores": scores,
        "memory_ranking": memory_ranking(),
        "stream": streaming_example(),
        "budget": context_budget(),
        "trajectory": trajectory_inputs(),
        "contexts": split_contexts(),
        "local_dates": local_date_examples(),
    }
    checks = {
        "tool_product": result["tool_execution"]["messages"][1]["result"] == 24642,
        "tool_fraction": result["tool_execution"]["exact_fraction"] == "222/7",
        "tool_float": math.isclose(result["tool_execution"]["answer"], 222/7),
        "snake_frequency": math.isclose(result["snake_interval"]["update_frequency_decrease_fraction"], 1/3),
        "full_metrics": [scores["full"]["mean"],scores["full"]["p10"],scores["full"]["p90_aptitude"],scores["full"]["unreliability_p90_minus_p10"]] == [90,82,98,16],
        "sharded_metrics": [scores["sharded"]["mean"],scores["sharded"]["p10"],scores["sharded"]["p90_aptitude"],scores["sharded"]["unreliability_p90_minus_p10"]] == [50,10,90,80],
        "memory_rank": result["memory_ranking"]["rank"] == ["B","C","A"],
        "stream_memory": result["stream"]["correct_examples_in_memory"] == ["example_1","example_3","example_4","example_6"],
        "stream_final": math.isclose(result["stream"]["cumulative_accuracy"][-1],2/3),
        "budget": [result["budget"]["available_evidence_tokens"],result["budget"]["selected_tokens"],result["budget"]["remaining_tokens"]] == [9500,6600,2900],
        "trajectory": [result["trajectory"][k]["all_input_tokens"] for k in ["raw","compact_and_resume","compact_but_repeat"]] == [30000,24000,44000],
        "contexts": [result["contexts"]["single_agent_final"],result["contexts"]["split_largest_final"],result["contexts"]["split_sum_of_final_snapshots"]] == [24000,14000,28600],
        "date_positive_offset": result["local_dates"][0]["required_local_date"] == "2025-09-19" and result["local_dates"][0]["utc_calendar_date"] == "2025-09-18",
        "date_midday": result["local_dates"][1]["required_local_date"] == result["local_dates"][1]["utc_calendar_date"],
        "date_negative_offset": result["local_dates"][2]["required_local_date"] == "2025-09-19" and result["local_dates"][2]["utc_calendar_date"] == "2025-09-20",
    }
    assert all(checks.values()), checks
    result["checks"] = checks
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    make_plot(scores)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
