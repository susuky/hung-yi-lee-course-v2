"""Executable examples for the OpenClaw lecture.
The model decisions, durations, token lengths and retrieval scores are teaching cases.
File Read/Write operations are real; the event clock is simulated.
Run from the project root: python -m experiments.agent_runtime_examples
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.agent_context_workflow import context_budget, trajectory_inputs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/agent-runtime"
ASSETS = ROOT / "assets/experiments/agent-runtime"

def scripted_model(messages):
    last = messages[-1]
    if last["role"] == "user":
        return {"role": "assistant", "tool_call": {"name": "Read", "path": "question.txt"}}
    if last.get("name") == "Read":
        a, b = [int(x.strip()) for x in last["content"].split("+")]
        return {"role": "assistant", "tool_call": {"name": "Write", "path": "answer.txt", "text": str(a + b) + "\n"}}
    return {"role": "assistant", "content": "answer.txt 已寫入 " + messages[-2]["tool_call"]["text"].strip() + "。"}

def run_file_loop():
    work = OUT / "file-loop"
    work.mkdir(parents=True, exist_ok=True)
    (work / "question.txt").write_text("12 + 7", encoding="utf-8")
    messages = [
        {"role": "system", "content": "可用工具：Read(path)、Write(path,text)。"},
        {"role": "user", "content": "讀 question.txt，把計算結果寫到 answer.txt。"},
    ]
    turns = []
    while True:
        incoming_count = len(messages)
        decision = scripted_model(messages)
        messages.append(decision)
        turn = {"model_call": len(turns) + 1, "input_message_count": incoming_count, "decision": decision}
        if "tool_call" not in decision:
            turns.append(turn)
            break
        call = decision["tool_call"]
        if call["name"] == "Read":
            result = (work / call["path"]).read_text(encoding="utf-8")
        else:
            (work / call["path"]).write_text(call["text"], encoding="utf-8")
            result = "done"
        messages.append({"role": "tool", "name": call["name"], "content": result})
        turn["tool_result"] = result
        turns.append(turn)
    trace = {"model_calls": len(turns), "tool_calls": sum("tool_result" in t for t in turns),
             "answer_file": str((work / "answer.txt").relative_to(ROOT)).replace("\\", "/"),
             "answer": (work / "answer.txt").read_text(encoding="utf-8").strip(),
             "turns": turns, "messages": messages}
    (work / "trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return trace

def scheduled_checks(ready_at=4, interval=3):
    minute = 0
    observations = []
    wakeups = []
    while True:
        ready = minute >= ready_at
        observations.append({"minute": minute, "state": "ready" if ready else "generating"})
        if ready:
            break
        minute += interval
        wakeups.append(minute)
    return {"assumed_ready_minute": ready_at, "interval_minutes": interval,
            "observations": observations, "scheduled_wakeups": wakeups,
            "checks": len(observations), "finish_minute": minute,
            "detection_delay_minutes": minute - ready_at}

def skill_loading(count=8, full=900, listing=60, selected=1):
    all_full = count * full
    on_demand = count * listing + selected * full
    return {"assumed_token_counts": True, "skills": count, "full_tokens_each": full,
            "listing_tokens_each": listing, "selected": selected,
            "all_full_tokens": all_full, "on_demand_tokens": on_demand,
            "saved_tokens": all_full - on_demand}

def parallel_accounting():
    worker_minutes = [8, 10, 12]
    task_tokens, worker_system, summary_tokens = 2000, 800, 600
    source_tokens = [8000, 10000, 12000]
    parent_raw = task_tokens + sum(source_tokens)
    parent_summaries = task_tokens + len(source_tokens) * summary_tokens
    worker_inputs = sum(source_tokens) + len(source_tokens) * worker_system
    return {
        "assumptions": "One reading call per worker and one parent synthesis call; no history replay or caching modelled.",
        "worker_minutes": worker_minutes, "dispatch_minutes": 2, "synthesis_minutes": 6,
        "parallel_minutes": 2 + max(worker_minutes) + 6,
        "serial_minutes": sum(worker_minutes) + 6,
        "parent_raw_tokens": parent_raw, "parent_summary_tokens": parent_summaries,
        "worker_input_tokens": worker_inputs, "all_parallel_input_tokens": worker_inputs + parent_summaries,
        "single_parent_input_tokens": parent_raw,
    }

def hybrid_ranking(weight=0.3):
    records = [
        {"id": "A", "content": "影片頻道名稱的討論", "lexical": 0.9, "semantic": 0.4},
        {"id": "B", "content": "配音讀錯，重新合成後通過辨識", "lexical": 0.2, "semantic": 0.95},
        {"id": "C", "content": "昨天的影片製作步驟", "lexical": 0.7, "semantic": 0.6},
    ]
    for record in records:
        record["score"] = weight * record["lexical"] + (1 - weight) * record["semantic"]
    ranked = sorted(records, key=lambda r: r["score"], reverse=True)
    return {"scores_are_assigned_for_teaching": True, "lexical_weight": weight,
            "semantic_weight": 1 - weight, "ranked": ranked, "top_two_ids": [r["id"] for r in ranked[:2]]}

def tts_roundtrips(attempts=3):
    return {"assumed_attempts": attempts, "audio_operations": 2 * attempts,
            "one_tool_each_model_call": 2 * attempts + 1,
            "new_script_model_calls": 3, "existing_script_model_calls": 2}

def make_plots(result):
    ASSETS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "figure.dpi": 140, "savefig.facecolor": "white"})
    account = result["parallel"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    values = [[account["parent_raw_tokens"], account["parent_summary_tokens"]],
              [account["single_parent_input_tokens"], account["all_parallel_input_tokens"]]]
    for ax, vals, title in zip(axes, values, ["Context seen by the parent", "Input tokens across all calls"]):
        bars = ax.bar(["One parent", "Three workers\n+ parent"], vals, color=["#8a91a2", "#526dcc"])
        ax.set_ylim(0, 42000)
        ax.set_ylabel("Assumed input tokens")
        ax.set_title(title)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, val+800, f"{val:,}", ha="center")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("A constructed one-pass reading example", y=1.02)
    fig.tight_layout()
    fig.savefig(ASSETS / "parallel-context.png", bbox_inches="tight")
    plt.close(fig)

    schedule = result["schedule"]
    fig, ax = plt.subplots(figsize=(10, 3.1))
    ax.axhline(0, color="#b9bec8", linewidth=2)
    for obs in schedule["observations"]:
        ready = obs["state"] == "ready"
        ax.scatter(obs["minute"], 0, s=140, color="#438666" if ready else "#526dcc", zorder=3)
        ax.annotate("Ready: download" if ready else "Generating: schedule next check",
                    (obs["minute"], 0), xytext=(0, 26 if obs["minute"] != 3 else -43),
                    textcoords="offset points", ha="center", fontsize=10)
    ax.axvline(schedule["assumed_ready_minute"], color="#d28a37", linestyle="--")
    ax.text(schedule["assumed_ready_minute"], .24, "File becomes ready\n(assumed minute 4)", color="#9b631f", ha="center")
    ax.set(xlim=(-1, 7), ylim=(-.4,.5), xlabel="Simulated minutes", yticks=[], xticks=range(7))
    ax.set_title("A later event resumes the work")
    ax.spines[["left", "top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "scheduled-resume.png", bbox_inches="tight")
    plt.close(fig)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"file_loop": run_file_loop(), "schedule": scheduled_checks(),
              "skill_loading": skill_loading(), "parallel": parallel_accounting(),
              "hybrid": hybrid_ranking(), "tts_roundtrips": tts_roundtrips(),
              "context_budget": context_budget(), "trajectory": trajectory_inputs()}
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_plots(result)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
