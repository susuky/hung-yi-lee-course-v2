"""Replay a handoff after four kinds of context reduction.

The history, summaries and decision rules are authored teaching examples.
Token lengths use the locally saved Gemma 3 tokenizer and its chat template.
The program loads no model weights and performs no external API request.
"""
import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from transformers import AutoTokenizer, __version__ as transformers_version

PROJECT = Path(__file__).resolve().parents[1]
SYSTEM = "接續門市報表任務，使用本輪可見的設定與訂單資料，回傳指定日期的統計。"
TASK = (
    "依門市 business_timezone 的當地日期，統計 target_date=2026-11-10、"
    "include_status=completed 的訂單。列出訂單編號、訂單筆數、商品件數與新臺幣總金額。"
)
ROWS = [
    {"order_id": "M101", "created_at": "2026-11-09T16:30:00Z",
     "status": "completed", "quantity": 2, "unit_price_twd": 120},
    {"order_id": "M102", "created_at": "2026-11-10T15:30:00Z",
     "status": "completed", "quantity": 3, "unit_price_twd": 80},
    {"order_id": "M103", "created_at": "2026-11-10T16:30:00Z",
     "status": "completed", "quantity": 1, "unit_price_twd": 500},
    {"order_id": "M104", "created_at": "2026-11-10T09:00:00Z",
     "status": "cancelled", "quantity": 1, "unit_price_twd": 150},
]
EXPECTED = {
    "date": "2026-11-10", "selected_order_ids": ["M101", "M102"],
    "order_count": 2, "item_count": 5, "total_twd": 480,
}
SETTINGS = (
    "store_id=Taipei-A\n"
    "business_timezone=UTC+08:00\n"
    "business_day_starts_at=00:00\n"
    "currency=TWD\n"
    "created_at stores an ISO 8601 UTC timestamp; use store-local date for reports.\n"
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def build_history(output, log_lines):
    """Construct one shared history, then save each original observation."""
    events = [{"step": 1, "action": "read_settings(store_id='Taipei-A')",
               "kind": "settings", "filename": "01-settings.txt", "text": SETTINGS}]
    topics = ["column-notes", "csv-parser-notes", "currency-notes",
              "date-format-notes", "status-field-notes"]
    for step, topic in enumerate(topics, start=2):
        lines = [
            f"note {i:03d}: inspected {topic}; row shape documented; "
            "the next export still uses the store configuration."
            for i in range(1, log_lines + 1)
        ]
        events.append({"step": step, "action": f"read_notes(topic='{topic}')",
                       "kind": "notes", "filename": f"{step:02d}-{topic}.txt",
                       "text": "\n".join(lines)})
    events.extend([
        {"step": 7, "action": "read_orders()", "kind": "orders",
         "filename": "07-orders.txt",
         "text": "ORDER_ROWS_BEGIN\n" + json.dumps(ROWS, ensure_ascii=False) +
                 "\nORDER_ROWS_END"},
        {"step": 8, "action": "read_format_checkpoint()", "kind": "checkpoint",
         "filename": "08-checkpoint.txt",
         "text": "format_check=passed\nreport_state=not_created\n"
                 "Next: calculate the requested store-local daily report."},
    ])
    directory = output / "observations"
    directory.mkdir(parents=True, exist_ok=True)
    for event in events:
        event["path"] = "observations/" + event["filename"]
        (output / event["path"]).write_text(event["text"] + "\n", encoding="utf-8")
    write_json(output / "history.json", events)
    return events


def block(event, text=None):
    observation = event["text"] if text is None else text
    return f"[Step {event['step']} action]\n{event['action']}\n[Observation]\n{observation}"


def make_view(events, method):
    if method == "full":
        return "\n\n".join(block(event) for event in events)
    if method in ("mask_last2", "offload_last2"):
        blocks = []
        for event in events:
            if event["step"] <= len(events) - 2:
                if method == "mask_last2":
                    text = "[Earlier observation omitted]"
                else:
                    text = (f"[Observation stored: kind={event['kind']}; "
                            f"file={event['path']}]")
                blocks.append(block(event, text))
            else:
                blocks.append(block(event))
        return "\n\n".join(blocks)
    recent = "\n\n".join(block(event) for event in events[-2:])
    if method == "brief_summary":
        summary = "已讀取門市設定與各項欄位說明，格式檢查通過；接著產生指定日期的報表。"
    elif method == "state_summary":
        settings = events[0]["text"]
        timezone_line = re.search(r"business_timezone=UTC[+-]\d{2}:\d{2}", settings).group(0)
        summary = (
            "目前設定與待辦：\n" + timezone_line + "\n"
            "business_day_starts_at=00:00\n"
            "created_at 是 UTC 時間，先轉門市時區再取日期。\n"
            "format_check=passed；report_state=not_created。\n"
            "原始設定位置：observations/01-settings.txt。\n"
            "下一步：按當地日期與 completed 狀態篩選，再加總件數與金額。"
        )
    else:
        raise ValueError(method)
    return "[Handoff summary]\n" + summary + "\n\n[Recent observations]\n" + recent


def report(rows, offset_minutes, date, accepted_status):
    tz = timezone(timedelta(minutes=offset_minutes))
    selected = []
    for row in rows:
        local = datetime.fromisoformat(row["created_at"]).astimezone(tz)
        if local.date().isoformat() == date and row["status"] == accepted_status:
            selected.append(row)
    return {
        "date": date,
        "selected_order_ids": [row["order_id"] for row in selected],
        "order_count": len(selected),
        "item_count": sum(row["quantity"] for row in selected),
        "total_twd": sum(row["quantity"] * row["unit_price_twd"] for row in selected),
    }


def fixed_next_step(visible):
    """This authored policy reads only the supplied text.

    If it lacks the timezone but has a settings pointer, it requests that file.
    If both are missing, its deliberately specified default is UTC.
    """
    match = re.search(r"business_timezone=UTC([+-])(\d{2}):(\d{2})", visible)
    if match is None:
        pointer = re.search(r"kind=settings; file=([^\]]+)", visible)
        if pointer:
            return {"action": "read_memory", "path": pointer.group(1)}
        offset_minutes = 0
        setting_source = "authored_default_UTC"
    else:
        sign = 1 if match.group(1) == "+" else -1
        offset_minutes = sign * (int(match.group(2)) * 60 + int(match.group(3)))
        setting_source = "visible_business_timezone"
    rows_match = re.search(r"ORDER_ROWS_BEGIN\n(.*?)\nORDER_ROWS_END", visible, re.S)
    rows = json.loads(rows_match.group(1))
    date = re.search(r"target_date=(\d{4}-\d{2}-\d{2})", visible).group(1)
    status = re.search(r"include_status=(\w+)", visible).group(1)
    return {"action": "produce_report", "setting_source": setting_source,
            "used_utc_offset_minutes": offset_minutes,
            "report": report(rows, offset_minutes, date, status)}


def snapshot(tokenizer, directory, label, view):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": TASK + "\n\n" + view},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True)
    ids = tokenizer.apply_chat_template(messages, tokenize=True,
                                        add_generation_prompt=True)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / (label + "-prompt.txt")).write_text(prompt, encoding="utf-8")
    write_json(directory / (label + "-messages.json"), messages)
    visible = SYSTEM + "\n" + TASK + "\n\n" + view
    fields = {
        "target_date": "target_date=2026-11-10" in visible,
        "status_filter": "include_status=completed" in visible,
        "timezone_value": "business_timezone=UTC+08:00" in visible,
        "order_rows": "ORDER_ROWS_BEGIN" in visible,
        "latest_checkpoint": "report_state=not_created" in visible,
    }
    return visible, {"label": label, "input_tokens": len(ids),
                     "rendered_characters": len(prompt), "visible_fields": fields,
                     "prompt_file": (directory / (label + "-prompt.txt")).as_posix()}


def run_case(tokenizer, output, events, method, input_budget):
    directory = output / method
    view = make_view(events, method)
    visible, first = snapshot(tokenizer, directory, "before", view)
    snapshots, decisions = [first], []
    read_count = 0
    result = None
    if first["input_tokens"] > input_budget:
        status = "input_budget_exceeded"
    else:
        decision = fixed_next_step(visible)
        decisions.append(decision)
        if decision["action"] == "read_memory":
            retrieved = (output / decision["path"]).read_text(encoding="utf-8")
            read_count = 1
            view += "\n\n[Memory read: " + decision["path"] + "]\n" + retrieved
            visible, second = snapshot(tokenizer, directory, "after_read", view)
            snapshots.append(second)
            if second["input_tokens"] > input_budget:
                status = "input_budget_exceeded_after_read"
            else:
                decision = fixed_next_step(visible)
                decisions.append(decision)
                result = decision["report"]
                status = "report_produced"
        else:
            result = decision["report"]
            status = "report_produced"
    executed_inputs = snapshots[:len(decisions)]
    entry = {
        "method": method, "status": status,
        "input_budget": input_budget, "snapshots": snapshots,
        "decision_count": len(decisions), "memory_reads": read_count,
        "decision_input_tokens_total": sum(s["input_tokens"] for s in executed_inputs),
        "candidate_peak_input_tokens": max(s["input_tokens"] for s in snapshots),
        "report": result, "matches_expected": result == EXPECTED if result else None,
        "decisions": decisions,
    }
    if result is not None:
        write_json(directory / "report.json", result)
    write_json(directory / "result.json", entry)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default="sources/code/morning-rag2025/model-gemma-tokenizer")
    parser.add_argument("--output", default="experiments/output/morning-contextmemory2026")
    parser.add_argument("--context-limit", type=int, default=4096)
    parser.add_argument("--reserve", type=int, default=800)
    parser.add_argument("--log-lines", type=int, default=80)
    args = parser.parse_args()
    output = Path(args.output)
    tokenizer_path = Path(args.tokenizer)
    if not output.is_absolute():
        output = PROJECT / output
    if not tokenizer_path.is_absolute():
        tokenizer_path = PROJECT / tokenizer_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True,
                                              use_fast=True)
    events = build_history(output, args.log_lines)
    input_budget = args.context_limit - args.reserve
    methods = ["full", "mask_last2", "brief_summary", "state_summary", "offload_last2"]
    results = [run_case(tokenizer, output, events, method, input_budget) for method in methods]
    record = {
        "provenance": "Authored synthetic history, fixed summaries and fixed decision rules.",
        "tokenizer_model_id": "unsloth/gemma-3-4b-it",
        "tokenizer_local_path": tokenizer_path.as_posix(),
        "transformers_version": transformers_version,
        "token_count_scope": "Actual saved chat-template input, including generation prompt.",
        "context_limit": args.context_limit, "reserved_tokens": args.reserve,
        "available_input_tokens": input_budget,
        "log_lines_per_observation": args.log_lines,
        "token_budget_source": "Author-selected teaching budget; not the model's native limit.",
        "expected_report": EXPECTED,
        "cases": results,
    }
    write_json(output / "results.json", record)
    print(json.dumps({
        "available_input_tokens": input_budget,
        "cases": [{"method": r["method"], "status": r["status"],
                   "input_tokens": [s["input_tokens"] for s in r["snapshots"]],
                   "decisions": r["decision_count"], "memory_reads": r["memory_reads"],
                   "total": r["decision_input_tokens_total"],
                   "report": r["report"], "matches_expected": r["matches_expected"]}
                  for r in results]
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
