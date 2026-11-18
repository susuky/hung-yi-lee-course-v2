"""A local, scripted decision policy for the Agent tool-loop handout.

The policy below is authored for this one order-report exercise. File reading,
aggregation, report writing and evaluation really execute on the local machine.
Run from the project root:
    python experiments/morning-agentloop2026-order-report.py
"""
import argparse
import csv
import json
from pathlib import Path

FIXTURE = """order_id,date,status,quantity,unit_price_twd
A001,2026-11-10,completed,2,120
A002,2026-11-10,cancelled,1,500
A003,2026-11-10,completed,3,80
A004,2026-11-09,completed,1,999
A005,2026-11-10,completed,1,150
"""
TASK_DATE = "2026-11-10"
REQUEST = (
    "讀取 orders.csv，只統計 2026-11-10、status 為 completed 的訂單，"
    "把日期、訂單筆數、商品件數、總金額（新臺幣整數）存到 report.json。"
)
SYSTEM = (
    "可用工具：list_files、read_orders、summarize_orders、write_report、evaluate_report。"
    "先取得檔案內容，再產生報表；收到檢查結果後決定修正或完成。"
    "完成條件：report.json 存在，且 evaluate_report 的 passed 為 true。"
)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def load_rows(workspace):
    with (workspace / "orders.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def make_tools(workspace):
    def list_files():
        # Only names are observations here; the next call reads the CSV content.
        return {"files": sorted(path.name for path in workspace.iterdir()
                                if path.is_file())}

    def read_orders(path):
        with (workspace / path).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            return {"path": path, "columns": reader.fieldnames,
                    "row_count": len(rows), "rows": rows}

    def summarize_orders(date, status):
        rows = [row for row in load_rows(workspace)
                if row["date"] == date
                and (status is None or row["status"] == status)]
        report = {
            "date": date,
            "order_count": len(rows),
            "item_count": sum(int(row["quantity"]) for row in rows),
            "total_twd": sum(int(row["quantity"]) * int(row["unit_price_twd"])
                             for row in rows),
        }
        return {"filter": {"date": date, "status": status},
                "selected_order_ids": [row["order_id"] for row in rows],
                "report": report}

    def write_report(report):
        save_json(workspace / "report.json", report)
        return {"path": "report.json", "written": True}

    def evaluate_report():
        # The task's acceptance rule is written here, independently of the
        # status argument that the policy previously gave summarize_orders.
        rows = load_rows(workspace)
        accepted = [row for row in rows
                    if row["date"] == TASK_DATE and row["status"] == "completed"]
        expected = {
            "date": TASK_DATE,
            "order_count": len(accepted),
            "item_count": sum(int(row["quantity"]) for row in accepted),
            "total_twd": sum(int(row["quantity"]) * int(row["unit_price_twd"])
                             for row in accepted),
        }
        actual = json.loads((workspace / "report.json").read_text(encoding="utf-8"))
        differences = [
            {"field": key, "expected": value, "actual": actual.get(key)}
            for key, value in expected.items() if actual.get(key) != value
        ]
        extra_fields = sorted(set(actual) - set(expected))
        return {
            "passed": not differences and not extra_fields,
            "rule": {"date": TASK_DATE, "status": "completed"},
            "differences": differences,
            "extra_fields": extra_fields,
            "accepted_order_ids": [row["order_id"] for row in accepted],
            "excluded_same_date_order_ids": [
                row["order_id"] for row in rows
                if row["date"] == TASK_DATE and row["status"] != "completed"
            ],
        }

    return {
        "list_files": list_files,
        "read_orders": read_orders,
        "summarize_orders": summarize_orders,
        "write_report": write_report,
        "evaluate_report": evaluate_report,
    }


def tool_call(name, **arguments):
    return {"type": "tool_call", "name": name, "arguments": arguments}


def scripted_policy(messages, first_filter):
    """Explicit, fixed rules for this exercise; no model is called."""
    results = [message for message in messages if message["role"] == "tool"]
    if not results:
        return tool_call("list_files")
    latest = results[-1]
    name, data = latest["name"], latest["result"]["data"]
    if name == "list_files":
        return tool_call("read_orders", path="orders.csv")
    if name == "read_orders":
        status = "completed" if first_filter == "completed" else None
        return tool_call("summarize_orders", date=TASK_DATE, status=status)
    if name == "summarize_orders":
        return tool_call("write_report", report=data["report"])
    if name == "write_report":
        return tool_call("evaluate_report")
    if name == "evaluate_report" and not data["passed"]:
        # Feedback changes the next action: use the requested status filter.
        return tool_call("summarize_orders", date=TASK_DATE, status="completed")
    return {"type": "final", "text": "report.json 已寫入，日期、筆數、件數與金額檢查通過。"}


def run(workspace, first_filter, max_tool_calls):
    workspace.mkdir(parents=True, exist_ok=True)
    # Each run replaces this exercise's input and output files in its own folder.
    # Removing only these old outputs makes the first observation reproducible.
    for name in ("report.json", "trace.json", "run.json"):
        path = workspace / name
        if path.exists():
            path.unlink()
    (workspace / "orders.csv").write_text(FIXTURE, encoding="utf-8")
    tools = make_tools(workspace)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": REQUEST},
    ]
    tool_calls = 0
    decisions = 0
    while True:
        decision = scripted_policy(messages, first_filter)
        decisions += 1
        if decision["type"] == "final":
            messages.append({"role": "assistant", "content": decision["text"]})
            status = "completed"
            stop_reason = "acceptance_passed"
            break
        if tool_calls >= max_tool_calls:
            status = "stopped"
            stop_reason = "tool_call_budget"
            break

        call_id = f"call_{tool_calls + 1:03d}"
        messages.append({"role": "assistant", "tool_call": {"id": call_id, **decision}})
        # This lookup is the point at which the request becomes a real function call.
        result = tools[decision["name"]](**decision["arguments"])
        tool_calls += 1
        messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": decision["name"],
            "result": {"status": "completed", "data": result},
        })

    evaluations = [message["result"]["data"] for message in messages
                   if message["role"] == "tool" and message["name"] == "evaluate_report"]
    report_path = workspace / "report.json"
    summary = {
        "policy": "authored fixed rules for this five-row exercise",
        "first_filter": first_filter,
        "max_tool_calls": max_tool_calls,
        "status": status,
        "stop_reason": stop_reason,
        "decision_count": decisions,
        "tool_call_count": tool_calls,
        "evaluation_results": [item["passed"] for item in evaluations],
        "last_evaluation": evaluations[-1] if evaluations else None,
        "report": json.loads(report_path.read_text(encoding="utf-8"))
                  if report_path.exists() else None,
        "trace_message_count": len(messages),
    }
    save_json(workspace / "trace.json", messages)
    save_json(workspace / "run.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="experiments/output/morning-agentloop2026/repair")
    parser.add_argument("--first-filter", choices=("all", "completed"), default="all")
    parser.add_argument("--max-tool-calls", type=int, default=8)
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    output = Path(args.output)
    if not output.is_absolute():
        output = project_root / output
    print(json.dumps(run(output, args.first_filter, args.max_tool_calls),
                     ensure_ascii=False, indent=2))
