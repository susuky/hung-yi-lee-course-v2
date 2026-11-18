"""聚餐 Agent 的可重播練習：固定規則展示狀態、行動與記憶的資料流。"""
from copy import deepcopy
from pathlib import Path
import json

def choose_action(state, memory):
    if state["date"] is None:
        return {"tool": "poll_friends"}, "先取得大家可配合的時間"
    if memory.get("check_seats_first") and "A" not in state["checked"]:
        return {"tool": "check_seats", "restaurant": "A"}, "根據前次經驗，先查本次座位"
    if state["last_rejection"] == "A" and state["alternatives"] is None:
        return {"tool": "search_alternatives"}, "A 本次客滿，找替代餐廳"
    if state["last_rejection"] == "A":
        return {"tool": "book", "restaurant": state["alternatives"][0]}, "依搜尋結果改訂 B"
    if state["checked"].get("A") is False:
        return {"tool": "search_alternatives"}, "查到 A 本次無位，尋找替代店"
    return {"tool": "book", "restaurant": "A"}, "依目前資料向 A 訂位"

def environment(action, seats):
    tool = action["tool"]
    if tool == "poll_friends":
        return {"date": "週四晚上"}
    if tool == "check_seats":
        name = action["restaurant"]
        return {"restaurant": name, "available": seats[name]}
    if tool == "search_alternatives":
        return {"candidates": [name for name, available in seats.items() if available and name != "A"]}
    name = action["restaurant"]
    return {"restaurant": name, "confirmed": seats[name]}

def apply_observation(state, action, result):
    if action["tool"] == "poll_friends":
        state["date"] = result["date"]
    elif action["tool"] == "check_seats":
        state["checked"][result["restaurant"]] = result["available"]
        if not result["available"]:
            state["last_rejection"] = result["restaurant"]
    elif action["tool"] == "search_alternatives":
        state["alternatives"] = result["candidates"]
    elif result["confirmed"]:
        state["booking"] = result["restaurant"]
    else:
        state["last_rejection"] = result["restaurant"]

def run_episode(seats, memory):
    state = {"date": None, "checked": {}, "alternatives": None,
             "last_rejection": None, "booking": None}
    trace = []
    goal = "讓朋友在最多人有空的時段完成聚餐訂位"
    while state["booking"] is None:
        action, plan = choose_action(state, memory)
        before = deepcopy(state)
        result = environment(action, seats)
        apply_observation(state, action, result)
        trace.append({"step": len(trace) + 1, "goal": goal, "state_before": before,
                      "plan": plan, "action": action, "observation": result,
                      "state_after": deepcopy(state)})
    failed = [row for row in trace if row["action"]["tool"] == "book"
              and row["observation"]["confirmed"] is False]
    learned = deepcopy(memory)
    if failed:
        learned.update({"check_seats_first": True,
                        "event": "前次週四晚上向 A 訂位，收到客滿回覆",
                        "lesson": "熱門時段先查本次座位，再決定訂位安排"})
    return {"goal": goal, "memory_in": memory, "trace": trace,
            "final_state": state, "memory_out": learned}

def run_examples():
    first = run_episode({"A": False, "B": True}, {})
    second = run_episode({"A": True, "B": True}, first["memory_out"])
    return {"description": "固定規則的資料流練習；每輪只讀當時已回傳的資訊。",
            "first": first, "second": second}

def compare_memory():
    rows = []
    for available in (False, True):
        for use_memory in (False, True):
            result = run_episode({'A': available, 'B': True},
                                 {'check_seats_first': True} if use_memory else {})
            rows.append({'A_available': available, 'memory': use_memory,
                         'calls': len(result['trace']),
                         'actions': [r['action']['tool'] for r in result['trace']],
                         'booking': result['final_state']['booking']})
    return rows

def show(result):
    for key in ("first", "second"):
        episode = result[key]
        print(key, "memory =", episode["memory_in"])
        for row in episode["trace"]:
            print(row["step"], row["plan"], "=>", row["action"], "=>", row["observation"])
        print("完成訂位:", episode["final_state"]["booking"], episode["final_state"]["date"])

if __name__ == "__main__":
    result = run_examples()
    show(result)
    root = Path(__file__).resolve().parents[1]
    path = root / "sources/notes/20261114-evening-agent-principles2024-replay-results.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
