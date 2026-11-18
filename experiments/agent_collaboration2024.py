"""把課堂的模型選擇、訊息路徑與裁判規則算出來。Python 標準函式庫即可執行。"""
from collections import Counter
from decimal import Decimal
from pathlib import Path
import json

AGENTS = ("A", "B", "C")
# 每列是接收者，每欄是被讀取的回答。對角線包含自己的上一輪。
VISIBILITY = {
    "Memory": ((1, 1, 1), (1, 1, 1), (1, 1, 1)),
    "Report": ((1, 1, 1), (1, 1, 0), (1, 0, 1)),
    "Relay": ((1, 1, 0), (0, 1, 1), (1, 0, 1)),
    "Debate": ((1, 1, 1), (0, 1, 1), (0, 1, 1)),
}

def routing_example(easy_count=6, hard_count=4):
    # 自訂題型與成本；改題數時，分流與 cascade 都按同一批題目計算。
    tasks = ["easy"] * easy_count + ["hard"] * hard_count
    count = len(tasks)
    cheap, strong, selector = Decimal("1"), Decimal("8"), Decimal("0.2")
    routed_answers = ["cheap" if kind == "easy" else "strong" for kind in tasks]
    policies = [
        ("全部用便宜模型", ["cheap"] * count, False),
        ("全部用強模型", ["strong"] * count, False),
        ("依難度分流", routed_answers, True),
    ]
    if hard_count:
        one_error = routed_answers.copy()
        one_error[easy_count] = "cheap"
        policies.append(("一題難題誤送便宜模型", one_error, True))
    rows = []
    for label, decisions, routed in policies:
        cost = sum((cheap if m == "cheap" else strong) for m in decisions)
        cost += count * selector if routed else 0
        correct = sum(m == "strong" or kind == "easy"
                      for kind, m in zip(tasks, decisions))
        rows.append({"policy": label, "cheap_calls": decisions.count("cheap"),
                     "strong_calls": decisions.count("strong"),
                     "selector_calls": count if routed else 0,
                     "cost": str(cost), "correct": correct, "questions": count})
    # 先跑便宜模型，再讓強模型處理難題；此算例的評分器正確識別難題，評分費用設為零。
    rows.append({"policy": "先便宜再升級難題", "cheap_calls": count,
                 "strong_calls": hard_count, "selector_calls": 0,
                 "cost": str(count * cheap + hard_count * strong),
                 "correct": count, "questions": count})
    return rows

def visible_answers(mode, previous):
    matrix = VISIBILITY[mode]
    return {
        receiver: {sender: previous[sender] for j, sender in enumerate(AGENTS)
                   if matrix[i][j]}
        for i, receiver in enumerate(AGENTS)
    }

def message_budget(mode, rounds=3, base_tokens=300, answer_tokens=100):
    # 每次固定輸入含題目、角色、自身上下文；另計收到的其他 Agent 回答。
    matrix = VISIBILITY[mode]
    edges = sum(matrix[i][j] for i in range(3) for j in range(3) if i != j)
    calls = 3 * rounds
    latest_cross = edges * answer_tokens * max(rounds - 1, 0)
    history_cross = edges * answer_tokens * rounds * (rounds - 1) // 2
    return {"mode": mode, "directed_edges": edges, "calls": calls,
            "latest_only_input_tokens": calls * base_tokens + latest_cross,
            "all_previous_input_tokens": calls * base_tokens + history_cross,
            "output_tokens": calls * answer_tokens}

def price_review(price="120", discount="0.75", shipping="10"):
    price, discount, shipping = Decimal(price), Decimal(discount), Decimal(shipping)
    proposals = {"A": (price + shipping) * discount,
                 "B": (price + shipping) * discount,
                 "C": price * discount + shipping}
    correct = price * discount + shipping
    vote = Counter(proposals.values()).most_common(1)[0][0]
    return {"task": f"商品{price}元，商品金額乘{discount}，再加{shipping}元運費",
            "candidates": {k: str(v) for k, v in proposals.items()},
            "majority": str(vote), "calculated_answer": str(correct),
            "candidates_that_match": [k for k, v in proposals.items() if v == correct],
            "trace": [f"商品折後：{price} × {discount} = {price * discount}",
                      f"加運費：{price * discount} + {shipping} = {correct}"]}

def contribution_example():
    # 原片 21:38 圖上的六個評分；本練習直接取收到的分數平均。
    scores = {
        "project_manager": {"programmer": 10, "user": 8},
        "programmer": {"project_manager": 7, "user": 9},
        "user": {"project_manager": 7, "programmer": 10},
    }
    received = {name: [] for name in scores}
    for outgoing in scores.values():
        for name, score in outgoing.items(): received[name].append(score)
    return {name: sum(values) / len(values) for name, values in received.items()}

def run_examples():
    previous = {"A": "A 的第 0 輪回答", "B": "B 的第 0 輪回答", "C": "C 的第 0 輪回答"}
    return {
        "routing": routing_example(),
        "visibility": {mode: visible_answers(mode, previous) for mode in VISIBILITY},
        "budget": [message_budget(mode) for mode in VISIBILITY],
        "price": price_review(), "contribution": contribution_example(),
    }

if __name__ == "__main__":
    result = run_examples()
    destination = Path(__file__).resolve().parents[1] / "sources/notes/agent-collaboration2024-experiment.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
