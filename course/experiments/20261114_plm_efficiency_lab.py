"""2022 助教課：用小數字走完資料、參數與推論成本。
執行：python experiments/20261114_plm_efficiency_lab.py
所有輸入都是本講義自行設計的算例，僅使用 Python 標準函式庫。
"""
from __future__ import annotations
import json
import math
from pathlib import Path

def softmax(values, temperature=1.0):
    scaled = [v / temperature for v in values]
    maximum = max(scaled)
    exp_values = [math.exp(v - maximum) for v in scaled]
    denominator = sum(exp_values)
    return [v / denominator for v in exp_values]

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def matvec(matrix, vector):
    return [dot(row, vector) for row in matrix]

def matmul(a, b):
    columns = list(zip(*b))
    return [[dot(row, column) for column in columns] for row in a]

def add(a, b):
    return [x + y for x, y in zip(a, b)]

def verbalizer_demo():
    # 類別順序固定為 entailment、neutral、contradiction。
    vocabulary = ["good", "yes", "run", "joy", "no", "maybe"]
    logits = [4.0, 1.0, -2.0, 0.0, 3.0, 2.0]
    label_words = ["yes", "maybe", "no"]
    indices = [vocabulary.index(word) for word in label_words]
    selected = [logits[index] for index in indices]
    probabilities = softmax(selected)
    target = 2
    return {
        "vocabulary": vocabulary,
        "all_logits": logits,
        "label_words": label_words,
        "selected_logits": selected,
        "class_probabilities": probabilities,
        "predicted_label": max(range(3), key=probabilities.__getitem__),
        "loss": -math.log(probabilities[target]),
        "logit_gradient": [p - int(i == target) for i, p in enumerate(probabilities)],
        "classifier_head_parameters_d768_c3": 768 * 3 + 3,
        "k16_three_class_train": 16 * 3,
        "k16_three_class_dev": 16 * 3,
    }

def pet_demo():
    # 分別取三個 verbalizer 對應類別的 logits；每位老師等權。
    teachers = [[4.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
    mean_logits = [sum(values) / len(teachers) for values in zip(*teachers)]
    soft_target = softmax(mean_logits, temperature=2.0)
    average_probabilities = [
        sum(values) / len(teachers)
        for values in zip(*(softmax(row, temperature=2.0) for row in teachers))
    ]
    student = softmax([0.0, 0.0, 0.0])
    return {
        "teacher_logits": teachers,
        "mean_logits": mean_logits,
        "temperature": 2.0,
        "soft_target": soft_target,
        "average_teacher_probabilities_different_operation": average_probabilities,
        "student_initial_probabilities": student,
        "student_cross_entropy": -sum(q * math.log(p) for q, p in zip(soft_target, student)),
        "student_logit_gradient": [p - q for p, q in zip(student, soft_target)],
    }

def adapter_demo():
    h = [1.0, -2.0, 3.0, 0.0]
    down = [[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 1.0]]
    down_bias = [3.0, 3.0]
    up = [[1.0, 0.0], [0.0, 1.0], [-1.0, 1.0], [0.5, -0.5]]
    pre_activation = add(matvec(down, h), down_bias)
    bottleneck = [max(0.0, value) for value in pre_activation]
    delta = matvec(up, bottleneck)
    return {
        "h": h, "down": down, "down_bias": down_bias, "up": up,
        "pre_activation": pre_activation, "relu": bottleneck,
        "delta_h": delta, "adapted_h": add(h, delta),
        "parameters_d4_r2_with_both_biases": 2 * 4 * 2 + 2 + 4,
    }

def lora_demo():
    # 輸入維度4、輸出維度3、rank1；alpha/r=1，bias略去。
    w = [[1.0, 0.0, 0.0, 1.0],
         [0.0, 1.0, 1.0, 0.0],
         [1.0, -1.0, 0.0, 0.0]]
    a = [[1.0, -1.0, 0.0, 0.5]]
    b = [[2.0], [-1.0], [0.5]]
    x = [1.0, 2.0, -1.0, 0.0]
    delta_w = matmul(b, a)
    merged_w = [add(row, delta) for row, delta in zip(w, delta_w)]
    unmerged = add(matvec(w, x), matvec(b, matvec(a, x)))
    merged = matvec(merged_w, x)
    # 用同一個線性損失上游梯度示範 A、B 都設零會卡住的原因。
    upstream = [1.0, -2.0, 0.5]
    a_x = matvec(a, x)[0]
    gradient_b_when_b_zero = [g * a_x for g in upstream]
    gradient_a_when_b_zero = [0.0] * len(x)
    return {
        "w": w, "a": a, "b": b, "x": x,
        "base_output": matvec(w, x), "a_x": matvec(a, x),
        "delta_w": delta_w, "delta_output": matvec(b, matvec(a, x)),
        "unmerged_output": unmerged, "merged_output": merged,
        "maximum_absolute_difference": max(abs(u - v) for u, v in zip(unmerged, merged)),
        "full_weight_count": 3 * 4, "lora_weight_count": 1 * (3 + 4),
        "gradient_b_when_b_zero": gradient_b_when_b_zero,
        "gradient_a_when_b_zero": gradient_a_when_b_zero,
        "both_zero_initialization_gradient_a": [0.0] * 4,
        "both_zero_initialization_gradient_b": [0.0] * 3,
    }

def prefix_demo():
    original_logits = [0.0, math.log(3.0)]
    original_values = [2.0, 6.0]
    prefix_logits = [math.log(4.0)]
    prefix_values = [10.0]
    original_weights = softmax(original_logits)
    joint_weights = softmax(original_logits + prefix_logits)
    original_h = dot(original_weights, original_values)
    new_h = dot(joint_weights, original_values + prefix_values)
    prefix_mass = sum(joint_weights[len(original_values):])
    prefix_h = dot(softmax(prefix_logits), prefix_values)
    return {
        "original_logits": original_logits,
        "original_weights": original_weights,
        "original_h": original_h,
        "joint_weights_old_then_prefix": joint_weights,
        "new_h": new_h, "prefix_mass": prefix_mass, "prefix_only_h": prefix_h,
        "correct_delta_h": prefix_mass * (prefix_h - original_h),
        "incorrect_old_plus_prefix_contribution": original_h + prefix_mass * prefix_h,
    }

def parameter_budget():
    d, f, layers, classes, base, tasks, bytes_per_weight = 768, 3072, 12, 3, 110_000_000, 100, 4
    adapter_rank, lora_rank, prefix_length, prompt_length = 16, 4, 20, 20
    head = d * classes + classes
    adapter = 2 * layers * (2 * d * adapter_rank + adapter_rank + d)
    lora_ffn = layers * 2 * lora_rank * (d + f)
    prefix_kv = 2 * layers * prefix_length * d
    soft_prompt = prompt_length * d
    # 固定分類 head 的帳本：每種方法都額外存一個3類head。
    methods = {
        "adapter_two_per_layer_ln_frozen": adapter,
        "lora_both_ffn_matrices": lora_ffn,
        "prefix_deployed_kv": prefix_kv,
        "soft_prompt_input_only": soft_prompt,
    }
    result = {
        "configuration": {"d": d, "f": f, "layers": layers, "classes": classes,
                          "base": base, "tasks": tasks, "bytes_per_weight": bytes_per_weight},
        "head": head,
        "full_finetuning_100_tasks_MB": tasks * (base + head) * bytes_per_weight / 1_000_000,
        "methods": {},
        "embedding_direct_V30000_H768": 30_000 * 768,
        "embedding_factorized_V30000_E128_H768": 30_000 * 128 + 128 * 768,
    }
    for name, module in methods.items():
        per_task = module + head
        result["methods"][name] = {
            "module": module, "per_task_including_head": per_task,
            "percent_of_base": 100 * per_task / base,
            "shared_base_plus_100_tasks_MB": (base + tasks * per_task) * bytes_per_weight / 1_000_000,
        }
    return result

def early_exit_demo():
    # 手工設計的六筆輸出軌跡，用來檢查門檻邏輯，並非訓練實驗或論文分數。
    labels = [0, 1, 0, 1, 1, 0]
    predictions = [[0,0,0,0], [0,1,1,1], [1,1,0,0],
                   [1,1,1,1], [0,0,1,1], [1,0,0,0]]
    confidence = [[.98,.99,.99,.99], [.60,.85,.95,.98], [.92,.93,.96,.98],
                  [.55,.65,.72,.90], [.55,.60,.70,.95], [.60,.70,.85,.95]]
    reports = []
    for threshold in [.70, .80, .90, .95, 1.01]:
        chosen, correct = [], 0
        for label, pred, conf in zip(labels, predictions, confidence):
            index = next((i for i, c in enumerate(conf) if c >= threshold), 3)
            chosen.append(index + 1)
            correct += int(pred[index] == label)
        mean_layers = sum(chosen) / len(chosen)
        reports.append({"threshold": threshold, "exit_layers": chosen,
                        "correct": correct, "samples": len(labels),
                        "accuracy": correct / len(labels), "mean_layers": mean_layers,
                        "saved_layer_fraction": 1 - mean_layers / 4})
    return {"labels": labels, "predictions": predictions, "confidence": confidence,
            "rows": reports, "lte_regression_targets_error_0_05_2":
            [1 - math.tanh(e) for e in [0.0, 0.5, 2.0]]}

def run_all():
    return {"verbalizer": verbalizer_demo(), "pet": pet_demo(),
            "adapter": adapter_demo(), "lora": lora_demo(), "prefix": prefix_demo(),
            "budget": parameter_budget(), "early_exit": early_exit_demo()}

if __name__ == "__main__":
    results = run_all()
    output = Path(__file__).with_name("20261114_plm_efficiency_results.json")
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n結果已存入：{output}")
