"""本課可手算的算例：參數、儲存、標籤評分與整數問題。"""
from collections import Counter

# 參數量與十進位儲存空間
hidden_size = 768
classes = 3
head_parameters = classes * hidden_size + classes
dimension = 4096
rank = 8
lora_parameters = 2 * dimension * rank
base_matrix_parameters = dimension * dimension
base_parameters = 7_000_000_000
adapter_parameters = 8_000_000
tasks = 100
bytes_per_parameter = 2
full_gb = tasks * base_parameters * bytes_per_parameter / 1_000_000_000
shared_gb = (base_parameters + tasks * adapter_parameters) * bytes_per_parameter / 1_000_000_000

print(f"分類 head：{head_parameters:,} 個參數")
print(f"LoRA：{lora_parameters:,} / {base_matrix_parameters:,}，比例 {lora_parameters / base_matrix_parameters:.4%}")
print(f"100 份完整權重：{full_gb:g} GB；共用底座加 Adapter：{shared_gb:g} GB")

# 評分規則：同一組輸出可以對不同標籤計分
original_labels = ["正", "負", "正", "負"]
flipped_labels = ["負", "正", "負", "正"]
predictions = flipped_labels.copy()
def accuracy(predicted, expected):
    return sum(a == b for a, b in zip(predicted, expected)) / len(expected)

print(f"反轉輸出對原標籤：{accuracy(predictions, original_labels):.0%}")
print(f"反轉輸出對反轉規則：{accuracy(predictions, flipped_labels):.0%}")

# 合成線性分類：公式是教學設定
point = (3, 5)
score = 2 * point[0] + point[1]
print(f"數值分類：2×{point[0]}+{point[1]}={score} → {'Bar' if score > 10 else 'Foo'}")

# 雞鴨兔：同時滿足三個條件的非負整數解
animals = 30
legs = 72
solutions = []
for chicken in range(animals + 1):
    for duck in range(animals + 1 - chicken):
        rabbit = animals - chicken - duck
        if chicken == 2 * duck and 2 * chicken + 2 * duck + 4 * rabbit == legs:
            solutions.append((chicken, duck, rabbit))
print(f"雞、鴨、兔的解：{solutions}")

# Least-to-most：先算單趟，再算可完成趟數
one_trip = 4 + 1
for minutes_left in [15, 14]:
    print(f"剩 {minutes_left} 分鐘，每趟 {one_trip} 分鐘：完整 {minutes_left // one_trip} 趟")

# Self-consistency：同值答案合票；若有平票，列出並列者
for answers in [[18, 26, 18], [18, 8, 12, 7, 2]]:
    votes = Counter(answers)
    highest = max(votes.values())
    winners = [answer for answer, count in votes.items() if count == highest]
    print(f"候選 {answers}：最高票 {highest}，並列答案 {winners}")
