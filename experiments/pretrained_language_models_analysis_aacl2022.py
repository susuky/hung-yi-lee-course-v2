"""AACL 2022 Part 1+2：手算例子的可執行版本。

執行：python experiments/pretrained_language_models_analysis_aacl2022.py
使用 Python 標準函式庫，輸出對應講義中的固定小例子。
"""
from collections import Counter
from math import log

print("1. 從原句產生填空目標")
for probability in (0.2, 0.8):
    print(f"P(you)={probability:.1f}, -ln P(you)={-log(probability):.6f}")
print("768 維表示、2 類線性 head 參數 =", 768 * 2 + 2)

print("\n2. Probe selectivity（Hewitt & Liang 2019 Table 1）")
for name, linguistic, control in (
    ("Linear", 97.2, 71.2),
    ("MLP-1", 97.3, 92.8),
):
    print(f"{name}: {linguistic} - {control} = {linguistic-control:.1f} 個百分點")

print("\n3. 四個權重、兩個可調座標（自訂示例）")
theta0 = [10, 20, 30, 40]
projection = [[1, 0], [0, 1], [1, 1], [1, -1]]
z = [2, -1]
delta = [sum(p * v for p, v in zip(row, z)) for row in projection]
theta = [base + update for base, update in zip(theta0, delta)]
print("theta0 =", theta0)
print("z =", z)
print("Pz =", delta)
print("theta =", theta)
print("兩個座標決定四個更新量；第 3 個更新量是前兩個之和，第 4 個是前兩個之差。")

print("\n4. d90 的門檻（自訂準確率示例）")
full_accuracy = 85.0
threshold = 0.9 * full_accuracy
trials = [(1, 70.0), (2, 77.0), (3, 84.0), (4, 85.0)]
first_passing = min(d for d, score in trials if score >= threshold)
print(f"完整微調={full_accuracy:.1f}%, 門檻={threshold:.1f}%")
print("試驗資料 =", trials)
print("這組候選中的最小達標維度 =", first_passing)

print("\n5. 把 DNA 符號換成 token（沿用課堂映射）")
mapping = {"A": "we", "T": "you", "C": "he", "G": "she"}
sequence = "AGAC"
mapped = [mapping[symbol] for symbol in sequence]
inverse = {token: symbol for symbol, token in mapping.items()}
restored = "".join(inverse[token] for token in mapped)
print(sequence, "->", " ".join(mapped), "->", restored)
same_symbol = [(i + 1, j + 1) for i in range(len(sequence))
               for j in range(i + 1, len(sequence)) if sequence[i] == sequence[j]]
print("重複符號的位置對 =", same_symbol)

print("\n6. Flat Parentheses：每個 token 總數為偶數，遮住一個")
paired = [7, 3, 5, 1, 5, None, 7, 3]
counts = Counter(token for token in paired if token is not None)
odd_tokens = sorted(token for token, count in counts.items() if count % 2 == 1)
print("輸入 =", paired)
print("可見次數 =", dict(sorted(counts.items())))
print("唯一出現奇數次的 token =", odd_tokens)

print("\n7. 已知區塊由 1、2、3、4 各出現一次構成")
known_vocabulary = set(range(1, 5))
blocks = [[2, None, 4, 1], [2, None, 4, 3]]
for block in blocks:
    visible = {token for token in block if token is not None}
    missing = sorted(known_vocabulary - visible)
    print("區塊 =", block, "緊鄰線索 =", (block[0], block[2]), "答案 =", missing)
print("兩題左右鄰居同樣是 2、4；第 4 個位置讓答案分成 3 與 1。")

print("\n8. 只知道是連續四個整數，區間起點未知")
block = [5, None, 7, 6]
visible = {token for token in block if token is not None}
possible = []
for start in range(max(visible) - 4 + 1, min(visible) + 1):
    interval = set(range(start, start + 4))
    if visible <= interval:
        possible.extend(sorted(interval - visible))
print("輸入 =", block)
print("合理的缺字候選 =", sorted(set(possible)))
print("候選 4 對應區間 4–7；候選 8 對應區間 5–8。")
