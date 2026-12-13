import matplotlib
matplotlib.use("Agg")

# # 2024 RLHF：自己算一次，看看偏好如何改變機率
# 
# 這份 Notebook 對應〈大型語言模型的第三段修練〉。我們用兩個或三個候選答案的小模型，把排序損失、抽多次再挑選、策略更新、獎勵投機、DPO 與雙評分模型逐步算出來。所有小模型數值由本 Notebook 設定；原論文的實驗圖放在講義中另行閱讀。
# 
# 執行順序：從上到下執行全部儲存格。輸出圖表與 results.json 存在目前目錄的 `rlhf2024_output/`。所需套件：NumPy、Matplotlib。先改一個參數，再重跑它與後面的儲存格，比較印出的機率與分數。
# 
# 原課：https://www.youtube.com/watch?v=v12IKvF6Cj8

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

OUTPUT = Path("rlhf2024_output")
OUTPUT.mkdir(parents=True, exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
plt.rcParams.update({"figure.figsize": (8, 4.5), "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

def softmax(values):
    values = np.asarray(values, dtype=float)
    e = np.exp(values - values.max())
    return e / e.sum()

def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.asarray(values, dtype=float)))

def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(OUTPUT / name, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)

results = {}
print("輸出目錄：", OUTPUT.resolve())

# ## 1. 人類選了 A，分數差要怎麼學？
# 
# 令人類偏好的答案分數為 2，另一個為 0。偏好機率是 `sigmoid(2−0)`，損失是 `−log(sigmoid(2−0))`。再把兩個分數都加 7，觀察結果。
# 
# 這個 loss 使用分數差。若有四個不同名次的答案，可以得到六組兩兩比較；同一題的這六組共享原本四個回答。

preferred_score, other_score = 2.0, 0.0
margin = preferred_score - other_score
probability = float(sigmoid(margin))
pair_loss = float(np.logaddexp(0.0, -margin))
shift = 7.0
shifted_probability = float(sigmoid((preferred_score + shift) - (other_score + shift)))
results["pairwise"] = {"scores": [preferred_score, other_score], "margin": margin,
                       "preferred_probability": probability, "loss": pair_loss,
                       "shift": shift, "shifted_probability": shifted_probability,
                       "pairs_from_four_ranked_answers": 4 * 3 // 2}
print(json.dumps(results["pairwise"], ensure_ascii=False, indent=2))
margins = np.linspace(-4, 4, 161)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(margins, sigmoid(margins), color="#047c91")
ax[0].scatter([margin], [probability], color="#bd4b26")
ax[0].set(xlabel="Preferred score - other score", ylabel="Predicted preference probability", ylim=(0, 1))
ax[1].plot(margins, np.logaddexp(0.0, -margins), color="#bd4b26")
ax[1].scatter([margin], [pair_loss], color="#047c91")
ax[1].set(xlabel="Preferred score - other score", ylabel="Pairwise loss")
save_plot(fig, "pairwise-fit.png")

# ## 2. 抽 N 個答案再挑：機會從哪裡增加？
# 
# 假設每次獨立生成，得到合格答案的機率是 0.2；評分器能把合格答案排在不合格答案前面。抽 N 次至少出現一個合格答案的機率是 `1−(1−0.2)**N`。
# 
# 先看 N=1、2、4、8、16、64。這個流程會多做生成與評分，語言模型本身的參數保持在同一個值。把 `good_probability` 改成 0.05，可觀察稀有好答案需要多少抽樣。

good_probability = 0.2
sample_counts = np.array([1, 2, 4, 8, 16, 64])
at_least_one = 1 - (1 - good_probability) ** sample_counts
results["best_of_n"] = {"good_probability": good_probability, "N": sample_counts.tolist(),
                        "success_probability": at_least_one.tolist()}
print(" N    至少一個合格答案")
for n, p in zip(sample_counts, at_least_one):
    print(f"{n:2d}    {p:.9f}")
example_scores = np.array([1, 5, 10])
print("原課三個示意分數的選擇：答案", int(example_scores.argmax()) + 1)
fig, ax = plt.subplots()
ax.plot(sample_counts, at_least_one, "o-", color="#047c91")
ax.set_xscale("log", base=2)
ax.set_xticks(sample_counts, labels=sample_counts)
ax.set(xlabel="Number of independent samples N", ylabel="Probability of at least one good answer",
       ylim=(0, 1.05), title=f"Good-answer probability per sample = {good_probability:g}")
save_plot(fig, "best-of-n.png")

# ## 3. 真正更新一次：好答案從 50% 變成多少？
# 
# 兩個答案的初始 logits 都是 0，所以機率都是 0.5。答案 A 得 0 分，答案 B 得 1 分。把期望分數 `J=Σ p_i r_i` 對 logits 微分，得到 `p_i(r_i−J)`。
# 
# 下面用完整列舉兩個答案來算這個梯度，learning rate 設為 1。這讓你直接看見原課「提高好答案機率」的數值變化。把 learning_rate 改成 2，再算一次。

logits = np.array([0.0, 0.0])
rewards = np.array([0.0, 1.0])
learning_rate = 1.0
before = softmax(logits)
expected_reward_before = float(before @ rewards)
gradient = before * (rewards - expected_reward_before)
updated_logits = logits + learning_rate * gradient
after = softmax(updated_logits)
results["policy_update"] = {"before": before.tolist(), "rewards": rewards.tolist(),
                            "expected_reward_before": expected_reward_before,
                            "gradient": gradient.tolist(), "learning_rate": learning_rate,
                            "updated_logits": updated_logits.tolist(), "after": after.tolist(),
                            "expected_reward_after": float(after @ rewards)}
print(json.dumps(results["policy_update"], ensure_ascii=False, indent=2))
fig, ax = plt.subplots()
x = np.arange(2)
ax.bar(x - 0.18, before, width=0.36, label="Before", color="#9dbdc2")
ax.bar(x + 0.18, after, width=0.36, label="After", color="#047c91")
ax.set_xticks(x, ["Answer A (reward 0)", "Answer B (reward 1)"])
ax.set(ylabel="Generation probability", ylim=(0, 1))
ax.legend()
save_plot(fig, "policy-update.png")

# ## 4. 評分器偏愛一種怪答案時，繼續追分會怎樣？
# 
# 三種回答依序是普通答案、有用答案、討好評分器的怪答案。初始機率設成 0.84、0.15、0.01；回饋模型分別給 0、1、2 分，讀者的效用則是 0、1、−1。
# 
# 我們逐漸加大 `strength`，令新機率正比於 `原機率 × exp(strength × 回饋分數)`。接著分別計算回饋模型分數與讀者效用。這個三回答世界的數字是為了展示機制；講義另附 2020 摘要論文的實際曲線。
# 
# 同一個小模型也能精確解出帶 KL 項的最優機率：`p_beta ∝ p_ref × exp(reward/beta)`。表格中的 beta 越小，回饋分數在目標裡的相對份量越大。

reference = np.array([0.84, 0.15, 0.01])
model_scores = np.array([0.0, 1.0, 2.0])
reader_utility = np.array([0.0, 1.0, -1.0])
strengths = np.linspace(0, 7, 141)
policies = np.array([softmax(np.log(reference) + t * model_scores) for t in strengths])
model_curve = policies @ model_scores
reader_curve = policies @ reader_utility
kl_curve = np.sum(policies * (np.log(policies) - np.log(reference)), axis=1)
peak_index = int(reader_curve.argmax())
check_strengths = [0.0, 2.0, 4.0, 7.0]
check_rows = []
for t in check_strengths:
    p = softmax(np.log(reference) + t * model_scores)
    check_rows.append({"strength": t, "probabilities": p.tolist(),
                      "model_score": float(p @ model_scores),
                      "reader_utility": float(p @ reader_utility),
                      "KL": float(np.sum(p * (np.log(p) - np.log(reference))))})
beta_rows = []
for beta in [4.0, 2.0, 1.0, 0.5, 0.25, 0.1]:
    p = softmax(np.log(reference) + model_scores / beta)
    kl = float(np.sum(p * (np.log(p) - np.log(reference))))
    beta_rows.append({"beta": beta, "probabilities": p.tolist(),
                     "model_score": float(p @ model_scores), "reader_utility": float(p @ reader_utility),
                     "KL": kl, "objective": float(p @ model_scores) - beta * kl})
results["reward_overoptimization"] = {"reference": reference.tolist(),
    "model_scores": model_scores.tolist(), "reader_utility": reader_utility.tolist(),
    "checkpoints": check_rows, "best_reader_strength_on_grid": float(strengths[peak_index]),
    "best_reader_utility_on_grid": float(reader_curve[peak_index]), "KL_regularized": beta_rows}
print("固定四個訓練強度：")
print(json.dumps(check_rows, ensure_ascii=False, indent=2))
print("不同 beta 的解析解：")
for row in beta_rows:
    print(f"beta={row['beta']:4.2f}, RM={row['model_score']:.4f}, reader={row['reader_utility']:.4f}, KL={row['KL']:.4f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].plot(strengths, model_curve, label="Reward-model score", color="#047c91")
ax[0].plot(strengths, reader_curve, label="Reader utility", color="#bd4b26")
ax[0].axvline(strengths[peak_index], color="#777777", linestyle=":", label="Reader peak on grid")
ax[0].set(xlabel="Optimization strength", ylabel="Expected score", title="Illustrative three-answer world")
ax[0].legend()
for i, label in enumerate(["Generic answer", "Useful answer", "Reward trick"]):
    ax[1].plot(strengths, policies[:, i], label=label)
ax[1].set(xlabel="Optimization strength", ylabel="Generation probability", ylim=(0, 1))
ax[1].legend()
save_plot(fig, "reward-overoptimization.png")

# ## 5. DPO 的四個 log probability
# 
# 同一個 prompt 下，人類偏好 B。參考模型對 A、B 各給 0.5；目前模型對 A 給 0.4、B 給 0.6。DPO 比較的是：B 相對參考模型增加了多少，減去 A 相對參考模型增加了多少。
# 
# `z = beta × [log(pi(B)/ref(B)) − log(pi(A)/ref(A))]`
# 
# `loss = −log(sigmoid(z))`
# 
# 這裡以兩個完整回答作為兩類。套到語言模型時，一個完整回答的 log probability 要由各個回答 token 的條件 log probability 相加。原論文：arXiv:2305.18290v1，第 4 節。

reference_dpo = np.array([0.5, 0.5])
policy_dpo = np.array([0.4, 0.6])
chosen, rejected = 1, 0
beta_dpo = 0.5
chosen_ratio = float(np.log(policy_dpo[chosen] / reference_dpo[chosen]))
rejected_ratio = float(np.log(policy_dpo[rejected] / reference_dpo[rejected]))
z = beta_dpo * (chosen_ratio - rejected_ratio)
dpo_loss = float(np.logaddexp(0.0, -z))
results["DPO"] = {"reference": reference_dpo.tolist(), "policy": policy_dpo.tolist(),
                  "chosen_index": chosen, "rejected_index": rejected, "beta": beta_dpo,
                  "chosen_log_ratio": chosen_ratio, "rejected_log_ratio": rejected_ratio,
                  "z": z, "preference_probability": float(sigmoid(z)), "loss": dpo_loss,
                  "loss_when_policy_equals_reference": float(np.log(2.0))}
print(json.dumps(results["DPO"], ensure_ascii=False, indent=2))

# ## 6. Llama 2 的兩位評分者，這一次聽誰的？
# 
# 原論文的組合方式是條件選擇。若 prompt 被標成 safety 類，或 safety 分數小於 0.15，就採 safety 分數；其餘情況採 helpfulness 分數。下面的數字是自訂測試值，用來看清楚分支。0.15 是 Llama 2 論文當年的設定。
# 
# 第四列刻意放在 0.15：因為條件是 `< 0.15`，未被標成 safety 的這一列會採 helpfulness。原論文接著還做 logit、whitening 與 KL 項；本格顯示的是最前面的 `R_c` 選擇。

gate_cases = [
    {"case": "ordinary_safe", "is_safety": False, "safety": 0.90, "helpfulness": 0.80},
    {"case": "low_safety_score", "is_safety": False, "safety": 0.10, "helpfulness": 0.95},
    {"case": "safety_prompt", "is_safety": True, "safety": 0.95, "helpfulness": 0.70},
    {"case": "threshold_equal", "is_safety": False, "safety": 0.15, "helpfulness": 0.70},
]
for row in gate_cases:
    use_safety = row["is_safety"] or row["safety"] < 0.15
    row["selected"] = "safety" if use_safety else "helpfulness"
    row["combined_score"] = row[row["selected"]]
results["Llama2_gate"] = gate_cases
print(json.dumps(gate_cases, ensure_ascii=False, indent=2))

# ## 把輸出留起來
# 
# 再挑三個改動重跑：把單次合格機率從 0.2 改成 0.05；把策略更新的 learning rate 從 1 改成 2；把怪答案的 reward-model 分數從 2 改成 0.5。第三個改動會讓評分器重新把「有用答案」放在最高位，曲線也會跟著改變。每次改完，執行全部儲存格，最後對照這份結果檔。

(OUTPUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("已保存：", OUTPUT / "results.json")
print("圖表：", ", ".join(p.name for p in sorted(OUTPUT.glob("*.png"))))
