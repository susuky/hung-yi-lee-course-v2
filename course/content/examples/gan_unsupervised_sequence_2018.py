"""本課的六個小實算；執行：python content/examples/gan_unsupervised_sequence_2018.py
所有例子均為講義自製，用來檢查梯度、分布、比例及文字重疊。
課堂方法與原研究的實驗數字，見同名講義的來源欄。
"""
from collections import Counter
from fractions import Fraction
import json
import math


def sigmoid(theta):
    return 1.0 / (1.0 + math.exp(-theta))


def central_difference(fn, x, eps=1e-6):
    return (fn(x + eps) - fn(x - eps)) / (2.0 * eps)


def soft_embedding_example():
    # 自製的 soft weighted embedding；Lee 2018 的 G 則直接輸出連續向量。
    # bad=-1、good=+1，q=P(good)，目標向量為 +1。
    def loss(theta):
        embedding = 2.0 * sigmoid(theta) - 1.0
        return (embedding - 1.0) ** 2

    theta = 0.0
    q = sigmoid(theta)
    embedding = 2.0 * q - 1.0
    grad = 4.0 * (embedding - 1.0) * q * (1.0 - q)
    updated = theta - 0.2 * grad
    fd = central_difference(loss, theta)
    assert abs(grad - fd) < 1e-8
    return {
        "q_before": q,
        "embedding_before": embedding,
        "loss_before": loss(theta),
        "gradient": grad,
        "finite_difference": fd,
        "theta_after_descent": updated,
        "q_after": sigmoid(updated),
        "embedding_after": 2.0 * sigmoid(updated) - 1.0,
        "loss_after": loss(updated),
    }


def ambiguous_alignment_example():
    # 兩域各有 pizza、service 兩個主題，各占 1/2。
    # target label 0/1 表示主題；情緒翻轉已由正/負領域本身決定。
    results = {}
    source_mass = [0.5, 0.5]
    target_mass = [0.5, 0.5]
    for name, mapping in [("preserve_topic", [0, 1]), ("swap_topic", [1, 0])]:
        inverse = [mapping.index(j) for j in range(2)]
        generated_mass = [sum(source_mass[i] for i in range(2) if mapping[i] == j) for j in range(2)]
        cycle_error = sum(source_mass[i] for i in range(2) if inverse[mapping[i]] != i)
        marginal_tv = 0.5 * sum(abs(a - b) for a, b in zip(generated_mass, target_mass))
        topic_error = sum(source_mass[i] for i in range(2) if mapping[i] != i)
        results[name] = {
            "generated_mass": generated_mass,
            "cycle_error": cycle_error,
            "marginal_total_variation": marginal_tv,
            "topic_error": topic_error,
        }
    assert results["swap_topic"]["cycle_error"] == 0
    assert results["swap_topic"]["topic_error"] == 1
    return results


def entropy_example():
    def entropy(probs):
        return -sum(p * math.log(p) for p in probs if p > 0)
    return {
        "style_classifier_90_10_nats": entropy([0.9, 0.1]),
        "style_classifier_50_50_nats": entropy([0.5, 0.5]),
    }


def policy_gradient_example():
    # 用兩個自製候選摘要示範可讀性與重建成本的加權。
    # reward = 可讀性分數 - 重建成本。
    reward_specific = 0.8 - 0.2
    reward_generic = 0.9 - 1.2
    theta = 0.0

    def expected_reward(t):
        q = sigmoid(t)
        return q * reward_specific + (1.0 - q) * reward_generic

    q = sigmoid(theta)
    grad = q * (1.0 - q) * (reward_specific - reward_generic)
    # 逐項期望的 score-function 形式與解析式相等。
    reinforce_mean = q * reward_specific * (1.0 - q) + (1.0 - q) * reward_generic * (-q)
    fd = central_difference(expected_reward, theta)
    assert abs(grad - fd) < 1e-8
    assert abs(grad - reinforce_mean) < 1e-12
    updated = theta + 0.1 * grad
    return {
        "specific_reward": reward_specific,
        "generic_reward": reward_generic,
        "expected_reward_before": expected_reward(theta),
        "gradient_for_ascent": grad,
        "reinforce_expected_gradient": reinforce_mean,
        "finite_difference": fd,
        "theta_after_ascent": updated,
        "probability_specific_after": sigmoid(updated),
        "expected_reward_after": expected_reward(updated),
    }


def overlap_example():
    reference = "合肥 領導幹部 下基層 活動 從簡".split()
    candidate = "合肥 領導幹部 下基層 活動 不 從簡".split()
    r_counts, c_counts = Counter(reference), Counter(candidate)
    matched = sum((r_counts & c_counts).values())
    recall = Fraction(matched, len(reference))
    precision = Fraction(matched, len(candidate))
    f1 = 2 * precision * recall / (precision + recall)
    return {
        "reference_tokens": reference,
        "candidate_tokens": candidate,
        "overlap": matched,
        "unigram_recall": float(recall),
        "unigram_precision": float(precision),
        "unigram_f1": float(f1),
        "f1_fraction": str(f1),
        "meaning_change": "加入不，要求由從簡變成不從簡。",
    }


def data_ratio_example():
    ratio = Fraction(500_000, 3_800_000)
    chance = Fraction(1, 39)
    return {
        "paired_finetuning_fraction": str(ratio),
        "paired_finetuning_percent": float(ratio * 100),
        "paired_data_reduction_factor": float(1 / ratio),
        "uniform_39_phonemes_accuracy_percent": float(chance * 100),
        "supervised_fraction_0_001_percent": 0.001 * 100,
    }


if __name__ == "__main__":
    output = {
        "soft_embedding": soft_embedding_example(),
        "ambiguous_alignment": ambiguous_alignment_example(),
        "style_entropy": entropy_example(),
        "policy_gradient": policy_gradient_example(),
        "unigram_overlap": overlap_example(),
        "data_ratios": data_ratio_example(),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
