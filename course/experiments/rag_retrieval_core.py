"""RAG 講義的可執行小實驗；只使用 Python 標準函式庫。
執行：python experiments/rag_retrieval_core.py
"""
from collections import defaultdict
import json
import math


def make_chunks(text, size=512, stride=384):
    if not (0 < stride <= size):
        raise ValueError("需要 0 < stride <= size")
    chunks = []
    for start in range(0, len(text), stride):
        chunks.append({
            "id": f"char-{start}",
            "start": start,
            "end": min(start + size, len(text)),
            "text": text[start:start + size],
        })
        if start + size >= len(text):
            break
    return chunks


def rrf_scores(*ranked_lists, k=60):
    if not math.isfinite(k) or k < 0:
        raise ValueError("k 需為非負有限數")
    scores = defaultdict(float)
    for ranked in ranked_lists:
        # 一個檢索器對同一個片段只投一次票。
        for rank, doc_id in enumerate(dict.fromkeys(ranked), start=1):
            scores[doc_id] += 1 / (k + rank)
    return dict(scores)


def rrf(*ranked_lists, k=60):
    scores = rrf_scores(*ranked_lists, k=k)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def cosine(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("向量需要相同且非零的維度")
    denominator = math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))
    if denominator == 0:
        raise ValueError("零向量沒有餘弦方向")
    return sum(x*y for x, y in zip(a, b)) / denominator


def assignment_score(correct, partial, unknown, wrong):
    counts = [correct, partial, unknown, wrong]
    if any(not isinstance(x, int) or x < 0 for x in counts) or sum(counts) == 0:
        raise ValueError("各類題數需為非負整數，總題數需大於0")
    return (correct + 0.5 * partial - wrong) / sum(counts)


def main():
    sparse = ["c1", "c4", "c3", "c5", "c2"]
    dense = ["c5", "c1", "c3", "c4", "c2"]
    rank = rrf(sparse, dense)
    # 原投影片的手算例子：順序與小數精度都需一致。
    assert rank == ["c1", "c5", "c4", "c3", "c2"]
    scores = rrf_scores(sparse, dense)
    assert math.isclose(scores["c1"], 1/61 + 1/62)
    assert rrf_scores(["a", "a", "b"]) == rrf_scores(["a", "b"])
    assert math.isclose(assignment_score(30, 5, 5, 10), 0.45)
    chunks = make_chunks("我愛生成式人工智慧與機器學習導論", size=4, stride=3)
    report = {
        "rrf_rank": rank,
        "rrf_scores": scores,
        "chunks": chunks,
        "cosine_apple_banana": cosine([2.8, 5.2], [1.8, 3.8]),
        "cosine_apple_car": cosine([2.8, 5.2], [5.7, 1.3]),
        "assignment_average": assignment_score(30, 5, 5, 10),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
