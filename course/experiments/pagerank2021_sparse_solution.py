"""Pure-Python implementation of the 2021 HW4 PageRank interface."""
import json
import sys

def pagerank(incoming, d=0.85, steps=50):
    n = len(incoming)
    outgoing = [set() for _ in range(n)]
    for target, sources in enumerate(incoming):
        for source in sources:
            outgoing[source].add(target)

    score = [1.0 / n] * n
    for _ in range(steps):
        next_score = [(1 - d) / n] * n
        for source, targets in enumerate(outgoing):
            if targets:
                share = d * score[source] / len(targets)
                for target in sorted(targets):
                    next_score[target] += share
            else:
                share = d * score[source] / n
                for target in range(n):
                    next_score[target] += share
        score = next_score

    order = sorted(range(n), key=lambda page: -score[page])
    return score, order

def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        incoming = json.load(f)
    score, order = pagerank(incoming)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(order, f)
    print("Saved", len(order), "page IDs after 50 updates.")

if __name__ == "__main__":
    main()
