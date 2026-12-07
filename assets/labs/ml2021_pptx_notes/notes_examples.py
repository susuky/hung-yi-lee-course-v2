from fractions import Fraction
import json

def damping_rows(lambdas=(0, 4, 12)):
    rows = []
    for lam in lambdas:
        step = Fraction(8, 4 + lam)
        position = 1 + step
        loss = 2 * (position - 3) ** 2
        rows.append({"lambda": lam, "step": float(step),
                     "position": float(position), "loss": float(loss)})
    return rows

def batch_moments(xs):
    xs = [Fraction(x) for x in xs]
    mean = sum(xs) / len(xs)
    variance = sum((x - mean) ** 2 for x in xs) / len(xs)
    return float(mean), float(variance)

def normalize(xs, mean, variance):
    return [(x - mean) / variance ** .5 for x in xs]

def bn_rows():
    first, second = [0, 2], [8, 12]
    m1, v1 = batch_moments(first)
    m2, v2 = batch_moments(second)
    return [
        {"case": "step 1 with step 1 statistics", "input": first, "mean": m1,
         "variance": v1, "output": normalize(first, m1, v1)},
        {"case": "step 2 with step 2 statistics", "input": second, "mean": m2,
         "variance": v2, "output": normalize(second, m2, v2)},
        {"case": "step 2 with step 1 statistics", "input": second, "mean": m1,
         "variance": v1, "output": normalize(second, m1, v1)}
    ]

if __name__ == "__main__":
    print(json.dumps({"damping": damping_rows(), "bn": bn_rows()}, indent=2))
