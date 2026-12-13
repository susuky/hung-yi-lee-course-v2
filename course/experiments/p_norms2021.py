"""Finite-dimensional p-norms for the 2021 Norm and Distance lesson."""
from pathlib import Path
import argparse
import json
import math
import numpy as np


def vector(x):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("請輸入至少一個分量的一維向量。")
    if not np.all(np.isfinite(a)):
        raise ValueError("向量分量請填有限實數。")
    return a


def order(p):
    p = float(p)
    if math.isnan(p) or p < 1:
        raise ValueError("這份實驗使用 p ≥ 1；最大分量請填 np.inf。")
    return p


def p_norm(x, p=2):
    """Scale by the largest absolute component before raising to a power."""
    x = vector(x)
    p = order(p)
    maximum = float(np.max(np.abs(x)))
    if maximum == 0 or math.isinf(p):
        return maximum
    return maximum * float(np.sum((np.abs(x) / maximum) ** p) ** (1.0 / p))


def profile(x, p):
    x = vector(x)
    p = order(p)
    maximum = float(np.max(np.abs(x)))
    if math.isinf(p):
        selected = (np.abs(x) == maximum).astype(float) if maximum else np.zeros_like(x)
        shares = selected / selected.sum() if selected.sum() else selected
        scaled = selected
    else:
        scaled = (np.abs(x) / maximum) ** p if maximum else np.zeros_like(x)
        shares = scaled / scaled.sum() if scaled.sum() else scaled
    return {
        "vector": x.tolist(), "p": "inf" if math.isinf(p) else p,
        "absolute_components": np.abs(x).tolist(),
        "maximum": maximum, "norm": p_norm(x, p),
        "scaled_power_terms": scaled.tolist(), "power_shares": shares.tolist(),
    }


def compare(u, v, ps=(1, 2, 3, 4)):
    u, v = vector(u), vector(v)
    if u.shape != v.shape:
        raise ValueError("兩個向量請填相同數量的分量。")
    difference = v - u
    rows = []
    for p in ps:
        p = order(p)
        rows.append({
            "p": "inf" if math.isinf(p) else p,
            "u_norm": p_norm(u, p), "v_norm": p_norm(v, p),
            "distance": p_norm(difference, p),
            "u_profile": profile(u, p), "difference_profile": profile(difference, p),
        })
    return {"u": u.tolist(), "v": v.tolist(), "difference": difference.tolist(), "rows": rows}


def unit_contour(p, samples=721, radius=1, center=(0, 0)):
    p = order(p)
    radius = float(radius)
    center = vector(center)
    if len(center) != 2 or radius <= 0 or int(samples) < 9:
        raise ValueError("中心使用二維向量，半徑為正數，取樣點至少 9 個。")
    theta = np.linspace(0, 2 * np.pi, int(samples))
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    lengths = np.array([p_norm(row, p) for row in directions])
    return center + radius * directions / lengths[:, None]


def power_shares(x, ps=(1, 2, 3, 4, 8, 16)):
    x = vector(x)
    ps = [order(p) for p in ps]
    return {"vector": x.tolist(), "ps": ["inf" if math.isinf(p) else p for p in ps],
            "shares": [profile(x, p)["power_shares"] for p in ps],
            "norms": [p_norm(x, p) for p in ps]}


def convergence(x, maximum_p=64, samples=129):
    x = vector(x)
    maximum_p = order(maximum_p)
    if not math.isfinite(maximum_p) or int(samples) < 2:
        raise ValueError("曲線的最大 p 請填有限數，取樣點至少 2 個。")
    ps = np.geomspace(1, maximum_p, int(samples))
    maximum = float(np.max(np.abs(x)))
    return {"vector": x.tolist(), "dimension": len(x), "maximum": maximum,
            "ps": ps.tolist(), "norms": [p_norm(x, p) for p in ps],
            "upper_bounds": (maximum * len(x) ** (1 / ps)).tolist()}


def nearest(query, candidates, ps=(1, 2, 3, 4, np.inf)):
    query = vector(query)
    candidates = np.asarray(candidates, dtype=float)
    if candidates.ndim != 2 or candidates.shape[1] != len(query):
        raise ValueError("每個候選點都要和查詢點有相同維度。")
    rows = []
    for p in ps:
        distances = [p_norm(c - query, p) for c in candidates]
        best = min(distances)
        winners = [i for i, d in enumerate(distances) if np.isclose(d, best, rtol=1e-12, atol=1e-12)]
        rows.append({"p": "inf" if math.isinf(float(p)) else float(p),
                     "distances": distances, "winners": winners})
    return {"query": query.tolist(), "candidates": candidates.tolist(), "rows": rows}


def scaling(x, factor=-2, p=3):
    x = vector(x)
    factor = float(factor)
    p = order(p)
    return {"vector": x.tolist(), "factor": factor, "p": "inf" if math.isinf(p) else p,
            "scaled_vector": (factor * x).tolist(), "original_norm": p_norm(x, p),
            "scaled_norm": p_norm(factor * x, p),
            "absolute_factor_times_norm": abs(factor) * p_norm(x, p)}


def build(out="experiments/output/p-norms-2021/main"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    controls = {"u": [2, -3, 0], "v": [1, 2, 3], "ps": [1, 2, 3, 4, "inf"]}
    original = compare(controls["u"], controls["v"], [1, 2, 3, 4, np.inf])
    changed = compare([-4, 1, 2], [0, 3, -2], [1, 2, 3, 4, 8, np.inf])
    shares = power_shares(controls["u"])
    limit = convergence(controls["u"])
    nearest_case = nearest([0, 0], [[3, 0], [2, 2]])
    scaled = scaling(controls["u"], -2, 3)
    arrays = {"shares": np.asarray(shares["shares"]), "share_ps": np.asarray(shares["ps"]),
              "limit_ps": np.asarray(limit["ps"]), "limit_norms": np.asarray(limit["norms"]),
              "limit_upper": np.asarray(limit["upper_bounds"])}
    contour_records = []
    for p in [1, 2, 3, 4, np.inf]:
        name = "inf" if math.isinf(p) else str(p)
        points = unit_contour(p)
        arrays["contour_" + name] = points
        contour_records.append({"p": name, "points": len(points),
                                "max_radius_error": max(abs(p_norm(row, p) - 1) for row in points)})
    examples = []
    for x in [[0, 0, 0], [3, -3, 0], [-1, 1]]:
        examples.append({"vector": x, "profiles": [profile(x, p) for p in [1, 2, 3, 4, 64, np.inf]]})
    report = {
        "source_video_id": "47KbIAtT_xw", "source_interval_seconds": [198, 336],
        "controls": controls, "original": original, "changed": changed,
        "shares": shares, "convergence": limit, "nearest": nearest_case,
        "scaling": scaled, "zero_tie_and_sign_examples": examples,
        "contours": contour_records,
        "small_integer_power_sums": {
            "u": [sum(abs(x) ** p for x in controls["u"]) for p in [1, 2, 3, 4]],
            "difference": [sum(abs(x) ** p for x in [-1, 5, 3]) for p in [1, 2, 3, 4]],
        },
    }
    np.savez_compressed(out / "arrays.npz", **arrays)
    (out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="experiments/output/p-norms-2021/main")
    args = parser.parse_args()
    result = build(args.out)
    print(json.dumps({"status": "executed", "original": result["original"],
                      "changed": result["changed"], "contours": result["contours"]},
                     ensure_ascii=False), flush=True)
