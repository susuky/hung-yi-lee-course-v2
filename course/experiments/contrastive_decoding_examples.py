"""Small numerical experiments for the contrastive-decoding lesson.
Run from the project root:
  .qa/torch-env/Scripts/python.exe experiments/contrastive_decoding_examples.py
All token distributions and the tiny attention model are constructed examples.
No pretrained language model is loaded.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/contrastive-decoding"
FIG = ROOT / "assets/illustrations/contrastive-decoding"
CHECKS = []


def check(name, condition, evidence=None):
    if not bool(condition):
        raise AssertionError((name, evidence))
    CHECKS.append({"name": name, "passed": True, "evidence": evidence})


def softmax(x, axis=-1):
    a = np.asarray(x, dtype=np.float64)
    e = np.exp(a - np.max(a, axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def entropy(p):
    p = np.asarray(p, dtype=np.float64)
    positive = p > 0
    return float(-np.sum(p[positive] * np.log(p[positive])))


def jsd(p, q):
    p, q = np.asarray(p), np.asarray(q)
    m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log(p / m)) +
                 0.5 * np.sum(q * np.log(q / m)))


def guided(p, q, strength, cutoff=0.0, original_cd=False):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if not (np.all(p > 0) and np.all(q > 0)):
        raise ValueError("This example uses strictly positive input probabilities.")
    if not (np.isclose(p.sum(), 1) and np.isclose(q.sum(), 1)):
        raise ValueError("Input probabilities must sum to one.")
    keep = p >= cutoff * p.max()
    score = np.log(p) - np.log(q) if original_cd else (
        (1 + strength) * np.log(p) - strength * np.log(q))
    adjusted = softmax(np.where(keep, score, -np.inf))
    return {"score": score.tolist(), "keep": keep.tolist(),
            "probability": adjusted.tolist(), "winner": int(adjusted.argmax())}


def full_attention(h, weights):
    """Two causal attention blocks, no training or normalization layers."""
    h = h.copy()
    caches = []
    length, dim = h.shape
    causal = np.arange(length)[None, :] <= np.arange(length)[:, None]
    for wq, wk, wv, wo in weights:
        q, k, v = h @ wq, h @ wk, h @ wv
        scores = (q @ k.T) / math.sqrt(dim)
        h = h + softmax(np.where(causal, scores, -np.inf), axis=1) @ v @ wo
        caches.append((k.copy(), v.copy()))
    return h, caches


def append_attention(h, caches, weights):
    """Append a chunk to immutable prefix caches, returning independent caches."""
    h = h.copy()
    next_caches = []
    chunk, dim = h.shape
    for (pk, pv), (wq, wk, wv, wo) in zip(caches, weights):
        prefix = len(pk)
        q, k, v = h @ wq, h @ wk, h @ wv
        all_k, all_v = np.concatenate([pk, k]), np.concatenate([pv, v])
        causal = np.arange(prefix + chunk)[None, :] <= (
            prefix + np.arange(chunk))[:, None]
        scores = q @ all_k.T / math.sqrt(dim)
        h = h + softmax(np.where(causal, scores, -np.inf), axis=1) @ all_v @ wo
        next_caches.append((all_k, all_v))
    return h, next_caches


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    results = {"setup": {"kind": "constructed numerical examples",
                        "log_base": "natural", "seed": 20261110}}
    tokens = ["yellow", "black", "brown", "satellite"]
    p = np.array([0.50, 0.30, 0.19, 0.01])
    q = np.array([0.80, 0.05, 0.149999, 0.000001])
    unmasked = guided(p, q, 1)
    masked = guided(p, q, 1, cutoff=0.1)
    original = guided(p, q, 1, cutoff=0.1, original_cd=True)
    cutoff_value = float(0.1 * p.max())
    switch = math.log(p[0] / p[1]) / math.log((p[1] / q[1]) / (p[0] / q[0]))
    weights = p * (p / q)
    arithmetic_probability_mix = 2 * p - q
    results["contrastive_scores"] = {
        "tokens": tokens, "normal": p.tolist(), "negative": q.tolist(),
        "strength": 1, "unmasked": unmasked, "masked": masked,
        "original_cd": original, "unnormalized_weights": weights.tolist(),
        "cutoff_ratio": 0.1, "cutoff_probability": cutoff_value,
        "yellow_black_switch_strength": switch,
        "linear_probability_subtraction": arithmetic_probability_mix.tolist()
    }
    check("strength_zero_recovers_normal", np.allclose(guided(p, q, 0)["probability"], p))
    check("same_branches_cancel_guidance", np.allclose(guided(p, p, 8)["probability"], p))
    check("unmasked_rare_token_wins", unmasked["winner"] == 3)
    check("mask_rejects_rare_token", masked["keep"] == [True, True, True, False])
    check("masked_black_wins", masked["winner"] == 1)
    check("normalized_weights_equal_softmax", np.allclose(weights / weights.sum(),
                                                         unmasked["probability"]))
    check("linear_probability_mix_sums_to_one",
          math.isclose(float(arithmetic_probability_mix.sum()), 1.0),
          arithmetic_probability_mix.tolist())
    # An independent illustration with negative entries under arithmetic mixing.
    p_bad, q_bad = np.array([0.1, 0.9]), np.array([0.8, 0.2])
    results["probability_subtraction_counterexample"] = {
        "normal": p_bad.tolist(), "negative": q_bad.tolist(),
        "two_normal_minus_negative": (2 * p_bad - q_bad).tolist()}
    check("counterexample_negative_probability", (2 * p_bad - q_bad)[0] < 0)
    at_switch = guided(p, q, switch, cutoff=0.1)["score"]
    check("switch_scores_are_equal", math.isclose(at_switch[0], at_switch[1], abs_tol=1e-12))
    # Adding constants to each branch's logits changes no normalized probabilities.
    z_normal, z_negative = np.log(p) + 17, np.log(q) - 9
    check("logit_constants_cancel", np.allclose(
        softmax(2 * z_normal - z_negative), unmasked["probability"]))
    check("omega_matches_one_plus_strength", np.allclose(
        softmax(2 * np.log(p) + (1 - 2) * np.log(q)), unmasked["probability"]))

    mature = np.array([0.60, 0.25, 0.15])
    candidates = [np.array([0.20, 0.60, 0.20]),
                  np.array([0.50, 0.30, 0.20]),
                  np.array([0.55, 0.27, 0.18])]
    distances = [jsd(mature, v) for v in candidates]
    selected = int(np.argmax(distances))
    dola = guided(mature, candidates[selected], 1, cutoff=0.1, original_cd=True)
    results["dola"] = {"mature": mature.tolist(),
                       "candidate_layers": [8, 16, 24],
                       "candidate_distributions": [v.tolist() for v in candidates],
                       "jsd_nats": distances, "selected_layer": [8, 16, 24][selected],
                       "adjusted": dola}
    check("jsd_selects_layer_eight", selected == 0)
    check("dola_normalized_ratio", np.allclose(dola["probability"], [0.72, 0.10, 0.18]))
    check("jsd_symmetric", all(math.isclose(jsd(mature, v), jsd(v, mature), abs_tol=1e-14)
                               for v in candidates))
    check("jsd_zero_identical", math.isclose(jsd(mature, mature), 0, abs_tol=1e-14))

    # These four raw logits are printed in Figure 2 of the VCD paper.
    normal_logits = np.array([16.72, 14.45, 11.27, 12.30])
    distorted_logits = np.array([12.57, 11.84, 14.74, 13.57])
    corrected_logits = 2 * normal_logits - distorted_logits
    results["vcd_figure2"] = {
        "tokens": ["Black", "Dark", "Yellow", "Green"],
        "normal_logits": normal_logits.tolist(), "distorted_logits": distorted_logits.tolist(),
        "strength_one_scores": corrected_logits.tolist(),
        "note": "Four displayed raw logits; no claim that these exhaust the vocabulary."}
    check("vcd_displayed_logits", np.allclose(corrected_logits, [20.87, 17.06, 7.80, 11.03]))
    distributions = [[0.97, 0.01, 0.01, 0.01], [0.26, 0.25, 0.25, 0.24],
                     [0.70, 0.10, 0.10, 0.10]]
    entropies = [entropy(v) for v in distributions]
    trigger = [h > 1.0 for h in entropies]
    results["entropy_trigger"] = {"distributions": distributions, "nats": entropies,
                                  "threshold": 1.0, "trigger": trigger,
                                  "four_token_maximum": math.log(4)}
    check("entropy_nonnegative", all(0 <= h <= math.log(4) + 1e-12 for h in entropies))
    check("only_high_entropy_position_triggers", trigger == [False, True, False])

    prefix_len, generated, negative_len = 64, 32, 3
    positions = [5, 11, 23]  # 1-based positions in the output.
    cache_counts = {
        "prompt_tokens": prefix_len, "output_tokens": generated,
        "trigger_output_positions": positions, "negative_prompt_tokens": negative_len,
        "main_forward_token_positions": prefix_len + generated - 1,
        "dual_branch_extra_positions": prefix_len + generated - 1,
        "recompute_negative_prefix_each_trigger": sum(prefix_len + t - 1 for t in positions),
        "mti_extra_positions": negative_len * len(positions),
        "note": "Counts processed token positions, not measured latency or FLOPs."}
    results["cache_work_count"] = cache_counts
    check("cache_work_counts", [cache_counts[k] for k in
          ["main_forward_token_positions", "dual_branch_extra_positions",
           "recompute_negative_prefix_each_trigger", "mti_extra_positions"]] == [95, 95, 228, 9])

    rng = np.random.default_rng(20261110)
    dim = 4
    block_weights = [[rng.normal(0, 0.3, (dim, dim)) for _ in range(4)] for _ in range(2)]
    prefix = rng.normal(size=(6, dim))
    negative_suffix = rng.normal(size=(2, dim))
    chosen_token = rng.normal(size=(1, dim))
    _, cache = full_attention(prefix, block_weights)
    saved = [(k.copy(), v.copy()) for k, v in cache]
    cached_branch, branch_cache = append_attention(negative_suffix, cache, block_weights)
    full_branch, _ = full_attention(np.concatenate([prefix, negative_suffix]), block_weights)
    cached_real, _ = append_attention(chosen_token, cache, block_weights)
    full_real, _ = full_attention(np.concatenate([prefix, chosen_token]), block_weights)
    wrong_branch, _ = append_attention(chosen_token, branch_cache, block_weights)
    changed_prefix = prefix.copy()
    changed_prefix[1] += np.array([1.0, -0.5, 0.25, 0.4])
    changed_full, _ = full_attention(np.concatenate([changed_prefix, chosen_token]), block_weights)
    errors = {
        "negative_suffix_cached_vs_full": float(np.max(np.abs(cached_branch - full_branch[-2:]))),
        "real_token_after_discarding_branch_vs_full": float(np.max(np.abs(cached_real - full_real[-1:]))),
        "real_token_if_negative_prompt_is_retained": float(np.max(np.abs(wrong_branch - full_real[-1:]))),
        "stale_prefix_cache_after_changing_early_token": float(np.max(np.abs(cached_real - changed_full[-1:])))}
    results["tiny_causal_cache"] = {"layers": 2, "dimension": dim, "prefix_length": 6,
                                   "temporary_branch_length": 2, "errors": errors,
                                   "base_cache_lengths_after_branch": [len(k) for k, _ in cache]}
    check("branch_cache_matches_full", errors["negative_suffix_cached_vs_full"] < 1e-12)
    check("real_token_cache_matches_full", errors["real_token_after_discarding_branch_vs_full"] < 1e-12)
    check("base_cache_immutable", all(np.array_equal(k, sk) and np.array_equal(v, sv)
                                    for (k, v), (sk, sv) in zip(cache, saved)))
    check("retaining_negative_prompt_changes_context",
          errors["real_token_if_negative_prompt_is_retained"] > 1e-6)
    check("early_prompt_change_invalidates_cache",
          errors["stale_prefix_cache_after_changing_early_token"] > 1e-6)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = np.linspace(0, 2, 201)
    curves = np.array([guided(p, q, x, cutoff=0.1)["probability"] for x in xs])
    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    for i, color in enumerate(["#bc791a", "#233349", "#8f6749"]):
        ax.plot(xs, curves[:, i], label=tokens[i], color=color, linewidth=2.3)
    ax.axvline(switch, color="#68788b", linestyle="--",
               label=f"yellow = black at strength {switch:.3f}")
    ax.set(xlabel="Guidance strength", ylabel="Probability after mask and normalization",
           ylim=(0, 1), xlim=(0, 2), title="The chosen token changes before strength reaches 1")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    ax.grid(alpha=0.18)
    figure_path = FIG / "guidance-strength.webp"
    fig.savefig(figure_path, dpi=160, format="webp")
    plt.close(fig)
    results["figures"] = [figure_path.relative_to(ROOT).as_posix()]
    results["checks"] = CHECKS
    results["passed"] = len(CHECKS)
    results["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2,
                                                allow_nan=False), encoding="utf-8")
    print(json.dumps({"passed": len(CHECKS), "output": str(OUT / "results.json"),
                      "switch": switch, "masked": masked["probability"],
                      "cache_errors": errors}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
