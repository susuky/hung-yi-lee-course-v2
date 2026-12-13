"""Recompute the small examples in fast-inference-workshop without a model download."""
from __future__ import annotations
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def acceptance_and_residual(p, q):
    if len(p) != len(q) or not math.isclose(sum(p), 1.0) or not math.isclose(sum(q), 1.0):
        raise ValueError('p and q must be probability distributions on the same vocabulary')
    accepted = [min(pi, qi) for pi, qi in zip(p, q)]
    residual_mass = [max(pi - qi, 0.0) for pi, qi in zip(p, q)]
    rejected = 1.0 - sum(accepted)
    residual = [v / rejected for v in residual_mass] if rejected > 1e-12 else [0.0] * len(p)
    output = [a + rejected * r for a, r in zip(accepted, residual)]
    return {'accepted_mass': accepted, 'acceptance': sum(accepted), 'reject_probability': rejected,
            'residual_distribution': residual, 'output_distribution': output}

def draw(distribution, rng):
    return rng.choices(range(len(distribution)), weights=distribution, k=1)[0]

def speculative_sample(p, q, rng):
    candidate = draw(q, rng)
    if rng.random() < min(1.0, p[candidate] / q[candidate]):
        return candidate
    residual = [max(pi - qi, 0.0) for pi, qi in zip(p, q)]
    return draw(residual, rng)

def greedy_verify(candidate, target_logits):
    best = max(range(len(target_logits)), key=target_logits.__getitem__)
    return {'accepted': candidate == best, 'next_token': best}

def idealized_speedup(alpha, gamma, draft_cost_ratio):
    generated = sum(alpha ** i for i in range(gamma + 1))
    return {'alpha': alpha, 'gamma': gamma, 'draft_cost_ratio': draft_cost_ratio,
            'expected_tokens': generated, 'relative_round_time': 1 + gamma * draft_cost_ratio,
            'speedup': generated / (1 + gamma * draft_cost_ratio)}

def notebook_io_counts(n, d, m_elements=64000):
    bc = max(1, m_elements // (4 * d))
    br = max(1, min(bc, d))
    tc = math.ceil(n / bc)
    standard = {'read': 3 * n * d + 2 * n * n, 'write': 2 * n * n + n * d}
    flash = {'read': 2 * n * d + tc * (2 * n * d + 2 * n),
             'write': (tc + 1) * (n * d + 2 * n)}
    standard['total'] = standard['read'] + standard['write']
    flash['total'] = flash['read'] + flash['write']
    standard['flops'] = n * n * (2 * d - 1) + 5 * n * n + n * d * (2 * n - 1)
    flash_flops = 0
    for j in range(0, n, bc):
        cols = min(bc, n - j)
        for i in range(0, n, br):
            rows = min(br, n - i)
            flash_flops += rows * cols * (2 * d - 1)
            flash_flops += rows * max(cols - 1, 0)
            flash_flops += 2 * rows * cols
            flash_flops += rows * max(cols - 1, 0)
            flash_flops += rows + 4 * rows + 3 * rows
            flash_flops += rows * d * (2 * cols - 1)
            flash_flops += rows + 4 * rows * d
    flash['flops'] = flash_flops
    for values in (standard, flash):
        values['float32_bytes'] = values['total'] * 4
        values['classroom_time_ms'] = 1000 * (values['flops'] / 8.1e12 + values['float32_bytes'] / 320e9)
    return {'n': n, 'd': d, 'm_elements': m_elements, 'bc': bc, 'br': br, 'column_blocks': tc,
            'standard': standard, 'flash': flash,
            'classroom_speedup': standard['classroom_time_ms'] / flash['classroom_time_ms']}

def common_prefix(a, b):
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count

def prefix_examples():
    base = list(range(80)) + [100, 101]
    cases = {'same': base, 'space_before_document': [999] + base, 'space_after_document': list(range(80)) + [999, 100, 101]}
    return {name: {'shared_token_prefix': common_prefix(base, tokens),
                   'full_16_token_blocks': common_prefix(base, tokens) // 16}
            for name, tokens in cases.items()}

def main():
    p = [0.5, 0.3, 0.2]
    q = [0.2, 0.5, 0.3]
    exact = acceptance_and_residual(p, q)
    assert max(abs(a - b) for a, b in zip(exact['output_distribution'], p)) < 1e-12
    rng = random.Random(20261110)
    counts = [0] * 3
    trials = 100000
    for _ in range(trials):
        counts[speculative_sample(p, q, rng)] += 1
    empirical = [x / trials for x in counts]
    assert max(abs(a - b) for a, b in zip(empirical, p)) < 0.01
    counterexample = {'target': [0.4, 0.6], 'draft': [0.9, 0.1], 'draft_argmax': 0,
                      'target_argmax': 1, 'notebook_accept_probability_for_wrong_greedy_token': 0.4 / 0.9,
                      'correct_greedy_result': greedy_verify(0, [0.4, 0.6])}
    assert counterexample['correct_greedy_result']['next_token'] == 1
    stats = [notebook_io_counts(n, 64) for n in [512, 1024, 2048, 4096, 8192]]
    assert stats[1]['flash']['read'] == 796672
    assert stats[1]['flash']['total'] == 1202176
    result = {
        'description': 'Exact probability checks and arithmetic models; no GPU timing run.',
        'sampling': {'p': p, 'q': q, **exact, 'trials': trials, 'empirical': empirical},
        'greedy_counterexample': counterexample,
        'acceptance_denominators': {'gamma': 4, 'accepted_by_round': [4, 1, 0], 'accepted': 5,
                                    'drafted': 12, 'verified': 7, 'accepted_per_drafted': 5 / 12,
                                    'accepted_per_verified': 5 / 7},
        'speed_model': [idealized_speedup(a, g, 0.1) for a in [0.5, 0.8, 0.95] for g in [1, 2, 4, 8, 16]],
        'notebook_io': stats,
        'byte_budget_example': notebook_io_counts(1024, 64, 64000 // 4),
        'prefix_model': prefix_examples()
    }
    out = ROOT / 'experiments/output/fast-inference-workshop'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
