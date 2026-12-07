"""Small, explicit calculations for the three illustrated lessons."""
from copy import deepcopy
from decimal import Decimal
from math import ceil, exp, floor, log, log2, sqrt


def softmax(values):
    high = max(values)
    es = [exp(v - high) for v in values]
    return [v / sum(es) for v in es]


def bitrate(x):
    fps = x['sample_rate'] / x['stride']
    bits = ceil(log2(x['vocabulary']))
    bps = fps * x['codebooks'] * bits
    pcm = x['sample_rate'] * x['pcm_bits'] * x['channels']
    return {'frames_per_second': fps, 'bits_per_index': bits,
            'bits_per_frame': bits * x['codebooks'], 'codec_bits_per_second': bps,
            'pcm_bits_per_second': pcm, 'nominal_ratio': pcm / bps,
            'duration_seconds': x['duration'], 'codec_payload_bits': bps * x['duration']}


def reorder(x):
    tokens = x['tokens']
    spans = x['spans']  # 1-based inclusive bounds
    prefix = []
    targets = []
    cursor = 1
    for i, (start, end) in enumerate(spans, 1):
        prefix.extend(tokens[cursor - 1:start - 1])
        prefix.append('M' + str(i))
        targets.append(['M' + str(i), *tokens[start - 1:end], 'EOS'])
        cursor = end + 1
    prefix.extend(tokens[cursor - 1:])
    prefix.append('EOU')
    full = prefix + [v for target in targets for v in target]
    restored = []
    lookup = {target[0]: target[1:-1] for target in targets}
    for token in prefix[:-1]:
        restored.extend(lookup[token] if isinstance(token, str) and token in lookup else [token])
    return {'prefix': prefix, 'targets': targets, 'reordered': full,
            'restored': restored, 'masked_frames': sum(e - s + 1 for s, e in spans),
            'prefix_length': len(prefix), 'total_length': len(full)}


def delay(x):
    grid = x['codebook_rows']
    k, length = len(grid), len(grid[0])
    out = []
    for book, row in enumerate(grid):
        out.append(['EMPTY'] * book + row + ['EMPTY'] * (k - book - 1))
    inverse = [row[book:book + length] for book, row in enumerate(out)]
    columns = [[row[d] for row in out] for d in range(length + k - 1)]
    return {'delayed_rows': out, 'columns': columns, 'restored_rows': inverse,
            'steps_without_initial_empty': length + k - 1,
            'steps_with_initial_empty': length + k,
            'valid_tokens': length * k, 'padding_tokens': k * (k - 1)}


def weighted_loss(x):
    rows, book_losses, gradients = [], [], []
    for k, (book, targets, valid, weight) in enumerate(zip(x['logits'], x['targets'], x['valid'], x['weights'])):
        subtotal = 0.0
        book_grads = []
        for t, (logits, target, included) in enumerate(zip(book, targets, valid)):
            p = softmax(logits)
            ce = -log(p[target]) if included else 0.0
            g = [weight * (p[j] - (j == target)) if included else 0.0 for j in range(len(p))]
            subtotal += ce
            rows.append({'book': k + 1, 'position': t + 1, 'target': target,
                         'included': bool(included), 'probabilities': p,
                         'cross_entropy': ce, 'weighted_loss': weight * ce,
                         'gradient_logits': g})
            book_grads.append(g)
        book_losses.append(subtotal)
        gradients.append(book_grads)
    total = sum(w * value for w, value in zip(x['weights'], book_losses))
    updated = [[[z - x['learning_rate'] * g for z, g in zip(logits, grad)]
                for logits, grad in zip(book, gb)] for book, gb in zip(x['logits'], gradients)]
    after = sum(w * -log(softmax(z)[target]) for w, book, targets, flags in
                zip(x['weights'], updated, x['targets'], x['valid'])
                for z, target, flag in zip(book, targets, flags) if flag)
    return {'positions': rows, 'book_losses': book_losses, 'weighted_total': total,
            'gradient_logits': gradients, 'updated_logits': updated,
            'loss_after_one_update': after}


def margins(x):
    fps = Decimal(str(x['frames_per_second']))
    rows = []
    for i, (eps, duration) in enumerate(zip(x['margins'], x['candidate_durations']), 1):
        a = max(Decimal('0'), Decimal(str(x['start'])) - Decimal(str(eps)))
        b = min(Decimal(str(x['recording_duration'])), Decimal(str(x['end'])) + Decimal(str(eps)))
        rows.append({'candidate': i, 'margin_seconds': eps, 'start_seconds': float(a),
                     'end_seconds': float(b), 'first_frame': floor(a * fps),
                     'stop_frame_exclusive': ceil(b * fps), 'generated_seconds': duration})
    # The toy has distinct durations, so the tie rule does not affect selection.
    removed = sorted(rows, key=lambda r: r['generated_seconds'], reverse=True)[:x['remove_longest']]
    removed_ids = [r['candidate'] for r in removed]
    remaining = [r['candidate'] for r in rows if r['candidate'] not in removed_ids]
    return {'candidates': rows, 'removed_longest': removed_ids,
            'remaining_candidates': remaining, 'selection_probability_each': 1 / len(remaining),
            'interval_convention': 'zero-based half-open codec frame range; floor start and ceil end for this worked example'}


def edit_counts(x):
    single = [sum(group) for group in x['one_span_groups']]
    single_by_type = [sum(group[j] for group in x['one_span_groups']) for j in range(3)]
    double_edits = sum(x['two_span_type_counts'])
    total_by_type = [a + b for a, b in zip(single_by_type, x['two_span_type_counts'])]
    return {'one_span_group_cases': single, 'one_span_type_counts': single_by_type,
            'one_span_cases': sum(single), 'two_span_edits': double_edits,
            'two_span_cases': double_edits / 2, 'total_cases': sum(single) + double_edits / 2,
            'total_edits': sum(single) + double_edits, 'total_type_counts': total_by_type}


def preferences(x):
    win, tie, lose = map(lambda k: Decimal(str(x[k])), ('win', 'tie', 'lose'))
    return {'displayed_sum': float(win + tie + lose), 'win_plus_tie': float(win + tie),
            'wins_among_decisive': float(win / (win + lose)),
            'decisive_denominator': float(win + lose),
            'tie_fraction_after_normalizing_displayed': float(tie / (win + tie + lose))}


def nearest_units(x):
    distances, ids, vectors = [], [], []
    for point in x['features']:
        ds = [sum((a - b) ** 2 for a, b in zip(point, center)) for center in x['centers']]
        chosen = min(range(len(ds)), key=lambda j: ds[j])
        distances.append(ds)
        ids.append(chosen + 1)
        vectors.append(x['centers'][chosen])
    collapsed, durations = [], []
    for unit in ids:
        if collapsed and collapsed[-1] == unit:
            durations[-1] += 1
        else:
            collapsed.append(unit)
            durations.append(1)
    expanded = [unit for unit, length in zip(collapsed, durations) for _ in range(length)]
    return {'squared_distances': distances, 'frame_unit_ids': ids,
            'selected_centers': vectors, 'collapsed_units': collapsed,
            'run_lengths': durations, 'expanded_units': expanded}


def score_differences(x):
    rows = []
    for comparison in x['comparisons']:
        a = Decimal(str(comparison['from']))
        b = Decimal(str(comparison['to']))
        rows.append({'label': comparison['label'], 'from': float(a), 'to': float(b),
                     'bleu_point_difference': float(b - a),
                     'relative_change': float((b - a) / a)})
    return {'comparisons': rows}


def bleu_example(x):
    """One-tokenized-sentence, unsmoothed BLEU for an explicitly artificial example."""
    from collections import Counter
    candidate, reference = x['candidate'], x['reference']
    c, r = len(candidate), len(reference)
    details = []
    precisions = []
    for n in range(1, x['max_order'] + 1):
        cc = Counter(tuple(candidate[i:i + n]) for i in range(c - n + 1))
        rc = Counter(tuple(reference[i:i + n]) for i in range(r - n + 1))
        total = sum(cc.values())
        clipped = sum(min(count, rc[gram]) for gram, count in cc.items())
        p = clipped / total
        precisions.append(p)
        details.append({'order': n, 'candidate_ngrams': [{'tokens': list(g), 'count': count,
                         'reference_count': rc[g], 'clipped': min(count, rc[g])} for g, count in cc.items()],
                        'matches': clipped, 'total': total, 'precision': p})
    bp = min(1.0, exp(1 - r / c))
    geo = exp(sum(log(p) for p in precisions) / x['max_order']) if all(precisions) else 0.0
    return {'candidate_length': c, 'reference_length': r, 'ngrams': details,
            'brevity_penalty': bp, 'geometric_mean': geo, 'bleu_0_to_100': 100 * bp * geo}


def layer_mixture(x):
    h = x['layers']
    weights = softmax(x['mixture_logits'])
    mixed = [sum(weights[l] * h[l][j] for l in range(len(h))) for j in range(len(h[0]))]
    prediction = sum(a * b for a, b in zip(x['head'], mixed)) + x['bias']
    residual = prediction - x['target']
    grad_head = [residual * a for a in mixed]
    grad_weights = [residual * sum(a * b for a, b in zip(x['head'], layer)) for layer in h]
    average = sum(a * b for a, b in zip(weights, grad_weights))
    grad_logits = [w * (g - average) for w, g in zip(weights, grad_weights)]
    updated = deepcopy(x)
    updated['mixture_logits'] = [a - x['learning_rate'] * g for a, g in zip(x['mixture_logits'], grad_logits)]
    updated['head'] = [a - x['learning_rate'] * g for a, g in zip(x['head'], grad_head)]
    updated['bias'] -= x['learning_rate'] * residual
    new_weights = softmax(updated['mixture_logits'])
    new_mixed = [sum(new_weights[l] * h[l][j] for l in range(len(h))) for j in range(len(h[0]))]
    new_prediction = sum(a * b for a, b in zip(updated['head'], new_mixed)) + updated['bias']
    return {'weights': weights, 'mixed_vector': mixed, 'prediction': prediction,
            'residual': residual, 'half_squared_loss': .5 * residual ** 2,
            'gradient_weights': grad_weights, 'gradient_mixture_logits': grad_logits,
            'gradient_head': grad_head, 'gradient_bias': residual,
            'updated': updated, 'new_weights': new_weights, 'new_mixed_vector': new_mixed,
            'new_prediction': new_prediction, 'new_loss': .5 * (new_prediction - x['target']) ** 2,
            'frozen_layers': deepcopy(h)}


def eer(x):
    genuine, impostor = x['genuine_scores'], x['impostor_scores']
    rows = []
    for threshold in x['thresholds']:
        false_accepts = sum(s >= threshold for s in impostor)
        false_rejects = sum(s < threshold for s in genuine)
        rows.append({'threshold': threshold, 'false_accepts': false_accepts,
                     'false_rejects': false_rejects, 'far': false_accepts / len(impostor),
                     'frr': false_rejects / len(genuine)})
    equal = [row for row in rows if row['far'] == row['frr']]
    return {'rows': rows, 'equal_points': equal, 'eer': equal[0]['far'] if equal else None,
            'accept_rule': 'score >= threshold'}


def dtw(x):
    a, b = x['query'], x['document']
    m, n = len(a), len(b)
    local = [[abs(v - w) for w in b] for v in a]
    acc = [[float('inf')] * (n + 1) for _ in range(m + 1)]
    acc[0][0] = 0.0
    parents = {}
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            # Ties choose diagonal, then up, then left.
            opts = [(acc[i - 1][j - 1], i - 1, j - 1),
                    (acc[i - 1][j], i - 1, j), (acc[i][j - 1], i, j - 1)]
            best = min(enumerate(opts), key=lambda pair: (pair[1][0], pair[0]))[1]
            acc[i][j] = local[i - 1][j - 1] + best[0]
            parents[i, j] = (best[1], best[2])
    i, j = m, n
    path = []
    while (i, j) != (0, 0):
        path.append([i, j])
        i, j = parents[i, j]
    path.reverse()
    return {'local_costs': local, 'accumulated_costs': [r[1:] for r in acc[1:]],
            'optimal_path_1based': path, 'total_cost': acc[m][n],
            'path_mean_cost': acc[m][n] / len(path),
            'path_local_costs': [local[i - 1][j - 1] for i, j in path],
            'boundary': 'full-sequence DTW, fixed first and last positions'}


def ranking(x):
    baseline = list(map(Decimal, x['baseline']))
    rows = []
    for name, values in x['models']:
        numeric = list(map(Decimal, values))
        wins = [v < b if direction == 'down' else v > b
                for v, b, direction in zip(numeric, baseline, x['directions'])]
        equal = [v == b for v, b in zip(numeric, baseline)]
        rows.append({'model': name, 'strict_wins': wins, 'ties': equal,
                     'win_count': sum(wins), 'all_ten': all(wins)})
    return {'comparisons': rows, 'all_rounders': [r['model'] for r in rows if r['all_ten']]}


FUNCTIONS = {'V01': bitrate, 'V02': reorder, 'V03': delay, 'V04': weighted_loss,
             'V05': margins, 'V06': edit_counts, 'V07': preferences,
             'H01': nearest_units, 'H02': score_differences, 'H03': bleu_example,
             'S01': layer_mixture, 'S02': eer, 'S03': dtw, 'S04': ranking}


def solve(inputs):
    return {group: {'title': spec['title'], 'input': spec['input'],
                    'result': FUNCTIONS[group](spec['input'])} for group, spec in inputs.items()}
