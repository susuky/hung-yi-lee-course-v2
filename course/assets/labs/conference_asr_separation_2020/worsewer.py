"""Small, explicit calculations for Chuang et al. (ACL 2020).

All vectors below use row-major storage. In W03 only, e = A @ s + b
is written with column vectors, matching the accompanying equations.
Each function returns the intermediate values used in the lesson.
"""
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def softmax(z):
    z = np.asarray(z, dtype=float)
    shifted = z - np.max(z)
    weights = np.exp(shifted)
    return weights / np.sum(weights)


def edit_distance(reference, hypothesis):
    """Unit edit costs; ties prefer diagonal, deletion, insertion."""
    n, m = len(reference), len(hypothesis)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                          d[i - 1][j] + 1, d[i][j - 1] + 1)
    alignment = []
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            same = reference[i - 1] == hypothesis[j - 1]
            alignment.append({'reference': reference[i - 1], 'hypothesis': hypothesis[j - 1],
                              'operation': 'match' if same else 'substitution'})
            i -= 1
            j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            alignment.append({'reference': reference[i - 1], 'hypothesis': '', 'operation': 'deletion'})
            i -= 1
        else:
            alignment.append({'reference': '', 'hypothesis': hypothesis[j - 1], 'operation': 'insertion'})
            j -= 1
    alignment.reverse()
    counts = Counter(row['operation'] for row in alignment)
    return {'reference': reference, 'hypothesis': hypothesis, 'dp': d,
            'alignment': alignment, 'substitutions': counts['substitution'],
            'deletions': counts['deletion'], 'insertions': counts['insertion'],
            'reference_length': n, 'edit_cost': d[n][m], 'wer': d[n][m] / n}


def w01(config):
    return {'cases': [edit_distance(config['reference'], hyp) for hyp in config['hypotheses']]}


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(references, hypotheses, max_order):
    """One or more reference token lists for each hypothesis; no smoothing."""
    counts = [0] * max_order
    totals = [0] * max_order
    details = []
    c = r = 0
    for sentence_index, (refs, hyp) in enumerate(zip(references, hypotheses)):
        c += len(hyp)
        best_length = min((len(ref) for ref in refs), key=lambda length: (abs(length - len(hyp)), length))
        r += best_length
        row = {'sentence': sentence_index, 'hypothesis': hyp, 'references': refs,
               'hypothesis_length': len(hyp), 'effective_reference_length': best_length, 'orders': []}
        for order in range(1, max_order + 1):
            candidate = ngrams(hyp, order)
            maximum = Counter()
            for ref in refs:
                maximum |= ngrams(ref, order)
            matches = sum(min(v, maximum[g]) for g, v in candidate.items())
            total = sum(candidate.values())
            counts[order - 1] += matches
            totals[order - 1] += total
            row['orders'].append({'order': order, 'matches': matches, 'total': total,
                                  'ngrams': [{'ngram': list(g), 'candidate_count': v,
                                              'max_reference_count': maximum[g],
                                              'clipped_count': min(v, maximum[g])}
                                             for g, v in candidate.items()]})
        details.append(row)
    precisions = [a / b if b else 0.0 for a, b in zip(counts, totals)]
    bp = math.exp(min(0.0, 1.0 - r / c)) if c else 0.0
    geometric = math.exp(sum(math.log(p) for p in precisions) / max_order) if all(precisions) else 0.0
    return {'sentences': details, 'matches': counts, 'totals': totals, 'precisions': precisions,
            'candidate_length': c, 'reference_length': r, 'brevity_penalty': bp,
            'geometric_mean': geometric, 'bleu_fraction': bp * geometric, 'bleu_100': 100 * bp * geometric}


def w02(config):
    return {'systems': [{'name': row['name'], **corpus_bleu(config['references'], row['hypotheses'],
                                                         config['max_order'])}
                        for row in config['systems']]}


def cosine_terms(e, embeddings):
    e = np.asarray(e, dtype=float)
    embeddings = np.asarray(embeddings, dtype=float)
    norm_e = np.linalg.norm(e)
    norm_embeddings = np.linalg.norm(embeddings, axis=1)
    cosine = (embeddings @ e) / (norm_e * norm_embeddings)
    jacobian = embeddings / (norm_e * norm_embeddings[:, None]) - cosine[:, None] * e / norm_e ** 2
    return cosine, jacobian


def w03(config):
    s = np.asarray(config['hidden'], dtype=float)
    A = np.asarray(config['projection'], dtype=float)
    b = np.asarray(config['bias'], dtype=float)
    E = np.asarray(config['embeddings'], dtype=float)
    y, tau, eta = config['target'], config['temperature'], config['learning_rate']
    e = A @ s + b
    cosine, J = cosine_terms(e, E)
    logits = cosine / tau
    probabilities = softmax(logits)
    onehot = np.eye(len(E))[y]
    cd_grad_e = -J[y]
    cs_grad_cosine = (probabilities - onehot) / tau
    cs_grad_e = cs_grad_cosine @ J
    answer = {'hidden': s, 'projection': A, 'bias': b, 'projected': e,
              'projected_norm': np.linalg.norm(e), 'embedding_norms': np.linalg.norm(E, axis=1),
              'cosine': cosine, 'cosine_jacobian': J, 'logits': logits, 'probabilities': probabilities,
              'cs_gradient_cosine': cs_grad_cosine, 'methods': {}}
    for method, grad_e, loss in [('CD', cd_grad_e, 1 - cosine[y]),
                                ('CS', cs_grad_e, -math.log(probabilities[y]))]:
        grad_A = np.outer(grad_e, s)
        grad_s = A.T @ grad_e
        updated_A = A - eta * grad_A
        updated_b = b - eta * grad_e
        # The feature s is fixed for this one-parameter-head update.
        updated_e = updated_A @ s + updated_b
        updated_cosine, _ = cosine_terms(updated_e, E)
        updated_probabilities = softmax(updated_cosine / tau)
        updated_loss = (1 - updated_cosine[y]) if method == 'CD' else -math.log(updated_probabilities[y])
        answer['methods'][method] = {'loss': loss, 'gradient_e': grad_e, 'gradient_projection': grad_A,
                                      'gradient_bias': grad_e, 'gradient_hidden': grad_s,
                                      'updated_projection': updated_A, 'updated_bias': updated_b,
                                      'updated_projected': updated_e, 'updated_cosine': updated_cosine,
                                      'updated_probabilities': updated_probabilities, 'updated_loss': updated_loss}
    return plain(answer)


def w04(config):
    e = np.asarray(config['projected'], dtype=float)
    E = np.asarray(config['embeddings'], dtype=float)
    cosine, _ = cosine_terms(e, E)
    rows = []
    for tau in config['temperatures']:
        p = softmax(cosine / tau)
        bounds = [{'vocabulary': v, 'upper_probability': 1.0 / (1.0 + (v - 1) * math.exp(-2.0 / tau))}
                  for v in config['vocabulary_sizes']]
        rows.append({'temperature': tau, 'logits': cosine / tau, 'probabilities': p,
                     'target_loss': -math.log(p[config['target']]),
                     'argmax': int(np.argmax(p)), 'ideal_cosine_bounds': bounds})
    rescaled = []
    for scale in config['positive_scales']:
        values, _ = cosine_terms(scale * e, E)
        rescaled.append({'scale': scale, 'projected': scale * e, 'cosine': values,
                         'probabilities': softmax(values / config['temperatures'][0])})
    return plain({'cosine': cosine, 'temperature_rows': rows, 'scale_rows': rescaled})


def attention(memory, query):
    logits = memory @ query
    weights = softmax(logits)
    return logits, weights, weights @ memory


def attention_backward(memory, query, weights, context, grad_context):
    grad_logits = weights * ((memory - context) @ grad_context)
    grad_memory = np.outer(weights, grad_context) + np.outer(grad_logits, query)
    grad_query = memory.T @ grad_logits
    return grad_logits, grad_memory, grad_query


def triangle_forward(config):
    H = np.asarray(config['speech_states'], dtype=float)
    S = np.asarray(config['source_states'], dtype=float)
    q = np.asarray(config['query'], dtype=float)
    W = np.asarray(config['target_weight'], dtype=float)
    b = np.asarray(config['target_bias'], dtype=float)
    E = np.asarray(config['embeddings'], dtype=float)
    zH, aH, cH = attention(H, q)
    zS, aS, cS = attention(S, q)
    merged = np.concatenate([cH, cS])
    logits = W @ merged + b
    p = softmax(logits)
    sources = []
    source_gradients = []
    for s, y in zip(S, config['source_targets']):
        cos, J = cosine_terms(s, E)
        source_p = softmax(cos / config['temperature'])
        grad_cos = (source_p - np.eye(len(E))[y]) / config['temperature']
        grad_s = grad_cos @ J
        sources.append({'state': s, 'target': y, 'cosine': cos, 'logits': cos / config['temperature'],
                        'probabilities': source_p, 'loss': -math.log(source_p[y]),
                        'gradient_cosine': grad_cos, 'gradient_state_unweighted': grad_s})
        source_gradients.append(grad_s)
    source_sum = sum(s['loss'] for s in sources)
    source_mean = source_sum / len(S)
    target_loss = -math.log(p[config['target']])
    alpha, beta = config['alpha'], config['beta']
    g_z = beta * (p - np.eye(len(p))[config['target']])
    g_W = np.outer(g_z, merged)
    g_merged = W.T @ g_z
    g_zH, g_H, g_qH = attention_backward(H, q, aH, cH, g_merged[:H.shape[1]])
    g_zS, g_S_tgt, g_qS = attention_backward(S, q, aS, cS, g_merged[H.shape[1]:])
    g_S_src = alpha / len(S) * np.asarray(source_gradients)
    gradients = {'speech_states': g_H, 'source_states_target': g_S_tgt,
                 'source_states_source': g_S_src, 'source_states': g_S_tgt + g_S_src,
                 'query_speech': g_qH, 'query_source': g_qS, 'query': g_qH + g_qS,
                 'target_weight': g_W, 'target_bias': g_z, 'target_logits': g_z,
                 'concatenated_context': g_merged, 'speech_attention_logits': g_zH,
                 'source_attention_logits': g_zS}
    return {'speech_logits': zH, 'speech_attention': aH, 'speech_context': cH,
            'source_logits': zS, 'source_attention': aS, 'source_context': cS,
            'concatenated_context': merged, 'target_logits': logits, 'target_probabilities': p,
            'source_steps': sources, 'source_loss_sum': source_sum, 'source_loss_mean': source_mean,
            'target_loss': target_loss, 'weighted_source_loss': alpha * source_mean,
            'weighted_target_loss': beta * target_loss, 'loss': alpha * source_mean + beta * target_loss,
            'gradients': gradients}


def w05(config):
    before = triangle_forward(config)
    updated = deepcopy(config)
    for key in ['speech_states', 'source_states', 'query', 'target_weight', 'target_bias']:
        updated[key] = plain(np.asarray(config[key]) - config['learning_rate'] * before['gradients'][key])
    after = triangle_forward(updated)
    return plain({'before': before, 'updated_parameters': updated, 'after': after})


def normalize_rows(X):
    X = np.asarray(X, dtype=float)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def retrieval(source, target, k, gold, evaluation):
    cosine = normalize_rows(source) @ normalize_rows(target).T
    cosine_rank_keys = np.round(cosine, 12)
    source_neighbors = np.argsort(-cosine_rank_keys, axis=1, kind='stable')[:, :k]
    target_neighbors = np.argsort(-cosine_rank_keys, axis=0, kind='stable')[:k, :].T
    rT = np.take_along_axis(cosine, source_neighbors, axis=1).mean(axis=1)
    rS = np.take_along_axis(cosine.T, target_neighbors, axis=1).mean(axis=1)
    csls = 2 * cosine - rT[:, None] - rS[None, :]
    csls_rank_keys = np.round(csls, 12)
    rank_cos = np.argsort(-cosine_rank_keys, axis=1, kind='stable')
    rank_csls = np.argsort(-csls_rank_keys, axis=1, kind='stable')
    metrics = {}
    for name, ranks in [('cosine', rank_cos), ('csls', rank_csls)]:
        correct = []
        for topk in [1, 2]:
            hits = [int(gold[i] in ranks[i, :topk]) for i in evaluation]
            correct.append({'k': topk, 'evaluation_indices': evaluation, 'hits': hits,
                            'precision': sum(hits) / len(hits)})
        metrics[name] = correct
    return plain({'cosine': cosine, 'cosine_rank_keys': cosine_rank_keys,
                  'csls_rank_keys': csls_rank_keys, 'ranking_decimals': 12,
                  'source_neighbor_indices': source_neighbors,
                  'target_neighbor_indices': target_neighbors, 'source_neighbor_means': rT,
                  'target_neighbor_means': rS, 'csls': csls, 'cosine_rankings': rank_cos,
                  'csls_rankings': rank_csls, 'cosine_top1_counts': np.bincount(rank_cos[:, 0], minlength=len(target)),
                  'csls_top1_counts': np.bincount(rank_csls[:, 0], minlength=len(target)), 'metrics': metrics})


def w06(config):
    X = normalize_rows(config['source_vectors'])
    Y = normalize_rows(config['target_vectors'])
    anchor_indices = config['anchor_indices']
    C = X[anchor_indices].T @ Y[[config['gold_indices'][i] for i in anchor_indices]]
    U, singular, Vt = np.linalg.svd(C)
    R = U @ Vt
    mapped = X @ R
    return plain({'source_normalized': X, 'target_normalized': Y, 'cross_covariance': C,
                  'singular_values': singular, 'mapping': R, 'orthogonality': R.T @ R,
                  'mapped_source': mapped,
                  'anchor_squared_error': np.sum((mapped[anchor_indices] - Y[[config['gold_indices'][i] for i in anchor_indices]]) ** 2),
                  'before': retrieval(X, Y, config['neighbors'], config['gold_indices'], config['evaluation_indices']),
                  'after': retrieval(mapped, Y, config['neighbors'], config['gold_indices'], config['evaluation_indices'])})


def calculate(config):
    functions = {'W01': w01, 'W02': w02, 'W03': w03, 'W04': w04, 'W05': w05, 'W06': w06}
    return {key: plain(fn(config[key])) for key, fn in functions.items()}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    config = json.loads(args.inputs.read_text(encoding='utf-8'))
    result = calculate(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'groups': list(result)}, ensure_ascii=False))
