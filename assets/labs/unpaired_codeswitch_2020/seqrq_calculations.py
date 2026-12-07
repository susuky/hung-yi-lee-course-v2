"""Recomputable teaching examples for the 2020 SeqRQ-AE lecture."""
from itertools import product
from fractions import Fraction
from collections import defaultdict
import math
import numpy as np


def array(x):
    return np.asarray(x, dtype=float)


def softmax(x):
    x = np.asarray(x)
    e = np.exp(x - np.max(x.real, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def ctc_collapse(path, blank=0):
    out, previous = [], None
    for token in path:
        if token != previous and token != blank:
            out.append(int(token))
        previous = token
    return out


def runs(indices):
    out = []
    for t, k in enumerate(indices):
        if not out or out[-1]['code'] != int(k):
            out.append({'code': int(k), 'frames': []})
        out[-1]['frames'].append(t)
    return out


def quantization(c):
    hf = [[Fraction(str(x)) for x in row] for row in c['hidden']]
    ef = [[Fraction(str(x)) for x in row] for row in c['codebook']]
    distances2 = [[sum((x-y)**2 for x, y in zip(h, e)) for e in ef] for h in hf]
    indices = [min(range(len(ef)), key=lambda k: row[k]) for row in distances2]
    groups = runs(indices)
    all_runs = []
    for g in groups:
        k = g['code']
        mean = [sum(ef[indices[t]][j] for t in g['frames'])/len(g['frames']) for j in range(len(ef[0]))]
        all_runs.append({**g, 'label': c['labels'][k], 'length': len(g['frames']),
                         'mean_quantized': [float(x) for x in mean], 'kept': k != c['blank']})
    kept = [g for g in all_runs if g['kept']]
    t = len(hf)
    return {'squared_distances': [[float(v) for v in row] for row in distances2],
            'euclidean_distances': [[math.sqrt(float(v)) for v in row] for row in distances2],
            'minimum_ties': [[k for k, v in enumerate(row) if v == min(row)] for row in distances2],
            'indices': indices, 'frame_labels': [c['labels'][k] for k in indices],
            'quantized_vectors': [c['codebook'][k] for k in indices], 'runs': all_runs,
            'output_indices': [g['code'] for g in kept], 'output_labels': [g['label'] for g in kept],
            'output_vectors': [g['mean_quantized'] for g in kept], 'frames': t,
            'runs_including_blank': len(groups), 'output_segments': len(kept),
            'output_to_input_length_ratio': len(kept)/t, 'length_reduction_fraction': 1-len(kept)/t,
            'feature_frames_per_second': 1000/c['hop_ms'],
            'between_first_last_centers_ms': (t-1)*c['hop_ms'],
            'analysis_coverage_without_padding_ms': c['window_ms']+(t-1)*c['hop_ms'],
            'paper_codebook_parameters': c['paper_codebook_entries']*c['paper_codebook_dimensions']}


def ctc_forward_backward(probabilities, target, blank=0):
    p = np.asarray(probabilities)
    T, V = p.shape
    extended = [blank]
    for k in target:
        extended += [int(k), blank]
    S = len(extended)
    alpha = np.zeros((T, S), dtype=p.dtype)
    alpha[0, 0] = p[0, blank]
    if S > 1:
        alpha[0, 1] = p[0, extended[1]]
    for t in range(1, T):
        for s, k in enumerate(extended):
            before = alpha[t-1, s]
            if s > 0:
                before += alpha[t-1, s-1]
            if s > 1 and k != blank and k != extended[s-2]:
                before += alpha[t-1, s-2]
            alpha[t, s] = before*p[t, k]
    z = alpha[-1, -1] + (alpha[-1, -2] if S > 1 else 0)
    beta = np.zeros_like(alpha)
    beta[-1, -1] = 1
    if S > 1:
        beta[-1, -2] = 1
    for t in range(T-2, -1, -1):
        for s, k in enumerate(extended):
            value = p[t+1, k]*beta[t+1, s]
            if s+1 < S:
                value += p[t+1, extended[s+1]]*beta[t+1, s+1]
            if s+2 < S and extended[s+2] != blank and extended[s+2] != k:
                value += p[t+1, extended[s+2]]*beta[t+1, s+2]
            beta[t, s] = value
    state_posterior = alpha*beta/z
    posterior = np.zeros_like(p)
    for s, k in enumerate(extended):
        posterior[:, k] += state_posterior[:, s]
    return z, extended, alpha, beta, state_posterior, posterior


def softmin_ctc_values(hidden, codebook, target, blank=0, include_paths=True):
    H, E = np.asarray(hidden), np.asarray(codebook)
    difference = H[:, None, :] - E[None, :, :]
    distances = np.sqrt(np.sum(difference*difference, axis=-1))
    probabilities = softmax(-distances)
    z, extended, alpha, beta, state_posterior, posterior = ctc_forward_backward(probabilities, target, blank)
    grad_logits = probabilities-posterior
    grad_distances = -grad_logits
    pair_gradient = grad_distances[..., None]*difference/distances[..., None]
    result = {'distances': distances, 'logits': -distances, 'probabilities': probabilities,
              'extended_target': extended, 'alpha': alpha, 'beta': beta,
              'state_posterior': state_posterior, 'label_posterior': posterior,
              'target_probability': z, 'loss': -np.log(z), 'gradient_logits': grad_logits,
              'gradient_distances': grad_distances, 'gradient_hidden': pair_gradient.sum(axis=1),
              'gradient_codebook': -pair_gradient.sum(axis=0),
              'greedy_path': probabilities.real.argmax(axis=1),
              'greedy_collapsed': ctc_collapse(probabilities.real.argmax(axis=1), blank)}
    if include_paths:
        valid = []
        for path in product(range(len(E)), repeat=len(H)):
            if ctc_collapse(path, blank) == list(target):
                mass = np.prod(probabilities[np.arange(len(H)), path])
                valid.append({'path': list(path), 'probability': mass, 'conditional_path_probability': mass/z})
        result['valid_paths'] = valid
        result['valid_path_count'] = len(valid)
        result['all_path_count'] = len(E)**len(H)
        result['enumerated_probability'] = sum(v['probability'] for v in valid)
    return result


def softmin_ctc(c):
    return softmin_ctc_values(array(c['hidden']), array(c['codebook']), c['target'], c['blank'])


PARAMETER_LABELS = [f'encoder_A{i}{j}' for i in range(2) for j in range(2)] + ['encoder_b0', 'encoder_b1'] + [f'E{k}_{j}' for k in range(3) for j in range(2)] + [f'query_W{i}{j}' for i in range(2) for j in range(2)] + [f'decoder_D{i}{j}' for i in range(2) for j in range(2)] + ['decoder_b0', 'decoder_b1']


def unpack(parameters):
    v = np.asarray(parameters)
    return v[:4].reshape(2, 2), v[4:6], v[6:12].reshape(3, 2), v[12:16].reshape(2, 2), v[16:20].reshape(2, 2), v[20:22]


def pack(A, ab, E, W, D, db):
    return np.concatenate([np.asarray(x).reshape(-1) for x in [A, ab, E, W, D, db]])


def decoder_values(Q, query_inputs, targets, W, D, db, temperature, position_scale):
    """Small ordered attention decoder; all query inputs and position offsets are fixed."""
    Q, R, X = np.asarray(Q), np.asarray(query_inputs), np.asarray(targets)
    offsets = np.zeros_like(Q)
    if len(Q) > 1:
        offsets[:, 0] = position_scale*np.linspace(-1, 1, len(Q))
    keys = Q+offsets
    queries = R@W.T
    scores = queries@keys.T/temperature
    attention = softmax(scores)
    context = attention@Q
    prediction = context@D.T+db
    error = prediction-X
    loss = np.sum(error*error)/X.size
    delta = 2*error/X.size
    grad_D = delta.T@context
    grad_db = delta.sum(axis=0)
    grad_context = delta@D
    grad_attention = grad_context@Q.T
    grad_scores = attention*(grad_attention-(attention*grad_attention).sum(axis=1, keepdims=True))
    grad_queries = grad_scores@keys/temperature
    grad_Q = attention.T@grad_context + grad_scores.T@queries/temperature
    grad_W = grad_queries.T@R
    return {'position_offsets': offsets, 'keys': keys, 'queries': queries, 'scores': scores,
            'attention': attention, 'contexts': context, 'prediction': prediction,
            'error': error, 'loss': loss, 'gradient_prediction': delta,
            'gradient_contexts': grad_context, 'gradient_attention': grad_attention,
            'gradient_scores': grad_scores, 'gradient_queries': grad_queries,
            'gradient_Q': grad_Q, 'gradient_query_W': grad_W,
            'gradient_decoder_D': grad_D, 'gradient_decoder_b': grad_db}


def reconstruction_values(parameters, c):
    A, ab, E, W, D, db = unpack(parameters)
    X = array(c['unpaired_frames'])
    H = X@A.T+ab
    distance2 = ((H[:, None, :]-E[None, :, :])**2).sum(axis=-1)
    indices = distance2.real.argmin(axis=1)
    grouped = runs(indices)
    kept = [r for r in grouped if r['code'] != c['blank']]
    # Every vector in a run has the same forward value E[code]; its average equals E[code].
    Q = np.stack([E[r['code']] for r in kept])
    dec = decoder_values(Q, array(c['unpaired_queries']), X, W, D, db, c['temperature'], c['position_scale'])
    grad_H = np.zeros_like(H)
    grad_E = np.zeros_like(E)
    run_gradients = []
    for r, g in zip(kept, dec['gradient_Q']):
        per_frame = g/len(r['frames'])
        grad_H[r['frames']] += per_frame
        grad_E[r['code']] += g
        run_gradients.append({**r, 'segment_gradient': g, 'each_frame_gradient': per_frame,
                              'shared_codebook_gradient_contribution': g})
    grad_A = grad_H.T@X
    grad_ab = grad_H.sum(axis=0)
    gradient = pack(grad_A, grad_ab, grad_E, dec['gradient_query_W'], dec['gradient_decoder_D'], dec['gradient_decoder_b'])
    return {'hidden': H, 'squared_distances': distance2, 'indices': indices, 'runs': grouped,
            'kept_runs': kept, 'Q': Q, 'decoder': dec, 'run_gradient_distribution': run_gradients,
            'gradient_hidden': grad_H, 'gradient_encoder_A': grad_A, 'gradient_encoder_b': grad_ab,
            'gradient_codebook': grad_E, 'gradient': gradient, 'loss': dec['loss']}


def straight_through(c):
    parameters = array(c['parameters'])
    initial = reconstruction_values(parameters, c)
    after = parameters-c['learning_rate']*initial['gradient']
    final = reconstruction_values(after, c)
    return {'parameter_labels': PARAMETER_LABELS, 'parameters_before': parameters,
            'initial': initial, 'gradient': initial['gradient'], 'learning_rate': c['learning_rate'],
            'parameters_after': after, 'final': final,
            'loss_before': initial['loss'], 'loss_after': final['loss']}


def joint_values(parameters, c, details=True):
    A, ab, E, W, D, db = unpack(parameters)
    rec = reconstruction_values(parameters, c)
    X = array(c['paired_frames'])
    H = X@A.T+ab
    recog = softmin_ctc_values(H, E, c['paired_target'], c['blank'], include_paths=details)
    zeros22 = np.zeros_like(parameters)
    grad_ctc = zeros22.copy()
    grad_ctc[:4] = (recog['gradient_hidden'].T@X).reshape(-1)
    grad_ctc[4:6] = recog['gradient_hidden'].sum(axis=0)
    grad_ctc[6:12] = recog['gradient_codebook'].reshape(-1)
    Q = E[c['paired_target']]
    tts = decoder_values(Q, array(c['paired_queries']), X, W, D, db, c['temperature'], c['position_scale'])
    grad_tts_E = np.zeros_like(E)
    for k, g in zip(c['paired_target'], tts['gradient_Q']):
        grad_tts_E[k] += g
    grad_tts = pack(np.zeros_like(A), np.zeros_like(ab), grad_tts_E,
                    tts['gradient_query_W'], tts['gradient_decoder_D'], tts['gradient_decoder_b'])
    g = rec['gradient']+c['lambda_recognition']*grad_ctc+c['lambda_tts']*grad_tts
    losses = {'reconstruction': rec['loss'], 'recognition': recog['loss'], 'tts': tts['loss']}
    total = losses['reconstruction']+c['lambda_recognition']*losses['recognition']+c['lambda_tts']*losses['tts']
    result = {'losses': losses, 'total_loss': total, 'gradient': g,
              'gradient_reconstruction': rec['gradient'], 'gradient_recognition': grad_ctc,
              'gradient_tts': grad_tts, 'unpaired_indices': rec['indices'],
              'paired_greedy_path': recog['greedy_path'], 'paired_greedy_collapsed': recog['greedy_collapsed'],
              'paired_target_probability': recog['target_probability']}
    if details:
        result.update({'reconstruction': rec, 'recognition_hidden': H, 'recognition': recog, 'tts': tts})
    return result


def joint_training(c):
    parameters = array(c['parameters'])
    initial = joint_values(parameters, c)
    updates = []
    for step in range(1, c['updates']+1):
        before = parameters.copy()
        v = joint_values(before, c, details=False)
        parameters = before-c['learning_rate']*v['gradient']
        after = joint_values(parameters, c, details=False)
        updates.append({'step': step, 'parameters_before': before, 'parameters_after': parameters.copy(),
                        'gradient': v['gradient'], 'gradient_reconstruction': v['gradient_reconstruction'],
                        'gradient_recognition': v['gradient_recognition'], 'gradient_tts': v['gradient_tts'],
                        'losses_before': v['losses'], 'losses_after': after['losses'],
                        'total_loss_before': v['total_loss'], 'total_loss_after': after['total_loss'],
                        'unpaired_indices_before': v['unpaired_indices'], 'unpaired_indices_after': after['unpaired_indices'],
                        'paired_target_probability_before': v['paired_target_probability'],
                        'paired_target_probability_after': after['paired_target_probability']})
    final = joint_values(parameters, c)
    return {'parameter_labels': PARAMETER_LABELS, 'initial': initial, 'updates': updates,
            'final_parameters': parameters, 'final': final,
            'initial_loss': initial['total_loss'], 'final_loss': final['total_loss']}


def fraction_record(prefix, values):
    pb, pn = values
    return {'prefix': list(prefix), 'blank_ending_probability': float(pb),
            'nonblank_ending_probability': float(pn), 'total_probability': float(pb+pn),
            'exact_blank': str(pb), 'exact_nonblank': str(pn), 'exact_total': str(pb+pn)}


def prefix_beam(probabilities, blank, beam_size):
    active = {(): [Fraction(1), Fraction(0)]}
    steps = []
    for t, row in enumerate(probabilities):
        expanded = defaultdict(lambda: [Fraction(0), Fraction(0)])
        for prefix, (pb, pn) in active.items():
            expanded[prefix][0] += (pb+pn)*row[blank]
            for k, p in enumerate(row):
                if k == blank:
                    continue
                if prefix and prefix[-1] == k:
                    expanded[prefix][1] += pn*p
                    expanded[prefix+(k,)][1] += pb*p
                else:
                    expanded[prefix+(k,)][1] += (pb+pn)*p
        ordered = sorted((item for item in expanded.items() if sum(item[1]) > 0), key=lambda item: (-sum(item[1]), item[0]))
        chosen = ordered if beam_size is None else ordered[:beam_size]
        before_mass = sum(sum(x) for x in expanded.values())
        retained_mass = sum(sum(x) for _, x in chosen)
        steps.append({'frame': t, 'expanded_prefixes': [fraction_record(k, v) for k, v in ordered],
                      'retained_prefixes': [list(k) for k, _ in chosen],
                      'expanded_mass': float(before_mass), 'retained_mass': float(retained_mass),
                      'discarded_mass_this_frame': float(before_mass-retained_mass)})
        active = dict(chosen)
    final = sorted(active.items(), key=lambda item: (-sum(item[1]), item[0]))
    return {'beam_size': beam_size, 'steps': steps,
            'final_prefixes': [fraction_record(k, v) for k, v in final],
            'best_prefix': list(final[0][0]), 'retained_best_probability': float(sum(final[0][1]))}


def decoding(c):
    p = [[Fraction(str(x)) for x in row] for row in c['probabilities']]
    V, T = len(p[0]), len(p)
    mass, count = defaultdict(Fraction), defaultdict(int)
    for path in product(range(V), repeat=T):
        probability = math.prod(p[t][k] for t, k in enumerate(path))
        output = tuple(ctc_collapse(path, c['blank']))
        mass[output] += probability
        count[output] += 1
    exact_order = sorted(mass, key=lambda k: (-mass[k], k))
    greedy = [max(range(V), key=lambda k: (row[k], -k)) for row in p]
    greedy_output = tuple(ctc_collapse(greedy, c['blank']))
    best_path_probability = math.prod(p[t][k] for t, k in enumerate(greedy))
    return {'greedy_path': greedy, 'greedy_output': list(greedy_output),
            'best_path_probability': float(best_path_probability),
            'best_path_probability_exact': str(best_path_probability),
            'all_paths_with_greedy_output_probability': float(mass[greedy_output]),
            'all_path_count': V**T, 'collapsed_sequence_count': len(mass),
            'exact_sequences': [{'sequence': list(k), 'path_count': count[k],
                                 'probability': float(mass[k]), 'exact_probability': str(mass[k])} for k in exact_order],
            'best_sequence': list(exact_order[0]), 'best_sequence_probability': float(mass[exact_order[0]]),
            'beam_runs': [prefix_beam(p, c['blank'], size) for size in c['beam_sizes']]}


def edit_alignment(reference, hypothesis):
    N, M = len(reference), len(hypothesis)
    dp = [[0]*(M+1) for _ in range(N+1)]
    for i in range(N+1):
        dp[i][0] = i
    for j in range(M+1):
        dp[0][j] = j
    for i in range(1, N+1):
        for j in range(1, M+1):
            dp[i][j] = min(dp[i-1][j-1]+(reference[i-1] != hypothesis[j-1]), dp[i-1][j]+1, dp[i][j-1]+1)
    alignment, i, j = [], N, M
    while i or j:
        if i and j and reference[i-1] == hypothesis[j-1] and dp[i][j] == dp[i-1][j-1]:
            alignment.append({'op': '=', 'reference': reference[i-1], 'hypothesis': hypothesis[j-1], 'reference_index': i-1, 'hypothesis_index': j-1})
            i -= 1; j -= 1
        elif i and j and dp[i][j] == dp[i-1][j-1]+1:
            alignment.append({'op': 'S', 'reference': reference[i-1], 'hypothesis': hypothesis[j-1], 'reference_index': i-1, 'hypothesis_index': j-1})
            i -= 1; j -= 1
        elif i and dp[i][j] == dp[i-1][j]+1:
            alignment.append({'op': 'D', 'reference': reference[i-1], 'hypothesis': None, 'reference_index': i-1, 'hypothesis_index': None})
            i -= 1
        else:
            alignment.append({'op': 'I', 'reference': None, 'hypothesis': hypothesis[j-1], 'reference_index': None, 'hypothesis_index': j-1})
            j -= 1
    alignment.reverse()
    counts = {op: sum(x['op'] == op for x in alignment) for op in ['=', 'S', 'D', 'I']}
    return {'distance_matrix': dp, 'alignment': alignment, 'counts': counts,
            'reference_length': N, 'hypothesis_length': M, 'edit_distance': dp[N][M],
            'phoneme_error_fraction': dp[N][M]/N, 'phoneme_error_percent': 100*dp[N][M]/N}


def metric_tables(c):
    comparisons = []
    for i, minutes in enumerate(c['paired_minutes_columns']):
        ours = Fraction(str(c['per_ours'][i]))
        for key in ['baseline', 'without_codebook', 'other_method']:
            value = c['per_'+key][i]
            if value is None:
                continue
            before = Fraction(str(value))
            comparisons.append({'paired_minutes': minutes, 'comparison': key, 'before_percent': float(before),
                                'ours_percent': float(ours), 'reduction_percentage_points': float(before-ours),
                                'relative_error_reduction': float((before-ours)/before)})
    mos = []
    for row in c['mos']:
        mean, half = Fraction(str(row['mean'])), Fraction(str(row['ci_half_width']))
        mos.append({**row, 'ci_lower': float(mean-half), 'ci_upper': float(mean+half)})
    human = [{**r, 'errors_per_output': r['errors']/r['outputs']} for r in c['human_checks']]
    unpaired_minutes = Fraction(str(c['unpaired_hours']))*60
    paired_minutes = Fraction(str(c['paired_minutes']))
    return {'input_status': c['metric_input_status'],
            'edit_example': edit_alignment(c['reference_phones'], c['hypothesis_phones']),
            'per_comparisons': comparisons, 'mos_intervals': mos, 'human_checks': human,
            'unpaired_minutes': float(unpaired_minutes), 'paired_minutes': float(paired_minutes),
            'unpaired_to_paired_duration_ratio': float(unpaired_minutes/paired_minutes),
            'paired_fraction_of_combined_duration': float(paired_minutes/(unpaired_minutes+paired_minutes))}


GROUPS = {'Q01': quantization, 'Q02': softmin_ctc, 'Q03': straight_through,
          'Q04': joint_training, 'Q05': decoding, 'Q06': metric_tables}


def run_all(configuration):
    return plain({'topic': 'seqrq', 'variant': configuration['variant'],
                  'groups': {key: fn(configuration['groups'][key]) for key, fn in GROUPS.items()}})
