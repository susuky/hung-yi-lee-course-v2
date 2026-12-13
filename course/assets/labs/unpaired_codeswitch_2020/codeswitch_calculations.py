"""Six fully specified teaching calculations for code-switch language modeling.

Only NumPy and Python's standard library are required. All inputs are passed in
the editable configuration; the original paper's measurements are separate data.
"""
import json
from pathlib import Path
from fractions import Fraction
from functools import cmp_to_key
import numpy as np


def arr(x):
    return np.asarray(x)


def plain(x):
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def softmax(z):
    e = np.exp(z - np.max(np.real(z)))
    return e / np.sum(e)


def normalized(W):
    radii = np.sqrt(np.sum(W * W, axis=1))
    return W / radii[:, None], radii


def through_normalization(W, gradient_unit):
    U, radii = normalized(W)
    inner = np.sum(gradient_unit * U, axis=1)
    return (gradient_unit - inner[:, None] * U) / radii[:, None]


def population_stats(W):
    mu = np.mean(W, axis=0)
    centered = W - mu
    covariance = centered.T @ centered / len(W)
    return mu, covariance, centered


def skld(A, B):
    ma, sa, ca = population_stats(A)
    mb, sb, cb = population_stats(B)
    ia, ib = np.linalg.inv(sa), np.linalg.inv(sb)
    d = ma - mb
    z = A.shape[1]
    trace_ab = np.trace(ib @ sa)
    trace_ba = np.trace(ia @ sb)
    mean_ab, mean_ba = d @ ib @ d, d @ ia @ d
    logdet_ratio = np.log(np.linalg.det(sb) / np.linalg.det(sa))
    kl_ab = .5 * (trace_ab + mean_ab - z + logdet_ratio)
    kl_ba = .5 * (trace_ba + mean_ba - z - logdet_ratio)
    loss = .5 * (trace_ab + trace_ba + mean_ab + mean_ba - 2 * z)
    gm = (ia + ib) @ d
    outer_d = np.outer(d, d)
    gsa = .5 * (-ia @ sb @ ia + ib - ia @ outer_d @ ia)
    gsb = .5 * (ia - ib @ sa @ ib - ib @ outer_d @ ib)
    ga = gm[None, :] / len(A) + 2 * ca @ gsa / len(A)
    gb = -gm[None, :] / len(B) + 2 * cb @ gsb / len(B)
    return {
        'mean_A': ma, 'mean_B': mb, 'centered_A': ca, 'centered_B': cb,
        'covariance_A': sa, 'covariance_B': sb, 'inverse_A': ia, 'inverse_B': ib,
        'mean_difference': d, 'trace_A_to_B': trace_ab, 'trace_B_to_A': trace_ba,
        'mean_term_A_to_B': mean_ab, 'mean_term_B_to_A': mean_ba,
        'logdet_ratio_B_over_A': logdet_ratio, 'KL_A_to_B': kl_ab, 'KL_B_to_A': kl_ba,
        'loss': loss, 'gradient_mean_A': gm, 'gradient_mean_B': -gm,
        'gradient_covariance_A': gsa, 'gradient_covariance_B': gsb,
        'gradient_A': ga, 'gradient_B': gb,
    }


def cosine_distance(A, B):
    ma, mb = np.mean(A, axis=0), np.mean(B, axis=0)
    ra, rb = np.sqrt(ma @ ma), np.sqrt(mb @ mb)
    cosine = (ma @ mb) / (ra * rb)
    gma = -mb / (ra * rb) + cosine * ma / (ra * ra)
    gmb = -ma / (ra * rb) + cosine * mb / (rb * rb)
    return {
        'mean_A': ma, 'mean_B': mb, 'mean_norm_A': ra, 'mean_norm_B': rb,
        'cosine': cosine, 'loss': 1 - cosine,
        'gradient_mean_A': gma, 'gradient_mean_B': gmb,
        'gradient_A': np.tile(gma / len(A), (len(A), 1)),
        'gradient_B': np.tile(gmb / len(B), (len(B), 1)),
    }


def output_ce(W, h, target, use_normalization):
    effective = normalized(W)[0] if use_normalization else W
    logits = effective @ h
    probability = softmax(logits)
    loss = -np.log(probability[target])
    glogits = probability.copy()
    glogits[target] -= 1
    g_effective = np.outer(glogits, h)
    gradient_W = through_normalization(W, g_effective) if use_normalization else g_effective
    return {'effective_W': effective, 'logits': logits, 'probabilities': probability,
            'loss': loss, 'gradient_logits': glogits, 'gradient_effective_W': g_effective,
            'gradient_W': gradient_W, 'gradient_h': effective.T @ glogits}


def c01(c):
    W, h = arr(c['W']), arr(c['h'])
    results = {}
    for name, use_norm in [('raw', False), ('normalized', True)]:
        r = output_ce(W, h, c['target'], use_norm)
        new_W = W - c['learning_rate'] * r['gradient_W']
        after = output_ce(new_W, h, c['target'], use_norm)
        results[name] = {**r, 'language_mass': {'ZH': np.sum(r['probabilities'][:2]), 'EN': np.sum(r['probabilities'][2:])},
                         'new_W': new_W, 'after_loss': after['loss'], 'after_probabilities': after['probabilities']}
    results['row_norms'] = normalized(W)[1]
    results['same_orientation_pair'] = [0, 2]
    return results


def c02(c):
    A, B = arr(c['A']), arr(c['B'])
    before = skld(A, B)
    new_A = A - c['learning_rate'] * before['gradient_A']
    new_B = B - c['learning_rate'] * before['gradient_B']
    return {'before': before, 'new_A': new_A, 'new_B': new_B, 'after': skld(new_A, new_B)}


def c03(c):
    A, B = arr(c['A']), arr(c['B'])
    UA, ra = normalized(A)
    UB, rb = normalized(B)
    before = cosine_distance(UA, UB)
    ga, gb = through_normalization(A, before['gradient_A']), through_normalization(B, before['gradient_B'])
    new_A, new_B = A - c['learning_rate'] * ga, B - c['learning_rate'] * gb
    return {'raw_means_distance': cosine_distance(A, B),
            'unit_A': UA, 'unit_B': UB, 'row_norms_A': ra, 'row_norms_B': rb,
            'before': before, 'gradient_raw_A': ga, 'gradient_raw_B': gb,
            'radial_gradient_dot_A': np.sum(ga * A, axis=1),
            'radial_gradient_dot_B': np.sum(gb * B, axis=1),
            'new_A': new_A, 'new_B': new_B,
            'after': cosine_distance(normalized(new_A)[0], normalized(new_B)[0])}


PARAMETER_ORDER = ['X', 'Wx', 'Wh', 'b', 'W']
GATE_NAMES = ['input', 'forget', 'candidate', 'output']


def param_arrays(params):
    return {k: np.asarray(params[k]) for k in PARAMETER_ORDER}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def lstm_sequence(params, sequence):
    W_unit = normalized(params['W'])[0]
    dtype = np.result_type(*[params[k].dtype for k in PARAMETER_ORDER])
    h, state = np.zeros(2, dtype=dtype), np.zeros(2, dtype=dtype)
    forward = []
    for step, (input_index, target) in enumerate(zip(sequence[:-1], sequence[1:])):
        h_previous, c_previous = h.copy(), state.copy()
        x = params['X'][input_index]
        pre = np.einsum('gij,j->gi', params['Wx'], x) + np.einsum('gij,j->gi', params['Wh'], h_previous) + params['b']
        ig, fg, candidate, og = sigmoid(pre[0]), sigmoid(pre[1]), np.tanh(pre[2]), sigmoid(pre[3])
        state = fg * c_previous + ig * candidate
        h = og * np.tanh(state)
        logits = W_unit @ h
        probability = softmax(logits)
        forward.append({'step': step, 'input_index': input_index, 'target_index': target,
                        'x': x, 'h_previous': h_previous, 'c_previous': c_previous,
                        'preactivations': pre, 'input_gate': ig, 'forget_gate': fg,
                        'candidate': candidate, 'output_gate': og,
                        'cell_state': state.copy(), 'h': h.copy(), 'logits': logits,
                        'probabilities': probability, 'target_probability': probability[target],
                        'negative_log_probability': -np.log(probability[target])})
    return forward


def lstm_objective(params, c, with_gradient=True, keep_forward=True):
    U, radii = normalized(params['W'])
    reg = skld(U[:4], U[4:])
    forwards = [lstm_sequence(params, sequence) for sequence in c['train_sequences']]
    count = sum(len(f) for f in forwards)
    ce = sum(row['negative_log_probability'] for f in forwards for row in f) / count
    total = ce + c['regularizer_weight'] * reg['loss']
    output = {'loss': total, 'cross_entropy': ce, 'perplexity': np.exp(ce),
              'regularizer': reg['loss'], 'weighted_regularizer': c['regularizer_weight'] * reg['loss'],
              'target_count': count, 'unit_W': U, 'row_norms': radii}
    if keep_forward:
        output['forward'] = forwards
        output['regularizer_details'] = reg
    if not with_gradient:
        return output
    grads = {k: np.zeros_like(v) for k, v in params.items()}
    gU = np.zeros_like(U)
    for rows in forwards:
        dh_next = np.zeros(2, dtype=U.dtype)
        dc_next = np.zeros(2, dtype=U.dtype)
        backward = []
        for row in reversed(rows):
            glogit = row['probabilities'].copy()
            glogit[row['target_index']] -= 1
            glogit /= count
            gU += np.outer(glogit, row['h'])
            dh = U.T @ glogit + dh_next
            tanh_c = np.tanh(row['cell_state'])
            dc = dh * row['output_gate'] * (1 - tanh_c ** 2) + dc_next
            di = dc * row['candidate']
            df = dc * row['c_previous']
            dg = dc * row['input_gate']
            do = dh * tanh_c
            da = np.stack([
                di * row['input_gate'] * (1 - row['input_gate']),
                df * row['forget_gate'] * (1 - row['forget_gate']),
                dg * (1 - row['candidate'] ** 2),
                do * row['output_gate'] * (1 - row['output_gate'])])
            grads['Wx'] += np.einsum('gi,j->gij', da, row['x'])
            grads['Wh'] += np.einsum('gi,j->gij', da, row['h_previous'])
            grads['b'] += da
            dx = np.einsum('gij,gi->j', params['Wx'], da)
            grads['X'][row['input_index']] += dx
            dh_next = np.einsum('gij,gi->j', params['Wh'], da)
            dc_next = dc * row['forget_gate']
            backward.append({'step': row['step'], 'gradient_logits': glogit, 'gradient_h': dh,
                             'gradient_cell': dc, 'gradient_preactivations': da,
                             'gradient_x': dx, 'gradient_h_previous': dh_next.copy(),
                             'gradient_c_previous': dc_next.copy()})
        if keep_forward:
            for row, back in zip(rows, reversed(backward)):
                row['backward'] = back
    g_reg = np.concatenate([reg['gradient_A'], reg['gradient_B']], axis=0)
    output['gradient_unit_W_cross_entropy'] = gU.copy()
    output['gradient_unit_W_regularizer'] = g_reg
    gU += c['regularizer_weight'] * g_reg
    grads['W'] = through_normalization(params['W'], gU)
    output['gradients'] = grads
    return output


def evaluate_sequences(params, sequences, languages):
    rows = [lstm_sequence(params, seq) for seq in sequences]
    losses, switch_losses = [], []
    for seq_rows in rows:
        for r in seq_rows:
            r['is_switch'] = languages[r['input_index']] != languages[r['target_index']]
            losses.append(r['negative_log_probability'])
            if r['is_switch']:
                switch_losses.append(r['negative_log_probability'])
    return {'forward': rows, 'target_count': len(losses), 'cross_entropy': np.mean(losses),
            'perplexity': np.exp(np.mean(losses)), 'switch_count': len(switch_losses),
            'switch_cross_entropy': np.mean(switch_losses), 'switch_perplexity': np.exp(np.mean(switch_losses))}


def c04(c):
    params = param_arrays(c['params'])
    initial = lstm_objective(params, c)
    initial_evaluation = evaluate_sequences(params, c['evaluation_sequences'], c['languages'])
    updates = []
    for step in range(c['steps']):
        before = lstm_objective(params, c)
        new_params = {k: params[k] - c['learning_rate'] * before['gradients'][k] for k in PARAMETER_ORDER}
        after = lstm_objective(new_params, c, with_gradient=False, keep_forward=False)
        updates.append({'update': step + 1, 'before_parameters': {k:v.copy() for k,v in params.items()},
                        'before': before, 'gradients': before['gradients'],
                        'after_parameters': new_params, 'after_loss': after['loss'],
                        'after_cross_entropy': after['cross_entropy'], 'after_regularizer': after['regularizer']})
        params = new_params
    final = lstm_objective(params, c)
    return {'parameter_order': PARAMETER_ORDER, 'gate_order': GATE_NAMES,
            'parameter_count': sum(v.size for v in params.values()), 'initial': initial,
            'initial_evaluation': initial_evaluation, 'updates': updates,
            'final_parameters': params, 'final': final,
            'final_evaluation': evaluate_sequences(params, c['evaluation_sequences'], c['languages'])}


def masked_ppl(c, model):
    groups = {k: [] for k in ['ZH','EN','CS-PPL','CSP-PPL','Overall']}
    tokens = []
    for sentence in c['sentences']:
        langs = sentence['languages']
        category = langs[0] if len(set(langs)) == 1 else 'CS-PPL'
        for i, (word, language, probability) in enumerate(zip(sentence['tokens'], langs, sentence[f'probabilities_{model}'])):
            switch = i > 0 and langs[i - 1] != language
            loss = -np.log(probability)
            mask = [category, 'Overall'] + (['CSP-PPL'] if switch else [])
            for key in mask:
                groups[key].append(loss)
            tokens.append({'sentence': sentence['name'], 'position': i, 'token': word,
                           'language': language, 'target_probability': probability,
                           'negative_log_probability': loss, 'is_switch': switch, 'groups': mask})
    return {'tokens': tokens, 'metrics': {k: {'count': len(v), 'negative_log_sum': np.sum(v),
            'cross_entropy': np.mean(v), 'perplexity': np.exp(np.mean(v))} for k, v in groups.items()}}


def early_stop(c):
    best, best_epoch, stale = float('inf'), None, 0
    trace = []
    for epoch, value in enumerate(c['validation_overall_ppl'], 1):
        improved = value < best
        if improved:
            best, best_epoch, stale = value, epoch, 0
        else:
            stale += 1
        stop = stale >= c['patience']
        trace.append({'epoch': epoch, 'validation_overall_ppl': value, 'strict_improvement': improved,
                      'best_ppl': best, 'best_epoch': best_epoch, 'consecutive_non_improvements': stale, 'stop': stop})
        if stop:
            break
    return {'trace': trace, 'selected_epoch': best_epoch, 'selected_ppl': best,
            'stop_epoch': trace[-1]['epoch'] if trace[-1]['stop'] else None}


def source_table_comparisons(source):
    table = {r['row']: r for r in source['table1']}
    metrics = source['table1_metrics']
    pairs = []
    for base, others in [('a','bc'),('d','ef'),('g','hi'),('j','kl'),('m','no'),('p','qr')]:
        pairs += [('add_constraint',base,r) for r in others]
    pairs += [('add_normalization',a,b) for a,b in zip('abcdefghi','jklmnopqr')]
    pairs += [('monolingual_SKLD_vs_pseudo_baseline','d','b'),('monolingual_SKLD_vs_pseudo_baseline','g','b')]
    comparisons = []
    for kind, before, after in pairs:
        values = []
        for m in metrics:
            x, y = table[before][m], table[after][m]
            values.append({'metric': m, 'before': x, 'after': y, 'change': y-x,
                           'relative_reduction_percent': 100*(x-y)/x,
                           'direction': 'improved' if y < x else ('worsened' if y > x else 'equal')})
        comparisons.append({'kind':kind,'from_row':before,'to_row':after,'values':values})
    return {'comparisons': comparisons, 'best_each_metric': [
        {'metric':m,'row':min(source['table1'],key=lambda r:r[m])['row'],
         'value':min(r[m] for r in source['table1'])} for m in metrics]}


def c05(c, source):
    A, B = masked_ppl(c, 'A'), masked_ppl(c, 'B')
    changes = [{ 'metric': k, 'A': A['metrics'][k]['perplexity'], 'B': B['metrics'][k]['perplexity'],
                 'relative_reduction_percent':100*(A['metrics'][k]['perplexity']-B['metrics'][k]['perplexity'])/A['metrics'][k]['perplexity']}
               for k in ['ZH','EN','CS-PPL','CSP-PPL','Overall']]
    return {'model_A':A, 'model_B':B, 'metric_changes':changes, 'early_stopping':early_stop(c),
            'source_table_analysis':source_table_comparisons(source)}


def exact_rows(rows):
    return [[Fraction(str(x)) for x in row] for row in rows]


def exact_moments(rows):
    X = exact_rows(rows)
    n, d = len(X), len(X[0])
    mean = [sum(row[k] for row in X) / n for k in range(d)]
    covariance = [[sum((row[i]-mean[i])*(row[j]-mean[j]) for row in X)/n for j in range(d)] for i in range(d)]
    return {'mean': [str(x) for x in mean], 'covariance':[[str(x) for x in row] for row in covariance]}


def rank_cosines(query_rows, candidate_rows, query_words, candidate_words):
    Q, C = arr(query_rows), arr(candidate_rows)
    qe, ce = exact_rows(query_rows), exact_rows(candidate_rows)
    scores = (Q @ C.T) / (np.sqrt(np.sum(Q*Q,axis=1))[:,None] * np.sqrt(np.sum(C*C,axis=1))[None,:])
    outputs = []
    for i, q in enumerate(qe):
        dots = [sum(x*y for x,y in zip(q,c)) for c in ce]
        squares = [sum(x*x for x in c) for c in ce]
        def compare(a,b):
            da,db = dots[a],dots[b]
            signa,signb = (da>0)-(da<0),(db>0)-(db<0)
            if signa != signb:
                return -1 if signa>signb else 1
            left,right = da*da*squares[b],db*db*squares[a]
            if left != right:
                higher = left>right if signa>=0 else left<right
                return -1 if higher else 1
            return (a>b)-(a<b)
        order = sorted(range(len(C)),key=cmp_to_key(compare))
        rank = order.index(i)+1
        outputs.append({'query_index':i,'query_word':query_words[i], 'correct_candidate_index':i,
                        'correct_candidate_word':candidate_words[i], 'correct_rank':rank,
                        'reciprocal_rank':1/rank, 'top10_hit':rank<=10,
                        'ranking':[{'rank':r+1,'candidate_index':j,'candidate_word':candidate_words[j],
                                    'cosine':scores[i,j],'correct':j==i} for r,j in enumerate(order)]})
    return {'cosine_matrix':scores,'queries':outputs,
            'MRR':np.mean([r['reciprocal_rank'] for r in outputs]),
            'P_at_10':np.mean([r['top10_hit'] for r in outputs])}


def c06(c, source):
    A = arr(c['vectors'])
    B = A[c['permutation']]
    results = {}
    for name, target in [('aligned',A),('permuted',B)]:
        results[name] = {
            'A':A,'B':target,
            'exact_moments_A':exact_moments(A.tolist()),'exact_moments_B':exact_moments(target.tolist()),
            'ZH_to_EN':rank_cosines(A.tolist(),target.tolist(),c['zh_words'],c['en_words']),
            'EN_to_ZH':rank_cosines(target.tolist(),A.tolist(),c['en_words'],c['zh_words'])}
    results['source_table2'] = source['table2']
    results['source_translation_pairs'] = source['translation_pairs']
    return results


def calculate(config):
    return plain({'name':config['name'],
                  'C01':c01(config['C01']), 'C02':c02(config['C02']), 'C03':c03(config['C03']),
                  'C04':c04(config['C04']), 'C05':c05(config['C05'],config['source_tables']),
                  'C06':c06(config['C06'],config['source_tables'])})


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    result = calculate(config)
    Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'name':result['name'],'updates':len(result['C04']['updates']),
                      'initial_loss':result['C04']['initial']['loss'],'final_loss':result['C04']['final']['loss']},ensure_ascii=False))
