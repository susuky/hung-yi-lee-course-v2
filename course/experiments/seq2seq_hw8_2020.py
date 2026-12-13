"""HW8 English-to-Chinese: saved-data, paired seq2seq experiments.

Uses the published split and vocabulary. Each run trains once and saves epoch
weights, paired orders/teacher coins, every update's statistics and a complete
first-update audit. Evaluation never feeds a target token to greedy decoding.
"""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import json
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'sources/data/ml2020-hw8/cmn-eng'
OUT = ROOT / 'experiments/output/seq2seq-hw8-2020'
PAD, BOS, EOS, UNK = 0, 1, 2, 3
ROUTES = ['fixed_teacher', 'attention_teacher', 'attention_self',
          'attention_linear', 'attention_exponential', 'attention_inverse']


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def saved_state(model):
    return {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}


def load_state(model, path):
    with np.load(path) as z:
        model.load_state_dict({k: torch.from_numpy(z[k].copy()) for k in model.state_dict()})


def ids_to_words(ids, inverse):
    result = []
    for val in ids:
        val = int(val)
        if val == EOS:
            break
        # This preserves the original scorer: PAD/BOS/UNK before EOS are tokens.
        result.append(inverse[str(val)])
    return result


def score_tokens(words):
    result = []
    for token in words:
        if token == '<UNK>' or token.isdigit() or len(token[0].encode('utf-8')) == 1:
            result.append(token)
        else:
            result.extend(token)
    return result


def sentence_bleu1(reference, candidate):
    if not candidate:
        return 0.0
    rc, cc = Counter(reference), Counter(candidate)
    correct = sum(min(count, rc[token]) for token, count in cc.items())
    bp = math.exp(min(0.0, 1.0 - len(reference) / len(candidate)))
    return bp * correct / len(candidate)


def read_data(folder=DATA):
    dictionaries = {name: json.loads((Path(folder) / (name + '.json')).read_text(encoding='utf-8'))
                    for name in ['word2int_en', 'word2int_cn', 'int2word_en', 'int2word_cn']}
    splits = {}
    for name in ['training', 'validation', 'testing']:
        rows = []
        for line in (Path(folder) / (name + '.txt')).read_text(encoding='utf-8').splitlines():
            src, tgt = [part.split() for part in line.split('\t')]
            x = [BOS] + [dictionaries['word2int_en'].get(w, UNK) for w in src] + [EOS]
            y = [BOS] + [dictionaries['word2int_cn'].get(w, UNK) for w in tgt] + [EOS]
            rows.append({'x': x, 'y': y, 'source': src, 'target': tgt})
        splits[name] = rows
    return dictionaries, splits


def batch(rows, indices):
    selected = [rows[int(i)] for i in indices]
    lengths = torch.tensor([len(row['x']) for row in selected], dtype=torch.long)
    x = torch.zeros((len(selected), int(lengths.max())), dtype=torch.long)
    y = torch.zeros((len(selected), max(len(row['y']) for row in selected)), dtype=torch.long)
    for i, row in enumerate(selected):
        x[i, :len(row['x'])] = torch.tensor(row['x'])
        y[i, :len(row['y'])] = torch.tensor(row['y'])
    return x, lengths, y


class Translator(nn.Module):
    def __init__(self, source_vocab, target_vocab, attention=True, embedding=32, hidden=32):
        super().__init__()
        self.attention = attention
        self.embedding_dim, self.hidden_dim = embedding, hidden
        self.source_embedding = nn.Embedding(source_vocab, embedding, padding_idx=PAD)
        self.encoder = nn.GRU(embedding, hidden, batch_first=True, bidirectional=True)
        self.target_embedding = nn.Embedding(target_vocab, embedding, padding_idx=PAD)
        self.decoder = nn.GRUCell(embedding + (2 * hidden if attention else 0), 2 * hidden)
        self.output = nn.Linear(2 * hidden, target_vocab)
        if attention:
            self.key = nn.Linear(2 * hidden, hidden, bias=False)
            self.query = nn.Linear(2 * hidden, hidden, bias=False)
            self.energy = nn.Linear(hidden, 1, bias=False)

    def encode(self, x, lengths, packed=True):
        embedded = self.source_embedding(x)
        if packed:
            packed_inputs = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_outputs, h = self.encoder(packed_inputs)
            annotations, _ = pad_packed_sequence(packed_outputs, batch_first=True, total_length=x.shape[1])
        else:
            annotations, h = self.encoder(embedded)
        hidden = torch.cat((h[0], h[1]), dim=1)
        valid = torch.arange(x.shape[1])[None, :] < lengths[:, None]
        keys = self.key(annotations) if self.attention else None
        return annotations, hidden, valid, keys

    def step(self, previous, hidden, annotations, valid, keys):
        embedded = self.target_embedding(previous)
        if self.attention:
            energy = self.energy(torch.tanh(keys + self.query(hidden)[:, None, :])).squeeze(-1)
            alpha = torch.softmax(energy.masked_fill(~valid, -torch.inf), dim=1)
            context = torch.bmm(alpha[:, None, :], annotations).squeeze(1)
            embedded = torch.cat((embedded, context), dim=1)
        else:
            alpha = torch.zeros(valid.shape, dtype=hidden.dtype)
        hidden = self.decoder(embedded, hidden)
        return self.output(hidden), hidden, alpha

    def forward(self, x, lengths, target, teacher_probability=1.0, uniforms=None):
        annotations, hidden, valid, keys = self.encode(x, lengths)
        previous = torch.full((len(x),), BOS, dtype=torch.long)
        logits, chosen, alphas = [], [], []
        teacher_count, eligible_count = 0, 0
        for t in range(1, target.shape[1]):
            score, hidden, alpha = self.step(previous, hidden, annotations, valid, keys)
            prediction = score.argmax(dim=1)
            use_teacher = teacher_probability >= 1.0 or (teacher_probability > 0.0 and uniforms[t-1] < teacher_probability)
            previous = target[:, t] if use_teacher else prediction.detach()
            # Count only non-PAD targets that are used as a following step's input.
            if t < target.shape[1] - 1:
                eligible = int((target[:, t+1] != PAD).sum())
                eligible_count += eligible
                teacher_count += eligible if use_teacher else 0
            logits.append(score)
            chosen.append(previous)
            alphas.append(alpha)
        return torch.stack(logits, 1), torch.stack(chosen, 1), torch.stack(alphas, 1), teacher_count, eligible_count


def make_model(seed, route, vocabs, embedding=32, hidden=32):
    # One attention model supplies every common initial tensor. The fixed-context
    # decoder takes the identical embedding columns from its input matrix.
    torch.manual_seed(seed)
    attention_model = Translator(*vocabs, True, embedding, hidden)
    if route != 'fixed_teacher':
        return attention_model
    model = Translator(*vocabs, False, embedding, hidden)
    common = attention_model.state_dict()
    values = {}
    for name, value in model.state_dict().items():
        values[name] = common[name][:, :embedding].clone() if name == 'decoder.weight_ih' else common[name].clone()
    model.load_state_dict(values)
    return model


def teacher_probability(route, update, total):
    if route.endswith('_teacher'):
        return 1.0
    if route.endswith('_self'):
        return 0.0
    progress = update / max(1, total - 1)
    if route.endswith('_linear'):
        return max(0.1, 1.0 - 0.9 * progress)
    if route.endswith('_exponential'):
        return 0.1 ** progress
    if route.endswith('_inverse'):
        # Paper's k/(k+exp(i/k)), k=10; i is a scaled progress coordinate.
        # This starts at 10/11 and ends at 0.1, making endpoints explicit.
        return 10.0 / (10.0 + math.exp(math.log(90.0) * progress))
    raise ValueError(route)


@torch.no_grad()
def evaluate(model, rows, inverse, max_decode=40, batch_size=128):
    model.eval()
    preds = np.full((len(rows), max_decode), PAD, dtype=np.int32)
    ref_nll, free_nll = [], []
    token_counts, logprobs, eos_found = [], [], []
    for start in range(0, len(rows), batch_size):
        x, lengths, target = batch(rows, range(start, min(start + batch_size, len(rows))))
        truth = target[:, 1:]
        teacher_scores = model(x, lengths, target, 1.0)[0]
        losses = F.cross_entropy(teacher_scores.transpose(1, 2), truth, ignore_index=PAD, reduction='none')
        ref_nll.extend(losses.sum(1).tolist())
        token_counts.extend((truth != PAD).sum(1).tolist())
        annotations, hidden, valid, keys = model.encode(x, lengths)
        previous = torch.full((len(x),), BOS, dtype=torch.long)
        alive = torch.ones(len(x), dtype=torch.bool)
        logp = torch.zeros(len(x))
        free = torch.zeros(len(x))
        for t in range(max_decode):
            score, hidden, _ = model.step(previous, hidden, annotations, valid, keys)
            lp = F.log_softmax(score, dim=1)
            previous = score.argmax(dim=1)
            preds[start:start+len(x), t] = previous.numpy()
            logp += lp.gather(1, previous[:, None]).squeeze(1) * alive
            alive &= previous != EOS
            if t < truth.shape[1]:
                free += F.cross_entropy(score, truth[:, t], ignore_index=PAD, reduction='none')
        free_nll.extend(free.tolist())
        logprobs.extend(logp.tolist())
        eos_found.extend((~alive).tolist())
    refs = [score_tokens(ids_to_words(row['y'][1:], inverse)) for row in rows]
    hypotheses = [score_tokens(ids_to_words(row, inverse)) for row in preds]
    scores = np.array([sentence_bleu1(r, h) for r, h in zip(refs, hypotheses)])
    lengths = np.array([len(h) for h in hypotheses])
    ref_lengths = np.array([len(r) for r in refs])
    token_counts, ref_nll, free_nll = map(np.asarray, [token_counts, ref_nll, free_nll])
    metrics = {'bleu1': float(scores.mean()), 'tf_token_ce': float(ref_nll.sum()/token_counts.sum()),
               'tf_sentence_ce': float(np.mean(ref_nll/token_counts)),
               'free_sentence_ce': float(np.mean(free_nll/token_counts)),
               'eos_fraction': float(np.mean(eos_found)),
               'candidate_scoring_length': float(lengths.mean()), 'reference_scoring_length': float(ref_lengths.mean()),
               'exact_id_sentence_fraction': float(np.mean([ids_to_words(p, inverse) == ids_to_words(r['y'][1:], inverse)
                                                            for p, r in zip(preds, rows)]))}
    arrays = {'predictions': preds, 'sentence_bleu1': scores, 'tf_nll': ref_nll,
              'free_nll': free_nll, 'target_token_counts': token_counts,
              'sequence_log_probability': np.asarray(logprobs), 'eos_found': np.asarray(eos_found),
              'scoring_lengths': lengths, 'reference_scoring_lengths': ref_lengths}
    return metrics, arrays


def save_data_analysis(dictionaries, splits, destination):
    info = {'vocabulary': {lang: len(dictionaries['word2int_'+lang]) for lang in ['en', 'cn']}, 'splits': {}}
    arrays = {}
    for name, rows in splits.items():
        x, lengths, y = batch(rows, range(len(rows)))
        arrays[name+'_x'] = x.numpy(); arrays[name+'_y'] = y.numpy(); arrays[name+'_lengths'] = lengths.numpy()
        info['splits'][name] = {'count': len(rows), 'source_length_with_specials': [int(lengths.min()), int(lengths.max())],
                              'target_length_with_specials': [min(len(r['y']) for r in rows), max(len(r['y']) for r in rows)],
                              'source_unk_tokens': sum(r['x'].count(UNK) for r in rows),
                              'target_unk_tokens': sum(r['y'].count(UNK) for r in rows),
                              'source_tokens': sum(len(r['x'])-2 for r in rows),
                              'target_tokens': sum(len(r['y'])-2 for r in rows)}
    overlaps = {}
    for a, b in [('training','validation'),('training','testing'),('validation','testing')]:
        source_a = {tuple(r['source']) for r in splits[a]}; source_b = {tuple(r['source']) for r in splits[b]}
        pair_a = {(tuple(r['source']),tuple(r['target'])) for r in splits[a]}
        pair_b = {(tuple(r['source']),tuple(r['target'])) for r in splits[b]}
        overlaps[a+'_'+b] = {'exact_pairs': len(pair_a & pair_b), 'distinct_source_sentences': len(source_a & source_b)}
    info['overlap'] = overlaps
    for lang, key in [('en','source'),('cn','target')]:
        train_words = {w for r in splits['training'] for w in r[key]}
        info['vocabulary'][lang+'_entries_absent_from_training'] = sum(w not in train_words for w in dictionaries['word2int_'+lang] if not w.startswith('<'))
    np.savez_compressed(destination/'data.npz', **arrays)
    write_json(destination/'data-analysis.json', info)
    return info


def train_run(seed, route, epochs=8, batch_size=128, limit=None, destination=OUT, embedding=32, hidden=32):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1) if torch.get_num_interop_threads() != 1 else None
    dictionaries, splits = read_data()
    train_rows = splits['training'] if limit is None else splits['training'][:limit]
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    run_dir = destination/f'{route}-s{seed}'; run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir/'result.json').exists():
        raise FileExistsError('Run already completed: '+str(run_dir))
    vocabs = [len(dictionaries['word2int_'+lang]) for lang in ['en', 'cn']]
    model = make_model(seed, route, vocabs, embedding, hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, betas=(0.9,0.999), eps=1e-8)
    rng = np.random.default_rng(seed+1000)
    orders = np.stack([rng.permutation(len(train_rows)) for _ in range(epochs)]).astype(np.int32)
    steps_per_epoch = math.ceil(len(train_rows)/batch_size)
    total_steps = steps_per_epoch*epochs
    coins = np.random.default_rng(seed+2000).random((total_steps, 50), dtype=np.float32)
    probabilities = np.array([teacher_probability(route, i, total_steps) for i in range(total_steps)])
    np.savez_compressed(run_dir/'tape.npz', orders=orders, uniforms=coins, teacher_probability=probabilities)
    np.savez_compressed(run_dir/'epoch-00.npz', **saved_state(model))
    history, statistics = [], []
    dev_metrics, dev_arrays = evaluate(model, splits['validation'], dictionaries['int2word_cn'])
    np.savez_compressed(run_dir/'dev-epoch-00.npz', **dev_arrays)
    history.append({'epoch':0,'updates':0,**dev_metrics})
    selected_epoch, best_bleu = 0, dev_metrics['bleu1']
    started = time.perf_counter(); update = 0
    for epoch in range(epochs):
        model.train()
        for offset in range(0, len(train_rows), batch_size):
            indices = orders[epoch, offset:offset+batch_size]
            x, lengths, y = batch(train_rows, indices)
            before = saved_state(model) if update == 0 else None
            optimizer.zero_grad(set_to_none=True)
            logits, chosen, alpha, tc, ec = model(x, lengths, y, probabilities[update], coins[update])
            loss = F.cross_entropy(logits.transpose(1,2), y[:,1:], ignore_index=PAD)
            loss.backward()
            raw = {k:p.grad.detach().numpy().copy() for k,p in model.named_parameters()} if update == 0 else None
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            clipped = {k:p.grad.detach().numpy().copy() for k,p in model.named_parameters()} if update == 0 else None
            optimizer.step()
            statistics.append([float(loss.detach()), float(norm), min(1.0,1.0/(float(norm)+1e-6)), probabilities[update],tc,ec])
            if update == 0:
                audit = {'indices':indices, 'x':x.numpy(),'source_lengths':lengths.numpy(),'y':y.numpy(),
                         'uniforms':coins[update], 'logits':logits.detach().numpy(),'feedback_ids':chosen.numpy(),
                         'attention':alpha.detach().numpy(), 'loss':np.array(float(loss.detach())),
                         'raw_norm':np.array(float(norm))}
                for prefix, state in [('before',before),('raw_grad',raw),('clipped_grad',clipped),('after',saved_state(model))]:
                    audit.update({prefix+'__'+k:v for k,v in state.items()})
                for name,p in model.named_parameters():
                    audit['adam_m__'+name]=optimizer.state[p]['exp_avg'].numpy().copy()
                    audit['adam_v__'+name]=optimizer.state[p]['exp_avg_sq'].numpy().copy()
                np.savez_compressed(run_dir/'first-update.npz',**audit)
            update += 1
        np.savez_compressed(run_dir/f'epoch-{epoch+1:02d}.npz', **saved_state(model))
        dev_metrics, dev_arrays = evaluate(model, splits['validation'], dictionaries['int2word_cn'])
        np.savez_compressed(run_dir/f'dev-epoch-{epoch+1:02d}.npz', **dev_arrays)
        history.append({'epoch':epoch+1,'updates':update,**dev_metrics})
        if dev_metrics['bleu1'] > best_bleu:
            selected_epoch,best_bleu=epoch+1,dev_metrics['bleu1']
        write_json(run_dir/'history.json',history)
        print(json.dumps({'run':run_dir.name,'epoch':epoch+1,'updates':update,'elapsed':round(time.perf_counter()-started,2),**dev_metrics}),flush=True)
    moments={}
    for name,p in model.named_parameters():
        moments['m__'+name]=optimizer.state[p]['exp_avg'].numpy().copy()
        moments['v__'+name]=optimizer.state[p]['exp_avg_sq'].numpy().copy()
    np.savez_compressed(run_dir/'training.npz',steps=np.asarray(statistics),**moments)
    evaluations={}
    for label,epoch in [('selected',selected_epoch),('final',epochs)]:
        load_state(model,run_dir/f'epoch-{epoch:02d}.npz')
        np.savez_compressed(run_dir/(label+'.npz'),**saved_state(model))
        evaluations[label]={}
        for split in ['validation','testing']:
            metrics,arrays=evaluate(model,splits[split],dictionaries['int2word_cn'])
            np.savez_compressed(run_dir/f'{label}-{split}.npz',**arrays)
            evaluations[label][split]=metrics
    result={'seed':seed,'route':route,'parameter_count':sum(p.numel() for p in model.parameters()),
            'train_count':len(train_rows),'dev_count':len(splits['validation']),'test_count':len(splits['testing']),
            'epochs':epochs,'batch_size':batch_size,'updates':update,'embedding':embedding,'encoder_hidden_per_direction':hidden,
            'selected_epoch':selected_epoch,'selection':'strict highest validation mean sentence BLEU-1; earliest tie, includes epoch 0',
            'history':history,'evaluations':evaluations,'elapsed_seconds':time.perf_counter()-started,
            'save_scope':'All epoch weights, all dev predictions, paired full orders and teacher coins; all step loss/norm/counts; complete first update; final Adam moments; selected/final dev and test predictions.'}
    write_json(run_dir/'result.json',result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=17); parser.add_argument('--route',choices=ROUTES)
    parser.add_argument('--epochs',type=int,default=8); parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--limit',type=int); parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--data-analysis',action='store_true')
    args=parser.parse_args()
    if args.data_analysis:
        args.out.mkdir(parents=True,exist_ok=True)
        dictionaries,splits=read_data();print(json.dumps(save_data_analysis(dictionaries,splits,args.out),ensure_ascii=False))
    else:
        routes=[args.route] if args.route else ROUTES
        for route in routes:
            train_run(args.seed,route,args.epochs,args.batch_size,args.limit,args.out)


if __name__=='__main__':
    main()
