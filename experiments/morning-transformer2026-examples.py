"""2026 HW4: real pixel-sequence examples and a reproducible GPT-2 training run.
Run at the project root:
python experiments/morning-transformer2026-examples.py --epochs 50 --threads 2
Saved source data: datasets/morning-transformer2026-pokemon/data.json
"""
from pathlib import Path
from typing import List, Tuple, Union
from collections import Counter
import argparse, ast, copy, json, math, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import transformers
from transformers import AutoModelForCausalLM, GPT2Config, LlamaConfig, MistralConfig, set_seed

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / 'sources/code/morning-transformer2026-hw4.ipynb'
DATA = ROOT / 'datasets/morning-transformer2026-pokemon/data.json'

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def definition(source, name, ns):
    node = next(n for n in ast.parse(source).body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(NB) + ':' + name, 'exec'), ns)
    return ns[name]

def official_parts(nb, colors):
    ns = dict(List=List, Tuple=Tuple, Union=Union, torch=torch, Dataset=Dataset,
              Image=Image, np=np, GPT2Config=GPT2Config, num_classes=colors)
    dataset_class = definition(''.join(nb['cells'][17]['source']), 'PixelSequenceDataset', ns)
    pixel_to_image = definition(''.join(nb['cells'][21]['source']), 'pixel_to_image', ns)
    exec(''.join(nb['cells'][26]['source']), ns)
    return dataset_class, pixel_to_image, ns['config']

def stats(pred, truth):
    match = pred.eq(truth)
    foreground = truth.ne(0)
    return {
        'tokens': truth.numel(),
        'correct': int(match.sum()),
        'pixel_accuracy': float(match.float().mean()),
        'foreground_tokens': int(foreground.sum()),
        'foreground_correct': int((match & foreground).sum()),
        'foreground_accuracy': float(match[foreground].float().mean()),
        'generated_nonwhite_fraction': float(pred.ne(0).float().mean()),
        'exact_images': int(match.all(dim=1).sum()),
    }

def mechanics(data, nb, dataset_class, pixel_to_image, config):
    set_seed(0)
    model = AutoModelForCausalLM.from_config(copy.deepcopy(config)).eval()
    train_rows = [r['pixel_color'] for r in data['train']]
    dev_rows = [r['pixel_color'] for r in data['dev']]
    test_rows = [r['pixel_color'] for r in data['test']]
    tx, ty = dataset_class(train_rows, 'train')[0]
    vx, vy = dataset_class(dev_rows, 'dev')[0]
    test = dataset_class(test_rows, 'test')[0]
    # A copy makes the visualization function's append visible without changing source rows.
    image_input = test_rows[0].copy()
    before_length = len(image_input)
    pixel_to_image(image_input, data['colormap'])
    full = torch.tensor(train_rows[:2])
    changed = full.clone()
    changed[:, 240:] = (changed[:, 240:] + 1) % len(data['colormap'])
    with torch.no_grad():
        all_logits = model(full, attention_mask=torch.ones_like(full)).logits
        changed_logits = model(changed, attention_mask=torch.ones_like(changed)).logits
        manual_logits = model(full[:, :-1]).logits
        manual_loss = nn.functional.cross_entropy(
            manual_logits.reshape(-1, config.vocab_size), full[:, 1:].reshape(-1))
        builtin_loss = model(full, labels=full).loss
        # Already-shifted targets get shifted again by this API.
        double_shift_loss = model(full[:, :-1], labels=full[:, 1:]).loss
    parameter_groups = {
        'token_embedding': model.transformer.wte.weight.numel(),
        'position_embedding': model.transformer.wpe.weight.numel(),
        'two_blocks': sum(p.numel() for p in model.transformer.h.parameters()),
        'final_layer_norm': sum(p.numel() for p in model.transformer.ln_f.parameters()),
    }
    architectures = []
    for cls in [LlamaConfig, MistralConfig]:
        kwargs = dict(vocab_size=len(data['colormap']), hidden_size=64,
                      intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2,
                      max_position_embeddings=400,
                      pad_token_id=None, bos_token_id=None, eos_token_id=None)
        if cls is MistralConfig:
            kwargs['sliding_window'] = 400
        other = AutoModelForCausalLM.from_config(cls(**kwargs)).eval()
        prefix = torch.tensor([dev_rows[0][:240]])
        with torch.no_grad():
            output = other(prefix).logits
            generated = other.generate(prefix, attention_mask=torch.ones_like(prefix),
                                       max_new_tokens=2, do_sample=False)
        architectures.append({
            'config': cls.__name__, 'parameters': sum(p.numel() for p in other.parameters()),
            'input_shape': list(prefix.shape), 'logits_shape': list(output.shape),
            'generated_shape': list(generated.shape),
            'prefix_preserved': bool(torch.equal(generated[:, :240], prefix)),
            'eos_token_id': other.config.eos_token_id,
            'num_key_value_heads': other.config.num_key_value_heads,
        })
    counts = Counter(x for r in train_rows for x in r[1:])
    majority, majority_count = counts.most_common(1)[0]
    target = torch.tensor(dev_rows)[:, 240:]
    all_white = torch.full_like(target, majority)
    result = {
        'source_cells': [17, 19, 21, 26, 28, 31, 33, 35, 37, 38],
        'data': {
            'counts': {s: len(data[s]) for s in ['train', 'dev', 'test']},
            'sequence_lengths': {s: sorted({len(r['pixel_color']) for r in data[s]})
                                 for s in ['train', 'dev', 'test']},
            'colors': len(data['colormap']),
            'colormap_examples': {str(i): data['colormap'][i] for i in [0,1,2,44,99,166]},
            'first_train_id': data['train'][0]['id'],
            'first_train_input_tokens_20_29': tx[20:30].tolist(),
            'first_train_target_tokens_20_29': ty[20:30].tolist(),
            'train_input_shape': list(tx.shape), 'train_target_shape': list(ty.shape),
            'dev_input_shape': list(vx.shape), 'dev_target_shape': list(vy.shape),
            'test_input_shape': list(test.shape),
            'visualization_list_lengths': [before_length, len(image_input)],
        },
        'model': {
            'class': type(model).__name__, 'parameters': sum(p.numel() for p in model.parameters()),
            'parameter_groups': parameter_groups,
            'embeddings_tied': model.get_input_embeddings().weight is model.get_output_embeddings().weight,
            'n_ctx_extra': getattr(config, 'n_ctx', None), 'n_positions': config.n_positions,
            'full_input_shape': list(full.shape), 'logits_shape': list(all_logits.shape),
            'prefix_logits_max_difference_after_future_change':
                float((all_logits[:, :240] - changed_logits[:, :240]).abs().max()),
            'later_logits_max_difference_after_future_change':
                float((all_logits[:, 240:] - changed_logits[:, 240:]).abs().max()),
            'manual_shift_loss': float(manual_loss),
            'builtin_shift_loss': float(builtin_loss),
            'shift_loss_abs_difference': abs(float(manual_loss - builtin_loss)),
            'double_shift_loss': float(double_shift_loss),
        },
        'architecture_examples': architectures,
        'majority_baseline': {
            'token': majority, 'color': data['colormap'][majority],
            'training_target_count': majority_count,
            'training_target_total': sum(counts.values()),
            'training_fraction': majority_count / sum(counts.values()),
            'dev_suffix': stats(all_white, target),
        },
        'hand_examples': {
            'two_batch_loss_means': [2.0, 6.0], 'batch_sizes': [16,8],
            'mean_of_batch_means': 4.0, 'token_weighted_mean': (2*16+6*8)/24,
            'fid_one_dimension': {'real_mean': 1, 'real_std': 1, 'generated_mean': 2,
                                  'generated_std': 2, 'distance': (1-2)**2+(1-2)**2},
            'pdr_example': {'accepted_images': 68, 'all_images': 80, 'rate': 68/80},
            'baseline_examples': [
                {'fid': 85, 'pdr': .1, 'passed': 'simple'},
                {'fid': 79, 'pdr': .49, 'passed': 'simple'},
                {'fid': 72, 'pdr': .84, 'passed': 'medium'},
                {'fid': 73, 'pdr': .85, 'passed': 'strong'},
            ],
        },
    }
    assert result['model']['prefix_logits_max_difference_after_future_change'] < 1e-6
    assert result['model']['shift_loss_abs_difference'] < 1e-5
    return result

@torch.no_grad()
def evaluate(model, rows, batch_size):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    generated_all, teacher_all = [], []
    truth_all = torch.tensor([r['pixel_color'] for r in rows], dtype=torch.long)
    for start in range(0, len(rows), batch_size):
        full = truth_all[start:start+batch_size]
        logits = model(full[:, :-1]).logits
        summed = nn.functional.cross_entropy(logits.reshape(-1, model.config.vocab_size),
                                             full[:, 1:].reshape(-1), reduction='sum')
        total_loss += float(summed)
        total_tokens += full[:, 1:].numel()
        teacher_all.append(logits[:, 239:399].argmax(-1))
        prefix = full[:, :240]
        output = model.generate(prefix, attention_mask=torch.ones_like(prefix),
                                max_length=400, do_sample=False)
        generated_all.append(output)
    generated = torch.cat(generated_all)
    teacher = torch.cat(teacher_all)
    truth = truth_all[:, 240:]
    return {
        'next_pixel_loss': total_loss/total_tokens,
        'teacher_forced_suffix': stats(teacher, truth),
        'generated_suffix': stats(generated[:, 240:], truth),
        'prefix_preserved': bool(torch.equal(generated[:, :240], truth_all[:, :240])),
        'shape': list(generated.shape),
    }, generated.tolist()

@torch.no_grad()
def generate_test(model, rows, batch_size):
    model.eval()
    result = []
    for start in range(0,len(rows),batch_size):
        prefix = torch.tensor([r['pixel_color'] for r in rows[start:start+batch_size]])
        output = model.generate(prefix, attention_mask=torch.ones_like(prefix),
                                max_length=400, do_sample=False)
        assert torch.equal(output[:, :240], prefix)
        result.extend(output.tolist())
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--train-images', type=int, default=632)
    parser.add_argument('--dev-images', type=int, default=80)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = ROOT / 'experiments/output/morning-transformer2026'
    out.mkdir(parents=True,exist_ok=True)
    data = json.loads(DATA.read_text(encoding='utf-8'))
    nb = json.loads(NB.read_text(encoding='utf-8'))
    dataset_class, pixel_to_image, config = official_parts(nb, len(data['colormap']))
    results = {'environment': {'torch':torch.__version__, 'transformers':transformers.__version__,
                              'device':'cpu', 'threads':args.threads}}
    results['mechanics'] = mechanics(data, nb, dataset_class, pixel_to_image, config)
    dump(out/'mechanics.json', results['mechanics'])
    print(json.dumps({'phase':'mechanics','parameters':results['mechanics']['model']['parameters'],
                      'majority':results['mechanics']['majority_baseline']},ensure_ascii=False),flush=True)
    set_seed(0)
    train_rows = data['train'][:args.train_images]
    dev_rows = data['dev'][:args.dev_images]
    train_dataset = dataset_class([r['pixel_color'] for r in train_rows], 'train')
    loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    model = AutoModelForCausalLM.from_config(copy.deepcopy(config))
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.1)
    criterion = nn.CrossEntropyLoss()
    results['training'] = {
        'seed':0,'train_ids':[r['id'] for r in train_rows], 'dev_ids':[r['id'] for r in dev_rows],
        'epochs':args.epochs,'batch_size':16,'learning_rate':.001,'weight_decay':.1,
        'config':model.config.to_dict(),'history':[],'snapshots':[],
        'checkpoint_selection':'lowest mean training batch loss, matching official cell35',
        'evaluation_epochs':sorted({0,1,5,10,20,30,args.epochs})}
    initial, predictions = evaluate(model,dev_rows,16)
    dump(out/'dev-epoch-000.json',{'epoch':0,'ids':[r['id'] for r in dev_rows],
                                  'metrics':initial,'sequences':predictions})
    results['training']['snapshots'].append({'epoch':0,**initial})
    best_loss, best_epoch = float('inf'),0
    start_time = time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train()
        loss_sum_batches, weighted_loss, token_count = 0.,0.,0
        for input_ids, labels in loader:
            optimizer.zero_grad()
            logits = model(input_ids=input_ids).logits
            loss = criterion(logits.reshape(-1,config.vocab_size),labels.reshape(-1))
            loss.backward()
            optimizer.step()
            loss_sum_batches += float(loss.detach())
            weighted_loss += float(loss.detach()) * labels.numel()
            token_count += labels.numel()
        average = loss_sum_batches/len(loader)
        row={'epoch':epoch,'mean_batch_loss':average,'token_weighted_loss':weighted_loss/token_count,
             'updates':epoch*len(loader),'target_tokens':token_count,
             'elapsed_seconds':time.perf_counter()-start_time}
        if average < best_loss:
            best_loss,best_epoch=average,epoch
            torch.save({'epoch':epoch,'model_state_dict':model.state_dict(),
                        'optimizer_state_dict':optimizer.state_dict(),'loss':average,
                        'config':model.config.to_dict(),'seed':0},out/'best-model.pt')
        if epoch in results['training']['evaluation_epochs']:
            metrics,predictions=evaluate(model,dev_rows,16)
            dump(out/f'dev-epoch-{epoch:03}.json',{'epoch':epoch,'ids':[r['id'] for r in dev_rows],
                                                'metrics':metrics,'sequences':predictions})
            results['training']['snapshots'].append({'epoch':epoch,**metrics})
            row['dev']=metrics
        results['training']['history'].append(row)
        dump(out/'training-progress.json',results['training'])
        print(json.dumps(row),flush=True)
    checkpoint=torch.load(out/'best-model.pt',weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    best_metrics,best_predictions=evaluate(model,dev_rows,16)
    dump(out/'dev-best.json',{'epoch':best_epoch,'ids':[r['id'] for r in dev_rows],
                              'metrics':best_metrics,'sequences':best_predictions})
    test_predictions=generate_test(model,data['test'],16)
    output=out/'reconstructed_results.txt'
    output.write_text('\n'.join(' '.join(map(str,row)) for row in test_predictions)+'\n',encoding='utf-8')
    results['training']['best_epoch']=best_epoch
    results['training']['best_train_loss']=best_loss
    results['training']['best_dev']=best_metrics
    results['training']['elapsed_seconds']=time.perf_counter()-start_time
    results['test_output']={'path':output.relative_to(ROOT).as_posix(),'lines':len(test_predictions),
        'lengths':sorted({len(row) for row in test_predictions}),
        'minimum_token':min(min(row) for row in test_predictions),
        'maximum_token':max(max(row) for row in test_predictions),
        'prefixes_preserved':all(row[:240]==source['pixel_color']
                                 for row,source in zip(test_predictions,data['test'])),
        'ids':[r['id'] for r in data['test']]}
    dump(out/'results.json',results)
    print(json.dumps({'phase':'complete','best_epoch':best_epoch,'best_dev':best_metrics,
                      'test_output':{k:v for k,v in results['test_output'].items() if k!='ids'},
                      'elapsed_seconds':results['training']['elapsed_seconds']}),flush=True)

if __name__=='__main__':
    main()
