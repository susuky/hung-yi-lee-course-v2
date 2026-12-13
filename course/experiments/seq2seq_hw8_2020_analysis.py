"""Read saved HW8 models/predictions and produce teaching analyses; zero updates."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
from seq2seq_hw8_2020 import (
    ROOT, OUT, ROUTES, read_data, ids_to_words, score_tokens, sentence_bleu1,
    make_model, load_state, batch, write_json, BOS, EOS)
from seq2seq_hw8_2020_decode import beam_decode

SEEDS = [17,29,43]
AN = OUT/'analysis'

def stats(values):
    a=np.asarray(values,dtype=float)
    return {'mean':float(a.mean()),'sample_sd':float(a.std(ddof=1)),
            'values':a.tolist()}

def trimmed_ids(values):
    out=[]
    for v in values:
        out.append(int(v))
        if int(v)==EOS:break
    return out

@torch.no_grad()
def trace_sequence(model,row,ids):
    x,lens,_=batch([row],[0])
    ann,hidden,valid,keys=model.encode(x,lens)
    prev=torch.tensor([BOS])
    logs,alpha,hidden_values=[],[],[]
    for token in trimmed_ids(ids):
        logits,hidden,a=model.step(prev,hidden,ann,valid,keys)
        lp=F.log_softmax(logits,dim=1)
        logs.append(float(lp[0,token]))
        alpha.append(a[0].numpy().copy())
        hidden_values.append(hidden[0].numpy().copy())
        prev=torch.tensor([token])
    return {'tokens':np.array(trimmed_ids(ids)), 'token_logp':np.array(logs),
            'cumulative_logp':np.cumsum(logs),'attention':np.array(alpha),
            'hidden':np.array(hidden_values)}

def main():
    torch.set_num_threads(1)
    AN.mkdir(parents=True,exist_ok=True)
    dictionaries,splits=read_data()
    inverse=dictionaries['int2word_cn']
    results=[json.loads((OUT/f'{route}-s{seed}'/'result.json').read_text(encoding='utf-8'))
             for route in ROUTES for seed in SEEDS]
    summary={'models':len(results),'updates':sum(r['updates']for r in results),
             'routes':{},'seed_order':SEEDS,'raw_reference':{},'length_groups':{},
             'training_exposure':{},'beam':{},'fixed_cases':[]}
    arrays={}
    for route in ROUTES:
        runs=[r for r in results if r['route']==route]
        group={'parameters':runs[0]['parameter_count'],
               'selected_epochs':[r['selected_epoch']for r in runs],
               'validation':{},'testing':{}}
        for split in ['validation','testing']:
            for key in runs[0]['evaluations']['selected'][split]:
                group[split][key]=stats([r['evaluations']['selected'][split][key]for r in runs])
        summary['routes'][route]=group
        summary['raw_reference'][route]={}
        summary['training_exposure'][route]=[]
        for split in ['validation','testing']:
            raw=[]
            for seed in SEEDS:
                z=np.load(OUT/f'{route}-s{seed}'/f'selected-{split}.npz')
                candidates=[score_tokens(ids_to_words(p,inverse))for p in z['predictions']]
                values=np.array([sentence_bleu1(score_tokens(row['target']),c)
                                 for row,c in zip(splits[split],candidates)])
                arrays[f'raw_bleu__{route}__s{seed}__{split}']=values
                raw.append(float(values.mean()))
            summary['raw_reference'][route][split]=stats(raw)
        for seed in SEEDS:
            z=np.load(OUT/f'{route}-s{seed}'/'training.npz')
            step=z['steps']
            summary['training_exposure'][route].append({
                'seed':seed,'mean_scheduled_probability':float(step[:,3].mean()),
                'actual_teacher_tokens':int(step[:,4].sum()),
                'eligible_tokens':int(step[:,5].sum()),
                'actual_teacher_fraction':float(step[:,4].sum()/step[:,5].sum()),
                'clip_fraction':float(np.mean(step[:,1]>1)),
                'first_loss':float(step[0,0]),'last_loss':float(step[-1,0])})
        arrays[f'history__{route}']=np.array([
            [[h[k]for k in ['bleu1','tf_sentence_ce','free_sentence_ce',
                            'candidate_scoring_length']] for h in r['history']]
            for r in runs])

    for split in ['validation','testing']:
        lengths=np.array([len(row['x'])-2 for row in splits[split]])
        groups=[('2–6 tokens',lengths<=6),
                ('7–10 tokens',(lengths>=7)&(lengths<=10)),
                ('11+ tokens',lengths>=11)]
        summary['length_groups'][split]=[]
        for label,mask in groups:
            record={'label':label,'count':int(mask.sum()),'routes':{}}
            for route in ['fixed_teacher','attention_teacher']:
                values=[]
                for seed in SEEDS:
                    z=np.load(OUT/f'{route}-s{seed}'/f'selected-{split}.npz')
                    values.append(float(z['sentence_bleu1'][mask].mean()))
                record['routes'][route]=stats(values)
            summary['length_groups'][split].append(record)

    for index in [0,1,2]:
        row=splits['validation'][index]
        record={'split':'validation','index':index,'seed':17,
                'source':' '.join(row['source']),'raw_reference':' '.join(row['target']),
                'mapped_reference':' '.join(ids_to_words(row['y'][1:],inverse)),
                'predictions':{}}
        for route in ROUTES:
            z=np.load(OUT/f'{route}-s17'/'selected-validation.npz')
            record['predictions'][route]={
                'words':ids_to_words(z['predictions'][index],inverse),
                'bleu1':float(z['sentence_bleu1'][index])}
        summary['fixed_cases'].append(record)

    beam_runs=[json.loads((OUT/'beam'/f'seed-{seed}.json').read_text(encoding='utf-8'))
               for seed in SEEDS]
    for split in ['validation','testing']:
        summary['beam'][split]={}
        for width in [1,2,4,8]:
            keys=['bleu1','raw_reference_bleu1','mean_scoring_length',
                  'mean_sequence_log_probability','elapsed_seconds']
            summary['beam'][split][str(width)]={
                key:stats([r['splits'][split][str(width)][key]for r in beam_runs])
                for key in keys}
    summary['beam']['selected_widths']=[r['selected_width']for r in beam_runs]

    # Pick the earliest dev example satisfying a declared, inspectable rule.
    # No test sentence is used to choose the teaching example.
    z1=np.load(OUT/'beam/validation-s17-k1.npz')
    z8=np.load(OUT/'beam/validation-s17-k8.npz')
    eligible=[]
    for i,row in enumerate(splits['validation']):
        a=ids_to_words(z1['all_sequences'][i,0],inverse)
        b=ids_to_words(z8['all_sequences'][i,0],inverse)
        clean=3 not in row['y'] and '<UNK>'not in a and '<UNK>'not in b
        if (clean and len(score_tokens(b))<len(score_tokens(a))
            and z8['sentence_bleu1'][i]<z1['sentence_bleu1'][i]
            and z8['all_log_probability'][i,0]>z1['all_log_probability'][i,0]):
            eligible.append(i)
    index=eligible[0]
    row=splits['validation'][index]
    model=make_model(17,'attention_teacher',[3922,3805]).eval()
    load_state(model,OUT/'attention_teacher-s17/selected.npz')
    examples={'selection_rule':'earliest dev row, no UNK in reference or either prediction; K8 shorter, higher model log probability and lower sentence BLEU1 than K1',
              'eligible_indices':eligible,'index':index,'split':'validation','seed':17,
              'source':' '.join(row['source']),'reference':' '.join(row['target']),
              'alternatives':{}}
    for width,z in [(1,z1),(8,z8)]:
        seq=z['all_sequences'][index,0]
        trace=trace_sequence(model,row,seq)
        for key,value in trace.items():arrays[f'beam_case__k{width}__{key}']=value
        examples['alternatives'][str(width)]={
            'words':ids_to_words(seq,inverse),
            'bleu1':float(z['sentence_bleu1'][index]),
            'saved_log_probability':float(z['all_log_probability'][index,0]),
            'single_sentence_recomputed_log_probability':float(trace['token_logp'].sum()),
            'token_logp':trace['token_logp'].tolist(),
            'cumulative_logp':trace['cumulative_logp'].tolist()}
    x,lens,_=batch([row],[0])
    _,trace=beam_decode(model,x,lens,8,capture=True)
    for key in ['parents','tokens','scores','finished']:
        arrays['beam_case__search_'+key]=np.stack([t[key][0]for t in trace])
    summary['beam_case']=examples

    # Fixed first dev example: retain the full generated-history attention.
    attention_cases=[]
    for route in ['attention_teacher','attention_linear','attention_self']:
        r=next(r for r in results if r['seed']==17 and r['route']==route)
        m=make_model(17,route,[3922,3805]).eval()
        load_state(m,OUT/f'{route}-s17/selected.npz')
        prediction=np.load(OUT/f'{route}-s17/selected-validation.npz')['predictions'][0]
        trace=trace_sequence(m,splits['validation'][0],prediction)
        for key,value in trace.items():arrays[f'attention_case__{route}__{key}']=value
        attention_cases.append({'route':route,'index':0,'split':'validation','seed':17,
            'source_tokens':['<BOS>']+splits['validation'][0]['source']+['<EOS>'],
            'predicted_tokens':[inverse[str(v)]for v in trace['tokens']],
            'max_row_sum_error':float(np.max(np.abs(trace['attention'].sum(1)-1)))})
    summary['attention_cases']=attention_cases
    np.savez_compressed(AN/'analysis-arrays.npz',**arrays)
    write_json(AN/'results.json',summary)
    print(json.dumps({'models':len(results),'updates':summary['updates'],
        'beam_case':summary['beam_case'],'route_test_bleu':{
            k:v['testing']['bleu1']for k,v in summary['routes'].items()}},
        ensure_ascii=False,indent=2))

if __name__=='__main__':main()
