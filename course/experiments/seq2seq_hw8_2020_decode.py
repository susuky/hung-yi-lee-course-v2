"""Batched global beam search and the HW8 prediction-file entry point."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from seq2seq_hw8_2020 import (OUT, DATA, PAD, BOS, EOS, UNK, make_model, load_state,
                             read_data, batch, ids_to_words, score_tokens,
                             sentence_bleu1, write_json)


@torch.no_grad()
def beam_decode(model, x, lengths, width=4, max_tokens=40, capture=False):
    """Keep K total prefixes. Finished prefixes occupy a slot without new cost.

    A finished prefix can only carry its existing score forward. The extra EOS
    written in the rectangular array is storage padding, not a second model
    probability. Every reported sequence is trimmed at the first EOS.
    """
    model.eval()
    annotations, initial, valid, keys = model.encode(x, lengths)
    n, source_t, dim = annotations.shape
    vocabulary = model.output.out_features
    annotations = annotations[:, None].expand(n,width,source_t,dim).reshape(n*width,source_t,dim)
    valid = valid[:,None].expand(n,width,source_t).reshape(n*width,source_t)
    if keys is not None:
        keys = keys[:,None].expand(n,width,source_t,keys.shape[-1]).reshape(n*width,source_t,keys.shape[-1])
    hidden = initial[:,None].expand(n,width,dim).clone()
    previous = torch.full((n,width),BOS,dtype=torch.long)
    scores = torch.full((n,width),-torch.inf); scores[:,0]=0.0
    done = torch.zeros((n,width),dtype=torch.bool)
    seq = torch.full((n,width,max_tokens),PAD,dtype=torch.long)
    token_counts = torch.zeros((n,width),dtype=torch.long)
    trace=[]
    for t in range(max_tokens):
        logits, proposed_hidden, alpha=model.step(previous.reshape(-1),hidden.reshape(-1,dim),annotations,valid,keys)
        logp=F.log_softmax(logits,dim=1).reshape(n,width,vocabulary)
        # Carry completed hypotheses at their original log probability.
        logp[done] = -torch.inf
        logp[:,:,EOS] = torch.where(done,torch.zeros_like(scores),logp[:,:,EOS])
        candidates=scores[:,:,None]+logp
        new_scores, flat_indices=torch.topk(candidates.reshape(n,-1),width,dim=1,sorted=True)
        parents=flat_indices//vocabulary; tokens=flat_indices%vocabulary
        parent_done=done.gather(1,parents)
        old_hidden=hidden
        proposed_hidden=proposed_hidden.reshape(n,width,dim)
        proposed_hidden=torch.where(done[:,:,None],old_hidden,proposed_hidden)
        hidden=proposed_hidden.gather(1,parents[:,:,None].expand(n,width,dim))
        seq=seq.gather(1,parents[:,:,None].expand(n,width,max_tokens))
        seq[:,:,t]=tokens
        token_counts=token_counts.gather(1,parents)+(~parent_done).long()
        done=parent_done|(tokens==EOS)
        if capture:
            trace.append({'step':t+1,'parents':parents.numpy().copy(),'tokens':tokens.numpy().copy(),
                          'scores':new_scores.numpy().copy(),'finished':done.numpy().copy()})
        previous,scores=tokens,new_scores
        if bool(done.all()):
            break
    return {'all_sequences':seq.numpy(),'all_log_probability':scores.numpy(),
            'all_token_counts':token_counts.numpy(),'all_finished':done.numpy()},trace


def score_predictions(predictions, rows, inverse):
    refs=[score_tokens(ids_to_words(row['y'][1:],inverse)) for row in rows]
    candidates=[score_tokens(ids_to_words(row,inverse)) for row in predictions]
    values=np.array([sentence_bleu1(r,c) for r,c in zip(refs,candidates)])
    raw_refs=[score_tokens(row['target']) for row in rows]
    raw_values=np.array([sentence_bleu1(r,c) for r,c in zip(raw_refs,candidates)])
    return {'bleu1':float(values.mean()),'raw_reference_bleu1':float(raw_values.mean()),
            'mean_scoring_length':float(np.mean([len(c) for c in candidates])),
            'mean_reference_scoring_length':float(np.mean([len(r) for r in refs])),
            'eos_fraction':float(np.mean(np.any(predictions==EOS,axis=1)))},values,raw_values


@torch.no_grad()
def compare_beams(seed, destination=OUT, widths=(1,2,4,8)):
    torch.set_num_threads(1)
    dictionaries,splits=read_data()
    run_dir=Path(destination)/f'attention_teacher-s{seed}'
    result=json.loads((run_dir/'result.json').read_text(encoding='utf-8'))
    model=make_model(seed,'attention_teacher',[3922,3805],result['embedding'],result['encoder_hidden_per_direction'])
    load_state(model,run_dir/'selected.npz')
    output=Path(destination)/'beam';output.mkdir(parents=True,exist_ok=True)
    summary={'seed':seed,'model_route':'attention_teacher','model_selected_epoch':result['selected_epoch'],
             'search':'Unnormalized cumulative log probability; K total prefixes including finished; no PAD/BOS restrictions; cap40',
             'widths':list(widths),'splits':{}}
    for split in ['validation','testing']:
        summary['splits'][split]={}
        for width in widths:
            started=time.perf_counter();parts={}; trace_arrays={}
            for start in range(0,len(splits[split]),64):
                x,lens,_=batch(splits[split],range(start,min(start+64,len(splits[split]))))
                arrays,trace=beam_decode(model,x,lens,width,capture=(start==0))
                for name,value in arrays.items(): parts.setdefault(name,[]).append(value)
                if start==0:
                    for field in ['parents','tokens','scores','finished']:
                        trace_arrays['trace_'+field]=np.stack([row[field][:4] for row in trace])
            joined={k:np.concatenate(v) for k,v in parts.items()}
            prediction=joined['all_sequences'][:,0]
            metrics,values,raw_values=score_predictions(prediction,splits[split],dictionaries['int2word_cn'])
            if width==1:
                with np.load(run_dir/f'selected-{split}.npz') as z:
                    agreement=[ids_to_words(a,dictionaries['int2word_cn'])==ids_to_words(b,dictionaries['int2word_cn'])
                               for a,b in zip(prediction,z['predictions'])]
                metrics['greedy_trimmed_agreement']=float(np.mean(agreement))
                assert all(agreement), 'Beam width 1 differs from saved greedy before EOS'
            metrics['mean_sequence_log_probability']=float(joined['all_log_probability'][:,0].mean())
            metrics['elapsed_seconds']=time.perf_counter()-started
            joined.update(sentence_bleu1=values,raw_reference_bleu1=raw_values,**trace_arrays)
            np.savez_compressed(output/f'{split}-s{seed}-k{width}.npz',**joined)
            summary['splits'][split][str(width)]=metrics
            print(json.dumps({'seed':seed,'split':split,'beam':width,**metrics}),flush=True)
    summary['selected_width']=max(widths,key=lambda k:(summary['splits']['validation'][str(k)]['bleu1'],-k))
    write_json(output/f'seed-{seed}.json',summary)
    return summary


def predict_file(data_dir,output_path,model_dir,width=1,input_name='testing.txt'):
    """Consume only the English field. No reference is loaded or passed to decode."""
    torch.set_num_threads(1)
    data_dir,model_dir=Path(data_dir),Path(model_dir)
    source_vocab=json.loads((data_dir/'word2int_en.json').read_text(encoding='utf-8'))
    target_inverse=json.loads((data_dir/'int2word_cn.json').read_text(encoding='utf-8'))
    config=json.loads((model_dir/'result.json').read_text(encoding='utf-8'))
    model=make_model(config['seed'],config['route'],[len(source_vocab),len(target_inverse)],
                     config['embedding'],config['encoder_hidden_per_direction'])
    load_state(model,model_dir/'selected.npz')
    rows=[]
    for line in (data_dir/input_name).read_text(encoding='utf-8').splitlines():
        tokens=line.split('\t')[0].split()
        rows.append({'x':[BOS]+[source_vocab.get(w,UNK) for w in tokens]+[EOS],'y':[BOS,EOS]})
    output=[];started=time.perf_counter()
    for start in range(0,len(rows),64):
        x,lens,_=batch(rows,range(start,min(start+64,len(rows))))
        arrays,_=beam_decode(model,x,lens,width)
        output.extend(' '.join(ids_to_words(row,target_inverse)) for row in arrays['all_sequences'][:,0])
    Path(output_path).parent.mkdir(parents=True,exist_ok=True)
    Path(output_path).write_text('\n'.join(output)+'\n',encoding='utf-8')
    return {'sentences':len(output),'beam_width':width,'seconds':time.perf_counter()-started,'output':str(output_path)}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--compare-seed',type=int)
    p.add_argument('--data-dir',type=Path,default=DATA);p.add_argument('--model-dir',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--beam',type=int,default=1)
    p.add_argument('--input-name',default='testing.txt');p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args()
    if a.compare_seed is not None:compare_beams(a.compare_seed,a.out)
    else:print(json.dumps(predict_file(a.data_dir,a.output,a.model_dir,a.beam,a.input_name),ensure_ascii=False))
