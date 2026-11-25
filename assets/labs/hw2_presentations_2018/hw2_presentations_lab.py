"""Small, editable experiments for the three MLDS 2018 HW2 presentations.

All model inputs are in the configuration.  Only Python's standard library is
needed for computation.  These are teaching examples constructed for the notes;
the reported student results remain in separate source tables.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import argparse,json,math

def softmax(z):
    m=max(z);e=[math.exp(x-m) for x in z];s=sum(e)
    return [x/s for x in e]

def sigmoid(x):
    return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))

def bleu1(candidate,reference):
    c=candidate.split() if isinstance(candidate,str) else list(candidate)
    r=reference.split() if isinstance(reference,str) else list(reference)
    cc,rc=Counter(c),Counter(r)
    clipped={w:min(n,rc[w]) for w,n in cc.items()}
    matches=sum(clipped.values());precision=matches/len(c) if c else 0.0
    bp=(1.0 if len(c)>=len(r) else math.exp(1-len(r)/len(c))) if c else 0.0
    return {'candidate':c,'reference':r,'candidate_count':len(c),'reference_count':len(r),
            'candidate_counts':dict(cc),'reference_counts':dict(rc),'clipped_counts':clipped,
            'matches':matches,'precision':precision,'brevity_penalty':bp,'bleu1':bp*precision}

def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]

def eos_diagnostic(d):
    target=d['target'];raw=d['raw_argmax'];probs=d['target_probabilities']
    eos=d.get('eos','EOS');cut=raw.index(eos) if eos in raw else len(raw)
    rendered=raw[:cut];truth=target[:target.index(eos)] if eos in target else target
    nll=[-math.log(p) for p in probs];mean=sum(nll)/len(nll)
    edits=edit_distance(rendered,truth)
    return {'target':target,'raw_argmax':raw,'target_probabilities':probs,'per_token_nll':nll,
            'teacher_forced_mean_nll':mean,'teacher_forced_ppl':math.exp(mean),
            'raw_correct_positions':sum(x==y for x,y in zip(target,raw)),
            'raw_position_accuracy':sum(x==y for x,y in zip(target,raw))/len(target),
            'first_eos_index_zero_based':cut,'rendered_tokens':rendered,'reference_tokens':truth,
            'edit_distance':edits,'word_error_rate':edits/len(truth),'rendered_bleu1':bleu1(rendered,truth)}

def batch_losses(d):
    ps,ys,lengths=d['probabilities'],d['targets'],d['lengths']
    B=len(ys);eos=d['eos_id'];k=d['eos_weight']
    mask=[[int(t<lengths[b]) for t in range(len(y))] for b,y in enumerate(ys)]
    losses=[[-math.log(p[y]) for p,y in zip(pr,yr)] for pr,yr in zip(ps,ys)]
    sums=[sum(l*m for l,m in zip(lr,mr)) for lr,mr in zip(losses,mask)]
    n=sum(lengths);total=sum(sums)
    means=[s/L for s,L in zip(sums,lengths)]
    weighted_numerator=sum(losses[b][t]*mask[b][t]*(k if y==eos else 1) for b,yr in enumerate(ys) for t,y in enumerate(yr))
    weighted_denominator=sum(mask[b][t]*(k if y==eos else 1) for b,yr in enumerate(ys) for t,y in enumerate(yr))
    gradients={}
    for mode in ['token_mean','sentence_mean','target_eos_weighted']:
        rows=[]
        for b,yr in enumerate(ys):
            row=[]
            for t,y in enumerate(yr):
                scale=(1/n if mode=='token_mean' else 1/(B*lengths[b]) if mode=='sentence_mean' else (k if y==eos else 1)/weighted_denominator)*mask[b][t]
                row.append([(p-(j==y))*scale for j,p in enumerate(ps[b][t])])
            rows.append(row)
        gradients[mode]=rows
    flattened=[(losses[b][t],mask[b][t]) for b,yr in enumerate(ys) for t in range(len(yr))]
    return {'mask':mask,'per_position_nll':losses,'sentence_nll_sums':sums,'sentence_mean_nll':means,
            'valid_tokens':n,'nll_sum':total,'token_mean':total/n,'sentence_mean':sum(means)/B,
            'flattened_token_mean':sum(l*m for l,m in flattened)/sum(m for _,m in flattened),
            'unmasked_padded_mean':sum(sum(x) for x in losses)/sum(len(y) for y in ys),
            'eos_weighted_numerator':weighted_numerator,'eos_weighted_denominator':weighted_denominator,
            'normalized_eos_weighted_mean':weighted_numerator/weighted_denominator,
            'eos_weighted_divide_by_token_count':weighted_numerator/n,'gradients_wrt_logits':gradients}

def train_eos(d):
    lengths=d['lengths'];B=len(lengths);n=sum(lengths);k=d['eos_weight']
    fractions={'token_mean':B/n,'sentence_mean':sum(1/L for L in lengths)/B,
               'target_eos_weighted':k*B/(n-B+k*B)}
    runs={}
    for mode,target in fractions.items():
        theta=d['initial_logit'];history=[]
        for step in range(d['steps']+1):
            p=sigmoid(theta)
            loss=max(theta,0)-target*theta+math.log1p(math.exp(-abs(theta)))
            grad=p-target
            history.append({'step':step,'logit':theta,'p_eos':p,'loss':loss,'gradient':grad})
            if step<d['steps']:theta-=d['learning_rate']*grad
        runs[mode]={'weighted_eos_fraction':target,'optimal_logit':math.log(target/(1-target)),
                    'history':history,'final':history[-1]}
    return {'lengths':lengths,'sequence_count':B,'valid_tokens':n,'learning_rate':d['learning_rate'],
            'steps':d['steps'],'initial_logit':d['initial_logit'],'eos_weight':k,'runs':runs}

def build_windows(conversations,window,stride,start_step=1):
    rows=[]
    for ci,conv in enumerate(conversations):
        for start in range(0,len(conv)-stride-window+1,start_step):
            left=list(range(start,start+window));right=list(range(start+stride,start+stride+window))
            src=[w for i in left for w in conv[i].split()];tgt=[w for i in right for w in conv[i].split()]
            rows.append({'conversation':ci,'source_utterances':left,'target_utterances':right,
                         'overlap_utterances':sorted(set(left)&set(right)),
                         'source_tokens':src,'target_tokens':tgt})
    return rows

def window_experiment(d):
    result=[]
    for w,st in d['settings']:
        rows=build_windows(d['conversations'],w,st,d['start_step'])
        for row in rows:
            reasons=[]
            for side in ['source','target']:
                tokens=row[side+'_tokens']
                if len(tokens)<d['min_length']:reasons.append(side+'_too_short')
                if len(tokens)>d['max_length']:reasons.append(side+'_too_long')
                if d['drop_unk'] and 'UNK' in tokens:reasons.append(side+'_unk')
            row['rejected_by']=reasons;row['keep']=not reasons
        result.append({'window':w,'stride':st,'pair_count':len(rows),'kept':sum(x['keep'] for x in rows),'pairs':rows})
    return result

def sampling_trace(d):
    return [{'step':i+2,'draw':u,'model_probability':d['model_probability'],
             'gold_previous':g,'logged_model_previous':p,'chosen_source':'model' if u<d['model_probability'] else 'gold',
             'chosen_previous':p if u<d['model_probability'] else g}
            for i,(g,p,u) in enumerate(zip(d['gold_previous'],d['model_previous'],d['draws']))]

def attention_trace(d):
    joined=d['input_embedding']+d['previous_state']
    initial=[sum(a*b for a,b in zip(row,joined))+bias for row,bias in zip(d['query_matrix'],d['query_bias'])]
    q=initial[:];hops=[]
    for h in range(d['hops']):
        scores=[sum(x*y for x,y in zip(q,m)) for m in d['memory']]
        alpha=softmax(scores);context=[sum(a*m[j] for a,m in zip(alpha,d['memory'])) for j in range(len(q))]
        nxt=[x+y for x,y in zip(q,context)]
        hops.append({'hop':h+1,'query':q,'scores':scores,'alpha':alpha,'context':context,'next_query':nxt})
        q=nxt
    z=[sum(a*b for a,b in zip(row,q))+bias for row,bias in zip(d['output_matrix'],d['output_bias'])]
    return {'concatenated_input':joined,'initial_query':initial,'hops':hops,'output_logits':z,'output_probabilities':softmax(z)}

def noise_and_labels(d):
    x=d['feature'];rows=[]
    for noise in d['perturbations']:
        rows.append({'noise':noise,'perturbed':[a+b for a,b in zip(x,noise)],'squared_norm':sum(a*a for a in noise)})
    probs=d['caption_probabilities']
    return {'feature':x,'dimension':len(x),'sigma':d['sigma'],'expected_noise_squared_norm':len(x)*d['sigma']**2,
            'examples':rows,'two_caption_nll':[-math.log(p)-math.log(1-p) for p in probs],
            'caption_a_probabilities':probs,'two_caption_optimum':0.5,'minimum_two_caption_nll':2*math.log(2)}

def run(config):
    result={'setting':config['name'],'bleu':[bleu1(c,config['bleu']['reference']) for c in config['bleu']['candidates']],
            'eos':eos_diagnostic(config['eos']),'batch':batch_losses(config['batch']),
            'training':train_eos(config['training']),'windows':window_experiment(config['windows']),
            'sampling':sampling_trace(config['sampling']),'attention':attention_trace(config['attention']),
            'noise':noise_and_labels(config['noise'])}
    result['source_filter_arithmetic']={'correlation_before':0.361,'correlation_after':0.476,
       'correlation_change':0.476-0.361,'perplexity_before':25.428,'perplexity_after':25.558,
       'perplexity_change':25.558-25.428}
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();config=json.loads(args.config.read_text(encoding='utf-8'));result=run(config)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'setting':result['setting'],'output':str(args.output),'training_runs':len(result['training']['runs'])},ensure_ascii=False))
if __name__=='__main__':main()
