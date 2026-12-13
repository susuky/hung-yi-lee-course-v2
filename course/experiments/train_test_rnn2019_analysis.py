"""Read saved weights; compare context interventions and metric readouts. No training."""
from pathlib import Path
import json
import numpy as np
import torch
from train_test_rnn2019 import OUT,MemoryHead,assign,load_data,read_eval_tapes,make_input,slice_tape,evaluate,metric

def sm(a):
    e=np.exp(a-a.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)

def metric_baseline(E,t,k):
    scores=[];sim=[]
    for j in range(len(t['target'])):
        s=E[t['classes'][j,:,None],t['images'][j,:,:k]]
        c=s.mean(1);target=int(t['target'][j])
        q=E[t['classes'][j,target],t['images'][j,target,5]]
        scores.append(-np.sum((c-q)**2,axis=-1))
        sim.append(np.sum(s*q,axis=-1))
    score=np.array(scores);similar=np.array(sim)
    return score,similar

def main():
    E,pools=load_data();tapes=read_eval_tapes()
    results=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    arrays={};summary={'baselines':{},'runs':[]}
    for split in ('dev','test'):
        for k in (1,2,3,4,5):
            score,similar=metric_baseline(E,tapes[split],k)
            target=tapes[split]['target']
            m=metric(score,target)
            m['cross_entropy_note']='CE of unit-temperature negative squared distance; accuracy is the nearest-prototype decision'
            summary['baselines'][f'{split}_{k}shot']=m
            arrays[f'{split}_{k}shot_prototype_scores']=score
            arrays[f'{split}_{k}shot_cosine_similarities']=similar
    # Read geometry from a training-only random sample, with paired same/different classes.
    rng=np.random.default_rng(28007)
    c=rng.choice(pools['train'],1000,replace=True)
    d=rng.choice(pools['train'],1000,replace=True)
    for j in range(1000):
        while d[j]==c[j]:d[j]=rng.choice(pools['train'])
    im=np.array([rng.choice(20,2,replace=False) for _ in range(1000)])
    same=np.sum(E[c,im[:,0]]*E[c,im[:,1]],axis=-1)
    other=np.sum(E[c,im[:,0]]*E[d,im[:,1]],axis=-1)
    arrays.update(geometry_class_pairs=np.stack([c,d],1),geometry_image_pairs=im,
                  geometry_same_cosine=same,geometry_different_cosine=other)
    summary['feature_geometry']={'sample':'1000 train-class image pairs, seed28007',
        'same_cosine_mean':float(same.mean()),'different_cosine_mean':float(other.mean()),
        'same_cosine_std':float(same.std(ddof=1)),'different_cosine_std':float(other.std(ddof=1))}
    np.savez_compressed(OUT/'baselines.npz',**arrays)
    for run in results['runs']:
        method=run['method'];seed=run['seed'];key=f'{method}-seed-{seed}'
        saved=np.load(OUT/(key+'.npz'))
        net=MemoryHead(method,seed);assign(net,saved['selected_parameters'])
        ar={};rr={'method':method,'seed':seed,'selected_step':int(saved['selected_step']),
            'conditions':{},'shot_curve':{},'permutation':{}}
        for k in (1,5):
            normal=None
            for cond in ('normal','query_only','zero_labels','reverse','permute_labels'):
                m,l,y=evaluate(net,E,tapes['test'],k,cond)
                rr['conditions'][f'{k}shot_{cond}']=m
                ar[f'{k}shot_{cond}_logits']=l;ar[f'{k}shot_{cond}_target']=y
                if cond=='normal':normal=sm(l)
                if cond=='permute_labels':
                    aligned=sm(l)[:,(np.arange(5)+1)%5]
                    rr['permutation'][f'{k}shot']={'mean_probability_l1':float(np.abs(aligned-normal).sum(-1).mean()),
                        'max_probability_abs':float(np.abs(aligned-normal).max()),
                        'prediction_equivariance':float(np.mean(aligned.argmax(-1)==normal.argmax(-1)))}
                if cond=='reverse':
                    p=sm(l)
                    rr['conditions'][f'{k}shot_{cond}']['mean_probability_l1_from_normal']=float(np.abs(p-normal).sum(-1).mean())
            rr['shot_curve'][str(k)]=rr['conditions'][f'{k}shot_normal']
        for k in (2,3,4):
            m,l,y=evaluate(net,E,tapes['test'],k)
            rr['shot_curve'][str(k)]=m;ar[f'{k}shot_normal_logits']=l
        # Fixed first20 episodes: complete hidden/gate/attention/dense outputs.
        tt=slice_tape(tapes['test'],slice(0,20))
        x,y=make_input(E,tt,5)
        with torch.no_grad():l,tr=net(x,trace=True)
        ar.update(trace_input=x.numpy(),trace_target=y.numpy(),trace_logits=l.numpy())
        for n,v in tr.items():ar['trace_'+n]=v.numpy()
        # Last-token attention by support class, with the query's self mass retained separately.
        att_names=[n for n in tr if n.endswith('_weight')]
        if att_names:
            w=tr[att_names[-1]][:,-1].numpy()
            support_local=x[:,:-1,32:].argmax(-1).numpy()
            class_mass=np.zeros((len(y),5))
            for j in range(len(y)):
                np.add.at(class_mass[j],support_local[j],w[j,:-1])
            ar['trace_last_attention_class_mass']=class_mass
            ar['trace_last_attention_query_mass']=w[:,-1]
            rr['attention_trace']={'episodes':'first20 test episodes,5shot',
                'mean_correct_class_mass':float(class_mass[np.arange(len(y)),y.numpy()].mean()),
                'mean_query_self_mass':float(w[:,-1].mean()),
                'last_attention_block':att_names[-1]}
        np.savez_compressed(OUT/(key+'-diagnostics.npz'),**ar)
        summary['runs'].append(rr)
        print('diagnostics',key,rr['conditions']['5shot_normal']['accuracy'],flush=True)
    aggregate={}
    for method in ('lstm','tc','attention','snail'):
        rs=[r for r in summary['runs'] if r['method']==method]
        a={}
        for key in rs[0]['conditions']:
            vals=np.array([r['conditions'][key]['accuracy'] for r in rs])
            a[key]={'mean':float(vals.mean()),'sample_std':float(vals.std(ddof=1)),'seeds':vals.tolist()}
        aggregate[method]=a
    summary['aggregate']=aggregate
    summary['source_comparison']='Frozen visual representation, compact heads and14400 total updates; published SNAIL trains larger embeddings and memory jointly.'
    (OUT/'analysis.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'feature_geometry':summary['feature_geometry'],'prototype1':summary['baselines']['test_1shot'],
                      'prototype5':summary['baselines']['test_5shot'],'aggregate':aggregate},ensure_ascii=False))
if __name__=='__main__':main()
