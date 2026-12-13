"""Small complete summary-learning experiment on the twelve declared teaching documents."""
from pathlib import Path
from time import perf_counter
import argparse,json
import numpy as np
from scipy.special import expit
from summarization_examples import *
from build_results import make_documents
ROOT=Path(__file__).parent

def mask_metrics(doc,mask):
    c=summary_tokens(doc,mask);r=summary_tokens(doc,doc['gold']);lc=lcs(c,r)
    return dict(mask=list(mask),rouge1=ngram_score(c,r),rouge2=ngram_score(c,r,2),
                rougeL=prf(lc['length'],len(c),len(r)),exact_mask=list(mask)==doc['gold'],
                selected_text=[' '.join(doc['tokens'][i]) for i,v in enumerate(mask) if v])

def fit_binary(docs,steps=300,eta=.2,l2=.01):
    X=np.array([x+[1.] for d in docs for x in d['sentence_features']])
    y=np.array([z for d in docs for z in d['gold']],float)
    w=np.zeros(X.shape[1]);penalty=np.r_[np.ones(X.shape[1]-1),0.]
    trace=[]
    for step in range(steps+1):
        z=X@w;p=expit(z)
        cost=float(np.mean(np.logaddexp(0,z)-y*z)+l2/2*np.sum(penalty*w*w))
        g=X.T@(p-y)/len(y)+l2*penalty*w
        trace.append(dict(step=step,weights=w.copy(),logits=z,probabilities=p,loss=cost,gradient=g))
        if step<steps:w=w-eta*g
    return dict(inputs=X,labels=y,learning_rate=eta,l2=l2,steps=steps,weights=w,trace=trace)

def predict_binary(doc,w):
    X=np.c_[doc['sentence_features'],np.ones(len(doc['tokens']))];p=expit(X@w)
    order=sorted(range(len(p)),key=lambda i:(-p[i],i));mask=[0]*len(p);used=0
    decisions=[]
    for i in order:
        take=used+doc['lengths'][i]<=doc['budget']
        decisions.append(dict(candidate=i,probability=float(p[i]),length_before=used,take=take))
        if take:mask[i]=1;used+=doc['lengths'][i]
    return dict(**mask_metrics(doc,mask),probabilities=p,rank_order=order,selection_trace=decisions)

def evaluate_documents(docs,weights,method,minimum=1,maximum=4):
    preds=[]
    for d in docs:
        r=predict_binary(d,weights) if method=='binary_rank' else predict(d,weights,method=='latent',minimum,maximum)
        preds.append(dict(document_id=d['id'],reference_mask=d['gold'],**r))
    return dict(predictions=preds,mean_rouge1=float(np.mean([p['rouge1']['f'] for p in preds])),
                mean_rouge2=float(np.mean([p['rouge2']['f'] for p in preds])),
                mean_rougeL=float(np.mean([p['rougeL']['f'] for p in preds])),
                exact_masks=sum(p['exact_mask'] for p in preds),document_count=len(docs))

def run(config=None,out=None):
    cfg=dict(C_values=[.2,2.,20.],binary_steps=300,binary_eta=.2,binary_l2=.01,cccp_rounds=10,
             minimum_cluster_length=1,maximum_cluster_length=4,budget=8,salience_scale=1.)
    if config:cfg.update(config)
    docs=make_documents()
    for d in docs:
        d['budget']=cfg['budget']
        d['sentence_features']=[[x[0]*cfg['salience_scale'],x[1]] for x in d['sentence_features']]
    splits={s:[d for d in docs if d['split']==s] for s in ['train','validation','test']}
    start=perf_counter();trials=[]
    t0=perf_counter()
    b=fit_binary(splits['train'],cfg['binary_steps'],cfg['binary_eta'],cfg['binary_l2'])
    trials.append(dict(id='binary-rank',method='binary_rank',fit=b,fit_seconds=perf_counter()-t0,
                       train=evaluate_documents(splits['train'],b['weights'],'binary_rank'),
                       validation=evaluate_documents(splits['validation'],b['weights'],'binary_rank')))
    starts={'zero':[0.]*8,'compatibility':[0,0,0,-1,-1,1,0,0]}
    for method in ['structured','latent']:
        for C in cfg['C_values']:
            for start_name,initial in (starts.items() if method=='latent' else [('zero',None)]):
                t0=perf_counter()
                fit=train_latent(splits['train'],C=C,initial=initial,max_rounds=cfg['cccp_rounds'] if method=='latent' else 1,
                                 latent=method=='latent',minimum=cfg['minimum_cluster_length'],maximum=cfg['maximum_cluster_length'])
                trial=dict(id=f'{method}-C{C:g}-{start_name}',method=method,C=C,start_name=start_name,
                           fit=fit,fit_seconds=perf_counter()-t0)
                for split in ['train','validation']:
                    trial[split]=evaluate_documents(splits[split],fit['weights'],method,cfg['minimum_cluster_length'],cfg['maximum_cluster_length'])
                trials.append(trial)
    selected={};finals=[]
    for method in ['binary_rank','structured','latent']:
        ts=[t for t in trials if t['method']==method]
        k=firstmax([t['validation']['mean_rouge1'] for t in ts])
        selected[method]=ts[k]['id'];winner=ts[k];t0=perf_counter();fitdocs=splits['train']+splits['validation']
        if method=='binary_rank':fit=fit_binary(fitdocs,cfg['binary_steps'],cfg['binary_eta'],cfg['binary_l2'])
        else:fit=train_latent(fitdocs,C=winner['C'],initial=starts[winner['start_name']] if method=='latent' else None,
                              max_rounds=cfg['cccp_rounds'] if method=='latent' else 1,latent=method=='latent',
                              minimum=cfg['minimum_cluster_length'],maximum=cfg['maximum_cluster_length'])
        finals.append(dict(method=method,selected_trial=winner['id'],fit_document_ids=[d['id'] for d in fitdocs],
                           fit=fit,fit_seconds=perf_counter()-t0,
                           test=evaluate_documents(splits['test'],fit['weights'],method,cfg['minimum_cluster_length'],cfg['maximum_cluster_length'])))
    R=dict(origin='Twelve explicitly constructed four-sentence English documents with supplied salience/position/topic features and reference masks.',
           config=cfg,documents=docs,split_ids={k:[d['id'] for d in v] for k,v in splits.items()},
           selection_rule='Maximum mean validation ROUGE-1 F1; ties within 1e-10 take the first declared trial.',
           binary_rule='Rank sigmoid probabilities, then add feasible sentences in that order and restore document order.',
           feature_names=['salience','position','negative_pair_similarity','all_selected_clusters','none_selected_clusters','selected_with_selected_neighbour','mean_within_cluster_cosine_sum','mean_document_cosine_sum'],
           trials=trials,selected_trials=selected,finals=finals,total_seconds=perf_counter()-start)
    if out is not None:write_json(Path(out)/'results.json',R)
    return R

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config');ap.add_argument('--out',default=str(ROOT/'training'));a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text(encoding='utf-8')) if a.config else None
    R=run(cfg,a.out)
    print(json.dumps(plain(dict(trials=len(R['trials']),selected=R['selected_trials'],seconds=R['total_seconds'],
         rows=[dict(method=x['method'],selected=x['selected_trial'],test_rouge1=x['test']['mean_rouge1'],test_exact=x['test']['exact_masks']) for x in R['finals']])),ensure_ascii=False))
