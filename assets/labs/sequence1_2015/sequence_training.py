"""Saved, rerunnable experiments for Sequence (1), Spring 2015.

New experiments accompanying the lecture. All chain scores are float64.
Every update, oracle, minibatch, selected checkpoint and split prediction is saved.
"""
from __future__ import annotations
import argparse, collections, importlib.metadata, json, platform, sys, time
from pathlib import Path
import numpy as np
import torch
import sequence_core as sc

ROOT=Path(__file__).resolve().parents[3]
DEFAULT_DATA=ROOT/'sources/data/ud-english-ewt-r2.18'
DEFAULT_CONFIG={
 'seed':20150410,'threads':2,'synthetic_alphas':[1.0,0.5,0.0],
 'synthetic_labels':5,'synthetic_vocabulary':10,'synthetic_length':15,
 'synthetic_train':320,'synthetic_valid':128,'synthetic_test':192,
 'synthetic_steps':300,'synthetic_evaluate_every':25,
 'pos_train':400,'pos_valid':192,'pos_test':192,'pos_min_length':3,'pos_max_length':15,
 'pos_steps':120,'pos_evaluate_every':10,'word_vocabulary':300,
 'suffix2_vocabulary':32,'suffix3_vocabulary':32,'prefix2_vocabulary':16,
 'batch_size':32,'adam_lr':0.05,'adam_beta1':0.9,'adam_beta2':0.999,
 'adam_epsilon':1e-8,'l2':0.001,'perceptron_lr':0.1,
 'hmm_smoothing':[0.01,0.1,1.0],
}
TAGS=['ADJ','ADP','ADV','AUX','CCONJ','DET','INTJ','NOUN','NUM','PART','PRON',
      'PROPN','PUNCT','SCONJ','SYM','VERB','X']

def write(path,value): sc.write_json(path,value)
def choose(prob,u): return int(np.searchsorted(np.cumsum(prob),u,side='right').clip(0,len(prob)-1))
def categorical_rows(rng,shape,support=None):
    raw=rng.gamma(1.5,1.0,size=shape)
    if support is not None: raw*=support
    return raw/raw.sum(axis=-1,keepdims=True)

def synthetic_data(out,cfg):
    rng=np.random.default_rng(cfg['seed'])
    K,V,T=cfg['synthetic_labels'],cfg['synthetic_vocabulary'],cfg['synthetic_length']
    tr_support=np.zeros((K,K))
    em_support=np.zeros((K,V))
    for k in range(K):
        tr_support[k,rng.choice(K,size=min(2,K),replace=False)]=1
        em_support[k,rng.choice(V,size=min(4,V),replace=False)]=1
    P1=categorical_rows(rng,(K,K),tr_support)
    P2=categorical_rows(rng,(K,K,K),np.broadcast_to(tr_support,(K,K,K)))
    E1=categorical_rows(rng,(K,V),em_support)
    E2=categorical_rows(rng,(K,K,V),np.broadcast_to(em_support,(K,K,V)))
    initial=categorical_rows(rng,(K,))
    arrays=dict(P1=P1,P2=P2,E1=E1,E2=E2,initial=initial,
                transition_support=tr_support,emission_support=em_support)
    for split in ('train','valid','test'):
        n=cfg['synthetic_'+split]
        arrays[split+'_u_label']=rng.random((n,T))
        arrays[split+'_u_observation']=rng.random((n,T))
    np.savez_compressed(out/'synthetic-generator.npz',**arrays)
    datasets={}
    for alpha in cfg['synthetic_alphas']:
        key='synthetic-a'+format(round(100*alpha),'03d')
        data={};metadata={'id':key,'kind':'new_synthetic_experiment','alpha_course':alpha,
          'alpha_paper':1-alpha,'label_names':['S'+str(i) for i in range(K)],
          'word_features':['observation='+str(i) for i in range(V)],
          'rich_features':None,'generation':{
            'first_label':'initial','first_observation':'E1[y0]',
            'second_label':'P1[y0]','later_label':'alpha*P1[y[t-1]]+(1-alpha)*P2[y[t-2],y[t-1]]',
            'later_observation':'alpha*E1[y[t]]+(1-alpha)*E2[y[t-1],y[t]]',
            'common_random_numbers':'All alpha settings use the same saved uniform arrays and base parameters.'},
          'splits':{}}
        for split in ('train','valid','test'):
            uy=arrays[split+'_u_label'];ux=arrays[split+'_u_observation']
            n=len(uy);y=np.empty((n,T),int);x=np.empty_like(y)
            for i in range(n):
                for t in range(T):
                    p=initial if t==0 else P1[y[i,t-1]] if t==1 else alpha*P1[y[i,t-1]]+(1-alpha)*P2[y[i,t-2],y[i,t-1]]
                    y[i,t]=choose(p,uy[i,t])
                    e=E1[y[i,t]] if t==0 else alpha*E1[y[i,t]]+(1-alpha)*E2[y[i,t-1],y[i,t]]
                    x[i,t]=choose(e,ux[i,t])
            data[split]={'X_word':np.eye(V)[x],'word_ids':x,'y':y,'lengths':np.full(n,T,int),'unknown':np.zeros_like(y,bool)}
            metadata['splits'][split]={'count':n,'token_count':n*T,'sequence_ids':[key+'-'+split+'-'+str(i) for i in range(n)]}
        save_dataset(out,key,data,metadata);datasets[key]=(data,metadata)
    return datasets

def conllu(path):
    records=[];tokens=[];labels=[];sent_id=None
    def finish():
        if tokens: records.append({'sent_id':sent_id,'tokens':tokens.copy(),'tags':labels.copy()})
    for line in Path(path).read_text(encoding='utf8').splitlines()+['']:
        if not line.strip():
            finish();tokens=[];labels=[];sent_id=None
        elif line.startswith('# sent_id = '): sent_id=line[len('# sent_id = '):]
        elif not line.startswith('#'):
            fields=line.split('\t')
            if fields[0].isdigit() and fields[3] in TAGS:
                tokens.append(fields[1]);labels.append(fields[3])
    return records

def pos_data(out,cfg,data_dir):
    rng=np.random.default_rng(cfg['seed']+17);chosen={};selection={}
    for split,original in [('train','train'),('valid','dev'),('test','test')]:
        rows=conllu(Path(data_dir)/('en_ewt-ud-'+original+'.conllu'))
        eligible=[i for i,r in enumerate(rows) if cfg['pos_min_length']<=len(r['tokens'])<=cfg['pos_max_length']]
        n=min(cfg['pos_'+split],len(eligible))
        ids=np.asarray(eligible)[rng.permutation(len(eligible))[:n]]
        chosen[split]=[rows[int(i)] for i in ids]
        selection[split]={'original_split':original,'eligible_count':len(eligible),'original_sequence_indices':ids.tolist()}
    words=[w.lower() for r in chosen['train'] for w in r['tokens']]
    def top(vals,n):return [v for v,count in sorted(collections.Counter(vals).items(),key=lambda q:(-q[1],q[0]))[:n]]
    vocab=['<UNK>']+top(words,cfg['word_vocabulary'])
    suffix2=top([w[-2:] for w in words],cfg['suffix2_vocabulary'])
    suffix3=top([w[-3:] for w in words],cfg['suffix3_vocabulary'])
    prefix2=top([w[:2] for w in words],cfg['prefix2_vocabulary'])
    word_features=['word='+w for w in vocab]
    extras=['suffix2='+s for s in suffix2]+['suffix3='+s for s in suffix3]+['prefix2='+s for s in prefix2]+[
       'bias','initial_upper','all_upper','has_digit','has_hyphen','previous_is_the','next_ends_ing']
    rich_features=word_features+extras;feature_index={s:i for i,s in enumerate(rich_features)}
    word_index={w:i for i,w in enumerate(vocab)}
    T=max(len(r['tokens']) for rows in chosen.values() for r in rows);V=len(vocab)
    data={};metadata={'id':'pos-ewt','kind':'new_ewt_r2.18_subset','label_names':TAGS,
      'source_files':['sources/data/ud-english-ewt-r2.18/en_ewt-ud-'+s+'.conllu' for s in ('train','dev','test')],
      'license':'CC BY-SA 4.0','word_features':word_features,'rich_features':rich_features,
      'vocabulary_rule':'Only selected training sentences determine words, suffixes and prefixes; frequency descending, lexicographic tie break.',
      'selection':selection,'splits':{}}
    for split,rows in chosen.items():
        n=len(rows);x=np.zeros((n,T,V));xr=np.zeros((n,T,len(rich_features)))
        y=np.full((n,T),-1,int);ids=np.full((n,T),-1,int);lens=np.empty(n,int);unknown=np.zeros((n,T),bool)
        for i,r in enumerate(rows):
            toks=r['tokens'];low=[w.lower() for w in toks];lens[i]=len(toks)
            for t,w in enumerate(toks):
                wi=word_index.get(w.lower(),0);ids[i,t]=wi;x[i,t,wi]=1;xr[i,t,wi]=1
                y[i,t]=TAGS.index(r['tags'][t]);unknown[i,t]=(wi==0)
                active=['suffix2='+low[t][-2:],'suffix3='+low[t][-3:],'prefix2='+low[t][:2],'bias']
                if w[:1].isupper():active.append('initial_upper')
                if w.isupper():active.append('all_upper')
                if any(c.isdigit() for c in w):active.append('has_digit')
                if '-' in w:active.append('has_hyphen')
                if t and low[t-1]=='the':active.append('previous_is_the')
                if t+1<len(toks) and low[t+1].endswith('ing'):active.append('next_ends_ing')
                for a in active:
                    if a in feature_index:xr[i,t,feature_index[a]]=1
        data[split]={'X_word':x,'X_rich':xr,'word_ids':ids,'y':y,'lengths':lens,'unknown':unknown}
        metadata['splits'][split]={'count':n,'token_count':int(lens.sum()),'unknown_count':int(unknown.sum()),'sequences':rows}
    save_dataset(out,'pos-ewt',data,metadata)
    return data,metadata

def save_dataset(out,key,data,metadata):
    np.savez_compressed(out/('dataset-'+key+'.npz'),**{split+'__'+k:v for split,d in data.items() for k,v in d.items()})
    write(out/('dataset-'+key+'.json'),metadata)

def tensors(data,feature):
    return {s:{'X':torch.from_numpy(d[feature]).to(torch.float64),'y':torch.from_numpy(d['y']).long(),
      'lengths':torch.from_numpy(d['lengths']).long(),'unknown':d['unknown']} for s,d in data.items()}

def unpack(w,K,F):
    a=K*F;b=a+K*K
    return w[:a].reshape(K,F),w[a:b].reshape(K,K),w[b:b+K],w[b+K:]

def unary(w,X,K):
    e,a,s,z=unpack(w,K,X.shape[-1])
    return X@e.T,a,s,z

def log_partition(u,a,s,z,lens):
    alpha=s+u[:,0]
    for t in range(1,u.shape[1]):
        nxt=torch.logsumexp(alpha[:,:,None]+a[None,:,:],dim=1)+u[:,t]
        alpha=torch.where((lens>t)[:,None],nxt,alpha)
    return torch.logsumexp(alpha+z,dim=1)

def gold_scores(u,a,s,z,y,lens):
    B,T,K=u.shape;safe=y.clamp(min=0);row=torch.arange(B)
    mask=torch.arange(T)[None,:]<lens[:,None]
    score=(u.gather(2,safe[:,:,None]).squeeze(2)*mask).sum(1)+s[safe[:,0]]+z[safe[row,lens-1]]
    if T>1:score=score+(a[safe[:,:-1],safe[:,1:]]*mask[:,1:]).sum(1)
    return score

def decode(u,a,s,z,lens,extra=None):
    v=u if extra is None else u+extra
    B,T,K=v.shape;delta=s+v[:,0];ds=[delta];backs=[torch.full((B,K),-1,dtype=torch.long)]
    for t in range(1,T):
        best,bp=torch.max(delta[:,:,None]+a[None,:,:],dim=1)
        nxt=best+v[:,t]
        delta=torch.where((lens>t)[:,None],nxt,delta);ds.append(delta);backs.append(bp)
    score,last=(delta+z).max(1)
    paths=torch.full((B,T),-1,dtype=torch.long)
    for i in range(B):
        length=int(lens[i]);j=int(last[i]);paths[i,length-1]=j
        for t in range(length-1,0,-1):j=int(backs[t][i,j]);paths[i,t-1]=j
    return paths,score,torch.stack(ds,1),torch.stack(backs,1)

def evaluate(w,d,K):
    with torch.no_grad():
        u,a,s,z=unary(w,d['X'],K);paths,predscore,_,_=decode(u,a,s,z,d['lengths'])
        lg=log_partition(u,a,s,z,d['lengths']);gs=gold_scores(u,a,s,z,d['y'],d['lengths'])
        mask=torch.arange(paths.shape[1])[None,:]<d['lengths'][:,None]
        wrong=(paths!=d['y'])&mask;counts=wrong.sum(1);lengths=d['lengths'].numpy()
        unknown=d['unknown'];known=mask.numpy()&~unknown
        metrics={'pooled_token_error':float(counts.sum()/d['lengths'].sum()),
          'mean_sequence_token_error':float((counts/d['lengths']).double().mean()),
          'sentence_error':float((counts>0).double().mean()),
          'mean_sequence_nll':float((lg-gs).mean()),
          'token_errors':int(counts.sum()),'token_count':int(d['lengths'].sum()),
          'sentence_errors':int((counts>0).sum()),'sequence_count':len(paths),
          'unknown_errors':int((wrong.numpy()&unknown).sum()),'unknown_count':int(unknown.sum()),
          'known_errors':int((wrong.numpy()&known).sum()),'known_count':int(known.sum())}
        return metrics,{'paths':paths.numpy(),'path_scores':predscore.numpy(),'gold_scores':gs.numpy(),
          'logZ':lg.numpy(),'error_counts':counts.numpy()}

def probe_arrays(w,d,K,limit=8):
    X=d['X'].numpy();y=d['y'].numpy();lengths=d['lengths'].numpy();T=X.shape[1];D=len(w)
    n=min(limit,len(X));F=X.shape[-1];out={
     'indices':np.arange(n),'lengths':lengths[:n],
     'unary':np.zeros((n,T,K)),'delta':np.zeros((n,T,K)),
     'backpointers':np.full((n,T,K),-1,int),'alpha':np.zeros((n,T,K)),'beta':np.zeros((n,T,K)),
     'node':np.zeros((n,T,K)),'edge':np.zeros((n,max(T-1,0),K,K)),
     'path':np.full((n,T),-1,int),'augmented_path':np.full((n,T),-1,int),
     'expected_features':np.zeros((n,D)),'observed_features':np.zeros((n,D)),
     'nll_gradient':np.zeros((n,D)),'hinge_subgradient':np.zeros((n,D)),
     'logZ':np.zeros(n),'gold_score':np.zeros(n),'predicted_score':np.zeros(n),'augmented_score':np.zeros(n)}
    for i in range(n):
        L=int(lengths[i]);x=X[i,:L];gold=y[i,:L]
        u,a,s,e=sc.scores_from_weights(x,w,K);v=sc.viterbi(u,a,s,e);fb=sc.forward_backward(u,a,s,e)
        observed=sc.feature_map(x,gold,K);expected=sc.expected_features(x,fb);aug=sc.augmented_decode(x,gold,w,K)
        for key,val in [('unary',u),('delta',v['delta']),('backpointers',v['backpointers']),('alpha',fb['alpha']),
          ('beta',fb['beta']),('node',fb['node_marginals'])]:out[key][i,:L]=val
        out['edge'][i,:L-1]=fb['edge_marginals'];out['path'][i,:L]=v['path'];out['augmented_path'][i,:L]=aug['path']
        out['expected_features'][i]=expected;out['observed_features'][i]=observed;out['nll_gradient'][i]=expected-observed
        out['hinge_subgradient'][i]=sc.feature_map(x,aug['path'],K)-observed
        out['logZ'][i]=fb['logZ'];out['gold_score'][i]=w@observed;out['predicted_score'][i]=v['score'];out['augmented_score'][i]=aug['score']
    return out

def save_stages(out,stage_weights,data,K):
    arrays={};metrics={};probes={}
    for stage,w in stage_weights.items():
        arrays[stage+'__w']=w.copy();metrics[stage]={}
        tw=torch.from_numpy(w)
        for split,d in data.items():
            m,p=evaluate(tw,d,K);metrics[stage][split]=m
            arrays.update({stage+'__'+split+'__'+k:v for k,v in p.items()})
        probes.update({stage+'__'+k:v for k,v in probe_arrays(w,data['test'],K).items()})
    np.savez_compressed(out/'stages.npz',**arrays);np.savez_compressed(out/'probes.npz',**probes)
    write(out/'stage-metrics.json',metrics)
    return metrics

def selection_key(metric,step):
    return (metric['pooled_token_error'],metric['sentence_error'],metric['mean_sequence_token_error'],step)

def train_discriminative(out,name,data,metadata,feature,kind,steps,every,batches,cfg):
    out=out/'models'/name;out.mkdir(parents=True,exist_ok=True)
    d=tensors(data,feature);K=len(metadata['label_names']);F=d['train']['X'].shape[-1];D=K*F+K*K+2*K
    w=torch.zeros(D,dtype=torch.float64,requires_grad=True);m=torch.zeros_like(w);v=torch.zeros_like(w)
    average=torch.zeros_like(w);initial=w.detach().numpy().copy();history=[];checkpoint_w=[];checkpoint_raw=[];checkpoint_step=[]
    trace={k:[] for k in ['w_before','gradient','w_after','adam_m','adam_v','batch_ids','unary_before',
      'gold_score','logZ','ordinary_path','ordinary_score','ordinary_delta','ordinary_backpointer',
      'augmented_path','augmented_score','augmented_delta','augmented_backpointer','objective','data_loss','gradient_norm']}
    best_key=None;best_w=None;best_step=0
    def checkpoint(step):
        nonlocal best_key,best_w,best_step
        current=(average/step if kind=='perceptron' and step else w).detach()
        train_metric,_=evaluate(current,d['train'],K);valid_metric,_=evaluate(current,d['valid'],K)
        key=selection_key(valid_metric,step)
        if best_key is None or key<best_key:best_key=key;best_w=current.numpy().copy();best_step=step
        history.append({'step':step,'train':train_metric,'valid':valid_metric,'selected_best_so_far':best_step})
        checkpoint_w.append(current.numpy().copy());checkpoint_raw.append(w.detach().numpy().copy());checkpoint_step.append(step)
    checkpoint(0)
    for step in range(1,steps+1):
        ids=batches[step-1];X=d['train']['X'][ids];y=d['train']['y'][ids];lens=d['train']['lengths'][ids]
        before=w.detach().numpy().copy()
        u,a,s,z=unary(w,X,K);gs=gold_scores(u,a,s,z,y,lens);lg=log_partition(u,a,s,z,lens)
        extra=(torch.arange(K)[None,None,:]!=y[:,:,None]).double()
        extra*= (torch.arange(y.shape[1])[None,:]<lens[:,None])[:,:,None]
        with torch.no_grad():
            ordinary=decode(u.detach(),a.detach(),s.detach(),z.detach(),lens)
            augmented=decode(u.detach(),a.detach(),s.detach(),z.detach(),lens,extra)
        if kind=='crf':data_loss=(lg-gs).mean()
        else:
            paths=ordinary[0] if kind=='perceptron' else augmented[0]
            predicted=gold_scores(u,a,s,z,paths,lens)
            loss=(paths!=y)&(torch.arange(y.shape[1])[None,:]<lens[:,None])
            data_loss=(predicted-gs+(loss.sum(1) if kind=='ssvm' else 0)).mean()
        l2=0.0 if kind=='perceptron' else cfg['l2']
        objective=data_loss+0.5*l2*(w*w).sum()
        objective.backward();g=w.grad.detach().clone()
        with torch.no_grad():
            if kind=='perceptron':w-=cfg['perceptron_lr']*g
            else:
                m.mul_(cfg['adam_beta1']).add_(g,alpha=1-cfg['adam_beta1'])
                v.mul_(cfg['adam_beta2']).addcmul_(g,g,value=1-cfg['adam_beta2'])
                mh=m/(1-cfg['adam_beta1']**step);vh=v/(1-cfg['adam_beta2']**step)
                w-=cfg['adam_lr']*mh/(vh.sqrt()+cfg['adam_epsilon'])
            average+=w
        values={'w_before':before,'gradient':g.numpy(),'w_after':w.detach().numpy().copy(),
          'adam_m':m.detach().numpy().copy(),'adam_v':v.detach().numpy().copy(),'batch_ids':ids,
          'unary_before':u.detach().numpy(),'gold_score':gs.detach().numpy(),'logZ':lg.detach().numpy(),
          'objective':float(objective.detach()),'data_loss':float(data_loss.detach()),'gradient_norm':float(torch.linalg.vector_norm(g))}
        for prefix,item in [('ordinary',ordinary),('augmented',augmented)]:
            for key,val in zip(['path','score','delta','backpointer'],item):values[prefix+'_'+key]=val.numpy()
        for key,val in values.items():trace[key].append(val)
        w.grad=None
        if step%every==0 or step==steps:checkpoint(step)
    final=(average/steps if kind=='perceptron' else w).detach().numpy().copy()
    np.savez_compressed(out/'trace.npz',**{k:np.asarray(vals) for k,vals in trace.items()})
    np.savez_compressed(out/'checkpoints.npz',step=np.asarray(checkpoint_step),w=np.asarray(checkpoint_w),raw_w=np.asarray(checkpoint_raw))
    write(out/'checkpoint-metrics.json',history)
    model_config={'name':name,'kind':kind,'feature_key':feature,'dataset':metadata['id'],'labels':K,'features':F,
      'parameter_count':D,'steps':steps,'evaluate_every':every,'best_step':best_step,
      'selection':'min valid pooled token error, then sentence error, mean per-sequence token error, earlier step',
      'objective':'mean sequence NLL + l2*||w||^2/2' if kind=='crf' else 'mean count-Hamming structured hinge + l2*||w||^2/2' if kind=='ssvm' else 'mean predicted-score minus gold-score; SGD; no regularizer',
      'averaging':'mean of all post-minibatch-update parameter vectors' if kind=='perceptron' else None,
      'optimizer':'SGD' if kind=='perceptron' else 'Adam with explicit bias correction and epsilon outside sqrt',
      'tie_rule':'lowest predecessor label, then lowest final label; no randomness',
      'trace_note':'ordinary/augmented delta and all weights/unaries reconstruct every K-by-K transition candidate without enumerating K^T paths.'}
    write(out/'config.json',model_config)
    metrics=save_stages(out,{'initial':initial,'best':best_w,'last':final},d,K)
    result={**model_config,'metrics':metrics,'directory':'models/'+name}
    write(out/'results.json',result)
    print(json.dumps({'model':name,'best_step':best_step,'test':metrics['best']['test']},ensure_ascii=False),flush=True)
    return result

def train_hmm(out,name,data,metadata,cfg):
    out=out/'models'/name;out.mkdir(parents=True,exist_ok=True)
    K=len(metadata['label_names']);V=data['train']['X_word'].shape[-1]
    emission=np.zeros((K,V));transition=np.zeros((K,K));start=np.zeros(K);end=np.zeros(K)
    for x,y,L in zip(data['train']['word_ids'],data['train']['y'],data['train']['lengths']):
        x=x[:L];y=y[:L];np.add.at(emission,(y,x),1);np.add.at(transition,(y[:-1],y[1:]),1);start[y[0]]+=1;end[y[-1]]+=1
    d=tensors(data,'X_word');candidates=[];weights=[];best_key=None;best_i=0
    for i,alpha in enumerate(cfg['hmm_smoothing']):
        e=(emission+alpha)/(emission.sum(1,keepdims=True)+alpha*V)
        outgoing=transition.sum(1)+end+alpha*(K+1)
        a=(transition+alpha)/outgoing[:,None];en=(end+alpha)/outgoing
        st=(start+alpha)/(start.sum()+alpha*K)
        w=sc.pack(np.log(e),np.log(a),np.log(st),np.log(en));weights.append(w)
        metrics={split:evaluate(torch.from_numpy(w),sp,K)[0] for split,sp in d.items()}
        key=selection_key(metrics['valid'],i)
        if best_key is None or key<best_key:best_key=key;best_i=i
        candidates.append({'smoothing':alpha,'metrics':metrics})
    np.savez_compressed(out/'counts-and-candidates.npz',emission_counts=emission,transition_counts=transition,start_counts=start,end_counts=end,
       smoothing=np.array(cfg['hmm_smoothing']),w=np.array(weights))
    write(out/'candidate-metrics.json',candidates)
    config={'name':name,'kind':'hmm','dataset':metadata['id'],'feature_key':'X_word','labels':K,'features':V,
      'parameter_count':len(weights[0]),'best_candidate':best_i,'best_smoothing':cfg['hmm_smoothing'][best_i],
      'selection':'min valid pooled token error, then sentence error, mean per-sequence token error, earlier candidate',
      'normalization':'Transition row plus end probability sums to one; emission row and start distribution each sum to one.'}
    write(out/'config.json',config)
    metrics=save_stages(out,{'best':weights[best_i]},d,K)
    result={**config,'metrics':metrics,'directory':'models/'+name}
    write(out/'results.json',result)
    print(json.dumps({'model':name,'smoothing':config['best_smoothing'],'test':metrics['best']['test']},ensure_ascii=False),flush=True)
    return result

def run_training(output_dir,config=None,data_dir=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    cfg={**DEFAULT_CONFIG,**(config or {})};torch.set_num_threads(int(cfg['threads']))
    torch.set_default_dtype(torch.float64);torch.use_deterministic_algorithms(True)
    start_time=time.perf_counter();write(out/'config.json',cfg)
    datasets=synthetic_data(out,cfg)
    datasets['pos-ewt']=pos_data(out,cfg,Path(data_dir) if data_dir else DEFAULT_DATA)
    results=[]
    for j,(key,(data,metadata)) in enumerate(datasets.items()):
        synthetic=key.startswith('synthetic')
        steps=cfg['synthetic_steps' if synthetic else 'pos_steps'];every=cfg['synthetic_evaluate_every' if synthetic else 'pos_evaluate_every']
        rng=np.random.default_rng(cfg['seed']+1000+(0 if synthetic else 1))
        batches=rng.integers(0,len(data['train']['y']),size=(steps,cfg['batch_size']))
        np.save(out/('batches-'+key+'.npy'),batches)
        results.append(train_hmm(out,key+'-hmm',data,metadata,cfg))
        specs=[('word-crf','X_word','crf')]
        if synthetic:specs+=[('word-perceptron','X_word','perceptron'),('word-ssvm','X_word','ssvm')]
        else:specs+=[('rich-crf','X_rich','crf'),('rich-perceptron','X_rich','perceptron'),('rich-ssvm','X_rich','ssvm')]
        for suffix,feature,kind in specs:
            results.append(train_discriminative(out,key+'-'+suffix,data,metadata,feature,kind,steps,every,batches,cfg))
    manifest={'status':'complete','description':'New experiments accompanying NTU MLDS Sequence (1), Spring 2015.',
      'configuration':cfg,'datasets':list(datasets),'models':results,'seconds':time.perf_counter()-start_time,
      'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'torch':torch.__version__,'threads':torch.get_num_threads()},
      'stored':'All input features/labels/lengths, raw EWT selected sentences, synthetic uniforms and parameters, batches, every update and oracle, checkpoints and train/valid metrics, initial/best/last predictions, first eight test probes.',
      'historical_comparison':'These use new data sizes, features and explicit Adam/averaged SGD settings. Original paper tables remain separately attributed.'}
    write(out/'results.json',manifest)
    print(json.dumps({'status':'complete','models':len(results),'seconds':manifest['seconds']}),flush=True)
    return manifest

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default=str(Path(__file__).parent/'training'));parser.add_argument('--config');parser.add_argument('--data-dir')
    args=parser.parse_args();cfg=json.loads(Path(args.config).read_text(encoding='utf8')) if args.config else None
    run_training(args.out,cfg,args.data_dir)
