"""Reproducible training experiments accompanying the 2015 speech lessons.
The observations are six-dimensional synthetic acoustic features.
Run: python speech_train.py --output training [--config custom_config.json]
The selected output directory owns config, data, all batches and saved checkpoints.
"""
from __future__ import annotations
from pathlib import Path
import argparse, copy, csv, json, math, platform, time
import numpy as np
import torch
from speech_core import softmax, ctc_collapse, ctc_fb, edit_distance, hmm, jsonable
HERE=Path(__file__).resolve().parent
DEFAULT_CONFIG=dict(
    seed=20150605,hidden=12,context=1,source_steps=600,adapt_steps=240,
    source_evaluate_every=25,adapt_evaluate_every=20,batch_size=32,
    train_sequences=384,valid_sequences=64,test_sequences=96,
    adaptation_sequences=8,adaptation_valid_sequences=64,
    token_duration=[3,5],blank_duration=[1,2],slow_token_duration=[7,10],
    slow_blank_duration=[2,3],noise_std=.24,noisy_multiplier=2.,
    source_learning_rate=.006,ctc_learning_rate=.004,
    adaptation_learning_rate=.006,transform_learning_rate=.012,
    kld_rho=.5,clip_norm=5.,adam_beta1=.9,adam_beta2=.999,
    adam_epsilon=1e-8,threads=1,calibration_frames_per_class=32,
    probe_samples=2)
VOCABULARY=[[1,2],[2,1],[1,1],[2,2],[1,3],[3,1],[2,3],[3,2],
            [1,2,1],[2,1,2],[1,1,3],[3,2,2],[1,2,3,1],[3,1,2,3],
            [2,2,1,3],[3,3,2,1]]
PHONE_MEANS=np.array([[0,0,0,0,0,0],[1,.15,-.5,.4,-.3,.2],
                     [-.5,.9,.2,-.3,.4,-.1],[-.5,-1.05,.3,-.1,-.1,-.1]],dtype=float)
SPEAKERS=np.array([[-.3,0],[.3,-.1],[0,.25],[.15,-.3],[-.25,.2],[.1,.1],
                   [.9,-.7],[-.8,.8]],dtype=float)
SPEAKER_BASIS=np.array([[1,0],[0,1],[.6,.2],[-.2,.5],[.3,-.4],[-.5,.3]],dtype=float)
GAIN_PATTERN=np.array([1,-1,.5,-.5,.8,-.8],dtype=float)
SOURCE_MODELS=['frame_si','frame_speaker','ctc_birnn']
ADAPT_MODELS=['adapt_full','adapt_kld','adapt_transform']

def speaker_parameters(speaker):
    z=SPEAKERS[int(speaker)]
    return 1+.12*z[0]*GAIN_PATTERN,SPEAKER_BASIS@z

def make_split(c,seed,size,speaker_ids,duration=None,blank_duration=None,noise_multiplier=1.):
    duration=duration or c['token_duration'];blank_duration=blank_duration or c['blank_duration']
    records=[]
    for i in range(size):
        rng=np.random.default_rng(seed+1009*i)
        wi=int(rng.integers(len(VOCABULARY)));speaker=int(rng.choice(speaker_ids))
        target=VOCABULARY[wi]
        states=[0]*int(rng.integers(blank_duration[0],blank_duration[1]+1))
        for token in target:
            states.extend([token]*int(rng.integers(duration[0],duration[1]+1)))
            states.extend([0]*int(rng.integers(blank_duration[0],blank_duration[1]+1)))
        states=np.array(states,dtype=np.int64)
        raw=PHONE_MEANS[states]
        padded=np.pad(raw,((1,1),(0,0)),mode='edge')
        smooth=.15*padded[:-2]+.7*padded[1:-1]+.15*padded[2:]
        gain,shift=speaker_parameters(speaker)
        clean=smooth*gain+shift
        noise=rng.normal(size=clean.shape)*c['noise_std']*noise_multiplier
        records.append(dict(X=clean+noise,clean=clean,frame_targets=states,
                            target=target,word_index=wi,speaker=speaker))
    T=max(len(r['X']) for r in records);U=max(len(r['target']) for r in records);N=len(records)
    d=dict(X=np.zeros((N,T,6)),clean=np.zeros((N,T,6)),
           frame_targets=np.zeros((N,T),dtype=np.int64),lengths=np.zeros(N,dtype=np.int64),
           targets=np.zeros((N,U),dtype=np.int64),target_lengths=np.zeros(N,dtype=np.int64),
           word_indices=np.zeros(N,dtype=np.int64),speaker_ids=np.zeros(N,dtype=np.int64))
    for i,r in enumerate(records):
        n=len(r['X']);u=len(r['target'])
        d['X'][i,:n]=r['X'];d['clean'][i,:n]=r['clean'];d['frame_targets'][i,:n]=r['frame_targets']
        d['lengths'][i]=n;d['targets'][i,:u]=r['target'];d['target_lengths'][i]=u
        d['word_indices'][i]=r['word_index'];d['speaker_ids'][i]=r['speaker']
    return d

def make_data(c):
    seed=c['seed'];ntrain=c['train_sequences'];nvalid=c['valid_sequences'];ntest=c['test_sequences']
    specs=[
        ('train',seed+10000,ntrain,list(range(6)),None,None,1.),
        ('valid',seed+20000,nvalid,list(range(6)),None,None,1.),
        ('test',seed+30000,ntest,list(range(6)),None,None,1.),
        ('test_noisy',seed+30000,ntest,list(range(6)),None,None,c['noisy_multiplier']),
        ('test_slow',seed+30000,ntest,list(range(6)),c['slow_token_duration'],c['slow_blank_duration'],1.),
        ('unseen_speaker',seed+40000,ntest,[7],None,None,1.),
        ('target_adapt',seed+50000,c['adaptation_sequences'],[6],None,None,1.),
        ('target_valid',seed+60000,c['adaptation_valid_sequences'],[6],None,None,1.),
        ('target_test',seed+70000,ntest,[6],None,None,1.),
        ('target_noisy',seed+70000,ntest,[6],None,None,c['noisy_multiplier']),
        ('target_slow',seed+70000,ntest,[6],c['slow_token_duration'],c['slow_blank_duration'],1.)]
    data={name:make_split(c,seed_,n,spk,dur,bdur,nmul) for name,seed_,n,spk,dur,bdur,nmul in specs}
    rng=np.random.default_rng(seed+800000)
    calib_labels=np.tile(np.arange(4),c['calibration_frames_per_class'])
    calibration=[]
    for speaker in range(len(SPEAKERS)):
        gain,shift=speaker_parameters(speaker)
        raw=PHONE_MEANS[calib_labels]*gain+shift
        calibration.append(raw+rng.normal(size=raw.shape)*c['noise_std'])
    calibration=np.stack(calibration);vectors=calibration.mean(1)[:,:2]
    for split in data.values():split['speaker_vectors']=vectors[split['speaker_ids']]
    train=data['train'];mask=np.arange(train['X'].shape[1])[None,:]<train['lengths'][:,None]
    counts=np.bincount(train['frame_targets'][mask],minlength=4).astype(float)
    transition_count=np.zeros((4,4),dtype=np.int64)
    for states,n in zip(train['frame_targets'],train['lengths']):
        np.add.at(transition_count,(states[:n-1],states[1:n]),1)
    stay=(np.diag(transition_count)+1)/(transition_count.sum(1)+2)
    lm=np.bincount(train['word_indices'],minlength=len(VOCABULARY))+1
    meta=dict(vocabulary=VOCABULARY,phone_means=PHONE_MEANS,speakers=SPEAKERS,
              speaker_basis=SPEAKER_BASIS,gain_pattern=GAIN_PATTERN,
              calibration=calibration,calibration_labels=calib_labels,speaker_vectors=vectors,
              frame_counts=counts,state_prior=counts/counts.sum(),
              transition_counts=transition_count,hmm_stay=stay,
              language_counts=lm,language_prior=lm/lm.sum(),
              split_specs=[dict(name=x[0],seed=x[1],size=x[2],speakers=x[3],
                               token_duration=x[4] or c['token_duration'],
                               blank_duration=x[5] or c['blank_duration'],
                               noise_multiplier=x[6]) for x in specs])
    return data,meta

def save_data(out,data,meta):
    np.savez_compressed(out/'data.npz',**{name+'__'+key:value for name,d in data.items() for key,value in d.items()})
    arrays={k:v for k,v in meta.items() if isinstance(v,np.ndarray)}
    np.savez_compressed(out/'data_generation.npz',**arrays)
    (out/'data_generation.json').write_text(json.dumps(jsonable({k:v for k,v in meta.items() if k not in arrays}),ensure_ascii=False,indent=2),encoding='utf8')

def load_data(directory):
    directory=Path(directory);z=np.load(directory/'data.npz',allow_pickle=False);data={}
    for key in z.files:
        split,name=key.split('__',1);data.setdefault(split,{})[name]=z[key]
    meta=json.loads((directory/'data_generation.json').read_text(encoding='utf8'))
    with np.load(directory/'data_generation.npz',allow_pickle=False) as f:
        meta.update({k:f[k] for k in f.files})
    return data,meta

def initial_parameters(c):
    rng=np.random.default_rng(c['seed']+900000);H=c['hidden'];D=6*(2*c['context']+1)
    si=dict(W=rng.normal(size=(D,H))*.35,b=np.zeros(H),
            V=rng.normal(size=(H,4))*.3,c=np.zeros(4))
    aware={k:v.copy() for k,v in si.items()};aware['W']=np.r_[si['W'],np.zeros((2,H))]
    ctc=dict(W0=rng.normal(size=(6,H))/np.sqrt(6),b0=np.full(H,.05),
             Win=rng.normal(size=(H,H))/np.sqrt(H),br=np.full(H,.05),
             Rf=.25*np.eye(H)+rng.normal(size=(H,H))*.025,
             Rb=.25*np.eye(H)+rng.normal(size=(H,H))*.025,
             W5=rng.normal(size=(H,H))/np.sqrt(H),b5=np.full(H,.05),
             Wo=rng.normal(size=(H,4))*.25,bo=np.array([.5,0,0,0.]))
    return dict(frame_si=si,frame_speaker=aware,ctc_birnn=ctc)

def as_parameters(arrays,trainable=None):
    if trainable is None:trainable=list(arrays)
    return {k:torch.tensor(v,dtype=torch.float64,requires_grad=k in trainable) for k,v in arrays.items()}

def numpy_parameters(p):
    return {k:v.detach().cpu().numpy().copy() for k,v in p.items()}

def flatten(p,keys):
    return np.concatenate([p[k].detach().cpu().numpy().ravel() if torch.is_tensor(p[k]) else np.asarray(p[k]).ravel() for k in keys])

def torch_batch(d,indices=None):
    if indices is None:indices=np.arange(len(d['lengths']))
    n=d['lengths'][indices];T=int(n.max())
    return dict(X=torch.tensor(d['X'][indices,:T],dtype=torch.float64),
        lengths=torch.tensor(n,dtype=torch.long),
        frame_targets=torch.tensor(d['frame_targets'][indices,:T],dtype=torch.long),
        targets=torch.tensor(d['targets'][indices],dtype=torch.long),
        target_lengths=torch.tensor(d['target_lengths'][indices],dtype=torch.long),
        speaker_vectors=torch.tensor(d['speaker_vectors'][indices],dtype=torch.float64))

def torch_splice(X,lengths,context):
    B,T,F=X.shape;timeidx=torch.arange(T)[None,:].expand(B,T);batchidx=torch.arange(B)[:,None]
    parts=[]
    for offset in range(-context,context+1):
        idx=torch.minimum(torch.clamp(timeidx+offset,min=0),lengths[:,None]-1)
        parts.append(X[batchidx,idx])
    return torch.cat(parts,dim=-1)

def torch_forward(name,p,batch,c,return_cache=False):
    X=batch['X'];lengths=batch['lengths'];B,T,F=X.shape
    mask=torch.arange(T)[None,:]<lengths[:,None];cache={}
    if name=='ctc_birnn':
        first=torch.clamp(X@p['W0']+p['b0'],0,20)
        drive=first@p['Win']+p['br'];H=p['br'].shape[0]
        hf=torch.zeros((B,H),dtype=X.dtype);hb=hf.clone();forward=[];backward=[None]*T
        for t in range(T):
            hf=torch.where(mask[:,t,None],torch.clamp(drive[:,t]+hf@p['Rf'],0,20),torch.zeros_like(hf))
            forward.append(hf)
        for t in range(T-1,-1,-1):
            hb=torch.where(mask[:,t,None],torch.clamp(drive[:,t]+hb@p['Rb'],0,20),torch.zeros_like(hb))
            backward[t]=hb
        forward=torch.stack(forward,dim=1);backward=torch.stack(backward,dim=1)
        merged=forward+backward;top=torch.clamp(merged@p['W5']+p['b5'],0,20)
        logits=top@p['Wo']+p['bo']
        cache=dict(first=first,drive=drive,forward=forward,backward=backward,merged=merged,top=top)
    else:
        if name=='adapt_transform':X=X@p['A']+p['a'];cache['transformed_input']=X
        inp=torch_splice(X,lengths,c['context'])
        if name=='frame_speaker':
            inp=torch.cat([inp,batch['speaker_vectors'][:,None,:].expand(B,T,2)],dim=-1)
        pre=inp@p['W']+p['b'];hidden=torch.sigmoid(pre);logits=hidden@p['V']+p['c']
        cache.update(spliced=inp,preactivation=pre,hidden=hidden)
    cache['logits']=logits;cache['mask']=mask
    return (logits,cache) if return_cache else logits

def frame_loss(logits,batch,teacher=None,rho=0.):
    mask=torch.arange(logits.shape[1])[None,:]<batch['lengths'][:,None]
    lp=logits.log_softmax(-1)
    nll=-lp.gather(-1,batch['frame_targets'][...,None]).squeeze(-1)
    ce=nll[mask].mean()
    if teacher is None:return ce
    teacher=teacher[:,:logits.shape[1]]
    kl=(teacher*(teacher.log()-lp)).sum(-1)[mask].mean()
    return (1-rho)*ce+rho*kl

def ctc_loss(logits,batch):
    values=torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0,1),
        batch['targets'],batch['lengths'],batch['target_lengths'],
        blank=0,reduction='none',zero_infinity=False)
    return values.mean()

def training_loss(name,p,batch,c,teacher=None):
    logits=torch_forward(name,p,batch,c)
    if name=='ctc_birnn':return ctc_loss(logits,batch)
    return frame_loss(logits,batch,teacher,c['kld_rho'] if name=='adapt_kld' else 0.)

def target_graph(target,stay,ctc=False):
    ext=[0]
    for x in target:ext.extend([int(x),0])
    S=len(ext);A=np.zeros((S,S))
    for s in range(S):
        nxt=[]
        if s+1<S:nxt.append(s+1)
        if s+2<S and ext[s+2]!=0 and ext[s+2]!=ext[s]:nxt.append(s+2)
        if ctc:
            A[s,s]=1.
            for j in nxt:A[s,j]=1.
        elif nxt:
            A[s,s]=stay[ext[s]]
            for j in nxt:A[s,j]=(1-stay[ext[s]])/len(nxt)
        else:A[s,s]=1.
    pi=np.zeros(S);pi[:min(S,2)]=1. if ctc else .5
    return ext,A,pi

def lexical_scores(probabilities,lengths,meta,ctc=False):
    q=np.asarray(probabilities);N,T,C=q.shape
    lp=np.log(q)
    if not ctc:lp=lp-np.log(meta['state_prior'])[None,None,:]
    all_scores=[]
    for target in meta['vocabulary']:
        ext,A,pi=target_graph(target,meta['hmm_stay'],ctc)
        with np.errstate(divide='ignore'):
            la=np.log(A);lpi=np.log(pi)
        previous=lp[:,0,ext]+lpi
        for t in range(1,T):
            current=np.logaddexp.reduce(previous[:,:,None]+la[None,:,:],axis=1)+lp[:,t,ext]
            previous=np.where((t<lengths)[:,None],current,previous)
        all_scores.append(np.logaddexp.reduce(previous[:,-2:],axis=1))
    return np.stack(all_scores,axis=1)

def score_logits(name,logits,d,meta):
    p=softmax(logits);N,T,C=p.shape
    mask=np.arange(T)[None,:]<d['lengths'][:,None]
    targets=d['frame_targets'][:,:T];argmax=p.argmax(-1)
    lp=np.log(p);selected=np.take_along_axis(lp,targets[...,None],axis=-1)[...,0]
    frame_nll=float(-selected[mask].mean())
    scores=lexical_scores(p,d['lengths'],meta,name=='ctc_birnn')
    with_lm=scores+np.log(meta['language_prior'])[None,:];lex=with_lm.argmax(1)
    records=[];sum_edits=0;symbols=0;sequence_errors=0
    padded=np.zeros((N,T),dtype=np.int64);pred_lengths=np.zeros(N,dtype=np.int64)
    for i,n in enumerate(d['lengths']):
        pred=ctc_collapse(argmax[i,:n]);target=d['targets'][i,:d['target_lengths'][i]].tolist()
        dist=edit_distance(target,pred);sum_edits+=dist['distance'];symbols+=len(target)
        sequence_errors+=tuple(target)!=pred;padded[i,:len(pred)]=pred;pred_lengths[i]=len(pred)
        records.append(dict(sample=i,speaker=int(d['speaker_ids'][i]),target=target,
            greedy=list(pred),greedy_edits=dist['distance'],greedy_counts=dist['counts'],
            lexical=meta['vocabulary'][int(lex[i])],lexical_index=int(lex[i]),
            true_word_index=int(d['word_indices'][i])))
    loss=float(-scores[np.arange(N),d['word_indices']].mean()) if name=='ctc_birnn' else frame_nll
    metrics=dict(loss=loss,frame_nll=frame_nll,
        frame_accuracy=float((argmax[mask]==targets[mask]).mean()),
        greedy_symbol_error_rate=sum_edits/symbols,
        greedy_sequence_error=sequence_errors/N,
        lexical_sequence_error=float((lex!=d['word_indices']).mean()),
        mean_blank_probability=float(p[:,:,0][mask].mean()),
        mean_output_entropy=float(-(p*lp).sum(-1)[mask].mean()),
        utterances=N,frames=int(mask.sum()),reference_symbols=symbols,greedy_edit_count=sum_edits)
    arrays=dict(logits=logits,probabilities=p,lexical_log_scores=scores,
        lexical_log_scores_with_language=with_lm,lexical_indices=lex,
        greedy_labels=padded,greedy_lengths=pred_lengths)
    return metrics,arrays,records

def evaluate(name,arrays,d,c,meta):
    with torch.no_grad():
        p=as_parameters(arrays,[]);batch=torch_batch(d)
        logits=torch_forward(name,p,batch,c).cpu().numpy()
    return score_logits(name,logits,d,meta)

def adam_update(p,trainable,m,v,step,lr,c):
    before=flatten(p,trainable)
    raw=np.concatenate([p[k].grad.detach().numpy().ravel() for k in trainable])
    norm=float(np.linalg.norm(raw));clip=min(1.,c['clip_norm']/(norm+1e-6))
    b1,b2=c['adam_beta1'],c['adam_beta2'];eps=c['adam_epsilon']
    with torch.no_grad():
        for k in trainable:
            g=p[k].grad*clip;m[k].mul_(b1).add_(g,alpha=1-b1)
            v[k].mul_(b2).addcmul_(g,g,value=1-b2)
            p[k].sub_(lr*(m[k]/(1-b1**step))/(torch.sqrt(v[k]/(1-b2**step))+eps))
    after=flatten(p,trainable)
    result=dict(before=before,gradient=raw,clipped_gradient=raw*clip,
        gradient_norm=norm,clip_factor=clip,learning_rate=lr,
        first_moment=flatten(m,trainable),second_moment=flatten(v,trainable),
        after=after,step=step)
    for k in trainable:p[k].grad=None
    return result

def train_model(name,initial,trainable,train,valid,batches,c,meta,out,teacher=None):
    model_dir=out/'models'/name;model_dir.mkdir(parents=True,exist_ok=True)
    cpdir=model_dir/'checkpoints';cpdir.mkdir(exist_ok=True)
    p=as_parameters(initial,trainable);m={k:torch.zeros_like(p[k]) for k in trainable}
    v={k:torch.zeros_like(p[k]) for k in trainable}
    stage='source' if name in SOURCE_MODELS else 'adapt'
    every=c['source_evaluate_every'] if stage=='source' else c['adapt_evaluate_every']
    lr=c['ctc_learning_rate'] if name=='ctc_birnn' else c['source_learning_rate']
    if stage=='adapt':lr=c['transform_learning_rate'] if name=='adapt_transform' else c['adaptation_learning_rate']
    history=[];trace=[];checkpoint_steps=[]
    best_key=(float('inf'),float('inf'));best_step=0;best=numpy_parameters(p)
    metadata=dict(model=name,stage=stage,parameter_order=list(initial),
        parameter_shapes={k:list(val.shape) for k,val in initial.items()},
        trainable_order=trainable,trainable_shapes={k:list(initial[k].shape) for k in trainable},
        parameters=sum(val.size for val in initial.values()),
        trainable_parameters=sum(initial[k].size for k in trainable),
        learning_rate=lr,selection=['valid.lexical_sequence_error','valid.loss','earliest step'],
        loss='mean utterance CTC NLL' if name=='ctc_birnn' else
             '(1-rho) frame CE + rho KL(teacher||model)' if name=='adapt_kld' else 'mean valid-frame CE',
        evaluation_loss='mean utterance CTC NLL' if name=='ctc_birnn' else 'mean valid-frame CE',
        frame_ground_truth_available_for_training=name!='ctc_birnn',
        checkpoint_every=every)
    (model_dir/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    np.savez_compressed(model_dir/'initial.npz',**initial)
    start=time.perf_counter()
    for step in range(len(batches)+1):
        if step:
            indices=batches[step-1];batch=torch_batch(train,indices)
            if teacher is not None:teacher_batch=torch.tensor(teacher[indices,:batch['X'].shape[1]],dtype=torch.float64)
            else:teacher_batch=None
            loss=training_loss(name,p,batch,c,teacher_batch);loss.backward()
            update=adam_update(p,trainable,m,v,step,lr,c)
            if step<=20:
                update['batch_indices']=indices;update['objective_before_update']=float(loss.detach())
                trace.append(update)
            if step==1:np.savez_compressed(model_dir/'first_update.npz',**update)
        if step==0 or step%every==0 or step==len(batches):
            current=numpy_parameters(p)
            tm=evaluate(name,current,train,c,meta)[0];vm=evaluate(name,current,valid,c,meta)[0]
            row=dict(model=name,step=step)
            row.update({'train_'+k:val for k,val in tm.items()})
            row.update({'valid_'+k:val for k,val in vm.items()})
            history.append(row);checkpoint_steps.append(step)
            np.savez_compressed(cpdir/('step-%06d.npz'%step),**current)
            key=(vm['lexical_sequence_error'],vm['loss'])
            if key<best_key:
                best_key=key;best_step=step;best=current
            print(json.dumps(dict(model=name,step=step,train_loss=tm['loss'],valid_loss=vm['loss'],
                valid_lexical_error=vm['lexical_sequence_error'],valid_greedy_symbol_error=vm['greedy_symbol_error_rate'],
                seconds=time.perf_counter()-start)),flush=True)
    last=numpy_parameters(p)
    np.savez_compressed(model_dir/'best.npz',**best);np.savez_compressed(model_dir/'last.npz',**last)
    if trace:
        np.savez_compressed(model_dir/'first_twenty_updates.npz',
            **{key:np.stack([item[key] for item in trace]) for key in trace[0]})
    result=dict(metadata=metadata,best_step=best_step,best_selection=list(best_key),
                checkpoint_steps=checkpoint_steps,history=history,training_seconds=time.perf_counter()-start)
    (model_dir/'training.json').write_text(json.dumps(jsonable(result),indent=2),encoding='utf8')
    return dict(initial=initial,best=best,last=last),result

def save_evaluations(name,stages,data,c,meta,out):
    records={};selected_splits=list(data) if name in SOURCE_MODELS else [
        'target_adapt','target_valid','target_test','target_noisy','target_slow','test','unseen_speaker']
    dest=out/'models'/name/'evaluations';dest.mkdir(exist_ok=True)
    for stage,arrays in stages.items():
        records[stage]={}
        for split in selected_splits:
            metrics,values,decoded=evaluate(name,arrays,data[split],c,meta)
            stem=stage+'-'+split
            np.savez_compressed(dest/(stem+'.npz'),**values)
            (dest/(stem+'.json')).write_text(json.dumps(jsonable(dict(metrics=metrics,decoded=decoded)),ensure_ascii=False,indent=2),encoding='utf8')
            records[stage][split]=dict(metrics=metrics,npz='models/'+name+'/evaluations/'+stem+'.npz',
                                      json='models/'+name+'/evaluations/'+stem+'.json')
    return records

def save_probes(name,best,data,c,meta,out):
    destination=out/'models'/name/'probes';destination.mkdir(exist_ok=True)
    splits=['test','test_noisy','test_slow','target_test','target_noisy']
    paths=[]
    for split in splits:
        d=data[split]
        for i in range(min(c['probe_samples'],len(d['lengths']))):
            p=as_parameters(best,[]);batch=torch_batch(d,np.array([i]));batch['X'].requires_grad_(True)
            logits,cache=torch_forward(name,p,batch,c,True)
            objective=ctc_loss(logits,batch) if name=='ctc_birnn' else frame_loss(logits,batch)
            objective.backward();n=int(d['lengths'][i]);u=int(d['target_lengths'][i])
            q=logits.softmax(-1).detach().numpy()[0,:n];target=d['targets'][i,:u].tolist()
            saved={k:v.detach().numpy()[0,:n] for k,v in cache.items()}
            saved.update(input=batch['X'].detach().numpy()[0,:n],
                input_gradient=batch['X'].grad.detach().numpy()[0,:n],
                probabilities=q,target=np.array(target),frame_targets=d['frame_targets'][i,:n],
                speaker_vector=d['speaker_vectors'][i],objective=np.array(float(objective.detach())))
            if name=='ctc_birnn':
                alignment=ctc_fb(q,target)
                for key in ['alpha','beta','state_posterior','class_posterior','logit_gradient']:
                    saved['alignment_'+key]=alignment[key]
                saved['alignment_expanded']=np.array(alignment['expanded'])
            else:
                ext,A,pi=target_graph(target,meta['hmm_stay'])
                E=(q/meta['state_prior'])[:,ext].copy()
                E[-1,:-2]=0.
                alignment=hmm(pi,A,E)
                for key in ['alpha','beta','gamma','xi','viterbi_scores','backpointers']:
                    saved['alignment_'+key]=alignment[key]
                saved['alignment_best_path']=np.array(alignment['best_path'])
                saved['alignment_expanded']=np.array(ext)
                saved['alignment_transitions']=A
            path=destination/(split+'-%03d.npz'%i);np.savez_compressed(path,**saved)
            paths.append(path.relative_to(out).as_posix())
    return paths

def run_training(output,config=None):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=True)
    c=copy.deepcopy(DEFAULT_CONFIG)
    if config:c.update(config)
    torch.set_num_threads(int(c['threads']))
    torch.set_default_dtype(torch.float64)
    c['format_version']=1
    c['experiment']='synthetic six-dimensional acoustic sequences'
    c['selection']='At each saved evaluation: minimum validation lexical sequence error, then validation loss; keep earlier step on exact ties.'
    c['ctc_reduction']='none, then mean across utterances; no division by target length'
    c['frame_reduction']='mean over all real frames in the batch; padding excluded'
    c['speaker_vector']='Mean of the first two acoustic dimensions in a separate balanced unlabeled calibration recording.'
    c['runtime']=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,device='cpu',threads=torch.get_num_threads())
    (out/'config.json').write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf8')
    data,meta=make_data(c);save_data(out,data,meta)
    rng=np.random.default_rng(c['seed']+910000)
    source_batches=rng.integers(c['train_sequences'],size=(c['source_steps'],c['batch_size']),dtype=np.int64)
    rng=np.random.default_rng(c['seed']+920000)
    adapt_batch_size=min(c['batch_size'],c['adaptation_sequences'])
    adapt_batches=rng.integers(c['adaptation_sequences'],size=(c['adapt_steps'],adapt_batch_size),dtype=np.int64)
    np.savez_compressed(out/'batches.npz',source=source_batches,adaptation=adapt_batches)
    initial=initial_parameters(c);all_models={};stage_parameters={};history=[]
    overall=time.perf_counter()
    for name in SOURCE_MODELS:
        stages,result=train_model(name,initial[name],list(initial[name]),
            data['train'],data['valid'],source_batches,c,meta,out)
        stage_parameters[name]=stages
        result['evaluations']=save_evaluations(name,stages,data,c,meta,out)
        result['probes']=save_probes(name,stages['best'],data,c,meta,out)
        all_models[name]=result;history.extend(result['history'])
    si=stage_parameters['frame_si']['best']
    with torch.no_grad():
        teacher_logits=torch_forward('frame_si',as_parameters(si,[]),torch_batch(data['target_adapt']),c)
        teacher=teacher_logits.softmax(-1).numpy()
    np.savez_compressed(out/'teacher_targets.npz',target_adapt=teacher)
    for name in ADAPT_MODELS:
        initial_adapt={k:v.copy() for k,v in si.items()}
        if name=='adapt_transform':
            initial_adapt.update(A=np.eye(6),a=np.zeros(6));trainable=['A','a']
        else:trainable=list(initial_adapt)
        stages,result=train_model(name,initial_adapt,trainable,
            data['target_adapt'],data['target_valid'],adapt_batches,c,meta,out,
            teacher if name=='adapt_kld' else None)
        stage_parameters[name]=stages
        result['evaluations']=save_evaluations(name,stages,data,c,meta,out)
        result['probes']=save_probes(name,stages['best'],data,c,meta,out)
        all_models[name]=result;history.extend(result['history'])
    with (out/'history.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    result=dict(status='complete',config=c,models=all_models,
        vocabulary=meta['vocabulary'],source_models=SOURCE_MODELS,adaptation_models=ADAPT_MODELS,
        total_training_seconds=time.perf_counter()-overall,
        numerical_review='independent review is recorded separately',
        data='data.npz',data_generation='data_generation.npz',batches='batches.npz',history='history.csv')
    (out/'results.json').write_text(json.dumps(jsonable(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(dict(status='complete',directory=str(out),seconds=result['total_training_seconds'],
        best_steps={k:v['best_step'] for k,v in all_models.items()},
        main_results={k:{s:v['evaluations']['best'][s]['metrics'] for s in ['test','target_test'] if s in v['evaluations']['best']} for k,v in all_models.items()}),ensure_ascii=False),flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default=str(HERE/'training'))
    parser.add_argument('--config',default=None)
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text(encoding='utf8')) if args.config else None
    run_training(args.output,config)
