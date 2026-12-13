"""Small, fully inspectable calculations accompanying the 2023 speech lessons.

Arrays use zero-based indices. Losses use natural logarithms. These are the
explicit teaching systems defined in inputs-*.json, not pretrained checkpoints.
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np


def arr(x):
    return np.asarray(x, dtype=float)


def softmax(x, axis=-1):
    x=arr(x); e=np.exp(x-np.max(x, axis=axis, keepdims=True))
    return e/e.sum(axis=axis, keepdims=True)


def ce(logits, labels, positions=None):
    p=softmax(logits); labels=np.asarray(labels, dtype=int)
    idx=np.arange(len(labels)) if positions is None else np.asarray(positions,dtype=int)
    terms=-np.log(p[idx,labels[idx]])
    g=np.zeros_like(p); g[idx]=p[idx]; g[idx,labels[idx]]-=1
    g/=len(idx)
    return p, terms, float(terms.mean()), g


def plain(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [plain(v) for v in x]
    return x


def r01(c):
    rows=[]
    for net in c['networks']:
        length=c['samples']; jump=1; rf=1; layers=[]
        for i,(k,s) in enumerate(zip(net['kernels'],net['strides']),1):
            out=(length-k)//s+1
            rf+=(k-1)*jump; jump*=s
            layers.append(dict(layer=i,input_length=length,kernel=k,stride=s,
                               output_length=out,effective_stride=jump,receptive_field=rf))
            length=out
        rows.append(dict(name=net['name'],layers=layers,output_length=length,
                         nominal_hz=c['sample_rate']/jump,actual_frames_per_clip_second=length/(c['samples']/c['sample_rate']),
                         stride_ms=1000*jump/c['sample_rate'],receptive_ms=1000*rf/c['sample_rate'],
                         first_center_sample=(rf-1)/2,last_center_sample=(rf-1)/2+(length-1)*jump))
    return dict(duration=c['samples']/c['sample_rate'],networks=rows)


def r02(c):
    h=arr(c['context']); total_h=np.zeros_like(h); rows=[]; losses=[]
    for item in c['future_heads']:
        W=arr(item['W']); Z=arr(item['candidates']); prediction=W@h
        scores=Z@prediction; p=softmax(scores); pos=item['positive']; loss=-np.log(p[pos])
        ds=p.copy();ds[pos]-=1; ds/=len(c['future_heads'])
        dp=Z.T@ds; dW=np.outer(dp,h); dh=W.T@dp; dZ=ds[:,None]*prediction[None,:]
        total_h+=dh; losses.append(loss)
        rows.append(dict(k=item['k'],prediction=prediction,scores=scores,probabilities=p,
                         positive=pos,loss=loss,d_scores=ds,d_W=dW,d_context=dh,d_candidates=dZ,
                         updated_W=W-c['learning_rate']*dW))
    return dict(heads=rows,mean_loss=np.mean(losses),d_context=total_h,
                updated_context=h-c['learning_rate']*total_h)


def r03(c):
    x=arr(c['context']);q=arr(c['targets']); nx=np.linalg.norm(x);nq=np.linalg.norm(q,axis=1)
    similarity=(q@x)/(nx*nq);scores=similarity/c['temperature'];p=softmax(scores)
    ds=p.copy();ds[c['positive']]-=1
    dx_cos=q/(nx*nq[:,None])-similarity[:,None]*x[None,:]/nx**2
    dq_cos=x[None,:]/(nx*nq[:,None])-similarity[:,None]*q/nq[:,None]**2
    dx=(ds[:,None]*dx_cos/c['temperature']).sum(axis=0)
    dq=ds[:,None]*dq_cos/c['temperature']
    logits=arr(c['code_logits']); usage=softmax(logits); average=usage.mean(axis=0)
    N,G,V=logits.shape
    entropy=-(average*np.log(average)).sum(axis=1)
    diversity=-entropy.sum()/(G*V)
    d_average=(np.log(average)+1)/(G*V)
    du=np.broadcast_to(d_average/N,usage.shape)
    dl=usage*(du-(du*usage).sum(axis=-1,keepdims=True))
    contrastive=-np.log(p[c['positive']]);weight=c['diversity_weight']
    return dict(cosine=similarity,scores=scores,probabilities=p,contrastive_loss=contrastive,
                d_context=dx,d_targets=dq,code_probabilities=usage,mean_usage=average,entropy_per_group=entropy,
                diversity_loss=diversity,minimum_diversity_loss=-np.log(V)/V,
                total_loss=contrastive+weight*diversity,d_code_logits=weight*dl,
                updated_code_logits=logits-c['learning_rate']*weight*dl,
                updated_context=x-c['learning_rate']*dx,combinations=V**G)


def kmeans_steps(features,centers,iterations):
    x=arr(features); mu=arr(centers); rows=[]
    for it in range(iterations):
        distances=((x[:,None,:]-mu[None,:,:])**2).sum(axis=2)
        labels=distances.argmin(axis=1)
        counts=np.bincount(labels,minlength=len(mu));updated=mu.copy()
        for k in range(len(mu)):
            if counts[k]:updated[k]=x[labels==k].mean(axis=0)
        rows.append(dict(iteration=it+1,centers=mu.copy(),squared_distances=distances,labels=labels,
                         counts=counts,new_centers=updated.copy(),assigned_sse=distances[np.arange(len(x)),labels].sum()))
        mu=updated
    distances=((x[:,None,:]-mu[None,:,:])**2).sum(axis=2)
    labels=distances.argmin(axis=1)
    return dict(iterations=rows,final_centers=mu,final_distances=distances,final_labels=labels,
                final_sse=distances[np.arange(len(x)),labels].sum())


def r04(c):
    first=kmeans_steps(c['first_features'],c['first_centers'],c['iterations'])
    second=kmeans_steps(c['second_features'],c['second_centers'],c['iterations'])
    p,terms,loss,g=ce(c['student_logits'],second['final_labels'],c['masked_positions'])
    return dict(first_teacher=first,second_teacher=second,masked_positions=c['masked_positions'],
                student_probabilities=p,masked_loss_terms=terms,mean_masked_loss=loss,d_logits=g,
                updated_logits=arr(c['student_logits'])-c['learning_rate']*g)


def r05(c):
    x=arr(c['primary']);n=arr(c['secondary']);ep=np.mean(x*x);en=np.mean(n*n)
    scale=np.sqrt(ep/(10**(c['requested_db']/10)*en));a,b=c['interval']
    added=np.zeros_like(x);added[a:b]=scale*n[a:b];mixed=x+added
    interval_primary=np.sum(x[a:b]**2);interval_noise=np.sum(added[a:b]**2)
    return dict(primary_full_mean_energy=ep,secondary_full_mean_energy=en,scale=scale,
                scaled_secondary=scale*n,added_noise=added,mixed_input=mixed,
                clean_target_labels=c['clean_labels'],interval_primary_energy=interval_primary,
                interval_noise_energy=interval_noise,interval_db=10*np.log10(interval_primary/interval_noise),
                full_scaled_source_db=10*np.log10(ep/np.mean((scale*n)**2)))


def r06(c):
    x=arr(c['frames']);A=arr(c['projection']);C=arr(c['codebook']);projected=x@A.T
    v=projected/np.linalg.norm(projected,axis=1,keepdims=True)
    normalized_C=C/np.linalg.norm(C,axis=1,keepdims=True)
    dist=((v[:,None,:]-normalized_C[None,:,:])**2).sum(axis=2);labels=dist.argmin(axis=1)
    h=arr(c['masked_encoder_context']);W=arr(c['head_W']);b=arr(c['head_b']);s=h@W+b
    p,terms,loss,g=ce(s,labels,c['masked_positions']);dW=h.T@g;db=g.sum(axis=0)
    return dict(projected=projected,normalized_projected=v,normalized_codebook=normalized_C,
                squared_distances=dist,targets=labels,scores=s,probabilities=p,masked_terms=terms,loss=loss,
                d_scores=g,d_W=dW,d_b=db,d_encoder_context=g@W.T,
                teacher_projection_gradient=np.zeros_like(A),teacher_codebook_gradient=np.zeros_like(C),
                updated_W=W-c['learning_rate']*dW,updated_b=b-c['learning_rate']*db)


def r07(c):
    H=arr(c['layers']); a=softmax(c['layer_logits']); weighted=(a[:,None,None]*H).sum(axis=0)
    pooled=weighted.mean(axis=0); W=arr(c['head_W']);b=arr(c['head_b']);scores=pooled@W+b
    p=softmax(scores);g=p.copy();g[c['label']]-=1
    dpooled=W@g;da=np.einsum('ld,d->l',H.mean(axis=1),dpooled)
    dl=a*(da-a@da);dW=np.outer(pooled,g)
    return dict(weights=a,weighted_frames=weighted,pooled=pooled,scores=scores,probabilities=p,
                loss=-np.log(p[c['label']]),d_head_W=dW,d_head_b=g,d_pooled=dpooled,
                d_weights=da,d_layer_logits=dl,updated_layer_logits=arr(c['layer_logits'])-c['learning_rate']*dl,
                updated_head_W=W-c['learning_rate']*dW,updated_head_b=b-c['learning_rate']*g,
                frozen_encoder_layers=H)


def r08(c):
    genuine=arr(c['genuine']);impostor=arr(c['impostor']);all_scores=np.r_[genuine,impostor]
    thresholds=[float(all_scores.max()+1)]+sorted(set(all_scores.tolist()),reverse=True)+[float(all_scores.min()-1)]
    rows=[]
    for t in thresholds:
        fr=int(np.sum(genuine<t));fa=int(np.sum(impostor>=t))
        rows.append(dict(threshold=t,false_rejects=fr,false_accepts=fa,
                         FRR=fr/len(genuine),FAR=fa/len(impostor)))
    exact=next((r for r in rows if r['FRR']==r['FAR']),None)
    if exact: result=dict(method='exact threshold',rate=exact['FAR'],threshold=exact['threshold'])
    else:
        for left,right in zip(rows,rows[1:]):
            dl=left['FAR']-left['FRR'];dr=right['FAR']-right['FRR']
            if dl<0<dr:
                mix=-dl/(dr-dl)
                result=dict(method='randomized mixture of adjacent operating points',
                            rate=(1-mix)*left['FAR']+mix*right['FAR'],
                            upper_threshold=left['threshold'],lower_threshold=right['threshold'],lower_weight=mix)
                break
    return dict(accept_rule='score >= threshold',thresholds=rows,EER=result)


def collapse(path,blank=0):
    runs=[x for i,x in enumerate(path) if i==0 or x!=path[i-1]]
    return [x for x in runs if x!=blank]


def r09(c):
    logits=arr(c['logits']);p=softmax(logits);T,V=p.shape;target=c['target'];rows=[];total=0.;occupancy=np.zeros_like(p)
    for path in itertools.product(range(V),repeat=T):
        probability=float(np.prod([p[t,k] for t,k in enumerate(path)]));out=collapse(path)
        match=out==target
        rows.append(dict(path=path,collapsed=out,probability=probability,matched=match))
        if match:
            total+=probability
            for t,k in enumerate(path):occupancy[t,k]+=probability
    posterior=occupancy/total;extended=[0]
    for k in target:extended.extend([k,0])
    alpha=np.zeros((T,len(extended)));alpha[0,0]=p[0,0]
    if target:alpha[0,1]=p[0,target[0]]
    for t in range(1,T):
        for s,k in enumerate(extended):
            incoming=alpha[t-1,s]
            if s>0:incoming+=alpha[t-1,s-1]
            if s>1 and k!=0 and k!=extended[s-2]:incoming+=alpha[t-1,s-2]
            alpha[t,s]=incoming*p[t,k]
    d= p-posterior
    return dict(probabilities=p,paths=rows,extended_labels=extended,forward=alpha,
                target_probability=total,forward_probability=alpha[-1,-2:].sum() if target else alpha[-1,0],
                loss=-np.log(total),posterior_state_occupancy=posterior,d_logits=d,
                updated_logits=logits-c['learning_rate']*d)


def r10(c):
    n=arr(c['amounts']);p=n/n.sum();powered=p**c['alpha'];q=powered/powered.sum()
    return dict(natural_probabilities=p,power_values=powered,sampling_probabilities=q,
                expected_draws=c['draws']*q,relative_sampling_multiplier=q/p,
                total_input=float(n.sum()),alpha=c['alpha'])


def g01(c):
    units=c['units']; runs=[]
    for t,k in enumerate(units):
        if runs and runs[-1]['unit']==k:
            runs[-1]['frames']+=1;runs[-1]['end_frame']=t+1
        else:runs.append(dict(unit=k,frames=1,start_frame=t,end_frame=t+1))
    bits=math.ceil(math.log2(c['vocabulary']));duration=len(units)/c['frame_rate']
    duration_bits=math.ceil(math.log2(max(x['frames'] for x in runs)+1))
    counts=np.bincount(units,minlength=c['vocabulary']);probs=counts[counts>0]/len(units)
    for row in runs:row['seconds']=row['frames']/c['frame_rate']
    return dict(runs=runs,deduplicated=[r['unit'] for r in runs],reconstructed=[r['unit'] for r in runs for _ in range(r['frames'])],
                duration=duration,bits_per_unit=bits,original_bits=len(units)*bits,
                unit_only_bits=len(runs)*bits,duration_bits_per_run=duration_bits,
                units_and_runs_bits=len(runs)*(bits+duration_bits),original_bps=c['frame_rate']*bits,
                deduplicated_units_bps=len(runs)*bits/duration,unit_entropy_bits=-np.sum(probs*np.log2(probs)))


def g02(c):
    rows=[];matrix=arr(c['transition_logits'])
    for temperature in c['temperatures']:
        initial_p=softmax(arr(c['bos_logits'])/temperature);steps=[];previous=None;tokens=[];logp=0.
        for t,u in enumerate(c['uniforms']):
            logits=arr(c['bos_logits']) if previous is None else matrix[previous]
            p=softmax(logits/temperature);cdf=np.cumsum(p);choice=int(np.searchsorted(cdf,u,side='right'))
            steps.append(dict(step=t,previous=previous,logits=logits,probabilities=p,cdf=cdf,uniform=u,chosen=choice,
                              negative_log_probability=-np.log(p[choice])))
            tokens.append(choice);logp+=np.log(p[choice]);previous=choice
        rows.append(dict(temperature=temperature,bos_probabilities=initial_p,
                         bos_entropy_bits=-np.sum(initial_p*np.log2(initial_p)),steps=steps,tokens=tokens,
                         sequence_probability=np.exp(logp),sequence_log_probability=logp))
    return dict(variants=rows)


def g03(c):
    amplitudes=arr(c['amplitudes']);f0=arr(c['pitch_hz']);n=c['samples_per_frame'];sr=c['sample_rate']
    amp=np.repeat(amplitudes,n);freq=np.repeat(f0,n);time=np.arange(len(amp))/sr
    def synth(pitch_scale,harmonics):
        f=freq*pitch_scale;phase=2*np.pi*(np.cumsum(f)-f)/sr
        components=np.stack([amp*w*np.sin((k+1)*phase) for k,w in enumerate(harmonics)])
        return dict(frequency=f,phase=phase,harmonic_components=components,waveform=components.sum(axis=0))
    base=synth(1,c['speaker_harmonics']);pitch=synth(c['pitch_scale'],c['speaker_harmonics'])
    voice=synth(1,c['other_speaker_harmonics'])
    return dict(time_seconds=time,content_amplitudes=amp,base=base,changed_pitch=pitch,changed_speaker=voice,
                pitch_waveform_mse=np.mean((base['waveform']-pitch['waveform'])**2),
                speaker_waveform_mse=np.mean((base['waveform']-voice['waveform'])**2))


def g04(c):
    raw=c['sample_rate']*c['pcm_bits']*c['channels'];pitch_bits=math.ceil(math.log2(c['pitch_vocabulary']))
    pitch_bps=c['pitch_rate']*pitch_bits;speaker_bits=c['speaker_dimensions']*c['speaker_component_bits'];rows=[]
    for K in c['content_vocabularies']:
        content_bits=math.ceil(math.log2(K));content_bps=c['content_rate']*content_bits
        total=content_bps+pitch_bps;speaker_amortized=speaker_bits/c['duration_seconds']
        rows.append(dict(content_vocabulary=K,content_bits_per_frame=content_bits,content_bps=content_bps,
                         pitch_bps=pitch_bps,content_pitch_bps=total,speaker_amortized_bps=speaker_amortized,
                         total_with_speaker_bps=total+speaker_amortized,
                         raw_to_content_pitch_ratio=raw/total,total_bits=(total+speaker_amortized)*c['duration_seconds']))
    return dict(raw_pcm_bps=raw,pitch_bits_per_frame=pitch_bits,speaker_bits_once=speaker_bits,rows=rows)


def g05(c):
    target=c['target']; corrupted=list(target)
    for start,end in sorted(c['masked_spans'],reverse=True):corrupted[start:end]=['<mask>']
    h=arr(c['decoder_features']);W=arr(c['head_W']);b=arr(c['head_b']);logits=h@W+b
    labels=[c['vocabulary'].index(k) for k in target];p,terms,loss,g=ce(logits,labels)
    return dict(corrupted_input=corrupted,teacher_forcing_input=['<BOS>']+target[:-1],target=target,
                logits=logits,probabilities=p,loss_terms=terms,mean_loss=loss,d_logits=g,
                d_W=h.T@g,d_b=g.sum(axis=0),d_decoder_features=g@W.T,
                updated_W=W-c['learning_rate']*(h.T@g),updated_b=b-c['learning_rate']*g.sum(axis=0))


def g06(c):
    X=arr(c['speech_features']);Wh=arr(c['W_hidden']);bh=arr(c['b_hidden']);Wt=arr(c['W_text']);bt=arr(c['b_text'])
    A=arr(c['bridge']);B=arr(c['unit_alignment']);Wu=arr(c['W_unit']);bu=arr(c['b_unit']);weight=c['text_weight']
    pre=X@Wh+bh;H=np.tanh(pre);st=H@Wt+bt;pt,lt,Lt,gt=ce(st,c['text_labels'])
    Z=H@A;C=B@Z;su=C@Wu+bu;pu,lu,Lu,gu=ce(su,c['unit_labels'])
    dC=gu@Wu.T;dZ=B.T@dC;dHunit=dZ@A.T;dHtext=weight*(gt@Wt.T)
    dpreunit=dHunit*(1-H**2);dpretext=dHtext*(1-H**2);dpre=dpreunit+dpretext
    grads=dict(W_hidden=X.T@dpre,b_hidden=dpre.sum(axis=0),W_text=weight*H.T@gt,b_text=weight*gt.sum(axis=0),
               bridge=H.T@dZ,W_unit=C.T@gu,b_unit=gu.sum(axis=0))
    parameters=dict(W_hidden=Wh,b_hidden=bh,W_text=Wt,b_text=bt,bridge=A,W_unit=Wu,b_unit=bu)
    return dict(hidden_preactivation=pre,hidden=H,text_logits=st,text_probabilities=pt,text_loss_terms=lt,text_loss=Lt,
                bridge_states=Z,unit_context=C,unit_logits=su,unit_probabilities=pu,unit_loss_terms=lu,unit_loss=Lu,
                total_loss=weight*Lt+Lu,d_unit_context=dC,d_bridge_states=dZ,d_hidden_from_text=dHtext,
                d_hidden_from_units=dHunit,d_preactivation=dpre,gradients=grads,
                text_contribution_d_W_hidden=X.T@dpretext,unit_contribution_d_W_hidden=X.T@dpreunit,
                unit_contribution_d_W_text=np.zeros_like(Wt),
                updated_parameters={k:v-c['learning_rate']*grads[k] for k,v in parameters.items()})


def g07(c):
    z=arr(c['features']);r=z.copy();reconstruction=np.zeros_like(z);stages=[];indices=[]
    for j,codebook in enumerate(c['codebooks']):
        C=arr(codebook);dist=((r[:,None,:]-C[None,:,:])**2).sum(axis=2);ids=dist.argmin(axis=1);selected=C[ids]
        before=r.copy();reconstruction=reconstruction+selected;r=r-selected;indices.append(ids)
        stages.append(dict(codebook=j,residual_before=before,squared_distances=dist,selected_indices=ids,
                           selected_vectors=selected,reconstruction=reconstruction.copy(),residual_after=r.copy(),
                           squared_error_per_frame=(r*r).sum(axis=1),mean_squared_error=np.mean(r*r)))
    return dict(stages=stages,indices_time_by_codebook=np.stack(indices,axis=1),final_reconstruction=reconstruction,
                final_residual=r,bits_per_frame=sum(math.ceil(math.log2(len(C))) for C in c['codebooks']))


def g08(c):
    sec=c['duration_seconds'];prompt=c['prompt_seconds'];qs=c['coarse_codebooks'];Q=c['total_codebooks'];N=c['codebook_size']
    sr=c['semantic_rate'];ar=c['acoustic_rate'];ids=c['tiny_codes'];coarse=[];fine=[]
    for t,row in enumerate(ids):
        for q,k in enumerate(row):
            item=dict(time=t,codebook=q,code=k,offset_index=q*c['tiny_codebook_size']+k)
            (coarse if q<c['tiny_coarse_codebooks'] else fine).append(item)
    bits=math.ceil(math.log2(N))
    return dict(semantic_nominal_before_dedup=sec*sr,prompt_semantic_nominal_before_dedup=prompt*sr,
                acoustic_frames=sec*ar,prompt_acoustic_frames=prompt*ar,
                coarse_tokens_all=sec*ar*qs,fine_tokens_all=sec*ar*(Q-qs),
                new_coarse_token_positions=(sec-prompt)*ar*qs,new_fine_token_positions=(sec-prompt)*ar*(Q-qs),
                coarse_bps=ar*qs*bits,all_acoustic_bps=ar*Q*bits,
                tiny_coarse_order=coarse,tiny_fine_order=fine,
                fine_chunk_seconds=c['fine_chunk_seconds'],fine_chunk_boundaries=list(np.arange(0,sec,c['fine_chunk_seconds']))+[sec])


def g09(c):
    transition=arr(c['ar_transition']);phone=arr(c['phone_features']);E=arr(c['embeddings']);prompt=np.asarray(c['prompt_codes'],dtype=int)
    T=len(phone);K=E.shape[0];Q=1+len(c['nar_heads']);codes=np.zeros((T,Q),dtype=int);previous=int(prompt[-1,0]);ar=[];logp=0.
    for t,u in enumerate(c['uniforms']):
        score=transition[previous]+arr(c['ar_phone_logits'])[t];p=softmax(score);cdf=np.cumsum(p)
        choice=int(np.searchsorted(cdf,u,side='right'));codes[t,0]=choice;logp+=np.log(p[choice])
        ar.append(dict(time=t,previous_code=previous,scores=score,probabilities=p,uniform=u,chosen=choice))
        previous=choice
    prompt_embedding=E[prompt].mean(axis=(0,1));nar=[]
    for q,head in enumerate(c['nar_heads'],1):
        previous_embedding=E[codes[:,:q]].sum(axis=1);context=previous_embedding+prompt_embedding+phone
        scores=context@arr(head['W'])+arr(head['b']);p=softmax(scores);chosen=p.argmax(axis=1);codes[:,q]=chosen
        logp+=np.log(p[np.arange(T),chosen]).sum()
        nar.append(dict(codebook=q,previous_embedding_sum=previous_embedding,context=context,scores=scores,probabilities=p,chosen=chosen))
    return dict(prompt_embedding=prompt_embedding,ar_steps=ar,nar_rounds=nar,codes_time_by_codebook=codes,
                joint_log_probability=logp,joint_probability=np.exp(logp),ar_sequential_calls=T,
                nar_parallel_time_calls=Q-1,total_predicted_tokens=T*Q)


def g10(c):
    gradients=arr(c['loss_gradients']);weights=arr(c['weights']);norms=np.linalg.norm(gradients,axis=1)
    ema=c['ema_beta']*arr(c['previous_ema_norms'])+(1-c['ema_beta'])*norms
    allocation=c['R']*weights/weights.sum();factors=allocation/ema
    adjusted=factors[:,None]*gradients;combined=adjusted.sum(axis=0)
    return dict(raw_norms=norms,new_ema_norms=ema,allocated_norm_targets=allocation,scales=factors,
                adjusted_gradients=adjusted,actual_adjusted_norms=np.linalg.norm(adjusted,axis=1),
                combined_gradient=combined,combined_norm=np.linalg.norm(combined),
                updated_waveform=arr(c['waveform'])-c['learning_rate']*combined)


def word_alignment(reference,hypothesis):
    n=len(reference);m=len(hypothesis);dp=np.zeros((n+1,m+1),dtype=int)
    dp[:,0]=np.arange(n+1);dp[0,:]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            dp[i,j]=min(dp[i-1,j-1]+(reference[i-1]!=hypothesis[j-1]),dp[i-1,j]+1,dp[i,j-1]+1)
    rows=[];i=n;j=m
    while i or j:
        if i and j and dp[i,j]==dp[i-1,j-1]+(reference[i-1]!=hypothesis[j-1]):
            rows.append(dict(operation='correct' if reference[i-1]==hypothesis[j-1] else 'substitution',reference=reference[i-1],hypothesis=hypothesis[j-1]));i-=1;j-=1
        elif i and dp[i,j]==dp[i-1,j]+1:
            rows.append(dict(operation='deletion',reference=reference[i-1],hypothesis=None));i-=1
        else:
            rows.append(dict(operation='insertion',reference=None,hypothesis=hypothesis[j-1]));j-=1
    rows.reverse();counts={k:sum(x['operation']==k for x in rows) for k in ['correct','substitution','deletion','insertion']}
    return dict(reference=reference,hypothesis=hypothesis,edit_table=dp,alignment=rows,counts=counts,
                errors=int(dp[-1,-1]),reference_words=n,WER=dp[-1,-1]/n)


def u01(c):
    rows=[word_alignment(x['reference'],x['hypothesis']) for x in c['utterances']]
    errors=sum(r['errors'] for r in rows);words=sum(r['reference_words'] for r in rows)
    return dict(utterances=rows,total_errors=errors,total_reference_words=words,corpus_WER=errors/words,
                unweighted_utterance_mean_WER=np.mean([r['WER'] for r in rows]))


def u02(c):
    vocabulary=c['vocabulary'];labels=[vocabulary.index(x) for x in c['target_tokens']]
    included=np.flatnonzero(c['loss_mask']);p,terms,loss,g=ce(c['logits'],labels,included)
    all_terms=-np.log(p[np.arange(len(labels)),labels]);rows=[]
    for i,k in enumerate(labels):rows.append(dict(position=i,target=vocabulary[k],probability=p[i,k],included=bool(c['loss_mask'][i]),
                                               negative_log_probability=all_terms[i],weighted_loss_term=all_terms[i]/len(included) if c['loss_mask'][i] else 0.))
    return dict(probabilities=p,positions=rows,loss_terms_included=terms,mean_loss=loss,d_logits=g,
                updated_logits=arr(c['logits'])-c['learning_rate']*g,
                task_examples=c['task_examples'])


def u03(c):
    from fractions import Fraction
    duration=Fraction(str(c['duration_seconds']));window=Fraction(str(c['window_seconds']));tick=Fraction(str(c['timestamp_step_seconds']))
    rows=[];start=Fraction(0)
    for last in c['last_timestamp_ticks']:
        end=min(start+window,duration);next_start=min(start+last*tick,duration)
        rows.append(dict(start=float(start),end=float(end),audio_seconds=float(end-start),
                         start_sample=int(start*c['sample_rate']),end_sample=int(end*c['sample_rate']),
                         predicted_last_local_tick=last,predicted_last_local_seconds=float(last*tick),
                         next_start=float(next_start),overlap_seconds=float(max(Fraction(0),end-next_start))))
        start=next_start
    time_rows=[]
    for value in c['example_times']:
        original=Fraction(str(value));ratio=original/tick;rounded=(ratio.numerator*2+ratio.denominator)//(2*ratio.denominator)
        rounded=min(int(window/tick),max(0,rounded));reconstructed=rounded*tick
        time_rows.append(dict(original_seconds=float(original),tick=rounded,reconstructed_seconds=float(reconstructed),error_seconds=float(reconstructed-original)))
    samples=int(window*c['sample_rate']);mel=samples//c['mel_hop_samples']
    return dict(windows=rows,total_covered_end=float(rows[-1]['end']),timestamp_values=int(window/tick)+1,
                timestamp_quantization=time_rows,full_window_samples=samples,mel_positions=mel,
                encoder_positions=math.ceil(mel/c['encoder_stride']),encoder_step_ms=1000*c['mel_hop_samples']*c['encoder_stride']/c['sample_rate'])


def u04(c):
    h=arr(c['hours']);total=h.sum();metric=[]
    for row in c['comparisons']:
        before=row['before'];after=row['after']
        metric.append(dict(name=row['name'],before=before,after=after,absolute_percentage_points=before-after,
                           relative_error_reduction=(before-after)/before))
    base=c['base_updates']*c['base_batch'];v2=c['v2_updates']*c['v2_batch']
    return dict(total_hours=total,data_fractions=h/total,data_percentages=100*h/total,
                metric_comparisons=metric,mean_relative_error_reduction=np.mean([r['relative_error_reduction'] for r in metric]),
                reduction_of_mean_error=(np.mean([r['before'] for r in metric])-np.mean([r['after'] for r in metric]))/np.mean([r['before'] for r in metric]),
                base_segment_exposures=base,v2_segment_exposures=v2,exposure_ratio=v2/base,
                base_audio_hours_seen=base*c['segment_seconds']/3600,v2_audio_hours_seen=v2*c['segment_seconds']/3600,
                adapter_parameters=c['base_parameters']*c['adapter_fraction'])


def u05(c):
    Q=arr(c['shared_encoder']);Wr=arr(c['rq_head']);br=arr(c['rq_bias']);Wt=arr(c['text_head']);bt=arr(c['text_bias'])
    context_mix=arr(c['shared_context_mix'])
    E=arr(c['text_embeddings']);B=arr(c['text_projection']);paired=arr(c['paired_speech_features']);raw=arr(c['unpaired_speech_features'])
    index=np.repeat(np.arange(len(E)),c['durations']);M=np.eye(len(E))[index];expanded=M@E;text=expanded@B
    masked_raw=raw.copy();masked_raw[c['speech_masked_positions']]=0
    masked_text=text.copy();masked_text[c['text_masked_positions']]=0
    def branch(features,W,b,labels,weight,positions=None):
        contextualized=context_mix@features;H=contextualized@Q;s=H@W+b
        p,terms,loss,g=ce(s,labels,positions);g=weight*g;dh=g@W.T
        return dict(contextualized_input=contextualized,hidden=H,logits=s,probabilities=p,terms=terms,loss=loss,weighted_loss=weight*loss,
                    d_head=H.T@g,d_bias=g.sum(axis=0),d_shared_encoder=contextualized.T@dh,d_features=context_mix.T@dh@Q.T)
    rq=branch(masked_raw,Wr,br,c['rq_labels'],c['rq_weight'],c['speech_masked_positions'])
    asr=branch(paired,Wt,bt,c['paired_labels'],c['paired_weight'])
    txt=branch(masked_text,Wt,bt,c['text_labels'],c['text_weight'])
    diff=text-paired;match=.5*np.sum(diff*diff)/len(paired);dmatch=c['matching_weight']*diff/len(paired)
    dtext=txt['d_features'].copy();dtext[c['text_masked_positions']]=0;dtext+=dmatch
    grads=dict(shared_encoder=rq['d_shared_encoder']+asr['d_shared_encoder']+txt['d_shared_encoder'],
               rq_head=rq['d_head'],rq_bias=rq['d_bias'],text_head=asr['d_head']+txt['d_head'],
               text_bias=asr['d_bias']+txt['d_bias'],text_projection=expanded.T@dtext,
               text_embeddings=M.T@dtext@B.T)
    parameters=dict(shared_encoder=Q,rq_head=Wr,rq_bias=br,text_head=Wt,text_bias=bt,text_projection=B,text_embeddings=E)
    return dict(duration_expansion=M,expanded_text=expanded,projected_text=text,masked_text=masked_text,masked_speech=masked_raw,
                unpaired_speech_branch=rq,paired_speech_branch=asr,unpaired_text_branch=txt,
                matching_difference=diff,matching_loss=match,weighted_matching_loss=c['matching_weight']*match,
                matching_gradient_text=dmatch,matching_gradient_paired_speech=np.zeros_like(paired),
                total_loss=rq['weighted_loss']+asr['weighted_loss']+txt['weighted_loss']+c['matching_weight']*match,
                gradients=grads,updated_parameters={k:v-c['learning_rate']*grads[k] for k,v in parameters.items()})


def u06(c):
    n=c['frames'];i=np.arange(n);local=(np.abs(i[:,None]-i[None,:])<=c['local_radius'])
    chunk=(i[:,None]//c['chunk_frames']==i[None,:]//c['chunk_frames']);conv=(np.abs(i[:,None]-i[None,:])<=c['convolution_radius'])
    def reach(block):
        R=np.eye(n,dtype=bool);layers=[]
        for layer in range(c['layers']):
            R=(block.astype(int)@R.astype(int))>0
            layers.append(dict(layer=layer+1,matrix=R.astype(int),reachable=[np.flatnonzero(r).tolist() for r in R],counts=R.sum(axis=1)))
        return layers
    paper=c['paper_example'];span=2*paper['local_radius']*paper['layers']+1
    return dict(local_attention_mask=local.astype(int),chunk_attention_mask=chunk.astype(int),convolution_mask=conv.astype(int),
                local_attention_only=reach(local),chunk_attention_only=reach(chunk),
                chunk_then_convolution=reach((conv.astype(int)@chunk.astype(int))>0),
                local_attention_scores_per_layer=int(local.sum()),chunk_attention_scores_per_layer=int(chunk.sum()),
                full_attention_scores_per_layer=n*n,paper_attention_only_receptive_frames=span,
                paper_attention_only_receptive_seconds=span*paper['frame_step_seconds'])


CALCULATORS={f'R{i:02d}':f for i,f in enumerate([r01,r02,r03,r04,r05,r06,r07,r08,r09,r10],1)}
CALCULATORS.update({f'G{i:02d}':f for i,f in enumerate([g01,g02,g03,g04,g05,g06,g07,g08,g09,g10],1)})
CALCULATORS.update({f'U{i:02d}':f for i,f in enumerate([u01,u02,u03,u04,u05,u06],1)})


def calculate(config):
    return {cid:dict(title=c['title'],input=c,result=plain(CALCULATORS[cid](c)))
            for cid,c in config.items()}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();config=json.loads(args.config.read_text(encoding='utf-8'))
    result=calculate(config);args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('calculated',len(result),'cases:',', '.join(result),flush=True)


if __name__=='__main__':main()
