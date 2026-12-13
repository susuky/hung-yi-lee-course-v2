"""Eight reproducible, explicitly specified Moshi/audio-LM teaching calculations."""
import json, math, sys
from pathlib import Path
from fractions import Fraction
import numpy as np

def arr(x): return np.asarray(x,dtype=float)
def plain(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [plain(v) for v in x]
    return x
def softmax(z):
    e=np.exp(z-np.max(z,axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def F(x): return Fraction(str(x))
def fmat(x): return [[F(v) for v in r] for r in x]
def mm(a,b): return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]

def group1(c):
    cases=[]
    for z in c['codecs']:
        fs=F(z['sample_rate']);hop=math.prod(z['strides']);fps=fs/hop
        bits=(int(z['codebook_size'])-1).bit_length();frames=math.ceil(F(c['seconds'])*fps)
        cases.append(dict(name=z['name'],hop_samples=hop,frames_per_second=float(fps),bits_per_code=bits,
            tokens_per_second=float(fps*z['codebooks']),bits_per_second=float(fps*z['codebooks']*bits),
            seconds=c['seconds'],frames=frames,tokens=frames*z['codebooks'],payload_bits=frames*z['codebooks']*bits,
            frame_ms=float(1000/fps)))
    wave=c['waveform_sample_rate']*c['seconds'];letters=c['text_characters_per_second']*c['seconds']
    fps=F(c['moshi_fps']);q=c['moshi_codebooks'];duration=F(c['seconds'])
    return dict(codecs=cases,waveform_steps=wave,text_characters=letters,
        waveform_steps_per_character=wave/letters,
        moshi_audio_streams=2*q,moshi_total_streams=2*q+1,
        temporal_calls=math.ceil(duration*fps),one_voice_audio_predictions=math.ceil(duration*fps)*q,
        two_voice_audio_training_targets=math.ceil(duration*fps)*2*q,
        all_training_targets=math.ceil(duration*fps)*(2*q+1),
        sampled_text_and_own_targets=math.ceil(duration*fps)*(q+1),
        forced_user_targets=math.ceil(duration*fps)*q,
        latency=[dict(acoustic_delay_frames=d,codec_frame_ms=float(1000/fps),
            complete_frame_latency_ms=float((d+1)*1000/fps)) for d in c['acoustic_delays']])

def rvq_exact(vectors,books):
    residual=[r[:] for r in vectors];reconstruction=[[F(0) for _ in r] for r in vectors];stages=[]
    for book in books:
        cb=fmat(book);dist=[];ids=[];chosen=[];before=[r[:] for r in residual]
        for r in residual:
            ds=[sum((x-y)**2 for x,y in zip(r,e)) for e in cb]
            k=min(range(len(ds)),key=lambda k:(ds[k],k));dist.append(ds);ids.append(k);chosen.append(cb[k])
        residual=[[x-y for x,y in zip(r,e)] for r,e in zip(residual,chosen)]
        reconstruction=[[x+y for x,y in zip(r,e)] for r,e in zip(reconstruction,chosen)]
        fl=lambda m:[[float(v) for v in r] for r in m]
        stages.append(dict(input=fl(before),squared_distances=fl(dist),indices=ids,chosen=fl(chosen),residual=fl(residual)))
    return stages,np.array([[float(v) for v in r] for r in reconstruction])

def group2(c):
    x=fmat(c['x']);ps=fmat(c['semantic_projection']);pa=fmat(c['acoustic_projection'])
    st=mm(x,[list(r) for r in zip(*ps)]);at=mm(x,[list(r) for r in zip(*pa)])
    ss,qs=rvq_exact(st,[c['semantic_book']]);aa,qa=rvq_exact(at,c['acoustic_books'])
    recon=qs+qa;err=recon-arr(c['x']);mse=np.mean(err**2)
    w=arr(c['distill_projection']);t=arr(c['teacher']);z=qs@w.T
    zn=np.linalg.norm(z,axis=1);tn=np.linalg.norm(t,axis=1);cos=np.sum(z*t,axis=1)/(zn*tn)
    gz=(-t/(zn*tn)[:,None]+cos[:,None]*z/(zn**2)[:,None])/len(z)
    gw=gz.T@qs;gqs=gz@w;weight=c['distill_weight']
    grecon=2*err/err.size
    return plain(dict(semantic_target=st and [[float(v) for v in r] for r in st],
        acoustic_target=[[float(v) for v in r] for r in at],semantic_stages=ss,acoustic_stages=aa,
        semantic_quantized=qs,acoustic_quantized=qa,reconstruction=recon,error=err,mse=mse,
        projected_semantic=z,projected_norm=zn,teacher_norm=tn,cosine=cos,
        cosine_loss=np.mean(1-cos),gradient_projected_semantic=gz,gradient_distill_projection=gw,
        gradient_semantic_quantized=gqs,gradient_reconstruction=grecon,
        weighted_total_loss=mse+weight*np.mean(1-cos),
        weighted_gradient_semantic_output=grecon+weight*gqs,
        weighted_gradient_acoustic_output=grecon,
        weighted_gradient_distill_projection=weight*gw))

def group3(c):
    fps=F(c['fps']);T=c['frames'];Q=len(c['own_codes'][0]);tau=c['delay_frames']
    text=['PAD']*T;wordrows=[]
    for w in c['words']:
        ix=math.floor(F(w['seconds'])*fps)
        if ix==0:
            text[0]='EPAD';ix=1
        elif text[ix-1]=='PAD':text[ix-1]='EPAD'
        for j,tok in enumerate(w['pieces']):text[ix+j]=tok
        wordrows.append(dict(seconds=w['seconds'],nominal_index=math.floor(F(w['seconds'])*fps),
            first_piece_index=ix,pieces=w['pieces']))
    names=['text']+['own_semantic']+[f'own_acoustic_{q}' for q in range(1,Q)]+['user_semantic']+[f'user_acoustic_{q}' for q in range(1,Q)]
    rows=[]
    for s in range(T+tau):
        row=[text[s] if s<T else 'PAD']
        for side in ['own_codes','user_codes']:
            row.append(c[side][s][0] if s<T else 'FLUSH')
            row += [c[side][s-tau][q] if 0<=s-tau<T else 'START' for q in range(1,Q)]
        rows.append(dict(step=s,step_start_seconds=float(F(s)/fps),values=row))
    counts={'user_only':0,'own_only':0,'overlap':0,'silence':0};states=[]
    for i,(u,a) in enumerate(zip(c['user_active'],c['own_active'])):
        k='overlap' if u and a else 'user_only' if u else 'own_only' if a else 'silence'
        counts[k]+=1;states.append(dict(frame=i,state=k))
    totals={k:dict(frames=v,seconds=float(F(v)/fps)) for k,v in counts.items()}
    un=counts['user_only']+counts['own_only']+counts['overlap']
    return dict(frame_seconds=float(1/fps),stream_count=2*Q+1,stream_names=names,text_tokens=text,words=wordrows,
        scheduled_rows=rows,alignment_rows=states,activity=totals,overlap_fraction_of_all_frames=counts['overlap']/T,
        overlap_fraction_of_speech_union=counts['overlap']/un,pad_count=text.count('PAD'),epad_count=text.count('EPAD'),
        text_pad_fraction=text.count('PAD')/T,
        inference_sampled_depth_indices=list(range(Q+1)),inference_forced_depth_indices=list(range(Q+1,2*Q+1)),
        asr_text_delay_frames=math.floor(F(c['asr_lookahead_seconds'])*fps),
        tts_audio_delay_frames=math.floor(F(c['tts_lookahead_seconds'])*fps))

def hierarchical_eval(c,theta):
    E=arr(c['embedding']);Y=np.array(c['targets'],int);T,K=Y.shape;D=E.shape[1];V=len(E)
    A=theta[:D*D].reshape(D,D);b=theta[D*D:D*D+D]
    rest=theta[D*D+D:].reshape(K,V*D+V)
    W=rest[:,:V*D].reshape(K,V,D);bo=rest[:,V*D:]
    weights=arr(c['stream_weights']);ga=np.zeros_like(A);gb=np.zeros_like(b);gw=np.zeros_like(W);gbo=np.zeros_like(bo)
    context=arr(c['initial_context']);rows=[];loss=0.
    for t in range(T):
        pre=A@context+b;h=np.tanh(pre);gh=np.zeros(D);prefix=np.zeros(D)
        for k in range(K):
            u=h+prefix+arr(c['depth_offsets'][k]);z=W[k]@u+bo[k];pr=softmax(z)
            ce=-np.log(pr[Y[t,k]]);factor=weights[k]/T;loss+=factor*ce
            dz=pr.copy();dz[Y[t,k]]-=1;dz*=factor
            gw[k]+=np.outer(dz,u);gbo[k]+=dz;du=W[k].T@dz;gh+=du
            rows.append(dict(time=t,depth=k,target=int(Y[t,k]),weight=weights[k],context=context.copy(),
                temporal_pre=pre.copy(),temporal_hidden=h.copy(),earlier_depth_embedding=prefix.copy(),
                depth_input=u,logits=z,probabilities=pr,ce=ce,weighted_loss=factor*ce,gradient_logits=dz,gradient_hidden_contribution=du))
            prefix+=E[Y[t,k]]
        dpre=gh*(1-h*h);ga+=np.outer(dpre,context);gb+=dpre
        context=context+E[Y[t]].sum(axis=0)
    g=np.concatenate([ga.ravel(),gb,(np.concatenate([gw.reshape(K,V*D),gbo],axis=1)).ravel()])
    return loss,g,rows

def group4(c):
    theta=arr(c['parameters']);init=hierarchical_eval(c,theta);trace=[]
    for step in range(c['updates']):
        loss,g,rows=hierarchical_eval(c,theta);new=theta-c['learning_rate']*g;after=hierarchical_eval(c,new)[0]
        trace.append(dict(step=step+1,parameters_before=theta,loss_before=loss,gradient=g,
            parameters_after=new,loss_after=after));theta=new
    final=hierarchical_eval(c,theta)
    return plain(dict(parameter_labels=c['parameter_labels'],initial_parameters=c['parameters'],
        initial_loss=init[0],initial_gradient=init[1],initial_forward=init[2],updates=trace,
        final_parameters=theta,final_loss=final[0],final_gradient=final[1],final_forward=final[2],
        audio_weight_sum=sum(c['stream_weights'][1:]),text_weight=c['stream_weights'][0]))

def group5(c):
    dedup=[];runs=[]
    for z in c['semantic_sequence']:
        if not dedup or dedup[-1]!=z:dedup.append(z);runs.append(1)
        else:runs[-1]+=1
    stages=[]
    for k in ['semantic_probabilities','coarse_probabilities','fine_probabilities']:
        probs=arr(c[k]);nll=-np.log(probs)
        stages.append(dict(name=k,probabilities=probs,nll_per_token=nll,product=np.prod(probs),
            nll_sum=nll.sum(),mean_nll=nll.mean(),perplexity=np.exp(nll.mean())))
    joint=math.prod(float(z['product']) for z in stages);sum_nll=sum(float(z['nll_sum']) for z in stages)
    secs=F(c['prompt_seconds']);target=F(c['target_seconds'])
    lengths={'prompt_semantic':int(secs*F(c['semantic_hz'])),
        'target_semantic':int(target*F(c['semantic_hz'])),
        'prompt_acoustic':int(secs*F(c['acoustic_hz'])*c['acoustic_books']),
        'target_acoustic':int(target*F(c['acoustic_hz'])*c['acoustic_books'])}
    entropy=[-sum(v*math.log2(v) for v in probs if v) for probs in c['speaker_distributions']]
    return plain(dict(collapsed_semantics=dedup,run_lengths=runs,original_semantic_length=len(c['semantic_sequence']),
        collapsed_length=len(dedup),stage_likelihoods=stages,joint_probability=joint,joint_nll=sum_nll,
        negative_log_joint=-math.log(joint),prompt_order=['prompt_semantic','target_semantic','prompt_acoustic','target_acoustic'],
        prompt_lengths_before_run_collapse=lengths,prefix_token_count=sum(lengths[k] for k in ['prompt_semantic','target_semantic','prompt_acoustic']),
        parallel_hours=c['parallel_minutes']/60,parallel_reduction_factor=c['comparison_parallel_hours']/(c['parallel_minutes']/60),
        unlabeled_pretrain_hours=c['unlabeled_pretrain_hours'],backtranslated_hours=c['backtranslated_hours'],
        speaker_entropy_bits=entropy))

def mulan_eval(c,theta):
    X=arr(c['audio_features']);Y=arr(c['text_features']);D=X.shape[1];N=len(X);tau=c['temperature']
    Wa=theta[:D*D].reshape(D,D);Wt=theta[D*D:].reshape(D,D)
    za=X@Wa.T;zt=Y@Wt.T;na=np.linalg.norm(za,axis=1);nt=np.linalg.norm(zt,axis=1)
    a=za/na[:,None];t=zt/nt[:,None];S=a@t.T;H=np.exp(S/tau)
    den=H.sum(axis=1)+H.sum(axis=0)-2*np.diag(H)
    rowloss=np.log(den)-np.diag(S)/tau;loss=rowloss.mean();gs=np.zeros_like(S)
    for i in range(N):
        gs[i,i]=-1/(N*tau)
        for j in range(N):
            if i!=j:gs[i,j]=H[i,j]*(1/den[i]+1/den[j])/(N*tau)
    ga=gs@t;gt=gs.T@a
    gza=(ga-a*np.sum(a*ga,axis=1)[:,None])/na[:,None]
    gzt=(gt-t*np.sum(t*gt,axis=1)[:,None])/nt[:,None]
    gwa=gza.T@X;gwt=gzt.T@Y;g=np.concatenate([gwa.ravel(),gwt.ravel()])
    detail=dict(audio_projected=za,text_projected=zt,audio_norm=na,text_norm=nt,audio_unit=a,text_unit=t,
        cosine_matrix=S,exponentials=H,negative_pair_denominators=den,row_losses=rowloss,
        gradient_cosines=gs,gradient_audio_projected=gza,gradient_text_projected=gzt,
        audio_to_text_argmax=np.argmax(S,axis=1),text_to_audio_argmax=np.argmax(S,axis=0))
    return loss,g,detail

def group6(c):
    theta=arr(c['parameters']);init=mulan_eval(c,theta);trace=[]
    for s in range(c['updates']):
        l,g,_=mulan_eval(c,theta);new=theta-c['learning_rate']*g;la=mulan_eval(c,new)[0]
        trace.append(dict(step=s+1,loss_before=l,parameters_before=theta,gradient=g,parameters_after=new,loss_after=la));theta=new
    final=mulan_eval(c,theta)
    return plain(dict(parameter_labels=c['parameter_labels'],initial_loss=init[0],initial_gradient=init[1],
        initial_forward=init[2],updates=trace,final_loss=final[0],final_gradient=final[1],final_parameters=theta,final_forward=final[2],
        published_sum_initial_loss=init[0]*len(c['audio_features']),published_sum_final_loss=final[0]*len(c['audio_features'])))

def reward_eval(c,theta):
    X=arr(c['candidate_features']);scores=X@theta;pairs=c['preferences'];rows=[];g=np.zeros_like(theta);loss=0.
    for win,lose in pairs:
        diff=scores[win]-scores[lose];prob=1/(1+np.exp(-diff));li=np.logaddexp(0.,-diff)
        gi=(prob-1)*(X[win]-X[lose])/len(pairs);g+=gi;loss+=li/len(pairs)
        rows.append(dict(winner=win,loser=lose,score_difference=diff,preference_probability=prob,loss=li,gradient_contribution=gi))
    return loss,g,dict(scores=scores,pairs=rows)

def policy_eval(c,z,rewards):
    p=softmax(z);q=softmax(arr(c['reference_logits']));lr=np.log(p/q);kl=np.sum(p*lr);er=np.sum(p*rewards);alpha=c['kl_weight']
    J=(1-alpha)*er-alpha*kl;g=p*((1-alpha)*(rewards-er)-alpha*(lr-kl))
    return J,g,dict(probabilities=p,reference_probabilities=q,log_ratio=lr,kl_terms=p*lr,kl=kl,expected_reward=er,
        centered_reward=rewards-er,centered_log_ratio=lr-kl)

def group7(c):
    theta=arr(c['reward_parameters']);initial=reward_eval(c,theta);rt=[]
    for i in range(c['reward_updates']):
        l,g,_=reward_eval(c,theta);new=theta-c['reward_learning_rate']*g;la=reward_eval(c,new)[0]
        rt.append(dict(step=i+1,parameters_before=theta,loss_before=l,gradient=g,parameters_after=new,loss_after=la));theta=new
    rf=reward_eval(c,theta);rewards=rf[2]['scores'];z=arr(c['policy_logits']);pi=policy_eval(c,z,rewards);pt=[]
    for i in range(c['policy_updates']):
        j,g,_=policy_eval(c,z,rewards);new=z+c['policy_learning_rate']*g;ja=policy_eval(c,new,rewards)[0]
        pt.append(dict(step=i+1,logits_before=z,objective_before=j,gradient_ascent=g,logits_after=new,objective_after=ja));z=new
    pf=policy_eval(c,z,rewards);q=softmax(arr(c['reference_logits']));opt=softmax(np.log(q)+(1-c['kl_weight'])*rewards/c['kl_weight'])
    return plain(dict(reward_initial_loss=initial[0],reward_initial_gradient=initial[1],reward_initial_forward=initial[2],reward_updates=rt,
        reward_final_loss=rf[0],reward_final_gradient=rf[1],reward_final_parameters=theta,reward_final_forward=rf[2],
        policy_initial_objective=pi[0],policy_initial_gradient=pi[1],policy_initial_forward=pi[2],policy_updates=pt,
        policy_final_objective=pf[0],policy_final_gradient=pf[1],policy_final_logits=z,policy_final_forward=pf[2],
        policy_optimal_distribution=opt,normalized_quality=[(v-1)/4 for v in c['quality_mos']],
        three_segment_mulan_means=[sum(v)/len(v) for v in c['mulan_segments']]))

def group8(c):
    prefs=[]
    for x in c['preferences']:
        w,t,l=x['win'],x['tie'],x['loss'];prefs.append(dict(label=x['label'],win=w,tie=t,loss=l,
            percent_sum=w+t+l,win_fraction_all=w/(w+t+l),win_fraction_decisive=w/(w+l),decisive_percent=w+l))
    rows=[]
    for x in c['comparisons']:
        a,b=x['before'],x['after'];sign=1 if x['higher_better'] else -1
        rows.append(dict(label=x['label'],before=a,after=b,change=b-a,relative_change=(b-a)/a,
            improvement=sign*(b-a),relative_improvement=sign*(b-a)/a,higher_better=x['higher_better']))
    return dict(input_status=c['input_status'],preference_rates=prefs,metric_changes=rows)

def calculate(config):
    return {'topic':'moshi','variant':config['variant'],'groups':{f'M{i:02d}':globals()[f'group{i}'](config['groups'][f'M{i:02d}']) for i in range(1,9)}}

if __name__=='__main__':
    path=Path(sys.argv[1]);out=Path(sys.argv[2]) if len(sys.argv)>2 else path.with_name(path.name.replace('config','results'))
    result=calculate(json.loads(path.read_text(encoding='utf-8')))
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(out)
