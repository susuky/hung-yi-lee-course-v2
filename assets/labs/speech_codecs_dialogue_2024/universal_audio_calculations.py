"""Explicit teaching calculations for Dongchao Yang's 2024 audio lecture.

These reduced examples use fully supplied inputs. They do not load or train
the published neural codecs or CodecFormer. NumPy and the standard library
are the only dependencies. Run with --config universal-audio-config-default.json.
"""
from pathlib import Path
import argparse, json, math
from fractions import Fraction
import numpy as np


def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {k: plain(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return x


def U01(c):
    rows=[]
    for r in c['rate_cases']:
        bits=[math.ceil(math.log2(k)) for k in r['book_sizes']]
        tps=r['frames_per_second']*len(bits)
        rows.append(dict(label=r['label'],fixed_bits_per_book=bits,
                         tokens_per_second=tps,bits_per_second=r['frames_per_second']*sum(bits),
                         sequence_length=c['seconds']*tps))
    hop=math.prod(c['encoder_strides']); rate=c['sample_rate']/hop
    k=c['vq_strides']; block=math.lcm(k[0],c['attention_window'])*hop
    samples=round(c['sample_rate']*c['finite_clip_seconds'])
    padded=math.ceil(samples/block)*block
    frames=padded//hop
    return dict(rate_cases=rows,encoder_hop=hop,nominal_frames_per_second=rate,
                nominal_layer_tokens_per_second=[rate/i for i in k],
                nominal_total_tokens_per_second=sum(rate/i for i in k),
                finite_input_samples=samples,pad_multiple_samples=block,
                right_padding_samples=padded-samples,padded_samples=padded,
                padded_latent_frames=frames,finite_layer_token_counts=[frames//i for i in k],
                finite_total_codewords=sum(frames//i for i in k))


def U02(c):
    F=lambda v:Fraction(str(v))
    x=[[F(v) for v in row] for row in c['features']]
    residual=[row[:] for row in x];reconstruction=[[Fraction(0) for v in row] for row in x];stages=[]
    floats=lambda rows:[[float(v) for v in row] for row in rows]
    for k,book in zip(c['strides'],c['codebooks']):
        book=[[F(v) for v in row] for row in book]
        low=[[sum(residual[j][a] for j in range(i,i+k))/k for a in range(len(x[0]))] for i in range(0,len(x),k)]
        d=[[sum((a-b)**2 for a,b in zip(row,centre)) for centre in book] for row in low]
        ids=[min(range(len(row)),key=lambda j:row[j]) for row in d]
        chosen=[book[j][:] for j in ids];up=[row[:] for row in chosen for _ in range(k)]
        before=[row[:] for row in residual]
        residual=[[a-b for a,b in zip(row,u)] for row,u in zip(residual,up)]
        reconstruction=[[a+b for a,b in zip(row,u)] for row,u in zip(reconstruction,up)]
        stages.append(dict(stride=k,residual_before=floats(before),downsampled=floats(low),
                           squared_distances=floats(d),indices=ids,selected_vectors=floats(chosen),
                           upsampled=floats(up),residual_after=floats(residual),
                           cumulative_reconstruction=floats(reconstruction)))
    sse=sum(v*v for row in residual for v in row)
    return dict(stages=stages,reconstruction=floats(reconstruction),final_error=floats(residual),
                squared_error=float(sse),mean_squared_error=float(sse/(len(x)*len(x[0]))),
                total_codewords=sum(len(s['indices']) for s in stages))


def project_pass(W,b,E,x,ids):
    selected=E[ids]; y=selected@W.T+b; e=y-x;n=len(x)
    perW=np.einsum('ni,nj->nij',e,selected)/n
    perb=e/n
    return dict(projected_all=E@W.T+b,selected_lexical_vectors=selected,
                predictions=y,errors=e,loss=float((e*e).sum()/(2*n)),
                per_sample_gradient_W=perW,per_sample_gradient_b=perb,
                gradient_W=perW.sum(axis=0),gradient_b=perb.sum(axis=0))


def U03(c):
    E=np.array(c['lexical_vectors'],float);W=np.array(c['W'],float);b=np.array(c['b'],float);x=np.array(c['audio_features'],float)
    originalW=W.copy();originalb=b.copy(); books=E@W.T+b
    d=((x[:,None,:]-books[None,:,:])**2).sum(axis=2); ids=d.argmin(axis=1)
    initial=project_pass(W,b,E,x,ids); diary=[]
    for step in range(c['steps']):
        f=project_pass(W,b,E,x,ids);nw=W-c['learning_rate']*f['gradient_W'];nb=b-c['learning_rate']*f['gradient_b']
        diary.append(dict(step=step,W_before=W.copy(),b_before=b.copy(),
                          gradient_W=f['gradient_W'],gradient_b=f['gradient_b'],loss_before=f['loss'],
                          W_after=nw.copy(),b_after=nb.copy(),loss_after=project_pass(nw,nb,E,x,ids)['loss']))
        W,b=nw,nb
    final=project_pass(W,b,E,x,ids)
    d_final=((x[:,None,:]-final['projected_all'][None,:,:])**2).sum(axis=2)
    return plain(dict(initial_W=originalW,initial_b=originalb,initial_squared_distances=d,
                      fixed_assignments=ids,initial_full_pass=initial,diary=diary,
                      final_W=W,final_b=b,final_full_pass=final,
                      final_squared_distances=d_final,nearest_indices_after_training=d_final.argmin(axis=1),
                      frozen_lexical_vectors=E))


def U04(c):
    e1=np.array(c['semantic_low'],float);g=np.array(c['text_target'],float)
    e2=np.array(c['acoustic_low'],float); w=np.array(c['whisper_frames'],float)
    semantic_up=np.repeat(e1,c['semantic_repeat'],axis=0)
    # Inputs denote the written decimal values. Exact rational block means
    # keep a true L1 kink at zero instead of choosing a sign from roundoff.
    F=lambda v:Fraction(str(v))
    means=[sum(F(row[a]) for row in c['semantic_low'])/len(e1) for a in range(e1.shape[1])]
    mean=np.array([float(v) for v in means]);sd=np.array([float(v-F(c['text_target'][a])) for a,v in enumerate(means)])
    block=len(w)//len(e2)
    targets=[[sum(F(row[a]) for row in c['whisper_frames'][i*block:(i+1)*block])/block for a in range(w.shape[1])] for i in range(len(e2))]
    target=np.array([[float(v) for v in row] for row in targets])
    cd=np.array([[float(F(c['acoustic_low'][i][a])-targets[i][a]) for a in range(e2.shape[1])] for i in range(len(e2))])
    ls=float(np.abs(sd).mean());lc=float(np.abs(cd).mean())
    gs=np.broadcast_to(np.sign(sd)/(e1.shape[0]*e1.shape[1]),e1.shape).copy()
    gc=np.sign(cd)/cd.size
    return plain(dict(semantic_upsampled=semantic_up,semantic_mean=mean,semantic_difference=sd,
                      semantic_L1=ls,acoustic_target=target,consistency_difference=cd,consistency_L1=lc,
                      gradient_semantic_low=gs,gradient_acoustic_low=gc,
                      weighted_gradient_semantic_low=c['semantic_weight']*gs,
                      weighted_gradient_acoustic_low=c['consistency_weight']*gc,
                      weighted_loss=c['semantic_weight']*ls+c['consistency_weight']*lc))


def unpack(v):
    v=np.array(v,float)
    return v[:4].reshape(2,2),v[4:6],v[6:12].reshape(3,2),v[12:15]


def hierarchy_pass(v,c):
    A,bg,W,b=unpack(v);emb=np.array(c['embeddings'],float);codes=c['codes']; context=np.array(c['condition'],float)
    M=sum(len(z) for z in codes); rows=[]; total=np.zeros(15); ce=0.; logp=0.
    for t,z in enumerate(codes):
        h=A@context+bg;patch=np.zeros(2)
        for k,target in enumerate(z):
            previous=np.array(c['bos_embedding'],float) if k==0 else emb[k-1,z[k-1]]
            u=h+previous;logits=W@u+b;shift=logits-logits.max();exp=np.exp(shift);prob=exp/exp.sum()
            loss=-math.log(float(prob[target]));dl=prob.copy();dl[target]-=1;dl/=M
            du=W.T@dl;ga=np.outer(du,context);gbg=du;gw=np.outer(dl,u);gb=dl
            grad=np.r_[ga.ravel(),gbg,gw.ravel(),gb]
            total+=grad;ce+=loss/M;logp-=loss
            rows.append(dict(time=t,layer=k,target=target,context=context.copy(),global_hidden=h.copy(),
                             previous_embedding=previous.copy(),local_input=u,logits=logits,
                             probabilities=prob,target_probability=float(prob[target]),negative_log_likelihood=loss,
                             gradient_logits=dl,gradient_local_input=du,gradient_parameters=grad))
            patch+=emb[k,target]
        context+=patch
    return dict(rows=rows,mean_cross_entropy=ce,sequence_log_probability=logp,
                sequence_probability=math.exp(logp),gradient=total)


def U05(c):
    v=np.array(c['parameters'],float);initial=hierarchy_pass(v,c);diary=[]
    for step in range(c['steps']):
        f=hierarchy_pass(v,c);after=v-c['learning_rate']*f['gradient'];ff=hierarchy_pass(after,c)
        diary.append(dict(step=step,parameters_before=v.copy(),gradient=f['gradient'],parameters_after=after.copy(),
                          loss_before=f['mean_cross_entropy'],loss_after=ff['mean_cross_entropy'],
                          target_probabilities=[r['target_probability'] for r in f['rows']]))
        v=after
    return plain(dict(parameter_names=['A00','A01','A10','A11','bg0','bg1','W00','W01','W10','W11','W20','W21','b0','b1','b2'],
                      initial_full_pass=initial,diary=diary,final_parameters=v,final_full_pass=hierarchy_pass(v,c)))


def U06(c):
    T,N=c['frames'],c['books'];pairs=[(t,k) for t in range(T) for k in range(N)]
    name=lambda z:f'z[{z[0]},{z[1]}]'
    flat=[[name(z)] for z in pairs]
    parallel=[[name((t,k)) for k in range(N)] for t in range(T)]
    delay=[[name((t,k)) for t,k in pairs if t+k==s] for s in range(T+N-1)]
    coarse=[[name((t,0))] for t in range(T)]+[[name((t,k)) for t in range(T)] for k in range(1,N)]
    t,k=c['target'];prior_flat=[z for z in pairs if z[0]<t or (z[0]==t and z[1]<k)]
    prior_parallel=[z for z in pairs if z[0]<t]
    prior_delay=[z for z in pairs if sum(z)<t+k]
    prior_coarse=[z for z in pairs if z[1]<k or (k==0 and z[1]==0 and z[0]<t)]
    L=T*N;tri=lambda a:a*(a+1)//2
    return dict(flatten_rounds=flat,parallel_rounds=parallel,delay_rounds=delay,coarse_first_rounds=coarse,
                target=name((t,k)),flatten_available=[name(z) for z in prior_flat],
                hierarchical_conditioning=[name(z) for z in prior_flat],
                parallel_available=[name(z) for z in prior_parallel],delay_available=[name(z) for z in prior_delay],
                coarse_first_available=[name(z) for z in prior_coarse],
                flattened_dense_entries=L*L,global_dense_entries=T*T,local_dense_entries=T*N*N,
                total_hierarchical_dense_entries=T*T+T*N*N,
                flattened_causal_entries=tri(L),global_causal_entries=tri(T),local_causal_entries=T*tri(N),
                total_hierarchical_causal_entries=tri(T)+T*tri(N),
                dense_entry_ratio=(L*L)/(T*T+T*N*N))


def U07(c):
    rows=[]
    for r in c['settings']:
        distinct=r['ways']*r['shots'];copies=r['extra_copies']+1
        per_demo=c['words_per_demo']+c['two_piece_words_per_demo']+c['label_tokens_per_demo']
        demo_tokens=distinct*copies*per_demo
        query=c['query_words']+c['query_two_piece_words']
        fixed=c['instruction_tokens']+query+c['reserved_output_tokens']
        p=1/r['ways']
        rows.append(dict(ways=r['ways'],shots=r['shots'],extra_copies=r['extra_copies'],
                         distinct_labeled_examples=distinct,prompt_demo_occurrences=distinct*copies,
                         tokens_per_demo=per_demo,demonstration_tokens=demo_tokens,fixed_tokens=fixed,
                         total_tokens=demo_tokens+fixed,remaining_context=c['context_limit']-demo_tokens-fixed,
                         expected_random_accuracy=p,random_accuracy_standard_deviation=math.sqrt(p*(1-p)/c['test_trials'])))
    return dict(settings=rows)


def U08(c):
    rows=[]
    for r in c['comparisons']:
        delta=r['after']-r['before']; gain=delta if r['better']=='higher' else -delta
        rows.append(dict(**r,delta_after_minus_before=delta,directional_improvement=gain,
                         relative_improvement_percent=100*gain/r['before']))
    a,b=c['training_seconds_pair'];return dict(comparisons=rows,training_iteration_speed_ratio=a/b)


def calculate(config):
    return {'description':'All intermediate values for eight explicitly defined teaching calculations.',
            'groups':{f'U{i:02}':globals()[f'U{i:02}'](config['groups'][f'U{i:02}']) for i in range(1,9)}}


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--output',type=Path)
    a=ap.parse_args();result=calculate(json.loads(a.config.read_text(encoding='utf8')))
    output=a.output or a.config.with_name(a.config.name.replace('-config-','-results-'))
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(output)
