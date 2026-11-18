"""Small executed calculations for HW8; zero optimizer updates."""
from collections import Counter
from pathlib import Path
import inspect
import json
import math
import warnings
import numpy as np
import torch
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
from seq2seq_hw8_2020 import (OUT, read_data, batch, make_model, saved_state,
                             score_tokens, sentence_bleu1, teacher_probability, ROUTES, write_json)


def run():
    torch.set_num_threads(1)
    out=OUT/'mechanisms';out.mkdir(parents=True,exist_ok=True)
    arrays={};report={}
    reference=list('我不知道我有沒有時間。');prediction=list('我不知道我是否時間。')
    examples=[('slide',reference,prediction),('perfect',list('我愛你。'),list('我愛你。')),
              ('word_order',list('我愛你。'),list('你愛我。')),
              ('repeated',list('我愛你。'),list('我我我我')),
              ('short',list('我愛你。'),list('我')),('empty',list('我愛你。'),[])]
    report['bleu_cases']=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for name,r,h in examples:
            v=sentence_bleu1(r,h);library=sentence_bleu([r],h,weights=(1,0,0,0))
            report['bleu_cases'].append({'name':name,'reference':r,'candidate':h,'reference_length':len(r),
                'candidate_length':len(h),'clipped_matches':sum((Counter(r)&Counter(h)).values()),
                'ours':v,'nltk':library})
        rng=np.random.default_rng(2020);differences=[]
        for _ in range(200):
            r=list(map(str,rng.integers(0,5,size=int(rng.integers(1,15)))))
            h=list(map(str,rng.integers(0,5,size=int(rng.integers(0,15)))))
            differences.append(abs(sentence_bleu1(r,h)-sentence_bleu([r],h,weights=(1,0,0,0))))
        report['bleu_library_check']={'random_pairs':200,'max_abs_difference':max(differences)}
        refs=[['a'],list('bcdefghij')];hyps=[['a'],['b']]
        report['macro_vs_corpus']={'references':refs,'candidates':hyps,
            'sentence_mean':float(np.mean([sentence_bleu1(r,h) for r,h in zip(refs,hyps)])),
            'corpus':corpus_bleu([[r] for r in refs],hyps,weights=(1,0,0,0))}
    report['cut_token']={'input':['機器','學習','2020','Tom','<UNK>'],
                        'output':score_tokens(['機器','學習','2020','Tom','<UNK>'])}
    # Each row is a distribution over A, B, X, EOS.
    probabilities=np.array([[.4,0,.6,0],[0,.9,0,.1],[0,.1,0,.9],[.2,0,0,.8],[0,0,.5,.5]])
    teacher_prob=np.array([.4,.9,.8]);self_prob=np.array([.4,.1,.5])
    arrays.update(history_conditional_table=probabilities,teacher_target_probability=teacher_prob,self_target_probability=self_prob)
    report['history_loss']={'vocabulary':['A','B','X','EOS'],'row_histories':['BOS','A','X','B','EOS'],
        'reference':['A','B','EOS'],'greedy':['X','EOS'],'teacher_mean_ce':float(-np.log(teacher_prob).mean()),
        'self_history_mean_ce':float(-np.log(self_prob).mean()),'teacher_sequence_probability':float(teacher_prob.prod())}
    # Source vectors serve as keys and values, so H has both derivative paths.
    h=np.array([[1.,0.],[0.,1.],[5.,5.]]);q=np.array([1.,0.]);target=np.array([.5,-.2])
    energy=h@q;mask=np.array([True,True,False])
    masked=np.where(mask,energy,-np.inf)
    alpha=np.exp(masked-np.max(masked));alpha/=alpha.sum()
    unmasked=np.exp(energy-energy.max());unmasked/=unmasked.sum()
    context=alpha@h;residual=context-target;da=h@residual
    de=alpha*(da-alpha@da);dq=h.T@de;dh=alpha[:,None]*residual+de[:,None]*q
    th=torch.tensor(h,requires_grad=True);tq=torch.tensor(q,requires_grad=True)
    ta=torch.softmax((th@tq).masked_fill(torch.tensor(~mask),-torch.inf),dim=0)
    tc=ta@th;loss=.5*((tc-torch.tensor(target))**2).sum();loss.backward()
    arrays.update(attention_h=h,attention_q=q,attention_target=target,attention_energy=energy,
                  attention_mask=mask,attention_alpha=alpha,attention_unmasked=unmasked,
                  attention_context=context,attention_dq=dq,attention_dh=dh,
                  attention_torch_dq=tq.grad.numpy(),attention_torch_dh=th.grad.numpy())
    report['attention']={'masked_context':context.tolist(),'unmasked_context':(unmasked@h).tolist(),
        'loss':float(loss.detach()),'gradient_q_max_abs':float(np.max(abs(dq-tq.grad.numpy()))),
        'gradient_h_max_abs':float(np.max(abs(dh-th.grad.numpy())))}
    dictionaries,splits=read_data()
    model=make_model(17,'attention_teacher',[3922,3805]).double().eval()
    x,lens,y=batch(splits['training'],[0,1])
    padded=torch.nn.functional.pad(x,(0,7),value=0)
    with torch.no_grad():
        po,ph,pm,pk=model.encode(x,lens,packed=True)
        ppo,pph,ppm,ppk=model.encode(padded,lens,packed=True)
        uo,uh,um,uk=model.encode(x,lens,packed=False)
        upo,uph,upm,upk=model.encode(padded,lens,packed=False)
        s,_,a=model.step(torch.ones(2,dtype=torch.long),ph,po,pm,pk)
        ss,_,aa=model.step(torch.ones(2,dtype=torch.long),pph,ppo,ppm,ppk)
    arrays.update(pad_x=x.numpy(),pad_lengths=lens.numpy(),pad_extra_x=padded.numpy(),
                  pad_packed_hidden=ph.numpy(),pad_extra_packed_hidden=pph.numpy(),
                  pad_unpacked_hidden=uh.numpy(),pad_extra_unpacked_hidden=uph.numpy(),
                  pad_logits=s.numpy(),pad_extra_logits=ss.numpy(),pad_attention=a.numpy(),pad_extra_attention=aa.numpy())
    np.savez_compressed(out/'padding-model.npz',**saved_state(model))
    report['padding']={'extra_pad_tokens':7,'pad_embedding_norm':float(model.source_embedding.weight[0].detach().norm()),
        'packed_hidden_max_abs_change':float((ph-pph).abs().max()),
        'unpacked_hidden_max_abs_change':float((uh-uph).abs().max()),
        'packed_first_logit_max_abs_change':float((s-ss).abs().max()),
        'masked_extra_attention_max':float(aa[:,x.shape[1]:].abs().max())}
    # Exact equivalence of consecutive affine layers at fixed weights.
    rng=np.random.default_rng(71)
    xx=rng.normal(size=(3,4));w1=rng.normal(size=(6,4));b1=rng.normal(size=6)
    w2=rng.normal(size=(8,6));b2=rng.normal(size=8);w3=rng.normal(size=(5,8));b3=rng.normal(size=5)
    chain=((xx@w1.T+b1)@w2.T+b2)@w3.T+b3
    effective_w=w3@w2@w1;effective_b=w3@w2@b1+w3@b2+b3
    collapsed=xx@effective_w.T+effective_b
    arrays.update(affine_x=xx,affine_w1=w1,affine_w2=w2,affine_w3=w3,affine_b1=b1,affine_b2=b2,affine_b3=b3,
                  affine_effective_w=effective_w,affine_effective_b=effective_b,affine_chain=chain,affine_collapsed=collapsed)
    report['consecutive_affine']={'max_abs_difference':float(np.max(abs(chain-collapsed)))}
    # The paper's inverse sigmoid is evaluated on an explicitly scaled clock.
    curve=np.array([[teacher_probability(route,u,1128) for u in range(1128)] for route in ROUTES])
    arrays['schedule_probability']=curve
    report['schedules']=[{'route':route,'first':float(v[0]),'last':float(v[-1]),'mean_update_probability':float(v.mean())}
                         for route,v in zip(ROUTES,curve)]
    p=.4;b=128;replicates=2000;rng=np.random.default_rng(2026)
    shared=(rng.random(replicates)<p).astype(int)*b
    individual=(rng.random((replicates,b))<p).sum(1)
    arrays.update(teacher_shared_count=shared,teacher_individual_count=individual)
    report['teacher_coin']={'batch_size':b,'probability':p,'replicates':replicates,
        'shared_theoretical_variance':b*b*p*(1-p),'individual_theoretical_variance':b*p*(1-p),
        'shared_empirical_variance':float(shared.var()),'individual_empirical_variance':float(individual.var())}
    # Complete two-word distribution consistent with the TA's .8/.2, .2/1 example.
    branches={'little':{'girl':.2,**{f'other{i}':.16 for i in range(5)}},'young':{'girl':1.0}}
    candidates=[{'words':[a,b,'EOS'],'probability':first*second}
                 for a,first in [('little',.8),('young',.2)] for b,second in branches[a].items()]
    report['beam_toy']={'first_step':{'little':.8,'young':.2},'second_step':branches,
                       'complete':sorted(candidates,key=lambda d:-d['probability']),
                       'greedy_probability':.8*.2,'beam2_probability':.2*1.0}
    # BPE toy uses the weighted vocabulary from Sennrich et al. Algorithm 1.
    vocabulary={tuple(list(word)+['</w>']):freq for word,freq in [('low',5),('lower',2),('newest',6),('widest',3)]}
    merges=[]
    for i in range(10):
        counts=Counter()
        for word,freq in vocabulary.items():
            for pair in zip(word,word[1:]):counts[pair]+=freq
        best=max(counts,key=counts.get);new_vocab={}
        for word,freq in vocabulary.items():
            merged=[];j=0
            while j<len(word):
                if j+1<len(word) and (word[j],word[j+1])==best:
                    merged.append(''.join(best));j+=2
                else:merged.append(word[j]);j+=1
            new_vocab[tuple(merged)]=freq
        vocabulary=new_vocab
        merges.append({'iteration':i+1,'pair':list(best),'weighted_pair_count':counts[best],
                       'vocabulary':[{'tokens':list(w),'frequency':f} for w,f in vocabulary.items()]})
    report['bpe']=merges
    # Counts follow the original Colab's concrete 3-layer modules, with no attention parameters in its stub.
    gru=lambda inp,h:3*h*(inp+h+2)
    original={'source_embedding':3922*256,'target_embedding':3805*256,
        'bidirectional_encoder':2*gru(256,512)+4*gru(1024,512),
        'decoder':gru(256,1024)+2*gru(1024,1024),
        'fc1':(1024+1)*2048,'fc2':(2048+1)*4096,'fc3':(4096+1)*3805}
    report['original_parameter_count']={'components':original,'total':sum(original.values())}
    np.savez_compressed(out/'mechanisms.npz',**arrays)
    write_json(out/'mechanisms.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return report


if __name__=='__main__':run()
