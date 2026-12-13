"""Small runnable versions of the HW4 teaching mechanisms.
Each routine uses the same encoder/decoder and vocabulary as core.py.
"""
import torch
from torch.nn import functional as F
from core import PAD,BOS,EOS,decode,bleu2

def scheduled_sampling_loss(model,x,lengths,y,model_input_probability=0.5):
    memory,h,mask=model.encode(x,lengths)
    prev=torch.full((len(x),1),BOS,dtype=torch.long)
    losses=[]; valid=[]; picked=[]
    for t in range(y.shape[1]):
        state,h=model.decoder(model.embedding(prev),h)
        context,_=model.attend(state,memory,mask)
        logits=model.out(torch.cat([state,context],-1))[:,0]
        losses.append(F.cross_entropy(logits,y[:,t],ignore_index=PAD,reduction='none'))
        valid.append(y[:,t].ne(PAD))
        action_logits=logits.detach().clone()
        action_logits[:,PAD]=-1e9; action_logits[:,BOS]=-1e9
        prediction=torch.distributions.Categorical(logits=action_logits).sample()
        choose_model=torch.rand(len(x))<model_input_probability
        next_valid=y[:,t+1].ne(PAD) if t+1<y.shape[1] else torch.zeros(len(x),dtype=torch.bool)
        picked.append(choose_model & next_valid)
        prev=torch.where(choose_model,prediction,y[:,t])[:,None]
    loss_matrix=torch.stack(losses,1); mask_matrix=torch.stack(valid,1)
    return (loss_matrix*mask_matrix).sum()/mask_matrix.sum(),torch.stack(picked,1)

def mixed_decode(model,x,lengths,y,teacher_steps,sample=True):
    """teacher_steps counts target positions; BOS is not one of those positions."""
    memory,h,mask=model.encode(x,lengths)
    prev=torch.full((len(x),1),BOS,dtype=torch.long)
    alive=torch.ones(len(x),dtype=torch.bool)
    sentences=[]; sampled_logps=[]; xe_terms=[]; xe_counts=[]
    for t in range(y.shape[1]):
        state,h=model.decoder(model.embedding(prev),h)
        context,_=model.attend(state,memory,mask)
        logits=model.out(torch.cat([state,context],-1))[:,0]
        if t<teacher_steps:
            nxt=y[:,t]
            valid=alive & nxt.ne(PAD)
            ce=F.cross_entropy(logits,nxt,ignore_index=PAD,reduction='none')
            xe_terms.append((ce*valid).sum());xe_counts.append(valid.sum())
        else:
            action_logits=logits.clone()
            action_logits[:,PAD]=-1e9;action_logits[:,BOS]=-1e9
            policy=torch.distributions.Categorical(logits=action_logits)
            nxt=policy.sample() if sample else action_logits.argmax(-1)
            sampled_logps.append(policy.log_prob(nxt)*alive)
        sentences.append(torch.where(alive,nxt,torch.full_like(nxt,PAD)))
        alive=alive & nxt.ne(EOS) & nxt.ne(PAD)
        prev=torch.where(alive,nxt,torch.full_like(nxt,EOS))[:,None]
    logp=torch.stack(sampled_logps,1).sum(1) if sampled_logps else torch.zeros(len(x))
    xe=torch.stack(xe_terms).sum()/torch.stack(xe_counts).sum().clamp_min(1) if xe_terms else logp.sum()*0
    return torch.stack(sentences,1),logp,xe

def mixer_loss(model,x,lengths,y,pairs,vocab,teacher_steps):
    with torch.no_grad():
        greedy,_,_=mixed_decode(model,x,lengths,y,teacher_steps,sample=False)
        baseline=torch.tensor([bleu2(decode(ids,vocab),p['reply_tokens']) for ids,p in zip(greedy,pairs)])
    sampled,logp,xe=mixed_decode(model,x,lengths,y,teacher_steps,sample=True)
    reward=torch.tensor([bleu2(decode(ids,vocab),p['reply_tokens']) for ids,p in zip(sampled.detach(),pairs)])
    advantage=(reward-baseline).detach()
    return xe-(advantage*logp).mean(),{
        'teacher_target_positions':teacher_steps,'cross_entropy':float(xe.detach()),
        'mean_reward':float(reward.mean()),'mean_baseline':float(baseline.mean()),
        'reinforce_logp':logp.detach().tolist(),
        'responses':[decode(ids,vocab) for ids in sampled.detach()]}

@torch.no_grad()
def rollout_prefix(model,x,lengths,prefix,vocab,reference,n=8,max_steps=13):
    """Complete one fixed prefix n times, sampling only the remaining suffix."""
    assert len(x)==1
    x=x.expand(n,-1).clone();lengths=lengths.expand(n).clone()
    memory,h,mask=model.encode(x,lengths)
    prev=torch.full((n,1),BOS,dtype=torch.long)
    alive=torch.ones(n,dtype=torch.bool);seq=[]
    for t in range(max_steps):
        state,h=model.decoder(model.embedding(prev),h)
        context,_=model.attend(state,memory,mask)
        logits=model.out(torch.cat([state,context],-1))[:,0].clone()
        logits[:,PAD]=-1e9;logits[:,BOS]=-1e9
        nxt=torch.full((n,),prefix[t],dtype=torch.long) if t<len(prefix) else torch.distributions.Categorical(logits=logits).sample()
        seq.append(torch.where(alive,nxt,torch.full_like(nxt,PAD)))
        alive=alive & nxt.ne(EOS)
        prev=torch.where(alive,nxt,torch.full_like(nxt,EOS))[:,None]
        if not bool(alive.any()):break
    words=[decode(ids,vocab) for ids in torch.stack(seq,1)]
    rewards=[bleu2(w,reference) for w in words]
    return {'prefix':[vocab[i] for i in prefix],'n':n,'responses':words,
            'rewards':rewards,'estimated_q':sum(rewards)/n}
