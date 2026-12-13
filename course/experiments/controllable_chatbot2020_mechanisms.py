"""Small numerical mechanisms for the controllable-response lesson."""
import math
import numpy as np
import torch
from torch.nn import functional as F
import controllable_chatbot2020 as lab

def softmax(x):
    a=np.asarray(x,dtype=np.float64); a=np.exp(a-a.max());return a/a.sum()

def run():
    lab.setup()
    condition={}
    for p in [.1,.25,.5,.75,.9]:
        condition[str(p)] = -.5*math.log(p)-.5*math.log(1-p)
    generic=np.array([.6,.3,.1]); emotion=np.array([.25,.75]); alpha=.4
    external=np.concatenate([(1-alpha)*generic,alpha*emotion])
    memory=np.array([1.,.8]); reads=[np.array([.7,.5]),np.array([.2,.8]),np.array([.1,.5])]
    writes=[np.array([.6,.25]),np.array([.5,.4]),np.array([.2,.5])]
    memory_trace=[]
    for r,w in zip(reads,writes):
        memory_trace.append(dict(before=memory.tolist(),read_gate=r.tolist(),read_value=(r*memory).tolist(),
                                 write_gate=w.tolist(),after=(w*memory).tolist()))
        memory=memory*w
    va=np.array([1.,.5]);vb=np.array([-.5,1.])
    w1=np.array([[1.,.2],[-.3,.7]]);w2=np.array([[.1,-.8],[.6,.4]])
    persona=dict(va=va.tolist(),vb=vb.tolist(),w1=w1.tolist(),w2=w2.tolist(),
                 a_to_b=np.tanh(w1@va+w2@vb).tolist(),b_to_a=np.tanh(w1@vb+w2@va).tolist())
    p=np.array([.5,.3,.2]);q=np.array([.1,.2,.7]);product=p*q;product/=product.sum()
    b=np.array([.55,.35,.1]);t=np.array([.1,.2,.7]);gm=.9
    mixed=t**gm*b**(1-gm);mixed/=mixed.sum()
    logits=torch.tensor([.2,-.1,.4],dtype=torch.float64,requires_grad=True)
    reward=torch.tensor([.15,.70,.55],dtype=torch.float64)
    prob=logits.softmax(-1);objective=(prob*reward).sum()
    gradient=torch.autograd.grad(-objective,logits)[0]
    reward_result=dict(logits=logits.detach().tolist(),policy=prob.detach().tolist(),
                       predicted_next_user_positive=reward.tolist(),expected_reward=float(objective.detach()),
                       negative_reward_logit_gradient=gradient.tolist(),
                       own_response_positive=[.95,.2,.6],
                       best_by_own_response=0,best_by_next_user=1,
                       interpretation="constructed probabilities, not observed user reactions")
    theta=torch.tensor(.5,dtype=torch.float64,requires_grad=True)
    targets=torch.tensor([-1.,3.],dtype=torch.float64)
    task_loss=.5*(theta-targets)**2
    inner_grad=theta-targets
    adapted=theta-.5*inner_grad
    after=.5*(adapted-targets)**2
    meta=after.mean()
    meta_gradient=torch.autograd.grad(meta,theta)[0]
    maml=dict(theta=float(theta.detach()),targets=targets.tolist(),inner_lr=.5,
              before_losses=task_loss.detach().tolist(),adapted=adapted.detach().tolist(),
              after_losses=after.detach().tolist(),meta_loss=float(meta.detach()),
              meta_gradient=float(meta_gradient))
    all_rows=dict(
        conditional_counts=dict(negative=4,positive=4,optimum_positive_probability=.5,
                                unconditional_style_nll=math.log(2),candidate_nll=condition,
                                uniform_eight_adjective_nll=math.log(8),uniform_four_adjective_nll=math.log(4)),
        speaker_addressee=persona,ecm_memory=memory_trace,
        ecm_external=dict(alpha=alpha,generic=generic.tolist(),emotion=emotion.tolist(),output=external.tolist(),sum=float(external.sum())),
        multiply=dict(dialogue=p.tolist(),style=q.tolist(),raw=(p*q).tolist(),normalized=product.tolist()),
        geometric=dict(base=b.tolist(),perturbed=t.tolist(),scale=gm,normalized=mixed.tolist(),
                       kl_pert_base=float((t*np.log(t/b)).sum()),
                       kl_mix_base=float((mixed*np.log(mixed/b)).sum())),
        next_user_reward=reward_result,maml=maml)
    lab.write_json("mechanisms.json",all_rows)
    return all_rows

@torch.no_grad()
def cache_equivalence():
    data,arrays,_,_=lab.load_data()
    model=lab.load_model("base")
    x=lab.input_for(arrays["test"][:5,:lab.PREFIX_LEN],False)
    full_logits,full_hidden,full_cache,_=model(x)
    pieces=[];hpieces=[];past=None
    for i in range(x.shape[1]):
        logits,h,past,_=model(x[:,i:i+1],past=past)
        pieces.append(logits);hpieces.append(h)
    cached_logits=torch.cat(pieces,1);cached_h=torch.cat(hpieces,1)
    report=dict(
        logits_max_abs=float((full_logits-cached_logits).abs().max()),
        hidden_max_abs=float((full_hidden-cached_h).abs().max()),
        cache_max_abs=max(float((a-b).abs().max()) for ca,cb in zip(full_cache,past) for a,b in zip(ca,cb)),
        prefix_shape=list(x.shape),
        cache_shapes=[list(k.shape) for k,v in past])
    np.savez_compressed(lab.OUT/"cache-equivalence.npz",input_ids=x.numpy(),
                        full_logits=full_logits.numpy(),cached_logits=cached_logits.numpy(),
                        full_hidden=full_hidden.numpy(),cached_hidden=cached_h.numpy())
    lab.write_json("cache-equivalence.json",report)
    return report

if __name__=="__main__":
    run()
