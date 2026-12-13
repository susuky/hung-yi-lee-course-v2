"""Small calculations for the BERT-family lesson, independent of training."""
from pathlib import Path
from fractions import Fraction
from itertools import permutations, product
import math
import numpy as np
import torch
from torch.nn import functional as F
import bert_family_2020 as lab

def masks_and_two_stream():
    n=4
    order=[3,1,2,0]
    ranks=np.argsort(order)
    causal=np.tril(np.ones((n,n),dtype=int))
    content=(ranks[None,:] <= ranks[:,None]).astype(int)
    query=(ranks[None,:] < ranks[:,None]).astype(int)
    prefix=np.zeros((6,6),dtype=int)
    prefix[:3,:3]=1;prefix[3:,:3]=1;prefix[3:,3:]=np.tril(np.ones((3,3),dtype=int))
    def flow(wrong=False):
        x=torch.tensor([1.,2.,4.,8.],dtype=torch.float64,requires_grad=True)
        h=torch.cat([torch.zeros(1,dtype=torch.float64),x])
        q=torch.tensor([.1,.2,.3,.4],dtype=torch.float64)
        for _ in range(2):
            hnext=[h[0]]
            for i in range(n):
                keys=[0]+[j+1 for j in range(n) if wrong or content[i,j]]
                hnext.append(h[i+1]+h[keys].mean())
            q=torch.stack([q[i]+h[[0]+[j+1 for j in range(n) if query[i,j]]].mean() for i in range(n)])
            h=torch.stack(hnext)
        jac=torch.stack([torch.autograd.grad(q[i],x,retain_graph=True)[0] for i in range(n)])
        return dict(query=q.detach().tolist(),content=h.detach().tolist(),
                    jacobian=jac.tolist(),self_token_gradient=jac.diag().tolist())
    # Exact chain-rule factorization for a positive distribution on four binary positions.
    weighted={bits:Fraction(1+8*(bits[0]==bits[2])+4*(bits[1]==bits[3])) for bits in product([0,1],repeat=4)}
    total=sum(weighted.values())
    joint={b:w/total for b,w in weighted.items()}
    observation=(0,1,0,1)
    factorizations=[]
    for ordering in permutations(range(4)):
        conditions={};prob=Fraction(1);terms=[]
        for position in ordering:
            denom=sum(p for b,p in joint.items() if all(b[k]==v for k,v in conditions.items()))
            num=sum(p for b,p in joint.items() if b[position]==observation[position] and all(b[k]==v for k,v in conditions.items()))
            conditional=num/denom;terms.append(str(conditional));prob*=conditional
            conditions[position]=observation[position]
        factorizations.append(dict(order=[i+1 for i in ordering],conditionals=terms,product=str(prob)))
    return dict(row_axis="query position",column_axis="key position",order=[i+1 for i in order],
        causal=causal.tolist(),bidirectional=np.ones((4,4),dtype=int).tolist(),unilm_prefix=prefix.tolist(),
        permutation_content=content.tolist(),permutation_query=query.tolist(),
        two_layers_correct=flow(),two_layers_bad_bidirectional_content=flow(True),
        exact_joint=dict(observation=list(observation),probability=str(joint[observation]),
            decimal=float(joint[observation]),all_24=factorizations),
        new_york=dict(joint=[[.45,.05],[.05,.45]],both_masked_product=.25,
            autoregressive_product=.5*.9,single_mask_conditional=.9,
            nll_independent=-math.log(.25),nll_autoregressive=-math.log(.45)))

def span_boundary():
    p=.2
    weights=np.array([p*(1-p)**(n-1) for n in range(1,11)])
    probabilities=weights/weights.sum()
    left=torch.tensor([.4,-.2],dtype=torch.float64,requires_grad=True)
    right=torch.tensor([.1,.5],dtype=torch.float64,requires_grad=True)
    position=torch.eye(3,dtype=torch.float64,requires_grad=True)
    weight=torch.tensor([[.2,-.3,.1,.4,.1,.2,-.1],
                         [-.1,.4,.2,-.2,.3,-.1,.1],
                         [.3,.1,-.4,.2,-.2,.4,.2],
                         [.1,-.2,.3,.1,.2,.1,.5]],dtype=torch.float64,requires_grad=True)
    target=torch.tensor([1,2,3])
    def forward(a,b,c,w):
        features=torch.cat([a.repeat(3,1),b.repeat(3,1),c],dim=1)
        logits=features@w.T
        return features,logits,F.cross_entropy(logits,target)
    features,logits,loss=forward(left,right,position,weight)
    grads=torch.autograd.grad(loss,(left,right,position,weight))
    updated=[v-.2*g for v,g in zip((left,right,position,weight),grads)]
    _,after,after_loss=forward(*updated)
    return dict(geometric_probability=p,max_span=10,renormalized_lengths=probabilities.tolist(),
        expected_length=float(np.dot(np.arange(1,11),probabilities)),
        bart_poisson_mean=3.,bart_zero_span_probability=math.exp(-3),
        boundary_input=features.detach().tolist(),weight=weight.detach().tolist(),
        target=target.tolist(),logits=logits.detach().tolist(),probabilities=logits.softmax(-1).detach().tolist(),
        loss=float(loss.detach()),left_gradient=grads[0].tolist(),right_gradient=grads[1].tolist(),
        position_gradient=grads[2].tolist(),weight_gradient=grads[3].tolist(),
        learning_rate=.2,after_probabilities=after.softmax(-1).detach().tolist(),after_loss=float(after_loss.detach()),
        interpretation="SBO head receives left/right boundary states and relative position; the toy head is linear.")

def sequence_targets():
    original=list("ABCDEF")
    probabilities=np.array([.8,.7,.6,.5,.9,.4])
    mass_input=["A","B","MASK","MASK","E","F"]
    mass_decoder=["MASK","MASK","MASK","C","MASK","MASK"]
    mass_target=[None,None,"C","D",None,None]
    bart_input=["A","MASK","B","MASK","E","F"]
    bart_decoder=["BOS","A","B","C","D","E"]
    return dict(original=original,mass_encoder=mass_input,mass_decoder_full=mass_decoder,
        mass_target_full=mass_target,mass_compact_decoder=["MASK","C"],mass_compact_positions_zero_based=[2,3],
        bart_encoder=bart_input,bart_decoder=bart_decoder,bart_target=original,
        bart_spans=[dict(start=1,end=1,length=0),dict(start=2,end=4,length=2)],
        t5_encoder=["A","B","<X>","E","<Y>"],t5_target=["<X>","C","D","<Y>","F","<Z>"],
        target_probabilities=probabilities.tolist(),mass_sum_nll=float(-np.log(probabilities[2:4]).sum()),
        mass_mean_nll=float(-np.log(probabilities[2:4]).mean()),
        bart_sum_nll=float(-np.log(probabilities).sum()),bart_mean_nll=float(-np.log(probabilities).mean()),
        note="MASS uses original positional indices; the compact view drops masked decoder slots. This is a formatting calculation.")

def rtd_arithmetic():
    real=torch.tensor([1.,1.,0.,1.,1.],dtype=torch.float64)
    p=torch.tensor([.8,.75,.25,.9,.8],dtype=torch.float64)
    z=torch.logit(p).requires_grad_()
    loss=F.binary_cross_entropy_with_logits(z,real)
    grad=torch.autograd.grad(loss,z)[0]
    new_z=z-.5*grad
    wrong=real.clone();wrong[-1]=0
    return dict(original=["the","chef","cooked","the","meal"],
        selected_positions_one_based=[3,5],sampled=["ate","meal"],
        corrupt=["the","chef","ate","the","meal"],real_label=real.tolist(),
        real_probability=p.tolist(),loss=float(loss.detach()),gradient=grad.tolist(),learning_rate=.5,
        after_probability=new_z.sigmoid().detach().tolist(),
        after_loss=float(F.binary_cross_entropy_with_logits(new_z,real).detach()),
        wrong_selected_as_fake_gradient=((p-wrong)/5).tolist(),
        selected_rate=.15,generator_correct_given_selected=.4,
        actual_changed_rate=.15*(1-.4),all_original_accuracy=1-.15*(1-.4))

def shared_gradient(data,plans):
    _,e=lab.setup_models()
    idx=slice(0,4);part={k:v[idx] for k,v in data["train"].items()}
    plan={k:v[idx] for k,v in plans["train"].items()}
    g=e.generator(plan["generator_input"],part["valid"])
    lg=F.cross_entropy(g[plan["chosen"]],part["ids"][plan["chosen"]])
    ids=lab.sample_generator(g,plan["chosen"],part["ids"],torch.Generator().manual_seed(77))
    target=(ids==part["ids"]).float()
    d=e.discriminate(ids,part["valid"])
    ld=F.binary_cross_entropy_with_logits(d[part["content"]],target[part["content"]])
    shared=e.discriminator.bank.token.weight
    gg=torch.autograd.grad(lg,shared,retain_graph=True)[0]
    gd=torch.autograd.grad(ld,shared,retain_graph=True)[0]
    combined=torch.autograd.grad(lg+lab.DISC_WEIGHT*ld,shared,retain_graph=True)[0]
    through_sample=torch.autograd.grad(ld,g,allow_unused=True,retain_graph=True)[0]
    private=torch.autograd.grad(ld,e.generator.encoder.blocks[0].qkv.weight,allow_unused=True)[0]
    torch.save(dict(generator=gg,discriminator=gd,combined=combined,ids=part["ids"],
                    sampled=ids,chosen=plan["chosen"]),lab.OUT/"shared-gradient.pt")
    return dict(generator_loss=float(lg.detach()),discriminator_loss=float(ld.detach()),
        shared_generator_norm=float(gg.norm()),shared_discriminator_norm=float(gd.norm()),
        shared_combined_norm=float(combined.norm()),
        maximum_additivity_error=float((combined-gg-lab.DISC_WEIGHT*gd).abs().max()),
        discriminator_gradient_to_generator_logits=through_sample,
        discriminator_gradient_to_generator_private_qkv=private,
        shared_token_weight_is_same_object=e.generator.encoder.bank.token.weight is shared)

def quickthought():
    center=torch.tensor([1.,.5],dtype=torch.float64,requires_grad=True)
    candidates=torch.tensor([[.2,.1],[1.2,.8],[-.4,.5]],dtype=torch.float64)
    scores=candidates@center
    loss=F.cross_entropy(scores[None],torch.tensor([1]))
    grad=torch.autograd.grad(loss,center)[0]
    return dict(center=center.detach().tolist(),candidates=candidates.tolist(),scores=scores.detach().tolist(),
        probability=scores.softmax(0).detach().tolist(),positive=1,loss=float(loss.detach()),
        gradient=grad.tolist(),after_center=(center-.2*grad).detach().tolist())

def run(data=None,plans=None):
    if data is None:data=torch.load(lab.OUT/"data.pt",weights_only=False)
    if plans is None:plans=torch.load(lab.OUT/"fixed-plans.pt",weights_only=True)
    r=dict(attention=masks_and_two_stream(),span=span_boundary(),seq2seq=sequence_targets(),
           rtd=rtd_arithmetic(),shared=shared_gradient(data,plans),quickthought=quickthought())
    lab.dump(lab.OUT/"mechanisms.json",r)
    return r

if __name__=="__main__":run()
