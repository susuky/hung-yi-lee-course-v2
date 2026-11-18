"""Exact worked examples for Attention-based Model 2018; no fitted observations."""
from pathlib import Path
import json, numpy as np, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/attention-mechanisms-2018'
def sm(x,axis=-1):
    z=np.asarray(x,dtype=np.float64);z=z-z.max(axis=axis,keepdims=True)
    return np.exp(z)/np.exp(z).sum(axis=axis,keepdims=True)
def sigmoid(x): return 1/(1+np.exp(-x))
def logit(x): return np.log(np.asarray(x)/(1-np.asarray(x)))
def invsp(x):return np.log(np.expm1(x))
def serial(v):
    if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [serial(x) for x in v]
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,(np.integer,np.floating)):return v.item()
    return v
def central(fn,x,h=1e-6):
    result=np.empty_like(x)
    for i in range(len(x)):
        xp=x.copy();xm=x.copy();xp[i]+=h;xm[i]-=h
        result[i]=(fn(xp)-fn(xm))/(2*h)
    return result

def memory():
    k=np.array([[np.log(2),0],[0,np.log(2)],[-np.log(2),0]])
    v=np.array([[2.,0.],[0.,4.],[1.,1.]])
    q=np.array([1.,0.]);scores=k@q;a=sm(scores);o=a@v
    q2=q+o;k2=v;v2=np.array([[1.,0.],[0.,2.],[1.,1.]])
    s2=k2@q2;a2=sm(s2);o2=a2@v2
    g=np.array([1.,-.5])
    score_grad=a*((v-o)@g)
    ts=torch.tensor(scores,requires_grad=True)
    loss=torch.softmax(ts,0)@torch.tensor(v)@torch.tensor(g)
    tg=torch.autograd.grad(loss,ts)[0].numpy()
    fd=central(lambda s:float(sm(s)@v@g),scores)
    perm=np.array([2,0,1]);op=sm(k[perm]@q)@v[perm]
    kscaled=k.copy();kscaled[0]*=10
    cosine=k@q/(np.linalg.norm(k,axis=1)*np.linalg.norm(q))
    cosine_scaled=kscaled@q/(np.linalg.norm(kscaled,axis=1)*np.linalg.norm(q))
    pe=np.array([[(1-j/3)-(h/4)*(1-2*j/3) for h in range(1,5)] for j in range(1,4)])
    pe2=np.array([[(1-j/2)-(h/4)*(1-2*j/2) for h in range(1,5)] for j in range(1,3)])
    word=np.array([[1.,0,0,0],[0,1.,0,0]])
    maskscores=np.array([-2.,-1.,0.])
    return dict(keys=k,values=v,query=q,scores=scores,weights=a,read=o,next_query=q2,
                hop2_keys=k2,hop2_values=v2,hop2_scores=s2,hop2_weights=a2,hop2_read=o2,
                read_loss_gradient=g,score_gradient=score_grad,torch_gradient=tg,finite_difference=fd,
                gradient_max_error=float(np.max(np.abs(tg-fd))),permuted_read=op,
                dot_scaled_weights=sm(kscaled@q),cosine=cosine,cosine_scaled=cosine_scaled,
                pe_J3_d4=pe,pe_J2_d4=pe2,bow_AB=word.sum(0),bow_BA=word[::-1].sum(0),
                pe_AB=(pe2*word).sum(0),pe_BA=(pe2*word[::-1]).sum(0),
                padding_scores=maskscores,padding_unmasked=sm(maskscores),
                padding_masked=sm(np.array([-2.,-1.,-np.inf])))

def bidaf():
    S=np.array([[2.,0.],[1.,3.],[-1.,1.]])
    H=np.array([[1.,0.],[0.,2.],[1.,1.]])
    U=np.eye(2)
    A=sm(S,1);attended=A@U;b=sm(S.max(1));context=b@H
    G=np.concatenate([H,attended,H*attended,H*context],1)
    ps=np.array([.2,.3,.5]);pe=np.array([.6,.3,.1])
    joints=ps[:,None]*pe[None,:];valid=np.triu(np.ones((3,3),dtype=bool))
    best=np.unravel_index(np.argmax(np.where(valid,joints,-np.inf)),joints.shape)
    # An independent prefix-maximum dynamic program computes the same constrained span.
    best_start=0;val=-1.;dp=None
    for end in range(3):
        if ps[end]>ps[best_start]:best_start=end
        score=ps[best_start]*pe[end]
        if score>val:val=score;dp=(best_start,end)
    return dict(scores=S,context=H,query=U,c2q_weights=A,c2q_read=attended,
                q2c_max=S.max(1),q2c_weights=b,q2c_read=context,fused=G,
                output_start=ps,output_end=pe,joint=joints,valid=valid,
                independent_argmax=[int(ps.argmax()),int(pe.argmax())],
                constrained_argmax=list(best),prefix_max_argmax=list(dp),
                target_span=[1,2],target_nll=float(-np.log(ps[1])-np.log(pe[2])))

def spatial():
    C=np.array([[2.,0.,-1.],[0.,1.,3.]])
    V=np.array([[1.,0.],[0.,2.],[.5,1.]])
    Q=np.array([.5,.5]);w=sm(C.max(0));o=w@V;u=o+Q
    scores2=V@u;w2=sm(scores2);v2=np.array([[1.,0.],[0.,1.],[1.,1.]])
    o2=w2@v2
    return dict(word_patch_scores=C,word_max=C.max(0),hop1_weights=w,
                evidence_vectors=V,hop1_read=o,question=Q,updated_query=u,
                hop2_keys=V,hop2_scores=scores2,hop2_weights=w2,
                hop2_values=v2,hop2_read=o2,final_state=u+o2,
                note='Fixed numeric vectors illustrating equations 1–10; no claimed image inference.')

def ntm():
    M=np.array([[1.,0.],[0.,1.],[1.,1.]])
    prior=np.array([.1,.8,.1]);readw=np.array([.2,.5,.3])
    theta=np.concatenate([[1.,.2],[invsp(2.)],[logit(.25)],np.log([.1,.8,.1]),
                          [invsp(1.)],logit([.5,.25]),[1.,-.5]])
    def forward(t,full=False):
        mem=torch.tensor(M);old=torch.tensor(prior)
        key=t[:2];beta=torch.nn.functional.softplus(t[2]);gate=torch.sigmoid(t[3])
        shift=torch.softmax(t[4:7],0);gamma=1+torch.nn.functional.softplus(t[7])
        erase=torch.sigmoid(t[8:10]);add=t[10:12]
        cosine=mem@key/(torch.linalg.vector_norm(mem,dim=1)*torch.linalg.vector_norm(key))
        wc=torch.softmax(beta*cosine,0);wg=gate*wc+(1-gate)*old
        ws=sum(shift[z]*torch.roll(wg,z-1) for z in range(3))
        w=ws.pow(gamma);w=w/w.sum()
        erased=mem*(1-w[:,None]*erase)
        updated=erased+w[:,None]*add
        read=torch.tensor(readw)@updated
        loss=read@torch.tensor([.7,-.2])
        if not full:return loss
        return loss,dict(memory=mem,prior_weights=old,key=key,beta=beta,gate=gate,shift=shift,gamma=gamma,
                         cosine=cosine,content_weights=wc,interpolated_weights=wg,shifted_weights=ws,
                         final_weights=w,erase=erase,add=add,erased=erased,updated=updated,read_weights=torch.tensor(readw),read=read)
    t=torch.tensor(theta,requires_grad=True);loss,v=forward(t,True)
    grad=torch.autograd.grad(loss,t)[0].numpy()
    fd=central(lambda a:float(forward(torch.tensor(a)).detach()),theta)
    v={k:q.detach().numpy() for k,q in v.items()}
    # Fixed write weights isolate the direct erase/add derivatives.
    w=np.array([.6,.3,.1]);e=np.array([.5,.25]);a=np.array([1.,-.5])
    E=M*(1-w[:,None]*e);updated=E+w[:,None]*a
    v.update(parameter_vector=theta,objective=float(loss.detach()),gradient=grad,finite_difference=fd,
             gradient_max_error=float(np.max(np.abs(grad-fd))),fixed_weights=w,fixed_erase=e,fixed_add=a,
             fixed_erased=E,fixed_updated=updated,d_updated_d_memory=1-w[:,None]*e,
             d_updated_d_erase=-w[:,None]*M,d_updated_d_add=np.repeat(w[:,None],2,axis=1),
             d_updated_d_write_weight=a-e*M,
             multihead_global_erase_then_add=2*(1-.5)*(1-.5)+1,
             multihead_sequential_erase_add= (2*(1-.5)+1)*(1-.5),
             shift_convention='w_shift[i] = sum_delta s[delta] * w_gate[(i-delta) mod N], delta=-1,0,+1')
    return v

def reasonet():
    probs=np.array([.2,.6,.4,.8,.9]);theta=logit(probs)
    def terms(t):
        p=torch.sigmoid(t);g1,g2=p[:2];q=p[2:]
        stop=torch.stack([g1,(1-g1)*g2,(1-g1)*(1-g2)])
        pi=torch.stack([stop*(1-q),stop*q],dim=1)
        reward=torch.tensor([[0.,1.]]).repeat(3,1)
        expected=(pi*reward).sum()
        return stop,q,pi,reward,expected
    t=torch.tensor(theta,requires_grad=True)
    stop,q,pi,r,J=terms(t)
    gradient=torch.autograd.grad(J,t,retain_graph=True)[0]
    baseline=J.detach()
    surrogate=(pi.detach()*(r-baseline)*torch.log(pi)).sum()
    grad_baseline=torch.autograd.grad(surrogate,t,retain_graph=True)[0]
    normalized=(pi.detach()*(r/baseline-1)*torch.log(pi)).sum()
    grad_normalized=torch.autograd.grad(normalized,t,retain_graph=True)[0]
    grad_log=torch.autograd.grad(torch.log(J),t,retain_graph=True)[0]
    expected_steps=stop@torch.tensor([1.,2.,3.])
    grad_cost=torch.autograd.grad(J-.05*expected_steps,t)[0]
    fd=central(lambda a:float(terms(torch.tensor(a))[-1]),theta)
    observed=np.array([.0011,.5747,.9178])
    observed_unconditional=observed*np.r_[1.,np.cumprod(1-observed[:-1])]
    return dict(gates=probs[:2],correct_given_stop=probs[2:],parameters=theta,
                stop_probability=stop.detach().numpy(),episodes=pi.detach().numpy(),reward=r.numpy(),
                expected_correct=float(J.detach()),expected_steps=float(expected_steps.detach()),
                gradient=gradient.numpy(),baseline_gradient=grad_baseline.numpy(),
                normalized_gradient=grad_normalized.numpy(),log_expected_gradient=grad_log.numpy(),
                step_cost=.05,cost_gradient=grad_cost.numpy(),finite_difference=fd,
                gradient_max_error=float(np.max(np.abs(gradient.numpy()-fd))),
                paper_fig3_gate_probability=observed,paper_fig3_stop_probability=observed_unconditional,
                note='Enumerates 3 stops × 2 answers; stop forced at 3. Step cost is a separate worked extension.')

def stack():
    s=np.array([.8,.3,-1.,-1.]);v=.6;a=np.array([.7,.2,.1])
    push=np.r_[v,s[:-1]];pop=np.r_[s[1:],-1];operations=np.stack([push,pop,s]);out=a@operations
    weights=np.array([1.,.5,.25,0.])
    z=torch.tensor(np.log(a),requires_grad=True);vv=torch.tensor(v,requires_grad=True)
    st=torch.tensor(s);ops=torch.stack([torch.cat([vv[None],st[:-1]]),
                                      torch.cat([st[1:],torch.tensor([-1.])]),st])
    mixed=torch.softmax(z,0)@ops;L=mixed@torch.tensor(weights)
    gz,gv=torch.autograd.grad(L,[z,vv])
    fd=central(lambda q:float(sm(q)@operations@weights),np.log(a))
    return dict(old=s,push_value=v,action_weights=a,push_result=push,pop_result=pop,
                nothing_result=s,mixed_result=out,loss_direction=weights,action_logit_gradient=gz.numpy(),
                push_value_gradient=float(gv),finite_difference=fd,
                gradient_max_error=float(np.max(np.abs(gz.numpy()-fd))),
                next_nonlinear_from_mixed=float(sigmoid(4*out[0]-1)),
                mixture_of_next_nonlinear=float(a@sigmoid(4*operations[:,0]-1)),
                note='Continuous mixture state followed by one nonlinear controller computation.')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=dict(memory=memory(),bidaf=bidaf(),spatial=spatial(),ntm=ntm(),reasonet=reasonet(),stack=stack())
    (OUT/'mechanisms.json').write_text(json.dumps(serial(d),ensure_ascii=False,indent=2),encoding='utf-8')
    arrays={}
    for k,v in d.items():
        for n,q in v.items():
            if isinstance(q,np.ndarray):arrays[k+'__'+n]=q
    np.savez_compressed(OUT/'mechanisms.npz',**arrays)
    print(json.dumps({k:serial({n:q for n,q in v.items() if n in ['gradient_max_error','read','weights','hop2_weights','mixed_result','expected_correct','expected_steps','q2c_weights']}) for k,v in d.items()},indent=2),flush=True)
if __name__=='__main__':main()
