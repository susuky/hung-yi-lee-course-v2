"""Small, inspectable calculations accompanying the 2017 RNN generation lecture."""
from pathlib import Path
import json, math
import numpy as np
import torch

OUT = Path("experiments/output/seq2seq-rnn-attention-2017")
DT = torch.float64

def arr(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

def js(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {k:js(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [js(v) for v in x]
    return x

def attention_lab():
    H = torch.tensor([[2.,0.],[0.,3.],[1.,1.]],dtype=DT,requires_grad=True)
    e = torch.log(torch.tensor([3.,2.,1.],dtype=DT)).requires_grad_()
    a=e.softmax(0); c=a@H
    target=torch.tensor([1.,2.],dtype=DT)
    loss=(c-target).square().sum()/2
    loss.backward()
    dc=arr(c-target); an=arr(a); hn=arr(H); cn=arr(c)
    manual_e=an*((hn-cn)@dc)
    manual_H=an[:,None]*dc[None,:]
    # An actual additive scoring network; its dependence on H adds a second path.
    h=torch.tensor([[1.,0.],[0.,2.],[1.,1.]],dtype=DT,requires_grad=True)
    q=torch.tensor([.2,-.3],dtype=DT,requires_grad=True)
    Wk=torch.tensor([[.8,-.2],[.1,.6]],dtype=DT)
    Wq=torch.tensor([[.5,.1],[-.4,.3]],dtype=DT)
    bias=torch.tensor([.1,-.2],dtype=DT)
    v=torch.tensor([.7,-.5],dtype=DT)
    u=torch.tanh(h@Wk.T+q@Wq.T+bias)
    scores=u@v; alpha=scores.softmax(0); ctx=alpha@h
    out=torch.tensor([[.4,-.3],[-.2,.6]],dtype=DT)
    logits=out@ctx
    ce=-logits.log_softmax(0)[1]; ce.backward()
    p=arr(logits.softmax(0)); dc2=arr(out).T@(p-np.array([0.,1.]))
    de2=arr(alpha)*((arr(h)-arr(ctx))@dc2)
    du=de2[:,None]*(1-arr(u)**2)*arr(v)
    dh=arr(alpha)[:,None]*dc2+du@arr(Wk)
    dq=du.sum(0)@arr(Wq)
    return js({"weighted_sum":{"H":H,"scores":e,"alpha":a,"context":c,"target":target,
                  "loss":loss,"context_gradient":dc,"score_gradient":e.grad,
                  "manual_score_gradient":manual_e,"H_gradient":H.grad,"manual_H_gradient":manual_H},
               "additive":{"H":h,"query":q,"W_key":Wk,"W_query":Wq,"bias":bias,"v":v,
                   "tanh_features":u,"scores":scores,"alpha":alpha,"context":ctx,
                   "output_weight":out,"logits":logits,"probabilities":p,"target":1,"loss":ce,
                   "H_gradient":h.grad,"query_gradient":q.grad,
                   "manual_H_gradient":dh,"manual_query_gradient":dq},
               "gradient_max_error":max(float(np.max(np.abs(manual_e-arr(e.grad)))),
                   float(np.max(np.abs(manual_H-arr(H.grad)))),
                   float(np.max(np.abs(dh-arr(h.grad)))),float(np.max(np.abs(dq-arr(q.grad)))))})

def memory_lab():
    K=np.array([[1.,0.],[0.,1.],[1.,1.]])
    V=np.array([[0.,2.],[2.,0.],[1.,-1.]])
    q=np.array([1.,0.]); hops=[]
    for index in range(2):
        scores=K@q; weights=np.exp(scores-scores.max()); weights/=weights.sum()
        read=weights@V; next_query=q+read
        hops.append({"hop":index+1,"query":q.copy(),"scores":scores,"weights":weights,
                     "read":read,"next_query":next_query})
        q=next_query
    return js({"keys":K,"values":V,"hops":hops})

def ntm_lab():
    M=torch.tensor([[1.,2.],[3.,4.],[5.,6.]],dtype=DT,requires_grad=True)
    w=torch.tensor([.6,.3,.1],dtype=DT,requires_grad=True)
    erase=torch.tensor([.5,1.],dtype=DT,requires_grad=True)
    add=torch.tensor([2.,-1.],dtype=DT,requires_grad=True)
    erased=M*(1-w[:,None]*erase)
    written=erased+w[:,None]*add
    read_w=torch.tensor([.2,.5,.3],dtype=DT)
    read=read_w@written
    target=torch.tensor([1.,2.],dtype=DT)
    loss=(read-target).square().sum()/2; loss.backward()
    d=arr(read-target); rw=arr(read_w)
    manual_M=rw[:,None]*(1-arr(w)[:,None]*arr(erase))*d
    manual_w=rw*((arr(add)-arr(M)*arr(erase))@d)
    manual_e=-np.sum(rw[:,None]*arr(M)*arr(w)[:,None],axis=0)*d
    manual_a=np.dot(rw,arr(w))*d
    address_M=np.array([[1.,0.],[0.,1.],[-1.,0.]])
    key=np.array([1.,0.]); beta=2.
    cosine=address_M@key/(np.linalg.norm(address_M,axis=1)*np.linalg.norm(key))
    content=np.exp(beta*cosine); content/=content.sum()
    prev=np.array([0.,1.,0.]); gate=.6
    interpolated=gate*content+(1-gate)*prev
    shifts=np.array([-1,0,1]); shift_weights=np.array([.1,.2,.7])
    shifted=sum(float(p)*np.roll(interpolated,int(s)) for s,p in zip(shifts,shift_weights))
    gamma=2.; sharpened=shifted**gamma; sharpened/=sharpened.sum()
    return js({"write":{"memory_before":M,"write_weights":w,"erase":erase,"add":add,
                    "after_erase":erased,"after_add":written,"read_weights":read_w,"read":read,
                    "target":target,"loss":loss,
                    "gradients":{"memory":M.grad,"write_weights":w.grad,"erase":erase.grad,"add":add.grad},
                    "manual_gradients":{"memory":manual_M,"write_weights":manual_w,"erase":manual_e,"add":manual_a},
                    "gradient_max_error":max(float(np.max(np.abs(arr(t)-a))) for t,a in [
                         (M.grad,manual_M),(w.grad,manual_w),(erase.grad,manual_e),(add.grad,manual_a)])},
               "addressing":{"memory":address_M,"key":key,"beta":beta,"cosine":cosine,
                    "content_weights":content,"previous_weights":prev,"gate":gate,
                    "interpolated":interpolated,"shifts":shifts,"shift_weights":shift_weights,
                    "shifted":shifted,"gamma":gamma,"final_weights":sharpened},
               "erase_boundary_example":{"memory":4.,"weight":1.,"erase":1.,"after_erase":0.,
                    "note":"exact 0/1 are illustrative limiting values of soft gates"}})

def coverage_lab():
    A=np.array([[.7,.2,.1],[.6,.3,.1],[.4,.4,.2],[.5,.2,.3]])
    scores=torch.tensor(np.log(A),dtype=DT,requires_grad=True)
    alpha=scores.softmax(-1)
    T,N=A.shape; tau=T/N
    col=alpha.sum(0); loss=((col-tau)**2).sum(); loss.backward()
    da=2*(A.sum(0)-tau)
    manual=A*(da[None,:]-(A*da[None,:]).sum(1,keepdims=True))
    eta=.1
    updated=torch.softmax(scores.detach()-eta*scores.grad,-1)
    return js({"alpha":A,"source_positions":N,"output_steps":T,"tau":tau,
               "column_sums":col,"penalty":loss,"score_gradient":scores.grad,
               "manual_score_gradient":manual,"eta":eta,"after_one_step":updated,
               "after_penalty":((updated.sum(0)-tau)**2).sum(),
               "tau1_penalty":float(((A.sum(0)-1)**2).sum()),
               "tau1_minimum":(T-N)**2/N,
               "gradient_max_error":float(np.max(np.abs(manual-arr(scores.grad))))})

def feedback_lab():
    discrete=np.array([[.45,.05],[.05,.45]])
    mixed=np.full((2,2),.25)
    values=np.array([0.,2.]); p=np.array([.5,.5])
    return {"first_words":["happy","sad"],"second_words":["smile","cry"],
            "first_probability":[.5,.5],"conditional_smile":[.9,.1],
            "sampled_joint":discrete.tolist(),"averaged_input_joint":mixed.tolist(),
            "mismatch_sampled":.1,"mismatch_averaged_input":.5,
            "average_embedding":1.,"tanh_of_average":float(np.tanh(p@values)),
            "average_of_tanh":float(p@np.tanh(values)),
            "condition":"toy decoder maps both averaged first-word embeddings to P(smile)=P(cry)=0.5"}

def sequence_reward_lab():
    theta=torch.tensor([math.log(.6/.4),math.log(.7/.3),math.log(.2/.8)],dtype=DT,requires_grad=True)
    rewards=torch.tensor([1.,0.,0.,1.],dtype=DT)
    def distribution(t):
        p,a,b=t.sigmoid()
        return torch.stack([p*a,p*(1-a),(1-p)*b,(1-p)*(1-b)])
    P=distribution(theta); J=(P*rewards).sum()
    grad=torch.autograd.grad(J,theta,retain_graph=True)[0]
    score_grad=torch.stack([torch.autograd.grad(P[i].log(),theta,retain_graph=True)[0] for i in range(4)])
    baselines=torch.tensor([[.5,.6,0.],[.5,.6,0.],[.5,0.,.4],[.5,0.,.4]],dtype=DT)
    with_baseline=(P[:,None].detach()*(rewards[:,None]-baselines)*score_grad).sum(0)
    # Exactly enumerate all four trajectories for a short, deterministic optimization.
    learned=theta.detach().clone().requires_grad_(); trace=[]
    for update in range(21):
        probs=distribution(learned); objective=(probs*rewards).sum()
        trace.append({"update":update,"theta":arr(learned).copy(),
                      "probabilities":arr(probs).copy(),"expected_reward":float(objective.detach())})
        if update<20:
            gradient=torch.autograd.grad(objective,learned)[0]
            with torch.no_grad(): learned.add_(.5*gradient)
    return js({"paths":["AA","AB","BA","BB"],"theta_initial":theta,"probabilities":P,
               "reward":rewards,"expected_reward":J,"gradient":grad,
               "score_gradients":score_grad,"prefix_only_baselines":baselines,
               "expected_baseline_gradient":with_baseline,
               "gradient_max_error":float((grad-with_baseline).abs().max()),
               "sample_AB_loss_gradient_with_baseline05":(-(.0-.5)*score_grad[1]),
               "optimization":{"optimizer":"exact expected-reward gradient ascent","learning_rate":.5,
                               "updates":20,"trace":trace}})

def run():
    result={"attention":attention_lab(),"memory":memory_lab(),"ntm":ntm_lab(),
            "coverage":coverage_lab(),"feedback":feedback_lab(),"sequence_reward":sequence_reward_lab(),
            "beam_hand":{"greedy_ABB":.6*.6*.6,"alternative_BBB":.4*.9*.9,
                         "B_prefix":.4,"BB_prefix":.36}}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"mechanisms.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    r=run()
    print(json.dumps({"attention_loss":r["attention"]["weighted_sum"]["loss"],
          "attention_gradient_error":r["attention"]["gradient_max_error"],
          "ntm_gradient_error":r["ntm"]["write"]["gradient_max_error"],
          "coverage":r["coverage"]["penalty"],
          "reward":r["sequence_reward"]["expected_reward"],
          "reward_after":r["sequence_reward"]["optimization"]["trace"][-1]["expected_reward"]},indent=2))
