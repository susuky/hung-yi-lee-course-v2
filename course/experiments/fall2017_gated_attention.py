"""Fall 2017 gated RNN / attention / memory / decoding worked experiments.

All numeric cases below are teaching examples, except explicitly labeled lecture
probabilities and reported-paper tables. float64 throughout; no data download.
Run: python experiments/fall2017_gated_attention.py --numerics
"""
from __future__ import annotations
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/fall2017-gated-attention"
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)

def tensor(x, grad=False):
    return torch.tensor(x, dtype=torch.float64, requires_grad=grad)

def plain(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, dict): return {k: plain(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [plain(v) for v in x]
    if isinstance(x,np.generic): return x.item()
    return x

def finite_gradient(fun, value, eps=1e-6):
    a=np.asarray(value,dtype=float).copy(); result=np.zeros_like(a)
    for ix in np.ndindex(a.shape):
        lo=a.copy(); hi=a.copy(); lo[ix]-=eps; hi[ix]+=eps
        result[ix]=(float(fun(hi))-float(fun(lo)))/(2*eps)
    return result

def lstm_step(x,h,c,theta,peepholes=None,lecture_peepholes=False):
    w=theta[:32].reshape(4,2,4); b=theta[32:].reshape(4,2)
    raw=torch.einsum("gij,j->gi",w,torch.cat((x,h)))+b
    if peepholes is not None and lecture_peepholes:
        raw=raw+peepholes*c[None,:]
    z=torch.tanh(raw[0]); i=torch.sigmoid(raw[1]); f=torch.sigmoid(raw[2])
    if peepholes is not None and not lecture_peepholes:
        i=torch.sigmoid(raw[1]+peepholes[0]*c)
        f=torch.sigmoid(raw[2]+peepholes[1]*c)
    cnew=f*c+i*z
    o_raw=raw[3]
    if peepholes is not None and not lecture_peepholes:
        o_raw=o_raw+peepholes[2]*cnew
    o=torch.sigmoid(o_raw); hnew=o*torch.tanh(cnew)
    return hnew,cnew,dict(candidate=z,input_gate=i,forget_gate=f,output_gate=o,
                          old_cell=c,new_cell=cnew,new_hidden=hnew)

def gru_step(x,h,theta,reset_after=False):
    w=theta[:24].reshape(3,2,4); b=theta[24:].reshape(3,2)
    z=torch.sigmoid(w[0]@torch.cat((x,h))+b[0])
    r=torch.sigmoid(w[1]@torch.cat((x,h))+b[1])
    recurrent=r*(w[2,:,2:]@h) if reset_after else w[2,:,2:]@(r*h)
    candidate=torch.tanh(w[2,:,:2]@x+recurrent+b[2])
    out=z*h+(1-z)*candidate
    return out,dict(retain_gate=z,reset_gate=r,candidate=candidate,hidden=out,
                    recurrent_candidate_contribution=recurrent)

PREFIXES=["","A","B","AA","AB","BA","BB"]
P_A={"":.6,"A":.4,"B":.1,"AA":.5,"AB":.4,"BA":.5,"BB":.1}
# AA and BA final split .5/.5 completes the parts not numbered on the slide.
LEAVES=["".join(s) for s in itertools.product("AB",repeat=3)]

def path_probability(s, probs=P_A):
    p=1.; pre=""
    for ch in s:
        pa=probs[pre]; p*=pa if ch=="A" else 1-pa; pre+=ch
    return p

def beam_search(width):
    beam=[("",1.)]; trace=[]
    for t in range(3):
        expanded=[(s+c,p*(P_A[s] if c=="A" else 1-P_A[s]))
                  for s,p in beam for c in "AB"]
        expanded.sort(key=lambda z:(-z[1],z[0])); beam=expanded[:width]
        trace.append(dict(step=t+1,expanded=expanded,kept=beam))
    return dict(width=width,trace=trace,result=beam[0])

def numeric_experiments():
    out={}; checks=[]
    def check(name,a,b,tol=2e-8):
        aa=np.asarray(plain(a),dtype=float);bb=np.asarray(plain(b),dtype=float)
        error=float(np.max(np.abs(aa-bb)))
        checks.append(dict(name=name,max_abs_error=error,tolerance=tol,passed=error<=tol))
        if error>tol: raise AssertionError((name,error,tol))
    theta=tensor(np.r_[np.linspace(-.4,.5,32),[.1,-.1,.3,0,.5,-.2,-.3,.2]],True)
    xs=tensor([[.6,-.2],[-.1,.7]])
    h0=tensor([.1,.3]);c0=tensor([.5,-.4],True);target=tensor([.15,-.1])
    h,c=h0,c0;steps=[]
    for x in xs:
        h,c,detail=lstm_step(x,h,c,theta);steps.append(detail)
    loss=.5*((h-target)**2).sum()
    grad,dc0=torch.autograd.grad(loss,(theta,c0),retain_graph=True)
    def loss_fn(th):
        hh,cc=h0,tensor([.5,-.4])
        for x in xs: hh,cc,_=lstm_step(x,hh,cc,tensor(th))
        return .5*((hh-target)**2).sum()
    fd=finite_gradient(loss_fn,plain(theta));check("LSTM 40-parameter gradient",grad,fd)
    def c_end(cinit):
        hh,cc=h0,cinit
        for x in xs: hh,cc,_=lstm_step(x,hh,cc,theta)
        return cc
    jac=torch.autograd.functional.jacobian(c_end,c0)
    jacfd=np.column_stack([(np.asarray(plain(c_end(c0.detach()+tensor(np.eye(2)[i])*1e-6)))-
                           np.asarray(plain(c_end(c0.detach()-tensor(np.eye(2)[i])*1e-6))))/(2e-6)
                          for i in range(2)])
    check("LSTM full cell Jacobian",jac,jacfd)
    direct=torch.diag(steps[0]["forget_gate"]*steps[1]["forget_gate"])
    stdp=tensor([[.2,-.1],[-.3,.25],[.4,.15]])
    slp=tensor([[.1,-.2],[.2,-.1],[-.3,.25],[.4,.15]])
    _,_,std_detail=lstm_step(xs[0],h0,c0,theta,stdp)
    _,_,slide_detail=lstm_step(xs[0],h0,c0,theta,slp,True)
    out["lstm"]=dict(theta=theta,input_sequence=xs,h0=h0,c0=c0,target=target,
        steps=steps,loss=loss,gradient=grad,finite_difference_gradient=fd,
        initial_cell_gradient=dc0,full_cell_jacobian=jac,direct_cell_path=direct,
        standard_peephole_weights=stdp,standard_peephole=std_detail,
        lecture_peephole_weights=slp,lecture_peephole=slide_detail,
        counts=dict(input_size=2,hidden_size=2,vanilla_rnn=10,lstm=40,gru=30,
                    standard_diagonal_peephole=46,lecture_four_branch_diagonal=48),
        bias_retention=[dict(bias=b,forget=float(torch.sigmoid(tensor(b))),
            direct_50_steps=float(torch.sigmoid(tensor(b))**50)) for b in [0.,1.,2.]])
    gt=tensor(np.r_[np.linspace(-.6,.6,24),[.2,-.1,.3,.1,-.2,.25]],True)
    gx=tensor([.4,-.3]);gh=tensor([.4,-.6])
    gout,gdetail=gru_step(gx,gh,gt);alt,adetail=gru_step(gx,gh,gt,True)
    gloss=.5*((gout-tensor([.2,.1]))**2).sum()
    gg=torch.autograd.grad(gloss,gt)[0]
    gfd=finite_gradient(lambda th:.5*((gru_step(gx,gh,tensor(th))[0]-tensor([.2,.1]))**2).sum(),plain(gt))
    check("GRU 30-parameter gradient",gg,gfd)
    old=tensor([.4,-.6]);cand=tensor([.8,.2]);z=tensor([.1,.3]);zt=tensor([.1,.9])
    out["gru"]=dict(theta=gt,input=gx,old_hidden=gh,reset_before=gdetail,reset_after=adetail,
        reset_order_difference=alt-gout,loss=gloss,gradient=gg,finite_difference_gradient=gfd,
        mon_interpolation=dict(old=old,candidate=cand,retain=z,result=z*old+(1-z)*cand),
        thu_interpolation=dict(retain=zt,result=zt*old+(1-zt)*cand),
        equivalent_new_gate=1-z)
    H=tensor([[1.,0.],[1.,.2],[0.,1.],[.2,1.]])
    W=tensor([[1.2,-.2],[.3,.8]],True);q=tensor([1.,0.],True)
    def attention(query,states=H,weight=W):
        score=states@weight@query;alpha=torch.softmax(score,0)
        return score,alpha,alpha@states
    s,a,ctx=attention(q);s2,a2,ctx2=attention(tensor([0.,1.]))
    aloss=.5*((ctx-tensor([.4,.7]))**2).sum()
    dw,dq=torch.autograd.grad(aloss,(W,q))
    afd=finite_gradient(lambda w:.5*((attention(q.detach(),weight=tensor(w))[2]-tensor([.4,.7]))**2).sum(),plain(W))
    check("Attention bilinear gradient",dw,afd)
    padded=torch.cat((H,tensor([[99.,99.]])));masked_scores=padded@W@q
    masked_scores=masked_scores.masked_fill(tensor([0,0,0,0,1]).bool(),-torch.inf)
    masked_a=torch.softmax(masked_scores,0);masked_ctx=masked_a@padded
    check("Masked padding leaves attention unchanged",ctx,masked_ctx,1e-14)
    out["attention"]=dict(states=H,weight=W,query=q,scores=s,alpha=a,context=ctx,
       second_query=[0.,1.],second_scores=s2,second_alpha=a2,second_context=ctx2,
       loss=aloss,weight_gradient=dw,query_gradient=dq,finite_difference_gradient=afd,
       padded_alpha=masked_a,padded_context=masked_ctx)
    logits=tensor(np.vstack((plain(s),plain(s2))),True)
    alpha=torch.softmax(logits,dim=1);mass=alpha.sum(0)
    penalties={};grads={}
    for tau in [1.,.5]:
        pen=((mass-tau)**2).sum()
        penalties[str(tau)]=pen
        grads[str(tau)]=torch.autograd.grad(pen,logits,retain_graph=True)[0]
    check("Coverage tau changes only a constant at fixed lengths",grads["1.0"],grads["0.5"],1e-14)
    check("Coverage penalty constant",penalties["1.0"]-penalties["0.5"],1.,1e-14)
    closed=2*alpha*((mass-1.)[None,:]-(alpha*(mass-1.)[None,:]).sum(1,keepdim=True))
    check("Coverage softmax derivative",closed,grads["1.0"],1e-14)
    out["coverage"]=dict(logits=logits,alpha=alpha,column_mass=mass,penalties=penalties,
       gradients=grads,closed_form_gradient=closed,balanced_target=2/4)
    values=tensor([-1.,2.]);p=tensor([.25,.75])
    out["hard_soft"]=dict(values=values,probabilities=p,expected_context=p@values,
       expected_tanh=p@torch.tanh(values),tanh_expected=torch.tanh(p@values))
    K=tensor([[2.,0.],[0.,2.],[-2.,-2.]])
    V=tensor([[-.5,2.],[1.,.2],[0.,-1.]])
    query=tensor([1.,0.]);hops=[]
    for _ in range(3):
        sc=K@query;aa=torch.softmax(sc,0);read=aa@V
        hops.append(dict(query=query,scores=sc,weights=aa,read=read,next_query=query+read));query=query+read
    out["memory_hops"]=dict(keys=K,values=V,hops=hops)
    M=tensor([[1.,0.],[0.,1.],[1.,1.],[-1.,1.]])
    key=tensor([1.,0.]);prev=tensor([.1,.2,.6,.1]);beta=2.;gate=.7
    cos=(M@key)/(torch.linalg.vector_norm(M,dim=1)*torch.linalg.vector_norm(key))
    content=torch.softmax(beta*cos,0);interp=gate*content+(1-gate)*prev
    shift=tensor([.1,.7,.2]);shifted=sum(shift[j]*torch.roll(interp,j-1) for j in range(3))
    sharp=shifted**2;sharp=sharp/sharp.sum()
    erase=tensor([.25,.75]);add=tensor([.4,-.2])
    erased=M*(1-sharp[:,None]*erase);newM=erased+sharp[:,None]*add
    out["ntm"]=dict(memory=M,key=key,previous_weights=prev,previous_read=prev@M,beta=beta,
       cosine=cos,content=content,gate=gate,interpolated=interp,shifts=[-1,0,1],
       shift_probabilities=shift,shifted=shifted,gamma=2.,weights=sharp,
       erase=erase,add=add,erased_memory=erased,new_memory=newM,next_read=sharp@newM)
    check("NTM addressing remains normalized",sharp.sum(),1.,1e-14)
    oldstack=tensor([.2,.5,.8,-1.]);push=torch.cat((tensor([.9]),oldstack[:-1]))
    pop=torch.cat((oldstack[1:],tensor([-1.])))
    mix=.7*push+.2*pop+.1*oldstack
    out["stack"]=dict(old=oldstack,new_value=.9,empty_sentinel=-1.,
       actions=["PUSH","POP","NO-OP"],weights=[.7,.2,.1],
       push_stack=push,pop_stack=pop,noop_stack=oldstack,new_stack=mix)
    check("Stack weighted update",mix,[.75,.35,.23,.26],1e-14)
    leaves=[dict(sequence=s,probability=path_probability(s)) for s in LEAVES]
    check("Completed eight-leaf tree normalizes",sum(x["probability"] for x in leaves),1.,1e-14)
    out["beam"]=dict(conditional_p_A=P_A,
        completion_note="AA and BA outgoing probabilities .5/.5 are our completion; highlighted slide paths unchanged.",
        leaves=leaves,greedy=beam_search(1),beam2=beam_search(2),beam3=beam_search(3))
    histories=[("teacher_forcing",["","A","AB"]),("model_prefix_BAA",["","B","BA"]),
               ("scheduled_model_then_reference",["","B","BB"])]
    histout=[]
    for name,prelist in histories:
        probs=[P_A[prelist[0]],1-P_A[prelist[1]],1-P_A[prelist[2]]]
        histout.append(dict(name=name,prefixes=prelist,targets=list("ABB"),probabilities=probs,
                            sum_cross_entropy=-sum(math.log(p) for p in probs)))
    out["training_histories"]=histout
    out["soft_feedback"]=dict(proper_joint={"I am":.5,"I are":0.,"you am":0.,"you are":.5},
       merged_then_independent_joint={"I am":.25,"I are":.25,"you am":.25,"you are":.25},
       proper_agreement=1.,merged_agreement=.5)
    theta_rl=tensor([math.log(P_A[p]/(1-P_A[p])) for p in PREFIXES],True)
    rewards=tensor([1. if s=="ABB" else .2 if s=="BBB" else 0. for s in LEAVES])
    def rl_terms(th):
        probs=[];scores=[]
        for seq in LEAVES:
            pr=tensor(1.);logpr=tensor(0.);pre=""
            for char in seq:
                pa=torch.sigmoid(th[PREFIXES.index(pre)])
                pc=pa if char=="A" else 1-pa
                pr=pr*pc;logpr=logpr+torch.log(pc);pre+=char
            probs.append(pr);scores.append(logpr)
        return torch.stack(probs),torch.stack(scores)
    probs,logprobs=rl_terms(theta_rl);J=(probs*rewards).sum()
    exact=torch.autograd.grad(J,theta_rl,retain_graph=True)[0]
    scorevec=torch.stack([torch.autograd.grad(lp,theta_rl,retain_graph=True)[0] for lp in logprobs])
    reinforce=(probs[:,None]*rewards[:,None]*scorevec).sum(0)
    check("Exact expected reward versus REINFORCE",exact,reinforce,1e-14)
    rfd=finite_gradient(lambda th:(rl_terms(tensor(th))[0]*rewards).sum(),plain(theta_rl))
    check("REINFORCE finite difference",exact,rfd)
    norms=scorevec.square().sum(1);optimal=(probs*rewards*norms).sum()/(probs*norms).sum()
    baselines=[]
    for name,base in [("zero",tensor(0.)),("mean_reward",J),("minimum_trace_variance",optimal)]:
        estimates=(rewards-base)[:,None]*scorevec
        mean=(probs[:,None]*estimates).sum(0)
        variance=(probs[:,None]*(estimates-mean).square()).sum()
        check("Action-independent baseline "+name,mean,exact,1e-14)
        baselines.append(dict(name=name,value=base,mean_gradient=mean,trace_variance=variance))
    sample_index=LEAVES.index("BBB")
    sample_loss_gradient=-(rewards[sample_index]-J.detach())*scorevec[sample_index]
    updated=theta_rl.detach()+.2*exact
    newprobs,_=rl_terms(updated)
    out["reinforce"]=dict(prefixes=PREFIXES,theta=theta_rl,sequences=LEAVES,probabilities=probs,
       reward_definition="Teaching reward: ABB=1, BBB=0.2, other sequences=0; not BLEU.",
       rewards=rewards,expected_reward=J,score_gradients=scorevec,
       exact_expected_reward_gradient=exact,reinforce_gradient=reinforce,
       finite_difference_gradient=rfd,baselines=baselines,
       sample=dict(sequence="BBB",reward=.2,baseline=J,loss_gradient=sample_loss_gradient),
       learning_rate=.2,updated_theta=updated,updated_probabilities=newprobs,
       updated_expected_reward=(newprobs*rewards).sum())
    out["mixer_schedule"]=dict(example=dict(predicted_tokens=9,delta=3,
        stages=[dict(xent_prefix=9,reinforce_suffix=0),dict(xent_prefix=6,reinforce_suffix=3),
                dict(xent_prefix=3,reinforce_suffix=6),dict(xent_prefix=0,reinforce_suffix=9)]),
        paper_schedules={"summarization":[20,5,2],"translation":[25,5,3],"captioning":[20,5,2]},
        paper_index_note="Paper counts the start symbol in its s=1 final stage; example counts predicted tokens only.")
    out["reported_results"]=dict(
        las_preprint=dict(rows=["CLDNN-HMM","LAS teacher forcing","LAS+LM","LAS+Sampling","LAS+Sampling+LM"],
          clean_wer=[8.,16.2,12.6,14.1,10.3],noisy_wer=[8.9,19.,14.7,16.5,12.],
          sampling_clean_relative_error_reduction=(16.2-14.1)/16.2,
          lm_after_sampling_clean_relative_error_reduction=(14.1-10.3)/14.1),
        scheduled=dict(metrics=["BLEU-4","METEOR","CIDEr"],baseline=[28.8,24.2,89.5],
          always=[11.2,15.7,49.7],scheduled=[30.6,24.3,92.1],
          absolute_gain=[30.6-28.8,24.3-24.2,92.1-89.5]),
        mixer=dict(tasks=["summarization ROUGE-2","translation BLEU-4","captioning BLEU-4"],
          xent=[13.01,17.74,27.8],mixer=[16.22,20.73,29.16],
          relative_gain=[16.22/13.01-1,20.73/17.74-1,29.16/27.8-1]))
    out["verification"]=dict(checks=checks,passed=all(c["passed"] for c in checks))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"numeric-results.json").write_text(json.dumps(plain(out),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    draw_numeric_figures(out)
    print(json.dumps(dict(numeric_modules=len(out)-1,checks=len(checks),all_passed=out["verification"]["passed"])))
    return plain(out)

def draw_numeric_figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
    steps=np.arange(0,61)
    fig,ax=plt.subplots(figsize=(9,4.8))
    for f,label in [(.5,"f=0.5"),(1/(1+math.exp(-1)),"f=sigmoid(1)"),
                    (1/(1+math.exp(-2)),"f=sigmoid(2)"),(.99,"f=0.99")]:
        ax.semilogy(steps,f**steps,label=label,lw=2)
    ax.set(xlabel="Number of recurrent steps",ylabel="Direct cell-path derivative",
           title="A retained cell path multiplies forget gates")
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(OUT/"forget-path.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),gridspec_kw={"width_ratios":[1,1.4]})
    alphas=np.stack([plain(out["attention"]["alpha"]),plain(out["attention"]["second_alpha"])])
    im=axes[0].imshow(alphas,vmin=0,vmax=1,cmap="Blues",aspect="auto")
    axes[0].set(xticks=range(4),xticklabels=["h1","h2","h3","h4"],yticks=[0,1],
      yticklabels=["query 1","query 2"],title="Bilinear attention")
    for i in range(2):
        for j in range(4): axes[0].text(j,i,f"{alphas[i,j]:.3f}",ha="center",va="center")
    axes[1].bar(range(4),alphas.sum(0),color="#4777aa")
    axes[1].axhline(.5,color="#b45136",ls="--",label="T / N = 0.5")
    axes[1].set(xticks=range(4),xticklabels=["h1","h2","h3","h4"],ylim=(0,1.1),
       ylabel="Total attention over output steps",title="Coverage counts across time")
    axes[1].legend();fig.tight_layout();fig.savefig(OUT/"attention-coverage.png",dpi=150);plt.close(fig)
    leaf=out["beam"]["leaves"];fig,ax=plt.subplots(figsize=(9,4.8))
    colors=["#b45136" if r["sequence"]=="ABB" else "#217a65" if r["sequence"]=="BBB" else "#9aa8b7" for r in leaf]
    bars=ax.bar([r["sequence"] for r in leaf],[r["probability"] for r in leaf],color=colors)
    ax.bar_label(bars,fmt="%.3f",padding=4);ax.set(ylim=(0,.38),ylabel="Joint sequence probability",
        title="Greedy ABB versus beam-2 BBB")
    ax.text(.01,.97,"AA and BA final branches: our 0.5 / 0.5 completion",
            transform=ax.transAxes,va="top",fontsize=10)
    fig.tight_layout();fig.savefig(OUT/"beam-paths.png",dpi=150);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--numerics",action="store_true");args=p.parse_args()
    numeric_experiments()
