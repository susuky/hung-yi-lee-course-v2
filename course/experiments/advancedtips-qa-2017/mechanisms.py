"""2017 QA mechanisms: deterministic, inspectable teaching examples."""
from pathlib import Path
import json, importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"experiments/advancedtips-qa-2017/results"
FIG=ROOT/"assets/figures/advancedtips-qa-2017"
OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
def softmax(x,axis=-1):
    x=np.asarray(x,dtype=float); z=np.exp(x-x.max(axis=axis,keepdims=True))
    return z/z.sum(axis=axis,keepdims=True)
def sigmoid(x): return 1/(1+np.exp(-np.asarray(x,dtype=float)))
def load_scorer():
    p=ROOT/"sources/code/advancedtips2017-qa/evaluate-v1.1.py"
    s=importlib.util.spec_from_file_location("squad_v11",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def examples():
    H=np.array([[1.,0.],[0.,1.],[.5,.5]])
    U=np.array([[2.,0.],[0.,2.]])
    S=H@U.T
    R=softmax(S,1);C=softmax(S,0)
    c2q=R@U;b=softmax(S.max(1));q2c=b@H
    G=np.concatenate([H,c2q,H*c2q,H*q2c],axis=1)
    query_reads_doc=C.T@H
    dcn_direct=R@U;dcn_roundtrip=R@query_reads_doc
    beta_mean=R.mean(0);aoa_pos=C@beta_mean
    aoa_words={"Mina":float(aoa_pos[0]+aoa_pos[2]),"kitchen":float(aoa_pos[1])}
    ps=np.array([.03,.04,.05,.08,.35,.45])
    pe=np.array([.02,.03,.05,.10,.55,.25])
    joint=ps[:,None]*pe[None,:];valid=np.triu(np.ones((6,6),dtype=bool))
    best=np.unravel_index(np.where(valid,joint,-1).argmax(),joint.shape)
    scorer=load_scorer()
    gold="blue kitchen"
    candidates=["blue kitchen","the Blue Kitchen!","kitchen","the blue kitchen yesterday","red kitchen","kitchen kitchen"]
    scores=[{"prediction":p,"normalized":scorer.normalize_answer(p),"em":int(scorer.exact_match_score(p,gold)),"f1":scorer.f1_score(p,gold)} for p in candidates]
    state=torch.tensor([[1.,0.],[0.,2.],[1.,1.]],dtype=torch.float64)
    logits=torch.tensor([0.,.5,-.5],dtype=torch.float64,requires_grad=True)
    start=torch.softmax(logits,0);weighted=start@state
    objective=weighted[0]+2*weighted[1];objective.backward()
    hard=int(logits.argmax())
    r=np.array([.2,.8]);candidate=np.array([.9,-.2]);g=np.array([.75,.25])
    sfu=g*candidate+(1-g)*r
    keys=np.array([[1.,0.],[0.,1.]])
    memory=np.array([[0.,1.],[0.,1.]])
    sentence=np.array([1.,0.5])
    gates=sigmoid(memory@sentence+keys@sentence)
    proposal=np.maximum(0,memory+keys+sentence)
    added=memory+gates[:,None]*proposal
    normalized=added/np.linalg.norm(added,axis=1,keepdims=True)
    read=softmax(normalized@np.array([0.,1.]))
    z=np.array([.8,.1,.6,.2]);hc=np.array([[1.,0.],[0.,1.],[0.,2.],[2.,0.]])
    hs=[];h=np.zeros(2)
    for zz,cc in zip(z,hc):
        h=zz*cc+(1-zz)*h;hs.append(h.copy())
    retention=np.array([z[i]*np.prod(1-z[i+1:]) for i in range(len(z))])
    closed=(retention[:,None]*hc).sum(0)
    reset=np.array([1.,.2,.8,1.]);h_reset=np.zeros(2)
    for zz,rr,cc in zip(z,reset,hc):h_reset=zz*rr*cc+(1-zz)*h_reset
    stop=np.array([.1,.4,.8,1.]);survival=1.;mass=[]
    for p in stop:mass.append(survival*p);survival*=1-p
    mass=np.array(mass);expected=float(mass@np.arange(1,5))
    # Exact expected reward for three candidate answers; no sampling noise.
    pl=torch.tensor([0.,.5,-.5],dtype=torch.float64,requires_grad=True)
    rewards=torch.tensor([1.,2/3,0.],dtype=torch.float64)
    probs=torch.softmax(pl,0);J=(probs*rewards).sum();(-J).backward()
    # One sampled answer (index 0), greedy answer is index 1.
    logits_sample=torch.tensor([0.,.5,-.5],dtype=torch.float64,requires_grad=True)
    q=torch.softmax(logits_sample,0);adv=float(rewards[0]-rewards[1])
    policy_loss=-adv*torch.log(q[0]);policy_loss.backward()
    # Symmetric attention score does not imply symmetric row normalization.
    symmetric=np.array([[2.,1.],[1.,0.]])
    sym_attention=softmax(symmetric,1)
    return dict(H=H,U=U,S=S,row=R,column=C,c2q=c2q,q2c_weights=b,q2c=q2c,bidaf_G=G,
      dcn_query_reads_doc=query_reads_doc,dcn_direct=dcn_direct,dcn_roundtrip=dcn_roundtrip,
      aoa_query_weights=beta_mean,aoa_positions=aoa_pos,aoa_words=aoa_words,
      span_start=ps,span_end=pe,span_joint=joint,span_valid=valid,span_best=list(map(int,best)),
      span_best_probability=float(joint[best]),span_independent_argmax=[int(ps.argmax()),int(pe.argmax())],
      score_examples=scores,soft_pointer_prob=start.detach().numpy(),soft_pointer=weighted.detach().numpy(),
      soft_pointer_objective=float(objective.detach()),soft_pointer_gradient=logits.grad.numpy(),
      hard_pointer_index=hard,hard_pointer=state[hard].numpy(),sfu_previous=r,sfu_candidate=candidate,sfu_gate=g,sfu_result=sfu,
      entnet_keys=keys,entnet_before=memory,entnet_input=sentence,entnet_gate=gates,entnet_candidate=proposal,
      entnet_after=normalized,entnet_read_weights=read,qrn_z=z,qrn_candidates=hc,qrn_states=np.array(hs),
      qrn_retention=retention,qrn_closed=closed,qrn_reset=reset,qrn_reset_final=h_reset,
      stop_probabilities=stop,stop_time_probabilities=mass,expected_stop_time=expected,
      reward_probabilities=probs.detach().numpy(),reward_values=rewards.numpy(),
      expected_reward=float(J.detach()),negative_expected_reward_grad=pl.grad.numpy(),
      sampled_advantage=adv,sampled_policy_loss=float(policy_loss.detach()),sampled_policy_gradient=logits_sample.grad.numpy(),
      fusion_symmetric_scores=symmetric,fusion_row_attention=sym_attention)
def serial(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,(np.integer,np.floating)):return obj.item()
    if isinstance(obj,dict):return {k:serial(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [serial(v) for v in obj]
    return obj
def heat(ax,a,title,xlabels=None,ylabels=None,cmap="Blues",vmin=None,vmax=None):
    a=np.asarray(a);im=ax.imshow(a,cmap=cmap,aspect="auto",vmin=vmin,vmax=vmax)
    ax.set_title(title,fontsize=11)
    if xlabels is not None:ax.set_xticks(range(len(xlabels)),xlabels,rotation=20)
    if ylabels is not None:ax.set_yticks(range(len(ylabels)),ylabels)
    span=a.max()-a.min()
    for y in range(a.shape[0]):
      for x in range(a.shape[1]):
        ax.text(x,y,f"{a[y,x]:.3f}",ha="center",va="center",fontsize=10,color="white" if span>0 and a[y,x]>a.min()+.65*span else "#111827")
    return im
def save(fig,name):
    fig.savefig(FIG/f"{name}.png",dpi=160,bbox_inches="tight",facecolor="white");plt.close(fig)
def plots(x):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    fig,ax=plt.subplots(1,3,figsize=(12,3.6),layout="constrained")
    for a,k,title in zip(ax,["S","row","column"],["Shared scores S","R: each row sums to 1","C: each column sums to 1"]):
        heat(a,x[k],title,["who","where"],["Mina (0)","kitchen (1)","Mina (2)"])
    save(fig,"attention-axes")
    fig,ax=plt.subplots(1,2,figsize=(12,3.8),gridspec_kw={"width_ratios":[1,3]},layout="constrained")
    heat(ax[0],x["c2q"],"C2Q vectors",["dim 0","dim 1"],["doc 0","doc 1","doc 2"])
    heat(ax[1],x["bidaf_G"],"G = [H | C2Q | H*C2Q | H*Q2C]",[str(i) for i in range(8)],["doc 0","doc 1","doc 2"])
    save(fig,"bidaf-fusion")
    fig,ax=plt.subplots(1,3,figsize=(12,3.5),layout="constrained")
    heat(ax[0],x["dcn_query_reads_doc"],"Query reads document: C.T @ H",["d0","d1"],["who","where"])
    heat(ax[1],x["dcn_direct"],"Direct path: R @ U",["d0","d1"],["doc 0","doc 1","doc 2"])
    heat(ax[2],x["dcn_roundtrip"],"Round trip: R @ (C.T @ H)",["d0","d1"],["doc 0","doc 1","doc 2"])
    save(fig,"dcn-round-trip")
    fig,ax=plt.subplots(figsize=(7,5),layout="constrained")
    a=np.where(x["span_valid"],x["span_joint"],np.nan)
    im=ax.imshow(a,cmap="Blues",vmin=0,vmax=.20)
    words=["Mina","moved","to","the","blue","kitchen"]
    ax.set_xticks(range(6),[f"{i}: {w}" for i,w in enumerate(words)],rotation=25)
    ax.set_yticks(range(6),[f"{i}: {w}" for i,w in enumerate(words)])
    ax.set_xlabel("End (inclusive)");ax.set_ylabel("Start")
    ax.set_title("Valid joint spans: start <= end; best is (4, 4)")
    for i in range(6):
      for j in range(6):
        if i<=j:ax.text(j,i,f"{a[i,j]:.4f}",ha="center",va="center",fontsize=9,color="white" if a[i,j]>.13 else "#111827")
    fig.colorbar(im,ax=ax,label="p(start) x p(end)")
    save(fig,"span-search")
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    ax[0].bar(["Mina @ 0","kitchen @ 1","Mina @ 2"],x["aoa_positions"],color=["#087f8c","#d97706","#087f8c"])
    ax[0].set_title("Attention over positions");ax[0].set_ylim(0,1)
    ax[1].bar(list(x["aoa_words"]),list(x["aoa_words"].values()),color=["#087f8c","#d97706"])
    ax[1].set_title("Sum positions with the same answer word");ax[1].set_ylim(0,1)
    for a in ax:
      a.set_ylabel("Probability")
      for p in a.patches:a.text(p.get_x()+p.get_width()/2,p.get_height()+.025,f"{p.get_height():.4f}",ha="center")
    save(fig,"aoa-word-sum")
    fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    ax[0].bar(range(3),x["soft_pointer_prob"],color="#087f8c");ax[0].set_title("Soft start distribution")
    ax[1].bar(range(3),x["soft_pointer_gradient"],color="#d97706");ax[1].axhline(0,color="#111827",linewidth=.7)
    ax[1].set_title("Gradient through weighted start vector")
    for a in ax:a.set_xticks(range(3),["position 0","position 1","position 2"])
    ax[1].set_ylabel("d objective / d start logit")
    save(fig,"soft-pointer")
    fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    ax[0].bar(["slot 0","slot 1"],x["entnet_gate"],color="#087f8c");ax[0].set_ylim(0,1);ax[0].set_title("Independent write gates")
    for i,g in enumerate(x["entnet_gate"]):ax[0].text(i,g+.02,f"{g:.4f}",ha="center")
    heat(ax[1],x["entnet_before"],"Memory before",["d0","d1"],["slot 0","slot 1"])
    heat(ax[2],x["entnet_after"],"After update + L2 normalization",["d0","d1"],["slot 0","slot 1"])
    save(fig,"entnet-update")
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    ax[0].plot(range(1,5),x["qrn_states"][:,0],"o-",label="hidden dim 0")
    ax[0].plot(range(1,5),x["qrn_states"][:,1],"s-",label="hidden dim 1")
    ax[0].set_xticks(range(1,5));ax[0].set_xlabel("Sentence step");ax[0].set_title("QRN sequential recurrence");ax[0].legend()
    ax[1].bar(range(1,5),x["qrn_retention"],color="#d97706");ax[1].set_xticks(range(1,5))
    ax[1].set_xlabel("Candidate from sentence");ax[1].set_title("Weight remaining at final step");ax[1].set_ylim(0,.56)
    for i,v in enumerate(x["qrn_retention"]):ax[1].text(i+1,v+.01,f"{v:.4f}",ha="center")
    save(fig,"qrn-retention")
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    ax[0].bar(range(1,5),x["stop_probabilities"],color="#087f8c");ax[0].set_title("Stop probability given survival")
    ax[1].bar(range(1,5),x["stop_time_probabilities"],color="#d97706");ax[1].set_title(f"Actual stop-time distribution; E[T]={x['expected_stop_time']:.3f}")
    for a in ax:
      a.set_ylim(0,1.15);a.set_xticks(range(1,5));a.set_xlabel("Decision step")
      for p in a.patches:a.text(p.get_x()+p.get_width()/2,p.get_height()+.025,f"{p.get_height():.3f}",ha="center")
    save(fig,"reasonet-stopping")
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    p=x["reward_probabilities"];rr=x["reward_values"]
    ax[0].bar(np.arange(3)-.18,p,.36,label="Model probability",color="#087f8c")
    ax[0].bar(np.arange(3)+.18,rr,.36,label="F1 reward",color="#d97706")
    ax[0].set_xticks(range(3),["exact","partial","wrong"]);ax[0].set_title(f"Expected reward = {x['expected_reward']:.4f}");ax[0].legend()
    ax[1].bar(np.arange(3)-.18,x["negative_expected_reward_grad"],.36,label="Exact expected-loss gradient",color="#087f8c")
    ax[1].bar(np.arange(3)+.18,x["sampled_policy_gradient"],.36,label="One sampled-answer gradient",color="#d97706")
    ax[1].set_xticks(range(3),["exact","partial","wrong"]);ax[1].axhline(0,color="#111827",linewidth=.7);ax[1].legend(fontsize=8)
    ax[1].set_title("Negative gradient means increasing that logit")
    save(fig,"f1-policy-gradient")
def run():
    x=examples();plots(x);(OUT/"examples.json").write_text(json.dumps(serial(x),ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({"figures":10,"span_best":x["span_best"],"f1":x["score_examples"],"qrn_final":x["qrn_closed"].tolist(),"stop_expected":x["expected_stop_time"]},ensure_ascii=False))
    return x
if __name__=="__main__":run()
