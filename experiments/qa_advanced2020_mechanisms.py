"""Small, fully specified QA2 arithmetic. No pretrained model is downloaded."""
from pathlib import Path
import json,math
from decimal import Decimal
from datetime import date,timedelta
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/question-answering-advanced-2020"
FIG=ROOT/"assets/diagrams/question-answering-advanced-2020"
def sm(x,axis=-1):
    z=x-np.max(x,axis=axis,keepdims=True);v=np.exp(z)
    return v/v.sum(axis=axis,keepdims=True)
def js(v):
    if isinstance(v,torch.Tensor):return v.detach().cpu().numpy().tolist()
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:js(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [js(x) for x in v]
    return v
def attention():
    H=np.array([[1.,0.],[0.,1.],[1.,1.]])
    U=np.array([[1.,0.],[.2,2.]])
    S=H@U.T
    row=sm(S,1);column=sm(S,0)
    qsummary=row@U;rawmax=S.max(1);b=sm(rawmax)
    hbar=b@H
    G=np.concatenate([H,qsummary,H*qsummary,H*hbar],axis=1)
    max_after_softmax=column.max(1)
    cq=column.T@H
    enriched_query=np.concatenate([U,cq],axis=1)
    cd=row@enriched_query
    # Explicit direct-energy update: H/U stay fixed and S itself is the variable.
    energy=torch.tensor(S,dtype=torch.float64,requires_grad=True)
    values=torch.tensor([0.,1.,3.],dtype=torch.float64)
    history=[]
    for step in range(21):
        p=torch.softmax(energy.max(1).values,0);read=p@values
        loss=.5*(read-1.)**2
        grad=torch.autograd.grad(loss,energy)[0]
        history.append(js(dict(step=step,S=energy,weights=p,read=read,loss=loss,gradient=grad)))
        if step<20:
            energy=(energy-.5*grad).detach().requires_grad_(True)
    # Analytic first gradient, including the derivative through unique row maxima.
    p=b;read=p@values.numpy();de=(read-1)*p*(values.numpy()-read)
    analytic=np.zeros_like(S);analytic[np.arange(3),S.argmax(1)]=de
    return js(dict(H=H,U=U,S=S,context_to_question=row,question_to_context_per_word=column,
        query_summaries=qsummary,max_raw_scores=rawmax,q2c_weights=b,
        shared_context=hbar,bidaf_features=G,
        max_after_column_softmax=max_after_softmax,max_after_sum=max_after_softmax.sum(),
        renormalized_after_max=max_after_softmax/max_after_softmax.sum(),
        dcn_context_for_each_question=cq,dcn_enriched_query=enriched_query,dcn_context_features=cd,
        dcn_pre_fusion_input=np.concatenate([H,cd],axis=1),
        direct_energy_history=history,analytic_initial_gradient=analytic,
        gradient_max_error=np.max(np.abs(analytic-np.array(history[0]["gradient"]))),
        update_rule="S is an independent trainable 3x2 energy table; each step S <- S - 0.5*dL/dS; no H/U parameter update."))
def graph_attention():
    # A four-node chain; this is a mask/normalization example, not trained DFGN.
    X=np.array([[1.,0.],[0.,1.],[2.,1.],[1.,3.]])
    S=X@X.T/2
    mask=np.eye(4,dtype=bool)
    for i in range(3):mask[i,i+1]=mask[i+1,i]=True
    broken=mask.copy();broken[1,2]=broken[2,1]=False
    outputs={}
    for name,M in [("chain",mask),("fully_connected",np.ones((4,4),dtype=bool)),("missing_middle_edge",broken)]:
        a=sm(np.where(M,S,-np.inf),1);outputs[name]=dict(mask=M,weights=a,output=a@X,source_normalized_delivery=a.T@X)
    return js(dict(features=X,scores=S,variants=outputs))
def stopping():
    # At step 3 the controller must stop. Rewards here are fixed expected correctness.
    logits=torch.tensor([math.log(.2/.8),0.],dtype=torch.float64,requires_grad=True)
    q=torch.sigmoid(logits)
    paths=torch.stack([q[0],(1-q[0])*q[1],(1-q[0])*(1-q[1])])
    rewards=torch.tensor([.1,.7,.8],dtype=torch.float64)
    t=torch.arange(1,4,dtype=torch.float64);cost=.05
    utility=rewards-cost*t
    expectation=paths@utility
    gradient=torch.autograd.grad(expectation,logits)[0]
    score_grad=torch.stack([torch.stack([1-q[0],q[1]*0]),
                            torch.stack([-q[0],1-q[1]]),
                            torch.stack([-q[0],-q[1]])])
    reinforce=(paths[:,None]*utility[:,None]*score_grad).sum(0)
    baseline=float(expectation.detach())
    centered=(paths[:,None]*(utility-baseline)[:,None]*score_grad).sum(0)
    return js(dict(logits=logits,conditional_stop=q,path_probability=paths,
        correctness_reward=rewards,time=t,cost_per_step=cost,net_utility=utility,
        expected_steps=paths@t,expected_correctness=paths@rewards,expected_utility=expectation,
        exact_gradient=gradient,score_function_gradient=reinforce,
        baseline=baseline,baseline_gradient=centered))
def conversation():
    X=np.array([[.2,1.,-.5],[.8,.1,-.2],[.3,.4,1.2]],dtype=float)
    params=dict(w_ir=.7,w_iz=-.4,w_in=1.1,w_hr=.2,w_hz=.3,w_hn=.5)
    def forward(x):
        h=np.zeros(3);hh=[];rr=[];zz=[];nn=[]
        for xx in x:
            r=1/(1+np.exp(-(.7*xx+.2*h)));z=1/(1+np.exp(-(-.4*xx+.3*h)))
            n=np.tanh(1.1*xx+r*.5*h);h=(1-z)*n+z*h
            rr.append(r.copy());zz.append(z.copy());nn.append(n.copy());hh.append(h.copy())
        return np.array(hh),np.array(rr),np.array(zz),np.array(nn)
    h,r,z,n=forward(X)
    changed=X.copy();changed[-1,0]=9
    hc,*_=forward(changed)
    hx=np.zeros_like(X)
    for turn in range(len(X)):hx[turn]=forward(np.array([X[turn]]))[0][0]
    # HAM-like selection over three past turns at each fixed passage position.
    energy=np.array([[.2,1.1,-.3],[1.2,.2,-.4],[-.2,.3,1.4]]) # position x history
    weights=sm(energy,1)
    history_representations=np.array([[.2,.9,-.1],[.8,.3,.1],[.4,.6,.7]])
    history_read=(weights*history_representations.T).sum(1)
    return js(dict(turn_by_position_input=X,gru_parameters=params,reset=r,update=z,candidate=n,
        flowing_hidden=h,reset_each_turn_hidden=hx,
        changed_future_input=changed,changed_future_hidden=hc,
        past_max_difference=np.max(np.abs(h[:2]-hc[:2])),
        history_energy=energy,history_weights=weights,history_representations=history_representations,history_read=history_read,
        rule="One scalar GRU cell shared across the three passage positions; recurrence runs across turns independently at each position. History attention is a separate fixed-energy demonstration using hand-specified current-query representations under three different history-answer encodings, not cached Flow states."))
def arithmetic_and_prior():
    train=np.array([[.9,.1],[.8,.2]]);test=np.array([[.1,.9],[.2,.8]])
    chosen=train.argmax(1);pertype=test[np.arange(2),chosen]
    events=[("Matt Prater",43),("John Kasay",39),("John Kasay",44),("John Kasay",42)]
    counts={name:sum(v[0]==name for v in events) for name in sorted({x[0] for x in events})}
    return js(dict(drop=dict(sale_million="16.3",estimate_million="12",
        difference_million=str(Decimal("16.3")-Decimal("12")),difference_dollars=4300000,
        captured_date="1992-03-02",next_day=str(date(1992,3,2)+timedelta(days=1)),
        events=events,counts=counts,max_count_answer=max(counts,key=counts.get),
        remaining_from_60000_after_75_percent_reduction=60000*(1-.75)),
        prior_shift=dict(question_types=["sport","side"],answer_pairs=[["tennis","skiing"],["left","right"]],
          training_conditionals=train,test_conditionals=test,chosen_from_train=chosen,
          type_frequency=[.5,.5],training_accuracy=float(train[np.arange(2),chosen].mean()),
          shifted_test_accuracy=float(pertype.mean()),test_optimal_accuracy=float(test.max(1).mean()),
          rule="Hand-specified conditional distributions, equal question-type frequency. Not measured VQA-CP scores.")))
def heat(ax,a,title,labelsx=None,labelsy=None,vmin=0,vmax=1,cmap="Blues",fmt=".3f"):
    im=ax.imshow(a,aspect="auto",vmin=vmin,vmax=vmax,cmap=cmap)
    ax.set_title(title)
    if labelsx is not None:ax.set_xticks(range(len(labelsx)),labelsx)
    if labelsy is not None:ax.set_yticks(range(len(labelsy)),labelsy)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if cmap=="RdBu_r":white=abs(2*float(im.norm(a[i,j]))-1)>.6
            else:white=(a[i,j]-vmin)/(vmax-vmin)>.6
            ax.text(j,i,format(a[i,j],fmt),ha="center",va="center",color="white" if white else "#111827",fontsize=10)
    return im
def make_figures(r):
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    a=r["attention"]
    fig,axs=plt.subplots(1,3,figsize=(11.8,4.3),constrained_layout=True)
    S=np.array(a["S"]);im=heat(axs[0],S,"Raw similarity S",["Q1","Q2"],["C1","C2","C3"],vmax=2.2)
    fig.colorbar(im,ax=axs[0],label="Energy")
    im=heat(axs[1],np.array(a["context_to_question"]),"Each context reads the question",["Q1","Q2"],["C1","C2","C3"])
    im=heat(axs[2],np.array(a["question_to_context_per_word"]),"Each question word reads context",["Q1","Q2"],["C1","C2","C3"])
    fig.colorbar(im,ax=list(axs[1:]),label="Attention probability");fig.savefig(FIG/"04-attention-directions.png",dpi=140);plt.close(fig)
    hist=a["direct_energy_history"]
    fig,axs=plt.subplots(1,3,figsize=(11.8,4.1),constrained_layout=True)
    b=np.arange(3)
    axs[0].bar(b-.18,a["q2c_weights"],.36,label="max raw, then softmax")
    axs[0].bar(b+.18,a["renormalized_after_max"],.36,label="softmax, max, renormalize")
    axs[0].set(xticks=b,xticklabels=["C1","C2","C3"],ylabel="Probability",ylim=(0,.65),title="Operation order changes weights");axs[0].legend(fontsize=8)
    g=np.array(a["analytic_initial_gradient"]);lim=float(np.abs(g).max())
    im=heat(axs[1],g,"First gradient dL/dS",["Q1","Q2"],["C1","C2","C3"],vmin=-lim,vmax=lim,cmap="RdBu_r")
    fig.colorbar(im,ax=axs[1],label="Gradient")
    axs[2].plot([x["step"] for x in hist],[x["loss"] for x in hist],color="#1d4ed8")
    axs[2].set(xlabel="Direct energy SGD updates",ylabel="Half squared error",title="Target readout = 1.0")
    fig.savefig(FIG/"05-max-and-gradient.png",dpi=140);plt.close(fig)
    graph=r["graph"]
    fig,axs=plt.subplots(1,3,figsize=(11.8,4.1),constrained_layout=True)
    for ax,(key,d) in zip(axs,graph["variants"].items()):
        im=heat(ax,np.array(d["weights"]),key.replace("_"," "),["1","2","3","4"],["1","2","3","4"])
        ax.set(xlabel="Value node",ylabel="Reading node")
    fig.colorbar(im,ax=list(axs),label="Normalized attention");fig.savefig(FIG/"06-graph-mask.png",dpi=140);plt.close(fig)
    s=r["stopping"]
    fig,axs=plt.subplots(1,2,figsize=(11.8,3.9),constrained_layout=True)
    axs[0].bar([1,2,3],s["path_probability"],color="#2563eb")
    for t,p in zip([1,2,3],s["path_probability"]):axs[0].text(t,p+.015,f"{p:.2f}",ha="center")
    axs[0].set(xticks=[1,2,3],ylim=(0,.55),xlabel="Stop at read",ylabel="Probability",title=f'Expected reads = {s["expected_steps"]:.2f}')
    axs[1].bar(np.arange(3)-.18,s["correctness_reward"],.36,label="Expected correctness")
    axs[1].bar(np.arange(3)+.18,s["net_utility"],.36,label="After 0.05 cost per read")
    axs[1].set(xticks=range(3),xticklabels=["stop 1","stop 2","stop 3"],ylim=(0,1),title=f'Expected net utility = {s["expected_utility"]:.3f}');axs[1].legend()
    fig.savefig(FIG/"07-stop-or-read.png",dpi=140);plt.close(fig)
    c=r["conversation"]
    fig,axs=plt.subplots(1,3,figsize=(11.8,4.1),constrained_layout=True)
    inputs=np.array(c["turn_by_position_input"]);hh=np.array(c["flowing_hidden"]);rr=np.array(c["reset_each_turn_hidden"])
    im=heat(axs[0],inputs,"Fixed per-turn inputs",["pos1","pos2","pos3"],["turn1","turn2","turn3"],vmin=-.5,vmax=1.2,cmap="RdBu_r")
    fig.colorbar(im,ax=axs[0],label="Input")
    im=heat(axs[1],hh,"GRU state carries across turns",["pos1","pos2","pos3"],["turn1","turn2","turn3"],vmin=-1,vmax=1,cmap="RdBu_r")
    im=heat(axs[2],rr,"State reset before every turn",["pos1","pos2","pos3"],["turn1","turn2","turn3"],vmin=-1,vmax=1,cmap="RdBu_r")
    fig.colorbar(im,ax=list(axs[1:]),label="Hidden state");fig.savefig(FIG/"08-flow-memory.png",dpi=140);plt.close(fig)
    p=r["arithmetic_prior"]["prior_shift"]
    fig,axs=plt.subplots(1,3,figsize=(11.8,4.1),constrained_layout=True)
    for ax,key,title in zip(axs[:2],["training_conditionals","test_conditionals"],["Training conditional priors","Shifted test conditional priors"]):
        im=heat(ax,np.array(p[key]),title,["first answer","second answer"],["sport","side"],fmt=".2f")
    fig.colorbar(im,ax=list(axs[:2]),label="Conditional probability")
    vals=[p["training_accuracy"],p["shifted_test_accuracy"],p["test_optimal_accuracy"]]
    axs[2].bar([0,1,2],vals,color=["#64748b","#dc2626","#1d4ed8"])
    for k,v in enumerate(vals):axs[2].text(k,v+.02,f"{v:.0%}",ha="center")
    axs[2].set(xticks=[0,1,2],xticklabels=["Train rule\non train","Train rule\non test","Test prior\noracle"],ylim=(0,1.03),ylabel="Accuracy",title="Two-type prior example")
    fig.savefig(FIG/"09-prior-shift.png",dpi=140);plt.close(fig)
def run():
    torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
    r=dict(attention=attention(),graph=graph_attention(),stopping=stopping(),
           conversation=conversation(),arithmetic_prior=arithmetic_and_prior())
    (OUT/"mechanisms.json").write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
    make_figures(r)
    print(json.dumps(dict(attention_first=r["attention"]["direct_energy_history"][0],
          attention_last=r["attention"]["direct_energy_history"][-1],
          stopping=r["stopping"],flow=r["conversation"]["flowing_hidden"],
          arithmetic=r["arithmetic_prior"]),ensure_ascii=False))
    return r
if __name__=="__main__":run()
