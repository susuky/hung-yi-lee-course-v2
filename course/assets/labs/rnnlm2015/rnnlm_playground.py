"""Reusable numerical views for the RNNLM 2015 lesson."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rnnlm_examples import softmax,logsumexp,sig
ROOT=Path(__file__).resolve().parent
COLORS=["#2463a0","#db6a36","#41855c","#8852a2"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","figure.facecolor":"white","savefig.facecolor":"white"})
def finish(fig,path=None):
    if path:fig.savefig(path,dpi=150,bbox_inches="tight")
    return fig
def plot_scores(rows,path=None):
    fig,ax=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    names=[r["word"] for r in rows]
    for a,key,title in zip(ax,["blank_probability","conditional_product"],["Blank only","Blank × following word"]):
        y=[r[key] for r in rows];a.bar(names,y,color=COLORS[:len(y)]);a.set_title(title);a.set_ylabel("Probability")
        for i,v in enumerate(y):a.annotate(f"{v:.6g}",(i,v),xytext=(0,5),textcoords="offset points",ha="center")
        a.set_ylim(0,max(y)*1.25 if max(y)>0 else 1)
    return finish(fig,path)
def head_values(h,W,b,q,noise,k,C,cb,class_ids,target=0):
    h=np.asarray(h,float);W=np.asarray(W,float);b=np.asarray(b,float);q=np.asarray(q,float);C=np.asarray(C,float);cb=np.asarray(cb,float);ids=np.asarray(class_ids)
    s=W@h+b;p=softmax(s);fullg=p.copy();fullg[target]-=1
    post=sig(s-np.log(k*q));ng=np.zeros(len(s));ng[target]+=post[target]-1
    for v in noise:ng[v]+=post[v]
    pc=softmax(C@h+cb);within=np.zeros(len(s))
    for c in range(len(C)):within[ids==c]=softmax(s[ids==c])
    tc=ids[target];dc=pc.copy();dc[tc]-=1;dw=np.zeros(len(s));dw[ids==tc]=within[ids==tc];dw[target]-=1
    return dict(h=h,W=W,b=b,C=C,cb=cb,class_ids=ids,target=target,scores=s,probabilities=p,full_gradient=fullg,nce_gradient=ng,class_gradient=dw,class_head_gradient=dc,class_probabilities=pc,within=within,factorized=pc[ids]*within,posteriors=post)
def plot_gradients(matrix,labels,words,path=None):
    z=np.asarray(matrix,float);fig,ax=plt.subplots(figsize=(8,4.1),layout="constrained");m=max(float(np.abs(z).max()),1e-12)
    im=ax.imshow(z,cmap="RdBu_r",vmin=-m,vmax=m,aspect="auto");ax.set_xticks(range(len(words)),words);ax.set_yticks(range(len(labels)),labels);ax.set_xlabel("Output row");ax.set_title("Gradient with respect to each word score")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):ax.text(j,i,f"{z[i,j]:+.3f}",ha="center",va="center",color="white" if abs(z[i,j])>.6*m else "#202020")
    fig.colorbar(im,ax=ax,label="d loss / d score",shrink=.85)
    return finish(fig,path)
def class_update(v,eta):
    h=v["h"];dw=v["class_gradient"];dc=v["class_head_gradient"]
    W=v["W"]-eta*dw[:,None]*h;b=v["b"]-eta*dw
    C=v["C"]-eta*dc[:,None]*h;cb=v["cb"]-eta*dc;ids=v["class_ids"];pc=softmax(C@h+cb);within=np.zeros(len(b));s=W@h+b
    for c in range(len(C)):within[ids==c]=softmax(s[ids==c])
    return dict(probabilities=pc[ids]*within,within=within,class_probabilities=pc,W=W,b=b,C=C,cb=cb)
def plot_classes(before,after_a,after_d,words,eta,path=None):
    fig,ax=plt.subplots(figsize=(8,4.2),layout="constrained");x=np.arange(len(words));width=.24
    for i,(vals,label) in enumerate([(before,"Before"),(after_a,"Target A update"),(after_d,"Target D update")]):ax.bar(x+(i-1)*width,vals,width,color=COLORS[i],label=label)
    ax.set_xticks(x,words);ax.set_ylim(0,max(np.max(before),np.max(after_a),np.max(after_d))*1.35)
    ax.set_ylabel("Full word probability");ax.set_title(f"Class head + conditional word head; fixed h, eta={eta:g}");ax.legend(loc="upper right",framealpha=1)
    return finish(fig,path)
def tree_values(right,target):
    right=np.asarray(right,float);depth=int(np.log2(len(right)+1));rows=[]
    for leaf in range(2**depth):
        bits=[(leaf>>i)&1 for i in reversed(range(depth))];node=0;prob=1.;nodes=[]
        for bit in bits:nodes.append(node);prob*=right[node] if bit else 1-right[node];node=2*node+1+bit
        rows.append(dict(leaf=leaf,bits=bits,nodes=nodes,probability=prob))
    grad=np.zeros(len(right));r=rows[target]
    for node,bit in zip(r["nodes"],r["bits"]):grad[node]=right[node]-bit
    return dict(right_probabilities=right,leaves=rows,target_leaf=target,target_path=r,node_logit_gradient=grad,loss=-np.log(r["probability"]))
def plot_tree(d,path=None):
    right=np.asarray(d["right_probabilities"]);n=len(right);depth=int(np.log2(n+1));pos={}
    for level in range(depth+1):
        for j in range(2**level):pos[2**level-1+j]=((j+.5)/2**level,depth-level)
    chosen=set(zip(d["target_path"]["nodes"],d["target_path"]["bits"]));fig,ax=plt.subplots(figsize=(10,5.2),layout="constrained")
    for node,p in enumerate(right):
        x,y=pos[node]
        for bit in [0,1]:
            child=2*node+1+bit;xx,yy=pos[child];active=(node,bit) in chosen;color="#c54836" if active else "#b7bec8"
            ax.plot([x,xx],[y,yy],color=color,lw=3 if active else 1.5)
            ax.text(.5*(x+xx),.5*(y+yy),f"{p if bit else 1-p:.3g}",ha="center",va="center",fontsize=9,bbox=dict(facecolor="white",edgecolor="none",pad=1))
        ax.scatter([x],[y],s=350,color="#eff3f8",edgecolor="#34445b",zorder=3);ax.text(x,y,str(node),ha="center",va="center",zorder=4,fontsize=10)
    for row in d["leaves"]:
        leaf=row["leaf"];x,y=pos[n+leaf];chosenleaf=leaf==d["target_leaf"];ax.text(x,y,f"Leaf {leaf}\n{row['probability']:.4g}",ha="center",va="center",fontsize=10,color="#b33729" if chosenleaf else "#263347",bbox=dict(boxstyle="round,pad=.3",facecolor="#fff1ed" if chosenleaf else "#eff3f8",edgecolor="#c54836" if chosenleaf else "#b7bec8"))
    ax.set_title(f"Known target leaf {d['target_leaf']}: multiply its branch probabilities")
    ax.set_xlim(-.015,1.015);ax.set_ylim(-.4,depth+.3);ax.axis("off")
    return finish(fig,path)
def variance_values(logits,gamma):
    z=np.asarray(logits,float);lz=np.array([logsumexp(row) for row in z]);m=lz.mean();center=lz-m;p=np.array([softmax(row) for row in z]);g=gamma/len(z)*center
    return dict(logits=z,logZ=lz,mean_logZ=m,population_variance=float(np.mean(center**2)),penalty=float(gamma/2*np.mean(center**2)),probabilities=p,logZ_gradient=g,logit_gradient=g[:,None]*p,gamma=gamma)
def plot_normalization(d,path=None):
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    rows=d["ranking"];x=np.arange(len(rows));width=.32
    ax[0].bar(x-width/2,[r["raw_product"] for r in rows],width,label="Raw numerator product",color=COLORS[0])
    ax[0].bar(x+width/2,[r["normalized_product"] for r in rows],width,label="Normalized product",color=COLORS[1])
    ax[0].set_xticks(x,[r["candidate"] for r in rows]);ax[0].set_ylabel("Score / probability");ax[0].set_title("Different histories, different Z");ax[0].legend(loc="upper right",fontsize=9,framealpha=1)
    v=d["variance"];values=np.asarray(v["logZ"]);ax[1].bar(np.arange(len(values)),values,color=COLORS[2])
    ax[1].axhline(v["mean_logZ"],color="#263347",ls="--",label=f"Batch mean = {v['mean_logZ']:.4f}")
    ax[1].set_xticks(np.arange(len(values)),[f"History {i+1}" for i in range(len(values))]);ax[1].set_ylabel("log Z");ax[1].set_title(f"gamma={d['gamma']:g}; penalty={v['penalty']:.6f}");ax[1].legend(loc="best",fontsize=9,framealpha=1)
    lo=min(0,float(values.min()));hi=max(0,float(values.max()));pad=max(.2,.25*(hi-lo));ax[1].set_ylim(lo-pad,hi+pad)
    return finish(fig,path)
def contraction_values(W,WI,b,inputs,h0,h1,gamma=1.):
    W=np.asarray(W,float);WI=np.asarray(WI,float);b=np.asarray(b,float);h=np.array(h0,float);o=np.array(h1,float);rho=gamma*np.abs(W).sum(1).max();initial=np.max(np.abs(h-o));P=np.eye(len(h));trace=[]
    for t,x in enumerate(inputs,1):
        h=np.tanh(W@h+WI*x+b);o=np.tanh(W@o+WI*x+b);J=np.diag(1-h*h)@W;P=J@P
        trace.append(dict(step=t,input=x,h=h.copy(),other_h=o.copy(),distance_inf=float(np.max(np.abs(h-o))),bound=initial*rho**t,jacobian_product_inf=np.abs(P).sum(1).max(),jacobian_bound=rho**t))
    return dict(W=W,WI=WI,b=b,inputs=inputs,initial_h=h0,other_initial_h=h1,gamma=gamma,rho=rho,initial_distance=initial,trace=trace)
def plot_contraction(d,path=None):
    trace=d["trace"];t=[r["step"] for r in trace];h=np.array([r["h"] for r in trace]);o=np.array([r["other_h"] for r in trace])
    fig,ax=plt.subplots(1,2,figsize=(10,4.8),layout="constrained")
    for j in range(h.shape[1]):ax[0].plot(t,h[:,j],"-o",color=COLORS[j%len(COLORS)],label=f"State A, coordinate {j}");ax[0].plot(t,o[:,j],"--",color=COLORS[j%len(COLORS)],label=f"State B, coordinate {j}")
    ax[0].set_xlabel("Step");ax[0].set_ylabel("Hidden state");ax[0].legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2,fontsize=8.5,framealpha=1);ax[0].set_title("Same inputs, different initial states")
    ax[1].semilogy(t,[r["distance_inf"] for r in trace],"-o",color=COLORS[0],label="Actual infinity-norm distance")
    ax[1].semilogy(t,[r["bound"] for r in trace],"--",color=COLORS[1],label=f"Initial distance × rho^t; rho={d['rho']:.3g}")
    ax[1].set_xlabel("Step");ax[1].set_ylabel("Distance (log scale)");ax[1].set_title("State difference and its bound");ax[1].legend(fontsize=8.8,framealpha=1)
    return finish(fig,path)
def primal_values(W,g,lam,eta,bound):
    W=np.asarray(W,float);g=np.asarray(g,float);lam=np.asarray(lam,float);A=W-eta*g;threshold=eta*lam[:,None];new=np.sign(A)*np.maximum(np.abs(A)-threshold,0);oldnorm=np.abs(W).sum(1);newnorm=np.abs(new).sum(1);ln=np.maximum(0,lam+eta*(oldnorm-bound))
    return dict(W=W,objective_gradient=g,lambda_before=lam,eta=eta,constraint_bound=bound,gradient_step=A,thresholds=threshold,updated_W=new,row_l1_before=oldnorm,row_l1_after=newnorm,lambda_after=ln)
def plot_primal(d,path=None):
    fig,ax=plt.subplots(1,3,figsize=(10,3.9),layout="constrained")
    for a,key,title in zip(ax,["W","gradient_step","updated_W"],["Old W","Gradient step A","Soft-threshold W"]):
        v=np.asarray(d[key]);a.imshow(v,cmap="RdBu_r",vmin=-max(1,np.abs(v).max()),vmax=max(1,np.abs(v).max()))
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):a.text(j,i,f"{v[i,j]:+.3f}",ha="center",va="center",fontsize=15)
        a.set_xticks(range(v.shape[1]));a.set_yticks(range(v.shape[0]));a.set_title(title)
    fig.suptitle(f"eta={d['eta']:g}; row-L1 after={np.array(d['row_l1_after']).round(4)}\nlambda: {np.array(d['lambda_before']).round(4)} → {np.array(d['lambda_after']).round(4)}",fontsize=12)
    return finish(fig,path)
def plot_retained(folder=ROOT/"retained-nce",seed=11,context=0,path=None):
    modes=["mle","nce","uncorrected"];labels=["Full softmax ML","Noise-corrected NCE","Uncorrected classifier"]
    fig,ax=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for s in [11,29,47]:
        with np.load(folder/f"nce-s{s}.npz") as f:
            for i,mode in enumerate(modes):ax[0].plot(np.arange(len(f[mode+"_metrics"])),f[mode+"_metrics"][:,1],color=COLORS[i],alpha=1 if s==seed else .28,lw=1.8 if s==seed else .8,label=labels[i] if s==seed else None)
    ax[0].set_xlabel("Adam update");ax[0].set_ylabel("Exact normalized perplexity");ax[0].set_title(f"All 3 saved seeds; seed {seed} emphasized");ax[0].legend(fontsize=8.5,framealpha=1)
    with np.load(folder/f"nce-s{seed}.npz") as f:
        x=np.arange(f["P"].shape[1]);ax[1].plot(x,f["P"][context],"ko-",label="True distribution",lw=1.3)
        for i,mode in enumerate(modes):ax[1].plot(x,softmax(f[mode+"_states"][-1,context]),".--",color=COLORS[i],label=labels[i],lw=1.3)
    ax[1].set_xlabel("Word ID");ax[1].set_ylabel("Normalized probability");ax[1].set_title(f"Final distribution; seed {seed}, context {context}");ax[1].legend(fontsize=8.5,framealpha=1)
    return finish(fig,path)
def plot_frozen(case,path=None):
    keys=["blank_log_score","suffix_without_eos_log_score","eos_log_score","continuation_without_eos_log_score"];labels=["Blank","Suffix","EOS","Blank + suffix"]
    vals=np.array([[r[k] for k in keys] for r in case["rows"]]);fig,ax=plt.subplots(figsize=(9,4.2),layout="constrained");x=np.arange(len(keys));n=len(vals);width=.7/n
    for i,row in enumerate(case["rows"]):
        bars=ax.bar(x+(i-(n-1)/2)*width,vals[i],width,color=COLORS[i%len(COLORS)],label=row["option"])
        for bar,value in zip(bars,vals[i]):ax.text(bar.get_x()+bar.get_width()/2,value-.02*(vals.max()-vals.min()+1),f"{value:.3f}",ha="center",va="top",fontsize=9)
    ax.axhline(0,color="#6b7280",lw=.8);ax.set_xticks(x,labels);ax.set_ylabel("Log probability (higher is better)");ax.set_title(case["question"]+"\nShared prefix omitted; suffix excludes EOS");ax.legend(loc="lower left",framealpha=1);ax.margins(y=.2)
    return finish(fig,path)
def main():
    d=json.loads((ROOT/"results.json").read_text(encoding="utf-8"))["groups"];f=json.loads((ROOT/"frozen-inference.json").read_text(encoding="utf-8"));out=ROOT/"figures";out.mkdir(exist_ok=True)
    figs=[
      plot_scores(d["hw3_scores"]["rows"],out/"01-sentence-scores.png"),
      plot_gradients([d["full_softmax"]["score_gradient"],d["nce"]["normal"]["score_gradient"],d["class_head"]["cases"][0]["word_score_gradient"],d["class_head"]["cases"][1]["word_score_gradient"]],["Full softmax, target A","NCE, A vs C/E","Conditional word, target A","Conditional word, target D"],list("ABCDE"),out/"02-output-gradients.png"),
      plot_classes(d["class_head"]["cases"][0]["word_probabilities"],d["class_head"]["cases"][0]["updated_word_probabilities"],d["class_head"]["cases"][1]["updated_word_probabilities"],list("ABCDE"),.1,out/"03-class-update.png"),
      plot_tree(d["tree"],out/"04-tree-path.png"),
      plot_normalization(d["normalization"],out/"05-normalization.png"),
      plot_contraction(d["contraction"],out/"06-state-contraction.png"),
      plot_primal(d["primal_dual"],out/"07-primal-dual.png"),
      plot_retained(path=out/"08-retained-nce.png"),
      plot_frozen(f["cases"][0],out/"09-frozen-sentence.png")]
    for fig in figs:plt.close(fig)
    print(json.dumps({"figures":[p.name for p in sorted(out.glob("*.png"))]}))
if __name__=="__main__":main()
