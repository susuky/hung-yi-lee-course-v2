"""李琳山 OCW HMM 第一講：路徑、前後向、Viterbi、一次 EM 的可重跑實驗。

執行：python experiments/hmm_foundations_ocw2016.py
結果：experiments/output/hmm-foundations-ocw2016
圖片：assets/diagrams/hmm-foundations-ocw2016
原課三狀態例使用左側 transition matrix，第三列為 (.3,.2,.5)；
原片圖上的第三個 self-loop 標成 .7，與該列加總不符。
"""
from pathlib import Path
from itertools import product
from fractions import Fraction
import json
import math
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/hmm-foundations-ocw2016"
FIG = ROOT / "assets/diagrams/hmm-foundations-ocw2016"
BLUE, GOLD, RED, GREEN = "#176f89", "#e0aa28", "#be5b53", "#489b8d"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 120, "savefig.dpi": 160})

def serial(value):
    if isinstance(value, np.ndarray): return serial(value.tolist())
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, Fraction): return str(value)
    if isinstance(value, dict): return {str(k): serial(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [serial(x) for x in value]
    return value

def save(path, value):
    path.write_text(json.dumps(serial(value), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")

def lecture_model():
    return (np.array([.4,.5,.1]),
            np.array([[.6,.3,.1],[.1,.7,.2],[.3,.2,.5]]),
            np.array([[.3,.2,.5],[.7,.1,.2],[.3,.6,.1]]))

def forward(obs, pi, A, B, dtype=np.float64):
    obs=np.asarray(obs,dtype=int)
    pi,A,B=(np.asarray(x,dtype=dtype) for x in (pi,A,B))
    alpha=np.zeros((len(obs),len(pi)),dtype=dtype)
    alpha[0]=pi*B[:,obs[0]]
    for t in range(1,len(obs)):
        alpha[t]=(alpha[t-1]@A)*B[:,obs[t]]
    return alpha, float(alpha[-1].sum())

def backward(obs, A, B):
    obs=np.asarray(obs,dtype=int)
    beta=np.ones((len(obs),len(A)),dtype=float)
    for t in range(len(obs)-2,-1,-1):
        beta[t]=A@(B[:,obs[t+1]]*beta[t+1])
    return beta

def safe_log(x):
    x=np.asarray(x,dtype=float)
    out=np.full(x.shape,-np.inf,dtype=float)
    np.log(x,out=out,where=x>0)
    return out

def viterbi(obs, pi, A, B):
    obs=np.asarray(obs,dtype=int)
    lp,lA,lB=map(safe_log,(pi,A,B))
    delta=np.full((len(obs),len(pi)),-np.inf)
    predecessor=np.full(delta.shape,-1,dtype=int)
    delta[0]=lp+lB[:,obs[0]]
    for t in range(1,len(obs)):
        candidates=delta[t-1][:,None]+lA
        predecessor[t]=np.argmax(candidates,axis=0)
        delta[t]=np.max(candidates,axis=0)+lB[:,obs[t]]
    path=np.empty(len(obs),dtype=int)
    path[-1]=np.argmax(delta[-1])
    for t in range(len(obs)-2,-1,-1):
        path[t]=predecessor[t+1,path[t+1]]
    return {"log_delta":delta,"delta":np.exp(delta),"predecessor":predecessor,
            "path_zero_based":path,"path_one_based":path+1,
            "best_log_joint":float(delta[-1,path[-1]]),
            "best_joint":float(np.exp(delta[-1,path[-1]]))}

def posterior(obs, pi, A, B):
    obs=np.asarray(obs,dtype=int)
    alpha,p=forward(obs,pi,A,B)
    beta=backward(obs,A,B)
    gamma=alpha*beta/p
    xi=np.empty((len(obs)-1,len(pi),len(pi)))
    for t in range(len(obs)-1):
        xi[t]=alpha[t,:,None]*A*(B[:,obs[t+1]]*beta[t+1])[None,:]/p
    return {"alpha":alpha,"beta":beta,"gamma":gamma,"xi":xi,
            "likelihood":p,"alpha_beta_column_sums":(alpha*beta).sum(axis=1),
            "filtered":alpha/alpha.sum(axis=1,keepdims=True)}

def scaled_forward(obs, pi, A, B):
    obs=np.asarray(obs,dtype=int)
    filt=np.empty((len(obs),len(pi)))
    s=np.empty(len(obs))
    for t,k in enumerate(obs):
        local=(pi if t==0 else filt[t-1]@A)*B[:,k]
        s[t]=local.sum()
        filt[t]=local/s[t]
    return {"filtered":filt,"predictive_factors":s,
            "prefix_log_likelihood":np.cumsum(np.log(s)),
            "log_likelihood":float(np.log(s).sum())}

def log_forward(obs, pi, A, B):
    obs=np.asarray(obs,dtype=int)
    lp,lA,lB=map(safe_log,(pi,A,B))
    la=np.empty((len(obs),len(pi)))
    la[0]=lp+lB[:,obs[0]]
    for t in range(1,len(obs)):
        la[t]=np.logaddexp.reduce(la[t-1][:,None]+lA,axis=0)+lB[:,obs[t]]
    return {"log_alpha":la,"log_likelihood":float(np.logaddexp.reduce(la[-1]))}

def enumerate_exact(obs, pi, A, B):
    p=[Fraction(str(float(x))) for x in pi]
    a=[[Fraction(str(float(x))) for x in row] for row in A]
    b=[[Fraction(str(float(x))) for x in row] for row in B]
    records=[]
    for path in product(range(len(pi)),repeat=len(obs)):
        prior=p[path[0]]
        likelihood=Fraction(1)
        for t,state in enumerate(path):
            likelihood*=b[state][int(obs[t])]
            if t: prior*=a[path[t-1]][state]
        joint=prior*likelihood
        records.append({"path_one_based":[x+1 for x in path],
                        "path_label":"".join(str(x+1) for x in path),
                        "prior_fraction":str(prior),"emission_fraction":str(likelihood),
                        "joint_fraction":str(joint),"joint":float(joint)})
    total=sum(Fraction(r["joint_fraction"]) for r in records)
    for r in records:
        r["posterior_fraction"]=str(Fraction(r["joint_fraction"])/total)
        r["posterior"]=float(Fraction(r["joint_fraction"])/total)
    return records,total

def joint_of_path(obs, path, pi, A, B):
    p=float(pi[path[0]]*B[path[0],obs[0]])
    for t in range(1,len(obs)):
        p*=float(A[path[t-1],path[t]]*B[path[t],obs[t]])
    return p

def one_em_update(obs, pi, A, B):
    post=posterior(obs,pi,A,B)
    g,xi=post["gamma"],post["xi"]
    newpi=g[0].copy()
    outgoing=g[:-1].sum(axis=0)
    transitions=xi.sum(axis=0)
    newA=transitions/outgoing[:,None]
    visits=g.sum(axis=0)
    emissions=np.zeros_like(B)
    for t,k in enumerate(obs): emissions[:,k]+=g[t]
    newB=emissions/visits[:,None]
    after=forward(obs,newpi,newA,newB)[1]
    return {"pi":newpi,"A":newA,"B":newB,"outgoing_counts":outgoing,
            "transition_counts":transitions,"visits":visits,"emission_counts":emissions,
            "before_likelihood":post["likelihood"],"after_likelihood":after,
            "expected_complete_log_before":expected_complete_log(obs,post,pi,A,B),
            "expected_complete_log_after":expected_complete_log(obs,post,newpi,newA,newB)}

def expected_complete_log(obs, post, pi, A, B):
    # All parameters in the original example and its five updates remain positive.
    g,xi=post["gamma"],post["xi"]
    return float(np.sum(g[0]*np.log(pi))+np.sum(xi*np.log(A)[None,:,:])+
                 sum(np.sum(g[t]*np.log(B[:,k])) for t,k in enumerate(obs)))

def invalid_marginal_example():
    pi=np.array([.51,.49,0.])
    A=np.array([[.6,.4,0.],[0.,0.,1.],[0.,0.,1.]])
    B=np.tile([.8,.2],(3,1))
    obs=np.array([0,0])
    post=posterior(obs,pi,A,B); vit=viterbi(obs,pi,A,B)
    marginal=np.argmax(post["gamma"],axis=1)
    records,total=enumerate_exact(obs,pi,A,B)
    return {"pi":pi,"A":A,"B":B,"observations":obs,"gamma":post["gamma"],
            "likelihood":post["likelihood"],"marginal_path_one_based":marginal+1,
            "marginal_joint":joint_of_path(obs,marginal,pi,A,B),
            "marginal_expected_correct":float(post["gamma"][range(2),marginal].sum()),
            "viterbi":vit,
            "viterbi_expected_correct":float(post["gamma"][range(2),vit["path_zero_based"]].sum()),
            "paths":records}

def ranking_example():
    obs=np.array([0,0])
    models=[
        ("A: four equal paths",np.array([.5,.5]),np.full((2,2),.5),np.tile([.7,.3],(2,1))),
        ("B: one active path",np.array([1.,0.]),np.eye(2),np.tile([.6,.4],(2,1)))]
    rows=[]
    for name,pi,A,B in models:
        paths,total=enumerate_exact(obs,pi,A,B)
        vit=viterbi(obs,pi,A,B)
        rows.append({"name":name,"pi":pi,"A":A,"B":B,
                     "sum":float(total),"sum_fraction":str(total),
                     "max":vit["best_joint"],"paths":paths})
    return {"observations":obs,"models":rows,
            "sum_winner":"A","max_winner":"B","class_priors":"equal"}

def normal_pdf(x, mean, sd):
    x=np.asarray(x)
    return np.exp(-.5*((x-mean)/sd)**2)/(math.sqrt(2*math.pi)*sd)

def normal_cdf(x, mean=0., sd=1.):
    return .5*(1+math.erf((x-mean)/(sd*math.sqrt(2))))

def density_example():
    means=np.array([-.2,.3]); sd=np.array([.1,.15]); weights=np.array([.6,.4])
    edges=np.r_[-np.inf,np.arange(-.6,.81,.1),np.inf]
    masses=np.array([sum(w*(normal_cdf(hi,m,s)-normal_cdf(lo,m,s))
                            for w,m,s in zip(weights,means,sd))
                     for lo,hi in zip(edges[:-1],edges[1:])])
    weighted=weights*normal_pdf(0.,means,sd)
    resp=weighted/weighted.sum()
    return {"normal_mean":0.,"normal_sd":.1,
            "normal_density_at_mean":float(normal_pdf(0.,0.,.1)),
            "probability_between_minus_point01_and_point01":
                normal_cdf(.01,0.,.1)-normal_cdf(-.01,0.,.1),
            "mixture_weights":weights,"mixture_means":means,"mixture_sd":sd,
            "bin_edges":edges,"bin_masses":masses,"bin_sum":masses.sum(),
            "at_x_zero_weighted_densities":weighted,"component_posterior":resp,
            "given_state_posterior_point8_joint_components":.8*resp}

def weighted_gaussian():
    x=np.array([[0.,0.],[2.,0.],[2.,2.]])
    w=np.array([1/6,1/3,1/2])
    mean=(w[:,None]*x).sum(axis=0)
    centred=x-mean
    cov=np.einsum("n,ni,nj->ij",w,centred,centred)
    oldmean=np.array([1.,1.])
    oldcov=np.einsum("n,ni,nj->ij",w,x-oldmean,x-oldmean)
    return {"points":x,"weights":w,"new_mean":mean,"new_covariance":cov,
            "old_mean":oldmean,"covariance_about_old_mean":oldcov,
            "difference":oldcov-cov,
            "mean_shift_outer_product":np.outer(mean-oldmean,mean-oldmean),
            "covariance_eigenvalues":np.linalg.eigvalsh(cov)}

def numerical_stability(pi,A,B):
    obs=np.tile([0,1,2],1000)
    a64,p64=forward(obs,pi,A,B,np.float64)
    a32,p32=forward(obs,pi,A,B,np.float32)
    raw64=a64.sum(axis=1); raw32=a32.sum(axis=1)
    scaled=scaled_forward(obs,pi,A,B)
    logged=log_forward(obs,pi,A,B)
    def first_zero(x):
        zeros=np.flatnonzero(x==0)
        return int(zeros[0]+1) if len(zeros) else None
    np.savez(OUT/"long-sequence.npz",observations=obs,raw64=raw64,raw32=raw32,
             filtered=scaled["filtered"],predictive_factors=scaled["predictive_factors"],
             prefix_log_likelihood=scaled["prefix_log_likelihood"],
             log_alpha=logged["log_alpha"])
    return {"length":len(obs),"pattern":"ABC repeated 1000 times",
            "float64_final_probability":p64,"float32_final_probability":p32,
            "first_all_zero_float64_step":first_zero(raw64),
            "first_all_zero_float32_step":first_zero(raw32),
            "scaled_log_likelihood":scaled["log_likelihood"],
            "logsumexp_log_likelihood":logged["log_likelihood"],
            "absolute_log_difference":abs(scaled["log_likelihood"]-logged["log_likelihood"]),
            "scaled_state_row_sum_error":float(np.max(abs(scaled["filtered"].sum(axis=1)-1)))}

def add_matrix(ax, matrix, title, rownames, colnames, digits=3):
    arr=np.asarray(matrix)
    im=ax.imshow(arr,cmap="Blues",aspect="auto",vmin=0,vmax=max(float(arr.max()),1e-12))
    for (r,c),v in np.ndenumerate(arr):
        ax.text(c,r,f"{v:.{digits}f}",ha="center",va="center",
                color="white" if v>arr.max()*.6 else "#182a32",fontsize=11)
    ax.set_xticks(range(len(colnames)),colnames)
    ax.set_yticks(range(len(rownames)),rownames)
    ax.set_title(title,pad=12)
    return im

def finish(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/name,bbox_inches="tight")
    plt.close(fig)
    return (FIG/name).relative_to(ROOT).as_posix()

def make_figures(r):
    paths=[]
    pi,A,B=lecture_model(); core=r["lecture_example"]; post=core["posterior"]
    fig,axs=plt.subplots(1,3,figsize=(15,4.8),gridspec_kw={"width_ratios":[1,1,1.65]})
    add_matrix(axs[0],A,"Transition A: each row sums to 1",["S1","S2","S3"],["S1","S2","S3"],1)
    add_matrix(axs[1],B,"Emission B: observed symbol",["S1","S2","S3"],list("ABC"),1)
    scores=[p["joint"] for p in core["paths"]]
    win=int(np.argmax(scores))
    axs[2].bar(range(27),scores,color=[RED if i==win else BLUE for i in range(27)])
    axs[2].set_xticks(range(0,27,3),[core["paths"][i]["path_label"] for i in range(0,27,3)],rotation=45)
    axs[2].set_ylabel("Joint P(O, path)")
    axs[2].set_title(f"27 paths: sum = {core['likelihood']:.6f}\nRed = largest single path")
    paths.append(finish(fig,"01-lecture-model-and-paths.png"))

    fig,axs=plt.subplots(1,3,figsize=(15,4.8))
    for ax,key,title in zip(axs,["alpha","beta","gamma"],
                            ["Forward: prefix + state","Backward: suffix given state","Posterior: state given ABC"]):
        add_matrix(ax,np.asarray(post[key]).T,title,["S1","S2","S3"],["t1: A","t2: B","t3: C"])
    paths.append(finish(fig,"02-forward-backward-posterior.png"))

    vit=core["viterbi"]; delta=np.asarray(vit["delta"]); pred=np.asarray(vit["predecessor"])
    fig,ax=plt.subplots(figsize=(10,5.4))
    add_matrix(ax,delta.T,"Viterbi: best joint probability ending at each state",
               ["S1","S2","S3"],["t1: A","t2: B","t3: C"],5)
    chosen=np.asarray(vit["path_zero_based"])
    ax.plot(range(3),chosen,color=GOLD,lw=4,marker="o",ms=10,label="Backtracked best path")
    for t in range(1,3):
        for j in range(3):
            i=pred[t,j]
            ax.annotate("",xy=(t-.1,j),xytext=(t-1+.1,i),
                        arrowprops=dict(arrowstyle="->",color=RED if chosen[t]==j and chosen[t-1]==i else "#666666",
                                        lw=2 if chosen[t]==j and chosen[t-1]==i else .8,alpha=.7))
    for label in ax.texts:
        if label.get_text():
            x,y=label.get_position()
            label.set_position((x,y+.18 if y==2 else y-.17))
    ax.set_ylim(2.7,-.7);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13))
    paths.append(finish(fig,"03-viterbi-backtrack.png"))

    invalid=r["marginal_counterexample"]
    fig,axs=plt.subplots(1,2,figsize=(12,4.7))
    add_matrix(axs[0],invalid["A"],"Allowed transitions",["S1","S2","S3"],["S1","S2","S3"],2)
    add_matrix(axs[1],np.asarray(invalid["gamma"]).T,"Marginal modes: S1 then S3",["S1","S2","S3"],["t1: x","t2: x"],3)
    axs[1].plot([0,1],[0,2],color=RED,lw=2,ls="--",label="Per-time mode: joint = 0")
    axs[1].plot([0,1],[1,2],color=GOLD,lw=3,label="Viterbi: joint = 0.3136")
    for label in axs[1].texts:
        label.set_position((label.get_position()[0],label.get_position()[1]-.17))
    axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.14))
    paths.append(finish(fig,"04-marginal-and-valid-path.png"))

    de=r["density"]; grid=np.linspace(-.65,.85,1200)
    den=sum(w*normal_pdf(grid,m,s) for w,m,s in zip(de["mixture_weights"],de["mixture_means"],de["mixture_sd"]))
    fig,axs=plt.subplots(1,2,figsize=(13,4.7))
    axs[0].plot(grid,den,color=BLUE,label="Continuous mixture density")
    for w,m,s in zip(de["mixture_weights"],de["mixture_means"],de["mixture_sd"]):
        axs[0].plot(grid,w*normal_pdf(grid,m,s),ls="--",alpha=.6)
    axs[0].axvline(0,color=RED,ls=":")
    axs[0].set(xlabel="Observation x",ylabel="Density (per unit x)",
               title="At x=0: component responsibilities 9/13, 4/13")
    edges=np.asarray(de["bin_edges"]); masses=np.asarray(de["bin_masses"])
    centres=(edges[1:-2]+edges[2:-1])/2
    axs[1].bar(centres,masses[1:-1],width=.09,color=GREEN)
    axs[1].set(xlabel="Bin centre (width 0.1)",ylabel="Probability mass",
               title="Integrate each bin; including both tails, sum = 1")
    paths.append(finish(fig,"05-density-and-bin-probability.png"))

    long=np.load(OUT/"long-sequence.npz")
    fig,axs=plt.subplots(1,2,figsize=(13,4.8))
    t=np.arange(1,len(long["raw64"])+1)
    for key,col in [("raw64",BLUE),("raw32",RED)]:
        positive=long[key]>0
        axs[0].plot(t[positive],np.log10(long[key][positive].astype(float)),color=col,label=key)
    axs[0].set(xlabel="Number of observations",ylabel="log10 of raw forward probability",
               title="Raw multiplication eventually reaches zero",xlim=(0,800))
    axs[0].legend()
    axs[1].plot(t,long["prefix_log_likelihood"],color=GREEN,label="Sum of log predictive factors")
    axs[1].plot(t[::100],np.logaddexp.reduce(long["log_alpha"][::100],axis=1),
                "o",mfc="none",color=RED,ms=5,label="log-sum-exp forward")
    axs[1].set(xlabel="Number of observations",ylabel="Natural log likelihood",
               title="All 3000 observations remain computable")
    axs[1].legend()
    paths.append(finish(fig,"06-long-sequence-scaling.png"))

    rank=r["ranking_counterexample"]; rows=rank["models"]
    fig,axs=plt.subplots(1,2,figsize=(12,4.7))
    x=np.arange(2)
    axs[0].bar(x-.18,[v["sum"] for v in rows],width=.36,color=BLUE,label="Sum of paths")
    axs[0].bar(x+.18,[v["max"] for v in rows],width=.36,color=GOLD,label="Maximum path")
    axs[0].set_xticks(x,["Model A","Model B"]);axs[0].set_ylabel("Score for xx")
    axs[0].set_title("Sum picks A; maximum picks B");axs[0].legend()
    axs[1].bar(np.arange(4)-.18,[v["joint"] for v in rows[0]["paths"]],width=.36,color=BLUE,label="A")
    axs[1].bar(np.arange(4)+.18,[v["joint"] for v in rows[1]["paths"]],width=.36,color=GOLD,label="B")
    axs[1].set_xticks(range(4),["11","12","21","22"]);axs[1].set_xlabel("Hidden-state path")
    axs[1].set_ylabel("Joint path probability");axs[1].set_title("Where the score difference comes from")
    axs[1].legend(title="Model")
    paths.append(finish(fig,"07-sum-versus-max-ranking.png"))

    fig,axs=plt.subplots(1,3,figsize=(15,4.6))
    hist=r["em"]["history"]
    axs[0].plot([v["step"] for v in hist],[v["likelihood"] for v in hist],"o-",color=BLUE)
    axs[0].set(xlabel="EM updates",ylabel="P(ABC)",title="One teaching sequence; five actual updates")
    add_matrix(axs[1],A,"Initial A",["S1","S2","S3"],["S1","S2","S3"],3)
    add_matrix(axs[2],r["em"]["first_update"]["A"],"A after one update",["S1","S2","S3"],["S1","S2","S3"],3)
    paths.append(finish(fig,"08-one-sequence-em.png"))

    g=r["weighted_gaussian"]; points=np.asarray(g["points"]); mean=np.asarray(g["new_mean"])
    fig,axs=plt.subplots(1,2,figsize=(12,5.3))
    axs[0].scatter(points[:,0],points[:,1],s=np.asarray(g["weights"])*1000,color=BLUE)
    for point,label in zip(points,["1/6","1/3","1/2"]):
        axs[0].annotate(label,point,xytext=(8,8),textcoords="offset points")
    axs[0].scatter(*mean,marker="x",s=160,color=RED,label="New mean (5/3, 1)")
    axs[0].scatter(*g["old_mean"],marker="+",s=160,color=GOLD,label="Old mean (1, 1)")
    cov=np.asarray(g["new_covariance"]); eigen,vec=np.linalg.eigh(cov)
    direction=vec[:,1];angle=math.degrees(math.atan2(direction[1],direction[0]))
    axs[0].add_patch(Ellipse(mean,2*math.sqrt(eigen[1]),2*math.sqrt(eigen[0]),
                             angle=angle,fill=False,edgecolor=RED,lw=2))
    axs[0].set(xlabel="x",ylabel="y",xlim=(-.7,3),ylim=(-.7,2.8),
               title="Weighted observations and 1-sigma covariance ellipse")
    axs[0].set_aspect("equal");axs[0].legend(loc="upper center",bbox_to_anchor=(.5,-.15))
    add_matrix(axs[1],g["new_covariance"],"Covariance around the newly fitted mean",["x","y"],["x","y"],4)
    paths.append(finish(fig,"09-weighted-gaussian-update.png"))
    return paths

def run():
    started=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    pi,A,B=lecture_model();obs=np.array([0,1,2])
    paths,total=enumerate_exact(obs,pi,A,B)
    post=posterior(obs,pi,A,B);vit=viterbi(obs,pi,A,B)
    scaled=scaled_forward(obs,pi,A,B)
    first=one_em_update(obs,pi,A,B)
    hist=[];cp,ca,cb=pi.copy(),A.copy(),B.copy()
    for step in range(6):
        hist.append({"step":step,"pi":cp,"A":ca,"B":cb,"likelihood":forward(obs,cp,ca,cb)[1]})
        if step<5:
            u=one_em_update(obs,cp,ca,cb);cp,ca,cb=u["pi"],u["A"],u["B"]
    deterministic=np.array([2,0,1,1,2,0,1,2])
    pdet=Fraction("0.1")
    for i,j in zip(deterministic[:-1],deterministic[1:]):
        pdet*=Fraction(str(float(A[i,j])))
    duration={"self_loop_probability":[.6,.7,.5],
              "expected_frames":[1/(1-v) for v in [.6,.7,.5]],
              "state1_exactly_three_frames":.6**2*.4}
    r={"source":{"video_id":"ohz-t1KJKIM","lecturer":"李琳山","year":2016,
                 "example_seconds":1190,"observations":"ABC",
                 "transition_source":"Use displayed matrix; S3 self-loop is 0.5. Diagram label 0.7 is inconsistent.",
                 "all_examples":"Lecture matrix plus explicitly constructed teaching counterexamples; no real speech benchmark."},
       "lecture_example":{"pi":pi,"A":A,"B":B,"observations":obs,
                          "symbols":list("ABC"),"stored_entries":21,"free_parameters":14,
                          "paths":paths,"likelihood":float(total),"likelihood_fraction":str(total),
                          "posterior":post,"viterbi":vit,"scaled":scaled,
                          "maximum_path_posterior":vit["best_joint"]/float(total)},
       "observable_markov":{"symbols":"CABBCABC","state_path_one_based":deterministic+1,
                            "probability":float(pdet),"exact_probability":str(pdet)},
       "duration":duration,
       "marginal_counterexample":invalid_marginal_example(),
       "ranking_counterexample":ranking_example(),
       "density":density_example(),"weighted_gaussian":weighted_gaussian(),
       "em":{"first_update":first,"history":hist,
             "training_data":"One sequence ABC, exact soft posteriors, no smoothing, five updates.",
             "lecture_ratio":1.95/10.59},
       "stability":numerical_stability(pi,A,B)}
    r["numerical_checks"]={
        "enumeration_vs_forward":abs(float(total)-post["likelihood"]),
        "gamma_row_sum_error":float(abs(post["gamma"].sum(axis=1)-1).max()),
        "xi_mass_error":float(abs(post["xi"].sum(axis=(1,2))-1).max()),
        "xi_left_marginal_error":float(abs(post["xi"].sum(axis=2)-post["gamma"][:-1]).max()),
        "xi_right_marginal_error":float(abs(post["xi"].sum(axis=1)-post["gamma"][1:]).max()),
        "alpha_beta_constant_error":float(abs(post["alpha_beta_column_sums"]-float(total)).max()),
        "em_likelihood_non_decreasing":all(hist[i+1]["likelihood"]>=hist[i]["likelihood"]-1e-12 for i in range(5)),
        "covariance_shift_identity_error":float(abs(np.asarray(r["weighted_gaussian"]["difference"])-np.asarray(r["weighted_gaussian"]["mean_shift_outer_product"])).max())}
    assert max(v for v in r["numerical_checks"].values() if not isinstance(v,bool))<1e-12
    assert r["numerical_checks"]["em_likelihood_non_decreasing"]
    assert r["stability"]["absolute_log_difference"]<1e-8
    np.savez(OUT/"lecture-arrays.npz",pi=pi,A=A,B=B,observations=obs,**post)
    r["figures"]=make_figures(r)
    r["elapsed_seconds"]=time.perf_counter()-started
    save(OUT/"results.json",r)
    save(OUT/"lecture-paths.json",paths)
    print(json.dumps(serial({"likelihood":float(total),"likelihood_fraction":str(total),
        "viterbi_path":vit["path_one_based"],"viterbi_joint":vit["best_joint"],
        "EM_before":first["before_likelihood"],"EM_after":first["after_likelihood"],
        "EM_five_updates":hist[-1]["likelihood"],"stability":r["stability"],
        "figures":len(r["figures"]),"elapsed_seconds":r["elapsed_seconds"]}),ensure_ascii=False,indent=2))
    return r

if __name__=="__main__":
    run()
