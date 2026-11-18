"""李琳山 OCW 2016 HMM2：從期望次數、LBG 到 GMM-HMM 訓練。
Run: python experiments/hmm_estimation_ocw2016.py
Dependencies: numpy, matplotlib. All randomness is local and seeded.
"""
from pathlib import Path
from fractions import Fraction
from itertools import product
import json, math, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/hmm-estimation-ocw2016"
FIG = ROOT / "assets/diagrams/hmm-estimation-ocw2016"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#16697a", "#d77a20", "#7756a5"]

def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return x

def save_json(name, x):
    (OUT / name).write_text(json.dumps(plain(x), ensure_ascii=False, indent=2),
                            encoding="utf-8")

def save_plot(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=160, bbox_inches="tight",
                facecolor="#ffffff")
    plt.close(fig)

# %% Finite paths: expected counts and one exact EM update
def finite_paths(pi, A, B, obs):
    paths = list(product(range(len(pi)), repeat=len(obs)))
    joint = []
    for p in paths:
        w = pi[p[0]] * B[p[0]][obs[0]]
        for t in range(1, len(obs)):
            w *= A[p[t-1]][p[t]] * B[p[t]][obs[t]]
        joint.append(w)
    Z = sum(joint)
    return paths, joint, Z

def discrete_estep(pi, A, B, obs):
    """Enumerate only this four-frame teaching example."""
    paths, joint, Z = finite_paths(pi, A, B, obs)
    post = np.array([float(w/Z) for w in joint])
    n, T = len(pi), len(obs)
    gamma = np.zeros((T, n)); xi = np.zeros((T-1, n, n))
    for p, w in zip(paths, post):
        for t, s in enumerate(p): gamma[t, s] += w
        for t in range(T-1): xi[t, p[t], p[t+1]] += w
    return paths, joint, Z, post, gamma, xi

def update_discrete(gamma, xi, obs, alphabet_size):
    A = xi.sum(0) / gamma[:-1].sum(0)[:, None]
    counts = np.zeros((gamma.shape[1], alphabet_size))
    for t, symbol in enumerate(obs): counts[:, symbol] += gamma[t]
    B = counts / gamma.sum(0)[:, None]
    return gamma[0].copy(), A, B

def discrete_demo():
    F = Fraction
    pi = [F(3,5), F(2,5)]
    A = [[F(7,10),F(3,10)],[F(1,5),F(4,5)]]
    B = [[F(3,5),F(3,10),F(1,10)],[F(1,10),F(2,5),F(1,2)]]
    obs = [0,1,2,1]
    paths,joint,Z,post,gamma,xi = discrete_estep(pi,A,B,obs)
    pn, an, bn = update_discrete(gamma,xi,obs,3)
    _, jn, Zn = finite_paths(pn,an,bn,obs)
    postn = np.array(jn)/Zn
    q_old = float(post @ np.log([float(w) for w in joint]))
    q_new = float(post @ np.log(jn))
    kl = float(post @ np.log(post/postn))
    obs2 = [2,2,1,2,1,0,1]
    _,_,Z2,_,g2,x2 = discrete_estep(pi,A,B,obs2)
    _,a2,_ = update_discrete(g2,x2,obs2,3)
    pooled_A = (xi.sum(0)+x2.sum(0))/(gamma[:-1].sum(0)+g2[:-1].sum(0))[:,None]
    naive_A = (an+a2)/2
    pooled_B_counts = np.zeros((2,3))
    for g,seq in [(gamma,obs),(g2,obs2)]:
        for t,s in enumerate(seq): pooled_B_counts[:,s] += g[t]
    pooled_B = pooled_B_counts/(gamma.sum(0)+g2.sum(0))[:,None]
    # Direct forward recursion independently checks the enumeration total.
    alpha = np.array(pi,dtype=float)*np.array(B,dtype=float)[:,obs[0]]
    for symbol in obs[1:]:
        alpha = (alpha @ np.array(A,dtype=float))*np.array(B,dtype=float)[:,symbol]
    class_obs = np.array([0,1,0,0,1,0,1,1,0,0])
    class_state = np.array([0,0,0,0,1,1,1,2,2,2])
    hard_B = np.stack([np.bincount(class_obs[class_state==s],minlength=2) /
                       np.sum(class_state==s) for s in range(3)])
    # A genuinely forbidden edge gets exactly zero posterior mass.
    az = np.array([[.75,.25],[0.,1.]])
    _,_,_,_,gz,xz = discrete_estep(np.array([1.,0.]),az,np.array(B,dtype=float),obs)
    _,azn,_ = update_discrete(gz,xz,obs,3)
    result = dict(
        pi=pi,A=A,B=B,observations=obs,
        exact_joint=[str(w) for w in joint],exact_probability=str(Z),
        probability=float(Z),forward_probability=float(alpha.sum()),
        paths=[list(p) for p in paths],posterior=post,gamma=gamma,xi=xi,
        expected_transitions=xi.sum(0),outgoing_visits=gamma[:-1].sum(0),
        emission_visits=gamma.sum(0),updated_pi=pn,updated_A=an,updated_B=bn,
        updated_probability=float(Zn),Q_old=q_old,Q_new=q_new,posterior_KL=kl,
        log_likelihood_gain=math.log(float(Zn)/float(Z)),
        identity_residual=math.log(float(Zn)/float(Z))-(q_new-q_old+kl),
        pool=dict(second_observations=obs2,second_probability=float(Z2),
                  first_A=an,second_A=a2,pooled_A=pooled_A,naive_average_A=naive_A,
                  outgoing_first=gamma[:-1].sum(0),outgoing_second=g2[:-1].sum(0),
                  pooled_B=pooled_B,total_frames=len(obs)+len(obs2),
                  total_transitions=len(obs)+len(obs2)-2),
        classroom=dict(expected_edge=1.95,expected_outgoing=10.59,
                       updated_edge=1.95/10.59,frames=70,transitions=69,
                       observations=class_obs,states=class_state,hard_B=hard_B),
        structural_zero=dict(before=az,after=azn,xi_reverse=float(xz[:,1,0].sum())))
    # Fraction is retained explicitly as strings for JSON and exact provenance.
    result["pi"] = [float(v) for v in pi]
    result["A"] = [[float(v) for v in row] for row in A]
    result["B"] = [[float(v) for v in row] for row in B]
    save_json("discrete.json", result)
    with (OUT/"discrete-paths.csv").open("w",encoding="utf-8",newline="") as f:
        import csv
        w=csv.writer(f);w.writerow(["path","joint_exact","joint","posterior"])
        for p,j,r in zip(paths,joint,post): w.writerow(["".join(map(str,p)),str(j),float(j),r])
    return result

# %% A Gaussian component: new mean, covariance and the old-centre alternative
def gaussian_logpdf_full(X, mu, cov):
    D=X.shape[1]; diff=X-mu
    return -.5*(D*np.log(2*np.pi)+np.linalg.slogdet(cov)[1]+
                np.einsum("ni,ij,nj->n",diff,np.linalg.inv(cov),diff))

def moments_demo():
    X=np.array([[0.,0.],[2.,0.],[0.,2.]])
    r=np.array([.2,.5,.3]); old_mu=np.array([0.,0.]); old_cov=np.eye(2)
    mu=r@X
    residual=X-mu
    cov=np.einsum("n,ni,nj->ij",r,residual,residual)
    old_residual=X-old_mu
    old_centred=np.einsum("n,ni,nj->ij",r,old_residual,old_residual)
    delta=mu-old_mu
    configurations={
        "old":(old_mu,old_cov),
        "covariance_first_old_mean":(old_mu,old_centred),
        "then_mean_old_centred_covariance":(mu,old_centred),
        "joint_M_step":(mu,cov)}
    q={k:float(r@gaussian_logpdf_full(X,*v)) for k,v in configurations.items()}
    gamma_state=.8; weights=np.array([.25,.75]); densities=np.array([.6,.2])
    cond=weights*densities/(weights@densities)
    result=dict(points=X,responsibility=r,old_mean=old_mu,new_mean=mu,
                covariance_new_mean=cov,covariance_old_mean=old_centred,
                delta_outer=np.outer(delta,delta),Q=q,state_posterior=gamma_state,
                mixture_weights=weights,component_density=densities,
                state_density=float(weights@densities),within_state=cond,
                state_and_component=gamma_state*cond,
                weighted_population_denominator=float(r.sum()))
    save_json("moments.json",result)
    return result

# %% VQ: same four codewords, fixed training/test split, and LBG initialization
def nearest(X, centers):
    d=((X[:,None,:]-centers[None,:,:])**2).sum(-1)
    label=d.argmin(1)  # np.argmin resolves ties using the lowest index.
    return label,d[np.arange(len(X)),label]

def lloyd(X, centers, max_iter=100, tol=1e-10):
    centers=np.array(centers,dtype=float,copy=True)
    hist=[];empty_events=0
    for iteration in range(max_iter):
        lab,d=nearest(X,centers);hist.append(float(d.sum()))
        updated=centers.copy()
        for k in range(len(centers)):
            group=X[lab==k]
            if len(group): updated[k]=group.mean(0)
            else: empty_events+=1  # Keep the old codeword for this empty group.
        shift=np.max(np.abs(updated-centers))
        centers=updated
        if shift<=tol: break
    lab,d=nearest(X,centers)
    if abs(hist[-1]-float(d.sum()))>tol: hist.append(float(d.sum()))
    return centers,lab,hist,empty_events

def lbg(X, K, direction):
    centers=X.mean(0,keepdims=True)
    stages=[dict(K=1,centers=centers.copy(),sse=float(((X-centers)**2).sum()),
                 history=[float(((X-centers)**2).sum())],empty_events=0)]
    eps=np.array(direction,dtype=float)
    while len(centers)<K:
        centers=np.vstack([centers-eps,centers+eps])
        centers,lab,hist,empty=lloyd(X,centers)
        stages.append(dict(K=len(centers),centers=centers.copy(),sse=hist[-1],
                           history=hist,empty_events=empty))
    return centers,stages

def vq_demo():
    rng=np.random.default_rng(2026111401)
    covariance=np.array([[1.,.94],[.94,1.]])
    train=rng.multivariate_normal([0.,0.],covariance,1200)
    test=rng.multivariate_normal([0.,0.],covariance,600)
    scalar=[]
    for d in range(2):
        c,_,_,_=lloyd(train[:,d:d+1],np.array([[-.7],[.7]]))
        scalar.append(np.sort(c[:,0]))
    grid=np.array(list(product(*scalar)))
    vector,stages=lbg(train,4,[.04,.03])
    results={}
    for name,c in [("scalar_2x2",grid),("vector_4",vector)]:
        tr,td=nearest(train,c);te,ed=nearest(test,c)
        results[name]=dict(centers=c,train_distortion=float(td.mean()),
                          test_distortion=float(ed.mean()),train_sse=float(td.sum()),
                          test_sse=float(ed.sum()),train_counts=np.bincount(tr,minlength=4),
                          test_counts=np.bincount(te,minlength=4))
    corner=np.array([[-2.,-1.],[-2.,1.],[2.,-1.],[2.,1.]])
    ch,sh=lbg(corner,2,[.05,0.]);cv,sv=lbg(corner,2,[0.,.05])
    result=dict(seed=2026111401,train_size=1200,test_size=600,
                covariance=covariance,codewords=4,bits_per_vector=2,
                bits_per_scalar=1,methods=results,lbg_stages=stages,
                split_direction=dict(points=corner,horizontal_centers=ch,
                                     vertical_centers=cv,horizontal_sse=sh[-1]["sse"],
                                     vertical_sse=sv[-1]["sse"]),
                distortion_examples=dict(squared_0_to_2=4,
                                         squared_via_1=2,triangle_holds=False,
                                         points=[0,0,9],mean=3,median=0,
                                         L1_at_mean=12,L1_at_median=9,
                                         squared_at_mean=54,squared_at_median=81,
                                         zero_multiplicative_split=[[0,0],[0,0]],
                                         classroom_codes=[65536,1024],
                                         classroom_bits_per_pair=[16,10]))
    np.savez(OUT/"vq-data.npz",train=train,test=test)
    save_json("vq.json",result)
    return result

# %% Log-domain forward/backward and Viterbi for a diagonal GMM-HMM
def log_prob(p):
    a=np.full(np.shape(p),-np.inf,dtype=float)
    np.log(p,out=a,where=np.asarray(p)>0)
    return a

def logsumexp(x, axis=None):
    m=np.max(x,axis=axis,keepdims=True)
    # The all-impossible case is a real topology condition, not a small number.
    finite=np.isfinite(m)
    shifted=np.zeros_like(x,dtype=float)
    np.subtract(x,m,out=shifted,where=np.broadcast_to(finite,np.shape(x)))
    e=np.where(np.broadcast_to(finite,np.shape(x)),np.exp(shifted),0.)
    s=e.sum(axis=axis,keepdims=True)
    y=np.full_like(m,-np.inf)
    np.add(m,np.log(s,where=s>0,out=np.zeros_like(s)),out=y,where=finite)
    return np.squeeze(y,axis=axis) if axis is not None else float(y.ravel()[0])

def emission(X, model):
    mu,var,w=model["mu"],model["var"],model["weights"]
    diff=X[:,None,None,:]-mu[None,:,:,:]
    log_component=-.5*(X.shape[1]*np.log(2*np.pi)+np.log(var).sum(-1)[None,:,:]+
                        (diff*diff/var[None,:,:,:]).sum(-1))
    joint=log_component+log_prob(w)[None,:,:]
    log_b=logsumexp(joint,axis=2)
    conditional=np.exp(joint-log_b[:,:,None])
    return log_b,conditional

def forward_backward(X, model):
    log_b,conditional=emission(X,model)
    T,S=log_b.shape;la=log_prob(model["A"])
    alpha=np.full((T,S),-np.inf)
    alpha[0]=log_prob(model["pi"])+log_b[0]
    for t in range(1,T):
        alpha[t]=log_b[t]+logsumexp(alpha[t-1,:,None]+la,axis=0)
    logZ=logsumexp(alpha[-1])
    beta=np.zeros((T,S))
    for t in range(T-2,-1,-1):
        beta[t]=logsumexp(la+log_b[t+1,None,:]+beta[t+1,None,:],axis=1)
    gamma=np.exp(alpha+beta-logZ)
    xi=np.exp(alpha[:-1,:,None]+la[None,:,:]+log_b[1:,None,:]+
              beta[1:,None,:]-logZ)
    r=gamma[:,:,None]*conditional
    return dict(logZ=float(logZ),gamma=gamma,xi=xi,responsibility=r,
                alpha=alpha,beta=beta,log_b=log_b)

def viterbi(X, model):
    log_b,_=emission(X,model);T,S=log_b.shape
    la=log_prob(model["A"]);delta=np.full((T,S),-np.inf)
    back=np.zeros((T,S),dtype=int)
    delta[0]=log_prob(model["pi"])+log_b[0]
    for t in range(1,T):
        candidates=delta[t-1,:,None]+la
        back[t]=candidates.argmax(0)
        delta[t]=log_b[t]+candidates.max(0)
    path=np.zeros(T,dtype=int);path[-1]=delta[-1].argmax()
    for t in range(T-2,-1,-1): path[t]=back[t+1,path[t+1]]
    return path,float(delta[-1].max())

def copy_model(model):
    return {k:np.array(v,copy=True) for k,v in model.items()}

# %% Known generating model and independent sequence splits
TRUE_MODEL=dict(
    pi=np.array([1.,0.,0.]),
    A=np.array([[.82,.18,0.],[0.,.83,.17],[0.,0.,1.]]),
    weights=np.array([[.65,.35],[.4,.6],[.55,.45]]),
    mu=np.array([[[-2.7,-1.5],[-2.1,.3]],
                 [[-.5,-.4],[.6,.9]],
                 [[2.3,-.2],[2.8,1.6]]]),
    var=np.array([[[.30,.22],[.32,.25]],
                  [[.40,.30],[.35,.28]],
                  [[.35,.28],[.28,.32]]]))
TRAIN_SEED=2026111402
TEST_SEED=2026111403
TRAIN_SEQUENCES=96
TEST_SEQUENCES=48
HARD_ITERATIONS=5
SOFT_ITERATIONS=24
VARIANCE_FLOOR=.02

def generate_sequences(seed,n):
    rng=np.random.default_rng(seed)
    sequences=[];states=[];components=[]
    for _ in range(n):
        T=int(rng.integers(20,36));q=0
        X=np.zeros((T,2));qs=np.zeros(T,dtype=int);ks=np.zeros(T,dtype=int)
        for t in range(T):
            if t: q=int(rng.choice(3,p=TRUE_MODEL["A"][q]))
            k=int(rng.choice(2,p=TRUE_MODEL["weights"][q]))
            X[t]=rng.normal(TRUE_MODEL["mu"][q,k],np.sqrt(TRUE_MODEL["var"][q,k]))
            qs[t]=q;ks[t]=k
        sequences.append(X);states.append(qs);components.append(ks)
    return sequences,states,components

def pack_sequences(prefix,seq,states,components,dest):
    offsets=np.r_[0,np.cumsum([len(x) for x in seq])]
    dest[prefix+"_X"]=np.concatenate(seq)
    dest[prefix+"_states"]=np.concatenate(states)
    dest[prefix+"_components"]=np.concatenate(components)
    dest[prefix+"_offsets"]=offsets

def hard_model(sequences, assignments, old_model=None, initialize=False):
    S,K,D=3,2,2
    mu=np.zeros((S,K,D));var=np.zeros_like(mu);weights=np.zeros((S,K))
    counts=np.zeros((S,S));empty=0;floor_hits=0
    for seq,q in zip(sequences,assignments):
        np.add.at(counts,(q[:-1],q[1:]),1)
    for s in range(S):
        X=np.concatenate([x[q==s] for x,q in zip(sequences,assignments)])
        if initialize:
            centers,_=lbg(X,K,[.04,.03])
        else:
            centers=old_model["mu"][s]
        centers,lab,_,e=lloyd(X,centers);empty+=e
        for k in range(K):
            subset=X[lab==k]
            if not len(subset): raise ValueError("An empty component needs a new initialization.")
            mu[s,k]=subset.mean(0)
            raw=((subset-mu[s,k])**2).mean(0)
            floor_hits+=int(np.sum(raw<VARIANCE_FLOOR))
            var[s,k]=np.maximum(raw,VARIANCE_FLOOR)
            weights[s,k]=len(subset)/len(X)
    if initialize:
        A=np.array([[.5,.5,0.],[0.,.5,.5],[0.,0.,1.]])
    else:
        A=counts/counts.sum(1,keepdims=True)
    return dict(pi=np.array([1.,0.,0.]),A=A,weights=weights,mu=mu,var=var),dict(
        hard_transition_counts=counts,empty_cluster_events=empty,variance_floor_hits=floor_hits)

def soft_step(sequences,model):
    S,K,D=model["mu"].shape
    trans=np.zeros((S,S));out=np.zeros(S)
    n=np.zeros((S,K));sx=np.zeros((S,K,D));sxx=np.zeros((S,K,D))
    logZ=0.;responsibilities=[]
    for X in sequences:
        e=forward_backward(X,model);r=e["responsibility"]
        logZ+=e["logZ"];trans+=e["xi"].sum(0);out+=e["gamma"][:-1].sum(0)
        n+=r.sum(0);sx+=np.einsum("tsk,td->skd",r,X)
        sxx+=np.einsum("tsk,td->skd",r,X*X)
        responsibilities.append(e)
    new=copy_model(model)
    new["A"]=trans/out[:,None]
    new["weights"]=n/n.sum(1,keepdims=True)
    new["mu"]=sx/n[:,:,None]
    raw=sxx/n[:,:,None]-new["mu"]**2
    new["var"]=np.maximum(raw,VARIANCE_FLOOR)
    return new,dict(logZ_old=float(logZ),component_mass=n,expected_transitions=trans,
                    outgoing_mass=out,variance_floor_hits=int(np.sum(raw<VARIANCE_FLOOR)),
                    min_raw_variance=float(raw.min()))

def evaluate(sequences,true_states,model):
    total=0.;best=0.;correct=0;frames=0;bound_errors=[]
    for X,truth in zip(sequences,true_states):
        total+=forward_backward(X,model)["logZ"]
        path,v=viterbi(X,model);best+=v
        correct+=int((path==truth).sum());frames+=len(X)
        for state in [1,2]:
            true_boundary=int(np.argmax(truth>=state)) if np.any(truth>=state) else len(X)
            predicted=int(np.argmax(path>=state)) if np.any(path>=state) else len(X)
            bound_errors.append(abs(true_boundary-predicted))
    return dict(log_likelihood=float(total),per_frame_log_likelihood=float(total/frames),
                best_path_log_likelihood=float(best),state_accuracy=correct/frames,
                correct_frames=correct,frames=frames,
                boundary_mean_absolute_error=float(np.mean(bound_errors)))

def train_demo():
    started=time.perf_counter()
    train,qs,ks=generate_sequences(TRAIN_SEED,TRAIN_SEQUENCES)
    test,tqs,tks=generate_sequences(TEST_SEED,TEST_SEQUENCES)
    arrays={};pack_sequences("train",train,qs,ks,arrays);pack_sequences("test",test,tqs,tks,arrays)
    np.savez(OUT/"hmm-data.npz",**arrays)
    initial_assignments=[np.minimum(np.arange(len(x))*3//len(x),2) for x in train]
    model,initial_info=hard_model(train,initial_assignments,initialize=True)
    snapshots={"uniform":copy_model(model)}
    trace=[]
    def append(stage,iteration,info):
        row=dict(stage=stage,iteration=iteration,
                 train=evaluate(train,qs,model),test=evaluate(test,tqs,model),update=info)
        trace.append(row)
        print(stage,iteration,"train",round(row["train"]["per_frame_log_likelihood"],6),
              "test",round(row["test"]["per_frame_log_likelihood"],6),flush=True)
    append("uniform",0,initial_info)
    for step in range(1,HARD_ITERATIONS+1):
        assignments=[viterbi(x,model)[0] for x in train]
        model,info=hard_model(train,assignments,model,initialize=False)
        append("segmental",step,info)
    snapshots["segmental"]=copy_model(model)
    soft_masses=[]
    for step in range(1,SOFT_ITERATIONS+1):
        model,info=soft_step(train,model);soft_masses.append(info)
        append("baum_welch",step,info)
    snapshots["baum_welch"]=copy_model(model)
    # Test truth is used only here for evaluation and illustration selection.
    # Choose the test example with the most state errors under the uniform model.
    initial_paths=[viterbi(x,snapshots["uniform"])[0] for x in test]
    sample=int(np.argmax([np.sum(p!=q) for p,q in zip(initial_paths,tqs)]))
    illustrative={}
    for stage,m in snapshots.items():
        e=forward_backward(test[sample],m)
        path,v=viterbi(test[sample],m)
        illustrative[stage]=dict(path=path,best_log_joint=v,logZ=e["logZ"],
                                gamma=e["gamma"],responsibility=e["responsibility"])
    # Pick the single most ambiguous final-state posterior for the soft-view figure.
    entropy_max=[]
    for X in test:
        g=forward_backward(X,model)["gamma"]
        entropy_max.append(float((-(g*np.log(np.maximum(g,1e-300))).sum(1)).max()))
    uncertain_sample=int(np.argmax(entropy_max))
    uncertain_stages={}
    for stage,m in snapshots.items():
        e=forward_backward(test[uncertain_sample],m)
        path,v=viterbi(test[uncertain_sample],m)
        uncertain_stages[stage]=dict(path=path,logZ=e["logZ"],
                                    gamma=e["gamma"],responsibility=e["responsibility"])
    save_json("uncertain-illustration.json",dict(test_index=uncertain_sample,
              selection_rule="largest single-frame state-posterior entropy under the final model",
              X=test[uncertain_sample],true_states=tqs[uncertain_sample],
              stages=uncertain_stages))
    save_json("models.json",dict(true=TRUE_MODEL,**snapshots))
    save_json("training-trace.json",trace)
    save_json("illustration.json",dict(test_index=sample,selection_rule=
              "largest number of state errors under uniform initialization among fixed test sequences",
              X=test[sample],true_states=tqs[sample],true_components=tks[sample],
              stages=illustrative))
    final=evaluate(test,tqs,model)
    soft_ll=[r["train"]["log_likelihood"] for r in trace
             if r["stage"] in ["baum_welch"]]
    all_soft=[trace[HARD_ITERATIONS]["train"]["log_likelihood"]]+soft_ll
    result=dict(seed_train=TRAIN_SEED,seed_test=TEST_SEED,
                train_sequences=TRAIN_SEQUENCES,test_sequences=TEST_SEQUENCES,
                train_frames=sum(map(len,train)),test_frames=sum(map(len,test)),
                length_range=[20,35],states=3,components_per_state=2,features=2,
                train_terminal_state_counts=np.bincount([q[-1] for q in qs],minlength=3),
                test_terminal_state_counts=np.bincount([q[-1] for q in tqs],minlength=3),
                model_type="fixed observed length; fixed start state; no End probability; diagonal covariance",
                train_state_labels_used=False,train_component_labels_used=False,
                pi_updated=False,hard_iterations=HARD_ITERATIONS,soft_iterations=SOFT_ITERATIONS,
                variance_floor=VARIANCE_FLOOR,
                variance_floor_hits=sum(r["update"]["variance_floor_hits"] for r in trace),
                hard_empty_cluster_events=sum(r["update"].get("empty_cluster_events",0) for r in trace),
                soft_min_likelihood_gain=float(np.diff(all_soft).min()),
                forbidden_transition_mass=float(model["A"][[0,1,2,2],[2,0,0,1]].sum()),
                stages={stage:dict(train=evaluate(train,qs,m),test=evaluate(test,tqs,m))
                        for stage,m in snapshots.items()},
                final_component_mass=soft_masses[-1]["component_mass"],
                illustration_test_index=sample,elapsed_seconds=time.perf_counter()-started,
                test_monitoring="Reported at every fixed iteration; never used to stop, select checkpoints or change parameters",
                parameter_count=3+6*2+6*2+2,
                parameter_count_breakdown={"mixture_weights":3,"means":12,"diagonal_variances":12,
                                           "self_vs_next_probabilities":2,"fixed_pi":0})
    save_json("training.json",result)
    return result

# %% Figures are redrawn from saved numeric files, without retraining
def load_json(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))

def covariance_ellipse(ax,mu,cov,color,label):
    vals,vec=np.linalg.eigh(cov);order=vals.argsort()[::-1]
    vals=vals[order];vec=vec[:,order]
    theta=np.degrees(np.arctan2(vec[1,0],vec[0,0]))
    ax.add_patch(Ellipse(mu,2*np.sqrt(vals[0]),2*np.sqrt(vals[1]),angle=theta,
                         fill=False,lw=2,edgecolor=color,label=label))
    ax.scatter(*mu,c=color,s=80,marker="x")

def make_figures():
    d=load_json("discrete.json");m=load_json("moments.json");v=load_json("vq.json")
    tr=load_json("training.json");trace=load_json("training-trace.json")
    illustration=load_json("illustration.json");models=load_json("models.json")
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for s in range(2):
        ax[0].plot(range(1,5),np.array(d["gamma"])[:,s],marker="o",
                   label=f"state {s+1}",color=COLORS[s])
    ax[0].set(xlabel="Frame",ylabel="Posterior responsibility",ylim=(0,1),xticks=range(1,5))
    ax[0].legend();ax[0].set_title("Each frame contributes one unit")
    mat=np.array(d["expected_transitions"]);im=ax[1].imshow(mat,cmap="Blues",vmin=0,vmax=mat.max())
    for i,j in product(range(2),repeat=2):
        ax[1].text(j,i,f"{mat[i,j]:.6f}",ha="center",va="center",
                   color="white" if mat[i,j]>.70*mat.max() else "#162b38")
    ax[1].set(xticks=[0,1],xticklabels=["to 1","to 2"],yticks=[0,1],yticklabels=["from 1","from 2"])
    ax[1].set_title("Expected transitions: total = 3")
    fig.tight_layout();save_plot(fig,"01-expected-counts")
    fig,ax=plt.subplots(1,2,figsize=(11,4.5))
    X=np.array(m["points"]);r=np.array(m["responsibility"])
    ax[0].scatter(X[:,0],X[:,1],s=400*r,c="#556979")
    for p,w in zip(X,r): ax[0].annotate(f"weight {w:.1f}",p,xytext=(6,6),textcoords="offset points")
    covariance_ellipse(ax[0],m["new_mean"],m["covariance_new_mean"],COLORS[0],"new mean / joint M-step")
    covariance_ellipse(ax[0],m["new_mean"],m["covariance_old_mean"],COLORS[1],"new mean / old-centred covariance")
    ax[0].set(xlim=(-.7,2.8),ylim=(-1,2.7),xlabel="Feature 1",ylabel="Feature 2",aspect="equal")
    ax[0].legend(fontsize=8,loc="upper right");ax[0].set_title("Two covariance choices")
    keys=list(m["Q"]);labels=["old","cov first","then mean","joint M-step"]
    bars=ax[1].bar(labels,[m["Q"][k] for k in keys],color=["#a7b4bd",COLORS[1],COLORS[1],COLORS[0]])
    ax[1].set(ylabel="Weighted complete-data log likelihood Q")
    for b in bars: ax[1].text(b.get_x()+b.get_width()/2,b.get_height()-.08,
                            f"{b.get_height():.4f}",ha="center",va="top",fontsize=9)
    ax[1].set_title("Each conditional update increases Q")
    fig.tight_layout();save_plot(fig,"02-weighted-covariance")
    data=np.load(OUT/"vq-data.npz");test=data["test"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharex=True,sharey=True)
    for ax,(name,res) in zip(axes,v["methods"].items()):
        c=np.array(res["centers"]);lab,_=nearest(test,c)
        ax.scatter(test[:,0],test[:,1],c=lab,cmap="tab10",s=8,alpha=.45)
        ax.scatter(c[:,0],c[:,1],c="black",marker="X",s=115,edgecolors="white")
        ax.set(xlabel="Sample 1",ylabel="Sample 2",aspect="equal",xlim=(-3.6,3.6),ylim=(-3.6,3.6))
        ax.set_title(f"{name.replace('_',' ')}\ntest squared error / vector = {res['test_distortion']:.4f}")
    fig.suptitle("Four codewords in both methods: 2 bits per vector")
    fig.tight_layout();save_plot(fig,"03-vq-same-budget")
    split=v["split_direction"];corner=np.array(split["points"])
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True)
    for ax,orientation in zip(axes,["horizontal","vertical"]):
        c=np.array(split[orientation+"_centers"]);lab,_=nearest(corner,c)
        ax.scatter(corner[:,0],corner[:,1],c=lab,cmap="Set1",s=100)
        ax.scatter(c[:,0],c[:,1],marker="X",s=150,c="black")
        for p,k in zip(corner,lab): ax.plot([p[0],c[k,0]],[p[1],c[k,1]],c="#a0a0a0",ls="--")
        ax.set(xlim=(-3,3),ylim=(-2,2),aspect="equal",xticks=[-2,0,2],yticks=[-1,0,1])
        ax.set_title(f"{orientation} split: SSE = {split[orientation+'_sse']:.0f}")
    fig.suptitle("Same four observations; two stable two-centre solutions")
    fig.tight_layout();save_plot(fig,"04-split-direction")
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.6))
    steps=np.arange(len(trace))
    for split,style,color in [("train","-",COLORS[0]),("test","--",COLORS[1])]:
        axes[0,0].plot(steps,[r[split]["per_frame_log_likelihood"] for r in trace],
                     style,color=color,label=split)
        axes[0,1].plot(steps,[r[split]["state_accuracy"]*100 for r in trace],
                     style,color=color,label=split)
    for ax in axes[0]:
        ax.axvline(HARD_ITERATIONS+.5,color="#7e878d",ls=":",lw=1)
        ax.set_xlabel("Update (0 = uniform initialization)")
        ax.axvspan(0,HARD_ITERATIONS+.5,color="#d77a20",alpha=.06)
        ax.legend()
    axes[0,0].set(ylabel="Log likelihood per frame",title="Fit to observations")
    axes[0,1].set(ylabel="Viterbi state accuracy (%)",title="Hidden truth: evaluation only")
    soft=trace[HARD_ITERATIONS:]
    x=np.arange(len(soft))
    base=soft[0]["train"]["log_likelihood"]
    axes[1,0].plot(x,[r["train"]["log_likelihood"]-base for r in soft],
                   color=COLORS[0],marker=".",markersize=5)
    axes[1,0].set(xlabel="Baum–Welch update",ylabel="Train log-likelihood gain",
                  title="Soft updates: train gain stays nonnegative")
    test_y=[r["test"]["per_frame_log_likelihood"] for r in soft]
    axes[1,1].plot(x,test_y,color=COLORS[1],marker=".",markersize=5)
    axes[1,1].scatter([int(np.argmax(test_y))],[max(test_y)],c="black",s=45,zorder=4)
    axes[1,1].set(xlabel="Baum–Welch update",ylabel="Test log likelihood / frame",
                  title=f"Test peak occurs at update {int(np.argmax(test_y))}")
    axes[1,1].ticklabel_format(useOffset=False,style="plain",axis="y")
    fig.suptitle(f"{HARD_ITERATIONS} segmental updates, then {SOFT_ITERATIONS} Baum–Welch updates")
    fig.tight_layout();save_plot(fig,"05-training")
    X=np.array(illustration["X"]);truth=np.array(illustration["true_states"])
    rows=[truth]+[np.array(illustration["stages"][k]["path"])
                 for k in ["uniform","segmental","baum_welch"]]
    fig,axes=plt.subplots(2,1,figsize=(11,5.5),gridspec_kw={"height_ratios":[1,1.5]})
    axes[0].plot(np.arange(1,len(X)+1),X[:,0],label="feature 1",color=COLORS[0])
    axes[0].plot(np.arange(1,len(X)+1),X[:,1],label="feature 2",color=COLORS[1])
    axes[0].legend(ncol=2,loc="upper right");axes[0].set(xlim=(.5,len(X)+.5),ylabel="Value")
    from matplotlib.colors import ListedColormap
    axes[1].imshow(rows,aspect="auto",interpolation="nearest",cmap=ListedColormap(COLORS),
                    vmin=0,vmax=2,extent=(.5,len(X)+.5,3.5,-.5))
    axes[1].set(yticks=range(4),yticklabels=["true state","uniform","segmental","Baum–Welch"],
                xlabel="Frame",xticks=np.arange(1,len(X)+1,2))
    fig.suptitle(f"Test sequence {illustration['test_index']}: selected by largest initial state error")
    fig.tight_layout();save_plot(fig,"06-realignment")
    uncertain=load_json("uncertain-illustration.json")
    fig,axes=plt.subplots(1,3,figsize=(13,4.1),sharey=True)
    for ax,stage in zip(axes,["uniform","segmental","baum_welch"]):
        g=np.array(uncertain["stages"][stage]["gamma"])
        ax.stackplot(np.arange(1,len(g)+1),g.T,colors=COLORS,labels=["state 1","state 2","state 3"])
        ax.set(xlim=(1,len(g)),ylim=(0,1),xlabel="Frame",title=stage.replace("_"," "))
    axes[0].set_ylabel("Posterior responsibility")
    axes[-1].legend(loc="lower right",fontsize=8)
    fig.suptitle(f"Test {uncertain['test_index']}: largest final single-frame posterior entropy")
    fig.tight_layout();save_plot(fig,"07-responsibilities")
    packed=np.load(OUT/"hmm-data.npz")
    trainX=packed["train_X"];trainQ=packed["train_states"]
    fig,axes=plt.subplots(1,3,figsize=(13,4.1),sharex=True,sharey=True)
    for ax,stage in zip(axes,["uniform","segmental","baum_welch"]):
        ax.scatter(trainX[::4,0],trainX[::4,1],c=trainQ[::4],cmap=ListedColormap(COLORS),
                   s=5,alpha=.23,vmin=0,vmax=2)
        model=models[stage]
        for s in range(3):
            for k in range(2):
                covariance_ellipse(ax,np.array(model["mu"][s][k]),
                    np.diag(model["var"][s][k]),COLORS[s],None)
        ax.set(title=stage.replace("_"," "),xlabel="Feature 1",aspect="equal",
               xlim=(-5,5),ylim=(-3.5,4))
    axes[0].set_ylabel("Feature 2")
    fig.suptitle("Six learned Gaussian components (one standard-deviation ellipses)")
    fig.tight_layout();save_plot(fig,"08-learned-components")
    return [f"assets/diagrams/hmm-estimation-ocw2016/{p.name}" for p in sorted(FIG.glob("*.png"))]

def run_all():
    d=discrete_demo();m=moments_demo();v=vq_demo();t=train_demo();plots=make_figures()
    result=dict(discrete=d,moments=m,vq=v,training=t,plots=plots,
                implementation="NumPy float64; no hidden-state labels used for training",
                lesson="hmm-estimation-ocw2016")
    save_json("results.json",result)
    print(json.dumps(plain(dict(discrete_probability=d["probability"],
                 discrete_after=d["updated_probability"],training=t["stages"],
                 plots=len(plots))),ensure_ascii=False,indent=2))
    return result

if __name__ == "__main__":
    run_all()
