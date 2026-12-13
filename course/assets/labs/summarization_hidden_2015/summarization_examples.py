"""Exact small examples for the 2015 Summarization Hidden lecture.
Pair redundancies use i<j. Clusters use half-open [start,end).
All numeric examples carry their original-source or custom-input provenance.
"""
from itertools import product,combinations
from collections import Counter
import math,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,nnls,milp,LinearConstraint,Bounds

def plain(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,(np.integer,np.floating,np.bool_)): return x.item()
    if isinstance(x,dict): return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [plain(v) for v in x]
    return x

def firstmax(v,tol=1e-10):
    a=np.asarray(v,float); return int(np.flatnonzero(a>=a.max()-tol)[0])

def masks(n,lengths=None,budget=None):
    return [list(s) for s in product([0,1],repeat=n) if lengths is None or np.dot(s,lengths)<=budget+1e-12]

def partitions(n,minimum=1,maximum=None):
    maximum=n if maximum is None else int(maximum)
    def rec(start):
        if start==n: yield []
        for end in range(start+minimum,min(n,start+maximum)+1):
            for rest in rec(end): yield [[start,end]]+rest
    return list(rec(0))

def cosine_matrix(topics):
    a=np.asarray(topics,float); norm=np.linalg.norm(a,axis=1)
    return (a@a.T)/(norm[:,None]*norm[None,:])

def score_subset(selected,relevance,similarity,penalty=1):
    selected=list(selected)
    rel=float(sum(relevance[i] for i in selected))
    red=float(sum(similarity[i][j] for i,j in combinations(selected,2)))
    return dict(selected=selected,relevance=rel,redundancy=red,score=rel-penalty*red)

def enumerate_subsets(relevance,similarity,lengths,budget,penalty=1):
    rows=[]
    for s in masks(len(relevance),lengths,budget):
        idx=np.flatnonzero(s).tolist()
        row=score_subset(idx,relevance,similarity,penalty)
        row.update(mask=s,length=int(np.dot(s,lengths)));rows.append(row)
    k=firstmax([r['score'] for r in rows])
    return dict(inputs=dict(relevance=relevance,similarity=similarity,lengths=lengths,budget=budget,penalty=penalty),rows=rows,best_index=k,best=rows[k])

def mmr(relevance,similarity,alpha=.7,limit=3):
    selected=[];trace=[];n=len(relevance)
    for t in range(min(limit,n)):
        rows=[]
        for i in range(n):
            if i in selected:continue
            red=max([similarity[i][j] for j in selected],default=0)
            rows.append(dict(candidate=i,relevance=relevance[i],maximum_similarity=red,score=alpha*relevance[i]-(1-alpha)*red))
        winner=rows[firstmax([r['score'] for r in rows])]['candidate']
        trace.append(dict(selected_before=list(selected),candidates=rows,winner=winner))
        selected.append(winner)
    return dict(trace=trace,selection_order=selected,document_order=sorted(selected))

def greedy(relevance,similarity,lengths,budget,penalty=1):
    selected=[];trace=[]
    while True:
        candidates=[]
        for i in range(len(relevance)):
            if i not in selected and sum(lengths[j] for j in selected)+lengths[i]<=budget:
                row=score_subset(selected+[i],relevance,similarity,penalty);row['candidate']=i
                row['marginal_gain']=row['score']-score_subset(selected,relevance,similarity,penalty)['score']
                candidates.append(row)
        if not candidates:break
        r=candidates[firstmax([r['score'] for r in candidates])]
        trace.append(dict(selected_before=list(selected),candidates=candidates,winner=r['candidate']))
        selected.append(r['candidate'])
    return dict(trace=trace,final=score_subset(selected,relevance,similarity,penalty),document_order=sorted(selected))

def prefix_dp(relevance,similarity,lengths,budget,penalty=1):
    # Exactly one retained set per prefix/EXACT length, unreachable cells stay None.
    n=len(relevance);S=[[None]*(budget+1) for _ in range(n+1)];S[0][0]=[]
    trace=[]
    for i in range(1,n+1):
        for k in range(budget+1):
            opts=[]
            if S[i-1][k] is not None: opts.append(('skip',S[i-1][k]))
            l=lengths[i-1]
            if k>=l and S[i-1][k-l] is not None: opts.append(('take',S[i-1][k-l]+[i-1]))
            if not opts: continue
            values=[score_subset(s,relevance,similarity,penalty)['score'] for _,s in opts]
            win=firstmax(values);S[i][k]=list(opts[win][1])
            trace.append(dict(prefix=i,length=k,options=[dict(action=a,selected=s,score=v) for (a,s),v in zip(opts,values)],selected=S[i][k],score=values[win]))
    final=[dict(length=k,**score_subset(s,relevance,similarity,penalty)) for k,s in enumerate(S[n]) if s is not None]
    best=final[firstmax([r['score'] for r in final])]
    return dict(table=S,trace=trace,final=final,best=best)

def ilp(relevance,similarity,lengths,budget,penalty=1):
    n=len(relevance);pairs=list(combinations(range(n),2));m=n+len(pairs)
    c=np.r_[relevance,[-penalty*similarity[i][j] for i,j in pairs]]
    A=[np.r_[lengths,np.zeros(len(pairs))]];upper=[budget]
    for k,(i,j) in enumerate(pairs):
        a=np.zeros(m);a[n+k]=1;a[i]=-1;A.append(a);upper.append(0)
        a=np.zeros(m);a[n+k]=1;a[j]=-1;A.append(a);upper.append(0)
        a=np.zeros(m);a[i]=a[j]=1;a[n+k]=-1;A.append(a);upper.append(1)
    A=np.array(A);upper=np.array(upper,float)
    sol=milp(-c,integrality=np.ones(m),bounds=Bounds(np.zeros(m),np.ones(m)),constraints=LinearConstraint(A,-np.inf,upper))
    if not sol.success:raise RuntimeError(sol.message)
    x=np.rint(sol.x).astype(int)
    return dict(variable_names=[f's{i}' for i in range(n)]+[f'p{i}{j}' for i,j in pairs],objective_coefficients=c,inequality_matrix=A,upper_bounds=upper,solution=x,score=float(c@x),left_sides=A@x,slacks=upper-A@x,message=sol.message)

def cluster_features(s,H,topics):
    s=np.array(s,int);sim=cosine_matrix(topics);dv=np.mean(np.array(topics),axis=0);dn=np.linalg.norm(dv)
    docsim=np.array(topics)@dv/(np.linalg.norm(topics,axis=1)*dn)
    rows=[]
    for b,e in H:
        v=s[b:e];pairs=list(combinations(range(b,e),2));allsel=int(np.all(v==1));none=int(np.all(v==0))
        consecutive=sum(int(s[i]==1 and ((i>b and s[i-1]==1) or (i+1<e and s[i+1]==1))) for i in range(b,e))
        row=dict(interval=[b,e],selected=int(v.sum()),size=e-b,purity=float(max(v.mean(),1-v.mean())),
                 inclusion=[allsel,none,consecutive],
                 quality=[float(np.mean([sim[i,j] for i,j in pairs])) if pairs else 0.0,float(docsim[b:e].mean())],
                 pair_indices=pairs,pair_similarities=[float(sim[i,j]) for i,j in pairs])
        rows.append(row)
    return dict(rows=rows,purity_sum=sum(r['purity'] for r in rows),inclusion_sum=np.sum([r['inclusion'] for r in rows],axis=0),quality_sum=np.sum([r['quality'] for r in rows],axis=0),similarities=sim,document_similarities=docsim)

def joint_features(doc,s,H=None):
    a=np.array(s,float);f0=a@np.array(doc['sentence_features'],float)
    sim=cosine_matrix(doc['topics']);red=sum(sim[i,j] for i,j in combinations(np.flatnonzero(a),2))
    base=np.r_[f0,-red]
    if H is None:return base
    c=cluster_features(s,H,doc['topics'])
    return np.r_[base,c['inclusion_sum'],c['quality_sum']]

def lcs(a,b):
    t=np.zeros((len(a)+1,len(b)+1),int)
    for i,x in enumerate(a,1):
        for j,y in enumerate(b,1): t[i,j]=t[i-1,j-1]+1 if x==y else max(t[i-1,j],t[i,j-1])
    i,j=len(a),len(b);pairs=[]
    while i and j:
        if a[i-1]==b[j-1]:pairs.append([i-1,j-1]);i-=1;j-=1
        elif t[i-1,j]>=t[i,j-1]:i-=1
        else:j-=1
    return dict(table=t,length=int(t[-1,-1]),matches=pairs[::-1])

def prf(overlap,candidate_count,reference_count,beta=1):
    p=overlap/candidate_count if candidate_count else 0.;r=overlap/reference_count if reference_count else 0.
    f=(1+beta*beta)*p*r/(r+beta*beta*p) if p+r else 0.
    return dict(overlap=overlap,candidate_count=candidate_count,reference_count=reference_count,precision=p,recall=r,f=f)

def ngram_score(candidate,reference,n=1):
    c=Counter(tuple(candidate[i:i+n]) for i in range(len(candidate)-n+1));r=Counter(tuple(reference[i:i+n]) for i in range(len(reference)-n+1))
    items=sorted(c.keys()|r.keys());over=sum(min(c[k],r[k]) for k in items)
    return dict(**prf(over,sum(c.values()),sum(r.values())),counts=[dict(ngram=k,candidate=c[k],reference=r[k],clipped=min(c[k],r[k])) for k in items])

def summary_tokens(doc,s):
    return [t for i,on in enumerate(s) if on for t in doc['tokens'][i]]

def candidates(doc,latent=True,minimum=1,maximum=None):
    H=partitions(len(doc['tokens']),minimum,maximum) if latent else [None]
    rows=[]
    gold=summary_tokens(doc,doc['gold'])
    for s in masks(len(doc['tokens']),doc['lengths'],doc['budget']):
        loss=1-ngram_score(summary_tokens(doc,s),gold)['f']
        for h in H:
            rows.append(dict(mask=s,partition=h,phi=joint_features(doc,s,h),loss=loss))
    return rows

def solve_qp(rows_by_doc,gold_phi,C=2.0):
    """Primal 0.5||w||^2+C/n sum xi; enumerate ALL linear constraints."""
    n=len(rows_by_doc);d=len(gold_phi[0]);D=[];loss=[];owners=[]
    for i,rows in enumerate(rows_by_doc):
        for r in rows:
            D.append(gold_phi[i]-r['phi']);loss.append(r['loss']);owners.append(i)
    D=np.array(D);loss=np.array(loss);owners=np.array(owners)
    B=np.eye(n)[owners];A=np.c_[D,B]
    obj=lambda z:.5*z[:d]@z[:d]+C/n*z[d:].sum()
    grad=lambda z:np.r_[z[:d],np.full(n,C/n)]
    z0=np.r_[np.zeros(d),[max(r['loss'] for r in rs) for rs in rows_by_doc]]
    sol=minimize(obj,z0,jac=grad,method='SLSQP',bounds=[(None,None)]*d+[(0,None)]*n,
                 constraints={'type':'ineq','fun':lambda z:A@z-loss,'jac':lambda z:A},
                 options={'ftol':1e-12,'maxiter':2000})
    if not sol.success:raise RuntimeError(sol.message)
    z=sol.x;slack=A@z-loss
    # KKT multipliers recovered from active constraints plus xi>=0.
    active=np.flatnonzero(slack<2e-7);zero=np.flatnonzero(z[d:]<2e-7)
    M=np.c_[A[active].T,np.eye(d+n)[:,d+zero]]
    mult,res=nnls(M,grad(z),maxiter=max(10000,10*M.shape[1]))
    alpha=np.zeros(len(loss));alpha[active]=mult[:len(active)]
    raw_residual=float(np.linalg.norm(M@mult-grad(z)))
    # Enforce the explicit dual budgets sum_{constraints of i} alpha <= C/n.
    for i in range(n):
        ii=owners==i;total=float(alpha[ii].sum())
        if total>C/n: alpha[ii]*=(C/n)/total
    sums=np.bincount(owners,weights=alpha,minlength=n);beta=np.maximum(C/n-sums,0)
    dual=float(alpha@loss-.5*np.linalg.norm(D.T@alpha)**2)
    stationarity=float(np.linalg.norm(np.r_[z[:d]-D.T@alpha,np.full(n,C/n)-sums-beta]))
    complementarity=float(max(np.max(np.abs(alpha*slack)),np.max(np.abs(beta*z[d:]))))
    return dict(weights=z[:d],xi=z[d:],objective=float(obj(z)),dual_objective=dual,duality_gap=float(obj(z)-dual),
                kkt_stationarity_residual=stationarity,nnls_stationarity_residual=raw_residual,
                dual_owner_sums=sums,dual_slack_multipliers=beta,complementarity_residual=complementarity,
                minimum_constraint_slack=float(slack.min()),
                constraint_differences=D,constraint_losses=loss,constraint_owners=owners,constraint_slacks=slack,
                multipliers=alpha,active_constraints=active,solver_iterations=sol.nit,success=bool(sol.success))

def latent_objective(rows_by_doc,w,C=2.0):
    losses=[];hgold=[];pred=[];lossaug=[]
    for rows in rows_by_doc:
        f=np.array([r['phi']@w for r in rows]);delta=np.array([r['loss'] for r in rows])
        goldidx=[k for k,r in enumerate(rows) if r['gold']]
        g=goldidx[firstmax(f[goldidx])];a=firstmax(f+delta);p=firstmax(f)
        losses.append(float(f[a]+delta[a]-f[g]));hgold.append(g);pred.append(p);lossaug.append(a)
    return dict(objective=float(.5*w@w+C/len(rows_by_doc)*sum(losses)),regularizer=float(.5*w@w),
                losses=losses,gold_indices=hgold,predicted_indices=pred,loss_augmented_indices=lossaug)

def train_latent(docs,C=2.0,initial=None,max_rounds=12,latent=True,minimum=1,maximum=None):
    rr=[]
    for doc in docs:
        r=candidates(doc,latent,minimum,maximum)
        for row in r: row['gold']=row['mask']==doc['gold']
        rr.append(r)
    dim=len(rr[0][0]['phi']);w=np.zeros(dim) if initial is None else np.array(initial,float)
    trace=[]
    for iteration in range(max_rounds):
        before=latent_objective(rr,w,C)
        gold_phi=[r[j]['phi'] for r,j in zip(rr,before['gold_indices'])]
        qp=solve_qp(rr,gold_phi,C);new=qp['weights'];after=latent_objective(rr,new,C)
        frozen_losses=[]
        for r,g in zip(rr,gold_phi):
            frozen_losses.append(float(max(x['loss']+new@x['phi'] for x in r)-new@g))
        qafter=float(.5*new@new+C/len(rr)*sum(frozen_losses))
        trace.append(dict(round=iteration+1,weights_before=w,latent_before=before,qp=qp,
                          upper_bound_after=qafter,latent_after=after))
        w=new
        if before['gold_indices']==after['gold_indices']:break
    return dict(C=C,initial_weights=np.zeros(dim) if initial is None else np.array(initial),latent=latent,
                minimum_cluster_length=minimum,maximum_cluster_length=maximum,candidates=rr,trace=trace,weights=w,
                final=latent_objective(rr,w,C),rounds=len(trace))

def predict(doc,w,latent=True,minimum=1,maximum=None):
    rows=candidates(doc,latent,minimum,maximum);scores=np.array([r['phi']@w for r in rows]);k=firstmax(scores)
    r=rows[k];reference=summary_tokens(doc,doc['gold']);candidate=summary_tokens(doc,r['mask'])
    r1=ngram_score(candidate,reference,1);r2=ngram_score(candidate,reference,2);l=lcs(candidate,reference)
    return dict(candidate_index=k,mask=r['mask'],partition=r['partition'],score=float(scores[k]),scores=scores,
                rouge1=r1,rouge2=r2,rougeL=prf(l['length'],len(candidate),len(reference)),
                exact_mask=r['mask']==doc['gold'],selected_text=[' '.join(doc['tokens'][i]) for i,x in enumerate(r['mask']) if x])

def write_json(path,data):
    Path(path).parent.mkdir(parents=True,exist_ok=True);Path(path).write_text(json.dumps(plain(data),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
