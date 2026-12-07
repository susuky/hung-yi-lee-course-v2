"""Finite graphical models and single-site Gibbs updates for MLDS 2015 MRF v6.
All indices are zero based in code. Displayed lecture variables y1..y4 use +1.
States use lexicographic (-1,+1) order. U < P(+1) selects +1.
"""
from __future__ import annotations
import itertools, math
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

STATE_VALUES=(-1,1)

def states(n):
    return np.asarray(list(itertools.product(STATE_VALUES,repeat=int(n))),dtype=np.int64)

def first_maximum(values,atol=1e-12):
    a=np.asarray(values,dtype=float)
    return int(np.flatnonzero(a>=a.max()-atol)[0])

def probabilities(scores,beta=1.0):
    z=float(logsumexp(float(beta)*np.asarray(scores,dtype=float)))
    return np.exp(float(beta)*np.asarray(scores,dtype=float)-z),z

def grid_edges(height,width):
    return [(r*width+c,(r+1)*width+c) for r in range(height-1) for c in range(width)]+[(r*width+c,r*width+c+1) for r in range(height) for c in range(width-1)]

def spin_features(x,y,edges):
    x=np.asarray(x);y=np.asarray(y)
    return np.asarray([np.sum(x*y),sum(y[i]*y[j] for i,j in edges)],dtype=float)

def spin_terms(x,y,a,b,edges):
    x=np.asarray(x,dtype=int);y=np.asarray(y,dtype=int)
    unary=float(a)*x*y
    pair=np.asarray([float(b)*y[i]*y[j] for i,j in edges],dtype=float)
    return dict(unary=unary,pair=pair,total=float(unary.sum()+pair.sum()))

def spin_distribution(x,a=.1,b=.5,edges=None,beta=1.0):
    x=np.asarray(x,dtype=int)
    edges=grid_edges(2,2) if edges is None else list(map(tuple,edges))
    S=states(len(x))
    features=np.asarray([spin_features(x,y,edges) for y in S])
    scores=features@np.asarray([a,b],dtype=float)
    p,z=probabilities(scores,beta)
    return dict(states=S,features=features,scores=scores,probabilities=p,log_partition=z,partition=math.exp(z),map_index=first_maximum(scores),map_state=S[first_maximum(scores)],mean_spins=p@S)

def conditional_rows(S,scores,beta=1.0):
    S=np.asarray(S,dtype=int);scores=np.asarray(scores,dtype=float)
    lookup={tuple(y):k for k,y in enumerate(S)};rows=[]
    for k,y in enumerate(S):
        for i in range(S.shape[1]):
            ym=y.copy();yp=y.copy();ym[i]=-1;yp[i]=1
            km,kp=lookup[tuple(ym)],lookup[tuple(yp)]
            p,z=probabilities([scores[km],scores[kp]],beta)
            rows.append(dict(state_index=k,coordinate=i,state=y.copy(),minus_index=km,plus_index=kp,scores=np.asarray([scores[km],scores[kp]]),probabilities=p,p_plus=float(p[1]),local_log_normalizer=z))
    return rows

def site_kernels(S,scores,beta=1.0):
    S=np.asarray(S,dtype=int);K=np.zeros((S.shape[1],len(S),len(S)))
    for row in conditional_rows(S,scores,beta):
        K[row['coordinate'],row['state_index'],row['minus_index']]=row['probabilities'][0]
        K[row['coordinate'],row['state_index'],row['plus_index']]=row['probabilities'][1]
    return K

def sweep_kernel(site,order=None):
    order=range(len(site)) if order is None else order
    K=np.eye(site.shape[1])
    for i in order:K=K@site[i]
    return K

def parallel_kernel(S,scores,beta=1.0):
    S=np.asarray(S,dtype=int);p=np.asarray([r['p_plus'] for r in conditional_rows(S,scores,beta)]).reshape(len(S),-1)
    return np.asarray([np.prod(np.where(y[None,:]==1,p,1-p),axis=1) for y in S]).T

def stationary_from_kernel(K):
    K=np.asarray(K,dtype=float);A=K.T-np.eye(len(K));A[-1]=1
    b=np.zeros(len(K));b[-1]=1
    return np.linalg.solve(A,b)

def gibbs_trace(S,scores,initial,uniforms,beta=1.0,order=None,x=None,a=None,b=None,edges=None):
    S=np.asarray(S,dtype=int);scores=np.asarray(scores,dtype=float)
    n=S.shape[1];order=list(range(n)) if order is None else list(order)
    U=np.asarray(uniforms,dtype=float).reshape(-1,len(order))
    lookup={tuple(y):k for k,y in enumerate(S)};current=np.asarray(initial,dtype=int).copy()
    trace=[];saved=[]
    for sweep,us in enumerate(U):
        for j,(i,u) in enumerate(zip(order,us)):
            before=current.copy();ym=current.copy();yp=current.copy();ym[i]=-1;yp[i]=1
            km,kp=lookup[tuple(ym)],lookup[tuple(yp)]
            cb=float(beta[sweep]) if np.ndim(beta) else float(beta)
            ps,_=probabilities([scores[km],scores[kp]],cb)
            current[i]=1 if u<ps[1] else -1
            r=dict(sweep=sweep+1,update=j+1,coordinate=i,before=before,candidates=np.asarray([ym,yp]),scores=np.asarray([scores[km],scores[kp]]),beta=cb,probabilities=ps,uniform=float(u),chosen=int(current[i]),after=current.copy(),state_index=lookup[tuple(current)])
            if x is not None:
                r['candidate_terms']=[spin_terms(x,y,a,b,edges) for y in [ym,yp]]
                r['local_field']=float(a*x[i]+b*sum(before[jj if ii==i else ii] for ii,jj in edges if i in (ii,jj)))
            trace.append(r)
        saved.append(current.copy())
    return dict(initial=np.asarray(initial,dtype=int),uniforms=U,order=order,trace=trace,samples=np.asarray(saved,dtype=int))

def metropolis_kernel(S,scores,beta=1.0):
    S=np.asarray(S,dtype=int);scores=np.asarray(scores,dtype=float);lookup={tuple(y):k for k,y in enumerate(S)};n=S.shape[1];K=np.zeros((len(S),len(S)));rows=[]
    for k,y in enumerate(S):
        for i in range(n):
            other=y.copy();other[i]*=-1;j=lookup[tuple(other)]
            accept=math.exp(min(0,float(beta)*(scores[j]-scores[k])))
            K[k,j]+=accept/n;K[k,k]+=(1-accept)/n
            rows.append(dict(state_index=k,coordinate=i,proposed_index=j,score_difference=float(scores[j]-scores[k]),acceptance=accept))
    return dict(kernel=K,proposals=rows)

def onehot_features(x,y):
    # a table order (+++),(++-),(+-+),(+--),(-++),(-+-),(--+),(---).
    # b table order (++),(+-),(-+),(--).
    x=np.asarray(x,dtype=int);y=np.asarray(y,dtype=int)
    ia=(0 if x[0]==1 else 4)+(0 if x[1]==1 else 2)+(0 if y[0]==1 else 1)
    ib=(0 if y[0]==1 else 2)+(0 if y[1]==1 else 1)
    v=np.zeros(12);v[ia]=1;v[8+ib]=1
    return v

def mean_nll(phi,gold_indices,w,l2=0.0):
    phi=np.asarray(phi,dtype=float);w=np.asarray(w,dtype=float)
    sc=np.einsum('nkd,d->nk',phi,w)
    lz=logsumexp(sc,axis=1);p=np.exp(sc-lz[:,None])
    gold=np.asarray(gold_indices,dtype=int);n=len(phi)
    expected=np.einsum('nk,nkd->nd',p,phi);gf=phi[np.arange(n),gold]
    grad=np.mean(expected-gf,axis=0)+float(l2)*w
    H=sum((phi[i].T*p[i])@phi[i]-np.outer(expected[i],expected[i]) for i in range(n))/n+float(l2)*np.eye(len(w))
    losses=lz-sc[np.arange(n),gold]
    return dict(scores=sc,probabilities=p,log_partitions=lz,nll_each=losses,nll=float(losses.mean()),objective=float(losses.mean()+l2*np.dot(w,w)/2),expected_features=expected,gold_features=gf,gradient=grad,hessian=H)

def structural_svm(phi,gold_indices,losses,C):
    phi=np.asarray(phi,dtype=float);gold=np.asarray(gold_indices,dtype=int);losses=np.asarray(losses,dtype=float)
    n,k,d=phi.shape;A=(phi[np.arange(n),gold,None,:]-phi).reshape(-1,d);b=losses.reshape(-1);owners=np.repeat(np.arange(n),k)
    cap=float(C)/n
    H=A@A.T
    cons={'type':'ineq','fun':lambda alpha:cap-np.bincount(owners,weights=alpha,minlength=n),'jac':lambda alpha:-np.equal.outer(np.arange(n),owners).astype(float)}
    sol=minimize(lambda alpha:.5*alpha@H@alpha-b@alpha,np.zeros(len(b)),jac=lambda alpha:H@alpha-b,bounds=[(0,None)]*len(b),constraints=cons,method='SLSQP',options={'ftol':1e-13,'maxiter':3000})
    alpha=sol.x;w=A.T@alpha;viol=b-A@w;xi=np.asarray([max(0,float(viol[owners==i].max())) for i in range(n)])
    margin=A@w+xi[owners]-b
    primal=.5*w@w+cap*xi.sum();dual=b@alpha-.5*w@w
    return dict(A=A,b=b,owners=owners,C=float(C),cap_per_example=cap,alpha=alpha,w=w,slack=xi,margin_residuals=margin,primal=float(primal),dual=float(dual),gap=float(primal-dual),stationarity=float(np.max(np.abs(w-A.T@alpha))),complementarity=float(np.max(np.abs(alpha*margin))),slack_complementarity=float(np.max(np.abs((cap-np.bincount(owners,weights=alpha,minlength=n))*xi))),solver_success=bool(sol.success),solver_message=str(sol.message),constraint_labels=[dict(example=i,candidate=j) for i in range(n) for j in range(k)])

def pseudolikelihood_spin(xs,ys,w,edges):
    xs=np.asarray(xs);ys=np.asarray(ys);w=np.asarray(w,dtype=float)
    rows=[];grad=np.zeros(2);H=np.zeros((2,2));loss=0.
    for ex,(x,y) in enumerate(zip(xs,ys)):
        for i in range(len(y)):
            ym=y.copy();yp=y.copy();ym[i]=-1;yp[i]=1
            phi=np.asarray([spin_features(x,q,edges) for q in [ym,yp]])
            z=phi@w;p,lz=probabilities(z);gi=0 if y[i]==-1 else 1;mu=p@phi
            ell=lz-z[gi];g=mu-phi[gi];h=(phi.T*p)@phi-np.outer(mu,mu)
            loss+=ell;grad+=g;H+=h
            rows.append(dict(example=ex,coordinate=i,features=phi,scores=z,probabilities=p,gold_index=gi,nll=float(ell),gradient=g))
    denom=len(xs)*ys.shape[1]
    return dict(rows=rows,mean_nll=float(loss/denom),gradient=grad/denom,hessian=H/denom,normalization='mean over examples and coordinates')

def nonlocal_ner(unary,transition,links,penalty):
    unary=np.asarray(unary,dtype=float);transition=np.asarray(transition,dtype=float)
    S=states(len(unary));labels=(S+1)//2;rows=[];local=[];nonlocal_terms=[]
    for y in labels:
        u=unary[np.arange(len(y)),y]
        pair=np.asarray([transition[y[i-1],y[i]] for i in range(1,len(y))])
        non=np.asarray([-float(penalty) if y[i]!=y[j] else 0. for i,j in links])
        local.append(float(u.sum()+pair.sum()));nonlocal_terms.append(non)
        rows.append(dict(labels=y,unary=u,pair=pair,nonlocal_terms=non))
    local=np.asarray(local);scores=local+np.asarray(nonlocal_terms).sum(axis=1)
    p,z=probabilities(scores);pl,zl=probabilities(local)
    return dict(states=S,labels=labels,rows=rows,local_scores=local,scores=scores,probabilities=p,local_probabilities=pl,log_partition=z,local_log_partition=zl,local_map_index=first_maximum(local),map_index=first_maximum(scores),marginal_entity=p@labels,local_marginal_entity=pl@labels)

def jsonable(o):
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,np.generic):return o.item()
    if isinstance(o,dict):return {str(k):jsonable(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)):return [jsonable(v) for v in o]
    return o
