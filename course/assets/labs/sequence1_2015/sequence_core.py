"""Sequence (1), NTU MLDS Spring 2015: explicit NumPy reference routines.
Indices are zero based. Pairwise matrices use [previous_label, current_label].
Weights flatten emission[label,feature], transition[previous,current], start, end.
"""
from __future__ import annotations
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, nnls

def logsumexp(a, axis=None):
    a=np.asarray(a,dtype=np.float64)
    m=np.max(a,axis=axis,keepdims=True)
    finite=np.isfinite(m)
    safe=np.where(finite,m,0.0)
    with np.errstate(divide='ignore',invalid='ignore'):
        z=safe+np.log(np.exp(a-safe).sum(axis=axis,keepdims=True))
    z=np.where(finite,z,m)
    if axis is None:return float(z.squeeze())
    return np.squeeze(z,axis=axis)

def softmax(a,axis=-1):
    a=np.asarray(a,dtype=np.float64)
    return np.exp(a-np.expand_dims(logsumexp(a,axis),axis))

def onehot(ids,size):
    return np.eye(size,dtype=np.float64)[np.asarray(ids,dtype=int)]

def unpack(w,k,f):
    w=np.asarray(w,dtype=np.float64);n=k*f;m=n+k*k
    assert w.shape==(m+2*k,)
    return w[:n].reshape(k,f),w[n:m].reshape(k,k),w[m:m+k],w[m+k:]

def pack(emission,transition,start,end):
    return np.concatenate([np.asarray(x,dtype=np.float64).ravel()
                           for x in [emission,transition,start,end]])

def feature_map(X,y,k):
    X=np.asarray(X,dtype=np.float64);y=np.asarray(y,dtype=int);f=X.shape[1]
    e=np.zeros((k,f));tr=np.zeros((k,k));st=np.zeros(k);en=np.zeros(k)
    np.add.at(e,y,X)
    np.add.at(tr,(y[:-1],y[1:]),1.0)
    st[y[0]]=1.;en[y[-1]]=1.
    return pack(e,tr,st,en)

def scores_from_weights(X,w,k):
    X=np.asarray(X,dtype=np.float64)
    e,tr,st,en=unpack(w,k,X.shape[1])
    return X@e.T,tr,st,en

def path_score(unary,transition,start,end,path):
    y=np.asarray(path,dtype=int);u=np.asarray(unary)
    return float(start[y[0]]+u[np.arange(len(y)),y].sum()
        +np.asarray(transition)[y[:-1],y[1:]].sum()+end[y[-1]])

def viterbi(unary,transition,start,end):
    u=np.asarray(unary,dtype=np.float64);a=np.asarray(transition,dtype=np.float64)
    n,k=u.shape;d=np.empty_like(u);bp=np.full((n,k),-1,dtype=int)
    d[0]=np.asarray(start)+u[0]
    for t in range(1,n):
        candidates=d[t-1,:,None]+a
        bp[t]=np.argmax(candidates,axis=0)
        d[t]=u[t]+candidates[bp[t],np.arange(k)]
    last=d[-1]+end;j=int(np.argmax(last));y=[j]
    for t in range(n-1,0,-1):j=int(bp[t,j]);y.append(j)
    y=np.asarray(y[::-1])
    return {'path':y,'score':float(last[y[-1]]),'delta':d,'backpointers':bp,
            'final_scores':last,'tie_rule':'lowest predecessor index, then lowest final label'}

def greedy(unary,transition,start,end):
    u=np.asarray(unary);n,k=u.shape;y=[]
    for t in range(n):
        s=(np.asarray(start) if t==0 else np.asarray(transition)[y[-1]])+u[t]
        if t==n-1:s=s+end
        y.append(int(np.argmax(s)))
    return {'path':np.array(y),'score':path_score(u,transition,start,end,y)}

def enumerate_chain(unary,transition,start,end):
    u=np.asarray(unary);paths=np.array(list(product(range(u.shape[1]),repeat=len(u))),dtype=int)
    scores=np.array([path_score(u,transition,start,end,y)for y in paths])
    logZ=logsumexp(scores);p=np.exp(scores-logZ)
    return {'paths':paths,'scores':scores,'logZ':logZ,'probabilities':p,
            'best_index':int(np.argmax(scores))}

def forward_backward(unary,transition,start,end):
    u=np.asarray(unary,dtype=np.float64);a=np.asarray(transition,dtype=np.float64)
    n,k=u.shape;alpha=np.empty_like(u);beta=np.empty_like(u)
    alpha[0]=start+u[0]
    for t in range(1,n):alpha[t]=u[t]+logsumexp(alpha[t-1,:,None]+a,axis=0)
    beta[-1]=end
    for t in range(n-2,-1,-1):beta[t]=logsumexp(a+u[t+1,None,:]+beta[t+1,None,:],axis=1)
    logZ=logsumexp(alpha[-1]+end)
    node=np.exp(alpha+beta-logZ)
    edge=np.empty((n-1,k,k))
    for t in range(n-1):edge[t]=np.exp(alpha[t,:,None]+a+u[t+1,None,:]+beta[t+1,None,:]-logZ)
    return {'alpha':alpha,'beta':beta,'logZ':logZ,'node_marginals':node,'edge_marginals':edge}

def expected_features(X,fb):
    X=np.asarray(X);node=fb['node_marginals'];edge=fb['edge_marginals']
    return pack(node.T@X,edge.sum(axis=0),node[0],node[-1])

def crf_nll_gradient(X,y,w,k,l2=0.0):
    u,a,s,e=scores_from_weights(X,w,k);fb=forward_backward(u,a,s,e)
    observed=feature_map(X,y,k);expected=expected_features(X,fb)
    nll=fb['logZ']-float(np.dot(w,observed))
    return nll+.5*l2*float(np.dot(w,w)),expected-observed+l2*w,fb

def hamming(y,z,mean=False):
    m=float(np.count_nonzero(np.asarray(y)!=np.asarray(z)))
    return m/len(y) if mean else m

def augmented_decode(X,gold,w,k,loss_scale=1.0):
    u,a,s,e=scores_from_weights(X,w,k)
    loss=loss_scale*(np.arange(k)[None,:]!=np.asarray(gold)[:,None])
    out=viterbi(u+loss,a,s,e)
    out['unaugmented_score']=path_score(u,a,s,e,out['path'])
    out['loss']=hamming(gold,out['path'])*loss_scale
    out['loss_augmented_unary']=u+loss
    return out

def structured_hinge(X,y,w,k,l2=0.0,loss_scale=1.0):
    z=augmented_decode(X,y,w,k,loss_scale)
    g=feature_map(X,z['path'],k)-feature_map(X,y,k)
    hinge=float(z['score']-np.dot(w,feature_map(X,y,k)))
    return hinge+.5*l2*float(np.dot(w,w)),g+l2*w,z

def five_point_gradient(fn,w,h=1e-4):
    w=np.asarray(w,dtype=np.float64);out=np.empty_like(w)
    for j in range(w.size):
        d=np.zeros_like(w);d[j]=h
        out[j]=(fn(w-2*d)-8*fn(w-d)+8*fn(w+d)-fn(w+2*d))/(12*h)
    return out

def make_constraints(examples,k,loss_scale=1.0):
    rows=[];records=[]
    for i,(X,y) in enumerate(examples):
        f0=feature_map(X,y,k)
        for z in product(range(k),repeat=len(y)):
            a=f0-feature_map(X,z,k);loss=hamming(y,z)*loss_scale
            rows.append(np.r_[a,np.eye(len(examples))[i]])
            records.append({'example':i,'path':list(z),'loss':loss,'delta_features':a})
    return np.asarray(rows),np.array([r['loss']for r in records]),records

def solve_qp(A,b,d,n,C=1.0,initial=None):
    """min .5 ||w||^2 + (C/n) sum xi, A [w,xi] >= b, xi >= 0."""
    A=np.asarray(A,dtype=float).reshape(-1,d+n);b=np.asarray(b,dtype=float)
    z0=np.zeros(d+n) if initial is None else np.asarray(initial,dtype=float)
    objective=lambda z:.5*float(z[:d]@z[:d])+(C/n)*float(z[d:].sum())
    gradient=lambda z:np.r_[z[:d],np.full(n,C/n)]
    cons=[] if not len(b) else [{'type':'ineq','fun':lambda z:A@z-b,'jac':lambda z:A}]
    res=minimize(objective,z0,jac=gradient,bounds=[(None,None)]*d+[(0.,None)]*n,
        constraints=cons,method='SLSQP',options={'ftol':1e-12,'maxiter':2000})
    if not res.success:raise RuntimeError(res.message)
    z=res.x
    allA=np.concatenate([A,np.c_[np.zeros((n,d)),np.eye(n)]])
    allb=np.r_[b,np.zeros(n)]
    # Solve the final active linear KKT equations to remove optimizer tolerance
    # from the small educational QP tables. The full inequalities remain checked.
    active0=np.flatnonzero(allA@z-allb<1e-6)
    H=np.diag(np.r_[np.ones(d),np.zeros(n)]);linear=np.r_[np.zeros(d),np.full(n,C/n)]
    B=allA[active0]
    KKT=np.block([[H,-B.T],[B,np.zeros((len(B),len(B)))]])
    polished=np.linalg.lstsq(KKT,np.r_[-linear,allb[active0]],rcond=None)[0][:d+n]
    if np.min(allA@polished-allb)>=-1e-9 and objective(polished)<=objective(z)+1e-10:
        z=polished
    residual=A@z-b
    allres=allA@z-allb
    active=np.flatnonzero(allres<1e-7)
    multipliers=np.zeros(len(allA))
    if len(active):multipliers[active]=nnls(allA[active].T,gradient(z),maxiter=10000)[0]
    stationarity=gradient(z)-allA.T@multipliers
    return {'w':z[:d],'xi':z[d:],'z':z,'objective':objective(z),'residuals':residual,
        'active_constraint_indices':active,'multipliers':multipliers,'stationarity':stationarity,
        'max_stationarity_residual':float(np.max(np.abs(stationarity))),
        'max_complementarity_residual':float(np.max(np.abs(multipliers*allres))),
        'minimum_feasibility':float(allres.min()) if len(allres) else 0.,
        'solver':'scipy.optimize SLSQP; analytic Jacobian; final active KKT linear solve','solver_iterations':int(res.nit)}

def cutting_plane(examples,k,C=1.0,tolerance=1e-8,loss_scale=1.0):
    A,b,records=make_constraints(examples,k,loss_scale)
    d=A.shape[1]-len(examples);n=len(examples);working=[];trace=[]
    current=solve_qp(A[working],b[working],d,n,C)
    trace.append({'step':0,'added':None,'working':[],'solution':current})
    for passes in range(100):
        added=False
        for i,(X,y) in enumerate(examples):
            oracle=augmented_decode(X,y,current['w'],k,loss_scale)
            ids=[j for j,r in enumerate(records)if r['example']==i and r['path']==oracle['path'].tolist()]
            j=ids[0];violation=float(b[j]-A[j]@current['z'])
            if violation>tolerance and j not in working:
                working.append(j)
                before=current
                current=solve_qp(A[working],b[working],d,n,C,current['z'])
                trace.append({'step':len(trace),'pass':passes,'example':i,'added':j,
                    'added_path':records[j]['path'],'violation_before':violation,'working':working.copy(),
                    'w_before':before['w'],'xi_before':before['xi'],'solution':current})
                added=True
        if not added:break
    else:raise RuntimeError('cutting-plane loop did not finish')
    return {'A':A,'b':b,'constraints':records,'working':working,'trace':trace,
        'solution':current,'full_max_violation':float(np.max(b-A@current['z'])),'tolerance':tolerance}

def semi_markov(segment_scores,transition,start,end,max_length):
    """scores[start,end_exclusive,label]; segments are adjacent, positive length."""
    S=np.asarray(segment_scores,dtype=float);n=S.shape[0];k=S.shape[2]
    best=np.full((n+1,k),-np.inf);back={}
    for endpos in range(1,n+1):
        for label in range(k):
            candidates=[]
            for length in range(1,min(max_length,endpos)+1):
                begin=endpos-length
                if begin==0:candidates.append((float(start[label]+S[begin,endpos,label]),begin,-1))
                else:
                    for prev in range(k):
                        candidates.append((float(best[begin,prev]+transition[prev,label]+S[begin,endpos,label]),begin,prev))
            pick=max(candidates,key=lambda q:q[0]);best[endpos,label]=pick[0];back[(endpos,label)]=pick[1:]
    label=int(np.argmax(best[n]+end));score=float(best[n,label]+end[label]);pos=n;segs=[]
    while pos:
        begin,prev=back[(pos,label)];segs.append([begin,pos,label]);pos=begin;label=prev
    return {'segments':segs[::-1],'score':score,'delta':best}

def enumerate_segments(n,k,max_length):
    def rec(begin,segments):
        if begin==n:
            yield segments
        else:
            for length in range(1,min(max_length,n-begin)+1):
                for label in range(k):
                    yield from rec(begin+length,segments+[[begin,begin+length,label]])
    return list(rec(0,[]))

def jsonable(x):
    if isinstance(x,np.ndarray):return jsonable(x.tolist())
    if isinstance(x,np.generic):return jsonable(x.item())
    if isinstance(x,float) and not np.isfinite(x):return '-inf' if x<0 else 'inf'
    if isinstance(x,dict):return {str(k):jsonable(v)for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v)for v in x]
    return x

def write_json(path,x):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(jsonable(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
