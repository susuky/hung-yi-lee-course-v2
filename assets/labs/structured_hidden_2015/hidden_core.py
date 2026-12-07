"""Finite, inspectable models for MLDS2015 Structured and Hidden v3.
Boxes use half-open pixel boundaries (left, top, right, bottom).
All computations use float64. The QP objective uses C * SUM(slacks).
"""
from __future__ import annotations
import heapq
import itertools
import math
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize


def boxes(height, width):
    return np.asarray([(l,t,r,b) for t in range(height) for l in range(width)
                       for b in range(t+1,height+1) for r in range(l+1,width+1)],
                      dtype=np.int64)


def area(box):
    l,t,r,b=np.asarray(box,dtype=np.float64)
    return max(0.0,r-l)*max(0.0,b-t)


def intersection(a,b):
    a=np.asarray(a);b=np.asarray(b)
    return max(0.0,min(a[2],b[2])-max(a[0],b[0]))*max(0.0,min(a[3],b[3])-max(a[1],b[1]))


def iou(a,b):
    inter=intersection(a,b)
    union=area(a)+area(b)-inter
    return inter/union if union else 0.0


def all_iou(candidate_boxes,gold):
    q=np.asarray(candidate_boxes,dtype=np.float64);g=np.asarray(gold,dtype=np.float64)
    inter=np.maximum(0,np.minimum(q[:,2],g[2])-np.maximum(q[:,0],g[0]))*np.maximum(0,np.minimum(q[:,3],g[3])-np.maximum(q[:,1],g[1]))
    aa=(q[:,2]-q[:,0])*(q[:,3]-q[:,1])
    return inter/(aa+area(g)-inter)


def integral_image(image):
    x=np.asarray(image,dtype=np.float64)
    pads=[(1,0),(1,0)]+[(0,0)]*(x.ndim-2)
    return np.pad(x.cumsum(0).cumsum(1),pads)


def rectangle_sums(integral,candidate_boxes):
    q=np.asarray(candidate_boxes,dtype=np.int64);l,t,r,b=q.T
    return integral[b,r]-integral[t,r]-integral[b,l]+integral[t,l]


def color_features(image,box,centers=None):
    x=np.asarray(image,dtype=np.float64);l,t,r,b=map(int,box)
    inside=x[t:b,l:r].reshape(-1,x.shape[-1])
    mask=np.ones(x.shape[:2],dtype=bool);mask[t:b,l:r]=False
    outside=x[mask]
    ret={"inside_count":len(inside),"outside_count":len(outside),
         "inside_mean":inside.mean(0),
         "outside_mean":outside.mean(0) if len(outside) else np.zeros(x.shape[-1]),
         "width":r-l,"height":b-t,"area":(r-l)*(b-t)}
    if centers is not None:
        z=np.asarray(centers,dtype=np.float64)
        ds=((inside[:,None,:]-z[None,:,:])**2).sum(-1)
        assignments=ds.argmin(1)
        ret.update(word_distances_squared=ds,word_assignments=assignments,
                   word_counts=np.bincount(assignments,minlength=len(z)))
    return ret


def branch_bound(pixel_scores,gold=None,tolerance=1e-12):
    """Exact finite rectangle search using valid inclusion/exclusion bounds."""
    v=np.asarray(pixel_scores,dtype=np.float64);H,W=v.shape
    pos=integral_image(np.maximum(v,0));neg=integral_image(np.minimum(v,0))
    full=integral_image(v)
    root=((0,W-1),(0,H-1),(1,W),(1,H))
    def feasible(d):
        return d[0][0]<d[2][1] and d[1][0]<d[3][1]
    def envelope(d):
        outer=(d[0][0],d[1][0],d[2][1],d[3][1])
        inner=(d[0][1],d[1][1],d[2][0],d[3][0])
        return outer,inner
    def bound(d):
        outer,inner=envelope(d)
        up=float(rectangle_sums(pos,[outer])[0])
        if area(inner)>0:up+=float(rectangle_sums(neg,[inner])[0])
        if gold is not None:
            mn=intersection(inner,gold) if area(inner)>0 else 0.0
            mx=area(outer)+area(gold)-intersection(outer,gold)
            up+=1.0-mn/mx
        return up
    serial=0;heap=[(-bound(root),serial,root)]
    best=-np.inf;best_box=None;trace=[];leaves=0
    while heap:
        nbound,_,domain=heapq.heappop(heap);upper=-nbound
        entry={"domain":domain,"bound":upper,"incumbent_before":None if best_box is None else best}
        if upper<=best+tolerance:
            entry["action"]="stop_upper_bound";trace.append(entry);break
        widths=[hi-lo for lo,hi in domain]
        if max(widths)==0:
            bb=tuple(int(d[0]) for d in domain)
            val=float(rectangle_sums(full,[bb])[0])
            if gold is not None:val+=1-iou(bb,gold)
            leaves+=1;entry.update(action="leaf",box=bb,score=val)
            if val>best:
                best=val;best_box=bb
            entry["incumbent_after"]=best;trace.append(entry)
            continue
        dim=int(np.argmax(widths));lo,hi=domain[dim];mid=(lo+hi)//2
        children=[]
        for pair in [(lo,mid),(mid+1,hi)]:
            d=list(domain);d[dim]=pair;d=tuple(d)
            if feasible(d):
                ub=bound(d);serial+=1;heapq.heappush(heap,(-ub,serial,d))
                children.append({"domain":d,"bound":ub})
        entry.update(action="split",dimension=dim,children=children);trace.append(entry)
    return {"box":best_box,"score":best,"trace":trace,"leaf_evaluations":leaves,
            "generated_nodes":serial+1,"remaining_heap":len(heap)}


def solve_qp(A,b,owners,n_examples,C=1.0,initial=None,ftol=1e-12,maxiter=3000):
    """min .5||w||^2 + sum_i C_i xi_i; A_j w + xi_owner >= b_j."""
    A=np.asarray(A,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    own=np.asarray(owners,dtype=np.int64)
    d=A.shape[1];n=int(n_examples)
    cc=np.broadcast_to(np.asarray(C,dtype=np.float64),(n,)).copy()
    if len(A)==0:
        return {"w":np.zeros(d),"slack":np.zeros(n),"alpha":np.zeros(0),
                "primal":0.0,"dual":0.0,"duality_gap":0.0,"success":True,
                "iterations":0,"constraint_residual":np.zeros(0),
                "slack_dual":cc,"stationarity":np.zeros(d),
                "complementarity":np.zeros(0),"slack_complementarity":np.zeros(n)}
    B=np.zeros((len(A),d+n));B[:,:d]=A;B[np.arange(len(A)),d+own]=1
    if initial is None:
        w0=np.zeros(d)
    else:w0=np.asarray(initial,dtype=np.float64)[:d].copy()
    xi0=np.zeros(n)
    np.maximum.at(xi0,own,b-A@w0)
    z0=np.r_[w0,xi0]
    def fun(z):return .5*np.dot(z[:d],z[:d])+cc@z[d:]
    def jac(z):return np.r_[z[:d],cc]
    opt=minimize(fun,z0,jac=jac,method="SLSQP",
                 bounds=Bounds(np.r_[np.full(d,-np.inf),np.zeros(n)],np.full(d+n,np.inf)),
                 constraints=LinearConstraint(B,b,np.inf),
                 options={"ftol":ftol,"maxiter":maxiter,"disp":False})
    # SLSQP locates the active face. Solve that face's linear KKT system
    # to expose accurate multipliers and hand-reproducible decimal values.
    allG=np.vstack([B,np.c_[np.zeros((n,d)),np.eye(n)]])
    allb=np.r_[b,np.zeros(n)]
    approx_alpha=np.asarray(opt.multipliers,dtype=np.float64)
    approx_beta=cc-np.bincount(own,weights=approx_alpha,minlength=n)
    active=list(np.flatnonzero(np.r_[approx_alpha,approx_beta]>1e-8))
    H=np.diag(np.r_[np.ones(d),np.zeros(n)]);linear=np.r_[np.zeros(d),cc]
    polished=False;z=opt.x.copy();multipliers=np.r_[approx_alpha,approx_beta]
    for polish_iteration in range(4*(d+n+len(active)+1)):
        G=allG[active];rhs=allb[active]
        K=np.block([[H,-G.T],[G,np.zeros((len(active),len(active)))]])
        sol=np.linalg.lstsq(K,np.r_[-linear,rhs],rcond=None)[0]
        zz=sol[:d+n];lam=sol[d+n:]
        if len(lam) and lam.min() < -1e-9:
            active.pop(int(lam.argmin()));continue
        res=allG@zz-allb
        if res.min() < -1e-9:
            j=int(res.argmin())
            if j in active:break
            active.append(j);continue
        if np.max(np.abs(H@zz+linear-G.T@lam))<1e-8:
            z=zz;multipliers=np.zeros(len(allb));multipliers[active]=lam;polished=True
        break
    w=z[:d];xi=z[d:];alpha=multipliers[:len(A)]
    slack_dual=cc-np.bincount(own,weights=alpha,minlength=n)
    residual=A@w+xi[own]-b
    dual=float(alpha@b-.5*np.dot(A.T@alpha,A.T@alpha))
    return {"w":w,"slack":xi,"alpha":alpha,"primal":float(fun(z)),
            "dual":dual,"duality_gap":float(fun(z)-dual),
            "success":bool(opt.success),"message":str(opt.message),
            "iterations":int(opt.nit),"active_kkt_polished":polished,"constraint_residual":residual,
            "slack_dual":slack_dual,"stationarity":w-A.T@alpha,
            "complementarity":alpha*residual,
            "slack_complementarity":slack_dual*xi}


def constraints_from_features(features,gold,losses,working=None):
    phi=np.asarray(features,dtype=np.float64);gold=np.asarray(gold,dtype=int)
    A=[];b=[];owners=[];ids=[]
    for i in range(len(phi)):
        inds=range(phi.shape[1]) if working is None else sorted(working[i])
        for j in inds:
            if j==gold[i]:continue
            A.append(phi[i,gold[i]]-phi[i,j]);b.append(losses[i,j]);owners.append(i);ids.append((i,j))
    return (np.asarray(A,dtype=float).reshape(-1,phi.shape[-1]),np.asarray(b),
            np.asarray(owners,dtype=int),ids)


def first_maximum(values,axis=-1,atol=1e-10):
    """First candidate within an absolute tolerance of the maximum."""
    values=np.asarray(values)
    return np.argmax(values>=np.max(values,axis=axis,keepdims=True)-atol,axis=axis)


def cutting_plane(features,gold,losses,C=1.0,tolerance=1e-9,max_rounds=200):
    phi=np.asarray(features,dtype=np.float64);gold=np.asarray(gold,dtype=int)
    losses=np.asarray(losses,dtype=np.float64);n,m,d=phi.shape
    working=[set() for _ in range(n)];w=np.zeros(d);trace=[]
    for iteration in range(max_rounds):
        A,b,owners,ids=constraints_from_features(phi,gold,losses,working)
        qp=solve_qp(A,b,owners,n,C,initial=w)
        if not qp["success"]:raise RuntimeError(qp["message"])
        w=qp["w"];scores=phi@w;aug=scores+losses
        candidates=first_maximum(aug,axis=1);violation=aug[np.arange(n),candidates]-scores[np.arange(n),gold]-qp["slack"]
        added=[]
        for i,j in enumerate(candidates):
            if violation[i]>tolerance and j!=gold[i] and int(j) not in working[i]:
                working[i].add(int(j));added.append((i,int(j)))
        trace.append({"iteration":iteration,"working_before":ids,"qp":qp,
                      "scores":scores,"augmented_scores":aug,"oracle":candidates,
                      "violation":violation,"added":added})
        if not added:
            return {"w":w,"slack":qp["slack"],"objective":qp["primal"],
                    "working":[sorted(x) for x in working],"trace":trace,
                    "max_violation":float(max(0,violation.max()))}
    raise RuntimeError("Cutting-plane iteration limit")


def block_features(features,n_heads):
    f=np.asarray(features,dtype=np.float64)
    out=np.zeros(f.shape[:-1]+(n_heads,n_heads*f.shape[-1]))
    for h in range(n_heads):out[...,h,h*f.shape[-1]:(h+1)*f.shape[-1]]=f
    return out


def latent_objective(phi,gold,losses,w,C):
    p=np.asarray(phi,dtype=float);n,m,h,d=p.shape
    scores=p@w;truth=scores[np.arange(n),gold].max(1)
    augmented=scores+np.asarray(losses)[:,:,None]
    augmented[np.arange(n),gold,:]=-np.inf
    hinges=np.maximum(0,augmented.max((1,2))-truth)
    return {"objective":float(.5*np.dot(w,w)+C*hinges.sum()),
            "hinges":hinges,"scores":scores,"gold_scores":truth}


def latent_qp(phi,gold,losses,C=1.0,initial=None,max_rounds=30,tolerance=1e-10):
    p=np.asarray(phi,dtype=float);n,m,h,d=p.shape
    gold=np.asarray(gold,dtype=int);w=np.zeros(d) if initial is None else np.asarray(initial,dtype=float).copy()
    trace=[]
    for t in range(max_rounds):
        before=latent_objective(p,gold,losses,w,C)
        completed=(p[np.arange(n),gold]@w).argmax(1)
        A=[];b=[];owners=[];ids=[]
        for i in range(n):
            for j in range(m):
                if j==gold[i]:continue
                for k in range(h):
                    A.append(p[i,gold[i],completed[i]]-p[i,j,k])
                    b.append(losses[i,j]);owners.append(i);ids.append((i,j,k))
        q=solve_qp(A,b,owners,n,C,initial=w)
        if not q["success"]:raise RuntimeError(q["message"])
        wnew=q["w"];after=latent_objective(p,gold,losses,wnew,C)
        completion_after=(p[np.arange(n),gold]@wnew).argmax(1)
        trace.append({"iteration":t,"w_before":w,"completed":completed,
                      "constraint_ids":ids,"A":A,"b":b,"qp":q,
                      "objective_before":before["objective"],
                      "objective_after":after["objective"],
                      "completion_after":completion_after})
        w=wnew
        if np.array_equal(completed,completion_after) and abs(before["objective"]-after["objective"])<tolerance:break
    return {"w":w,"trace":trace,**latent_objective(p,gold,losses,w,C)}


def forced_alignment(frame_scores):
    s=np.asarray(frame_scores,dtype=float);T,K=s.shape
    dp=np.full((T,K),-np.inf);back=np.full((T,K),-1,dtype=int)
    dp[0,0]=s[0,0]
    for t in range(1,T):
        for k in range(K):
            choices=[dp[t-1,k]]
            if k>0:choices.append(dp[t-1,k-1])
            j=int(np.argmax(choices))
            if np.isfinite(choices[j]):
                dp[t,k]=choices[j]+s[t,k];back[t,k]=k-j
    path=[K-1]
    for t in range(T-1,0,-1):path.append(int(back[t,path[-1]]))
    path=np.asarray(path[::-1])
    return {"score":float(dp[-1,-1]),"path":path,"dp":dp,"backpointers":back}


def top_sentences(polarity,subjectivity,wpol,wsubj,label,cap):
    pp=np.asarray(polarity,dtype=float);ss=np.asarray(subjectivity,dtype=float)
    nrm=math.sqrt(cap)
    sentence_scores=(label*(pp@wpol)+ss@wsubj)/nrm
    order=np.argsort(-sentence_scores,kind="stable")
    chosen=order[:cap];chosen=chosen[sentence_scores[chosen]>0]
    feature=np.r_[label*pp[chosen].sum(0),ss[chosen].sum(0)]/nrm
    return {"selected":np.sort(chosen),"scores":sentence_scores,
            "joint_feature":feature,"score":float(sentence_scores[chosen].sum())}


def hmm_expectation(pi,A,B,sequences):
    pi=np.asarray(pi,dtype=float);A=np.asarray(A,dtype=float);B=np.asarray(B,dtype=float)
    K=len(pi);start=np.zeros(K);trans=np.zeros_like(A);emit=np.zeros_like(B)
    records=[];ll=0.0
    for obs in sequences:
        paths=list(itertools.product(range(K),repeat=len(obs)));joints=[]
        for y in paths:
            z=pi[y[0]]*B[y[0],obs[0]]
            for t in range(1,len(obs)):z*=A[y[t-1],y[t]]*B[y[t],obs[t]]
            joints.append(z)
        joints=np.asarray(joints);prob=float(joints.sum());posterior=joints/prob;ll+=math.log(prob)
        for y,q in zip(paths,posterior):
            start[y[0]]+=q
            for t,o in enumerate(obs):
                emit[y[t],o]+=q
                if t:trans[y[t-1],y[t]]+=q
        records.append({"observation":obs,"paths":paths,"joints":joints,"posterior":posterior,"probability":prob})
    return {"start_counts":start,"transition_counts":trans,"emission_counts":emit,
            "log_likelihood":ll,"sequences":records}


def hmm_m_step(expectation):
    s=expectation["start_counts"];a=expectation["transition_counts"];b=expectation["emission_counts"]
    return {"pi":s/s.sum(),"A":a/a.sum(1,keepdims=True),"B":b/b.sum(1,keepdims=True)}


def jsonable(value):
    if isinstance(value,np.ndarray):return jsonable(value.tolist())
    if isinstance(value,np.generic):return jsonable(value.item())
    if isinstance(value,float) and not math.isfinite(value):return str(value)
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [jsonable(v) for v in value]
    return value
