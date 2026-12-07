"""2021 HW4 PageRank: exact small graphs and reproducible numerical experiments.

Incoming row i lists source pages j with an edge j -> i. Columns distribute mass.
"""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import sympy as sp

LESSON="pagerank-homework-2021"
FOUR=[[2,3],[0],[0,1,3],[0,1]]
HW_EXAMPLE=[[0,3],[1,2,3],[2],[0,1]]
FIVE=[[1],[0],[3,4],[2,4],[]]

def number(x):
    if isinstance(x,sp.Basic): return x
    if isinstance(x,(int,np.integer)): return sp.Integer(int(x))
    return sp.Rational(str(x))

def column(x):
    a=sp.Matrix(x).applyfunc(number)
    if a.rows==1: a=a.T
    if a.cols!=1: raise ValueError("向量請用一維串列。")
    return a

def probability(values,n):
    p=sp.ones(n,1)/n if values is None else column(values)
    if p.rows!=n or any(v<0 for v in p) or sum(p)<=0:
        raise ValueError("機率權重須有 n 項、非負，且總和大於零。")
    return p/sum(p)

def count_steps(value):
    if not isinstance(value,(int,np.integer)) or value<0:
        raise ValueError("步數須為非負整數。")
    return int(value)

def damping(value,allow_one=True):
    d=number(value)
    if d<0 or d>1 or (not allow_one and d==1):
        raise ValueError("d 須介於 0 和 1；要求唯一固定點時 d 須小於 1。")
    return d

class Packet:
    def __init__(self,label,**info):
        self.data={"label":label,"arrays":{},"exact":{},"info":info}
    def add(self,name,value):
        if isinstance(value,sp.MatrixBase): a=value
        elif np.isscalar(value) or isinstance(value,sp.Basic): a=sp.Matrix([[value]])
        else: a=sp.Matrix(value)
        a=a.applyfunc(number)
        self.data["arrays"][name]=[[float(sp.N(a[i,j],17)) for j in range(a.cols)] for i in range(a.rows)]
        self.data["exact"][name]=[[str(sp.simplify(a[i,j])) for j in range(a.cols)] for i in range(a.rows)]
        return self
    def floats(self,name,value):
        a=np.asarray(value,dtype=float)
        if a.ndim==0:a=a.reshape(1,1)
        elif a.ndim==1:a=a.reshape(-1,1)
        if a.ndim!=2 or not np.isfinite(a).all(): raise ValueError("陣列須為有限的二維數值。")
        self.data["arrays"][name]=a.tolist()
        return self
    def done(self): return self.data

def incoming_matrices(incoming,q=None):
    if not isinstance(incoming,(list,tuple)) or len(incoming)==0:
        raise ValueError("incoming 至少要有一個網頁。")
    n=len(incoming); B=sp.zeros(n); counts=sp.zeros(n)
    for i,sources in enumerate(incoming):
        for j in sources:
            if isinstance(j,bool) or not isinstance(j,(int,np.integer)) or not 0<=j<n:
                raise ValueError("來源網頁 ID 須是 0 到 n-1 的整數。")
            B[i,int(j)]=1; counts[i,int(j)]+=1
    degree=[sum(B[:,j]) for j in range(n)]
    A0=sp.zeros(n); A=sp.zeros(n); q=probability(q,n)
    for j,k in enumerate(degree):
        if k: A0[:,j]=B[:,j]/k; A[:,j]=A0[:,j]
        else: A[:,j]=q
    return B,A0,A,q,sp.Matrix(degree),counts

def history(A,p,d,initial,steps):
    A=np.asarray(A,dtype=float);p=np.asarray(p,dtype=float).reshape(-1)
    x=np.asarray(initial,dtype=float).reshape(-1);steps=count_steps(steps)
    h=[x.copy()]
    for _ in range(steps):
        x=float(d)*(A@x)+(1-float(d))*p;h.append(x.copy())
    return np.asarray(h)

def stationary_exact(A,p,d):
    return (sp.eye(A.rows)-d*A).inv()*((1-d)*p)

def rank_ids(scores):
    return np.argsort(-np.asarray(scores).reshape(-1),kind="stable")

def small_graph(incoming=FOUR,d="17/20",teleport=None,dangling=None,initial=None,steps=50):
    d=damping(d);n=len(incoming);steps=count_steps(steps)
    p=probability(teleport,n);x0=probability(initial,n)
    B,A0,A,q,degree,counts=incoming_matrices(incoming,dangling if dangling is not None else list(p))
    G=d*A+(1-d)*p*sp.ones(1,n)
    H=history(A,p,d,x0,steps)
    null=(G-sp.eye(n)).nullspace();basis=sp.Matrix.hstack(*null)
    augmented=(G-sp.eye(n)).col_join(sp.ones(1,n)).row_join(sp.zeros(n,1).col_join(sp.ones(1,1)))
    reduced,pivots=augmented.rref()
    pk=Packet("連結、轉移與排名",incoming=[[int(j) for j in a] for a in incoming],n=n,d=str(d),steps=steps,
              duplicate_count=int(sum(counts)-sum(B)),dangling_ids=[i for i,k in enumerate(degree) if k==0],
              stationary_dimension=len(null),ranking_rule="score descending; equal scores keep ascending page ID")
    for k,v in [("B",B),("A_unrepaired",A0),("A",A),("G",G),("p",p),("q",q),("initial",x0),
                ("outdegree",degree),("indegree",B*sp.ones(n,1)),("raw_link_counts",counts),
                ("column_sums",sp.ones(1,n)*A),("G_column_sums",sp.ones(1,n)*G),
                ("stationary_basis",basis),("basis_residual",(G-sp.eye(n))*basis),
                ("augmented",augmented),("rref",reduced),
                ("first_step",G*x0),("first_step_contributions",d*A*sp.diag(*list(x0))),
                ("teleport_contribution",(1-d)*p)]:
        pk.add(k,v)
    pk.floats("history",H).floats("mass",H.sum(axis=1)).floats("step_l1",np.abs(np.diff(H,axis=0)).sum(axis=1))
    pk.add("ranking",rank_ids(H[-1]).tolist())
    ev=np.linalg.eigvals(np.array(G,dtype=float))
    pk.floats("eigenvalues_real_imag",np.column_stack([ev.real,ev.imag]))
    if d<1:
        fixed=stationary_exact(A,p,d)
    elif len(null)==1 and sum(null[0])!=0:
        fixed=null[0]/sum(null[0])
    else: fixed=None
    if fixed is not None:
        pk.add("fixed",fixed).add("fixed_residual",G*fixed-fixed)
        pk.floats("error_l1",np.abs(H-np.array(fixed,dtype=float).reshape(1,-1)).sum(axis=1))
        pk.add("fixed_ranking",rank_ids([float(v) for v in fixed]).tolist())
    return pk.done()

def dangling_comparison(incoming=((),(0,),(1,)),d="17/20",teleport=None,steps=12):
    incoming=[list(a) for a in incoming];d=damping(d,False);n=len(incoming)
    p=probability(teleport,n);B,A0,A,q,degree,counts=incoming_matrices(incoming,list(p));x0=sp.ones(n,1)/n
    leaky=history(A0,p,d,x0,steps);repaired=history(A,p,d,x0,steps)
    fixed=stationary_exact(A,p,d)
    pk=Packet("懸空頁：流失與補回",incoming=incoming,d=str(d),steps=count_steps(steps),
              dangling_ids=[i for i,k in enumerate(degree) if k==0])
    for k,v in [("B",B),("A_unrepaired",A0),("A",A),("p",p),("initial",x0),("outdegree",degree),
                ("first_leaky",d*A0*x0+(1-d)*p),("first_repaired",d*A*x0+(1-d)*p),("fixed",fixed)]:
        pk.add(k,v)
    pk.floats("leaky_history",leaky).floats("repaired_history",repaired)
    pk.floats("leaky_mass",leaky.sum(axis=1)).floats("repaired_mass",repaired.sum(axis=1))
    return pk.done()

def closed_classes(theta="1/3",d="17/20",steps=20):
    theta=number(theta);d=damping(d,False)
    if theta<0 or theta>1: raise ValueError("theta 須介於 0 和 1。")
    B,A0,A,q,degree,counts=incoming_matrices(FIVE)
    a=sp.Matrix([sp.Rational(1,2),sp.Rational(1,2),0,0,0])
    b=sp.Matrix([0,0,sp.Rational(1,2),sp.Rational(1,2),0]);family=theta*a+(1-theta)*b
    p=sp.ones(5,1)/5;fixed=stationary_exact(A,p,d)
    pk=Packet("兩個封閉群留下的自由度",theta=str(theta),d=str(d),steps=count_steps(steps))
    for k,v in [("A",A),("basis_a",a),("basis_b",b),("family",family),("family_residual",A*family-family),
                ("p",p),("damped_fixed",fixed),("damped_G",d*A+(1-d)*p*sp.ones(1,5))]:
        pk.add(k,v)
    pk.floats("from_uniform_no_damping",history(A,p,1,p,steps))
    pk.floats("from_family_no_damping",history(A,p,1,family,steps))
    pk.floats("from_uniform_damped",history(A,p,d,p,steps))
    pk.floats("from_family_damped",history(A,p,d,family,steps))
    return pk.done()

def cycle(d="17/20",initial=(1,0),steps=20):
    return small_graph([[1],[0]],d=d,initial=initial,steps=steps)

def contraction(incoming=FOUR,d="17/20",left=None,right=None,steps=35):
    d=damping(d,False);steps=count_steps(steps);n=len(incoming)
    p=sp.ones(n,1)/n;left=probability(left if left is not None else [1]+[0]*(n-1),n)
    right=probability(right if right is not None else [0]*(n-1)+[1],n)
    B,A0,A,q,degree,counts=incoming_matrices(incoming)
    X=history(A,p,d,left,steps+1);Y=history(A,p,d,right,steps+1)
    fixed=stationary_exact(A,p,d);f=np.array(fixed,dtype=float).reshape(-1)
    dist=np.abs(X[:-1]-Y[:-1]).sum(axis=1);delta=np.abs(np.diff(X,axis=0)).sum(axis=1)
    initial_distance=float(sum(abs(a-b) for a,b in zip(left,right)))
    k=np.arange(steps+1)
    pk=Packet("收縮與可計算的誤差界",incoming=incoming,d=str(d),steps=steps,
              certificate="||T(x)-x||_1/(1-d)",ranking_certificate="a score gap > L1 error bound certifies the pair because errors sum to zero")
    for name,v in [("A",A),("p",p),("left",left),("right",right),("fixed",fixed)]:pk.add(name,v)
    for name,v in [("left_history",X[:-1]),("right_history",Y[:-1]),("distance",dist),
                   ("pair_bound",initial_distance*float(d)**k),("actual_error",np.abs(X[:-1]-f).sum(axis=1)),
                   ("universal_bound",2*float(d)**k),("residual",delta),("residual_bound",delta/(1-float(d))),
                   ("step",k)]:pk.floats(name,v)
    return pk.done()

def damping_sweep(incoming=FOUR,values=("0","1/2","17/20","99/100"),teleport=None):
    n=len(incoming);p=probability(teleport,n);B,A0,A,q,degree,counts=incoming_matrices(incoming,list(p))
    ds=[damping(d,False) for d in values]
    if not ds:raise ValueError("至少給一個 d。")
    scores=sp.Matrix.vstack(*(stationary_exact(A,p,d).T for d in ds))
    pk=Packet("改變沿連結的機率",incoming=incoming,d_values=[str(d) for d in ds])
    pk.add("A",A).add("p",p).add("d_values",sp.Matrix(ds)).add("scores",scores)
    pk.add("expected_follow_moves",sp.Matrix([d/(1-d) for d in ds]))
    pk.add("rankings",sp.Matrix([rank_ids([float(x) for x in scores.row(i)]).tolist() for i in range(len(ds))]))
    return pk.done()

def orientation(incoming=HW_EXAMPLE,d="17/20",steps=50):
    d=damping(d,False);n=len(incoming);B,A0,A,q,degree,counts=incoming_matrices(incoming)
    reverse=[np.flatnonzero(np.array(B[:,i],dtype=float).reshape(-1)).astype(int).tolist() for i in range(n)]
    wrong=small_graph(reverse,d=d,steps=steps);right=small_graph(incoming,d=d,steps=steps)
    pk=Packet("把 incoming 看反會得到另一張網路",incoming=incoming,reversed_incoming=reverse,d=str(d),steps=count_steps(steps))
    for name,v in [("B",B),("A_correct",A),("A_reversed",sp.Matrix(wrong["exact"]["A"])),
                   ("correct_fixed",sp.Matrix(right["exact"]["fixed"])),("reversed_fixed",sp.Matrix(wrong["exact"]["fixed"]))]:pk.add(name,v)
    pk.floats("correct_history",right["arrays"]["history"]).floats("reversed_history",wrong["arrays"]["history"])
    return pk.done()

def duplicates(incoming=((0,3,3),(1,2,3),(2,),(0,1)),d="17/20"):
    incoming=[list(a) for a in incoming];d=damping(d,False);n=len(incoming);p=sp.ones(n,1)/n
    B,A0,A,q,degree,C=incoming_matrices(incoming);weighted=sp.zeros(n)
    for j in range(n):
        s=sum(C[:,j]);weighted[:,j]=C[:,j]/s if s else p
    pk=Packet("重複列出的連結",incoming=incoming,d=str(d),rule="official starter uses binary assignment B[i,j]=1")
    for name,v in [("raw_counts",C),("B",B),("binary_A",A),("count_weighted_A",weighted),
                   ("binary_fixed",stationary_exact(A,p,d)),("count_weighted_fixed",stationary_exact(weighted,p,d))]:
        pk.add(name,v)
    return pk.done()

def link_change(incoming=HW_EXAMPLE,source=2,target=0,d="17/20"):
    n=len(incoming);d=damping(d,False)
    if not 0<=source<n or not 0<=target<n:raise ValueError("來源與目的 ID 須在範圍內。")
    before=[list(a) for a in incoming];after=[list(a) for a in incoming]
    if source in after[target]:after[target]=[j for j in after[target] if j!=source]
    else:after[target].append(source)
    p=sp.ones(n,1)/n;B,A0,A,q,degree,C=incoming_matrices(before);B2,A02,A2,q2,degree2,C2=incoming_matrices(after)
    pk=Packet("改一條連結會改整欄",incoming_before=before,incoming_after=after,source=int(source),target=int(target),d=str(d))
    for name,v in [("A_before",A),("A_after",A2),("changed_column_before",A[:,source]),("changed_column_after",A2[:,source]),
                   ("fixed_before",stationary_exact(A,p,d)),("fixed_after",stationary_exact(A2,p,d))]:pk.add(name,v)
    return pk.done()

def target_search(incoming=HW_EXAMPLE,target_page=0,target_score="3/10",max_edits=2,d="17/20",steps=50):
    n=len(incoming);d=damping(d,False);steps=count_steps(steps)
    if not 0<=target_page<n:raise ValueError("目標網頁須在範圍內。")
    if not isinstance(max_edits,int) or not 0<=max_edits<=n:raise ValueError("max_edits 須介於 0 和網頁數。")
    target_score=number(target_score);rows=[];masks=[];graphs=[]
    for k in range(max_edits+1):
        for subset in itertools.combinations(range(n),k):
            links=[list(a) for a in incoming]
            sources=set(links[target_page])
            for j in subset:
                if j in sources:sources.remove(j)
                else:sources.add(j)
            links[target_page]=sorted(sources)
            B,A0,A,q,degree,C=incoming_matrices(links)
            p=np.ones(n)/n;H=history(A,p,d,p,steps)
            score=float(H[-1,target_page])
            masks.append([int(j in subset) for j in range(n)])
            rows.append([k,score,abs(score-float(target_score))]);graphs.append(links)
    best=min(range(len(rows)),key=lambda i:(rows[i][2],rows[i][0],i))
    pk=Packet("在本機試改 incoming links",incoming=incoming,target_page=int(target_page),target_score=str(target_score),
              max_edits=max_edits,d=str(d),steps=steps,best_index=best,best_incoming=graphs[best],
              rule="toggle only links entering the chosen page; update every affected source column")
    pk.add("edit_masks",masks).floats("candidates",rows).add("best_mask",masks[best])
    return pk.done()

def dense_sparse(incoming=HW_EXAMPLE,d="17/20",steps=50):
    d=damping(d,False);steps=count_steps(steps);n=len(incoming);p=np.ones(n)/n
    B,A0,A,q,degree,C=incoming_matrices(incoming);dense=history(A,p,d,p,steps)
    outdegree=np.array(degree,dtype=float).reshape(-1);x=p.copy();sparse=[x.copy()]
    for _ in range(steps):
        y=(1-float(d))*p+float(d)*x[outdegree==0].sum()*p
        for i,sources in enumerate(incoming):
            for j in set(sources):y[i]+=float(d)*x[j]/outdegree[j]
        x=y;sparse.append(x.copy())
    pk=Packet("用連結累加取代完整 Google 矩陣",incoming=incoming,d=str(d),steps=steps,n=n,
              unique_edges=int(sum(B)),dense_entries=n*n)
    pk.add("A",A).floats("dense_history",dense).floats("sparse_history",sparse)
    pk.floats("difference",dense-np.asarray(sparse))
    return pk.done()

def monte_carlo(incoming=FOUR,d="17/20",visits=30000,burn=200,seed=64,initial_page=0):
    d=damping(d,False);visits=count_steps(visits);burn=count_steps(burn);n=len(incoming)
    if visits<1 or not 0<=initial_page<n:raise ValueError("visits 至少為 1，起點須在網頁範圍內。")
    p=sp.ones(n,1)/n;B,A0,A,q,degree,C=incoming_matrices(incoming)
    G_exact=d*A+(1-d)*p*sp.ones(1,n);G=np.array(G_exact,dtype=float);fixed=stationary_exact(A,p,d)
    rng=np.random.default_rng(seed);page=initial_page;counts=np.zeros(n,dtype=int);states=[]
    checkpoints=np.unique(np.geomspace(1,visits,min(80,visits)).round().astype(int));wanted=set(checkpoints)
    estimates=[];errors=[];cum=np.cumsum(G,axis=0);cum[-1,:]=1
    for t in range(burn+visits):
        page=int(np.searchsorted(cum[:,page],rng.random(),side="right"))
        if t>=burn:
            counts[page]+=1;states.append(page);k=t-burn+1
            if k in wanted:
                estimate=counts/k;estimates.append(estimate.copy())
                errors.append(float(np.abs(estimate-np.array(fixed,dtype=float).reshape(-1)).sum()))
    pk=Packet("實際模擬一個隨機漫遊者",incoming=incoming,d=str(d),visits=visits,burn=burn,seed=int(seed),initial_page=int(initial_page))
    pk.add("G",G_exact).add("fixed",fixed).add("counts",counts.tolist())
    pk.floats("states",states).floats("checkpoints",checkpoints).floats("frequency_history",estimates).floats("error_l1",errors)
    pk.floats("frequencies",counts/visits)
    return pk.done()

def permutation(incoming=HW_EXAMPLE,order=(2,0,3,1),d="17/20"):
    n=len(incoming);order=list(order);d=damping(d,False)
    if sorted(order)!=list(range(n)):raise ValueError("order 須恰好列出全部 ID 一次。")
    B,A0,A,q,degree,C=incoming_matrices(incoming);P=sp.zeros(n)
    for i,j in enumerate(order):P[i,j]=1
    p=sp.ones(n,1)/n;r=stationary_exact(A,p,d);permuted=P*A*P.T;r2=stationary_exact(permuted,P*p,d)
    pk=Packet("換 ID 後，分數跟著同一個網頁走",incoming=incoming,order=order,d=str(d))
    for name,v in [("P",P),("A",A),("permuted_A",permuted),("original_score",r),("permuted_score",r2),("difference",r2-P*r)]:pk.add(name,v)
    return pk.done()

def sensitivity(incoming=HW_EXAMPLE,source=2,target=0,mix="1/3",d="17/20",epsilon="1/10000"):
    n=len(incoming);d=damping(d,False);mix=number(mix);eps=number(epsilon)
    if not 0<=source<n or not 0<=target<n:raise ValueError("網頁 ID 超出範圍。")
    if eps<=0 or not 0<=mix-eps<=mix+eps<=1:raise ValueError("差分兩端的 mix 須介於 0 和 1。")
    B,A0,A,q,degree,C=incoming_matrices(incoming);p=sp.ones(n,1)/n
    E=sp.zeros(n);e=sp.zeros(n,1);e[target]=1;E[:,source]=e-A[:,source]
    At=A+mix*E;r=stationary_exact(At,p,d);derivative=(sp.eye(n)-d*At).inv()*(d*E*r)
    before=stationary_exact(A+(mix-eps)*E,p,d);after=stationary_exact(A+(mix+eps)*E,p,d);fd=(after-before)/(2*eps)
    ts=[sp.Rational(k,20) for k in range(21)];curve=sp.Matrix.vstack(*(stationary_exact(A+t*E,p,d).T for t in ts))
    pk=Packet("連結偏好改一點，分數怎麼跟著變",incoming=incoming,source=int(source),target=int(target),mix=str(mix),d=str(d),epsilon=str(eps))
    for name,v in [("A",A),("direction",E),("A_at_mix",At),("fixed",r),("derivative",derivative),("central_difference",fd),
                   ("difference_error",fd-derivative),("mix_grid",sp.Matrix(ts)),("curve",curve)]:pk.add(name,v)
    return pk.done()

def defective(strength="1/12",initial=(1,0,0),steps=6):
    c=number(strength);n=3;x0=probability(initial,n)
    J=sp.ones(n)/n;u=sp.Matrix([1,-1,0]);v=sp.Matrix([1,1,-2]);N=c*u*v.T;D=J+N
    if any(x<0 for x in D):raise ValueError("strength 使矩陣出現負項；請用 -1/6 到 1/6。")
    H=history(D,sp.ones(3,1)/3,1,x0,steps)
    zerospace=D.nullspace();Z=sp.Matrix.hstack(*zerospace)
    pk=Packet("不可對角化，照樣能收斂",strength=str(c),steps=count_steps(steps),
              zero_algebraic_multiplicity=2,zero_geometric_multiplicity=len(zerospace),diagonalizable=bool(D.is_diagonalizable()))
    for name,val in [("J",J),("u",u),("v",v),("N",N),("D",D),("N_squared",N*N),("JN",J*N),("NJ",N*J),
                     ("D_squared",D*D),("characteristic_coefficients",sp.Matrix(D.charpoly().all_coeffs())),
                     ("zero_eigenspace",Z),("initial",x0),("fixed",sp.ones(n,1)/n)]:pk.add(name,val)
    pk.floats("history",H)
    return pk.done()

def wait_distribution(d="17/20",max_follow=30):
    d=damping(d,False);max_follow=count_steps(max_follow)
    k=sp.Matrix(list(range(max_follow+1)));probs=sp.Matrix([(1-d)*d**i for i in range(max_follow+1)])
    tails=sp.Matrix([d**i for i in range(max_follow+1)])
    pk=Packet("下一次隨機跳轉要等多久",d=str(d),max_follow=max_follow,
              count_definition="K = number of consecutive link-following moves before the next teleport")
    pk.add("k",k).add("probability",probs).add("tail",tails).add("expected_follow_moves",d/(1-d)).add("expected_moves_including_teleport",1/(1-d))
    return pk.done()

def bonus_scores(rounds=(1,72,144)):
    rounds=list(rounds)
    if not rounds or any(not isinstance(i,int) or not 1<=i<=144 for i in rounds):raise ValueError("名次須是 1 到 144。")
    formula=sp.Matrix([[i,sp.Rational(1,2)+sp.Rational(3,2)*(145-i)/144] for i in rounds])
    full=sp.Matrix([[i,sp.Rational(1,2)+sp.Rational(3,2)*(145-i)/144] for i in range(1,145)])
    pk=Packet("原作業 bonus 公式的端點",units="percentage points",historical=True,
              source_issue="PDF pages 13 and 14 have inconsistent dates; endpoint follows the displayed formula")
    pk.add("selected",formula).add("all_ranks",full)
    return pk.done()

def official_data(index=1,root=None):
    if index not in (1,2):raise ValueError("官方測資編號是 1 或 2。")
    base=Path(root) if root is not None else Path(__file__).resolve().parents[1]/"sources/code/la2021-hw4-pagerank/Linear_Algebra_2021_fall_hw4-main"
    return (json.loads((base/"inputs"/("summary"+str(index)+".json")).read_text(encoding="utf-8")),
            json.loads((base/"outputs"/("answer"+str(index)+".json")).read_text(encoding="utf-8")))

def dataset(incoming,answer=None,d="17/20",steps=50,name="custom"):
    d=damping(d,False);steps=count_steps(steps);n=len(incoming)
    if n==0:raise ValueError("至少要有一個網頁。")
    B=np.zeros((n,n),dtype=float)
    for i,sources in enumerate(incoming):
        for j in sources:
            if isinstance(j,bool) or not isinstance(j,(int,np.integer)) or not 0<=j<n:raise ValueError("網頁 ID 超出範圍。")
            B[i,j]=1
    outdegree=B.sum(axis=0);p=np.ones(n)/n;A=np.divide(B,outdegree[None,:],out=np.zeros_like(B),where=outdegree[None,:]>0)
    A[:,outdegree==0]=p[:,None];H=history(A,p,d,p,steps)
    fixed=np.linalg.solve(np.eye(n)-float(d)*A,(1-float(d))*p);ranking=rank_ids(H[-1]);rankfixed=rank_ids(fixed)
    edges=np.column_stack(np.nonzero(B));gaps=H[-1,ranking][:-1]-H[-1,ranking][1:]
    pk=Packet("完整網路的迭代排名",name=name,n=n,d=str(d),steps=steps,
              unique_edges=int(B.sum()),dangling_ids=np.flatnonzero(outdegree==0).astype(int).tolist(),
              self_loops=int(np.trace(B)),original_incoming=incoming,
              official_ranking_matches=(bool(np.array_equal(ranking,np.asarray(answer))) if answer is not None else None),
              edge_columns=["target_i","source_j"])
    for label,value in [("edges_target_source",edges),("outdegree",outdegree),("indegree",B.sum(axis=1)),("history",H),
                        ("scores",H[-1]),("fixed",fixed),("ranking",ranking),("fixed_ranking",rankfixed),("mass",H.sum(axis=1)),
                        ("error_l1",np.abs(H-fixed).sum(axis=1)),("step_l1",np.abs(np.diff(H,axis=0)).sum(axis=1)),
                        ("sorted_scores",H[-1,ranking]),("adjacent_gaps",gaps),
                        ("fixed_residual",float(d)*A@fixed+(1-float(d))*p-fixed)]:
        pk.floats(label,value)
    if answer is not None:pk.floats("official_ranking",answer)
    return pk.done()

def ranking_certificate(incoming=FOUR,d="17/20",steps=8):
    d=damping(d,False);steps=count_steps(steps);n=len(incoming)
    B,A0,A,q,degree,C=incoming_matrices(incoming);p=sp.ones(n,1)/n
    H=history(A,p,d,p,steps+1);fixed=np.array(stationary_exact(A,p,d),dtype=float).reshape(-1)
    rows=[];orders=[]
    for k,x in enumerate(H[:-1]):
        order=rank_ids(x);gap=float(x[order[0]]-x[order[1]]) if n>1 else 1.0
        residual=float(np.abs(H[k+1]-x).sum());bound=residual/(1-float(d));actual=float(np.abs(x-fixed).sum())
        rows.append([k,gap,residual,bound,actual,int(n==1 or gap>bound)]);orders.append(order)
    pk=Packet("分數差距是否已足夠判定第一名",incoming=incoming,d=str(d),steps=steps,
              columns=["step","top_gap","residual_l1","error_bound_l1","actual_error_l1","top_certified"],
              criterion="top gap > L1 bound; total error sums to zero")
    pk.floats("history",H[:-1]).floats("fixed",fixed).floats("certificates",rows).floats("rankings",orders)
    return pk.done()

def indegree_example():
    links=[[1,2],[0],[3],[2],[2,3]]
    return small_graph(links,d="17/20",steps=50)

def build(seed=64,out=None,official=None):
    official=official if official is not None else [official_data(1),official_data(2)]
    cases={
        "four_undamped":small_graph(FOUR,d=1,steps=30),
        "four_damped":small_graph(FOUR,d="17/20",steps=50),
        "homework_example":small_graph(HW_EXAMPLE,d="17/20",steps=50),
        "orientation":orientation(),
        "dangling":dangling_comparison(),
        "closed_classes":closed_classes(),
        "cycle_undamped":cycle(d=1),
        "cycle_damped":cycle(d="17/20"),
        "contraction":contraction(),
        "damping_sweep":damping_sweep(),
        "personalized":small_graph(FOUR,teleport=[7,1,1,1],steps=35),
        "duplicates":duplicates(),
        "link_change":link_change(),
        "target_search":target_search(),
        "dense_sparse":dense_sparse(),
        "monte_carlo":monte_carlo(seed=seed),
        "permutation":permutation(),
        "sensitivity":sensitivity(),
        "defective":defective(),
        "waiting":wait_distribution(),
        "bonus":bonus_scores(),
        "official_1":dataset(*official[0],name="summary1"),
        "official_2":dataset(*official[1],name="summary2"),
        "ranking_certificate":ranking_certificate(),
        "indegree_example":indegree_example(),
    }
    rng=np.random.default_rng(seed);fresh={}
    for i in range(6):
        n=3+i%3;B=rng.integers(0,2,size=(n,n));links=[np.flatnonzero(B[j]).astype(int).tolist() for j in range(n)]
        weights=rng.integers(1,6,size=n).tolist()
        fresh["fresh_"+str(i+1)]=small_graph(links,d=sp.Rational(3+i,10),teleport=weights,steps=12+i)
    document={"lesson":LESSON,"seed":int(seed),"cases":cases,"fresh":fresh}
    if out:
        path=Path(out);path.mkdir(parents=True,exist_ok=True)
        (path/"calculations.json").write_text(json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return document

def counts(document):
    packets=list(document.get("cases",{}).values())+list(document.get("fresh",{}).values())
    return {"packets":len(packets),"arrays":sum(len(p["arrays"]) for p in packets),
            "numeric_values":sum(sum(len(row) for row in a) for p in packets for a in p["arrays"].values()),
            "exact_arrays":sum(len(p["exact"]) for p in packets),"fresh_cases":len(document.get("fresh",{}))}

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--seed",type=int,default=64)
    parser.add_argument("--out",default="experiments/output/pagerank-homework-2021/main")
    args=parser.parse_args();result=build(args.seed,args.out)
    print(json.dumps({"status":"completed","output":str(Path(args.out)/"calculations.json"),**counts(result)},ensure_ascii=False))
