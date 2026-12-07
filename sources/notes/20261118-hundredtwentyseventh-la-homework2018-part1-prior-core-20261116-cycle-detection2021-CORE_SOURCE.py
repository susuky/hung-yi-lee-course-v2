"""Cycle detection: row shortcuts, walk counts, Boolean powers and explicit graph size."""
from pathlib import Path
from collections import deque
import argparse, json, random, time
import numpy as np
import scipy
from scipy.sparse import csr_matrix, vstack
import sympy as sp

ORIGINAL=[(0,1),(0,3),(1,2),(1,4),(2,3),(2,5),(4,6),(5,4),(6,7),(7,5)]
P1_EXAMPLE=[(2,1),(1,0),(0,2),(1,3)]
P2_EXAMPLE=[(0,2),(1,0),(2,1),(3,1)]
HINT=[(2,3),(4,1),(3,5),(5,2),(0,1)]

class Store:
    def __init__(self):
        self.arrays={}; self.exact={}; self.float_keys=[]
    def put(self,prefix,values):
        keys=[]
        for name,value in values.items():
            key=prefix+"_"+name
            a=np.asarray(value)
            if a.dtype.kind in "biuO":
                self.exact[key]={"shape":list(a.shape),"values":[str(int(x)) for x in a.flat]}
            else:
                self.float_keys.append(key)
            self.arrays[key]=np.asarray(a,dtype=float);keys.append(key)
        return keys

def graph_input(n,edges):
    if not isinstance(n,(int,np.integer)) or n<0:
        raise ValueError("n 要是非負整數。")
    out=[]
    for e in edges:
        if len(e)!=2 or any(not isinstance(v,(int,np.integer)) or not 0<=v<n for v in e):
            raise ValueError("每條邊要有兩個介於 0 到 n-1 的整數端點。")
        out.append((int(e[0]),int(e[1])))
    return int(n),out

def matrices(n,edges):
    n,edges=graph_input(n,edges)
    B=np.zeros((len(edges),n),dtype=np.int64); A=np.zeros((n,n),dtype=np.int64)
    for r,(u,v) in enumerate(edges):
        B[r,u]-=1;B[r,v]+=1;A[u,v]+=1
    return B,A

def representation(n=8,edges=ORIGINAL):
    n,edges=graph_input(n,edges);B,A=matrices(n,edges);S=csr_matrix(A)
    return {"n":[n],"edges":np.array(edges,dtype=int).reshape(-1,2),"B":B,"A":A,
            "outdegree":A.sum(axis=1),"indegree":A.sum(axis=0),
            "csr_data":S.data,"csr_indices":S.indices,"csr_indptr":S.indptr,
            "rank_B":[sp.Matrix(B).rank() if B.size else 0]}

def p1_has_cycle(sets):
    """課堂原算法：保留其他列、附加相接列和，最後只刪首列。"""
    B=csr_matrix(sets,dtype=np.int64);B.eliminate_zeros()
    if B.shape[0] and np.any(np.diff(B.indptr)==0): return True
    while B.shape[0]>1:
        first=B.getrow(0)
        target=first.indices[first.data==1][0]
        matched=(B[:,target]==-1).nonzero()[0]
        added=[first+B.getrow(int(j)) for j in matched if j!=0]
        if added:
            new=vstack(added,format="csr");new.eliminate_zeros()
            if np.any(np.diff(new.indptr)==0): return True
            B=vstack([B[1:],new],format="csr")
        else:
            B=B[1:].tocsr()
    return False

def dfs_cycle(n,edges):
    """用獨立的三色 DFS 回傳一條環；空陣列表示無環。"""
    n,edges=graph_input(n,edges);adj=[[] for _ in range(n)]
    for u,v in edges:adj[u].append(v)
    color=[0]*n;parent=[-1]*n
    for root in range(n):
        if color[root]:continue
        color[root]=1;stack=[(root,iter(adj[root]))]
        while stack:
            u,it=stack[-1]
            try:v=next(it)
            except StopIteration:
                color[u]=2;stack.pop();continue
            if color[v]==0:
                parent[v]=u;color[v]=1;stack.append((v,iter(adj[v])))
            elif color[v]==1:
                chain=[u]
                while chain[-1]!=v:chain.append(parent[chain[-1]])
                return list(reversed(chain))+[v]
    return []

def p1_trace(n=4,edges=P1_EXAMPLE,order=None):
    n,edges=graph_input(n,edges)
    if order is not None:
        if sorted(order)!=list(range(len(edges))):raise ValueError("order 要把每條邊的編號各列一次。")
        edges=[edges[i] for i in order]
    B,A=matrices(n,edges)
    queue=[(u,v,[u,v],np.eye(len(edges),dtype=int)[i]) for i,(u,v) in enumerate(edges)]
    states=[];lengths=[];selected=[];matched_counts=[];added_counts=[];witness=[];coeff=np.zeros(len(edges),dtype=int)
    def rows(q):
        out=np.zeros((len(q),n),dtype=int)
        for i,(u,v,walk,c) in enumerate(q):out[i,u]-=1;out[i,v]+=1
        return out
    while queue:
        states.append(rows(queue));lengths.append(len(queue))
        loops=[r for r in queue if r[0]==r[1]]
        if loops:witness=loops[0][2];coeff=loops[0][3];break
        if len(queue)<=1:break
        u,v,walk,c=queue[0];matched=[j for j in range(1,len(queue)) if queue[j][0]==v]
        new=[(u,queue[j][1],walk+queue[j][2][1:],c+queue[j][3]) for j in matched]
        selected.append([u,v]);matched_counts.append(len(matched));added_counts.append(len(new))
        zeros=[r for r in new if r[0]==r[1]]
        if zeros:
            witness=zeros[0][2];coeff=zeros[0][3];queue=queue[1:]+new
            states.append(rows(queue));lengths.append(len(queue));break
        queue=queue[1:]+new
    result={"n":[n],"edges":np.array(edges,dtype=int).reshape(-1,2),"B":B,"A":A,
            "queue_lengths":np.array(lengths,dtype=int),"selected_edges":np.array(selected,dtype=int).reshape(-1,2),
            "matched_counts":np.array(matched_counts,dtype=int),"added_counts":np.array(added_counts,dtype=int),
            "cycle":[bool(witness)],"witness":np.array(witness,dtype=int),"coefficients":coeff,
            "balance":B.T@coeff,"iterations":[len(selected)]}
    for i,s in enumerate(states):result[f"state_{i:03}"]=s
    assert bool(witness)==p1_has_cycle(B)==bool(dfs_cycle(n,edges))
    return result

def p2_has_cycle(sets):
    """Boolean CSR 的第 k 次方，表示恰好走 k 步能否到達。"""
    A=csr_matrix(sets,dtype=bool);A.eliminate_zeros()
    n=A.shape[0]
    if A.shape[1]!=n:raise ValueError("鄰接矩陣要是方陣。")
    P=A.copy()
    for k in range(1,n+1):
        if np.any(P.diagonal()):return True
        if P.nnz==0:return False
        if k<n:P=(P@A).tocsr()
    return False

def powers(n=4,edges=P2_EXAMPLE,max_power=None):
    n,edges=graph_input(n,edges);max_power=n if max_power is None else max_power
    if not isinstance(max_power,(int,np.integer)) or max_power<0:raise ValueError("max_power 要是非負整數。")
    B,A=matrices(n,edges);P=np.eye(n,dtype=object);S=csr_matrix(A,dtype=bool);Q=csr_matrix(np.eye(n,dtype=bool))
    counts=[];reach=[];diags=[];nnz=[];first=0
    for k in range(1,max_power+1):
        P=P@A;Q=(Q@S).tocsr()
        counts.append(P.copy());reach.append(Q.toarray().astype(int));diags.append(np.diag(P).copy());nnz.append(Q.nnz)
        if first==0 and any(np.diag(P)):first=k
    shape=(max_power,n,n);dshape=(max_power,n)
    result={"n":[n],"edges":np.array(edges,dtype=int).reshape(-1,2),"B":B,"A":A,
            "k":np.arange(1,max_power+1),"powers":np.array(counts,dtype=object).reshape(shape),
            "boolean_powers":np.array(reach,dtype=int).reshape(shape),
            "diagonals":np.array(diags,dtype=object).reshape(dshape),
            "traces":np.array([sum(x) for x in diags],dtype=object),"nnz":np.array(nnz,dtype=int),
            "first_detected":[first],"detected_in_window":[first>0],"graph_has_cycle":[bool(dfs_cycle(n,edges))]}
    assert p2_has_cycle(A)==bool(dfs_cycle(n,edges))
    if max_power>=n:assert (first>0)==bool(dfs_cycle(n,edges))
    return result

def circulation(reverse=False,scale=1):
    if not isinstance(scale,(int,np.integer)) or scale<=0:raise ValueError("scale 要是正整數。")
    edges=[(0,1),(1,2),(2,0)] if not reverse else [(0,1),(1,2),(0,2)]
    B,A=matrices(3,edges);c=np.array([1,1,1] if not reverse else [1,1,-1])*scale
    return {"edges":np.array(edges),"B":B,"A":A,"coefficients":c,"balance":B.T@c,
            "rank":[sp.Matrix(B).rank()],"nonnegative":[bool(np.all(c>=0))],"cycle":[bool(dfs_cycle(3,edges))]}

def exact_graph(n=8,m=10,seed=61,dag=False):
    if not isinstance(n,(int,np.integer)) or n<0 or not isinstance(m,(int,np.integer)) or m<0:
        raise ValueError("n、m 要是非負整數。")
    maximum=n*(n-1)//2 if dag else n*(n-1)
    if m>maximum:raise ValueError("指定邊數超過這種簡單圖的上限。")
    rng=random.Random(int(seed))
    if dag:
        order=list(range(n));rng.shuffle(order)
        candidates=[(order[i],order[j]) for i in range(n) for j in range(i+1,n)]
        return rng.sample(candidates,m)
    result=[]
    for code in rng.sample(range(maximum),m):
        u=code//(n-1);v=code%(n-1)
        if v>=u:v+=1
        result.append((u,v))
    return result

def generated(n=8,m=10,seed=61,dag=False):
    edges=exact_graph(n,m,seed,dag);d=representation(n,edges)
    d.update(cycle=[bool(dfs_cycle(n,edges))],p1=[p1_has_cycle(d["B"])],p2=[p2_has_cycle(d["A"])])
    return d

def original_generator_case(n=4,m=5,seed=0):
    if n<2 or m<0:raise ValueError("原產生器示範使用 n>=2、m>=0。")
    rng=np.random.RandomState(seed);rec=[];old=[];draws=[]
    for _ in range(m):
        while True:
            e=rng.randint(0,n,2)
            if e[0]!=e[1]:
                draws.append(e.tolist());key=f"{e[0]} {e[1]}"
                if not rec:rec.append(key)
                elif key not in rec:old.append(e.tolist());rec.append(key)
                break
    new=exact_graph(n,m,seed) if m<=n*(n-1) else []
    _,oldA=matrices(n,old);_,newA=matrices(n,new)
    return {"n":[n],"requested":[m],"old_edges":np.array(old,dtype=int).reshape(-1,2),
            "new_edges":np.array(new,dtype=int).reshape(-1,2),"eligible_draws":np.array(draws,dtype=int).reshape(-1,2),
            "counts":[len(old),len(new)],"old_A":oldA,"new_A":newA,
            "first_dropped":np.array(draws[:1],dtype=int).reshape(-1,2),
            "duplicates_dropped":[m-len(old)-(1 if m else 0)]}

def isolated_case(n=5,edges=((0,1),)):
    d=representation(n,edges);represented=max((max(e) for e in edges),default=-1)+1
    d.update(old_inferred_n=[represented],old_A=d["A"][:represented,:represented],
             old_B=d["B"][:,:represented],missing_vertices=np.arange(represented,n),
             cycle=[bool(dfs_cycle(n,edges))])
    return d

def dag_order(n=6,edges=((0,1),(0,2),(1,3),(2,3),(3,4))):
    n,edges=graph_input(n,edges);B,A=matrices(n,edges);adj=[[] for _ in range(n)];deg=np.zeros(n,dtype=int)
    for u,v in edges:adj[u].append(v);deg[v]+=1
    work=deque(np.flatnonzero(deg==0).tolist());order=[];hist=[deg.copy()]
    while work:
        u=work.popleft();order.append(u)
        for v in adj[u]:
            deg[v]-=1
            if deg[v]==0:work.append(v)
        hist.append(deg.copy())
    rest=[i for i in range(n) if i not in order];perm=order+rest
    return {"n":[n],"edges":np.array(edges,dtype=int).reshape(-1,2),"A":A,"B":B,"order":np.array(order,dtype=int),
            "remaining":np.array(rest,dtype=int),"degree_history":np.array(hist,dtype=int).reshape(-1,n) if n else np.zeros((1,0),dtype=int),
            "permutation":np.array(perm,dtype=int),"permuted_A":A[np.ix_(perm,perm)],"cycle":[len(order)<n]}

def relabeled(n=4,edges=P2_EXAMPLE,order=(2,0,3,1)):
    n,edges=graph_input(n,edges)
    if sorted(order)!=list(range(n)):raise ValueError("order 要把每個舊節點列一次。")
    B,A=matrices(n,edges);P=np.eye(n,dtype=int)[order];inv=np.argsort(order)
    changed=[(int(inv[u]),int(inv[v])) for u,v in edges];Bnew,Anew=matrices(n,changed)
    return {"n":[n],"edges":np.array(edges,dtype=int).reshape(-1,2),"order":np.array(order),"P":P,"A":A,"B":B,
            "new_edges":np.array(changed,dtype=int).reshape(-1,2),"A_new":Anew,"B_new":Bnew,
            "A_difference":Anew-P@A@P.T,"B_difference":Bnew-B@P.T,
            "cycle_before":[bool(dfs_cycle(n,edges))],"cycle_after":[bool(dfs_cycle(n,changed))]}

def closure(n=5,edges=((0,1),(1,2),(2,1),(2,3))):
    d=powers(n,edges,n);R=np.zeros((n,n),dtype=int);counts=[]
    for p in d["boolean_powers"]:
        R|=p;counts.append(int(R.sum()))
    d.update(positive_closure=R,reflexive_closure=R|np.eye(n,dtype=int),
             closure_nnz=np.array(counts,dtype=int))
    return d

def overflow(width=16,closed=False):
    if not isinstance(width,(int,np.integer)) or width<1:raise ValueError("width 要是正整數。")
    n=2*width+2;sink=n-1
    edges=[(0,i) for i in range(1,width+1)]
    edges += [(i,j) for i in range(1,width+1) for j in range(width+1,2*width+1)]
    edges += [(j,sink) for j in range(width+1,2*width+1)]
    if closed:edges.append((sink,0))
    _,A=matrices(n,edges);u=A.astype(np.uint8);exact=np.linalg.matrix_power(A,3);wrapped=np.linalg.matrix_power(u,3)
    boolean=(csr_matrix(A,dtype=bool)@csr_matrix(A,dtype=bool)@csr_matrix(A,dtype=bool)).toarray().astype(int)
    return {"n":[n],"edges":np.array(edges),"A":A,"width":[width],"sink":[sink],
            "A3_exact":exact,"A3_uint8":wrapped,"A3_boolean":boolean,
            "source_to_sink":[exact[0,sink],int(wrapped[0,sink]),int(boolean[0,sink])],
            "cycle":[bool(dfs_cycle(n,edges))]}

def ring_overflow(width=4,layers=5):
    if not isinstance(width,int) or width<1 or not isinstance(layers,int) or layers<2:
        raise ValueError("width>=1、layers>=2，並使用整數。")
    n=width*layers;edges=[(a*width+i,((a+1)%layers)*width+j) for a in range(layers) for i in range(width) for j in range(width)]
    _,A=matrices(n,edges);P=np.eye(n,dtype=object);U=np.eye(n,dtype=np.uint8)
    diag=[];wrap=[];nnz=[]
    for k in range(1,layers+1):
        P=P@A;U=U@A.astype(np.uint8);diag.append(np.diag(P));wrap.append(np.diag(U));nnz.append(np.count_nonzero(U))
    return {"n":[n],"edges":np.array(edges),"width":[width],"layers":[layers],"A":A,
            "diagonals_exact":np.array(diag,dtype=object),"diagonals_uint8":np.array(wrap,dtype=int),
            "uint8_nnz":np.array(nnz),"p2_boolean":[p2_has_cycle(A)],
            "uint8_detected":[any(np.any(x) for x in wrap)],"exact_detected":[any(any(x) for x in diag)]}

def sparse_storage(n=10000,reach=2):
    if not isinstance(n,int) or n<1 or not isinstance(reach,int) or reach<0:
        raise ValueError("n>=1、reach>=0，並使用整數。")
    src=[];dst=[]
    for jump in range(1,min(reach,n-1)+1):
        src.extend(range(n-jump));dst.extend(range(jump,n))
    S=csr_matrix((np.ones(len(src),dtype=bool),(src,dst)),shape=(n,n))
    return {"n":[n],"reach":[reach],"nnz":[S.nnz],"data":S.data,"indices":S.indices,"indptr":S.indptr,
            "buffer_bytes":[S.data.nbytes,S.indices.nbytes,S.indptr.nbytes],
            "total_csr_bytes":[S.data.nbytes+S.indices.nbytes+S.indptr.nbytes],
            "estimated_dense_bytes":[n*n,n*n*8]}

def helpers(value=9):
    a=[1,2];b=a;b.append(value);outer=[[1],[2]];shallow=outer.copy();shallow[0].append(value)
    X=np.array([[0,-1,1],[-1,1,0]]);r,c=np.where(X==-1)
    return {"alias_a":a,"alias_b":b,"nested_first":outer[0],"nested_second":outer[1],
            "shallow_first":shallow[0],"matrix":X,"where_rows":r,"where_columns":c}

def benchmark(sizes=(12,24,36),repeats=2,close=False):
    if repeats<1 or any(not isinstance(n,int) or n<2 for n in sizes):
        raise ValueError("測時使用至少 2 個節點與至少 1 次重複。")
    times=[];answers=[];nnzs=[]
    for n in sizes:
        edges=[(i,i+1) for i in range(n-1)]
        if close:edges.append((n-1,0))
        B,A=matrices(n,edges);functions=[lambda:p1_has_cycle(B),lambda:p2_has_cycle(A),lambda:bool(dfs_cycle(n,edges))]
        row=[];truth=[]
        for f in functions:
            stamps=[]
            for _ in range(repeats):
                start=time.perf_counter();ans=f();stamps.append(time.perf_counter()-start)
            row.append(float(np.median(stamps)));truth.append(ans)
        assert len(set(truth))==1
        times.append(row);answers.append(truth);nnzs.append(len(edges))
    return {"sizes":np.array(sizes),"edges":np.array(nnzs),"repeats":[repeats],"seconds":np.array(times),
            "answers":np.array(answers,dtype=int),"closed":[close]}

def build(output,seed=61):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);st=Store();cases=[]
    def save(name,kind,params):
        vals=globals()[kind](**params);keys=st.put(name,vals);cases.append({"name":name,"kind":kind,"parameters":params,"array_keys":keys})
    specs=[
      ("original","representation",dict(n=8,edges=ORIGINAL)),
      ("p1","p1_trace",dict(n=4,edges=P1_EXAMPLE)),
      ("p1_original","p1_trace",dict(n=8,edges=ORIGINAL)),
      ("p1_dag","p1_trace",dict(n=3,edges=[(0,1),(1,2),(0,2)])),
      ("p2","powers",dict(n=4,edges=P2_EXAMPLE,max_power=4)),
      ("original_powers","powers",dict(n=8,edges=ORIGINAL,max_power=8)),
      ("branch","powers",dict(n=5,edges=[(0,1),(0,2),(1,3),(2,3),(3,4)],max_power=4)),
      ("only_final","powers",dict(n=4,edges=[(0,1),(1,2),(2,0)],max_power=4)),
      ("long_cycle","powers",dict(n=6,edges=[(i,(i+1)%6) for i in range(6)],max_power=6)),
      ("chain","powers",dict(n=7,edges=[(i,i+1) for i in range(6)],max_power=7)),
      ("circulation","circulation",dict(reverse=False,scale=1)),
      ("signed","circulation",dict(reverse=True,scale=1)),
      ("hint","representation",dict(n=6,edges=HINT)),
      ("empty","representation",dict(n=0,edges=[])),
      ("one_empty","p1_trace",dict(n=1,edges=[])),
      ("self_loop","p1_trace",dict(n=1,edges=[(0,0)])),
      ("old_generator","original_generator_case",dict(n=4,m=5,seed=0)),
      ("isolates","isolated_case",dict(n=5,edges=[(0,1)])),
      ("topological","dag_order",dict(n=6,edges=[(0,1),(0,2),(1,3),(2,3),(3,4)])),
      ("relabel","relabeled",dict(n=4,edges=P2_EXAMPLE,order=[2,0,3,1])),
      ("closure","closure",dict(n=5,edges=[(0,1),(1,2),(2,1),(2,3)])),
      ("overflow","overflow",dict(width=16,closed=False)),
      ("ring_overflow","ring_overflow",dict(width=4,layers=5)),
      ("storage","sparse_storage",dict(n=10000,reach=2)),
      ("helpers","helpers",dict(value=9)),
      ("timing","benchmark",dict(sizes=[12,24,36],repeats=2,close=False))]
    for s in specs:save(*s)
    for i in range(8):
        n=3+i%4;m=min(n*(n-1)//2 if i%2 else n*(n-1),n+1)
        save(f"fresh{i+1}","generated",dict(n=n,m=m,seed=seed+i,dag=bool(i%2)))
    np.savez_compressed(output/"arrays.npz",**st.arrays)
    result={"seed":seed,"cases":cases,"array_count":len(st.arrays),"saved_values":sum(a.size for a in st.arrays.values()),
            "exact_arrays":st.exact,"float_keys":st.float_keys,"scipy_version":scipy.__version__,"training_updates":0}
    (output/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result,st.arrays

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",default="experiments/output/cycle-detection-homework-2021/main");p.add_argument("--seed",type=int,default=61)
    a=p.parse_args();r,_=build(a.output,a.seed)
    print(json.dumps({k:r[k] for k in ["seed","array_count","saved_values","scipy_version"]}))
