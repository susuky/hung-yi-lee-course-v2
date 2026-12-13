"""PageRank: exact source examples and editable probability experiments."""
from pathlib import Path
import argparse,json
import numpy as np
import sympy as sp

class Store:
    def __init__(self):
        self.arrays={};self.exact={};self.float_keys=[]
    def put(self,prefix,values,exact=False):
        keys=[]
        for name,value in values.items():
            key=prefix+"_"+name
            if exact:
                M=value if isinstance(value,sp.MatrixBase) else sp.Matrix([[sp.sympify(value)]])
                self.arrays[key]=np.array(M.evalf(17),dtype=float)
                self.exact[key]={"shape":list(M.shape),"values":[[str(z) for z in row] for row in M.tolist()]}
            else:
                self.arrays[key]=np.asarray(value,dtype=float)
                if key not in self.float_keys:self.float_keys.append(key)
            keys.append(key)
        return keys

def presets(exact=False):
    R=sp.Rational
    A=sp.Matrix([[0,0,1,R(1,2)],[R(1,3),0,0,0],[R(1,3),R(1,2),0,R(1,2)],[R(1,3),R(1,2),0,0]])
    B=sp.Matrix([[0,1,0,0,0],[1,0,0,0,0],[0,0,0,1,R(1,2)],[0,0,1,0,R(1,2)],[0,0,0,0,0]])
    D=A.copy();D[:,2]=sp.zeros(4,1)
    C=sp.Matrix([[0,1],[1,0]])
    N=sp.Matrix([[0,R(1,2),R(1,2)],[0,0,R(1,2)],[1,R(1,2),0]])
    E=sp.zeros(5);E[:4,:4]=A;E[0,2]=R(1,2);E[4,2]=R(1,2);E[2,4]=1
    F=sp.zeros(6);F[:5,:5]=E;F[:5,5]=sp.ones(5,1)/5
    J=sp.Matrix([[0,0,0],[1,0,0],[0,1,0]])
    data={"A4":A,"B5":B,"dangling":D,"cycle":C,"non_diag":N,"ref5":E,"ref6":F,"nilpotent":J,"identity":sp.eye(3)}
    return data if exact else {k:np.array(v,dtype=float) for k,v in data.items()}

def probability(value,n,name="probability"):
    x=np.ones(n)/n if value is None else np.asarray(value,dtype=float).reshape(-1)
    if x.shape!=(n,) or not np.all(np.isfinite(x)) or np.any(x<0) or not np.isclose(x.sum(),1,rtol=0,atol=1e-12):
        raise ValueError(name+" needs n nonnegative finite entries with sum 1.")
    return x

def link_input(raw):
    A=np.asarray(raw,dtype=float)
    if A.ndim!=2 or A.shape[0]!=A.shape[1] or not A.size or not np.isfinite(A).all() or np.any(A<0):
        raise ValueError("Use a finite nonnegative square link matrix.")
    sums=A.sum(axis=0)
    if not np.all(np.isclose(sums,0,atol=1e-12)|np.isclose(sums,1,atol=1e-12)):
        raise ValueError("Each raw column must sum to 1, or be zero for a dangling page.")
    return A

def edges_matrix(n,edges):
    if not isinstance(n,(int,np.integer)) or n<1:raise ValueError("n must be a positive integer.")
    W=np.zeros((n,n))
    for edge in edges:
        if len(edge) not in [2,3]:raise ValueError("Edges are (source,destination[,weight]), using zero-based pages.")
        j,i=edge[:2];weight=1. if len(edge)==2 else float(edge[2])
        if not isinstance(j,(int,np.integer)) or not isinstance(i,(int,np.integer)) or not 0<=j<n or not 0<=i<n or not np.isfinite(weight) or weight<=0:
            raise ValueError("Use valid page indices and positive finite link weights.")
        W[i,j]+=weight
    degree=W.sum(axis=0);A=np.zeros_like(W)
    active=degree>0;A[:,active]=W[:,active]/degree[active]
    return A

def repaired(raw,w=None):
    A=link_input(raw);n=len(A);w=probability(w,n,"dangling distribution")
    dangling=np.isclose(A.sum(axis=0),0,atol=1e-12).astype(float)
    return A+np.outer(w,dangling),dangling

def google_matrix(raw,m=.15,v=None,w=None):
    if not np.isfinite(m) or not 0<=m<=1:raise ValueError("m is teleport probability between 0 and 1.")
    A=link_input(raw);n=len(A);v=probability(v,n,"teleport distribution")
    w=v.copy() if w is None else probability(w,n,"dangling distribution")
    S,d=repaired(A,w);M=(1-m)*S+m*np.outer(v,np.ones(n))
    return S,M,v,w,d

def stationary(M):
    M=np.asarray(M,dtype=float);n=len(M)
    if np.linalg.matrix_rank(M-np.eye(n),tol=1e-10)!=n-1:
        raise ValueError("The stationary distribution is not unique for this matrix.")
    K=M-np.eye(n);b=np.zeros(n);K[-1,:]=1;b[-1]=1
    return np.linalg.solve(K,b)

def history(M,x0,steps=60):
    M=np.asarray(M,dtype=float);x=probability(x0,len(M),"initial distribution")
    if not isinstance(steps,(int,np.integer)) or steps<0:raise ValueError("steps must be a nonnegative integer.")
    rows=[x.copy()]
    for _ in range(steps):x=M@x;rows.append(x.copy())
    return np.array(rows)

def analyze(raw,m=.15,v=None,x0=None,steps=60,w=None):
    A=link_input(raw);n=len(A);S,M,v,w,d=google_matrix(A,m,v,w)
    start=probability(x0,n,"initial distribution");H=history(M,start,steps)
    residuals=np.sum(np.abs(H@M.T-H),axis=1)
    eig=np.linalg.eigvals(M)
    vals={"raw":A,"S":S,"M":M,"v":v,"w":w,"dangling":d,"m":[m],"x0":start,
          "steps":np.arange(steps+1),"history":H,"mass":H.sum(axis=1),"minimum":H.min(axis=1),
          "column_sums":M.sum(axis=0),"residuals":residuals,
          "eigenvalues":np.c_[eig.real,eig.imag],
          "incoming_count":(A>0).sum(axis=1),"outgoing_count":(A>0).sum(axis=0),
          "stationary_system_rank":[np.linalg.matrix_rank(M-np.eye(n),tol=1e-10)]}
    if vals["stationary_system_rank"][0]==n-1:
        q=stationary(M);errors=np.sum(np.abs(H-q),axis=1)
        vals.update({"q":q,"errors":errors,"stationary_residual":M@q-q})
        if m>0:
            rho=1-m
            vals.update({"error_bound":rho**np.arange(steps+1)*errors[0],
                         "universal_bound":2*rho**np.arange(steps+1),
                         "posterior_bound":residuals/m,
                         "next_error_bound":rho*residuals/m,
                         "contraction":[rho]})
    return vals

def raw_trace(raw,x0=None,steps=30):
    A=link_input(raw);start=probability(x0,len(A));H=history(A,start,steps)
    vals={"raw":A,"x0":start,"history":H,"steps":np.arange(steps+1),"mass":H.sum(axis=1),
          "column_sums":A.sum(axis=0),"lost_mass":np.r_[0,-np.diff(H.sum(axis=1))]}
    eigenvalues,vectors=np.linalg.eig(A)
    rho=float(np.max(np.abs(eigenvalues)));vals["spectral_radius"]=[rho]
    if rho>1e-12:
        index=int(np.argmin(np.abs(eigenvalues-rho)));q=vectors[:,index].real
        if q.sum()<0:q=-q
        q=q/q.sum()
        vals.update({"perron":q,"perron_residual":A@q-rho*q})
    return vals

def flow(raw,x0=None):
    A=link_input(raw);x=probability(x0,len(A));contributions=A*x[np.newaxis,:]
    return {"raw":A,"x0":x,"contributions":contributions,"next":contributions.sum(axis=1),
            "sent":contributions.sum(axis=0),"incoming_count":(A>0).sum(axis=1),"outgoing_count":(A>0).sum(axis=0)}

def family(alpha=.35):
    if not np.isfinite(alpha) or not 0<=alpha<=1:raise ValueError("alpha must be between 0 and 1.")
    A=presets()["B5"];p=np.array([.5,.5,0,0,0]);q=np.array([0,0,.5,.5,0])
    x=alpha*p+(1-alpha)*q
    return {"raw":A,"basis":np.c_[p,q],"alpha":[alpha],"q":x,"residual":A@x-x,
            "mixing_grid":np.linspace(0,1,11),
            "mixtures":np.array([t*p+(1-t)*q for t in np.linspace(0,1,11)])}

def two_starts(raw,m=.15,v=None,p=None,q=None,steps=50,w=None):
    A=link_input(raw);n=len(A);p=probability(np.eye(n)[0] if p is None else p,n)
    q=probability(np.eye(n)[-1] if q is None else q,n)
    S,M,v,w,d=google_matrix(A,m,v,w);Hp=history(M,p,steps);Hq=history(M,q,steps)
    distance=np.sum(np.abs(Hp-Hq),axis=1);rho=1-m
    return {"raw":A,"S":S,"M":M,"v":v,"w":w,"dangling":d,"m":[m],"p":p,"q_start":q,
            "steps":np.arange(steps+1),"history_p":Hp,"history_q":Hq,"distance":distance,
            "bound":rho**np.arange(steps+1)*distance[0]}

def damping_sweep(raw,values=(0,.05,.15,.35,.65,1),v=None):
    A=link_input(raw);ms=np.asarray(values,dtype=float)
    qs=[];lambda2=[]
    for m in ms:
        S,M,vv,ww,d=google_matrix(A,float(m),v)
        qs.append(stationary(M))
        ev=np.sort(np.abs(np.linalg.eigvals(M)))[::-1];lambda2.append(ev[1] if len(ev)>1 else 0)
    return {"raw":A,"m_values":ms,"scores":np.array(qs),"second_magnitudes":lambda2,"rho_bounds":1-ms}

def stopping(raw,m=.15,v=None,x0=None,tolerance=1e-8,max_steps=2000,w=None):
    if not np.isfinite(tolerance) or tolerance<=0 or not 0<m<=1:raise ValueError("Use positive tolerance and 0 < m <= 1.")
    A=link_input(raw);S,M,v,w,d=google_matrix(A,m,v,w);x=probability(x0,len(A))
    H=[x.copy()];bounds=[]
    for k in range(max_steps+1):
        y=M@x;bound=float(np.sum(np.abs(y-x))/m);bounds.append(bound)
        if bound<=tolerance or k==max_steps:break
        x=y;H.append(x.copy())
    H=np.array(H);q=stationary(M);err=np.sum(np.abs(H-q),axis=1);rho=1-m
    return {"raw":A,"S":S,"M":M,"v":v,"w":w,"dangling":d,"m":[m],"q":q,"x0":H[0],
            "history":H,"steps":np.arange(len(H)),"errors":err,"posterior_bound":bounds,
            "residuals":np.array(bounds)*m,"error_bound":rho**np.arange(len(H))*err[0],
            "universal_bound":2*rho**np.arange(len(H)),"next_error_bound":rho*np.array(bounds),
            "tolerance":[tolerance],"stop_step":[len(H)-1],"converged":[bounds[-1]<=tolerance]}

def storage_counts(page_counts=(1000,10000,1000000),links_per_page=4):
    n=np.asarray(page_counts,dtype=float)
    if np.any(n<1) or np.any(n!=np.floor(n)) or not np.isfinite(n).all() or not isinstance(links_per_page,(int,np.integer)) or links_per_page<1:
        raise ValueError("Use positive integer page counts and links per page.")
    E=n*links_per_page
    return {"n":n,"edges":E,"dense_values":n*n,"edge_and_vector_values":3*E+3*n,
            "dense_bytes":8*n*n,"edge_and_vector_bytes":8*(3*E+3*n),"links_per_page":[links_per_page]}

def sparse_case(n=80,links_per_page=3,seed=56,dangling_every=11,m=.15,steps=40):
    if n<2 or links_per_page<1 or dangling_every<0:raise ValueError("Use n>=2, links_per_page>=1 and dangling_every>=0.")
    rng=np.random.default_rng(seed);edges=[]
    for j in range(n):
        if dangling_every and j%dangling_every==0:continue
        destinations=rng.choice(n,size=min(links_per_page,n),replace=False)
        weights=rng.integers(1,5,size=len(destinations))
        edges.extend((j,int(i),int(w)) for i,w in zip(destinations,weights))
    A=edges_matrix(n,edges);v=rng.random(n);v/=v.sum();x=rng.random(n);x/=x.sum()
    S,M,v,w,d=google_matrix(A,m,v);source,dest=np.nonzero(A.T)
    weights=A[dest,source];sparse=[x.copy()];dense=[x.copy()]
    for _ in range(steps):
        current=sparse[-1];linked=np.bincount(dest,weights=weights*current[source],minlength=n)
        sparse.append((1-m)*(linked+w*np.dot(d,current))+m*v*current.sum())
        dense.append(M@dense[-1])
    spH=np.array(sparse);deH=np.array(dense)
    return {"raw":A,"S":S,"M":M,"v":v,"w":w,"dangling":d,"m":[m],"x0":x,
            "edge_source":source,"edge_destination":dest,"edge_weight":weights,"steps":np.arange(steps+1),
            "sparse_history":spH,"dense_history":deH,"difference":np.max(np.abs(spH-deH),axis=1),
            "mass":spH.sum(axis=1),"final":spH[-1],"edges_input":np.array(edges).reshape(-1,3),
            "n":[n],"edge_count":[len(source)]}

def permuted(raw,order=(2,1,0,3),m=.15,v=None):
    A=link_input(raw);n=len(A);order=np.asarray(order,dtype=int)
    if sorted(order.tolist())!=list(range(n)):raise ValueError("order must list each old page index once.")
    S,M,v,w,d=google_matrix(A,m,v);P=np.eye(n)[order];q=stationary(M)
    Anew=P@A@P.T;vnew=P@v;Snew,Mnew,_,_,_=google_matrix(Anew,m,vnew,P@w)
    qnew=stationary(Mnew)
    return {"raw":A,"M":M,"q":q,"P":P,"order":order,"raw_new":Anew,"M_new":Mnew,"v_new":vnew,
            "q_new":qnew,"expected":P@q,"difference":qnew-P@q}

def finite_series(raw,m=.15,v=None,terms=12,w=None):
    if not isinstance(terms,(int,np.integer)) or terms<1 or not 0<m<=1:raise ValueError("Use terms>=1 and 0 < m <= 1.")
    A=link_input(raw);S,M,v,w,d=google_matrix(A,m,v,w);rho=1-m;term=v.copy();summed=np.zeros(len(A))
    partial=[];pieces=[]
    for k in range(terms):
        piece=m*rho**k*term;pieces.append(piece);summed+=piece;partial.append(summed.copy());term=S@term
    partial=np.array(partial);q=stationary(M)
    return {"raw":A,"S":S,"M":M,"v":v,"w":w,"dangling":d,"m":[m],"q":q,
            "terms":np.arange(1,terms+1),"pieces":np.array(pieces),"partial":partial,
            "mass":partial.sum(axis=1),"errors":np.sum(np.abs(partial-q),axis=1),"remaining_mass":rho**np.arange(1,terms+1)}

def exact_case(raw,m=sp.Rational(0),v=None,w=None):
    A=sp.Matrix(raw);n=A.rows;m=sp.sympify(m);v=sp.ones(n,1)/n if v is None else sp.Matrix(v)
    w=v if w is None else sp.Matrix(w);d=sp.Matrix([[int(sum(A[:,j])==0) for j in range(n)]])
    S=A+w*d;M=(1-m)*S+m*v*sp.ones(1,n);K=M-sp.eye(n);basis=K.nullspace()
    x0=sp.ones(n,1)/n;states=[x0]
    for _ in range(3):states.append(M*states[-1])
    vals={"raw":A,"S":S,"M":M,"v":v,"w":w,"dangling":d,"m":m,
          "column_sums":sp.ones(1,n)*M,"left_fixed":sp.ones(1,n)*M-sp.ones(1,n),
          "stationary_system_rref":K.rref()[0],"stationary_system_rank":K.rank(),"stationary_dimension":len(basis),
          "stationary_basis":sp.Matrix.hstack(*basis),"first_steps":sp.Matrix.hstack(*states).T,
          "characteristic_coefficients":sp.Matrix([M.charpoly().all_coeffs()])}
    if len(basis)==1:
        q=sp.simplify(basis[0]/sum(basis[0]));vals.update({"q":q,"stationary_residual":M*q-q,"q_mass":sum(q)})
    return vals

def build(output,seed=56,fresh_count=8):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);st=Store();cases=[];P=presets();E=presets(True)
    def save(name,kind,parameters,values,exact=False):
        st.put(name,values,exact);cases.append({"name":name,"kind":kind,"parameters":parameters,"exact":exact})
    m=sp.Rational(3,20)
    exact_specs=[("base","A4",0,None),("damped","A4",m,None),("b5","B5",0,None),("b5damped","B5",m,None),
                 ("repaired","dangling",m,None),("personalized","A4",m,[sp.Rational(7,10)]+[sp.Rational(1,10)]*3),
                 ("cycle","cycle",0,None),("cycle_damped","cycle",m,None),("non_diag","non_diag",m,None),
                 ("ref5raw","ref5",0,None),("ref5","ref5",m,None),("ref6raw","ref6",0,None),("ref6","ref6",m,None),
                 ("zerov","identity",m,[1,0,0])]
    for name,key,teleport,v in exact_specs:
        vals=exact_case(E[key],teleport,v);save("exact_"+name,"exact_case",{"preset":key,"m":str(teleport),"v":None if v is None else [str(z) for z in v]},vals,True)
    def trace(name,key,m=.15,**kw):
        args={"raw":P[key].tolist(),"m":m,**kw};save(name,"analyze",args,analyze(**args))
    trace("base","A4",0,steps=40);trace("damped","A4")
    trace("cycle","cycle",0,x0=[1,0],steps=20);trace("cycle_damped","cycle",.15,x0=[1,0],steps=40)
    trace("b5","B5",0,steps=30);trace("b5damped","B5",.15,x0=[.24,.31,.08,.18,.19])
    trace("repaired","dangling");trace("personalized","A4",.15,v=[.7,.1,.1,.1])
    trace("zerov","identity",.15,v=[1,0,0],steps=50);trace("non_diag","non_diag",.15,x0=[1,0,0],steps=40)
    trace("ref5raw","ref5",0);trace("ref5","ref5");trace("ref6raw","ref6",0);trace("ref6","ref6")
    save("flow","flow",{"raw":P["A4"].tolist(),"x0":[.25]*4},flow(P["A4"],[.25]*4))
    save("family","family",{"alpha":.35},family(.35))
    save("dangling","raw_trace",{"raw":P["dangling"].tolist(),"steps":30},raw_trace(P["dangling"],steps=30))
    save("nilpotent","raw_trace",{"raw":P["nilpotent"].tolist(),"x0":[1,0,0],"steps":5},raw_trace(P["nilpotent"],[1,0,0],5))
    save("twostarts","two_starts",{"raw":P["B5"].tolist(),"m":.15,"steps":50},two_starts(P["B5"],steps=50))
    save("groups","two_starts",{"raw":P["B5"].tolist(),"m":0,"p":[.4,.4,.1,.1,0],"q":[.05,.05,.45,.45,0],"steps":12},
         two_starts(P["B5"],0,p=[.4,.4,.1,.1,0],q=[.05,.05,.45,.45,0],steps=12))
    save("sweep","damping_sweep",{"raw":P["A4"].tolist(),"values":[0,.05,.15,.35,.65,1]},damping_sweep(P["A4"]))
    save("stop","stopping",{"raw":P["B5"].tolist(),"m":.15,"x0":[1,0,0,0,0],"tolerance":1e-8},stopping(P["B5"],x0=[1,0,0,0,0]))
    save("sparse","sparse_case",{"n":80,"links_per_page":3,"seed":seed,"dangling_every":11,"m":.15,"steps":40},sparse_case(seed=seed))
    save("storage","storage_counts",{"page_counts":[1000,10000,1000000],"links_per_page":4},storage_counts())
    save("permute","permuted",{"raw":P["A4"].tolist(),"order":[2,1,0,3],"m":.15},permuted(P["A4"]))
    save("series","finite_series",{"raw":P["A4"].tolist(),"m":.15,"terms":12},finite_series(P["A4"]))
    rng=np.random.default_rng(seed)
    for i in range(fresh_count):
        n=3+i%5;edges=[]
        for j in range(n):
            if i%3==0 and j==n-1:continue
            dest=rng.choice(n,size=int(rng.integers(1,n+1)),replace=False)
            edges.extend((j,int(k),int(rng.integers(1,6))) for k in dest)
        raw=edges_matrix(n,edges);v=rng.random(n);v/=v.sum();x=rng.random(n);x/=x.sum()
        params={"raw":raw.tolist(),"m":[.05,.15,.4,1][i%4],"v":v.tolist(),"x0":x.tolist(),"steps":60}
        save("fresh"+str(i+1),"analyze",params,analyze(**params))
    checks=[]
    for case in cases:
        pre=case["name"]+"_";a=st.arrays
        if pre+"stationary_residual" in a:
            value=float(np.max(np.abs(a[pre+"stationary_residual"])))
            assert value<1e-10;checks.append({"name":pre+"stationary","max_absolute":value})
        if pre+"M" in a:
            col=float(np.max(np.abs(a[pre+"M"].sum(axis=0)-1)))
            assert col<1e-12;checks.append({"name":pre+"column_mass","max_absolute":col})
        if pre+"posterior_bound" in a:
            difference=float(np.max(a[pre+"errors"]-a[pre+"posterior_bound"]))
            assert difference<1e-11;checks.append({"name":pre+"posterior_bound","max_excess":difference})
        if pre+"error_bound" in a:
            difference=float(np.max(a[pre+"errors"]-a[pre+"error_bound"]))
            assert difference<1e-11;checks.append({"name":pre+"contraction_bound","max_excess":difference})
    assert np.max(st.arrays["sparse_difference"])<1e-13
    assert np.allclose(st.arrays["series_errors"],st.arrays["series_remaining_mass"],atol=2e-14)
    assert np.allclose(st.arrays["permute_difference"],0,atol=1e-14)
    np.savez_compressed(output/"arrays.npz",**st.arrays)
    report={"status":"passed","seed":seed,"fresh_cases":fresh_count,"cases":cases,"exact_arrays":st.exact,"float_keys":st.float_keys,
            "checks":checks,"array_count":len(st.arrays),"saved_values":sum(x.size for x in st.arrays.values()),"training_updates":0,
            "convention":"A[i,j] moves probability from j to i; m is teleport probability."}
    (output/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report,st.arrays

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",default="experiments/output/pagerank-2016/main");parser.add_argument("--seed",type=int,default=56)
    args=parser.parse_args();report,_=build(args.output,args.seed)
    print(json.dumps({k:report[k] for k in ["status","seed","fresh_cases","array_count","saved_values"]}))
