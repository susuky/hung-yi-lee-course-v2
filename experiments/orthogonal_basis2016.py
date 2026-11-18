"""Orthogonal bases and Gram-Schmidt: exact steps plus floating-point experiments."""
from pathlib import Path
import argparse,json,random
import numpy as np
import sympy as sp

def scalar(x):return x if isinstance(x,sp.Basic) else sp.sympify(str(x),rational=True)
def matrix(x):
    if isinstance(x,sp.MatrixBase):return x
    if isinstance(x,(list,tuple,np.ndarray)):return sp.Matrix(x)
    return sp.Matrix([[x]])
def columns(vectors):
    if not vectors or not vectors[0]:raise ValueError("請提供至少一個非空向量。")
    n=len(vectors[0])
    if any(len(v)!=n for v in vectors):raise ValueError("每個向量的分量數要相同。")
    U=sp.Matrix.hstack(*[sp.Matrix([scalar(x) for x in v]) for v in vectors])
    if any(x.is_real is not True for x in U):raise ValueError("本實驗使用實數向量。")
    return U
def simplify_dict(d):return {k:matrix(v).applyfunc(sp.simplify) for k,v in d.items()}

class Store:
    def __init__(self):self.arrays={};self.exact={};self.float_keys=[]
    def put(self,prefix,items,exact=True):
        for name,value in items.items():
            key=prefix+"_"+name
            if exact:
                m=matrix(value).applyfunc(sp.simplify)
                if m.rows*m.cols==0:continue
                self.exact[key]=[[str(x) for x in m.row(i)] for i in range(m.rows)]
                self.arrays[key]=np.array(m.evalf(),dtype=float).reshape(m.rows,m.cols)
            else:self.arrays[key]=np.asarray(value,dtype=float);self.float_keys.append(key)
    def save(self,out,metadata):
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"arrays.npz",**self.arrays)
        report={**metadata,"exact_arrays":self.exact,"float_keys":self.float_keys,
                "array_count":len(self.arrays),"saved_values":sum(a.size for a in self.arrays.values()),
                "training_updates":0}
        (out/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
        return report

def gram_schmidt(vectors):
    U=columns(vectors);n,k=U.shape
    kept=[];accepted=[];residuals=[];removed=[];norms=[];prefix_rank=[]
    coeff=sp.zeros(k,k);out={"U":U,"input_gram":U.T*U,"dimensions":sp.Matrix([n,k]),"input_rank":U.rank()}
    for j in range(k):
        u=U[:,j];w=sp.zeros(n,1)
        for index,v in zip(accepted,kept):
            a=sp.simplify(u.dot(v)/v.dot(v));coeff[index,j]=a;w+=a*v
        r=(u-w).applyfunc(sp.simplify);d=sp.simplify(r.dot(r))
        residuals.append(r);removed.append(w);norms.append(d)
        out[f"step{j+1}_input"]=u;out[f"step{j+1}_removed"]=w
        out[f"step{j+1}_residual"]=r;out[f"step{j+1}_squared_norm"]=d
        if d!=0:kept.append(r);accepted.append(j)
        V=sp.Matrix.hstack(*kept) if kept else sp.zeros(n,0)
        P=V*sp.diag(*[1/v.dot(v) for v in kept])*V.T if kept else sp.zeros(n)
        prefix_rank.append(V.cols)
        out[f"step{j+1}_prefix_projector"]=P
        out[f"step{j+1}_prefix_span_difference"]=P*U[:,:j+1]-U[:,:j+1]
        if kept:out[f"step{j+1}_prefix_gram"]=V.T*V
        assert U[:,:j+1].rank()==V.cols
        assert sp.simplify(P*U[:,:j+1]-U[:,:j+1])==sp.zeros(n,j+1)
    V=sp.Matrix.hstack(*kept) if kept else sp.zeros(n,0)
    d=sp.Matrix([v.dot(v) for v in kept]);D=sp.diag(*[1/x for x in d])
    Q=V*sp.diag(*[1/sp.sqrt(x) for x in d])
    T=D*V.T*U;R=Q.T*U;P=Q*Q.T
    out.update({"residuals":sp.Matrix.hstack(*residuals),"removed":sp.Matrix.hstack(*removed),
        "candidate_squared_norms":sp.Matrix(norms),"projection_coefficients":coeff,
        "accepted_indices":sp.Matrix([j+1 for j in accepted]),"prefix_ranks":sp.Matrix(prefix_rank),
        "V":V,"gram":V.T*V,"squared_norms":d,"Q":Q,"QTQ":Q.T*Q,
        "T":T,"VT":V*T,"R":R,"QR":Q*R,"P":P,"P_squared":P*P,"P_transpose":P.T,
        "rank":V.cols})
    assert sp.simplify(V*T-U)==sp.zeros(n,k)
    assert sp.simplify(Q*R-U)==sp.zeros(n,k)
    assert sp.simplify(Q.T*Q)==sp.eye(Q.cols)
    return simplify_dict(out)

def orthogonal_coordinates(vectors,x):
    V=columns(vectors);x=sp.Matrix([scalar(a) for a in x]);G=V.T*V
    if x.rows!=V.rows:raise ValueError("向量 x 要和基底有相同的分量數。")
    d=[G[i,i] for i in range(V.cols)]
    if any(t==0 for t in d) or G!=sp.diag(*d):raise ValueError("請使用非零、兩兩正交的方向。")
    D=sp.diag(*[1/t for t in d]);dots=V.T*x;c=D*dots
    Q=V*sp.diag(*[1/sp.sqrt(t) for t in d]);q=Q.T*x;P=V*D*V.T
    w=V*c;z=x-w
    return simplify_dict({"V":V,"x":x,"gram":G,"D":D,"dots":dots,"c":c,
        "components":V*sp.diag(*c),"Q":Q,"orthonormal_coefficients":q,
        "P":P,"w":w,"z":z,"residual_dots":V.T*z,"input_squared_norm":x.dot(x),
        "projected_squared_norm":w.dot(w),"residual_squared_norm":z.dot(z),
        "energy_terms":sp.Matrix([c[i]**2*d[i] for i in range(V.cols)])})

def project(vectors,x):
    out=gram_schmidt(vectors);x=sp.Matrix([scalar(a) for a in x]);Q=out["Q"]
    if x.rows!=Q.rows:raise ValueError("x 的分量數要和輸入方向相同。")
    w=out["P"]*x;z=x-w;V=out["V"];d=out["squared_norms"]
    c=sp.diag(*[1/t for t in d])*V.T*x
    out.update(simplify_dict({"x":x,"w":w,"z":z,"c":c,"q_coordinates":Q.T*x,
        "residual_dots":out["U"].T*z,"input_squared_norm":x.dot(x),
        "projected_squared_norm":w.dot(w),"residual_squared_norm":z.dot(z),
        "energy_terms":sp.Matrix([c[i]**2*d[i] for i in range(V.cols)])}))
    return out

def floating_gs(A,method="cgs"):
    A=np.asarray(A,dtype=float);n,k=A.shape;Q=np.zeros((n,k));R=np.zeros((k,k))
    for j in range(k):
        r=A[:,j].copy()
        if method=="cgs":
            R[:j,j]=Q[:,:j].T@A[:,j];r-=Q[:,:j]@R[:j,j]
        elif method=="mgs":
            for i in range(j):R[i,j]=Q[:,i]@r;r-=R[i,j]*Q[:,i]
        else:raise ValueError("method 使用 cgs 或 mgs。")
        R[j,j]=np.linalg.norm(r)
        if R[j,j]!=0:Q[:,j]=r/R[j,j]
    return Q,R

def stability(exponents):
    rows=[];saved={}
    for p in exponents:
        eps=10.0**(-int(p));A=np.vstack([np.ones(3),eps*np.eye(3)])
        for method in ["cgs","mgs","qr"]:
            Q,R=np.linalg.qr(A,mode="reduced") if method=="qr" else floating_gs(A,method)
            gram=Q.T@Q;reconstruction=Q@R
            ortho=np.linalg.norm(gram-np.eye(3),ord="fro")
            recon=np.linalg.norm(reconstruction-A,ord="fro")/np.linalg.norm(A,ord="fro")
            key=f"p{p}_{method}";saved[key+"_A"]=A;saved[key+"_Q"]=Q
            saved[key+"_R"]=R;saved[key+"_gram"]=gram;saved[key+"_reconstruction"]=reconstruction
            saved[key+"_errors"]=np.array([[ortho,recon]])
            rows.append([p,["cgs","mgs","qr"].index(method),eps,ortho,recon])
    saved["summary"]=np.array(rows,float);return saved

SOURCE3=[[1,2,3],[1,1,-1],[5,-4,1]]
SOURCE4=[[1,1,1,1],[2,1,0,1],[1,1,2,1]]
def build(out,seed=53,fresh_count=8):
    store=Store();rng=random.Random(seed);cases=[]
    coords=[("coordinate_source",SOURCE3,[3,2,1]),
            ("coordinate_partial",SOURCE3[:2],[3,2,1]),
            ("coordinate_scaled",[[2*a for a in SOURCE3[0]],[-3*a for a in SOURCE3[1]],[4*a for a in SOURCE3[2]]],[3,2,1])]
    for prefix,vectors,x in coords:
        store.put(prefix,orthogonal_coordinates(vectors,x))
        cases.append({"prefix":prefix,"kind":"orthogonal_coordinates","vectors":vectors,"x":x})
    fixed=[("source4",SOURCE4,[2,3,-1,5]),
        ("plane2",[[1,1],[1,0]],[3,2]),
        ("three3",[[1,1,0],[1,0,1],[0,1,1]],[2,-1,3]),
        ("dependent4",SOURCE4[:2]+[[5,3,1,3]],[2,3,-1,5]),
        ("zero_first",[[0,0],[1,1],[2,2],[1,-1]],[3,2]),
        ("reordered4",SOURCE4[::-1],[2,3,-1,5]),
        ("rescaled4",[[2*a for a in SOURCE4[0]],[-3*a for a in SOURCE4[1]],[4*a for a in SOURCE4[2]]],[2,3,-1,5])]
    for p in [2,4,8,12]:
        eps=sp.Rational(1,10**p)
        fixed.append((f"exact_near_p{p}",[[1,eps,0,0],[1,0,eps,0],[1,0,0,eps]],[1,2,3,4]))
    for i in range(fresh_count):
        while True:
            vectors=[[rng.randint(-3,3) for _ in range(4)] for _ in range(3)]
            if columns(vectors).rank()==3:break
        x=[rng.randint(-4,4) for _ in range(4)]
        fixed.append((f"fresh_{i:02}",vectors,x))
    for prefix,vectors,x in fixed:
        store.put(prefix,project(vectors,x))
        cases.append({"prefix":prefix,"kind":"gram_schmidt_projection","vectors":vectors,"x":x})
    exponents=[2,4,6,8,10,12,14,16];store.put("stability",stability(exponents),exact=False)
    metadata={"lesson_id":"orthogonal-basis-2016","seed":seed,"cases":cases,"fresh_cases":fresh_count,
      "floating_exponents":exponents,"floating_methods":["cgs","mgs","qr"],
      "source":{"video_id":"legacy-la2016-spring-t01-r026-1","slides":"la2016-orthogonal-basis-v3",
                "source3_page":7,"source4_page":14},
      "definitions":{"vectors":"Metadata vectors list columns; array U stacks those columns.",
        "projection_coefficients":"Entry (i,j) is coefficient of accepted original-index residual i removed from input j; unaccepted rows are zero.",
        "candidate_squared_norms":"Includes zero residuals from dependent inputs; accepted_indices is one-based.",
        "V":"Nonzero orthogonal residuals in input order.","T":"U=VT; full-rank input gives unit upper-triangular T.",
        "Q":"Each retained V column divided by its norm.","R":"Q.T U; U=QR.",
        "prefix":"At input j, accepted directions span the first j inputs; a zero residual adds no direction.",
        "stability_summary":"Columns: decimal exponent p, method index 0/1/2, epsilon, Frobenius orthogonality error, relative reconstruction error.",
        "exact":"SymPy exact rational/surd results; NPZ uses float64 values for plotting."}}
    return store.save(out,metadata),store.arrays
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="experiments/output/orthogonal-basis-2016/main")
    p.add_argument("--seed",type=int,default=53);p.add_argument("--fresh-count",type=int,default=8);a=p.parse_args()
    report,_=build(a.out,a.seed,a.fresh_count)
    print(json.dumps({k:report[k] for k in ["lesson_id","seed","array_count","saved_values","fresh_cases","training_updates"]},ensure_ascii=False),flush=True)
