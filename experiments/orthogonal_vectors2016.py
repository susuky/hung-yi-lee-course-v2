"""Exact calculations for Orthogonal Vectors, NTU Linear Algebra 2016."""
from pathlib import Path
import argparse,json,random
import numpy as np
import sympy as sp

def scalar(value):
    return value if isinstance(value,sp.Basic) else sp.sympify(str(value),rational=True)
def asmatrix(value):
    if isinstance(value,sp.MatrixBase):return value
    if isinstance(value,(list,tuple,np.ndarray)):return sp.Matrix(value)
    return sp.Matrix([[value]])
def family(vectors):
    if not vectors or not vectors[0]:raise ValueError("請提供至少一個非空向量。")
    n=len(vectors[0])
    if any(len(v)!=n for v in vectors):raise ValueError("所有向量要有相同的分量數。")
    V=sp.Matrix.hstack(*[sp.Matrix([scalar(x) for x in v]) for v in vectors])
    if any(x.is_real is not True for x in V):raise ValueError("本講義使用實數向量。")
    k=V.cols;G=sp.simplify(V.T*V);d=sp.Matrix([G[i,i] for i in range(k)])
    off=G-sp.diag(*d);pairs=[(i,j) for i in range(k) for j in range(i+1,k)]
    orth=all(x==0 for x in off);rank=V.rank();zeros=[int(x==0) for x in d]
    out={"V":V,"gram":G,"squared_norms":d,"norms":d.applyfunc(sp.sqrt),
         "off_diagonal":off,"zero_flags":sp.Matrix(zeros),
         "dimensions":sp.Matrix([n,k]),"rank":rank,"orthogonal_flag":int(orth),
         "independent_flag":int(rank==k),"orthonormal_flag":int(orth and all(x==1 for x in d))}
    if pairs:
        out.update({"pair_indices":sp.Matrix(pairs),
            "dot_terms":sp.Matrix([[V[r,i]*V[r,j] for r in range(n)] for i,j in pairs]),
            "pair_dots":sp.Matrix([G[i,j] for i,j in pairs])})
    null=V.nullspace()
    if null:out["nullspace_basis"]=sp.Matrix.hstack(*null)
    if V.rows==V.cols:out["determinant"]=sp.det(V)
    if not any(zeros):
        D=sp.diag(*[1/sp.sqrt(x) for x in d]);Q=sp.simplify(V*D)
        out.update({"normalization_diagonal":D,"Q":Q,"QTQ":sp.simplify(Q.T*Q),
                    "QQT":sp.simplify(Q*Q.T),"normalized_squared_norms":sp.ones(k,1)})
        if Q.rows==Q.cols:out["normalized_determinant"]=sp.simplify(sp.det(Q))
    return {key:sp.simplify(asmatrix(value)) for key,value in out.items()}

def combine(vectors,coefficients):
    out=family(vectors);V=out["V"];G=out["gram"];k=V.cols
    if len(coefficients)!=k:raise ValueError("係數數量要等於向量數量。")
    c=sp.Matrix([scalar(x) for x in coefficients])
    if any(x.is_real is not True for x in c):raise ValueError("係數請使用實數。")
    x=V*c;d=out["squared_norms"];energy=sp.Matrix([c[i]**2*d[i] for i in range(k)])
    cross=sp.Matrix([2*c[i]*c[j]*G[i,j] for i in range(k) for j in range(i+1,k)])
    out.update({"coefficients":c,"combination":x,"inner_products":sp.simplify(V.T*x),
        "diagonal_expected":sp.diag(*d)*c,"off_diagonal_coupling":out["off_diagonal"]*c,
        "energy_terms":energy,"energy_total":sum(energy),"cross_total":sum(cross),
        "combination_squared_norm":sp.simplify((x.T*x)[0])})
    if k>1:out["cross_terms"]=cross
    if out["orthogonal_flag"][0]==1 and not any(out["zero_flags"]):
        out["recovered_coefficients"]=sp.Matrix([sp.simplify((V.T*x)[i]/d[i]) for i in range(k)])
    return {key:sp.simplify(asmatrix(value)) for key,value in out.items()}

def parameter_vectors(a,b,c):
    a,b,c=map(scalar,(a,b,c))
    return [[a,b,0],[-b,a,0],[0,0,c]]

def parameter_scan(parameters):
    if not parameters or any(len(p)!=3 for p in parameters):raise ValueError("每組參數請填 a、b、c 三個數。")
    rows=[family(parameter_vectors(*p)) for p in parameters]
    out={"parameters":sp.Matrix([[scalar(x) for x in p] for p in parameters]),
         "squared_norms":sp.Matrix.vstack(*[r["squared_norms"].T for r in rows]),
         "ranks":sp.Matrix([r["rank"][0] for r in rows]),
         "orthogonal_flags":sp.Matrix([r["orthogonal_flag"][0] for r in rows]),
         "independent_flags":sp.Matrix([r["independent_flag"][0] for r in rows]),
         "orthonormal_flags":sp.Matrix([r["orthonormal_flag"][0] for r in rows]),
         "zero_counts":sp.Matrix([sum(r["zero_flags"]) for r in rows])}
    return out

class Store:
    def __init__(self):self.arrays={};self.exact={};self.float_keys=[]
    def put(self,prefix,items,exact=True):
        for name,value in items.items():
            key=prefix+"_"+name
            if exact:
                m=asmatrix(value).applyfunc(sp.simplify)
                if m.rows*m.cols==0:continue
                self.exact[key]=[[str(x) for x in m.row(i)] for i in range(m.rows)]
                self.arrays[key]=np.array(m.evalf(),dtype=float).reshape(m.rows,m.cols)
            else:self.arrays[key]=np.asarray(value,dtype=float);self.float_keys.append(key)
    def save(self,out,metadata):
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"arrays.npz",**self.arrays)
        record={**metadata,"exact_arrays":self.exact,"float_keys":self.float_keys,
                "array_count":len(self.arrays),"saved_values":sum(x.size for x in self.arrays.values()),
                "training_updates":0}
        (out/"results.json").write_text(json.dumps(record,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
        return record

SOURCE=[[1,2,3],[1,1,-1],[5,-4,1]]
HADAMARD=[[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]]
def build(out,seed=52,fresh_count=8):
    store=Store();families=[];rng=random.Random(seed)
    fixed=[
        ("source",SOURCE,[1,-2,3]),
        ("zero_extended",SOURCE+[[0,0,0]],[1,-2,3,7]),
        ("singleton_nonzero",[[2,-1,2]],[3]),
        ("singleton_zero",[[0,0,0]],[5]),
        ("independent_nonorthogonal",[[1,0],[1,1]],[1,2]),
        ("unit_nonorthogonal",[[1,0],["sqrt(2)/2","sqrt(2)/2"]],[1,2]),
        ("hadamard",HADAMARD,[1,2,-1,1]),
        ("partial_source",SOURCE[:2],[1,-2])]
    for prefix,vectors,coefficients in fixed:
        store.put(prefix,combine(vectors,coefficients))
        families.append({"prefix":prefix,"vectors":vectors,"coefficients":coefficients,"kind":"fixed"})
    parameters=[[2,1,3],[0,0,3],[2,1,0],[0,0,0],[-1,2,-3]]
    for i in range(fresh_count):
        p=[rng.randint(-4,4) for _ in range(3)]
        vectors=parameter_vectors(*p);coefficients=[rng.randint(-3,3) for _ in range(3)]
        prefix=f"fresh_{i:02d}";store.put(prefix,combine(vectors,coefficients))
        families.append({"prefix":prefix,"vectors":[[int(x) for x in v] for v in vectors],
            "coefficients":coefficients,"parameters":p,"kind":"fresh"})
        parameters.append(p)
    store.put("scan",parameter_scan(parameters))
    metadata={"lesson_id":"orthogonal-vectors-2016","seed":seed,"families":families,
        "parameter_scan_inputs":parameters,"fresh_cases":fresh_count,
        "source":{"video_id":"legacy-la2016-spring-t01-r025-1","slides":"la2016-orthogonal-vector-v2",
            "vectors":SOURCE,"recording_pages":[1,2,3,4]},
        "definitions":{"V":"Input vectors are columns of V; metadata vectors lists columns.",
            "gram":"V.T * V; off-diagonal entries test pairwise orthogonality.",
            "pair_indices":"Zero-based pairs i < j. dot_terms sums each row.",
            "Q":"Each nonzero column of V divided by its own norm; also saved for nonorthogonal inputs.",
            "energy_terms":"c_i^2 * ||v_i||^2; cross_total is 2 * sum_{i<j} c_i*c_j*(v_i dot v_j).",
            "exact":"All expressions are SymPy rational/surd values; NPZ contains float64 display values."}}
    report=store.save(out,metadata)
    return report,store.arrays

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="experiments/output/orthogonal-vectors-2016/main")
    p.add_argument("--seed",type=int,default=52);p.add_argument("--fresh-count",type=int,default=8);a=p.parse_args()
    report,_=build(a.out,a.seed,a.fresh_count)
    print(json.dumps({k:report[k] for k in ["lesson_id","seed","array_count","saved_values","fresh_cases","training_updates"]},ensure_ascii=False),flush=True)
