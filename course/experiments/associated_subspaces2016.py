
"""Exact matrices for Lee's 2016 Associated Subspaces lecture."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
import argparse,json,datetime
import numpy as np

OUT=Path("experiments/output/associated-subspaces2016")
BASE="20261116-fortyfirst-associated-subspaces2016"
A_SOURCE=[[3,1,-2,1,5],[1,0,1,0,1],[-5,-2,5,-5,-3],[-2,-1,3,2,-10]]
B_SOURCE=[[1,2,-1,2,1,2],[-1,-2,1,2,3,6],[2,4,-3,2,0,3],[-3,-6,2,0,3,9]]

def matrix(a):return [[F(x) for x in row] for row in a]
def identity(n):return [[F(i==j) for j in range(n)] for i in range(n)]
def transpose(a):return [list(c) for c in zip(*a)]
def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def matmul(a,b):return [[dot(row,col) for col in transpose(b)] for row in a]
def matvec(a,x):return [dot(row,x) for row in a]
def floating(a):return np.asarray(a,dtype=np.float64)
def qjson(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,dict):return {str(k):qjson(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [qjson(v) for v in x]
    return x
def save_json(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(qjson(x),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def rref(a,trace=True):
    r=matrix(a);m=len(r);n=len(r[0]);e=identity(m);pivots=[];steps=[]
    def record(op):
        if trace:steps.append({"operation":op,"matrix":[row.copy() for row in r],"left_matrix":[row.copy() for row in e]})
    record({"kind":"initial"});row=0
    for col in range(n):
        j=next((k for k in range(row,m) if r[k][col]),None)
        if j is None:continue
        if j!=row:
            r[row],r[j]=r[j],r[row];e[row],e[j]=e[j],e[row]
            record({"kind":"swap","rows":[row,j]})
        scale=r[row][col]
        if scale!=1:
            r[row]=[x/scale for x in r[row]];e[row]=[x/scale for x in e[row]]
            record({"kind":"scale","row":row,"factor":1/scale})
        for k in range(m):
            if k==row:continue
            t=r[k][col]
            if t:
                r[k]=[x-t*y for x,y in zip(r[k],r[row])]
                e[k]=[x-t*y for x,y in zip(e[k],e[row])]
                record({"kind":"add","target":k,"source":row,"factor":-t})
        pivots.append(col);row+=1
        if row==m:break
    return {"matrix":r,"pivots":pivots,"E":e,"steps":steps}
def rank(a):return len(rref(a,False)["pivots"])
def null_basis(a):
    rr=rref(a,False);r=rr["matrix"];p=rr["pivots"];n=len(a[0]);free=[j for j in range(n) if j not in p]
    vectors=[]
    for j in free:
        x=[F(0)]*n;x[j]=F(1)
        for i,k in enumerate(p):x[k]=-r[i][j]
        vectors.append(x)
    return {"free":free,"vectors":vectors,"columns":transpose(vectors) if vectors else [[] for _ in range(n)]}
def inverse(a):
    n=len(a);r=rref([x+y for x,y in zip(matrix(a),identity(n))],False)["matrix"]
    if [row[:n] for row in r]!=identity(n):raise ValueError("Matrix is singular")
    return [row[n:] for row in r]
def solve(a,b):
    n=len(a[0]);rr=rref([row+[F(y)] for row,y in zip(matrix(a),b)],False)
    bad=[i for i,row in enumerate(rr["matrix"]) if not any(row[:n]) and row[n]]
    out={"consistent":not bad,"augmented_rref":rr["matrix"],"contradiction_rows":bad}
    if not bad:
        x=[F(0)]*n
        for i,p in enumerate(rr["pivots"]):x[p]=rr["matrix"][i][-1]
        out["particular"]=x
    return out
def same_columns(a,b):return rank(a)==rank(b)==rank([x+y for x,y in zip(a,b)])
def describe(a):
    a=matrix(a);m=len(a);n=len(a[0]);rr=rref(a);r=rr["matrix"];p=rr["pivots"];q=len(p)
    nb=null_basis(a);lb=null_basis(transpose(a))
    c=[[row[j] for j in p] for row in a];d=r[:q]
    row_indices=rref(transpose(a),False)["pivots"]
    original_row_basis=[a[j] for j in row_indices]
    all_column_bases=[]
    for comb in combinations(range(n),q):
        sub=[[row[j] for j in comb] for row in a]
        ok=(q==0 or rank(sub)==q)
        all_column_bases.append({"indices":list(comb),"is_basis":ok})
    return {"A":a,"shape":[m,n],"rank":q,"nullity":n-q,"left_nullity":m-q,
            "R":r,"pivots":p,"E":rr["E"],"E_inverse":inverse(rr["E"]),"operations":rr["steps"],
            "C":c,"D":d,"N":nb["columns"],"free":nb["free"],"left_N":lb["columns"],
            "original_row_basis_indices":row_indices,"original_row_basis":original_row_basis,
            "all_column_bases":all_column_bases,
            "nonzero_original_rows":sum(any(row) for row in a),
            "same_column_space_as_R":same_columns(a,r),
            "CD":matmul(c,d) if q else matrix([[0]*n for _ in range(m)]),
            "DN":matmul(d,nb["columns"]) if q else [],
            "AN":matmul(a,nb["columns"]),
            "leftN_T_A":matmul(transpose(lb["columns"]),a)}

def pack_description(prefix,d,arrays):
    for key in ["A","R","E","E_inverse","C","D","N","left_N","CD","DN","AN","leftN_T_A","original_row_basis"]:
        arrays[prefix+"_"+key]=floating(d[key])
    arrays[prefix+"_pivots"]=np.asarray(d["pivots"],dtype=np.int64)
    arrays[prefix+"_free"]=np.asarray(d["free"],dtype=np.int64)
    arrays[prefix+"_basis_choices"]=np.asarray([x["indices"] for x in d["all_column_bases"]],dtype=np.int64)
    arrays[prefix+"_basis_flags"]=np.asarray([x["is_basis"] for x in d["all_column_bases"]],dtype=bool)
    for i,s in enumerate(d["operations"]):arrays[f"{prefix}_step_{i:02}"]=floating(s["matrix"])

def run_main(out=OUT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    a=describe(A_SOURCE);b=describe(B_SOURCE);at=describe(transpose(a["A"]))
    n=a["N"];k=matrix([[1,2],[0,1]]);changed=matmul(n,k)
    redundant=[row+[row[0]+row[1]] for row in n]
    pairs=[(s,t) for s in range(-2,3) for t in range(-2,3)]
    samples=[matvec(n,[F(s),F(t)]) for s,t in pairs]
    ccoord=[F(2),F(-1),F(3)];target=matvec(a["C"],ccoord);sol=solve(a["A"],target)
    inputs=[[sol["particular"][i]+x[i] for i in range(5)] for x in samples]
    column_relations={"a3_coefficients":a["D"][0:3],"all_coefficients_D":a["D"]}
    # An elementary square map makes range/nullity counts visible in common R^2 coordinates.
    m=describe([[0,1],[0,0]])
    xy=[[F(i),F(j)] for i in range(-2,3) for j in range(-2,3)]
    row_parts=[[F(0),x[1]] for x in xy];null_parts=[[x[0],F(0)] for x in xy]
    output=[matvec(m["A"],x) for x in xy]
    edges=[("zero_2x3",[[0,0,0],[0,0,0]]),("full_column_3x2",[[1,0],[0,1],[1,1]]),
           ("full_row_2x3",[[1,0,2],[0,1,-1]]),("invertible_2x2",[[1,2],[3,4]])]
    edge_cases=[{"name":name,"description":describe(x)} for name,x in edges]
    wrong_c=[[row[j] for j in a["pivots"]] for row in a["R"]]
    # One row dependence in the original 4x5 matrix, and the same coefficients after reduction.
    row_coeff=[F(3),F(-2),F(1),F(1)]
    row_relation={"coefficients":row_coeff,"original_sum":matvec(transpose(a["A"]),row_coeff),
                  "reduced_sum_same_coefficients":matvec(transpose(a["R"]),row_coeff)}
    res={"base":BASE,"lesson_id":"matrix-associated-subspaces-2016",
         "arithmetic":"fractions.Fraction for all algebraic decisions; float64 copies for figures",
         "source_A_page":6,"source_B_page":4,"A":a,"B":b,"A_transpose":at,
         "kernel_basis_change":{"K":k,"NK":changed,"K_inverse":inverse(k),"N_recovered":matmul(changed,inverse(k)),
                                "redundant_generators":redundant,"redundant_rank":rank(redundant),
                                "free_coordinates_N":[n[j] for j in a["free"]],
                                "free_coordinates_NK":[changed[j] for j in a["free"]]},
         "kernel_grid":{"parameters":pairs,"inputs":samples,"outputs":[matvec(a["A"],x) for x in samples]},
         "target_coordinates":{"coordinates":ccoord,"target":target,"solution":sol,"inputs":inputs,
                               "outputs":[matvec(a["A"],x) for x in inputs]},
         "row_relation":row_relation,
         "rref_column_candidate":{"vectors":wrong_c,"same_space":same_columns(a["C"],wrong_c),
                                  "left_constraint_on_original":matmul(transpose(a["left_N"]),a["C"]),
                                  "left_constraint_on_candidate":matmul(transpose(a["left_N"]),wrong_c)},
         "M":m,"M_grid":{"inputs":xy,"row_parts":row_parts,"null_parts":null_parts,"outputs":output,
                         "row_outputs":[matvec(m["A"],x) for x in row_parts],
                         "null_outputs":[matvec(m["A"],x) for x in null_parts]},
         "edge_cases":edge_cases,"computed_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "optimizer_updates":0}
    arrays={}
    for name,d in [("A",a),("B",b),("AT",at),("M",m)]:pack_description(name,d,arrays)
    for name,x in [("basis_change_K",k),("basis_change_NK",changed),("redundant_generators",redundant),
                   ("kernel_parameters",pairs),("kernel_inputs",samples),("kernel_outputs",res["kernel_grid"]["outputs"]),
                   ("target",target),("target_inputs",inputs),("target_outputs",res["target_coordinates"]["outputs"]),
                   ("row_relation_coefficients",row_coeff),("row_relation_original",row_relation["original_sum"]),
                   ("row_relation_reduced",row_relation["reduced_sum_same_coefficients"]),
                   ("wrong_column_candidates",wrong_c),("M_inputs",xy),("M_row_parts",row_parts),
                   ("M_null_parts",null_parts),("M_outputs",output)]:
        arrays[name]=floating(x)
    for i,e in enumerate(edge_cases):pack_description("edge"+str(i),e["description"],arrays)
    save_json(out/"results.json",res);np.savez_compressed(out/"arrays.npz",**arrays)
    save_json(out/"protocol.json",{"source_matrices":{"A":A_SOURCE,"B":B_SOURCE},
              "fraction_arithmetic":True,"array_role":"numeric copies of exact results, used by figures",
              "source_scope":"Official associated.pdf pages 4 and 6–11; M and basis-change comparisons are worked extensions.",
              "fresh_notebook_seed":73,"optimizer_updates":0})
    print(json.dumps({"out":out.as_posix(),"arrays":len(arrays),"A_rank":a["rank"],"A_nullity":a["nullity"],
           "A_pivots":[j+1 for j in a["pivots"]],"B_pivots":[j+1 for j in b["pivots"]],
           "A_column_basis_count":sum(v["is_basis"] for v in a["all_column_bases"]),
           "B_column_basis_count":sum(v["is_basis"] for v in b["all_column_bases"]),
           "target":qjson(target),"A_operations":len(a["operations"])-1,
           "B_operations":len(b["operations"])-1,"AT_operations":len(at["operations"])-1},ensure_ascii=False),flush=True)
    return res

def run_fresh(seed=73,out=None):
    out=Path(out or OUT/f"notebook-seed{seed}");rng=np.random.default_rng(seed)
    specs=[(3,5,2),(4,3,2),(3,3,3),(2,4,0),(2,4,2),(4,2,2)]
    cases=[];arrays={}
    for i,(m,n,q) in enumerate(specs):
        attempts=0
        if q==0:a=matrix([[0]*n for _ in range(m)]);u=[[] for _ in range(m)];v=[]
        else:
            while True:
                attempts+=1;u=matrix(rng.integers(-3,4,(m,q)).tolist());v=matrix(rng.integers(-3,4,(q,n)).tolist())
                if rank(u)==q and rank(v)==q:break
            a=matmul(u,v)
        d=describe(a);dt=describe(transpose(a))
        cases.append({"index":i,"target_rank":q,"attempts":attempts,"U":u,"V":v,"matrix":d,"transpose":dt,
                      "rank_plus_nullity":d["rank"]+d["nullity"],
                      "transpose_rank_plus_nullity":dt["rank"]+dt["nullity"]})
        pack_description("case"+str(i),d,arrays)
        pack_description("case"+str(i)+"_T",dt,arrays)
    save_json(out/"results.json",{"seed":seed,"cases":cases,"arithmetic":"exact fractions.Fraction","optimizer_updates":0})
    np.savez_compressed(out/"arrays.npz",**arrays)
    print(json.dumps({"seed":seed,"out":out.as_posix(),"cases":len(cases),"arrays":len(arrays)}),flush=True)
    return cases

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);p.add_argument("--fresh-seed",type=int)
    a=p.parse_args()
    if a.fresh_seed is None:run_main(a.out or OUT)
    else:run_fresh(a.fresh_seed,a.out)
