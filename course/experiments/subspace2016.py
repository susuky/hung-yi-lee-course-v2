"""Exact worked examples for Lee's 2016 Subspace lecture.

All algebraic decisions use fractions.Fraction. Floating arrays are saved only
for drawing the already computed vectors and matrices.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse, json, datetime
import numpy as np

OUT=Path("experiments/output/subspace2016")
BASE="20261116-thirtyninth-subspace2016"
A_SOURCE=[[1,2,1,-1],[2,4,0,-8],[0,0,2,6]]
B_SOURCE=[[1,-1,2],[-1,1,-3]]

def matrix(a):
    return [[F(x) for x in row] for row in a]

def identity(n):
    return [[F(i==j) for j in range(n)] for i in range(n)]

def transpose(a):
    return [list(c) for c in zip(*a)]

def dot(a,b):
    return sum((x*y for x,y in zip(a,b)),F(0))

def matmul(a,b):
    bt=transpose(b)
    return [[dot(row,col) for col in bt] for row in a]

def matvec(a,x):
    return [dot(row,x) for row in a]

def lincomb(a,x,b,y):
    return [a*u+b*v for u,v in zip(x,y)]

def qjson(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,dict):return {str(k):qjson(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [qjson(v) for v in x]
    return x

def save_json(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(qjson(x),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def floating(a):
    return np.asarray([[float(x) for x in row] for row in a],dtype=np.float64)

def rref(a, trace=True):
    r=matrix(a);m=len(r);n=len(r[0]);e=identity(m);pivots=[];steps=[]
    def record(label,op):
        if trace:steps.append({"label":label,"operation":op,"matrix":[row.copy() for row in r],"left_matrix":[row.copy() for row in e]})
    record("Original",{"kind":"initial"})
    row=0
    for col in range(n):
        pivot=next((k for k in range(row,m) if r[k][col]),None)
        if pivot is None:continue
        if pivot!=row:
            r[row],r[pivot]=r[pivot],r[row];e[row],e[pivot]=e[pivot],e[row]
            record(f"R{row+1} <-> R{pivot+1}",{"kind":"swap","rows":[row,pivot]})
        factor=r[row][col]
        if factor!=1:
            r[row]=[x/factor for x in r[row]];e[row]=[x/factor for x in e[row]]
            record(f"R{row+1} <- ({1/factor}) R{row+1}",{"kind":"scale","row":row,"factor":1/factor})
        for k in range(m):
            if k==row:continue
            coeff=r[k][col]
            if coeff:
                r[k]=[x-coeff*y for x,y in zip(r[k],r[row])]
                e[k]=[x-coeff*y for x,y in zip(e[k],e[row])]
                record(f"R{k+1} <- R{k+1} - ({coeff}) R{row+1}",{"kind":"add","target":k,"source":row,"factor":-coeff})
        pivots.append(col);row+=1
        if row==m:break
    return {"rref":r,"pivots_zero_based":pivots,"left_matrix":e,"steps":steps}

def rank(a):
    return len(rref(a,False)["pivots_zero_based"])

def null_basis(a):
    """Return basis vectors as columns, including n x 0 for a zero nullspace."""
    rr=rref(a,False);r=rr["rref"];p=rr["pivots_zero_based"];n=len(a[0])
    free=[j for j in range(n) if j not in p];vectors=[]
    for j in free:
        x=[F(0)]*n;x[j]=F(1)
        for i,k in enumerate(p):x[k]=-r[i][j]
        vectors.append(x)
    columns=transpose(vectors) if vectors else [[] for _ in range(n)]
    return {"free_columns_zero_based":free,"vectors":vectors,"columns":columns}

def inverse(a):
    n=len(a);aug=[row+eye for row,eye in zip(matrix(a),identity(n))]
    rr=rref(aug,False)["rref"]
    assert [row[:n] for row in rr]==identity(n)
    return [row[n:] for row in rr]

def solve(a,b):
    a=matrix(a);b=[F(v) for v in b];n=len(a[0])
    aug=[row+[rhs] for row,rhs in zip(a,b)];rr=rref(aug)
    bad=[i for i,row in enumerate(rr["rref"]) if all(x==0 for x in row[:n]) and row[n]!=0]
    result={"b":b,"augmented":aug,"augmented_rref":rr["rref"],"consistent":not bad,
            "contradiction_rows_zero_based":bad,"null_basis":null_basis(a)}
    if not bad:
        x=[F(0)]*n
        for i,col in enumerate(rr["pivots_zero_based"]):
            if col<n:x[col]=rr["rref"][i][-1]
        result["particular"]=x;result["A_particular"]=matvec(a,x)
    return result

def same_column_space(a,b):
    return rank(a)==rank(b)==rank([x+y for x,y in zip(a,b)])

def describe_matrix(a):
    a=matrix(a);rr=rref(a);r=rr["rref"];p=rr["pivots_zero_based"];q=len(p)
    c=[[row[j] for j in p] for row in a];d=r[:q]
    nb=null_basis(a);ln=null_basis(transpose(a))
    return {"matrix":a,"shape":[len(a),len(a[0])],"rank":q,"nullity":len(a[0])-q,
            "left_nullity":len(a)-q,"rref":r,"pivots_zero_based":p,
            "row_basis":d,"column_basis":c,"null_basis":nb,"left_null_basis":ln,
            "left_matrix":rr["left_matrix"],"inverse_left_matrix":inverse(rr["left_matrix"]),
            "row_operations":rr["steps"],"rank_factorization":{"C":c,"D":d,"CD":matmul(c,d) if q else [[F(0)]*len(a[0]) for _ in a]},
            "identities":{"EA_equals_R":matmul(rr["left_matrix"],a)==r,
                          "inverse_E_R_equals_A":matmul(inverse(rr["left_matrix"]),r)==a,
                          "column_space_equal_to_rref":same_column_space(a,r),
                          "null_basis_annihilated":all(all(v==0 for v in row) for row in matmul(a,nb["columns"]))}}

def run_main(out=OUT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    a=matrix(A_SOURCE);b=matrix(B_SOURCE);main=describe_matrix(a);small=describe_matrix(b)
    u=[F(2),F(1),F(1)];v=[F(2),F(1),F(3)]
    su=solve(a,u);sv=solve(a,v);e=main["left_matrix"]
    null=main["null_basis"]["vectors"];xp=sv["particular"]
    parameters=[(-2,-1),(-1,2),(0,0),(1,-2),(2,1)]
    xs=[[xp[i]+F(s)*null[0][i]+F(t)*null[1][i] for i in range(4)] for s,t in parameters]
    ys=[matvec(a,x) for x in xs]
    left_normal=[F(-2),F(1),F(1)]
    columns=transpose(a)
    col_rel={"c2":lincomb(F(2),columns[0],F(0),columns[2]),
             "c4":lincomb(F(-4),columns[0],F(3),columns[2])}
    r=main["rref"];rcolumns=transpose(r)
    reduced_rel={"r_c2":lincomb(F(2),rcolumns[0],F(0),rcolumns[2]),
                 "r_c4":lincomb(F(-4),rcolumns[0],F(3),rcolumns[2])}
    row_rel={"original_left_coefficients":left_normal,"original_sum":matvec(transpose(a),left_normal),
             "rref_left_coefficients":[F(0),F(0),F(1)],"rref_sum":matvec(transpose(r),[F(0),F(0),F(1)])}
    grid=[[F(i),F(j),F(k)] for i in range(-3,4) for j in range(-3,4) for k in range(-3,4)]
    flags=[dot(left_normal,x)==0 for x in grid]
    # The lecture's homogeneous plane, and an authored affine comparison.
    normal=[F(6),F(-5),F(4)]
    wu=[F(5),F(6),F(0)];wv=[F(-2),F(0),F(3)]
    wpoints=[lincomb(F(s),wu,F(t),wv) for s in range(-2,3) for t in range(-2,3)]
    affine_p=[F(1),F(0),F(0)]
    closure={"normal":normal,"u":wu,"v":wv,"u_plus_v":lincomb(F(1),wu,F(1),wv),
             "minus2u":[-2*x for x in wu],"sample_points":wpoints,
             "sample_residuals":[dot(normal,x) for x in wpoints],
             "affine_rhs":F(6),"affine_point":affine_p,"affine_point_plus_itself":[2*x for x in affine_p],
             "affine_point_value":dot(normal,affine_p),"affine_sum_value":dot(normal,[2*x for x in affine_p]),
             "origin_value":F(0),"empty_set":{"nonempty":False,"contains_zero":False,"addition_condition_vacuous":True,"scaling_condition_vacuous":True}}
    s1u=[F(1),F(1)];s1negative=[-x for x in s1u]
    s2u=[F(1),F(1)];s2v=[F(-1),F(1)];s2sum=[x+y for x,y in zip(s2u,s2v)]
    failed={"S1":{"u":s1u,"negative_u":s1negative,"u_in":all(x>=0 for x in s1u),"negative_in":all(x>=0 for x in s1negative)},
            "S2":{"u":s2u,"v":s2v,"sum":s2sum,"u_in":s2u[0]**2==s2u[1]**2,"v_in":s2v[0]**2==s2v[1]**2,"sum_in":s2sum[0]**2==s2sum[1]**2}}
    fiber_b=[F(1),F(0)];fiber=solve(b,fiber_b);direction=small["null_basis"]["vectors"][0]
    fiber_t=[F(-2),F(-1),F(0),F(1),F(2)]
    fiber_x=[[fiber["particular"][i]+t*direction[i] for i in range(3)] for t in fiber_t]
    intersection=matrix([[6,-5,4],[0,0,1]])
    inter_null=null_basis(intersection)
    union_w=[F(-2),F(0),F(3)];union_v=[F(1),F(0),F(0)];union_sum=[x+y for x,y in zip(union_w,union_v)]
    cases=[("source_A",A_SOURCE),("source_B",B_SOURCE),("invertible_2x2",[[1,2],[3,4]]),("already_rref",r),("zero_3x4",[[0]*4 for _ in range(3)])]
    comparisons=[]
    for label,x in cases:
        z=describe_matrix(x)
        comparisons.append({"name":label,"matrix":z["matrix"],"rref":z["rref"],"rank":z["rank"],
                            "same_column_space":z["identities"]["column_space_equal_to_rref"],
                            "original_left_null":z["left_null_basis"]["vectors"],
                            "rref_left_null":null_basis(transpose(z["rref"]))["vectors"]})
    results={"base":BASE,"lesson_id":"subspace-2016","arithmetic":"fractions.Fraction, exact rational decisions",
             "source_pages":{"plane":6,"failed_sets":7,"null_example":9,"matrix_range":13,"consistency":14},
             "lecture_A":main,"lecture_B":small,
             "consistency":{"u":su,"v":sv,"E_u":matvec(e,u),"E_v":matvec(e,v),
                            "left_normal":left_normal,"normal_dot_u":dot(left_normal,u),"normal_dot_v":dot(left_normal,v)},
             "solution_family":{"particular":xp,"directions":null,"parameters":parameters,"inputs":xs,"outputs":ys,
                                "all_outputs_equal_v":all(y==v for y in ys),"particular_sum_output":matvec(a,[2*x for x in xp]),
                                "difference_of_first_two":[x-y for x,y in zip(xs[0],xs[1])],
                                "A_difference":matvec(a,[x-y for x,y in zip(xs[0],xs[1])])},
             "column_relations":col_rel,"rref_column_relations":reduced_rel,"row_relations":row_rel,
             "row_null_dot_products":matmul(main["row_basis"],main["null_basis"]["columns"]),
             "closure":closure,"failed_sets":failed,
             "small_map_fiber":{"target":fiber_b,"particular":fiber["particular"],"direction":direction,"parameters":fiber_t,"inputs":fiber_x,"outputs":[matvec(b,x) for x in fiber_x]},
             "intersection_union":{"constraint_matrix":intersection,"intersection_basis":inter_null,
                                   "union_u":union_w,"union_v":union_v,"sum":union_sum,
                                   "sum_W_value":dot(normal,union_sum),"sum_V_z":union_sum[2]},
             "rref_column_space_cases":comparisons,
             "output_grid":{"integer_range":[-3,3],"points":grid,"consistent":flags,"count":len(grid),"consistent_count":sum(flags)},
             "computed_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),"training_updates":0}
    arrays={"A":floating(a),"R":floating(r),"E":floating(e),"E_inverse":floating(main["inverse_left_matrix"]),
            "column_basis":floating(main["column_basis"]),"row_basis":floating(main["row_basis"]),
            "null_basis":floating(main["null_basis"]["columns"]),"left_null_basis":floating(main["left_null_basis"]["columns"]),
            "B":floating(b),"B_R":floating(small["rref"]),"B_null_basis":floating(small["null_basis"]["columns"]),
            "u":np.array(u,dtype=float),"v":np.array(v,dtype=float),
            "augmented_u_rref":floating(su["augmented_rref"]),"augmented_v_rref":floating(sv["augmented_rref"]),
            "solution_parameters":np.array(parameters,dtype=float),"solution_inputs":floating(xs),"solution_outputs":floating(ys),
            "row_null_dot":floating(results["row_null_dot_products"]),
            "W_basis":floating(transpose([wu,wv])),"W_points":floating(wpoints),"W_normal":np.array(normal,dtype=float),
            "S1_u":np.array(s1u,dtype=float),"S1_negative":np.array(s1negative,dtype=float),
            "S2_u":np.array(s2u,dtype=float),"S2_v":np.array(s2v,dtype=float),"S2_sum":np.array(s2sum,dtype=float),
            "B_fiber_inputs":floating(fiber_x),"B_fiber_outputs":floating(results["small_map_fiber"]["outputs"]),
            "output_grid":floating(grid),"output_grid_consistent":np.array(flags,dtype=bool)}
    for i,step in enumerate(main["row_operations"]):arrays[f"A_step_{i:02}"]=floating(step["matrix"])
    save_json(out/"results.json",results);np.savez_compressed(out/"arrays.npz",**arrays)
    save_json(out/"protocol.json",{"arithmetic":"fractions.Fraction","source_matrix_A":A_SOURCE,"source_matrix_B":B_SOURCE,
              "source_values_native_confirmed_by_root":True,"array_float_conversion":"for plotting only",
              "counterexamples":"S1/S2 from lecture; affine/intersection/full-rank comparisons explicitly authored extensions",
              "fresh_notebook_seed":73,"training_updates":0})
    print(json.dumps({"out":str(out),"rank_A":main["rank"],"nullity_A":main["nullity"],
                      "A_row_operations":len(main["row_operations"])-1,"u_consistent":su["consistent"],"v_consistent":sv["consistent"],
                      "grid_consistent":sum(flags),"grid_total":len(grid),"arrays":len(arrays)},ensure_ascii=False),flush=True)
    return results

def run_fresh(seed=73,out=OUT/"notebook-seed73"):
    rng=np.random.default_rng(seed);cases=[];specs=[(2,3,1),(2,3,2),(3,4,2),(3,4,3),(4,3,3),(3,4,0)]
    for index,(m,n,q) in enumerate(specs):
        attempts=0
        if q==0:
            u=[[] for _ in range(m)];v=[];a=matrix([[0]*n for _ in range(m)])
        else:
            while True:
                attempts+=1
                u=matrix(rng.integers(-3,4,size=(m,q)).tolist());v=matrix(rng.integers(-3,4,size=(q,n)).tolist())
                if rank(u)==q and rank(v)==q:break
            a=matmul(u,v)
        d=describe_matrix(a);x=[F(int(t)) for t in rng.integers(-2,3,size=n)];b=matvec(a,x);sol=solve(a,b)
        cases.append({"index":index,"target_rank":q,"factor_sampling_attempts":attempts,"U":u,"V":v,"description":d,
                      "chosen_input":x,"target":b,"solution":sol,"injective":q==n,"surjective":q==m})
    out=Path(out);save_json(out/"results.json",{"seed":seed,"cases":cases,"arithmetic":"exact Fraction","training_updates":0})
    arrays={}
    for c in cases:
        prefix=f"case{c['index']}"
        for name,key in [("A","matrix"),("R","rref"),("E","left_matrix")]:arrays[prefix+"_"+name]=floating(c["description"][key])
        arrays[prefix+"_null"]=floating(c["description"]["null_basis"]["columns"])
        arrays[prefix+"_input"]=np.array(c["chosen_input"],dtype=float);arrays[prefix+"_target"]=np.array(c["target"],dtype=float)
    np.savez_compressed(out/"arrays.npz",**arrays)
    return cases

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=OUT);p.add_argument("--fresh-seed",type=int)
    args=p.parse_args()
    if args.fresh_seed is None:run_main(args.out)
    else:
        cases=run_fresh(args.fresh_seed,args.out);print(json.dumps({"seed":args.fresh_seed,"cases":len(cases),"out":str(args.out)}))
