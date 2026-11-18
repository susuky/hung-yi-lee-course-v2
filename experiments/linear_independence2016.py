"""Exact, executable examples for Linear Independence (Lee, 2016).
All source matrices use rational arithmetic. Floating arrays are saved for plotting.
No model training is performed. Run with --output PATH; --fresh-seed adds a new exercise set.
"""
from __future__ import annotations
import argparse, itertools, json
from fractions import Fraction as F
from pathlib import Path
import numpy as np

DEFAULT_OUT = Path("experiments/output/linear-independence-solutions-2016")

def frac(x):
    return x if isinstance(x, F) else F(str(x))

def rref(a):
    a = [[frac(x) for x in row] for row in a]
    m, n = len(a), len(a[0]) if len(a) else 0
    row, pivots = 0, []
    for col in range(n):
        p = next((r for r in range(row, m) if a[r][col]), None)
        if p is None:
            continue
        a[row], a[p] = a[p], a[row]
        d = a[row][col]
        a[row] = [x / d for x in a[row]]
        for r in range(m):
            if r != row and a[r][col]:
                q = a[r][col]
                a[r] = [u - q*v for u,v in zip(a[r], a[row])]
        pivots.append(col)
        row += 1
        if row == m:
            break
    return a, pivots

def rank(a):
    return len(rref(a)[1])

def null_basis(a):
    rows, piv = rref(a)
    n = len(a[0])
    free = [j for j in range(n) if j not in piv]
    columns = []
    for j in free:
        x = [F(0) for _ in range(n)]
        x[j] = F(1)
        for i,p in enumerate(piv):
            x[p] = -rows[i][j]
        columns.append(x)
    return [[columns[j][i] for j in range(len(columns))] for i in range(n)]

def exact_strings(a):
    if isinstance(a, (list, tuple)):
        return [exact_strings(x) for x in a]
    return str(a)

def numeric(a):
    return np.array([[float(x) for x in row] for row in a], dtype=float)

def solve_affine(a, b):
    n = len(a[0])
    aug, piv = rref([list(row)+[q] for row,q in zip(a,b)])
    ra = rank(a)
    if n in piv:
        return {"status":"none", "rank":ra, "augmented_rank":len(piv),
                "nullity":n-ra, "particular":None,
                "null_basis":exact_strings(null_basis(a))}
    x = [F(0)]*n
    for i,p in enumerate(piv):
        x[p] = aug[i][n]
    return {"status":"unique" if ra == n else "infinite",
            "rank":ra, "augmented_rank":len(piv), "nullity":n-ra,
            "particular":exact_strings(x), "null_basis":exact_strings(null_basis(a))}

def subset_table(a):
    n = len(a[0]); rows = []
    for mask in range(1 << n):
        cols = [j for j in range(n) if mask & (1 << j)]
        sub = [[row[j] for j in cols] for row in a]
        r = rank(sub)
        rows.append({"columns_1based":[j+1 for j in cols], "rank":r,
                     "independent":r == len(cols)})
    r = rank(a)
    return rows, [x["columns_1based"] for x in rows if x["independent"] and len(x["columns_1based"]) == r]

def original_matrices():
    return {
        "pair": [[-4,-10],[12,30],[6,15]],
        "three_columns": [[6,1,7],[3,8,11],[3,3,6]],
        "zero_column": [[3,0,-2],[-1,0,5],[7,0,1]],
        "rank_example_1": [[-3,2,-1],[7,9,0],[0,0,2]],
        "rank_example_2": [[1,3,10],[2,6,20],[3,9,30]],
        "rank_example_3": [[0,0,0],[0,0,0],[0,0,0]],
        "rank_example_4": [[1,3,4],[2,6,8]],
        "rank_example_5": [[0,3],[0,5]],
        "rank_example_6": [[5],[2]],
        "rank_example_7": [[6]],
        "singleton_nonzero": [[1],[2],[3]],
        "singleton_zero": [[0],[0],[0]],
    }

def build_main():
    arrays = {}; results = {"arithmetic":"fractions.Fraction", "training_updates":0}
    mats = original_matrices()
    matrix_rows = {}
    for name,a in mats.items():
        rr,piv = rref(a); nb = null_basis(a); subsets,maximal = subset_table(a)
        matrix_rows[name] = {"matrix":a, "shape":[len(a),len(a[0])], "rank":len(piv),
                            "nullity":len(a[0])-len(piv), "rref":exact_strings(rr),
                            "null_basis":exact_strings(nb), "subsets":subsets,
                            "maximum_independent_column_subsets":maximal}
        arrays[name+"_A"] = numeric(a)
        arrays[name+"_rref"] = numeric(rr)
        arrays[name+"_null_basis"] = numeric(nb)
    results["matrices"] = matrix_rows

    d = np.array(mats["three_columns"], dtype=float)
    base = np.ones(3); direction = np.array([1.,1.,-1.])
    ts = np.linspace(-3,3,241)
    family = base + ts[:,None]*direction
    arrays.update(family_t=ts, family_x=family, family_output=family @ d.T,
                  homogeneous_x=ts[:,None]*direction,
                  homogeneous_output=(ts[:,None]*direction)@d.T,
                  family_norm_squared=(family*family).sum(axis=1),
                  family_direction=direction, family_particular=base,
                  family_minimum_norm=np.array([2/3,2/3,4/3]))
    alphas = np.array([-1.,0.,.4,.6,1.,2.])
    combos = (1-alphas[:,None])*np.ones(3)+alphas[:,None]*np.array([2.,2.,0.])
    arrays.update(affine_alphas=alphas, affine_combinations=combos,
                  affine_outputs=combos@d.T)
    results["three_column_family"] = {
        "matrix":mats["three_columns"], "target":[14,22,12], "particular":[1,1,1],
        "direction":[1,1,-1], "formula":["1+t","1+t","1-t"],
        "minimum_norm_t":"-1/3", "minimum_norm_x":["2/3","2/3","4/3"],
        "minimum_squared_norm":"8/3", "left_null_witness":[-1,-1,3],
        "outside_target":[14,22,13], "outside_witness_dot":3
    }

    # Original rank-one example: two free coefficients.
    s,t = np.meshgrid(np.linspace(-1,1,25), np.linspace(-1,1,25))
    plane = np.stack([9-3*s-10*t,s,t],axis=-1)
    r2 = np.array(mats["rank_example_2"],dtype=float)
    tline = np.linspace(-1,2,181); sline=(7-10*tline)/3
    line = np.column_stack([np.full_like(tline,2),sline,tline])
    arrays.update(rank1_s=s,rank1_t=t,rank1_coefficients=plane,
                  rank1_outputs=plane@r2.T,rank1_added_row_line=line,
                  rank1_added_row_outputs=line@r2.T,
                  rank1_true=np.array([2.,-1.,1.]))
    results["rank_one_family"] = {
        "target":[9,18,27], "formula":["9-3s-10t","s","t"],
        "free_variables":["s","t"], "known_coefficients":[2,-1,1],
        "first_extra_measurement":{"row":[1,0,0],"value":2,
                                   "remaining_line":["2","(7-10t)/3","t"]},
        "second_extra_measurement":{"row":[0,1,0],"value":-1,"solution":[2,-1,1]}
    }

    systems = {}
    def add_system(name,a,b):
        systems[name]={"A":a,"b":b,**solve_affine(a,b)}
        arrays["system_"+name+"_A"]=numeric(a)
        arrays["system_"+name+"_b"]=np.array(b,dtype=float)
    dd=mats["three_columns"]; bb=[14,22,12]
    add_system("original",dd,bb)
    add_system("redundant_consistent",dd+[[1,1,2]],bb+[4])
    add_system("redundant_conflicting",dd+[[1,1,2]],bb+[5])
    add_system("new_row_value_1",dd+[[1,0,0]],bb+[1])
    add_system("new_row_value_2",dd+[[1,0,0]],bb+[2])
    add_system("outside_target",dd,[14,22,13])
    add_system("rank1_original",mats["rank_example_2"],[9,18,27])
    add_system("rank1_first_measurement",mats["rank_example_2"]+[[1,0,0]],[9,18,27,2])
    add_system("rank1_second_measurement",mats["rank_example_2"]+[[1,0,0],[0,1,0]],[9,18,27,2,-1])
    add_system("tall_reachable",[[1],[0]],[2,0])
    add_system("tall_unreachable",[[1],[0]],[0,1])
    add_system("wide_reachable",[[1,0,1],[0,1,1]],[2,3])
    add_system("square",[[1,0],[0,1]],[2,3])
    add_system("zero_reachable",[[0,0,0],[0,0,0]],[0,0])
    add_system("zero_unreachable",[[0,0,0],[0,0,0]],[0,1])
    results["systems"]=systems
    arrays["measurement_values"]=family@np.array([[1,1,2],[1,0,0]],dtype=float).T
    results["measurements"]={"rows":[[1,1,2],[1,0,0]],"values_on_family":["4","1+t"],
                            "redundant_conflict_witness":[0,0,-1,3],
                            "conflict_witness_dot_rhs":3}
    perms=np.array(list(itertools.permutations(range(3))),dtype=int)
    arrays["column_permutations"]=perms
    arrays["permuted_D"]=np.array([d[:,p] for p in perms])
    arrays["permuted_x"]=np.array([np.array([2.,2.,0.])[p] for p in perms])
    arrays["permuted_outputs"]=np.einsum("bij,bj->bi",arrays["permuted_D"],arrays["permuted_x"])

    # Exhaust the small integer 2x3 matrices; rank is computed exactly.
    grid = np.array(list(itertools.product([-1,0,1],repeat=6)),dtype=int).reshape(-1,2,3)
    ranks = np.array([rank(a.tolist()) for a in grid],dtype=int)
    padded_basis = np.zeros((len(grid),3,3))
    for i,a in enumerate(grid):
        nb=numeric(null_basis(a.tolist()))
        padded_basis[i,:,:nb.shape[1]]=nb
    arrays.update(small_matrices=grid,small_matrix_ranks=ranks,
                  small_matrix_nullities=3-ranks,small_matrix_null_basis_padded=padded_basis)
    results["small_integer_inventory"]={
        "shape":[2,3],"entries":[-1,0,1],"matrices":len(grid),
        "rank_counts":{str(k):int((ranks==k).sum()) for k in range(3)},
        "minimum_nullity":int((3-ranks).min()),
        "basis_padding":"First nullity columns are the null basis; remaining columns are zero."
    }
    results["quantifier_examples"]={
        "independent_implies_unique":"False for unreachable target; tall_unreachable.",
        "independent_implies_at_most_one":"True.",
        "dependent_implies_infinite":"False for unreachable target; zero_unreachable.",
        "independent_homogeneous_unique":"True; only coefficient zero.",
        "dependent_homogeneous_infinite":"True; scalar multiples of a nonzero null vector."
    }
    return results,arrays

def fresh_families(seed=73,count=12):
    rng=np.random.default_rng(seed); mats=[]; truths=[]
    while len(mats)<count:
        uv=rng.integers(-4,5,size=(3,2))
        if rank(uv.tolist())!=2:continue
        u,v=uv[:,0],uv[:,1]
        mats.append(np.column_stack([u,v,u+v,u-v]))
        truths.append(rng.integers(-3,4,size=4))
    a=np.array(mats); true=np.array(truths)
    basis=np.array([[-1,-1],[-1,1],[1,0],[0,1]],dtype=int)
    params=np.array(list(itertools.product(range(-2,3),repeat=2)),dtype=int)
    x=true[:,None,:]+params[None,:,:]@basis.T
    b=np.einsum("bij,bj->bi",a,true)
    output=np.einsum("bij,bkj->bki",a,x)
    records=[{"matrix":ai.tolist(),"particular":xi.tolist(),"target":bi.tolist(),
              "rank":rank(ai.tolist()),"nullity":4-rank(ai.tolist())}
             for ai,xi,bi in zip(a,true,b)]
    arrays={"fresh_A":a,"fresh_particular":true,"fresh_b":b,"fresh_basis":basis,
            "fresh_free_parameters":params,"fresh_coefficients":x,"fresh_outputs":output}
    report={"seed":seed,"families":count,"coefficient_samples_per_family":len(params),
            "records":records,"null_basis":basis.tolist(),
            "max_exact_output_residual":int(np.abs(output-b[:,None,:]).max()),
            "training_updates":0}
    return report,arrays

def save_bundle(out,results,arrays,prefix=""):
    out.mkdir(parents=True,exist_ok=True)
    (out/(prefix+"results.json")).write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(out/(prefix+"arrays.npz"),**arrays)
    return {"json":str(out/(prefix+"results.json")),"npz":str(out/(prefix+"arrays.npz")),
            "arrays":len(arrays),"values":sum(x.size for x in arrays.values())}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,default=DEFAULT_OUT)
    ap.add_argument("--fresh-seed",type=int)
    args=ap.parse_args()
    if args.fresh_seed is None:
        result,arrays=build_main()
        summary=save_bundle(args.output,result,arrays)
        summary["rank_counts"]=result["small_integer_inventory"]["rank_counts"]
        summary["systems"]={k:v["status"] for k,v in result["systems"].items()}
    else:
        result,arrays=fresh_families(args.fresh_seed)
        summary=save_bundle(args.output,result,arrays,prefix=f"seed{args.fresh_seed}-")
        summary["families"]=result["families"]
    print(json.dumps(summary,ensure_ascii=False))
if __name__=="__main__":main()
