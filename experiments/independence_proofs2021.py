"""Exact experiments for the 2021 linear-independence tutorial (Exercises 86-96).

Columns retain their positions. Set deduplication is an explicit separate operation.
Inputs use integers, decimal numbers, or rational strings such as "2/3".
"""
from pathlib import Path
import argparse
import json
import numpy as np
import sympy as sp

LESSON = "linear-independence-proofs-2021"
U2 = [[1, 1], [0, 2]]
PLANE = [[1, 0], [0, 1], [1, 1]]
DEPENDENT = [[1, 0, 1], [0, 1, 1]]
PROJECTION = [[1, 0, 0], [0, 1, 0]]
SOURCE_PAIR = [[1, 1], [1, 1], [1, -1]]
CORRECTED_PAIR = [[1, 2], [1, 2], [1, -1]]

def rational(x):
    return x if isinstance(x, sp.Rational) else sp.Rational(str(x))

def matrix(rows):
    M = sp.Matrix(rows)
    return M.applyfunc(rational)

def column(values, length=None):
    C = matrix(values)
    if C.cols != 1:
        if C.rows == 1:
            C = C.T
        else:
            raise ValueError("係數或目標向量請用一個串列。")
    if length is not None and C.rows != length:
        raise ValueError(f"這個向量需要 {length} 個分量。")
    return C

def kernel(M):
    cols = M.nullspace()
    return sp.Matrix.hstack(*cols) if cols else sp.zeros(M.cols, 0)

def image_basis(M):
    cols = M.columnspace()
    return sp.Matrix.hstack(*cols) if cols else sp.zeros(M.rows, 0)

def unique_columns(M):
    found = {}
    cols = []
    groups = []
    for j in range(M.cols):
        key = tuple(M[:, j])
        if key not in found:
            found[key] = len(cols)
            cols.append(M[:, j])
        groups.append(found[key])
    unique = sp.Matrix.hstack(*cols) if cols else sp.zeros(M.rows, 0)
    grouping = sp.zeros(len(cols), M.cols)
    for j, g in enumerate(groups):
        grouping[g, j] = 1
    return unique, grouping, groups

def reduce_rows(M):
    R = M.copy()
    states, ops, pivots = [], [], []
    pivot_row = 0
    for j in range(R.cols):
        candidates = [i for i in range(pivot_row, R.rows) if R[i, j] != 0]
        if not candidates:
            continue
        found = candidates[0]
        if found != pivot_row:
            R.row_swap(found, pivot_row)
            ops.append({"kind": "swap", "rows": [pivot_row, found],
                        "label": f"R{pivot_row+1} ↔ R{found+1}"})
            states.append(R.copy())
        pivot = R[pivot_row, j]
        if pivot != 1:
            factor = 1 / pivot
            R.row_op(pivot_row, lambda value, k: value * factor)
            ops.append({"kind": "scale", "row": pivot_row, "factor": str(factor),
                        "label": f"R{pivot_row+1} ← ({factor})R{pivot_row+1}"})
            states.append(R.copy())
        for i in range(R.rows):
            if i == pivot_row or R[i, j] == 0:
                continue
            factor = -R[i, j]
            R.row_op(i, lambda value, k: value + factor * R[pivot_row, k])
            ops.append({"kind": "add", "row": i, "source_row": pivot_row,
                        "factor": str(factor),
                        "label": f"R{i+1} ← R{i+1} + ({factor})R{pivot_row+1}"})
            states.append(R.copy())
        pivots.append(j)
        pivot_row += 1
        if pivot_row == R.rows:
            break
    expected, expected_pivots = M.rref()
    assert R == expected and tuple(pivots) == expected_pivots
    return R, pivots, ops, states

class Packet:
    def __init__(self, label, **info):
        self.label = label
        self.arrays = {}
        self.exact = {}
        self.shapes = {}
        self.info = info

    def add(self, name, values):
        M = values if isinstance(values, sp.MatrixBase) else matrix(values)
        self.exact[name] = [[str(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]
        self.arrays[name] = [[float(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]
        self.shapes[name] = [M.rows, M.cols]
        return self

    def scalar(self, name, value):
        return self.add(name, sp.Matrix([[value]]))

    def rref(self, name, M):
        R, pivots, ops, states = reduce_rows(M)
        self.add(name, R)
        self.add(name + "_pivots", sp.Matrix(1, len(pivots), pivots))
        names = []
        for i, state in enumerate(states, 1):
            state_name = f"{name}_step_{i:03d}"
            self.add(state_name, state)
            names.append(state_name)
        self.info.setdefault("row_reductions", {})[name] = {
            "operations": ops, "state_arrays": names, "pivot_columns": pivots,
            "indexing": "zero-based"}
        return R, pivots

    def done(self):
        return {"label": self.label, "arrays": self.arrays, "exact": self.exact,
                "shapes": self.shapes, "info": self.info}

def family_packet(U, label="保留每一欄，找出零組合"):
    U = matrix(U)
    if U.rows < 1 or U.cols < 1:
        raise ValueError("請提供至少一列、一欄的矩陣；每一欄是一個向量。")
    N = kernel(U)
    unique, grouping, groups = unique_columns(U)
    p = Packet(label, rows=U.rows, columns=U.cols, rank=int(U.rank()),
               nullity=U.cols-U.rank(), independent=U.rank()==U.cols,
               distinct_columns=unique.cols==U.cols, unique_column_count=unique.cols,
               column_groups=groups)
    p.add("U", U).add("null_basis", N).add("zero_relations", U*N)
    p.add("column_basis", image_basis(U)).add("gram", U.T*U)
    p.add("unique_U", unique).add("U_grouping", grouping)
    p.add("grouped_null_coefficients", grouping*N)
    p.add("rank_profile", [[U.rows, U.cols, U.rank(), U.cols-U.rank()]])
    p.rref("rref_U", U)
    return p, U

def analyze(U=U2):
    return family_packet(U)[0].done()

def add_output_family(p, W, prefix="W"):
    N = kernel(W)
    unique, grouping, groups = unique_columns(W)
    p.add(prefix, W).add(prefix+"_null_basis", N)
    p.add(prefix+"_zero_relations", W*N).add(prefix+"_column_basis", image_basis(W))
    p.add(prefix+"_unique", unique).add(prefix+"_grouping", grouping)
    p.add(prefix+"_grouped_relations", grouping*N)
    p.rref("rref_"+prefix, W)
    p.info[prefix+"_family"] = {
        "rows": W.rows, "columns": W.cols, "rank": int(W.rank()),
        "nullity": W.cols-W.rank(), "independent": W.rank()==W.cols,
        "distinct_columns": unique.cols==W.cols,
        "unique_column_count": unique.cols, "column_groups": groups,
        "deduplicated_set_independent": unique.rank()==unique.cols}
    return N

def add_solution(p, M, target, prefix="solution", parameters=None):
    target = column(target, M.rows)
    N = kernel(M)
    augmented = M.row_join(target)
    p.add(prefix+"_target", target).add(prefix+"_augmented", augmented)
    p.add(prefix+"_kernel", N)
    R, pivots_aug = p.rref(prefix+"_rref", augmented)
    consistent = M.rank() == augmented.rank()
    p.info[prefix] = {"consistent": bool(consistent), "unique": bool(consistent and N.cols==0),
                      "rank": int(M.rank()), "augmented_rank": int(augmented.rank()),
                      "parameter_count": int(N.cols)}
    if not consistent:
        witness = next(w for w in M.T.nullspace() if (w.T*target)[0] != 0)
        p.add(prefix+"_left_witness", witness)
        p.add(prefix+"_left_annihilation", witness.T*M)
        p.scalar(prefix+"_left_dot_target", (witness.T*target)[0])
        return
    particular = sp.zeros(M.cols, 1)
    _, pivots_M = M.rref()
    for i, j in enumerate(pivots_M):
        particular[j, 0] = R[i, -1]
    if parameters is None:
        parameter_rows = [[0]*N.cols]
        if N.cols:
            parameter_rows += [[1 if j==i else 0 for j in range(N.cols)] for i in range(N.cols)]
    else:
        parameter_rows = list(parameters)
        if not parameter_rows:
            parameter_rows = [[0]*N.cols]
        if any(len(row) != N.cols for row in parameter_rows):
            raise ValueError(f"每組參數需要 {N.cols} 個數；這是本題的自由變數數量。")
    Z = sp.Matrix(len(parameter_rows), N.cols,
                  [rational(x) for row in parameter_rows for x in row])
    samples = sp.Matrix.hstack(*[particular+N*Z[i,:].T for i in range(Z.rows)])
    targets = sp.Matrix.hstack(*[target for _ in range(Z.rows)])
    p.add(prefix+"_particular", particular).add(prefix+"_parameters", Z)
    p.add(prefix+"_coefficient_samples", samples)
    p.add(prefix+"_reconstructed_targets", M*samples)
    p.add(prefix+"_sample_residual", M*samples-targets)

def representation(U=PLANE, target=(2,-1,1), parameters=None):
    p, U = family_packet(U, "一個向量的係數：唯一、無解，或整族解")
    add_solution(p,U,target,parameters=parameters)
    return p.done()

def scaling(U=U2, scales=(-2,3), old_coordinates=(3,1)):
    p, U = family_packet(U, "向量各自縮放，追蹤每個係數")
    scales = column(scales, U.cols);old = column(old_coordinates,U.cols)
    D = sp.diag(*list(scales));W=U*D
    p.add("scales",scales).add("D",D).add("old_coordinates",old)
    N=add_output_family(p,W)
    p.add("old_coefficients_of_new_zero_relations",D*N)
    p.add("transported_zero_relations",U*D*N)
    p.scalar("det_D",D.det())
    p.info["all_scales_nonzero"]=all(x!=0 for x in scales)
    add_solution(p,W,U*old,prefix="coordinates")
    if all(x!=0 for x in scales):
        p.add("inverse_D",D.inv()).add("new_coordinates",D.inv()*old)
        p.add("coordinate_roundtrip",D*(D.inv()*old)-old)
    return p.done()

def mapped(U=DEPENDENT, A=((2,1),(1,1))):
    p,U=family_packet(U,"同一個矩陣作用在每一欄")
    A=matrix(A)
    if A.cols!=U.rows:
        raise ValueError("A 的欄數必須等於每個原向量的維度。")
    W=A*U;N_U=kernel(U);N_W=add_output_family(p,W)
    K=kernel(A);intersection=image_basis(U*N_W)
    p.add("A",A).add("A_null_basis",K)
    p.add("source_relation_images",W*N_U)
    p.add("new_relation_directions",U*N_W)
    p.add("lost_subspace_basis",intersection)
    p.add("lost_subspace_annihilation",A*intersection)
    p.add("dimension_profile",[[U.rank(),W.rank(),intersection.cols,A.rank()]])
    assert U.rank()-W.rank()==intersection.cols
    p.info["restriction"]={"input_span_dimension":int(U.rank()),
        "output_span_dimension":int(W.rank()),"lost_dimension":intersection.cols,
        "injective_on_input_span":intersection.cols==0,
        "injective_on_all_inputs":A.rank()==A.cols}
    return p.done()

def carry_relation(U=DEPENDENT,A=((2,1),(1,1)),coefficients=(-1,-1,1)):
    result=mapped(U,A);U=matrix(U);A=matrix(A);c=column(coefficients,U.cols)
    p=Packet("把同一組不全為零的係數帶過矩陣",**result["info"])
    p.arrays=result["arrays"];p.exact=result["exact"];p.shapes=result["shapes"]
    p.add("relation_coefficients",c).add("input_relation_residual",U*c)
    p.add("output_relation_residual",A*U*c)
    p.info["relation_nontrivial"]=any(v!=0 for v in c)
    p.info["valid_input_relation"]=bool(any(v!=0 for v in c) and U*c==sp.zeros(U.rows,1))
    p.info["valid_output_relation"]=bool(any(v!=0 for v in c) and A*U*c==sp.zeros(A.rows,1))
    return p.done()

def exchange(U=U2,coefficients=(2,-1),replace_index=0,old_coordinates=(3,1)):
    p,U=family_packet(U,"換進一個線性組合，原來的方向還在嗎")
    c=column(coefficients,U.cols);old=column(old_coordinates,U.cols)
    if not isinstance(replace_index,int) or not 0<=replace_index<U.cols:
        raise ValueError("REPLACE_INDEX 使用從 0 開始的欄編號。")
    T=sp.eye(U.cols);T[:,replace_index]=c;W=U*T
    p.add("replacement_coefficients",c).add("replacement_vector",U*c)
    p.add("T",T).scalar("det_T",T.det()).add("old_coordinates",old)
    N=add_output_family(p,W)
    p.add("new_zero_relations_in_old_coordinates",T*N)
    p.add("exchange_relation_residual",U*T*N)
    p.info["replaced_column"]=replace_index
    p.info["key_coefficient"]=str(c[replace_index])
    p.info["same_span"]=U.row_join(W).rank()==U.rank()==W.rank()
    add_solution(p,W,U*old,prefix="coordinates")
    if T.det()!=0:
        p.add("inverse_T",T.inv()).add("new_coordinates",T.inv()*old)
        p.add("basis_roundtrip",W*T.inv()-U)
        p.add("coordinate_roundtrip",T*(T.inv()*old)-old)
    return p.done()

def mix(U=U2,T=((2,1),(-1,3)),old_coordinates=(3,1)):
    p,U=family_packet(U,"在係數端重組向量")
    T=matrix(T)
    if T.rows!=U.cols:
        raise ValueError("T 的每一欄需要對每個原向量給一個係數。")
    W=U*T;N_T=kernel(T);N_W=add_output_family(p,W)
    p.add("T",T).add("T_null_basis",N_T).add("T_zero_relations",T*N_T)
    p.add("new_relations_in_old_coordinates",T*N_W)
    p.add("mix_relation_residual",U*T*N_W)
    p.add("mix_rank_profile",[[U.rank(),T.rank(),W.rank(),T.cols]])
    if T.rows==T.cols:
        p.scalar("det_T",T.det())
        if T.det()!=0:
            p.add("inverse_T",T.inv()).add("basis_roundtrip",W*T.inv()-U)
    if old_coordinates is not None:
        old=column(old_coordinates,U.cols)
        p.add("old_coordinates",old)
        add_solution(p,W,U*old,prefix="coordinates")
    p.info["T_rank"]=int(T.rank())
    p.info["kernel_equivalence_for_independent_U"]=bool(U.rank()!=U.cols or kernel(T).columnspace()==kernel(W).columnspace())
    return p.done()

def sum_difference(U=U2):
    U=matrix(U)
    if U.cols!=2:
        raise ValueError("和差實驗使用兩個有標號的欄向量。")
    T=sp.Matrix([[1,1],[1,-1]])
    result=mix(U,T,old_coordinates=None)
    p=Packet("和與差保留兩個欄位",**result["info"])
    p.arrays=result["arrays"];p.exact=result["exact"];p.shapes=result["shapes"]
    p.add("T_squared",T*T).add("reconstructed_U",(U*T)*T/2)
    p.add("sum_difference_roundtrip",(U*T)*T/2-U)
    p.info["family_independence_equivalent"]=(U.rank()==U.cols)==((U*T).rank()==U.cols)
    p.info["literal_set_independence_equivalent"]=(unique_columns(U)[0].rank()==unique_columns(U)[0].cols)==(unique_columns(U*T)[0].rank()==unique_columns(U*T)[0].cols)
    return p.done()

def parameter_sweep(U=U2,values=(-2,-1,0,1,2)):
    p,U=family_packet(U,"係數矩陣在零點失去一個方向")
    if U.cols!=2:
        raise ValueError("此參數實驗使用兩個原向量。")
    rows=[]
    for i,value in enumerate(values):
        t=rational(value);T=sp.Matrix([[1,1],[0,t]]);W=U*T;N=kernel(W)
        p.add(f"T_{i:03d}",T).add(f"W_{i:03d}",W).add(f"null_{i:03d}",N)
        p.add(f"residual_{i:03d}",W*N)
        rows.append([t,T.det(),T.rank(),W.rank(),W.cols-W.rank()])
    if not rows:
        raise ValueError("VALUES 請至少給一個參數值。")
    p.add("sweep",rows)
    p.info["sweep_columns"]=["t","det_T","rank_T","rank_W","nullity_W"]
    return p.done()

def generated_example(n=4,k=3,seed=67,bound=3):
    if not isinstance(n,int) or not isinstance(k,int) or not 1<=k<=n:
        raise ValueError("N、K 請使用整數，並滿足 1 ≤ K ≤ N。")
    if not isinstance(bound,int) or bound<1:
        raise ValueError("BOUND 請使用正整數。")
    rng=np.random.default_rng(seed)
    bottom=rng.integers(-bound,bound+1,size=(n-k,k)).tolist()
    U=sp.eye(k).col_join(sp.Matrix(bottom) if bottom else sp.zeros(0,k))
    order=rng.permutation(n).astype(int).tolist()
    U=U[order,:]
    scales=[int(rng.integers(1,bound+1)) * (-1 if int(rng.integers(0,2)) else 1) for _ in range(k)]
    T=sp.diag(*scales)
    operations=[]
    if k>1:
        for j in range(k-1):
            factor=int(rng.integers(-bound,bound+1))
            T[:,j+1]=T[:,j+1]+factor*T[:,j]
            operations.append({"source_column":j,"target_column":j+1,"factor":factor})
    result=mix(U,T,old_coordinates=list(range(1,k+1)))
    result["label"]="換一組可直接重算的整數資料"
    result["info"]["generated"]={"seed":int(seed),"n":n,"k":k,"bound":bound,
        "row_permutation":order,"nonzero_scales":scales,"column_operations":operations}
    return result

def nonlinear_counterexample(values=(1,2)):
    x=column(values)
    U=x.T
    W=sp.Matrix([[v for v in x],[v*v for v in x]])
    p,U=family_packet(U,"加入平方特徵會改變零組合")
    add_output_family(p,W)
    p.add("input_relation_images",W*kernel(U))
    p.info["map"]="t -> (t,t^2); nonlinear"
    return p.done()

def counts(document):
    packets=list(document.get("cases",{}).values())+list(document.get("fresh",[]))
    return {"packets":len(packets),"arrays":sum(len(p["arrays"]) for p in packets),
        "numeric_values":sum(sum(len(row) for row in A) for p in packets for A in p["arrays"].values()),
        "exact_arrays":sum(len(p["exact"]) for p in packets),
        "row_reductions":sum(len(p["info"].get("row_reductions",{})) for p in packets),
        "row_operations":sum(len(r["operations"]) for p in packets for r in p["info"].get("row_reductions",{}).values()),
        "fresh_cases":len(document.get("fresh",[]))}

def build(seed=67,out=None):
    cases={
        "independent":analyze(U2),
        "dependent":analyze(DEPENDENT),
        "scaled":scaling(),
        "zero_scale":scaling(scales=(0,3)),
        "unique_representation":representation(),
        "outside_span":representation(target=(2,-1,2)),
        "many_representations":representation(DEPENDENT,(2,1),parameters=[[-2],[-1],[0],[1],[2]]),
        "zero_representation":representation(DEPENDENT,(0,0),parameters=[[-1],[0],[1]]),
        "carried_relation":carry_relation(),
        "extra_dependence":mapped(DEPENDENT,((1,2),(2,4))),
        "set_collision":mapped(((1,1,1),(0,1,-1)),((1,0),)),
        "source_projection":mapped(SOURCE_PAIR,PROJECTION),
        "corrected_projection":mapped(CORRECTED_PAIR,PROJECTION),
        "preserved_plane":mapped(PLANE,PROJECTION),
        "lost_plane":mapped(((1,0),(0,0),(0,1)),PROJECTION),
        "exchange":exchange(),
        "exchange_zero":exchange(coefficients=(0,-1)),
        "sum_difference":sum_difference(),
        "sum_difference_zero":sum_difference(((1,0),(0,0))),
        "invertible_mix":mix(),
        "singular_mix":mix(T=((1,2),(2,4))),
        "rectangular_mix":mix(T=((1,0,1),(0,1,1))),
        "parameter_sweep":parameter_sweep(),
        "nonlinear_map":nonlinear_counterexample(),
    }
    fresh=[generated_example(n,k,seed+i,2+(i%3)) for i,(n,k) in enumerate([(2,1),(2,2),(3,2),(3,3),(4,3),(5,4)],1)]
    result={"lesson":LESSON,"seed":int(seed),"cases":cases,"fresh":fresh}
    # These equations are the mathematical claims printed alongside the saved data.
    for key in ["scaled","exchange","invertible_mix"]:
        packet=cases[key]
        for name in ["basis_roundtrip","coordinate_roundtrip"]:
            if name in packet["exact"]:
                assert all(sp.sympify(x)==0 for row in packet["exact"][name] for x in row),(key,name)
    assert cases["source_projection"]["info"]["W_family"]["distinct_columns"] is False
    assert cases["corrected_projection"]["info"]["W_family"]["distinct_columns"] is True
    assert cases["corrected_projection"]["info"]["W_family"]["independent"] is False
    assert cases["sum_difference_zero"]["info"]["family_independence_equivalent"] is True
    assert cases["sum_difference_zero"]["info"]["literal_set_independence_equivalent"] is False
    assert cases["unique_representation"]["info"]["solution"]["unique"] is True
    assert cases["outside_span"]["info"]["solution"]["consistent"] is False
    assert cases["many_representations"]["info"]["solution"]["parameter_count"]==1
    if out is not None:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        (out/"calculations.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        (out/"counts.json").write_text(json.dumps(counts(result),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=67)
    parser.add_argument("--out",default="experiments/output/linear-independence-proofs-2021/main")
    args=parser.parse_args()
    document=build(args.seed,args.out)
    print(json.dumps({"status":"passed","lesson":LESSON,"seed":args.seed,**counts(document)},ensure_ascii=False))
