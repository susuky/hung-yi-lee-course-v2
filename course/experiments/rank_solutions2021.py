"""Exact row reduction and solution sets for Linear Algebra 2021 Exercise 1.4."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import sympy as sp

BASE = "20261117-sixtyeighth-la-exercise-1-4-2021"
LESSON = "rank-and-solution-exercises-2021"

def matrix(value):
    if isinstance(value, sp.MatrixBase):
        return sp.Matrix(value)
    a = np.asarray(value, dtype=object)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2 or min(a.shape) < 1:
        raise ValueError("請輸入至少一列、一欄的矩陣。")
    return sp.Matrix([[sp.Rational(str(v)) for v in row] for row in a.tolist()])

def rational(value):
    return sp.Rational(str(value))

def reduce_rows(value, choose_last=False):
    A = matrix(value)
    R, E = A.copy(), sp.eye(A.rows)
    steps = [R.copy()]
    operations = ["原矩陣"]
    pivots = []
    row = 0
    for col in range(A.cols):
        candidates = [i for i in range(row, A.rows) if R[i, col] != 0]
        if not candidates:
            continue
        pivot = candidates[-1] if choose_last else candidates[0]
        if pivot != row:
            R.row_swap(row, pivot)
            E.row_swap(row, pivot)
            operations.append(f"R{row+1} 與 R{pivot+1} 交換")
            steps.append(R.copy())
        scale = R[row, col]
        if scale != 1:
            R.row_op(row, lambda v, j: v / scale)
            E.row_op(row, lambda v, j: v / scale)
            operations.append(f"R{row+1} 除以 {scale}")
            steps.append(R.copy())
        for i in range(A.rows):
            if i == row:
                continue
            factor = R[i, col]
            if factor != 0:
                R.row_op(i, lambda v, j: v - factor * R[row, j])
                E.row_op(i, lambda v, j: v - factor * E[row, j])
                operations.append(f"R{i+1} 減去 ({factor}) R{row+1}")
                steps.append(R.copy())
        pivots.append(col)
        row += 1
        if row == A.rows:
            break
    return R, E, pivots, steps, operations

def kernel_from_rref(R, pivots):
    free = [j for j in range(R.cols) if j not in pivots]
    K = sp.zeros(R.cols, len(free))
    for c, j in enumerate(free):
        K[j, c] = 1
        for i, p in enumerate(pivots):
            K[p, c] = -R[i, j]
    return K, free

def packet(kind, matrices, **info):
    return {"kind": kind, "matrices": matrices, "info": info}

def analyze(A, b, parameters=None, trace=False, choose_last=False):
    A, b = matrix(A), matrix(b)
    if b.shape != (A.rows, 1):
        raise ValueError("b 必須是一個欄向量，長度等於 A 的列數。")
    R, E, piv, tr, ops = reduce_rows(A, choose_last)
    RA, EA, apiv, atr, aops = reduce_rows(A.row_join(b), choose_last)
    K, free = kernel_from_rref(R, piv)
    RT, _, tpiv, _, _ = reduce_rows(A.T)
    L, _ = kernel_from_rref(RT, tpiv)
    rank = len(piv)
    aug_rank = len(apiv)
    kind = "none" if rank != aug_rank else ("unique" if rank == A.cols else "infinite")
    values = {
        "A": A, "b": b, "rref_A": R, "row_transform": E,
        "transformed_b": E*b, "augmented": A.row_join(b),
        "rref_augmented": RA, "augmented_transform": EA,
        "kernel_basis": K, "left_kernel_basis": L,
        "pivot_columns": A[:, piv] if piv else sp.zeros(A.rows, 0),
        "kernel_image": A*K,
    }
    info = {
        "m": A.rows, "n": A.cols, "rank": rank, "augmented_rank": aug_rank,
        "nullity": A.cols-rank, "left_nullity": A.rows-rank,
        "pivots": piv, "free_columns": free, "augmented_pivots": apiv,
        "solution_type": kind, "every_b": rank == A.rows,
        "at_most_one": rank == A.cols, "choose_last": bool(choose_last),
        "row_operations": ops, "augmented_operations": aops,
    }
    if kind == "none":
        transformed = E*b
        i = next(i for i in range(rank, A.rows) if transformed[i] != 0)
        witness = E[i, :].T / transformed[i]
        values.update({
            "left_witness": witness,
            "witness_on_columns": witness.T*A,
            "witness_on_target": witness.T*b,
        })
        info["contradiction_row"] = i
    else:
        x0 = sp.zeros(A.cols, 1)
        for i, p in enumerate(piv):
            x0[p] = RA[i, A.cols]
        f = len(free)
        if parameters is None:
            P = sp.zeros(f, f+2)
            for j in range(f):
                P[j, j+1] = 1
                P[j, -1] = -1
        elif f == 0:
            raw = np.asarray(parameters, dtype=object)
            if raw.size != 0:
                raise ValueError("唯一解沒有自由參數，請把 parameters 設為 None。")
            P = sp.zeros(0, 1)
        else:
            P = matrix(parameters)
            if P.rows != f:
                raise ValueError(f"參數矩陣需要 {f} 列，每一欄是一組參數。")
        solutions = x0*sp.ones(1, P.cols) + K*P
        values.update({
            "particular": x0, "particular_image": A*x0,
            "parameters": P, "solution_samples": solutions,
            "sample_images": A*solutions,
        })
    if trace:
        for i, M in enumerate(tr):
            values[f"trace_A_{i:02d}"] = M
        for i, M in enumerate(atr):
            values[f"trace_aug_{i:02d}"] = M
        info["trace_A_count"] = len(tr)
        info["trace_aug_count"] = len(atr)
    return packet("system", values, **info)

def zero_system(m=3, n=4, b=None):
    m, n = int(m), int(n)
    if m < 1 or n < 1:
        raise ValueError("m、n 必須是正整數。")
    return analyze(sp.zeros(m, n), sp.zeros(m, 1) if b is None else b)

def maximal_matrix(m=2, n=4, rank=None, x=None):
    m, n = int(m), int(n)
    rank = min(m, n) if rank is None else int(rank)
    if min(m, n) < 1 or not 0 <= rank <= min(m, n):
        raise ValueError("rank 必須介於 0 和 min(m,n) 之間。")
    A = sp.zeros(m, n)
    for j in range(rank):
        A[j, j] = 1
    x = sp.ones(n, 1) if x is None else matrix(x)
    if x.shape != (n, 1):
        raise ValueError("x 的長度須為 n。")
    p = analyze(A, A*x)
    p["matrices"]["chosen_x"] = x
    p["info"].update(max_possible_rank=min(m,n), min_possible_nullity=max(n-m,0))
    return p

def block_case(A, mode="zeros", c="-3/2", k=2, indices=None, zero_columns=1):
    A = matrix(A)
    R, E, piv, _, _ = reduce_rows(A)
    c = rational(c)
    values = {"A": A, "R": R, "E": E}
    info = {"mode": mode, "m": A.rows, "n": A.cols, "rank_A": len(piv)}
    if mode == "zeros":
        z = int(zero_columns)
        if z < 1:
            raise ValueError("zero_columns 必須是正整數。")
        B = A.row_join(sp.zeros(A.rows,z))
        expected = R.row_join(sp.zeros(A.rows,z))
        info["zero_columns"] = z
    elif mode == "prefix":
        k = int(k)
        if not 1 <= k <= A.cols:
            raise ValueError("k 必須介於 1 和 A 的欄數之間。")
        B, expected = A[:,:k], R[:,:k]
        info["k"] = k
    elif mode == "scale":
        B = c*A
        expected = R if c != 0 else sp.zeros(A.rows,A.cols)
        values["c_times_R"] = c*R
        info["c"] = str(c)
    elif mode == "identity":
        B = sp.eye(A.rows).row_join(A)
        expected = B
        values["same_row_operations"] = E*B
        values["incorrect_identity_R"] = sp.eye(A.rows).row_join(R)
    elif mode == "copy":
        B = A.row_join(c*A)
        expected = R.row_join(c*R)
        info["c"] = str(c)
    elif mode == "selected":
        indices = list(range(1,A.cols)) if indices is None else [int(i) for i in indices]
        if not indices or len(set(indices)) != len(indices) or any(j<0 or j>=A.cols for j in indices):
            raise ValueError("indices 請填不重複且有效的 0 起算欄索引。")
        B = A[:,indices]
        selected_R = R[:,indices]
        expected = selected_R.rref()[0]
        values["selected_R"] = selected_R
        info["indices"] = indices
        info["selected_R_already_reduced"] = selected_R == expected
    else:
        raise ValueError("mode 可選 zeros、prefix、scale、identity、copy、selected。")
    actual, T, pp, tr, op = reduce_rows(B)
    values.update(input_block=B, output_rref=actual, expected=expected, block_transform=T)
    info.update(rank_block=len(pp), pivots=pp, operations=op)
    return packet("block", values, **info)

def target_scan(A, targets):
    A, B = matrix(A), matrix(targets)
    if B.rows != A.rows:
        raise ValueError("每個目標都是 targets 的一欄，列數須等於 A 的列數。")
    R, E, piv, _, _ = reduce_rows(A)
    ranks, codes, x0s, kinds = [], [], [], []
    for j in range(B.cols):
        p = analyze(A,B[:,j])
        ranks.append(p["info"]["augmented_rank"])
        typ = p["info"]["solution_type"]
        kinds.append(typ)
        codes.append({"none":0,"unique":1,"infinite":2}[typ])
        x0s.append(p["matrices"].get("particular", sp.zeros(A.cols,1)))
    values = {
        "A": A, "targets": B, "rref_A": R, "E": E,
        "transformed_targets": E*B,
        "augmented_ranks": sp.Matrix([ranks]), "type_codes": sp.Matrix([codes]),
        "particular_columns": sp.Matrix.hstack(*x0s),
    }
    return packet("targets",values,rank=len(piv),m=A.rows,n=A.cols,
                  solution_types=kinds,particular_note="無解的欄用零佔位，依 solution_types 閱讀。")

def right_inverse(A, targets):
    A, B = matrix(A), matrix(targets)
    R, E, piv, _, _ = reduce_rows(A)
    if len(piv) != A.rows:
        raise ValueError("這一格請使用 rank(A)=m 的矩陣。")
    if B.rows != A.rows:
        raise ValueError("targets 的列數須等於 m。")
    P = A[:,piv]
    J = sp.zeros(A.cols,A.rows)
    Pinv = P.inv()
    for i, row in enumerate(piv):
        J[row,:] = Pinv[i,:]
    X = J*B
    K, free = kernel_from_rref(R,piv)
    return packet("right_inverse",{
        "A":A,"targets":B,"pivot_block":P,"right_inverse":J,
        "A_times_right_inverse":A*J,"solutions":X,"images":A*X,"kernel_basis":K,
    },m=A.rows,n=A.cols,rank=len(piv),pivots=piv,free_columns=free)

def column_relations(A, coefficients):
    A, C = matrix(A), matrix(coefficients)
    if C.rows != A.cols:
        raise ValueError("coefficients 的列數須等於 A 的欄數。")
    R,E,piv,_,_=reduce_rows(A)
    return packet("relations",{
        "A":A,"R":R,"E":E,"coefficients":C,"original_combinations":A*C,
        "reduced_combinations":R*C,"transformed_combinations":E*A*C,
        "original_pivot_columns":A[:,piv] if piv else sp.zeros(A.rows,0),
        "reduced_pivot_columns":R[:,piv] if piv else sp.zeros(A.rows,0),
    },m=A.rows,n=A.cols,rank=len(piv),pivots=piv,
       zero_combinations=[all(v==0 for v in A*C[:,j]) for j in range(C.cols)])

def prefix_ranks(A):
    A=matrix(A)
    R,E,piv,_,_=reduce_rows(A)
    ranks=[0]+[A[:,:j].rank() for j in range(1,A.cols+1)]
    return packet("prefix_ranks",{
        "A":A,"R":R,"prefix_lengths":sp.Matrix([list(range(A.cols+1))]),
        "ranks":sp.Matrix([ranks]),"increments":sp.Matrix([[ranks[j+1]-ranks[j] for j in range(A.cols)]]),
    },m=A.rows,n=A.cols,rank=len(piv),pivots=piv)

def parameter_case(t="1", s="1", trace=False):
    t,s=rational(t),rational(s)
    p=analyze([[1,1],[1,t]],[1,s],trace=trace)
    p["info"].update(parameter_t=str(t),parameter_s=str(s))
    return p

def _array(M):
    if isinstance(M,sp.MatrixBase):
        if M.rows==0 or M.cols==0:
            return np.empty(M.shape,dtype=object)
        return np.array(M.tolist(),dtype=object)
    return np.asarray(M,dtype=object)

def serialize(p):
    arrays={}
    exact={}
    for k,M in p["matrices"].items():
        a=_array(M)
        arrays[k]=np.asarray(a,dtype=float)
        exact[k]={"shape":list(a.shape),"values":np.vectorize(str,otypes=[str])(a).tolist()}
    return arrays,{"kind":p["kind"],"info":p["info"],"exact":exact}

def save_cases(cases, directory):
    out=Path(directory)
    out.mkdir(parents=True,exist_ok=True)
    arrays,records={},{}
    for name,p in cases.items():
        ar,rec=serialize(p)
        records[name]=rec
        arrays.update({name+"__"+k:v for k,v in ar.items()})
    np.savez_compressed(out/"arrays.npz",**arrays)
    totals={"cases":len(cases),"arrays":len(arrays),"values":sum(a.size for a in arrays.values())}
    data={"lesson":LESSON,"cases":records,"totals":totals}
    (out/"results.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    return totals

def verify(p):
    v=p["matrices"]; i=p["info"]
    if p["kind"]=="system":
        A,b=v["A"],v["b"]
        assert v["rref_A"] == A.rref()[0]
        assert v["rref_augmented"] == A.row_join(b).rref()[0]
        assert v["row_transform"]*A == v["rref_A"]
        assert v["augmented_transform"]*A.row_join(b) == v["rref_augmented"]
        assert A*v["kernel_basis"] == sp.zeros(A.rows,i["nullity"])
        assert v["left_kernel_basis"].T*A == sp.zeros(i["left_nullity"],A.cols)
        assert i["rank"]+i["nullity"]==A.cols
        if i["solution_type"]=="none":
            w=v["left_witness"]
            assert w.T*A==sp.zeros(1,A.cols) and w.T*b==sp.ones(1,1)
        else:
            assert A*v["particular"]==b
            assert A*v["solution_samples"]==b*sp.ones(1,v["solution_samples"].cols)
    elif p["kind"]=="block":
        assert v["input_block"].rref()[0]==v["output_rref"]==v["expected"]
        assert v["block_transform"]*v["input_block"]==v["output_rref"]
    elif p["kind"]=="right_inverse":
        assert v["A"]*v["right_inverse"]==sp.eye(v["A"].rows)
        assert v["A"]*v["solutions"]==v["targets"]
    elif p["kind"]=="relations":
        assert v["E"]*v["A"]==v["R"]
        assert v["reduced_combinations"]==v["transformed_combinations"]
    elif p["kind"]=="prefix_ranks":
        assert list(v["increments"])==[int(j in i["pivots"]) for j in range(i["n"])]
    elif p["kind"]=="targets":
        for j,t in enumerate(i["solution_types"]):
            ra=v["A"].row_join(v["targets"][:,j]).rank()
            assert ra==v["augmented_ranks"][j]
            assert (t=="none")== (ra!=i["rank"])
            if t!="none":
                assert v["A"]*v["particular_columns"][:,j]==v["targets"][:,j]

def build(seed=88):
    cases={}
    def add(name,p):
        verify(p);cases[name]=p
    A0=[[1,2,3],[2,4,7]]
    add("opening",analyze(A0,[4,9],trace=True))
    add("nonzero_rows",analyze([[1,2],[2,4],[3,6]],[3,6,9],trace=True))
    add("zero",zero_system())
    for m,n in [(2,4),(4,2),(3,3)]:
        add(f"extreme_{m}x{n}",maximal_matrix(m,n))
    tall=[[1,0],[0,1],[1,1]]
    add("tall_unique",analyze(tall,[2,-1,1],trace=True))
    add("tall_none",analyze(tall,[2,-1,2],trace=True))
    add("under_infinite",analyze([[1,0,1],[0,1,1]],[2,1],parameters=[[0,1,-2,3]]))
    add("under_none",analyze([[1,1,0],[2,2,0]],[1,3],trace=True))
    add("over_infinite",analyze([[1,1],[2,2],[3,3]],[1,2,3]))
    add("four_by_three",analyze([[1,0,0],[0,1,0],[0,0,1],[1,1,1]],[0,0,0,1]))
    add("fixed_b",analyze([[1,0],[0,0]],[1,0]))
    add("other_b",analyze([[1,0],[0,0]],[1,1]))
    add("rank_equal",analyze([[1,2,3],[2,4,6]],[4,8]))
    add("rank_added",analyze([[1,2,3],[2,4,6]],[4,9]))
    add("all_targets",right_inverse([[1,0,2],[0,1,-1]],[[2,-1,0],[1,3,-2]]))
    add("target_grid",target_scan([[1,0],[0,0]],[[-2,-1,0,1,2,1,0],[0,0,0,0,0,1,-1]]))
    B=[[2,4,2],[1,2,1],[0,0,3]]
    add("row_trace",analyze(B,[6,3,3],trace=True))
    for mode in ["zeros","prefix","scale","identity","copy"]:
        add("block_"+mode,block_case(B,mode))
    add("arbitrary_columns",block_case([[1,2,0],[0,0,1]],"selected",indices=[1,2]))
    add("column_relations",column_relations(B,[[-2,0],[1,0],[0,1]]))
    add("prefix_rank",prefix_ranks([[1,2,0,3],[0,0,1,-1],[0,0,0,0]]))
    for t,s in [("1","1"),("1","2"),("2","3"),("1/100","-1")]:
        add("parameters_"+t.replace("/","_")+"_"+s.replace("-","neg"),parameter_case(t,s))
    rng=np.random.default_rng(seed)
    for j,(m,n) in enumerate([(3,4),(4,3),(2,5),(3,3)]):
        A=sp.Matrix(rng.integers(-3,4,size=(m,n)).tolist())
        x=sp.Matrix(rng.integers(-2,3,size=(n,1)).tolist())
        add("fresh_"+str(j+1),analyze(A,A*x))
    return cases

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default=f"experiments/output/{LESSON}/main")
    parser.add_argument("--seed",type=int,default=88)
    args=parser.parse_args()
    cases=build(args.seed)
    print(json.dumps(save_cases(cases,args.output),ensure_ascii=False))

if __name__=="__main__":
    main()
