"""Exact span, generator changes, and row-space experiments for Exercise 1.6."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import sympy as sp

BASE = "20261117-seventieth-la-exercise-1-6-2021"
LESSON = "linear-combinations-span-exercises-2021"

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

def column(value, n):
    v = matrix(value)
    if v.shape != (n, 1):
        raise ValueError(f"係數或目標須為長度 {n} 的欄向量。")
    return v

def kernel(A):
    ns = A.nullspace()
    return sp.Matrix.hstack(*ns) if ns else sp.zeros(A.cols, 0)

def packet(kind, matrices, **info):
    return {"kind": kind, "matrices": matrices, "info": info}

def solve_coefficients(U, z):
    U = matrix(U)
    z = column(z, U.rows)
    R, piv = U.row_join(z).rref()
    rank = U.rank()
    consistent = U.cols not in piv
    K = kernel(U)
    out = {"U": U, "z": z, "augmented": U.row_join(z), "rref": R, "kernel": K}
    info = {"ambient": U.rows, "generators": U.cols, "rank": rank,
            "nullity": U.cols-rank, "in_span": consistent,
            "augmented_rank": len(piv), "pivots": list(piv),
            "coefficient_rule": "自由係數設為 0，取得一組特解"}
    if consistent:
        a = sp.zeros(U.cols, 1)
        for i, p in enumerate(piv):
            a[p] = R[i, U.cols]
        out.update(coefficients=a, reconstructed=U*a)
    else:
        h = next(v for v in U.T.nullspace() if (v.T*z)[0] != 0)
        h = h/(h.T*z)[0]
        out.update(witness=h, witness_on_U=h.T*U, witness_on_z=h.T*z)
    return packet("membership", out, **info)

def compare_spans(U, V):
    U, V = matrix(U), matrix(V)
    if U.rows != V.rows:
        raise ValueError("兩組向量須位於同一個 R^n。")
    rank_u, rank_v, joined = U.rank(), V.rank(), U.row_join(V).rank()
    m = {"U": U, "V": V, "rref_U_transpose": U.T.rref()[0],
         "rref_V_transpose": V.T.rref()[0], "joined": U.row_join(V)}
    forward = joined == rank_v
    reverse = joined == rank_u
    for name, source, target in [("U_from_V", V, U), ("V_from_U", U, V)]:
        xs = []
        flags = []
        for j in range(target.cols):
            p = solve_coefficients(source, target[:, j])
            flags.append(p["info"]["in_span"])
            if p["info"]["in_span"]:
                xs.append(p["matrices"]["coefficients"])
            elif name+"_witness" not in m:
                m[name+"_witness"] = p["matrices"]["witness"]
                m[name+"_outside"] = target[:, j]
        if all(flags):
            m[name] = sp.Matrix.hstack(*xs)
    return packet("compare", m, rank_U=rank_u, rank_V=rank_v, joined_rank=joined,
                  U_inside_V=forward, V_inside_U=reverse, equal=forward and reverse)

def extension(U, extra, coefficients):
    U, W = matrix(U), matrix(extra)
    if U.rows != W.rows:
        raise ValueError("新增向量的長度須和原向量相同。")
    a = column(coefficients, U.cols)
    V = U.row_join(W)
    b = a.col_join(sp.zeros(W.cols, 1))
    return packet("extension", {"U": U, "extra": W, "V": V, "old_coefficients": a,
                  "new_coefficients": b, "target": U*a, "new_target": V*b},
                  rank_U=U.rank(), rank_V=V.rank(), added=W.cols,
                  equal_span=U.rank()==V.rank(), fills_ambient=U.rank()==U.rows)

def transform_generators(U, T, coefficients):
    U, T = matrix(U), matrix(T)
    if U.cols != T.rows:
        raise ValueError("T 的列數須等於原生成向量的數目。")
    a = column(coefficients, U.cols)
    V = U*T
    z = U*a
    m = {"U": U, "T": T, "V": V, "old_coefficients": a, "target": z}
    invertible = T.rows == T.cols and T.det() != 0
    solve = solve_coefficients(V, z)
    if invertible:
        inv = T.inv()
        b = inv*a
        m.update(inverse_T=inv, new_coefficients=b, new_target=V*b,
                 coefficient_difference=T*b-a, image_difference=U*(T*b-a))
        if U.cols == 2:
            grid = sp.Matrix(list(itertools.product(range(-2, 3), repeat=2))).T
            m.update(old_grid=grid, new_grid=inv*grid,
                     old_points=U*grid, new_points=V*inv*grid)
    elif solve["info"]["in_span"]:
        b = solve["matrices"]["coefficients"]
        m.update(new_coefficients=b, new_target=V*b,
                 coefficient_difference=T*b-a, image_difference=U*(T*b-a))
    else:
        m.update(witness=solve["matrices"]["witness"],
                 witness_on_V=solve["matrices"]["witness_on_U"],
                 witness_on_target=solve["matrices"]["witness_on_z"])
    return packet("transform", m, rank_U=U.rank(), rank_V=V.rank(),
                  rank_T=T.rank(), invertible_T=invertible,
                  determinant_T=str(T.det()) if T.rows==T.cols else None,
                  equal_span=U.rank()==V.rank(), target_representable=solve["info"]["in_span"],
                  rule="V = U T；可逆時新係數 b = T^{-1} a")

def sum_difference(u, v, coefficients):
    u, v = matrix(u), matrix(v)
    if u.cols != 1 or v.shape != u.shape:
        raise ValueError("u、v 須是相同長度的欄向量。")
    p = transform_generators(u.row_join(v), [[1, 1], [1, -1]], coefficients)
    p["kind"] = "sum_difference"
    return p

def scaling(U, scales, coefficients):
    U = matrix(U)
    c = column(scales, U.cols)
    p = transform_generators(U, sp.diag(*list(c)), coefficients)
    kept = [j for j in range(U.cols) if c[j] != 0]
    dropped = [j for j in range(U.cols) if c[j] == 0]
    retained = U[:, kept] if kept else sp.zeros(U.rows, 0)
    p["kind"] = "scaling"
    p["matrices"].update(scales=c, retained_generators=retained)
    p["info"].update(kept=kept, dropped=dropped, all_nonzero=not dropped,
                     retained_rank=retained.rank(),
                     zero_rule="被乘成零的向量都在保留向量的 span 內，才保留完整 span")
    return p

def subset_scan(U):
    U = matrix(U)
    if U.cols > 6:
        raise ValueError("這張逐子集合圖使用最多 6 個生成向量。")
    masks = list(itertools.product([0, 1], repeat=U.cols))
    ranks = []
    for mask in masks:
        V = U*sp.diag(*mask)
        ranks.append(V.rank())
    return packet("subsets", {"U": U, "masks": sp.Matrix(masks),
                  "ranks": sp.Matrix(ranks),
                  "preserved": sp.Matrix([int(r==U.rank()) for r in ranks])},
                  rank=U.rank(), count=len(masks), kept_order="第 j 欄為 1 表示保留 u_j")

def shear(U, coefficient, coefficients, target_index=0, source_index=1):
    U = matrix(U)
    i, j = int(target_index), int(source_index)
    if not 0 <= i < U.cols or not 0 <= j < U.cols or i == j:
        raise ValueError("請選兩個不同且有效的 0 起算向量索引。")
    c = rational(coefficient)
    T = sp.eye(U.cols)
    T[j, i] = c
    p = transform_generators(U, T, coefficients)
    p["kind"] = "shear"
    p["info"].update(c=str(c), target_index=i, source_index=j)
    return p

def elementary(m, kind, i, j=0, coefficient=1):
    m, i, j = int(m), int(i), int(j)
    if not 0 <= i < m:
        raise ValueError("目標列索引超出範圍。")
    E = sp.eye(m)
    c = rational(coefficient)
    if kind == "scale":
        if c == 0:
            raise ValueError("初等列縮放的倍率須非零。")
        E[i, i] = c
        label = f"R{i+1} 乘以 {c}"
    elif kind in ("swap", "add"):
        if not 0 <= j < m or i == j:
            raise ValueError("交換與相加須使用兩個不同的有效列索引。")
        if kind == "swap":
            E.row_swap(i, j)
            label = f"R{i+1} 與 R{j+1} 交換"
        else:
            E[i, j] = c
            label = f"R{i+1} 加上 ({c}) R{j+1}"
    else:
        raise ValueError("kind 可選 swap、scale、add。")
    return E, label

def row_operation(A, kind, i, j=0, coefficient=1, coefficients=None):
    A = matrix(A)
    alpha = sp.ones(A.rows, 1) if coefficients is None else column(coefficients, A.rows)
    E, label = elementary(A.rows, kind, i, j, coefficient)
    B = E*A
    beta = E.inv().T*alpha
    return packet("row_operation", {"A": A, "E": E, "inverse_E": E.inv(), "B": B,
                  "old_coefficients": alpha, "new_coefficients": beta,
                  "target": alpha.T*A, "new_target": beta.T*B,
                  "rref_A": A.rref()[0], "rref_B": B.rref()[0]},
                  kind_of_operation=kind, operation=label, i=int(i), j=int(j),
                  c=str(rational(coefficient)), rank=A.rank(),
                  determinant_E=str(E.det()), rule="beta = E^{-T} alpha")

def reduce_rows(A, coefficients=None, choose_last=False):
    A = matrix(A)
    alpha = sp.ones(A.rows, 1) if coefficients is None else column(coefficients, A.rows)
    R, E = A.copy(), sp.eye(A.rows)
    matrices = {"A": A, "old_coefficients": alpha,
                "trace_00": R.copy(), "transform_00": E.copy(), "coefficient_00": alpha.copy()}
    operations = ["原矩陣"]
    pivots = []
    row = 0
    def act(kind, i, j=0, coefficient=1):
        nonlocal R, E
        F, label = elementary(A.rows, kind, i, j, coefficient)
        R, E = F*R, F*E
        k = len(operations)
        operations.append(label)
        matrices[f"trace_{k:02d}"] = R.copy()
        matrices[f"transform_{k:02d}"] = E.copy()
        matrices[f"coefficient_{k:02d}"] = E.inv().T*alpha
    for col in range(A.cols):
        candidates = [i for i in range(row, A.rows) if R[i, col] != 0]
        if not candidates:
            continue
        p = candidates[-1] if choose_last else candidates[0]
        if p != row:
            act("swap", row, p)
        if R[row, col] != 1:
            act("scale", row, coefficient=1/R[row, col])
        for i in range(A.rows):
            if i != row and R[i, col] != 0:
                act("add", i, row, -R[i, col])
        pivots.append(col)
        row += 1
        if row == A.rows:
            break
    r = len(pivots)
    beta = E.inv().T*alpha
    basis = R[:r, :]
    matrices.update(R=R, E=E, inverse_E=E.inv(), new_coefficients=beta,
                    target=alpha.T*A, new_target=beta.T*R,
                    row_basis=basis, basis_coefficients=beta[:r, :],
                    basis_target=beta[:r, :].T*basis,
                    original_row_coefficients=E.inv()[:, :r],
                    reconstructed_A=E.inv()[:, :r]*basis,
                    kernel=kernel(A), row_kernel_product=basis*kernel(A))
    return packet("reduction", matrices, rank=r, m=A.rows, n=A.cols,
                  pivots=pivots, operations=operations, steps=len(operations),
                  choose_last=bool(choose_last), determinant_E=str(E.det()))

def row_membership(A, target):
    A = matrix(A)
    p = solve_coefficients(A.T, target)
    p["kind"] = "row_membership"
    p["matrices"]["A"] = A
    return p

def row_column_comparison(A, E):
    A, E = matrix(A), matrix(E)
    if E.shape != (A.rows, A.rows) or E.det() == 0:
        raise ValueError("E 須為可逆方陣，階數等於 A 的列數。")
    B = E*A
    col = compare_spans(A, B)
    m = {"A": A, "B": B, "E": E, "inverse_E": E.inv(),
         "rref_A": A.rref()[0], "rref_B": B.rref()[0],
         "kernel_A": kernel(A), "kernel_B": kernel(B),
         "joined_columns": A.row_join(B)}
    for key, val in col["matrices"].items():
        if "witness" in key or "outside" in key:
            m[key] = val
    return packet("row_column", m, rank=A.rank(), column_spaces_equal=col["info"]["equal"],
                  joined_column_rank=col["info"]["joined_rank"], row_spaces_equal=True)

def verify(p):
    m, i, kind = p["matrices"], p["info"], p["kind"]
    if kind in ("membership", "row_membership"):
        if i["in_span"]:
            assert m["U"]*m["coefficients"] == m["z"]
        else:
            assert m["witness"].T*m["U"] == sp.zeros(1, m["U"].cols)
            assert m["witness"].T*m["z"] == sp.ones(1, 1)
        assert m["U"]*m["kernel"] == sp.zeros(m["U"].rows, m["kernel"].cols)
    elif kind == "extension":
        assert m["target"] == m["new_target"]
    elif kind in ("transform", "sum_difference", "scaling", "shear"):
        assert m["U"]*m["T"] == m["V"]
        if i["target_representable"]:
            assert m["target"] == m["new_target"]
            assert m["image_difference"] == sp.zeros(m["U"].rows, 1)
        else:
            assert m["witness"].T*m["V"] == sp.zeros(1, m["V"].cols)
            assert m["witness"].T*m["target"] == sp.ones(1, 1)
        if i["invertible_T"]:
            assert m["T"]*m["inverse_T"] == sp.eye(m["T"].rows)
    elif kind == "row_operation":
        assert m["E"]*m["A"] == m["B"]
        assert m["target"] == m["new_target"]
        assert m["rref_A"] == m["rref_B"]
    elif kind == "reduction":
        assert m["E"]*m["A"] == m["R"] == m["A"].rref()[0]
        assert m["target"] == m["new_target"] == m["basis_target"]
        assert m["A"] == m["reconstructed_A"]
        for k in range(i["steps"]):
            assert m[f"transform_{k:02d}"]*m["A"] == m[f"trace_{k:02d}"]
            assert m[f"coefficient_{k:02d}"].T*m[f"trace_{k:02d}"] == m["target"]
    elif kind == "row_column":
        assert m["rref_A"] == m["rref_B"]
        assert m["B"]*m["kernel_A"] == sp.zeros(m["B"].rows, m["kernel_A"].cols)
    elif kind == "compare":
        if "U_from_V" in m:
            assert m["V"]*m["U_from_V"] == m["U"]
        if "V_from_U" in m:
            assert m["U"]*m["V_from_U"] == m["V"]
    return True


def coefficient_family(U, target, parameters=None):
    p = solve_coefficients(U, target)
    if not p["info"]["in_span"]:
        p["info"]["family_available"] = False
        return p
    K = p["matrices"]["kernel"]
    f = K.cols
    if f == 0:
        P = sp.zeros(0, 1)
    elif parameters is None:
        P = sp.zeros(f, 3)
        for j in range(f):
            P[j, 0], P[j, 2] = -1, 1
    else:
        P = matrix(parameters)
        if P.rows != f:
            raise ValueError(f"自由參數矩陣需要 {f} 列，每一欄是一組參數。")
    samples = p["matrices"]["coefficients"]*sp.ones(1,P.cols)+K*P
    p["matrices"].update(parameters=P, coefficient_samples=samples,
                         sample_targets=p["matrices"]["U"]*samples)
    p["info"].update(family_available=True, family_count=P.cols)
    return p

def random_change(ambient=2, generators=3, seed=93, shear_value=2, coefficients=None):
    n, g = int(ambient), int(generators)
    if min(n,g)<1:
        raise ValueError("ambient、generators 須為正整數。")
    rng = np.random.default_rng(int(seed))
    U = sp.Matrix(rng.integers(-3,4,size=(n,g)).tolist())
    T = sp.eye(g)
    c = rational(shear_value)
    for j in range(g-1):
        T[j+1,j] = c
    a = sp.ones(g,1) if coefficients is None else column(coefficients,g)
    p = transform_generators(U,T,a)
    p["info"].update(ambient=n,generators=g,seed=int(seed),shear_value=str(c))
    return p

def build(seed=91):
    U = sp.Matrix([[2, 1], [1, -1]])
    D = sp.Matrix([[1, 0, 1], [0, 1, 1]])
    A = sp.Matrix([[1, 2, 0, 1], [2, 4, 1, 3], [1, 2, 1, 2]])
    alpha = [2, -1, 3]
    cases = {
        "membership_inside": solve_coefficients([[1,0],[0,1],[1,1]], [3,-2,1]),
        "membership_outside": solve_coefficients([[1,0],[0,1],[1,1]], [3,-2,2]),
        "dependent_coefficients": solve_coefficients([[1,2,0],[0,0,1]], [3,2]),
        "zero_span": solve_coefficients([[0,0],[0,0]], [0,0]),
        "extension_plane": extension(U, [[3,-1],[0,4]], [3,-2]),
        "extension_same_line": extension([[1],[2]], [[2],[4]], [3]),
        "extension_larger": extension([[1],[2]], [[0],[1]], [3]),
        "compare_strict": compare_spans([[1],[2]], [[1,0],[2,1]]),
        "compare_equal": compare_spans([[1,0],[0,1]], U),
        "same_dimension": compare_spans([[1],[0]], [[0],[1]]),
        "sum_difference": sum_difference(U[:,0], U[:,1], [3,-2]),
        "sum_dependent": sum_difference([1,2], [2,4], [3,-1]),
        "sum_equal": sum_difference([1,2], [1,2], [3,-1]),
        "scaling_nonzero": scaling(D, [2,-3,"1/2"], [2,-1,3]),
        "scaling_redundant_zero": scaling(D, [2,-3,0], [2,-1,3]),
        "scaling_essential_zero": scaling(sp.eye(2), [1,0], [2,3]),
        "scaling_all_zero": scaling(D, [0,0,0], [1,-1,0]),
        "subsets": subset_scan(D),
        "shear": shear(U, 3, [3,-2]),
        "shear_zero": shear(U, 0, [3,-2]),
        "shear_fraction": shear([[1,0,1],[0,1,1],[1,1,0]], "-2/3", [2,-1,3], 2, 0),
        "row_swap": row_operation(A, "swap", 0, 2, coefficients=alpha),
        "row_scale": row_operation(A, "scale", 1, coefficient=-2, coefficients=alpha),
        "row_add": row_operation(A, "add", 2, 0, -3, alpha),
        "reduction": reduce_rows(A, alpha),
        "reduction_other_path": reduce_rows(A, alpha, choose_last=True),
        "reduction_zero": reduce_rows(sp.zeros(3,4), alpha),
        "row_inside": row_membership(A, [3,6,2,5]),
        "row_outside": row_membership(A, [3,6,2,6]),
        "row_column": row_column_comparison([[1,0],[1,0]], [[1,0],[-1,1]]),
        "general_invertible": transform_generators(U, [[1,2],[3,5]], [3,-2]),
        "singular_preserves": transform_generators([[1,2],[2,4]], [[1,0],[0,0]], [3,-1]),
        "singular_loses": transform_generators(U, [[1,0],[0,0]], [3,-2]),
        "rectangular_compression": transform_generators(D, [[1,0],[0,1],[0,0]], [2,-1,3]),
        "unequal_counts_same_span": compare_spans(D, sp.eye(2)),
    }
    rng = np.random.default_rng(int(seed))
    for k in range(8):
        n, g = 2+(k%2), 2+(k%3)
        V = sp.Matrix(rng.integers(-3,4,size=(n,g)).tolist())
        a = rng.integers(-3,4,size=g).tolist()
        T = sp.eye(g)
        for j in range(g-1):
            T[j+1,j] = int(rng.integers(-2,3))
        if k%2:
            T[:,0] = -2*T[:,0]
        cases[f"fresh_{k+1:02d}"] = transform_generators(V,T,a)
    for p in cases.values():
        verify(p)
    return cases

def save_cases(cases, directory, seed=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {}
    records = {}
    for name, p in cases.items():
        exact = {}
        for key, M in p["matrices"].items():
            a = np.array(M.tolist(), dtype=float).reshape(M.rows, M.cols)
            arrays[name+"__"+key] = a
            exact[key] = {"shape":[M.rows,M.cols], "values":[[str(v) for v in row] for row in M.tolist()]}
        records[name] = {"kind":p["kind"],"info":p["info"],"exact":exact}
    np.savez_compressed(directory/"arrays.npz", **arrays)
    result = {"lesson":LESSON,"seed":seed,"cases":records,
              "counts":{"cases":len(cases),"arrays":len(arrays),"values":sum(a.size for a in arrays.values())}}
    (directory/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result["counts"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",default="output/"+LESSON+"/main")
    parser.add_argument("--seed",type=int,default=91)
    args = parser.parse_args()
    print(json.dumps(save_cases(build(args.seed), args.out, args.seed),ensure_ascii=False))
