r"""行列式、方向面積、正交投影與最小平方的可重跑算例。
執行：.qa\torch-env\Scripts\python.exe experiments\morning_mathgeometry2026_mechanics.py
精確結果使用 SymPy；NumPy 部分保留實際浮點數。圖由另一支 plots.py 讀取結果。
"""
from pathlib import Path
from itertools import permutations
import json
import platform
import numpy as np
import sympy as sp

R = sp.Rational
M = sp.Matrix

def exact(value):
    if isinstance(value, sp.MatrixBase):
        return [[str(sp.simplify(x)) for x in row] for row in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [exact(x) for x in value]
    return str(sp.simplify(value))

def permutation_terms(a):
    rows = []
    for p in permutations(range(a.rows)):
        inversions = sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))
        product = sp.prod(a[i, p[i]] for i in range(a.rows))
        rows.append({"columns": [x + 1 for x in p], "inversions": inversions,
                     "sign": (-1)**inversions, "product": str(product),
                     "term": str((-1)**inversions * product)})
    assert sum(sp.sympify(r["term"]) for r in rows) == a.det()
    return rows

def tri_recurrence(n, a, b, c):
    if n == 0:
        return 1
    previous, current = 1, a
    for _ in range(2, n + 1):
        previous, current = current, a * current - b * c * previous
    return current

def tri_matrix(n, a, b, c):
    return M(n, n, lambda i, j: a if i == j else b if i == j + 1 else c if j == i + 1 else 0)

def projector(c):
    return c * (c.T * c).inv() * c.T

def finite_float(x):
    x = float(x)
    return x if np.isfinite(x) else str(x)

out = {"runtime": {"python": platform.python_version(), "numpy": np.__version__, "sympy": sp.__version__}}

# 方向面積：同一底邊，沿底邊剪切只移動頂端，不改垂直高度。
u, v = M([2, 1]), M([1, 3])
parallel = u * (u.dot(v) / u.dot(u))
perpendicular = v - parallel
normal = M([-u[1], u[0]]) / sp.sqrt(u.dot(u))
a2 = M.hstack(u, v)
assert parallel == u and perpendicular == M([-1, 2])
assert sp.simplify(sp.sqrt(u.dot(u)) * normal.dot(v)) == a2.det() == 5
shears = []
for t in [-2, 0, 1, 2]:
    vt = v + t * u
    shears.append({"t": t, "second_column": exact(vt), "determinant": exact(M.hstack(u, vt).det())})
out["signed_area"] = {"u": exact(u), "v": exact(v), "parallel": exact(parallel),
    "perpendicular": exact(perpendicular), "unit_left_normal": exact(normal),
    "base_length": exact(sp.sqrt(u.dot(u))), "signed_height": exact(normal.dot(v)),
    "determinant": exact(a2.det()), "swapped": exact(M.hstack(v, u).det()),
    "collinear": exact(M.hstack(u, 3*u).det()), "shears": shears}

# 原稿三階矩陣：排列展開、換列與 LU 是同一個 -7。
a3 = M([[0, 2, 1], [1, 1, 0], [2, 3, 4]])
perm3 = permutation_terms(a3)
pmat = M([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
lower = M([[1, 0, 0], [0, 1, 0], [2, R(1,2), 1]])
upper = M([[1, 1, 0], [0, 2, 1], [0, 0, R(7,2)]])
assert pmat * a3 == lower * upper
out["permutation_three"] = {"matrix": exact(a3), "terms": perm3, "sum": exact(a3.det())}
out["lu"] = {"P": exact(pmat), "L": exact(lower), "U": exact(upper),
             "PA": exact(pmat*a3), "LU": exact(lower*upper),
             "detP": exact(pmat.det()), "detL": exact(lower.det()),
             "detU": exact(upper.det()), "detA": exact(a3.det())}
# 2018 det(v5) 投影片第40頁：24種選法中兩項非零，-1 + 1 = 0。
k4 = M([[0, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 1]])
terms4 = permutation_terms(k4)
assert k4[0,:] + k4[2,:] == k4[1,:] + k4[3,:]
out["appendix_four"] = {"matrix": exact(k4), "terms": terms4,
    "nonzero_terms": [t for t in terms4 if t["term"] != "0"], "determinant": exact(k4.det()),
    "row_relation": "R1 + R3 = R2 + R4"}

# 三維中的平行四邊形：Gram 行列式是面積平方。
c = M([[1, -2], [1, 0], [0, 1]])
gram = c.T * c
c1, c2 = c[:,0], c[:,1]
c2perp = c2 - c1 * c1.dot(c2) / c1.dot(c1)
cross = c1.cross(c2)
assert gram.det() == cross.dot(cross) == c1.dot(c1)*c2perp.dot(c2perp) == 6
out["gram_area"] = {"C": exact(c), "gram": exact(gram), "det_gram": exact(gram.det()),
    "second_perpendicular": exact(c2perp), "cross_product": exact(cross),
    "base_length": exact(sp.sqrt(c1.dot(c1))), "height": exact(sp.sqrt(c2perp.dot(c2perp))),
    "area": exact(sp.sqrt(gram.det()))}

# 相同的精確可逆性問題，用不同數字尺度看 relative sensitivity。
out["conditioning"] = []
for name, diag, delta in [
    ("uniform_small", [1e-8, 1e-8], [0., 1e-16]),
    ("unequal_axes", [1e8, 1e-8], [0., 1e-8])
]:
    a = np.diag(diag)
    x = np.ones(2)
    b = a @ x
    db = np.array(delta)
    dx = np.linalg.solve(a, db)
    rel_b = np.linalg.norm(db) / np.linalg.norm(b)
    rel_x = np.linalg.norm(dx) / np.linalg.norm(x)
    out["conditioning"].append({"name": name, "diagonal": diag,
        "determinant": float(np.linalg.det(a)), "condition_2": float(np.linalg.cond(a)),
        "x": x.tolist(), "b": b.tolist(), "delta_b": db.tolist(), "delta_x": dx.tolist(),
        "relative_input_change": float(rel_b), "relative_solution_change": float(rel_x),
        "relative_amplification": float(rel_x / rel_b)})
out["slogdet"] = []
for label, diag in [("large", [1e200]*4), ("small", [1e-200]*4), ("singular", [1., 1., 1., 0.])]:
    a = np.diag(diag)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        direct = np.linalg.det(a)
        sign, logabs = np.linalg.slogdet(a)
    out["slogdet"].append({"case": label, "diagonal": diag, "det": finite_float(direct),
        "sign": finite_float(sign), "logabsdet": finite_float(logabs)})

# 一般三對角遞迴；離散 Laplacian 的 D_n=n+1。
for n in range(1, 9):
    assert tri_matrix(n, 2, -1, -1).det() == tri_recurrence(n, 2, -1, -1) == n+1
    assert tri_matrix(n, 3, 2, -1).det() == tri_recurrence(n, 3, 2, -1)
out["tridiagonal"] = {
    "laplacian_d0_to_d12": [tri_recurrence(n, 2, -1, -1) for n in range(13)],
    "laplacian_d999": tri_recurrence(999, 2, -1, -1),
    "asymmetric_a3_b2_cminus1_d0_to_d8": [tri_recurrence(n, 3, 2, -1) for n in range(9)],
    "ldl_pivots_first_six": [str(R(i+1, i)) for i in range(1, 7)],
    "exact_matrix_sizes": list(range(1, 9))}

# 原片四維 W 的投影與正交補係數，完整接回原先的兩組基底。
c4 = M([[1, 1], [1, -1], [-1, 1], [4, 2]])
t4 = M([[0, -3], [1, -1], [1, 0], [0, 1]])
v4 = M([1, 2, 3, 4])
b4 = (c4.T*c4).inv() * c4.T*v4
w4 = c4*b4
r4 = v4-w4
d4 = (t4.T*t4).inv()*t4.T*r4
assert c4.T*r4 == sp.zeros(2, 1)
assert t4*d4 == r4 and b4 == M([R(1,2),R(13,14)])
assert w4.dot(w4) + r4.dot(r4) == v4.dot(v4) == 30
p4 = projector(c4)
assert p4*p4 == p4 and p4.T == p4
out["four_dimensional"] = {"C": exact(c4), "T": exact(t4), "v": exact(v4),
    "gram": exact(c4.T*c4), "rhs": exact(c4.T*v4), "coefficients": exact(b4),
    "projected": exact(w4), "residual": exact(r4), "complement_coefficients": exact(d4),
    "projected_norm_squared": exact(w4.dot(w4)), "residual_norm_squared": exact(r4.dot(r4)),
    "input_norm_squared": exact(v4.dot(v4)), "projection_matrix": exact(p4),
    "combined_basis_determinant": exact(M.hstack(c4,t4).det())}

# 同一平面的正交化、QR、改基底與係數變換。
v3 = M([1, 3, 4])
p3 = projector(c)
b3 = (c.T*c).inv()*c.T*v3
q = M.hstack(c1/sp.sqrt(2), c2perp/sp.sqrt(3))
r = q.T*c
change = M([[1, 1], [0, 1]])
newc = c*change
newb = change.inv()*b3
assert sp.simplify(q.T*q) == sp.eye(2)
assert sp.simplify(q*r) == c and sp.simplify(q*q.T) == p3
assert projector(newc) == p3 and newc*newb == c*b3
qnp, rnp = np.linalg.qr(np.array(c).astype(float), mode="reduced")
bnp = np.linalg.solve(rnp, qnp.T@np.array(v3).astype(float).ravel())
np.testing.assert_allclose(bnp, [4, 2], rtol=0, atol=1e-12)
out["qr_basis"] = {"C": exact(c), "Q": exact(q), "R": exact(r),
    "Qt_v": exact(q.T*v3), "coefficients": exact(b3), "P": exact(p3),
    "change_matrix": exact(change), "new_basis": exact(newc), "new_coefficients": exact(newb),
    "projected": exact(c*b3), "numpy_Q": qnp.tolist(), "numpy_R": rnp.tolist(),
    "numpy_coefficients": bnp.tolist(),
    "numpy_P_error": float(np.max(np.abs(qnp@qnp.T - np.array(p3).astype(float))))}

# 同樣投到 x 軸，指定不同的投射方向。
e = M([[1, 1], [0, 0]])
p = M([[1, 0], [0, 0]])
v = M([0, 1])
assert e*e == e and p*p == p and p.T == p
out["oblique"] = {"E": exact(e), "P": exact(p), "v": exact(v),
    "E_v": exact(e*v), "P_v": exact(p*v),
    "oblique_distance_squared": exact((v-e*v).dot(v-e*v)),
    "orthogonal_distance_squared": exact((v-p*v).dot(v-p*v)),
    "oblique_kernel_basis": exact(M([-1,1]))}

# 平移到不過原點的平面 n^T x=3。
n = M([1,-1,2])
offset = sp.Integer(3)
affine_w = v3 - n * (n.dot(v3)-offset)/n.dot(n)
affine_r = v3-affine_w
assert n.dot(affine_w) == offset and affine_w == M([R(1,2),R(7,2),3])
out["affine_plane"] = {"normal": exact(n), "offset": exact(offset), "v": exact(v3),
    "projected": exact(affine_w), "residual": exact(affine_r),
    "distance_squared": exact(affine_r.dot(affine_r)),
    "projection_of_origin": exact(n*offset/n.dot(n))}

# 三筆資料：中心化使常數欄與 x 欄垂直。
x = M([0,1,2])
y = M([1,2,2])
ones = sp.ones(3,1)
design = M.hstack(ones,x)
fit = (design.T*design).inv()*design.T*y
pred = design*fit
residual = y-pred
xbar, ybar = sum(x)/3, sum(y)/3
xc = x-ones*xbar
centered = M.hstack(ones,xc)
fit_centered = (centered.T*centered).inv()*centered.T*y
assert fit == M([R(7,6),R(1,2)])
assert centered*fit_centered == pred and fit_centered == M([R(5,3),R(1,2)])
out["centered_regression"] = {"x": exact(x), "y": exact(y), "design": exact(design),
    "x_mean": exact(xbar), "y_mean": exact(ybar), "x_centered": exact(xc),
    "gram_original": exact(design.T*design), "gram_centered": exact(centered.T*centered),
    "coefficients_original": exact(fit), "coefficients_centered": exact(fit_centered),
    "predictions": exact(pred), "residuals": exact(residual),
    "sse": exact(residual.dot(residual)),
    "gram_condition_original": float(np.linalg.cond(np.array(design.T*design).astype(float))),
    "gram_condition_centered": float(np.linalg.cond(np.array(centered.T*centered).astype(float)))}

# 加權最小平方：第三筆的平方誤差乘4，等同把第三列整列乘2。
weight = sp.diag(1,1,4)
weighted_fit = (design.T*weight*design).inv()*design.T*weight*y
weighted_pred = design*weighted_fit
weighted_residual = y-weighted_pred
assert weighted_fit == M([R(25,21),R(3,7)])
assert design.T*weight*weighted_residual == sp.zeros(2,1)
row_scale = sp.diag(1,1,2)
np_wfit = np.linalg.lstsq(np.array(row_scale*design).astype(float),
    np.array(row_scale*y).astype(float).ravel(), rcond=None)[0]
np.testing.assert_allclose(np_wfit, [25/21,3/7], atol=1e-12, rtol=0)
out["weighted_regression"] = {"weights": [1,1,4],
    "gram": exact(design.T*weight*design), "rhs": exact(design.T*weight*y),
    "coefficients": exact(weighted_fit), "predictions": exact(weighted_pred),
    "residuals": exact(weighted_residual),
    "weighted_sse": exact((weighted_residual.T*weight*weighted_residual)[0]),
    "ordinary_sse": exact(weighted_residual.dot(weighted_residual)),
    "old_fit_weighted_sse": exact((residual.T*weight*residual)[0]),
    "ordinary_residual_sum": exact(sum(weighted_residual)),
    "weighted_residual_sum": exact((ones.T*weight*weighted_residual)[0]),
    "numpy_coefficients": np_wfit.tolist()}

# 添入 x^2 的有效新方向：先扣除原有欄空間的部分。
oldp = projector(design)
feature = x.applyfunc(lambda z:z*z)
new_direction = feature-oldp*feature
gain = new_direction.dot(y)**2/new_direction.dot(new_direction)
increment = new_direction*(new_direction.dot(y)/new_direction.dot(new_direction))
expanded = M.hstack(design,feature)
quadratic_fit = expanded.inv()*y
assert design.T*new_direction == sp.zeros(2,1)
assert gain == residual.dot(residual) == R(1,6)
assert pred+increment == y and quadratic_fit == M([1,R(3,2),R(-1,2)])
out["extra_feature"] = {"feature": exact(feature), "new_direction": exact(new_direction),
    "q_dot_y": exact(new_direction.dot(y)), "q_norm_squared": exact(new_direction.dot(new_direction)),
    "sse_drop": exact(gain), "prediction_increment": exact(increment),
    "quadratic_coefficients": exact(quadratic_fit), "new_sse": "0"}
aa, bb, cc = sp.symbols("a b c")
vandermonde = M([[1,aa,aa**2],[1,bb,bb**2],[1,cc,cc**2]])
assert sp.expand(vandermonde.det()-(bb-aa)*(cc-aa)*(cc-bb)) == 0
out["quadratic_rank"] = {"three_point_determinant": "(b-a)*(c-a)*(c-b)",
    "at_0_1_2": exact(expanded.det()),
    "binary_rank": M([[1,0,0],[1,1,1],[1,0,0],[1,1,1]]).rank()}

out["checks"] = "passed"
target = Path("experiments/output/morning-mathgeometry2026/results.json")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
