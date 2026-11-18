"""2021 內積短片：21 點求和、Gram 矩陣與可改採樣點。"""
from pathlib import Path
import json
import math
import numpy as np
import sympy as s
import matplotlib.pyplot as plt
from matplotlib import font_manager

x = s.symbols("x", real=True)
DEFAULT = {
    "NODES": [str(s.Rational(i, 10)) for i in range(-10, 11)],
    "WEIGHTS": None,
    "DEGREE": 2,
    "COEFFICIENTS": ["1", "2", "3"],
    "WAVE_FREQUENCY": 10,
    "INNER_SCALE": "2",
    "VECTOR": ["1", "2"],
}
CHANGED = {
    "NODES": ["-1", "-1/2", "0", "1/2", "1"],
    "WEIGHTS": ["1", "2", "3", "2", "1"],
    "DEGREE": 5,
    "COEFFICIENTS": ["2", "-1", "1/2", "0", "3", "-2"],
    "WAVE_FREQUENCY": 4,
    "INNER_SCALE": "-1",
    "VECTOR": ["2", "-1", "3"],
}

def rational(value):
    return s.Rational(str(value))

def configure_font():
    candidates = ["Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans CJK JP",
                  "Arial Unicode MS", "DejaVu Sans"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in candidates if f in available]
    plt.rcParams["axes.unicode_minus"] = False

def matrix_record(value):
    M = s.Matrix(value)
    return {"shape": [M.rows, M.cols],
            "exact": [str(s.simplify(v)) for v in M],
            "values": [float(s.N(v)) for v in M]}

def restore(record):
    return s.Matrix(record["shape"][0], record["shape"][1],
                    [s.sympify(v) for v in record["exact"]])

def compute(controls):
    nodes = [rational(v) for v in controls["NODES"]]
    weights = ([s.Integer(1)] * len(nodes) if controls["WEIGHTS"] is None
               else [rational(v) for v in controls["WEIGHTS"]])
    degree = int(controls["DEGREE"])
    coeff = [rational(v) for v in controls["COEFFICIENTS"]]
    if len(weights) != len(nodes):
        raise ValueError("WEIGHTS 的個數要和 NODES 相同。")
    if len(coeff) > degree + 1:
        raise ValueError("COEFFICIENTS 的最高次數超過 DEGREE；請提高 DEGREE。")
    coeff += [s.Integer(0)] * (degree + 1 - len(coeff))
    V = s.Matrix([[node**j for j in range(degree + 1)] for node in nodes])
    W = s.diag(*weights)
    G = V.T * W * V
    a = s.Matrix(coeff)
    sample_values = V * a
    polynomial = sum(c * x**j for j, c in enumerate(coeff))
    poly_square = (a.T * G * a)[0]
    null_vectors = V.nullspace()
    null_basis = (s.Matrix.hstack(*null_vectors) if null_vectors
                  else s.zeros(degree + 1, 0))
    unique_nodes = sorted(set(nodes))
    h = s.Poly(s.prod(x - node for node in unique_nodes), x)
    h_coeff = s.Matrix(list(reversed(h.all_coeffs())))
    h_samples = s.Matrix([h.eval(node) for node in nodes])
    n = len(unique_nodes)
    V_low = s.Matrix([[node**j for j in range(n)] for node in nodes])
    V_high = s.Matrix([[node**j for j in range(n + 1)] for node in nodes])
    frequency = rational(controls["WAVE_FREQUENCY"])
    wave = s.sin(s.pi * frequency * x)
    wave_samples = s.Matrix([s.simplify(wave.subs(x, node)) for node in nodes])
    wave_square = s.simplify((wave_samples.T * W * wave_samples)[0])
    witness_x = s.Rational(1, 2) / frequency if frequency else s.Rational(1, 2)
    witness_y = s.simplify(wave.subs(x, witness_x))
    wave_integral = s.simplify(s.integrate(wave**2, (x, -1, 1)))
    scale = rational(controls["INNER_SCALE"])
    vector = s.Matrix([rational(v) for v in controls["VECTOR"]])
    scaled_metric = scale * s.eye(len(vector))
    scaled_square = (vector.T * scaled_metric * vector)[0]
    positive_weights = all(w > 0 for w in weights)
    positive_definite = (V.rank() == degree + 1 if positive_weights
                         else bool(G.is_positive_definite))
    leading_count = min(degree + 1, 6)
    leading = s.Matrix([G[:j, :j].det() for j in range(1, leading_count + 1)])
    arrays = {}
    values = {
        "nodes": s.Matrix(nodes), "weights": s.Matrix(weights), "V": V, "G": G,
        "coefficients": a, "polynomial_samples": sample_values,
        "polynomial_squared_sum": s.Matrix([poly_square]),
        "V_rank_nullity": s.Matrix([V.rank(), degree + 1 - V.rank()]),
        "G_rank_nullity": s.Matrix([G.rank(), degree + 1 - G.rank()]),
        "leading_principal_minors": leading, "null_basis": null_basis,
        "null_sample_residual": V * null_basis,
        "node_polynomial_coefficients": h_coeff,
        "node_polynomial_samples": h_samples,
        "boundary_ranks": s.Matrix([[n - 1, n, V_low.rank()],
                                    [n, n + 1, V_high.rank()]]),
        "wave_samples": wave_samples,
        "wave_squared_sum": s.Matrix([wave_square]),
        "wave_witness": s.Matrix([witness_x, witness_y]),
        "wave_integral_squared": s.Matrix([wave_integral]),
        "vector": vector, "scaled_metric": scaled_metric,
        "scaled_self_product": s.Matrix([scaled_square]),
    }
    for name, value in values.items():
        arrays[name] = matrix_record(value)
    grid = np.linspace(-1, 1, 801)
    wave_y = np.broadcast_to(s.lambdify(x, wave, "numpy")(grid), grid.shape).astype(float)
    info = {
        "node_count": len(nodes), "distinct_node_count": n, "degree": degree,
        "space_dimension": degree + 1, "positive_weights": bool(positive_weights),
        "sample_form_positive_definite": bool(positive_definite),
        "wave_all_sample_values_zero": all(v == 0 for v in wave_samples),
        "scalar_form_is_inner_product": bool(scale > 0),
        "polynomial": str(s.expand(polynomial)),
        "node_polynomial": str(h.as_expr()),
        "nullspace_polynomials": [str(s.expand(sum(v[j] * x**j for j in range(degree + 1))))
                                  for v in null_vectors],
        "wave_expression": str(wave),
        "leading_minor_count": leading_count,
    }
    curves = {"wave_grid": grid.tolist(), "wave_values": wave_y.tolist()}
    return {"controls": controls, "arrays": arrays, "info": info, "curves": curves}

def sample_figure(packet):
    configure_font()
    nodes = np.array(restore(packet["arrays"]["nodes"]), dtype=float).ravel()
    values = np.array(restore(packet["arrays"]["wave_samples"]), dtype=float).ravel()
    freq = packet["controls"]["WAVE_FREQUENCY"]
    all_zero = packet["info"]["wave_all_sample_values_zero"]
    title = "每個採樣點都讀到 0，曲線仍在點與點之間起伏" if all_zero and rational(freq) != 0 else "採樣值跟著節點與頻率改變"
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    ax.plot(packet["curves"]["wave_grid"], packet["curves"]["wave_values"],
            color="#176b83", lw=1.9, label=rf"$\sin({s.latex(rational(freq))}\pi x)$")
    ax.scatter(nodes, values, s=38, color="#c94b29", zorder=4, label="實際採樣值")
    ax.axhline(0, color="#79838a", lw=.8)
    witness = restore(packet["arrays"]["wave_witness"])
    if -1 <= witness[0] <= 1:
        ax.scatter([float(witness[0])], [float(witness[1])], marker="D", color="#7b43a1",
                   s=46, zorder=5, label=f"x={witness[0]} 時，值為 {witness[1]}")
    ax.set(xlim=(-1.04, 1.04), ylim=(-1.22, 1.4), xlabel="x", ylabel="函數值")
    ax.grid(alpha=.16)
    ax.legend(loc="upper right", fontsize=10, ncol=2)
    fig.suptitle(title, fontsize=16, y=.96)
    q = restore(packet["arrays"]["wave_squared_sum"])[0]
    integral = restore(packet["arrays"]["wave_integral_squared"])[0]
    fig.text(.5, .025, f"採樣平方和 = {q}；整段 [−1,1] 的平方積分 = {integral}",
             ha="center", fontsize=12)
    fig.subplots_adjust(left=.08, right=.98, top=.85, bottom=.17)
    return fig

def gram_figure(packet):
    configure_font()
    G = restore(packet["arrays"]["G"])
    n = G.rows
    digit_width = max(len(str(s.numer(v))) for v in G)
    digit_width = max(digit_width, max(len(str(s.denom(v))) for v in G))
    fontsize = max(8, min(19, 120 / max(6, digit_width)))
    column_inches = max(1.1, .115 * digit_width)
    fig, ax = plt.subplots(figsize=(max(7.7, n * column_inches), max(5.2, n * .72)))
    ax.axis("off")
    labels = ["1"] + ["x" if j == 1 else f"x^{j}" for j in range(1, n)]
    table = ax.table(cellText=[["$"+s.latex(G[i,j])+"$" for j in range(n)] for i in range(n)],
                     rowLabels=labels, colLabels=labels, cellLoc="center",
                     rowLoc="center", bbox=[.08, .13, .87, .70])
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("#cad5da")
        if i == 0 or j == -1:
            cell.set_facecolor("#e5f0f3")
        else:
            cell.set_facecolor("#fafcfd")
    rank = restore(packet["arrays"]["G_rank_nullity"])[0]
    valid = packet["info"]["sample_form_positive_definite"]
    status = "正定，可作為這個多項式空間的內積" if valid else "未滿足正定條件"
    fig.text(.5, .955, "把基底的採樣值排成 V，再算 G = Vᵀ W V",
             ha="center", fontsize=16)
    fig.text(.5, .89, f"{packet['info']['node_count']} 個採樣值・P{packet['info']['degree']} 的 {n} 個係數",
             ha="center", fontsize=12)
    fig.text(.5, .055, f"Gram rank = {rank} / {n}；{status}",
             ha="center", fontsize=12)
    return fig

def write_case(packet, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calculations.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
    paths = []
    for name, figure in [("01-sampling-wave.png", sample_figure(packet)),
                         ("02-sampling-gram.png", gram_figure(packet))]:
        path = out / name
        figure.savefig(path, dpi=150, facecolor="white")
        plt.close(figure)
        paths.append(str(path))
    return paths
