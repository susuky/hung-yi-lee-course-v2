"""Numerical examples for symmetric matrices, quadratic forms and curvature."""
from pathlib import Path
import json
import math
import numpy as np

OUT = Path("experiments/output/math-symmetric")
FIG = Path("assets/diagrams")
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

A = np.array([[2., -2.], [-2., 5.]])
Q = np.array([[-1., 2.], [2., 1.]]) / np.sqrt(5)
lam = np.array([6., 1.])
D = np.diag(lam)
np.testing.assert_allclose(Q.T @ Q, np.eye(2), atol=1e-14)
np.testing.assert_allclose(Q.T @ A @ Q, D, atol=1e-14)
np.testing.assert_allclose(Q @ D @ Q.T, A, atol=1e-14)
projectors = [np.outer(Q[:, i], Q[:, i]) for i in range(2)]
np.testing.assert_allclose(sum(projectors), np.eye(2), atol=1e-14)
np.testing.assert_allclose(projectors[0] @ projectors[1], np.zeros((2, 2)), atol=1e-14)
x = np.array([1., 2.])
z = Q.T @ x
q_original = float(x @ A @ x)
q_spectral = float(sum(lam * z * z))
assert abs(q_original - 14.) < 1e-12
assert abs(q_original - q_spectral) < 1e-12

# The repeated eigenvalue 2 occupies a two-dimensional eigenspace.
R = np.full((3, 3), 2.) + 2. * np.eye(3)
v1 = np.array([-1., 1., 0.])
v2 = np.array([1., 0., -1.])
u2 = v2 - (v2 @ v1) / (v1 @ v1) * v1
P = np.column_stack((v1 / np.linalg.norm(v1),
                     u2 / np.linalg.norm(u2),
                     np.ones(3) / np.sqrt(3)))
np.testing.assert_allclose(P.T @ P, np.eye(3), atol=1e-14)
np.testing.assert_allclose(P.T @ R @ P, np.diag([2., 2., 8.]), atol=1e-14)
np.testing.assert_allclose(R, 2. * np.eye(3) + 6. * np.outer(P[:, 2], P[:, 2]), atol=1e-14)

# The second lecture example has one rising and one falling direction.
B = np.array([[3., -4.], [-4., -3.]])
U = np.array([[-2., 1.], [1., 2.]]) / np.sqrt(5)
np.testing.assert_allclose(U.T @ B @ U, np.diag([5., -5.]), atol=1e-14)
np.testing.assert_allclose(sum(s * np.outer(u, u) for s, u in zip([5., -5.], U.T)), B, atol=1e-14)

# The symmetric part is the matrix that determines a real quadratic form.
N = np.array([[1., 10.], [0., 1.]])
S = (N + N.T) / 2
K = (N - N.T) / 2
probe = np.array([1., -1.])
assert abs(probe @ N @ probe + 8.) < 1e-12
assert abs(probe @ S @ probe + 8.) < 1e-12
assert abs(probe @ K @ probe) < 1e-12
np.testing.assert_allclose(np.linalg.eigvalsh(S), [-4., 6.], atol=1e-14)

# Positive definiteness by completing the square and by Cholesky.
C = np.linalg.cholesky(A)
np.testing.assert_allclose(C @ C.T, A, atol=1e-14)
np.testing.assert_allclose(C, [[np.sqrt(2), 0], [-np.sqrt(2), np.sqrt(3)]], atol=1e-14)
assert abs(np.linalg.norm(C.T @ x)**2 - q_original) < 1e-12
assert abs(2 * (x[0] - x[1])**2 + 3 * x[1]**2 - q_original) < 1e-12

# A quadratic objective, its minimizer, and gradient-descent stability.
b = np.array([0., 3.])
minimum = np.linalg.solve(A, b)
np.testing.assert_allclose(minimum, [1., 1.], atol=1e-14)
f = lambda v: float(.5 * v @ A @ v - b @ v)
assert abs(f(minimum) + 1.5) < 1e-12
steps = {}
for eta in [.1, 2/7, .4]:
    point = np.zeros(2)
    history = []
    for step in range(13):
        error_coordinates = Q.T @ (point - minimum)
        history.append({"step": step, "point": point.tolist(), "loss": f(point),
                        "error_norm": float(np.linalg.norm(point - minimum)),
                        "eigen_error_coordinates": error_coordinates.tolist()})
        point = point - eta * (A @ point - b)
    factors = 1 - eta * lam
    np.testing.assert_allclose(history[-1]["eigen_error_coordinates"],
                               factors**12 * (Q.T @ -minimum), rtol=1e-10, atol=1e-12)
    steps[str(eta)] = {"factors": factors.tolist(), "history": history}
assert steps["0.1"]["history"][-1]["loss"] < steps["0.1"]["history"][0]["loss"]
assert steps["0.4"]["history"][-1]["error_norm"] > steps["0.4"]["history"][0]["error_norm"]

# Bilinear residual: exact full Hessian vs a Gauss-Newton matrix.
# L(a,b)=1/2*(a*b-1)^2.
def bilinear(a, b):
    residual = a*b - 1
    jac = np.array([b, a])
    grad = residual * jac
    gn = np.outer(jac, jac)
    exact = gn + residual * np.array([[0., 1.], [1., 0.]])
    return {"point": [a, b], "loss": .5 * residual**2, "gradient": grad.tolist(),
            "gauss_newton": gn.tolist(), "exact_hessian": exact.tolist(),
            "gn_eigenvalues": np.linalg.eigvalsh(gn).tolist(),
            "exact_eigenvalues": np.linalg.eigvalsh(exact).tolist()}

bilinear_results = [bilinear(0., 0.), bilinear(1., 1.), bilinear(1., 2.)]
np.testing.assert_allclose(bilinear_results[0]["exact_eigenvalues"], [-1., 1.], atol=1e-14)
np.testing.assert_allclose(bilinear_results[0]["gn_eigenvalues"], [0., 0.], atol=1e-14)
np.testing.assert_allclose(bilinear_results[1]["exact_eigenvalues"], [0., 2.], atol=1e-14)
# Meaningful finite difference of the scalar loss at a point with a nonzero residual.
def loss_pair(v):
    return .5 * (v[0] * v[1] - 1)**2
point = np.array([1., 2.])
h = 1e-4
basis = np.eye(2)
finite_hessian = np.empty((2, 2))
for i in range(2):
    for j in range(2):
        ei, ej = h*basis[i], h*basis[j]
        finite_hessian[i, j] = (loss_pair(point+ei+ej) - loss_pair(point+ei-ej)
                               - loss_pair(point-ei+ej) + loss_pair(point-ei-ej)) / (4*h*h)
np.testing.assert_allclose(finite_hessian, bilinear_results[2]["exact_hessian"], atol=1e-6)

# Six outer products in 128 dimensions: rank <= 6.
# Orthogonal rows make the exact number of positive directions transparent.
J = np.zeros((6, 128))
J[np.arange(6), np.arange(6)] = np.arange(1., 7.)
G = J.T @ J
eigen = np.linalg.eigvalsh(G)
tol = 100 * np.finfo(float).eps * np.max(np.abs(eigen))
positive_count = int(np.count_nonzero(eigen > tol))
assert positive_count == 6
assert abs(positive_count / 128 - .046875) < 1e-14

def classify_symmetric(M):
    vals = np.linalg.eigvalsh(M)
    scale = float(np.max(np.abs(vals)))
    tolerance = 100 * np.finfo(float).eps * scale
    return {"eigenvalues": vals.tolist(), "tolerance": tolerance,
            "positive": int(np.count_nonzero(vals > tolerance)),
            "negative": int(np.count_nonzero(vals < -tolerance)),
            "near_zero": int(np.count_nonzero(np.abs(vals) <= tolerance))}

cases = {"positive_definite": A, "positive_semidefinite": np.diag([1., 0.]),
         "negative_definite": -A, "negative_semidefinite": np.diag([-1., 0.]),
         "indefinite": B, "zero": np.zeros((2, 2))}
result = {
    "A": A.tolist(), "Q": Q.tolist(), "eigenvalues": lam.tolist(),
    "projectors": [p.tolist() for p in projectors],
    "hand_calculation": {"x": x.tolist(), "z": z.tolist(),
                         "quadratic_original": q_original, "quadratic_spectral": q_spectral},
    "repeated_eigenvalue": {"matrix": R.tolist(), "v1": v1.tolist(), "v2": v2.tolist(),
                            "orthogonalized_v2": u2.tolist(), "Q": P.tolist(),
                            "diagonal": (P.T @ R @ P).tolist()},
    "indefinite_source_example": {"matrix": B.tolist(), "Q": U.tolist(), "eigenvalues": [5., -5.]},
    "nonsymmetric_example": {"matrix": N.tolist(), "matrix_eigenvalues": np.real_if_close(np.linalg.eigvals(N)).tolist(),
                              "symmetric_part": S.tolist(), "symmetric_eigenvalues": np.linalg.eigvalsh(S).tolist(),
                              "probe": probe.tolist(), "quadratic_value": float(probe @ N @ probe)},
    "cholesky": C.tolist(), "minimum": minimum.tolist(), "minimum_loss": f(minimum),
    "gradient_descent": steps, "bilinear": bilinear_results,
    "finite_difference_hessian": finite_hessian.tolist(),
    "rank_six_outer_sum": {"rank": positive_count, "dimension": 128, "ratio": positive_count/128,
                            "largest_eigenvalue": float(eigen[-1]), "tolerance": float(tol)},
    "curvature_cases": {key: classify_symmetric(M) for key, M in cases.items()},
    "passed": True,
}
(OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"numeric_checks": "passed", "output": str(OUT / "results.json"),
                  "quadratic_value": q_original, "minimum": minimum.tolist(),
                  "rank_six_ratio": positive_count/128}), flush=True)

# Standalone SVG figures are exact illustrations added to the lecture's video frames.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("Matplotlib unavailable; numeric results saved. Figures not generated.", flush=True)
else:
    plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "axes.titlesize": 14,
                         "svg.fonttype": "none", "figure.facecolor": "#fcfaf6",
                         "axes.facecolor": "#fcfaf6"})
    theta = np.linspace(0, 2*np.pi, 700)
    coordinates = np.stack((np.cos(theta)/np.sqrt(6), np.sin(theta)))
    ellipse = Q @ coordinates
    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    ax.fill(ellipse[0], ellipse[1], color="#dce8ed", alpha=.7)
    ax.plot(ellipse[0], ellipse[1], color="#215976", lw=2.8)
    colors = ["#98507a", "#247063"]
    for i, color in enumerate(colors):
        direction = Q[:, i]
        ax.plot([-1.15*direction[0], 1.15*direction[0]],
                [-1.15*direction[1], 1.15*direction[1]], color=color, lw=1.4, ls="--")
        endpoint = direction / np.sqrt(lam[i])
        ax.annotate("", xy=endpoint, xytext=(0, 0),
                    arrowprops={"arrowstyle": "->", "lw": 2.5, "color": color})
    ax.text(-.7, .83, r"$q_1=(-1,2)/\sqrt{5}$", color=colors[0], fontsize=12)
    ax.text(.34, -.89, r"$q_2=(2,1)/\sqrt{5}$", color=colors[1], fontsize=12)
    ax.text(-1.12, -1.18, r"semi-axes: $1/\sqrt{6}$ and $1$", fontsize=12)
    ax.axhline(0, color="#aaa89e", lw=.8)
    ax.axvline(0, color="#aaa89e", lw=.8)
    ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), xlabel=r"$x_1$", ylabel=r"$x_2$",
           title=r"$2x_1^2-4x_1x_2+5x_2^2=1$")
    ax.set_aspect("equal")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(FIG / "symmetric-quadratic-ellipse.svg", bbox_inches="tight")
    plt.close(fig)

    gx, gy = np.meshgrid(np.linspace(-2, 2, 400), np.linspace(-2, 2, 400))
    fig, axes = plt.subplots(3, 1, figsize=(5.8, 13.5))
    maps = [("Positive definite", gx*gx+gy*gy, [0.5, 1, 2, 3], r"$z_1^2+z_2^2$"),
            ("Positive semidefinite", gx*gx, [0.25, 1, 2.25], r"$z_1^2$"),
            ("Indefinite", gx*gx-gy*gy, [-2, -1, 0, 1, 2], r"$z_1^2-z_2^2$")]
    for ax, (title, energy, levels, formula) in zip(axes, maps):
        contours = ax.contour(gx, gy, energy, levels=levels, cmap="coolwarm", linewidths=2)
        ax.clabel(contours, inline=True, fontsize=11)
        ax.set(title=title + ": " + formula, xlabel=r"$z_1$", ylabel=r"$z_2$")
        ax.set_aspect("equal")
        ax.grid(alpha=.2)
        ax.axhline(0, color="#aaa89e", lw=.7)
        ax.axvline(0, color="#aaa89e", lw=.7)
    fig.tight_layout(h_pad=2)
    fig.savefig(FIG / "symmetric-quadratic-signs.svg", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"figures": ["assets/diagrams/symmetric-quadratic-ellipse.svg",
                                 "assets/diagrams/symmetric-quadratic-signs.svg"]}), flush=True)
