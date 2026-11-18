"""Reproduce the worked examples in the five matrix lessons.
Run: .venv/Scripts/python.exe experiments/math_decompositions.py
Only NumPy is required. Each assertion checks a numerical claim used in the notes.
"""
from pathlib import Path
import json
import numpy as np

OUT = Path("experiments/output/math-decompositions")
OUT.mkdir(parents=True, exist_ok=True)

def values(a):
    return np.asarray(a).round(10).tolist()

# Eigenvectors and a complete eigenbasis.
A = np.array([[2., 1.], [1., 2.]])
P = np.array([[1., 1.], [1., -1.]])
D = np.diag([3., 1.])
assert np.allclose(A @ P, P @ D)
assert np.allclose(P @ D @ np.linalg.inv(P), A)
assert np.allclose(np.linalg.matrix_power(A, 5) @ [1, 0], [122, 121])
J = np.array([[1., 1.], [0., 1.]])
N = np.array([[0., 1.], [0., 0.]])
assert np.linalg.matrix_rank(J - np.eye(2)) == 1
assert np.allclose(N @ N, 0)
reflection_basis = np.array([[2., -1.], [1., 2.]])
reflection = reflection_basis @ np.diag([1., -1.]) @ np.linalg.inv(reflection_basis)
assert np.allclose(reflection, [[.6, .8], [.8, -.6]])

# Study/Instagram example in the official diagonalization slides.
M = np.array([[.85, .03], [.15, .97]])
MP = np.array([[-1., 1.], [1., 5.]])
MD = np.diag([.82, 1.])
assert np.allclose(M @ MP, MP @ MD)
markov = {}
for step in [0, 1, 2, 10, 30, 50]:
    numeric = np.linalg.matrix_power(M, step) @ [1., 0.]
    q = .82 ** step
    formula = np.array([(1 + 5*q)/6, (5 - 5*q)/6])
    assert np.allclose(numeric, formula)
    markov[str(step)] = values(numeric)

# PCA: observations are rows; population covariance uses divisor n.
X = np.array([[2., 1.], [1., 2.], [-1., -2.], [-2., -1.]])
mean = X.mean(axis=0)
Xc = X - mean
C = Xc.T @ Xc / len(X)
eigenvalues, eigenvectors = np.linalg.eigh(C)
order = np.argsort(eigenvalues)[::-1]
eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
# Choose a deterministic sign for display; projectors are sign-invariant.
for j in range(eigenvectors.shape[1]):
    if eigenvectors[np.argmax(np.abs(eigenvectors[:, j])), j] < 0:
        eigenvectors[:, j] *= -1
w = np.array([1., 1.])/np.sqrt(2)
Z = Xc @ w
reconstructed = np.outer(Z, w) + mean
sse = ((X - reconstructed)**2).sum()
assert np.allclose(C, [[2.5, 2], [2, 2.5]])
assert np.allclose(eigenvalues, [4.5, .5])
assert np.isclose(sse, 2)
Xu, Xs, Xvt = np.linalg.svd(Xc, full_matrices=False)
assert np.allclose(Xs**2 / len(X), eigenvalues)
angles = {}
for deg in [0, 45, 90, 135, 180]:
    direction = np.array([np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))])
    scores = Xc @ direction
    approx = np.outer(scores, direction)
    variance = float(np.mean(scores**2))
    error = float(np.sum((Xc - approx)**2))
    assert np.isclose(error, 20 - 4*variance)
    angles[str(deg)] = {"variance": variance, "ratio": variance/5, "sse": error}

# SVD interactive example: singular vectors are a 45 degree basis and e3.
B = np.array([[3.5, 1.5, 0.], [1.5, 3.5, 0.], [0., 0., 1.]])
U, sigma, Vt = np.linalg.svd(B, full_matrices=False)
truncation = {}
for rank in range(4):
    approx = (U[:, :rank] * sigma[:rank]) @ Vt[:rank]
    error = float(np.sum((B-approx)**2))
    assert np.isclose(error, np.sum(sigma[rank:]**2))
    truncation[str(rank)] = {
        "matrix": values(approx),
        "sse": error, "frobenius_error": float(np.sqrt(error)),
        "energy_fraction": float(np.sum(sigma[:rank]**2)/np.sum(sigma**2))}
assert np.allclose(sigma, [5, 2, 1])
assert np.isclose(truncation["1"]["sse"], 5)
flat = np.array([3., 2.9, 2.8])
flat_rank1 = {"sse": float(np.sum(flat[1:]**2)),
              "energy_fraction": float(flat[0]**2/np.sum(flat**2))}
# A rectangular example shows why U and V live in different spaces.
R = np.array([[3., 1.], [1., 3.], [0., 0.]])
Ru, Rs, Rvt = np.linalg.svd(R, full_matrices=False)
assert np.allclose(Rs, [4, 2])
assert np.allclose(np.linalg.eigvalsh(R @ R.T), [0, 4, 16])
assert np.allclose((Ru[:, :1]*Rs[:1]) @ Rvt[:1], [[2,2],[2,2],[0,0]])

# Recommendation example: zero is an observed rating, one entry is unobserved.
true_P = np.array([[2., 0.], [0., 2.], [1., 1.]])
true_Q = np.array([[2., 0.], [0., 2.], [1., 1.], [2., 1.]])
ratings = true_P @ true_Q.T
mask = np.ones(ratings.shape, dtype=bool)
mask[2, 3] = False
rng = np.random.default_rng(7)
learned_P = rng.normal(0, .3, size=(3, 2))
learned_Q = rng.normal(0, .3, size=(4, 2))
history = []
for step in range(18001):
    residual = (learned_P @ learned_Q.T - ratings) * mask
    if step in [0, 100, 1000, 5000, 18000]:
        history.append({"step": step, "observed_mse": float(np.sum(residual**2)/mask.sum())})
    if step == 18000:
        break
    # Simultaneous gradients: both use the values from the same iteration.
    grad_P = residual @ learned_Q / mask.sum()
    grad_Q = residual.T @ learned_P / mask.sum()
    learned_P -= .2 * grad_P
    learned_Q -= .2 * grad_Q
prediction = learned_P @ learned_Q.T
assert history[-1]["observed_mse"] < 1e-8
assert abs(prediction[2, 3]-3) < .001
# Changing latent coordinates leaves every predicted rating unchanged.
S = np.array([[1., 1.], [0., 1.]])
rotated_P = true_P @ S
rotated_Q = true_Q @ np.linalg.inv(S).T
assert np.allclose(rotated_P @ rotated_Q.T, ratings)

results = {
    "description": "Deterministic worked examples, not model benchmarks.",
    "eigen": {"A": values(A), "P": values(P), "D": values(D),
              "P_inverse": values(np.linalg.inv(P)), "A5_e1": values(np.linalg.matrix_power(A,5)@[1,0]),
              "reflection": values(reflection), "defective_J": values(J)},
    "markov": {"transition": values(M), "states": markov, "limit": [1/6, 5/6]},
    "pca": {"X": values(X), "mean": values(mean), "covariance": values(C),
            "eigenvalues": values(eigenvalues), "first_direction": values(w), "scores": values(Z),
            "reconstruction": values(reconstructed), "sse": float(sse),
            "singular_values": values(Xs), "angles": angles},
    "svd": {"A": values(B), "singular_values": values(sigma), "truncation": truncation,
            "flat_rank1": flat_rank1, "rectangular_singular_values": values(Rs),
            "rectangular_left_gram": values(R @ R.T), "rectangular_right_gram": values(R.T @ R)},
    "matrix_factorization": {"true_user_factors": values(true_P), "true_item_factors": values(true_Q),
        "ratings": values(ratings), "observed_mask": mask.tolist(), "history": history,
        "prediction": values(prediction), "hidden_prediction": float(prediction[2,3]),
        "learned_user_factors": values(learned_P), "learned_item_factors": values(learned_Q),
        "coordinate_change": values(S), "changed_user_factors": values(rotated_P),
        "changed_item_factors": values(rotated_Q)}
}
path = OUT/"results.json"
path.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(json.dumps({"output": str(path), "pca_sse": float(sse),
                  "svd_rank1_sse": truncation["1"]["sse"],
                  "mf_observed_mse": history[-1]["observed_mse"],
                  "mf_hidden_prediction": float(prediction[2,3])}, ensure_ascii=False))
