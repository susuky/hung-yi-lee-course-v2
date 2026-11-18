"""Exact Gram-Schmidt and eigenbasis experiments for the 2022 orthogonal review."""
import argparse
import json
from pathlib import Path
import numpy as np
import sympy as sp

def _matrix(values):
    return sp.Matrix(values).applyfunc(sp.sympify)

def _simplify(value):
    return value.applyfunc(sp.simplify) if isinstance(value, sp.MatrixBase) else sp.simplify(value)

def _zero(matrix):
    return all(sp.simplify(value) == 0 for value in matrix)

def _array(matrix):
    matrix = sp.Matrix(matrix)
    numeric = np.array(matrix.evalf(), dtype=float)
    return dict(shape=[matrix.rows, matrix.cols],
                exact=[[str(sp.simplify(matrix[i, j])) for j in range(matrix.cols)]
                       for i in range(matrix.rows)],
                values=numeric.tolist())

def analyze_basis(name, B_rows, eigenvalues, order=None, A_rows=None, parameters=None):
    """Orthogonalize a complete real eigenbasis, retaining all intermediate matrices."""
    B = _matrix(B_rows)
    values = [sp.sympify(v) for v in eigenvalues]
    n = B.rows
    assert B.cols == n and len(values) == n and B.det() != 0
    assert all(v.is_real for v in B) and all(v.is_real for v in values)
    order = list(range(n)) if order is None else list(order)
    assert sorted(order) == list(range(n))
    D = sp.diag(*values)
    A = _simplify(B * D * B.inv()) if A_rows is None else _matrix(A_rows)
    assert A.shape == (n, n) and _zero(A * B - B * D)
    ordered_B = B[:, order]
    ordered_values = [values[j] for j in order]
    ordered_D = sp.diag(*ordered_values)
    raw_vectors = []
    coefficients = sp.zeros(n)
    norms = []
    for k in range(n):
        u = ordered_B[:, k]
        v = u.copy()
        for j, previous in enumerate(raw_vectors):
            alpha = sp.simplify((previous.T * u)[0] / (previous.T * previous)[0])
            coefficients[k, j] = alpha
            v -= alpha * previous
        v = _simplify(v)
        norm_squared = sp.simplify((v.T * v)[0])
        assert norm_squared > 0
        raw_vectors.append(v)
        norms.append(norm_squared)
    V = sp.Matrix.hstack(*raw_vectors)
    Q = sp.Matrix.hstack(*[_simplify(v / sp.sqrt(norm)) for v, norm in zip(raw_vectors, norms)])
    R = _simplify(Q.T * ordered_B)
    T = _simplify(Q.T * A * Q)
    residual = _simplify(A * Q - Q * ordered_D)
    raw_residual = _simplify(A * V - V * ordered_D)
    rayleigh = sp.Matrix([sp.simplify((Q[:, j].T * A * Q[:, j])[0]) for j in range(n)])
    residual_sq = sp.Matrix([sp.simplify((residual[:, j].T * residual[:, j])[0])
                            for j in range(n)])
    lower_T = sp.Matrix(n, n, lambda i, j: T[i, j] if i > j else 0)
    lower_R = sp.Matrix(n, n, lambda i, j: R[i, j] if i > j else 0)
    off_diagonal = T - sp.diag(*[T[j, j] for j in range(n)])
    matrices = dict(
        A=A, B=B, D=D, ordered_B=ordered_B, ordered_D=ordered_D,
        B_gram=B.T * B, V=V, V_gram=V.T * V, Q=Q, Q_gram=Q.T * Q,
        R=R, T=T, projection_coefficients=coefficients,
        raw_norm_squared=sp.Matrix(norms), eigenbasis_residual=A * B - B * D,
        QR_residual=Q * R - ordered_B, AQ=A * Q, eigenvector_residual=residual,
        raw_eigenvector_residual=raw_residual, residual_norm_squared=residual_sq,
        rayleigh=rayleigh, diagonal_values=sp.Matrix([T[j, j] for j in range(n)]),
        triangular_similarity=R * ordered_D * R.inv(),
        triangular_similarity_residual=T - R * ordered_D * R.inv(),
        T_lower=lower_T, R_lower=lower_R, T_offdiagonal=off_diagonal,
        symmetry_residual=A - A.T)
    matrices = {key: _simplify(value) for key, value in matrices.items()}
    checks = dict(
        input_eigenbasis=_zero(matrices['eigenbasis_residual']),
        orthonormal_Q=Q.T * Q == sp.eye(n),
        qr_reconstruction=_zero(matrices['QR_residual']),
        triangular_similarity=_zero(matrices['triangular_similarity_residual']),
        upper_R=_zero(lower_R), upper_T=_zero(lower_T),
        diagonal_matches_input=all(sp.simplify(T[j, j] - ordered_values[j]) == 0 for j in range(n)),
        rayleigh_matches_diagonal=all(sp.simplify(rayleigh[j] - T[j, j]) == 0 for j in range(n)),
        all_eigenvectors_preserved=_zero(residual),
        A_symmetric=_zero(A - A.T),
        transformed_matrix_diagonal=_zero(off_diagonal))
    for key in ['input_eigenbasis', 'orthonormal_Q', 'qr_reconstruction', 'triangular_similarity',
                'upper_R', 'upper_T', 'diagonal_matches_input', 'rayleigh_matches_diagonal']:
        assert checks[key], (name, key)
    return dict(name=name, group='eigenbasis', parameters=parameters or {},
                order=order, eigenvalues=[str(v) for v in values],
                ordered_eigenvalues=[str(v) for v in ordered_values],
                checks=checks, arrays={key: _array(value) for key, value in matrices.items()})

def pair_case(name='pair', lambda1=1, lambda2=2, shear=1, order=(0, 1), scale1=1, scale2=1):
    l1, l2, s, s1, s2 = map(sp.sympify, [lambda1, lambda2, shear, scale1, scale2])
    assert s1 != 0 and s2 != 0
    B = sp.Matrix([[s1, s2 * s], [0, s2]])
    A = sp.Matrix([[l1, s * (l2 - l1)], [0, l2]])
    parameters = dict(lambda1=str(l1), lambda2=str(l2), shear=str(s),
                      order=list(order), scale1=str(s1), scale2=str(s2))
    return analyze_basis(name, B, [l1, l2], order, A, parameters)

def same_space_case(name='same_space', plane_value=3, normal_value=1,
                    shear=1, height=1, first_scale=1, normal_scale=1):
    a, b, s, h, f, g = map(sp.sympify,
                           [plane_value, normal_value, shear, height, first_scale, normal_scale])
    assert h != 0 and f != 0 and g != 0
    normal = sp.Matrix([1, -1, 0])
    A = _simplify(a * sp.eye(3) + (b - a) * normal * normal.T / 2)
    B = sp.Matrix([[f, s, g], [f, s, -g], [0, h, 0]])
    parameters = dict(plane_value=str(a), normal_value=str(b), shear=str(s), height=str(h),
                      first_scale=str(f), normal_scale=str(g))
    packet = analyze_basis(name, B, [a, a, b], [0, 1, 2], A, parameters)
    assert packet['checks']['all_eigenvectors_preserved'] and packet['checks']['A_symmetric']
    return packet

def general_case(name='general', B_rows=None, eigenvalues=None, order=None):
    B_rows = [[1, 1, 1], [0, 1, 1], [0, 0, 1]] if B_rows is None else B_rows
    eigenvalues = [1, 2, 3] if eigenvalues is None else eigenvalues
    order = [0, 1, 2] if order is None else order
    parameters = dict(B_rows=[[str(v) for v in row] for row in B_rows],
                      eigenvalues=[str(v) for v in eigenvalues], order=list(order))
    return analyze_basis(name, B_rows, eigenvalues, order, parameters=parameters)

def sweep_case(name='sweep', gap=1, shears=(-2, -1, 0, 1, 2), lambda1=1):
    gap, lambda1 = map(sp.sympify, [gap, lambda1])
    shears = [sp.sympify(s) for s in shears]
    A_rows, residual_rows, squares = [], [], []
    for shear in shears:
        A = sp.Matrix([[lambda1, shear * gap], [0, lambda1 + gap]])
        residual = A * sp.Matrix([0, 1]) - (lambda1 + gap) * sp.Matrix([0, 1])
        A_rows.append(list(A))
        residual_rows.append(list(residual))
        squares.append(sp.simplify((residual.T * residual)[0]))
        assert squares[-1] == (shear * gap) ** 2
    matrices = dict(shears=sp.Matrix(shears), eigenvalues=sp.Matrix([lambda1, lambda1 + gap]),
                    matrix_entries=sp.Matrix(A_rows), residual_vectors=sp.Matrix(residual_rows),
                    residual_norm_squared=sp.Matrix(squares))
    return dict(name=name, group='residual_sweep',
                parameters=dict(gap=str(gap), shears=[str(s) for s in shears], lambda1=str(lambda1)),
                checks=dict(exact_residual_identity=True),
                arrays={key: _array(value) for key, value in matrices.items()})

def exact_matrix(packet, key):
    return sp.Matrix(packet['arrays'][key]['exact']).applyfunc(sp.sympify)

def numeric_matrix(packet, key):
    return np.asarray(packet['arrays'][key]['values'], dtype=float)

def main_suite():
    return [
        pair_case('source_pair'),
        pair_case('reverse_pair', order=[1, 0]),
        pair_case('orthogonal_distinct', shear=0),
        pair_case('repeated_pair', lambda1=2, lambda2=2),
        pair_case('scaled_pair', scale1=-2, scale2=3),
        same_space_case('symmetric_repeated'),
        general_case('triangular_three'),
        general_case('mixed_three', [[1, 1, 1], [1, 0, 1], [0, 1, 2]],
                     [-2, 0, 4], [2, 0, 1]),
        sweep_case('source_sweep')]

def save_suite(packets, output_dir, label):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for packet in packets:
        for key, record in packet['arrays'].items():
            arrays[packet['name'] + '__' + key] = np.asarray(record['values'], dtype=float)
    counts = dict(cases=len(packets), arrays=len(arrays),
                  values=sum(array.size for array in arrays.values()))
    data = dict(status='passed', label=label, counts=counts, packets=packets)
    (output_dir / 'calculations.json').write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + '\n', 'utf-8')
    np.savez(output_dir / 'arrays.npz', **arrays)
    return data

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='experiments/output/orthogonal-eigen-review2022/main')
    args = parser.parse_args()
    result = save_suite(main_suite(), args.output, 'author_main')
    print(json.dumps(dict(status=result['status'], **result['counts']), ensure_ascii=False))
