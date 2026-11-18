import sympy as sp

C = sp.Matrix([[1, 1, 2], [2, 1, 1], [1, 0, -1]])
K12 = sp.Matrix([[0, 1, 0], [-1, 0, 0], [0, 0, 0]])
K13 = sp.Matrix([[0, 0, 1], [0, 0, 0], [-1, 0, 0]])
K23 = sp.Matrix([[0, 0, 0], [0, 0, 1], [0, -1, 0]])

def coordinates(X):
    return sp.Matrix([X[0, 1], X[0, 2], X[1, 2]])

columns = [coordinates(C * K * C.T) for K in [K12, K13, K23]]
M = sp.Matrix.hstack(*columns)
print("M =", M)
print("rank =", M.rank())
print("kernel =", M.nullspace())
