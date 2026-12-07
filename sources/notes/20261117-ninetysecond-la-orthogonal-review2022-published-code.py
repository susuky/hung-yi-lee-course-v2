import sympy as sp
B = sp.Matrix([[1, 1], [0, 1]])
D = sp.diag(1, 2)
A = B * D * B.inv()
columns = []
for j in range(B.cols):
    w = B[:, j]
    for q in columns:
        w = w - (q.dot(w)) * q
    columns.append(sp.simplify(w / sp.sqrt(w.dot(w))))
Q = sp.Matrix.hstack(*columns)
R = sp.simplify(Q.T * B)
T = sp.simplify(Q.T * A * Q)
print("Q =", Q)
print("R =", R)
print("T =", T)
print("A Q - Q D =", sp.simplify(A * Q - Q * D))
