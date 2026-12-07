import sympy as s

for c in [0, 2, 3, 4]:
    A = s.Matrix([[1, 0, -1], [-2, c, -2], [2, 0, 4]])
    P = s.Matrix([[0, 1, 3-c], [1, 0, 2], [0, -1, 2*c-6]])
    D = s.diag(c, 2, 3)
    roots = sorted(A.eigenvals())
    dimensions = [len((A-r*s.eye(3)).nullspace()) for r in roots]
    assert A*P == P*D
    print("c =", c, "roots =", roots, "dimensions =", dimensions,
          "det(P) =", P.det())
    if P.det() != 0:
        assert P*D*P.inv() == A
        print("P inverse =", P.inv())
    else:
        print("E_3 basis =", (A-3*s.eye(3)).nullspace())
