"""Exact calculations for the 2022 linear algebra exam walkthrough."""
from pathlib import Path
import json
import sympy as sp
import numpy as np

DEFAULT = {
    "projection_basis": [[1,0],[1,1],[0,1],[1,-1]],
    "eigenvalue": 2, "coupling": 1,
    "trace_size": 3, "trace_coefficients": [1,2,3,4,5],
    "operator_rows": 2, "operator_cols": 2,
    "nearest_matrix": [[1,2],[4,8]],
    "reversal_coefficients": [2,-1,3,0,1],
    "symmetric_B": [[1,1],[1,-1]],
    "polynomial_matrix": [[3,0,1],[1,1,0],[-1,-1,3]],
    "polynomial_basis": [[1,1,2],[1,2,1],[1,3,1]],
    "polynomial_input": [2,-1,3],
    "skew_C": [[1,1,2],[2,1,1],[1,0,-1]],
    "evaluation_points": [0,1,2],
    "evaluation_weights": [1,3,1],
    "evaluation_coefficients": [2,1,-2],
}
CHANGED = {
    "projection_basis": [[1],[2],[-1]],
    "eigenvalue": -1, "coupling": 0,
    "trace_size": 2, "trace_coefficients": [3,-2],
    "operator_rows": 3, "operator_cols": 1,
    "nearest_matrix": [[2,1,0],[-3,4,2],[1,-1,5]],
    "reversal_coefficients": [1,2,-1,4],
    "symmetric_B": [[2,-1],[-1,3]],
    "polynomial_matrix": [[1,2,0],[0,-1,1],[2,0,3]],
    "polynomial_basis": [[1,0,1],[0,1,1],[0,0,1]],
    "polynomial_input": [1,2,-2],
    "skew_C": [[1,1,0],[0,1,1],[1,0,1]],
    "evaluation_points": [-1,0,2],
    "evaluation_weights": [2,1,-1],
    "evaluation_coefficients": [1,-2,1],
}

def mat(x):
    return sp.Matrix(x).applyfunc(sp.sympify)

def cols(vectors, rows):
    return sp.Matrix.hstack(*vectors) if vectors else sp.zeros(rows, 0)

def flat(M):
    return sp.Matrix(list(M))

def unit(rows, cols_, i, j):
    E = sp.zeros(rows, cols_)
    E[i,j] = 1
    return E

def packet(name, arrays, **info):
    return {"name": name, "arrays": arrays, "info": info}

def projection_case(cfg):
    C = mat(cfg["projection_basis"])
    n, k = C.shape
    P = C*(C.T*C).inv()*C.T if k else sp.zeros(n)
    N = cols(C.T.nullspace(), n)
    S = C.row_join(N)
    D = sp.simplify(S.inv()*P*S)
    t = sp.Symbol("t")
    return packet("projection", {
        "C": C, "gram": C.T*C, "P": P, "complement": sp.eye(n)-P,
        "normal_basis": N, "adapted_basis": S, "adapted_matrix": D,
        "idempotence_residual": P*P-P, "symmetry_residual": P.T-P,
        "complement_product": P*(sp.eye(n)-P),
    }, n=n, k=k, eigenvalue_1_multiplicity=k,
       eigenvalue_0_multiplicity=n-k, characteristic=sp.factor(P.charpoly(t).as_expr()))

def repeated_case(cfg):
    lam, c = map(sp.sympify, (cfg["eigenvalue"], cfg["coupling"]))
    A = lam*sp.eye(4)
    J = A.copy()
    J[0,1] = c
    NA, NJ = cols((A-lam*sp.eye(4)).nullspace(), 4), cols((J-lam*sp.eye(4)).nullspace(),4)
    t = sp.Symbol("t")
    return packet("repeated", {"scalar_matrix": A, "linked_matrix": J,
        "scalar_eigenbasis": NA, "linked_eigenbasis": NJ,
        "linked_shift": J-lam*sp.eye(4)},
        eigenvalue=lam, coupling=c, scalar_dimension=NA.cols, linked_dimension=NJ.cols,
        scalar_characteristic=sp.factor(A.charpoly(t).as_expr()),
        linked_characteristic=sp.factor(J.charpoly(t).as_expr()),
        linked_diagonalizable=(NJ.cols==4))

def trace_zero_case(cfg):
    n = int(cfg["trace_size"])
    basis = [unit(n,n,i,i)-unit(n,n,n-1,n-1) for i in range(n-1)]
    basis += [unit(n,n,i,j)+unit(n,n,j,i) for i in range(n) for j in range(i+1,n)]
    coefficients = mat(cfg["trace_coefficients"])
    if len(coefficients) != len(basis):
        raise ValueError("trace_coefficients 的個數應為 n(n+1)/2−1。")
    X = sp.zeros(n)
    for c, E in zip(coefficients, basis):
        X += c*E
    V = cols([flat(E) for E in basis], n*n)
    arrays = {"basis_columns":V, "coefficients":coefficients, "example":X,
        "symmetry_residual":X.T-X}
    arrays.update({"basis_"+str(i+1):E for i,E in enumerate(basis)})
    return packet("trace_zero", arrays, n=n, symmetric_dimension=n*(n+1)//2,
                  trace_zero_dimension=len(basis), basis_rank=V.rank(), trace=sp.trace(X))

def operator_dimension_case(cfg):
    m, n = int(cfg["operator_rows"]), int(cfg["operator_cols"])
    d = m*n
    M = sp.Matrix(d,d,lambda i,j:(i+1)+d*j)
    basis = [unit(m,n,i,j) for i in range(m) for j in range(n)]
    outputs = [sp.Matrix(m,n,list(M[:,j])) for j in range(d)]
    arrays = {"representation":M}
    arrays.update({"input_"+str(j+1):E for j,E in enumerate(basis)})
    arrays.update({"output_"+str(j+1):E for j,E in enumerate(outputs)})
    return packet("operator_dimension", arrays, rows=m, cols=n,
                  vector_space_dimension=d, operator_space_dimension=d*d)

def nearest_case(cfg):
    C = mat(cfg["nearest_matrix"])
    S, K = (C+C.T)/2, (C-C.T)/2
    n = C.rows
    H = unit(n,n,0,1)+unit(n,n,1,0) if n>1 else sp.eye(1)
    return packet("nearest", {"C":C,"S":S,"K":K,"symmetric_direction":H},
        n=n, distance_squared=(K.T*K).trace(), inner_product=(S.T*K).trace(),
        symmetric_direction_norm_squared=(H.T*H).trace())

def reversal_case(cfg):
    a = mat(cfg["reversal_coefficients"])
    d = a.rows
    J = sp.zeros(d)
    for i in range(d): J[i,d-1-i] = 1
    plus, minus = [], []
    for i in range(d//2):
        e, f = sp.eye(d)[:,i], sp.eye(d)[:,d-1-i]
        plus.append((e+f)/sp.sqrt(2))
        minus.append((e-f)/sp.sqrt(2))
    if d%2: plus.append(sp.eye(d)[:,d//2])
    Q = cols(plus+minus,d)
    S = sp.Matrix(d,d,lambda i,j: 1 if i<=j else 0)
    M, G = S.inv()*J*S, S.T*S
    return packet("reversal", {"input":a,"output":J*a,"J":J,
        "orthonormal_basis":Q,"orthonormal_representation":sp.simplify(Q.T*J*Q),
        "triangular_basis":S,"triangular_representation":M,"gram":G,
        "euclidean_gram":M.T*M,"metric_residual":M.T*G*M-G,
        "involution_residual":M*M-sp.eye(d)},
        degree=d-1, plus_dimension=len(plus), minus_dimension=len(minus),
        input_norm_squared=(a.T*a)[0], output_norm_squared=(a.T*J.T*J*a)[0])

def symmetric_operator_case(cfg):
    B = mat(cfg["symmetric_B"])
    E = [unit(2,2,0,0),unit(2,2,0,1)+unit(2,2,1,0),unit(2,2,1,1)]
    output = [X*B+B*X for X in E]
    M = cols([sp.Matrix([Y[0,0],Y[0,1],Y[1,1]]) for Y in output],3)
    R, N = cols(M.columnspace(),3), cols(M.nullspace(),3)
    G = sp.diag(1,2,1)
    U = sp.diag(1,1/sp.sqrt(2),1)
    arrays = {"B":B,"representation":M,"range_basis":R,"kernel_basis":N,"gram":G,
              "self_adjoint_residual":M.T*G-G*M,
              "orthonormal_representation":sp.simplify(U.inv()*M*U)}
    arrays.update({"output_"+str(i+1):Y for i,Y in enumerate(output)})
    arrays.update({"kernel_matrix_"+str(i+1):sp.Matrix([[N[0,i],N[1,i]],[N[1,i],N[2,i]]])
                  for i in range(N.cols)})
    return packet("symmetric_operator",arrays,rank=M.rank(),nullity=N.cols,determinant=M.det())

def polynomial_change_case(cfg):
    A, S, v = mat(cfg["polynomial_matrix"]), mat(cfg["polynomial_basis"]), mat(cfg["polynomial_input"])
    Sinv, B = S.inv(), S.inv()*A*S
    vB, y = Sinv*v, A*v
    yB = B*vB
    return packet("polynomial_change", {"standard_matrix":A,"basis":S,"basis_inverse":Sinv,
        "images_of_basis":A*S,"representation":B,"input_standard":v,"input_basis":vB,
        "output_standard":y,"output_basis":yB,"route_residual":S*yB-y},
        basis_determinant=S.det(),standard_determinant=A.det(),representation_determinant=B.det(),
        standard_trace=sp.trace(A),representation_trace=sp.trace(B))

def skew_operator_case(cfg):
    C = mat(cfg["skew_C"])
    pairs = [(0,1),(0,2),(1,2)]
    E = [unit(3,3,i,j)-unit(3,3,j,i) for i,j in pairs]
    output = [C*X*C.T for X in E]
    M = cols([sp.Matrix([Y[i,j] for i,j in pairs]) for Y in output],3)
    R, N = cols(M.columnspace(),3),cols(M.nullspace(),3)
    arrays = {"C":C,"representation":M,"range_basis":R,"kernel_basis":N}
    arrays.update({"output_"+str(i+1):Y for i,Y in enumerate(output)})
    for j in range(N.cols):
        K = sum((N[i,j]*E[i] for i in range(3)),sp.zeros(3))
        arrays["kernel_matrix_"+str(j+1)] = K
        arrays["kernel_output_"+str(j+1)] = C*K*C.T
    return packet("skew_operator",arrays,rank_C=C.rank(),rank_operator=M.rank(),
                  nullity=N.cols,determinant_C=C.det(),determinant_representation=M.det())

def evaluation_case(cfg):
    points, weights, a = [sp.sympify(x) for x in cfg["evaluation_points"]], mat(cfg["evaluation_weights"]), mat(cfg["evaluation_coefficients"])
    d = len(points)
    if weights.rows != d or a.rows != d:
        raise ValueError("evaluation_points、weights、coefficients 的個數須相同。")
    V = sp.Matrix(d,d,lambda i,j: points[i]**j)
    A = sp.diag(*list(weights))*V
    S = sp.Matrix(d,d,lambda i,j:1 if i<=j else 0)
    B = S.inv()*A*S
    xB, y = S.inv()*a,A*a
    return packet("evaluation",{"points":sp.Matrix(points),"weights":weights,"evaluation_matrix":V,
        "standard_matrix":A,"basis":S,"basis_inverse":S.inv(),"representation":B,
        "input_standard":a,"input_basis":xB,"values":V*a,"output_standard":y,
        "output_basis":B*xB,"route_residual":S*(B*xB)-y},
        degree=d-1,rank=A.rank(),determinant=A.det())

def calculate(config=None):
    cfg = DEFAULT if config is None else config
    return [f(cfg) for f in (projection_case,repeated_case,trace_zero_case,
        operator_dimension_case,nearest_case,reversal_case,symmetric_operator_case,
        polynomial_change_case,skew_operator_case,evaluation_case)]

def serialise(packets):
    return [{"name":p["name"],"arrays":{k:{"shape":list(M.shape),
        "values":[[str(M[i,j]) for j in range(M.cols)] for i in range(M.rows)]}
        for k,M in p["arrays"].items()},
        "info":{k:str(v) for k,v in p["info"].items()}} for p in packets]

def totals(packets):
    return {"packets":len(packets),
            "arrays":sum(len(p["arrays"]) for p in packets),
            "values":sum(M.rows*M.cols for p in packets for M in p["arrays"].values()),
            "information_fields":sum(len(p["info"]) for p in packets)}

def save_calculations(packets, config, folder):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    data = {"config":config,"totals":totals(packets),"packets":serialise(packets)}
    (folder/"calculations.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return data
