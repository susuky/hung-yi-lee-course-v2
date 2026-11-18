r"""Worked eigenvalue and diagonalization examples used in the illustrated lessons.
Run from the project root:
  .qa\torch-env\Scripts\python.exe experiments\morning-linearalgebra2026-mechanics.py
Dependencies in that environment: SymPy 1.14.0, NumPy 2.5.4.
Exact rational algebra is used for the hand calculations. The last section uses
NumPy to show the numerical residuals produced by a floating point eigensolver.
"""
from pathlib import Path
import json
import math
import sympy as sp
import numpy as np

OUT = Path("experiments/output/morning-linearalgebra2026")
OUT.mkdir(parents=True, exist_ok=True)
t = sp.symbols("t")
m = sp.symbols("m", integer=True, nonnegative=True)
M = sp.Matrix
Q = sp.Rational

def exact(x):
    if isinstance(x, sp.MatrixBase):
        return [[str(sp.simplify(e)) for e in row] for row in x.tolist()]
    return str(sp.simplify(x))

def numeric(x):
    return np.array(x.evalf(), dtype=float).tolist()

def facts(a):
    spaces = []
    for lam, algebraic, basis in a.eigenvects():
        shifted = a-lam*sp.eye(a.rows)
        rr, pivots = shifted.rref()
        for v in basis:
            assert a*v == lam*v
        spaces.append({"lambda": exact(lam), "algebraic": algebraic,
                       "geometric": len(basis), "shifted": exact(shifted),
                       "rref": exact(rr), "pivots": list(pivots),
                       "basis": [exact(v) for v in basis]})
    return {"matrix": exact(a), "p_det_A_minus_tI": exact(sp.factor((a-t*sp.eye(a.rows)).det())),
            "trace": exact(sp.trace(a)), "det": exact(a.det()), "spaces": spaces}

A = M([[2,1],[1,2]])
P = M([[1,1],[1,-1]])
D = sp.diag(3,1)
assert A*P == P*D and P*D*P.inv() == A
x = M([1,0])
A_formula = M([[(3**m+1)/2,(3**m-1)/2],
               [(3**m-1)/2,(3**m+1)/2]])
A_states = {}
for k in [0,1,2,3,4,5,10]:
    direct = A**k*x
    closed = A_formula.subs(m,k)*x
    assert direct == closed
    A_states[str(k)] = exact(direct)

intro = M([[5,2,1],[-2,1,-1],[2,2,4]])
intro_v = M([1,-1,1])
assert intro*intro_v == 4*intro_v
candidate = M([[0,-2],[-3,1]])
B = M([[-4,-3],[3,6]])
BP = M([[-3,1],[1,-3]])
BD = sp.diag(-3,5)
assert B*BP == BP*BD
b_input = M([1,0])
b_coordinates = BP.inv()*b_input
assert BP*BD*b_coordinates == B*b_input
B3 = M([[3,0,0],[0,1,2],[0,2,1]])
C3 = M([[-1,0,0],[0,1,2],[0,2,1]])
C3P = M([[0,1,0],[1,0,1],[1,0,-1]])
C3D = sp.diag(3,-1,-1)
assert C3*C3P == C3P*C3D

# The source's triple root example: p(t)=(-1-t)^3, but dim E_-1 = 2.
U = M([[-1,0,0],[2,-1,-1],[0,0,-1]])
J = M([[1,1],[0,1]])
N = J-sp.eye(2)
assert N*N == sp.zeros(2) and N != sp.zeros(2)
J_states = {}
for k in [0,1,2,3,5,10]:
    power = sp.eye(2)+k*N
    assert J**k == power
    J_states[str(k)] = {"matrix": exact(power), "e2": exact(power*M([0,1]))}
triangular = M([[2,7,0],[0,2,9],[0,0,-1]])
defective3 = M([[-1,1,2],[1,-1,0],[0,0,0]])

# The actual function in diagonalization.pdf pp.19 and 26.
operator3 = M([[8,9,0],[-6,-7,0],[3,3,-1]])
operatorP = M([[-1,0,3],[1,0,-2],[0,1,1]])
operatorD = sp.diag(-1,-1,2)
operator_x = M([1,2,3])
assert operator3*operatorP == operatorP*operatorD
assert operatorP*operatorD*operatorP.inv() == operator3
operator_coords = operatorP.inv()*operator_x
assert operator_coords == M([8,0,3])
assert operator3*operator_x == M([26,-20,6])

# Reflection and quarter turn, using column vectors.
reflectionP = M([[2,-1],[1,2]])
reflectionD = sp.diag(1,-1)
reflection = reflectionP*reflectionD*reflectionP.inv()
reflection_x = M([1,2])
reflection_coords = reflectionP.inv()*reflection_x
assert reflection == M([[Q(3,5),Q(4,5)],[Q(4,5),-Q(3,5)]])
assert reflection*reflection == sp.eye(2)
rotation = M([[0,-1],[1,0]])
rotationP = M([[1,1],[-sp.I,sp.I]])
rotationD = sp.diag(sp.I,-sp.I)
assert rotation*rotationP == rotationP*rotationD
assert rotationP*rotationD*rotationP.inv() == rotation
assert rotation**4 == sp.eye(2)

# Coordinate changes preserve the operator, the polynomial and multiplicities.
S = M([[1,1],[0,1]])
similar = S.inv()*A*S
assert (similar-t*sp.eye(2)).det() == (A-t*sp.eye(2)).det()
assert similar*(S.inv()*M([1,1])) == 3*(S.inv()*M([1,1]))
assert similar == M([[1,0],[1,3]])

# Geometric multiplicity bound: begin a basis with E_3's two basis vectors.
Qbasis = M([[1,0,0],[0,1,1],[0,1,-1]])
block = Qbasis.inv()*B3*Qbasis
assert block == sp.diag(3,3,-1)

# Two-state Markov example; columns are current states, rows are next states.
transition = M([[Q(85,100),Q(3,100)],[Q(15,100),Q(97,100)]])
MP = M([[-1,1],[1,5]])
MD = sp.diag(Q(82,100),1)
stationary = M([Q(1,6),Q(5,6)])
assert transition*MP == MP*MD
assert transition*stationary == stationary
assert M([[1,1]])*transition == M([[1,1]])
q = Q(82,100)**m
M_formula = M([[1+5*q,1-q],[5-5*q,5+q]])/6
markov_states = {}
for k in [0,1,2,5,10,20,22,23,30,34,50]:
    direct = transition**k*M([1,0])
    closed = M_formula.subs(m,k)*M([1,0])
    assert direct == closed
    markov_states[str(k)] = {"state": numeric(direct),
                            "study_absolute_error": float(abs(direct[0]-stationary[0]))}
thresholds = {}
for eps in [0.01,0.001]:
    k = math.ceil(math.log(eps/(5/6))/math.log(.82))
    assert (5/6)*.82**k <= eps < (5/6)*.82**(k-1)
    thresholds[str(eps)] = {"first_step": k,
                            "previous_error": (5/6)*.82**(k-1),
                            "error": (5/6)*.82**k}
markov_scenarios = []
for start_study in [0,.25,.5,1]:
    for k in range(51):
        prob = 1/6 + (start_study-1/6)*.82**k
        markov_scenarios.append({"start_study":start_study,"step":k,"study":prob})
swap = M([[0,1],[1,0]])
assert swap**2 == sp.eye(2)
assert swap*M([Q(1,2),Q(1,2)]) == M([Q(1,2),Q(1,2)])

# Two independent directions need not be perpendicular for nonsymmetric B.
assert M([-3,1]).dot(M([1,-3])) == -6
# Same eigenvalue: a different basis of the same eigenspace works as well.
newC3P = M([[0,1,1],[1,1,-1],[1,-1,1]])
assert newC3P.det() != 0 and C3*newC3P == newC3P*C3D
scaledP = P*sp.diag(2,-3)
assert scaledP*D*scaledP.inv() == A
permP = M([[1,1],[-1,1]])
assert permP*sp.diag(1,3)*permP.inv() == A

numerical = {}
for name,a in {"A_symmetric":A,"B_nonsymmetric":B,"J_defective":J,
               "rotation":rotation}.items():
    arr = np.array(a,dtype=float)
    vals, vecs = np.linalg.eig(arr)
    residual = arr@vecs - vecs*vals[np.newaxis,:]
    numerical[name] = {
        "eigenvalues_real": vals.real.tolist(),
        "eigenvalues_imag": vals.imag.tolist(),
        "eigenvectors_real": vecs.real.tolist(),
        "eigenvectors_imag": vecs.imag.tolist(),
        "max_abs_residual": float(np.max(np.abs(residual))),
        "vector_matrix_rank_default": int(np.linalg.matrix_rank(vecs)),
        "vector_matrix_condition_2": float(np.linalg.cond(vecs))}
# A perturbation of a defective matrix has a square-root eigenvalue split.
perturbations = []
for eps in [0,1e-8,1e-4,0.01]:
    arr = np.array([[1.,1.],[eps,1.]])
    vals, vecs = np.linalg.eig(arr)
    expected = [1-math.sqrt(eps),1+math.sqrt(eps)]
    assert np.allclose(np.sort(vals),expected,rtol=1e-10,atol=1e-12)
    perturbations.append({"epsilon":eps,"eigenvalues":np.sort(vals.real).tolist(),
                          "condition_P":float(np.linalg.cond(vecs))})

results = {
 "environment":{"sympy":sp.__version__,"numpy":np.__version__,
                "method":"Exact symbolic/rational calculations; NumPy floating point residuals separately."},
 "intro":{"A":exact(intro),"v":exact(intro_v),"Av":exact(intro*intro_v)},
 "matrices":{"A":facts(A),"candidate_C":facts(candidate),"nonsymmetric_B":facts(B),
             "B3":facts(B3),"C3":facts(C3),"triple_root_U":facts(U),
             "I2":facts(sp.eye(2)),"J":facts(J),"N":facts(N),
             "triangular":facts(triangular),"defective3":facts(defective3),
             "operator3":facts(operator3)},
 "two_axis":{"P":exact(P),"D":exact(D),"P_inverse":exact(P.inv()),
             "x":exact(x),"coordinates":exact(P.inv()*x),
             "scaled_coordinates":exact(D*P.inv()*x),"output":exact(A*x),
             "power_formula":exact(A_formula),"states":A_states},
 "oblique":{"P":exact(BP),"D":exact(BD),"P_inverse":exact(BP.inv()),
            "x":exact(b_input),"coordinates":exact(b_coordinates),
            "scaled_coordinates":exact(BD*b_coordinates),"output":exact(B*b_input),
            "basis_dot_product":-6},
 "repeated3":{"P":exact(C3P),"P_inverse":exact(C3P.inv()),"D":exact(C3D),
              "different_basis_P":exact(newC3P),"different_basis_determinant":exact(newC3P.det())},
 "operator3":{"P":exact(operatorP),"P_inverse":exact(operatorP.inv()),"D":exact(operatorD),
              "x":exact(operator_x),"coordinates":exact(operator_coords),
              "scaled_coordinates":exact(operatorD*operator_coords),
              "output":exact(operator3*operator_x),"fifth_power_output":exact(operator3**5*operator_x)},
 "similarity":{"S":exact(S),"S_inverse":exact(S.inv()),"original_A":exact(A),
               "new_matrix":exact(similar),"old_eigenvector":exact(M([1,1])),
               "new_eigenvector":exact(S.inv()*M([1,1]))},
 "multiplicity_block":{"basis":exact(Qbasis),"matrix_in_basis":exact(block),
                       "polynomial":exact(sp.factor((block-t*sp.eye(3)).det()))},
 "reflection":{"matrix":exact(reflection),"P":exact(reflectionP),
               "P_inverse":exact(reflectionP.inv()),"x":exact(reflection_x),
               "coordinates":exact(reflection_coords),
               "output":exact(reflection*reflection_x)},
 "rotation":{"matrix":exact(rotation),"P":exact(rotationP),"P_inverse":exact(rotationP.inv()),
             "D":exact(rotationD),"p_det_A_minus_tI":exact((rotation-t*sp.eye(2)).det())},
 "jordan_powers":J_states,
 "markov":{"transition":exact(transition),"P":exact(MP),"P_inverse":exact(MP.inv()),
           "D":exact(MD),"stationary":exact(stationary),
           "flow_study_to_ig":exact(Q(15,100)*stationary[0]),
           "flow_ig_to_study":exact(Q(3,100)*stationary[1]),
           "states":markov_states,"thresholds":thresholds,
           "half_life_steps":math.log(.5)/math.log(.82),
           "trajectories":markov_scenarios,"period_two_states":[exact(swap**k*M([1,0])) for k in range(4)]},
 "numerical":numerical,"near_defective":perturbations
}
(OUT/"mechanics-results.json").write_text(
    json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"output":str(OUT/"mechanics-results.json"),
 "matrices":len(results["matrices"]),"A5e1":A_states["5"],
 "operator3_output":results["operator3"]["output"],
 "markov_thresholds":thresholds,"numerical_residuals":
 {key:value["max_abs_residual"] for key,value in numerical.items()}},ensure_ascii=False))
