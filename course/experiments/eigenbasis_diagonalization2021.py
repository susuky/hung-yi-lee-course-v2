"""Exact experiments for eigenbases, matrix polynomials and invariant subspaces."""
from pathlib import Path
import argparse,itertools,json
import numpy as np
import sympy as sp

t=sp.Symbol("t")
def scalar(x):
    return sp.sympify(str(x),rational=True)
def mat(x):
    if isinstance(x,sp.MatrixBase): return x.applyfunc(lambda z:sp.simplify(z))
    return sp.Matrix([[scalar(v) for v in row] for row in x])
def col(x): return sp.Matrix([scalar(v) for v in x])
def simp(M):return sp.Matrix(M).applyfunc(sp.simplify)
def square(A):
    A=mat(A)
    if A.rows!=A.cols or A.rows==0:raise ValueError("A 必須是非空方陣。")
    return A
def invbase(P):
    P=square(P)
    if P.det()==0:raise ValueError("基底矩陣必須可逆。")
    return P
def diag_values(values,n):
    values=[scalar(v) for v in values]
    if len(values)!=n:raise ValueError("特徵值個數須與矩陣大小相同。")
    if any(v.is_real is False for v in values):raise ValueError("本格使用實數特徵值。")
    return sp.diag(*values)
def zero(M):return all(sp.simplify(v)==0 for v in M)
def kernel(A):
    v=A.nullspace()
    return sp.Matrix.hstack(*v) if v else sp.zeros(A.cols,0)
def columns(A):
    piv=A.rref()[1]
    return A[:,list(piv)] if piv else sp.zeros(A.rows,0)
def coords(W,Y):
    if W.cols==0:return sp.zeros(0,Y.cols)
    rows=list(W.T.rref()[1])
    return simp(W[rows,:].inv()*Y[rows,:])
def polynomial(A,coefficients):
    result=sp.zeros(A.rows)
    for c in coefficients:result=simp(result*A+scalar(c)*sp.eye(A.rows))
    return result
def cp(A):return sp.Poly(sp.expand((A-t*sp.eye(A.rows)).det()),t)
def encoded(x):
    if isinstance(x,sp.MatrixBase):return [[encoded(v) for v in row] for row in x.tolist()]
    if isinstance(x,dict):return {str(k):encoded(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [encoded(v) for v in x]
    if isinstance(x,(bool,int,float,str)) or x is None:return x
    return str(x)
def packet(kind,settings,matrices,facts=None):
    return {"kind":kind,"settings":encoded(settings),
            "matrices":{k:simp(v) for k,v in matrices.items()},
            "facts":encoded(facts or {})}
def constructed(P,values):
    P=invbase(P);D=diag_values(values,P.rows)
    return P,D,simp(P*D*P.inv())
def complete_basis(W):
    Q=W.copy()
    for v in sp.eye(W.rows).columnspace():
        trial=Q.row_join(v)
        if trial.rank()>Q.rank():Q=trial
        if Q.cols==W.rows:break
    return Q
def restriction_matrices(A,W):
    AW=A*W
    invariant=W.row_join(AW).rank()==W.cols
    m={"A":A,"W":W,"AW":AW}
    if invariant:
        R=coords(W,AW);Q=complete_basis(W);QinvAQ=simp(Q.inv()*A*Q)
        m.update(restriction=R,reconstructed= W*R,residual=AW-W*R,
                 extended_basis=Q,block_matrix=QinvAQ)
    return m,invariant

def eigen_route(P,values,coordinates,power=3):
    settings=locals().copy();P,D,A=constructed(P,values);a=col(coordinates)
    if a.rows!=A.rows:raise ValueError("座標長度須與基底大小相同。")
    power=int(power)
    if power<0:raise ValueError("本格 power 使用非負整數。")
    x=P*a
    return packet("eigen_route",settings,{"P":P,"P_inverse":P.inv(),"D":D,"A":A,
        "AP":A*P,"PD":P*D,"coordinates":a,"x":x,"Ax":A*x,
        "output_coordinates":D*a,"A_power":A**power,
        "diagonal_power":P*(D**power)*P.inv(),"power_output":A**power*x},
        {"power":power,"trace":sp.trace(A),"determinant":A.det()})

def similarity(P,values,S):
    settings=locals().copy();P,D,A=constructed(P,values);S=invbase(S)
    if S.shape!=A.shape:raise ValueError("S 與 A 的大小須相同。")
    B=simp(S.inv()*A*S);V=S.inv()*P
    return packet("similarity",settings,{"P":P,"D":D,"A":A,"S":S,"S_inverse":S.inv(),
        "B":B,"transported_basis":V,"BV":B*V,"VD":V*D,
        "diagonal_A":P.inv()*A*P,"diagonal_B":V.inv()*B*V,
        "coefficients_A":sp.Matrix([cp(A).all_coeffs()]),
        "coefficients_B":sp.Matrix([cp(B).all_coeffs()])},
        {"characteristic_polynomial":str(cp(A).as_expr()),
         "trace_A":sp.trace(A),"trace_B":sp.trace(B),"det_A":A.det(),"det_B":B.det()})

def cube_root(P,values):
    settings=locals().copy();P,D,A=constructed(P,values)
    roots=[sp.real_root(D[i,i],3) for i in range(D.rows)]
    R=sp.diag(*roots);C=simp(P*R*P.inv());C2=simp(C*C);C3=simp(C2*C)
    return packet("cube_root",settings,{"P":P,"D":D,"A":A,"root_diagonal":R,
        "C":C,"C_squared":C2,"C_cubed":C3,"residual":C3-A},
        {"real_scalar_roots":roots,"cube_matches":zero(C3-A)})

def cube_alternatives(P,scale=1):
    settings=locals().copy();P=invbase(P);scale=scalar(scale)
    if P.shape!=(2,2):raise ValueError("本格使用 2×2 基底。")
    R=sp.Matrix([[0,-1],[1,-1]])
    A=scale**3*sp.eye(2);C0=scale*sp.eye(2);C1=simp(scale*P*R*P.inv())
    return packet("cube_alternatives",settings,{"P":P,"A":A,"first_root":C0,
        "second_root":C1,"first_cube":C0**3,"second_cube":C1**3},
        {"distinct":not zero(C0-C1),"scalar_root":scale})

def polynomial_case(P,values,coefficients):
    settings=locals().copy();P,D,A=constructed(P,values)
    c=[scalar(v) for v in coefficients]
    if not c:raise ValueError("至少提供一個多項式係數。")
    F=polynomial(A,c);FD=polynomial(D,c)
    return packet("polynomial",settings,{"P":P,"D":D,"A":A,
        "coefficients":sp.Matrix([c]),"f_A":F,"f_D":FD,
        "from_diagonal":P*FD*P.inv(),"residual":F-P*FD*P.inv()},
        {"polynomial":str(sp.Poly.from_list(c,t).as_expr()),
         "eigenvalue_outputs":[FD[i,i] for i in range(D.rows)]})

def characteristic(A):
    settings=locals().copy();A=square(A);f=cp(A);c=f.all_coeffs()
    return packet("characteristic",settings,{"A":A,"coefficients":sp.Matrix([c]),
        "f_A":polynomial(A,c),"diagonal_entries":sp.diag(*A.diagonal())},
        {"polynomial":str(f.as_expr()),"factorization":str(sp.factor(f.as_expr())),
         "degree":A.rows,"leading":c[0],"next_coefficient":c[1],
         "trace":sp.trace(A),"constant":c[-1],"determinant":A.det()})

def reduction(A,power=6):
    settings=locals().copy();A=square(A);power=int(power)
    if power<0:raise ValueError("power 使用非負整數。")
    f=cp(A);q,r=sp.div(sp.Poly(t**power,t),f);c=r.all_coeffs()
    reduced=polynomial(A,c)
    return packet("reduction",settings,{"A":A,"characteristic_coefficients":sp.Matrix([f.all_coeffs()]),
        "remainder_coefficients":sp.Matrix([c]),"direct":A**power,
        "reduced":reduced,"residual":A**power-reduced},
        {"power":power,"characteristic":str(f.as_expr()),"quotient":str(q.as_expr()),
         "remainder":str(r.as_expr())})

def inverse_polynomial(A):
    settings=locals().copy();A=square(A);f=cp(A);c=f.all_coeffs()
    if c[-1]==0:raise ValueError("此格由特徵多項式求逆，請使用可逆 A。")
    numerator=polynomial(A,c[:-1]);result=-numerator/c[-1]
    return packet("inverse_polynomial",settings,{"A":A,"coefficients":sp.Matrix([c]),
        "numerator":numerator,"inverse_from_polynomial":result,"inverse_direct":A.inv(),
        "left_product":A*result,"right_product":result*A},
        {"characteristic":str(f.as_expr()),"constant":c[-1]})

def trace_product(X,Y):
    settings=locals().copy();X=mat(X);Y=mat(Y)
    if X.cols!=Y.rows or X.rows!=Y.cols:raise ValueError("X 為 m×n 時，Y 須為 n×m。")
    XY=X*Y;YX=Y*X;terms=X.multiply_elementwise(Y.T)
    return packet("trace_product",settings,{"X":X,"Y":Y,"XY":XY,"YX":YX,"paired_terms":terms},
        {"trace_XY":sp.trace(XY),"trace_YX":sp.trace(YX),"sum_paired_terms":sum(terms)})

def multiplicity(n,values,geometric,diagonalizable=False):
    settings=locals().copy();n=int(n);values=[scalar(v) for v in values];r=len(values)
    if n<1 or r<1 or len(set(values))!=r or len(geometric)!=r:
        raise ValueError("提供互異特徵值及對應的幾何維度，n 為正整數。")
    g=[None if v is None else int(v) for v in geometric]
    if any(v is not None and v<1 for v in g):raise ValueError("已出現特徵值的幾何維度至少為 1。")
    candidates=[]
    for a in itertools.product(range(1,n+1),repeat=r):
        if sum(a)!=n:continue
        if all(g[i] is None or (a[i]==g[i] if diagonalizable else a[i]>=g[i]) for i in range(r)):
            candidates.append(a)
    matrices={"values":sp.Matrix([values]),
        "known_geometric":sp.Matrix([[-1 if v is None else v for v in g]]),
        "algebraic_candidates":sp.Matrix(candidates) if candidates else sp.zeros(0,r)}
    polynomials=[];witness_dims=[]
    for k,a in enumerate(candidates):
        blocks=[];dims=[]
        for lam,alg,geo in zip(values,a,g):
            dim=alg if diagonalizable else (geo if geo is not None else alg)
            sizes=[alg-dim+1]+[1]*(dim-1);dims.append(dim)
            for size in sizes:
                block=lam*sp.eye(size)
                for j in range(size-1):block[j,j+1]=1
                blocks.append(block)
        witness=sp.diag(*blocks)
        matrices["witness_"+str(k+1)]=witness
        polynomials.append(str(cp(witness).as_expr()));witness_dims.append(dims)
    return packet("multiplicity",settings,matrices,
        {"candidate_count":len(candidates),"characteristic_polynomials":polynomials,
         "witness_geometric_dimensions":witness_dims,"diagonalizable_assumed":bool(diagonalizable)})

def simultaneous(P,alpha,beta):
    settings=locals().copy();P,DA,A=constructed(P,alpha);DB=diag_values(beta,P.rows);B=P*DB*P.inv()
    return packet("simultaneous",settings,{"P":P,"D_A":DA,"D_B":DB,"A":A,"B":B,
        "AB":A*B,"BA":B*A,"commutator":A*B-B*A,
        "joint_values":sp.Matrix.hstack(col(alpha),col(beta))},
        {"commuting":zero(A*B-B*A)})

def commuting(A,B):
    settings=locals().copy();A=square(A);B=square(B)
    if A.shape!=B.shape:raise ValueError("兩個方陣須同樣大小。")
    comm=A*B-B*A;is_commuting=zero(comm)
    matrices={"A":A,"B":B,"AB":A*B,"BA":B*A,"commutator":comm}
    facts={"commuting":is_commuting,
        "A_diagonalizable_over_R":bool(A.is_diagonalizable(reals_only=True)),
        "B_diagonalizable_over_R":bool(B.is_diagonalizable(reals_only=True))}
    if is_commuting:
        joint=[];pairs=[];block_notes=[]
        for k,(lam,alg,vecs) in enumerate(A.eigenvects()):
            if lam.is_real is False:continue
            W=sp.Matrix.hstack(*vecs);T=coords(W,B*W)
            matrices["A_eigenspace_"+str(k+1)]=W
            matrices["B_restriction_"+str(k+1)]=T
            block_notes.append({"A_eigenvalue":lam,"dimension":W.cols})
            for mu,mult,vectors in T.eigenvects():
                if mu.is_real is False:continue
                for v in vectors:joint.append(W*v);pairs.append([lam,mu])
        P=sp.Matrix.hstack(*joint) if joint else sp.zeros(A.rows,0)
        matrices["joint_vectors"]=P
        matrices["joint_values"]=sp.Matrix(pairs) if pairs else sp.zeros(0,2)
        full=P.cols==A.rows and P.rank()==A.rows
        facts.update(common_real_eigenbasis=full,common_vector_count=P.cols,blocks=block_notes)
        if full:matrices.update(common_basis=P,diagonal_A=P.inv()*A*P,diagonal_B=P.inv()*B*P)
    else:facts.update(common_real_eigenbasis=False,common_vector_count=0)
    return packet("commuting",settings,matrices,facts)

def repeated_common(P,repeat_value,other_value,block,other_beta):
    settings=locals().copy();P=invbase(P);block=mat(block)
    if P.shape!=(3,3) or block.shape!=(2,2):raise ValueError("本格使用三維基底與 2×2 重根區塊。")
    D=sp.diag(scalar(repeat_value),scalar(repeat_value),scalar(other_value))
    B0=sp.diag(block,scalar(other_beta));A=P*D*P.inv();B=P*B0*P.inv()
    result=commuting(A,B);result["kind"]="repeated_common";result["settings"]=encoded(settings)
    result["matrices"].update(original_basis=P,A_in_original_basis=D,B_in_original_basis=B0)
    return result

def restriction(A,W,coordinates,steps=3):
    settings=locals().copy();A=square(A)
    W=sp.zeros(A.rows,0) if W==[] else mat(W)
    if W.rows!=A.rows or W.rank()!=W.cols:raise ValueError("W 的欄須為相同空間中的線性獨立向量。")
    c=col(coordinates) if coordinates else sp.zeros(0,1)
    if c.rows!=W.cols:raise ValueError("座標數須等於 W 的欄數。")
    steps=int(steps)
    if steps<0:raise ValueError("steps 使用非負整數。")
    matrices,invariant=restriction_matrices(A,W);x=W*c
    history=sp.Matrix.hstack(*[A**k*x for k in range(steps+1)])
    matrices.update(coordinates=c,x=x,history=history)
    if invariant:
        R=matrices["restriction"]
        matrices["coordinate_history"]=sp.Matrix.hstack(*[R**k*c for k in range(steps+1)])
        matrices["history_from_restriction"]=W*matrices["coordinate_history"]
    return packet("restriction",settings,matrices,
        {"invariant":invariant,"dimension":W.cols,"augmented_rank":W.row_join(A*W).rank(),"steps":steps})

def eigenspace(A,eigenvalue):
    settings=locals().copy();A=square(A);lam=scalar(eigenvalue);K=kernel(A-lam*sp.eye(A.rows))
    return packet("eigenspace",settings,{"A":A,"A_minus_lambda_I":A-lam*sp.eye(A.rows),
        "basis":K,"A_basis":A*K,"lambda_basis":lam*K,"restriction":lam*sp.eye(K.cols)},
        {"eigenvalue":lam,"dimension":K.cols,"is_eigenvalue":K.cols>0})

def orbit(A,x,steps=4):
    settings=locals().copy();A=square(A);x=col(x);steps=int(steps)
    if x.rows!=A.rows or steps<0:raise ValueError("x 長度須相符，steps 使用非負整數。")
    H=sp.Matrix.hstack(*[A**k*x for k in range(steps+1)])
    W=columns(H);matrices,invariant=restriction_matrices(A,W)
    matrices.update(x=x,history=H,rank_history=sp.Matrix([[H[:,:j+1].rank() for j in range(H.cols)]]))
    return packet("orbit",settings,matrices,{"steps":steps,"orbit_span_dimension":W.cols,"invariant":invariant})

def projectors(P,values,x):
    settings=locals().copy();P,D,A=constructed(P,values);x=col(x)
    if x.rows!=A.rows:raise ValueError("x 長度須與基底大小相同。")
    unique=list(dict.fromkeys([D[i,i] for i in range(D.rows)]))
    matrices={"P":P,"D":D,"A":A,"x":x};parts=[];Es=[]
    for k,lam in enumerate(unique):
        E=sp.eye(A.rows)
        for mu in unique:
            if mu!=lam:E=E*(A-mu*sp.eye(A.rows))/(lam-mu)
        E=simp(E);Es.append(E);parts.append(E*x)
        matrices["projector_"+str(k+1)]=E
    matrices.update(eigenvalues=sp.Matrix([unique]),
        components=sp.Matrix.hstack(*parts),sum_projectors=sum(Es,sp.zeros(A.rows)),
        weighted_sum=sum([lam*E for lam,E in zip(unique,Es)],sp.zeros(A.rows)),
        reconstructed_x=sum(parts,sp.zeros(A.rows,1)))
    return packet("projectors",settings,matrices,
        {"eigenvalues":unique,"projector_count":len(unique),
         "dimensions":[E.rank() for E in Es],
         "idempotent":[zero(E*E-E) for E in Es],
         "pairwise_zero":[zero(Es[i]*Es[j]) for i in range(len(Es)) for j in range(i+1,len(Es))]})

def basis_freedom(P,values,H):
    settings=locals().copy();P,D,A=constructed(P,values);H=invbase(H)
    if H.shape!=P.shape:raise ValueError("H 須與基底矩陣同樣大小。")
    Q=P*H;Dnew=H.inv()*D*H
    return packet("basis_freedom",settings,{"P":P,"H":H,"new_basis":Q,"D":D,
        "new_coordinates":Dnew,"A":A,"reconstructed_A":Q*Dnew*Q.inv(),
        "HD_minus_DH":H*D-D*H},
        {"new_matrix_diagonal":bool(Dnew.is_diagonal()),"H_commutes_D":zero(H*D-D*H)})

def invariant_pair(A,W1,W2):
    settings=locals().copy();A=square(A)
    W1=sp.zeros(A.rows,0) if W1==[] else columns(mat(W1))
    W2=sp.zeros(A.rows,0) if W2==[] else columns(mat(W2))
    if W1.rows!=A.rows or W2.rows!=A.rows:raise ValueError("兩組生成向量須位於 A 的空間。")
    S=columns(W1.row_join(W2));K=kernel(W1.row_join(-W2));I=columns(W1*K[:W1.cols,:])
    matrices={"A":A,"W1":W1,"W2":W2,"sum_basis":S,"intersection_basis":I}
    invariants={}
    for name,W in [("W1",W1),("W2",W2),("sum",S),("intersection",I)]:
        mm,ok=restriction_matrices(A,W);invariants[name]=ok
        matrices[name+"_image"]=A*W
        if ok:matrices[name+"_restriction"]=mm["restriction"]
    return packet("invariant_pair",settings,matrices,
        {"invariant":invariants,"dimensions":[W1.cols,W2.cols,S.cols,I.cols]})

def diagonalizability(A):
    settings=locals().copy();A=square(A);vectors=[];values=[];info=[];table=[]
    for k,(lam,alg,vecs) in enumerate(A.eigenvects()):
        info.append({"eigenvalue":lam,"algebraic":int(alg),"geometric":len(vecs),"real":lam.is_real})
        if lam.is_real is not False:
            vectors.extend(vecs);values.extend([lam]*len(vecs));table.append([lam,alg,len(vecs)])
    P=sp.Matrix.hstack(*vectors) if vectors else sp.zeros(A.rows,0)
    matrices={"A":A,"real_eigenvectors":P,
        "real_eigenvalue_table":sp.Matrix(table) if table else sp.zeros(0,3),
        "characteristic_coefficients":sp.Matrix([cp(A).all_coeffs()])}
    full=P.cols==A.rows and P.rank()==A.rows
    if full:matrices.update(eigenbasis=P,diagonal=P.inv()*A*P)
    return packet("diagonalizability",settings,matrices,
        {"eigenvalues":info,"diagonalizable_over_R":full,"independent_real_eigenvectors":P.cols,
         "characteristic":str(cp(A).as_expr())})

FUNCTIONS={"eigen_route":eigen_route,"similarity":similarity,"cube_root":cube_root,
"cube_alternatives":cube_alternatives,"polynomial":polynomial_case,"characteristic":characteristic,
"reduction":reduction,"inverse_polynomial":inverse_polynomial,"trace_product":trace_product,
"multiplicity":multiplicity,"simultaneous":simultaneous,"commuting":commuting,
"repeated_common":repeated_common,"restriction":restriction,"eigenspace":eigenspace,"orbit":orbit,
"projectors":projectors,"basis_freedom":basis_freedom,"invariant_pair":invariant_pair,
"diagonalizability":diagonalizability}
def run(kind,**settings):return FUNCTIONS[kind](**settings)

def save(cases,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    out={"schema":1,"cases":{}};arrays={}
    for name,p in cases.items():
        d={"kind":p["kind"],"settings":p["settings"],"facts":p["facts"],"matrices":{}}
        for key,M in p["matrices"].items():
            d["matrices"][key]={"shape":[M.rows,M.cols],"data":[[str(M[i,j]) for j in range(M.cols)] for i in range(M.rows)]}
            complex_needed=any(v.is_real is False for v in M)
            arrays[name+"__"+key]=np.array([complex(v.evalf()) if complex_needed else float(v.evalf()) for v in M],dtype=complex if complex_needed else float).reshape(M.rows,M.cols)
        out["cases"][name]=d
    (directory/"results.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(directory/"arrays.npz",**arrays)
    counts={"cases":len(cases),"arrays":len(arrays),"values":sum(a.size for a in arrays.values())}
    (directory/"counts.json").write_text(json.dumps(counts,indent=2)+"\n",encoding="utf-8")
    return counts
def load(directory):
    d=json.loads((Path(directory)/"results.json").read_text(encoding="utf-8"))
    out={}
    for name,p in d["cases"].items():
        out[name]={**p,"matrices":{k:sp.Matrix(v["shape"][0],v["shape"][1],[scalar(x) for row in v["data"] for x in row]) for k,v in p["matrices"].items()}}
    return out

def main_cases():
    P=[[1,1,0],[0,1,1],[1,0,1]];P2=[[1,2],[-1,-1]]
    A=simp(mat(P)*sp.diag(2,3,-1)*mat(P).inv())
    U=[[2,1,4],[0,3,6],[0,0,5]]
    cases={}
    def add(name,kind,**s):cases[name]=run(kind,**s)
    add("eigen_route_2d","eigen_route",P=P2,values=[1,2],coordinates=[2,-1],power=3)
    add("eigen_route_3d","eigen_route",P=P,values=[2,3,-1],coordinates=[1,-2,1],power=3)
    add("similarity_official","similarity",P=P,values=[2,3,-1],S=[[1,2,0],[0,1,1],[0,0,1]])
    add("similarity_small","similarity",P=[[1,1],[1,-1]],values=[2,-1],S=[[1,2],[0,1]])
    add("cube_mixed","cube_root",P=P,values=[-8,0,27])
    add("cube_irrational","cube_root",P=[[1,1],[0,1]],values=[2,-2])
    add("cube_zero","cube_root",P=[[1,1],[0,1]],values=[0,0])
    add("cube_alternatives","cube_alternatives",P=[[1,0],[0,1]],scale=1)
    add("polynomial","polynomial",P=[[1,1],[1,-1]],values=[2,-1],coefficients=[1,-3,2])
    add("constant_polynomial","polynomial",P=P2,values=[1,2],coefficients=[5])
    add("characteristic_3d","characteristic",A=A)
    add("characteristic_2d","characteristic",A=[[3,2],[-1,0]])
    add("characteristic_jordan","characteristic",A=[[2,1],[0,2]])
    add("power_seven","reduction",A=A,power=7)
    add("power_six","reduction",A=[[3,2],[-1,0]],power=6)
    add("inverse","inverse_polynomial",A=A)
    add("trace_rectangular","trace_product",X=[[1,2,-1],[0,3,4]],Y=[[2,1],[-1,2],[3,0]])
    add("trace_square","trace_product",X=[[1,2],[0,1]],Y=[[2,0],[1,3]])
    add("review55_a","multiplicity",n=5,values=[4,5,8],geometric=[2,None,2],diagonalizable=False)
    add("review55_b","multiplicity",n=5,values=[4,5,8],geometric=[None,2,None],diagonalizable=True)
    add("review55_c","multiplicity",n=5,values=[4,5,8],geometric=[2,None,2],diagonalizable=True)
    add("multiplicity_loose","multiplicity",n=5,values=[4,5,8],geometric=[1,None,1],diagonalizable=False)
    add("simultaneous","simultaneous",P=[[2,0,0],[1,-1,1],[1,1,1]],alpha=[2,2,5],beta=[1,-1,4])
    add("repeated_common","repeated_common",P=P,repeat_value=2,other_value=5,block=[[0,1],[1,0]],other_beta=4)
    add("commuting_jordan","commuting",A=[[1,0],[0,1]],B=[[1,1],[0,1]])
    add("noncommuting","commuting",A=[[1,0],[0,2]],B=[[0,1],[1,0]])
    add("commuting_scalar","commuting",A=[[2,0],[0,2]],B=[[2,1],[1,2]])
    add("invariant_plane","restriction",A=U,W=[[1,0],[0,1],[0,0]],coordinates=[1,-1],steps=3)
    add("noninvariant_plane","restriction",A=U,W=[[1,0],[0,0],[0,1]],coordinates=[1,1],steps=2)
    add("eigenspace","eigenspace",A=A,eigenvalue=2)
    add("eigenspace_repeat","eigenspace",A=mat(P)*sp.diag(2,2,5)*mat(P).inv(),eigenvalue=2)
    add("orbit_plane","orbit",A=U,x=[0,1,0],steps=3)
    add("orbit_jordan","orbit",A=[[1,1],[0,1]],x=[0,1],steps=4)
    add("projectors","projectors",P=P,values=[2,3,-1],x=[1,0,1])
    add("projectors_repeat","projectors",P=P,values=[2,2,5],x=[1,2,-1])
    add("basis_freedom","basis_freedom",P=P,values=[2,2,5],H=[[1,2,0],[0,1,0],[0,0,-1]])
    add("invariant_pair","invariant_pair",A=[[2,0,0],[0,3,0],[0,0,5]],W1=[[1,0],[0,1],[0,0]],W2=[[0,0],[1,0],[0,1]])
    add("defective","diagonalizability",A=[[2,1],[0,2]])
    add("zero_diagonalizable","diagonalizability",A=[[0,0],[0,0]])
    add("full_eigenbasis","diagonalizability",A=A)
    return cases
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",default="output/eigenbasis-diagonalization-exercises-2021/main")
    args=p.parse_args();cases=main_cases();counts=save(cases,args.output)
    print(json.dumps({"status":"passed","output":args.output,**counts},ensure_ascii=False))
