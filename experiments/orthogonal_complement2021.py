"""Exact, editable experiments for NTU LA exercise 7.3 (2021).
Vectors are columns in a real Euclidean space. Empty bases retain shape n x 0.
Every RREF saves the initial matrix, elementary steps, cumulative row matrix,
kernel basis and substitution results. Computed figures read these saved values.
"""
from pathlib import Path
import json,random
import sympy as sp

LESSON="orthogonal-complement-exercises-2021"

def scalar(x):
    q=sp.Rational(str(x)) if isinstance(x,float) else sp.sympify(x,rational=True)
    if q.is_real is not True or q.is_finite is not True:raise ValueError("請輸入有限實數。")
    return q

def mat(x):
    if isinstance(x,sp.MatrixBase):return sp.Matrix(x).applyfunc(scalar)
    if isinstance(x,(list,tuple)) and x and all(isinstance(r,(list,tuple)) and len(r)==0 for r in x):
        return sp.zeros(len(x),0)
    return sp.Matrix(x).applyfunc(scalar)

def vector(x,n):
    if n==0 and isinstance(x,(list,tuple)) and not x:return sp.zeros(0,1)
    v=mat(x)
    if v.shape!=(n,1):raise ValueError("向量長度須與這個空間的維度相同。")
    return v

def integer(x,minimum=0):
    q=scalar(x)
    if q.is_integer is not True or q<minimum:raise ValueError("請輸入範圍內的整數。")
    return int(q)

def zero(x):return sp.simplify(x)==0
def zmat(A):return all(zero(v) for v in A)
def join(cols,n):return sp.Matrix.hstack(*cols) if cols else sp.zeros(n,0)
def norm2(v):return (v.T*v)[0]
def inverse(A):return A.inv() if A.rows else sp.zeros(0,0)

class Packet:
    def __init__(self,label,kind):
        self.data={"label":label,"kind":kind,"exact":{},"arrays":{},"shapes":{},"info":{"row_reductions":{}}}
    def put(self,key,value):
        M=mat(value) if isinstance(value,(list,tuple,sp.MatrixBase)) else sp.Matrix([[scalar(value)]])
        M=M.applyfunc(sp.simplify)
        self.data["exact"][key]=[[str(M[i,j]) for j in range(M.cols)] for i in range(M.rows)]
        self.data["arrays"][key]=[[float(M[i,j].evalf(16)) for j in range(M.cols)] for i in range(M.rows)]
        self.data["shapes"][key]=[M.rows,M.cols]
        return M
    def info(self,**kw):self.data["info"].update(kw)
    def done(self):return self.data

def rref(p,A,name):
    A=mat(A);R=A.copy();Etotal=sp.eye(A.rows);p.put(name+"_initial",A)
    operations=[];states=[];elementaries=[];pivots=[];row=0
    def step(E,operation):
        nonlocal R,Etotal
        R=(E*R).applyfunc(sp.simplify);Etotal=(E*Etotal).applyfunc(sp.simplify)
        k=len(operations)+1;ek=name+"_E"+str(k);sk=name+"_state"+str(k)
        p.put(ek,E);p.put(sk,R);operations.append(operation);states.append(sk);elementaries.append(ek)
    for col in range(A.cols):
        found=next((i for i in range(row,A.rows) if not zero(R[i,col])),None)
        if found is None:continue
        if found!=row:
            E=sp.eye(A.rows);E.row_swap(row,found);step(E,{"kind":"swap","rows":[row,found]})
        if not zero(R[row,col]-1):
            factor=sp.simplify(1/R[row,col]);E=sp.eye(A.rows);E[row,row]=factor
            step(E,{"kind":"scale","row":row,"factor":str(factor)})
        for i in range(A.rows):
            if i!=row and not zero(R[i,col]):
                factor=sp.simplify(-R[i,col]);E=sp.eye(A.rows);E[i,row]=factor
                step(E,{"kind":"add","target":i,"source":row,"factor":str(factor)})
        pivots.append(col);row+=1
        if row==A.rows:break
    free=[j for j in range(A.cols) if j not in pivots];cols=[]
    for j in free:
        v=sp.zeros(A.cols,1);v[j]=1
        for i,k in enumerate(pivots):v[k]=-R[i,j]
        cols.append(v)
    N=join(cols,A.cols)
    p.put(name+"_rref",R);p.put(name+"_left",Etotal);p.put(name+"_kernel",N)
    p.put(name+"_kernel_residual",A*N);p.put(name+"_row_residual",Etotal*A-R)
    assert zmat(A*N) and zmat(Etotal*A-R)
    p.data["info"]["row_reductions"][name]={"rank":len(pivots),"nullity":len(free),"pivots":pivots,
        "free_columns":free,"operations":operations,"state_arrays":states,"elementary_arrays":elementaries,
        "initial_array":name+"_initial","rref_array":name+"_rref","left_array":name+"_left","kernel_array":name+"_kernel"}
    return R,N,pivots

def projection(C):
    C=mat(C)
    if C.rank()!=C.cols:raise ValueError("這一格需要線性獨立的基底欄。")
    G=C.T*C;Gi=inverse(G)
    return (C*Gi*C.T).applyfunc(sp.simplify),G,Gi

def space_data(p,S):
    S=mat(S);n=S.rows
    if n<1:raise ValueError("生成向量須保留至少一列；空基底可填 [[],[],...]。")
    p.put("S",S);_,_,piv=rref(p,S,"generators")
    C=S[:,piv] if piv else sp.zeros(n,0)
    _,B,_=rref(p,C.T,"perp_constraints")
    _,D,_=rref(p,B.T,"double_constraints")
    P,G,Gi=projection(C);Q,H,Hi=projection(B);DP,_,_=projection(D)
    for key,M in [("C",C),("B",B),("double_basis",D),("gram",G),("gram_inverse",Gi),
                  ("perp_gram",H),("perp_gram_inverse",Hi),("P",P),("Q",Q),("double_P",DP),
                  ("cross_gram",C.T*B),("P_square_difference",P*P-P),("P_symmetry_difference",P.T-P),
                  ("Q_square_difference",Q*Q-Q),("Q_symmetry_difference",Q.T-Q),
                  ("PQ",P*Q),("QP",Q*P),("sum_difference",P+Q-sp.eye(n)),
                  ("double_difference",DP-P),("source_in_double",DP*S-S)]:
        p.put(key,M)
    p.info(ambient_dimension=n,number_of_generators=S.cols,dimension=C.cols,perp_dimension=B.cols,
           double_dimension=D.cols,generator_pivots=piv)
    assert C.cols+B.cols==n and zmat(P+Q-sp.eye(n)) and zmat(P*Q) and zmat(DP-P)
    return C,B,P,Q

def split_data(p,C,B,P,Q,x):
    x=vector(x,C.rows);a=inverse(C.T*C)*C.T*x;b=inverse(B.T*B)*B.T*x
    w=P*x;z=Q*x
    for key,M in [("x",x),("alpha",a),("beta",b),("w",w),("z",z),("sum",w+z),
                  ("sum_residual",w+z-x),("residual_orthogonality",C.T*z),("components_dot",w.T*z),
                  ("norm_squares",sp.Matrix([[norm2(x),norm2(w),norm2(z)]])),
                  ("pythagoras_residual",norm2(x)-norm2(w)-norm2(z))]:
        p.put(key,M)
    return x,w,z

def complement_case(generators,x):
    p=Packet("從內積條件找正交補","complement");C,B,P,Q=space_data(p,generators)
    x,w,z=split_data(p,C,B,P,Q,x);S=mat(generators)
    p.put("generator_dot_products",S.T*x);p.put("complement_dot_products",B.T*x)
    p.info(vector_in_space=zmat(z),vector_in_perp=zmat(w))
    return p.done()

def span_case(generators,coefficients,candidate):
    p=Packet("垂直於生成向量，也垂直於其線性組合","span")
    C,B,P,Q=space_data(p,generators);S=mat(generators)
    a=vector(coefficients,S.cols);v=vector(candidate,S.rows);w=S*a;dots=S.T*v
    p.put("coefficients",a);p.put("candidate",v);p.put("combination",w);p.put("generator_dot_products",dots)
    terms=sp.Matrix([[a[j]*dots[j] for j in range(S.cols)]]) if S.cols else sp.zeros(1,0)
    p.put("dot_contributions",terms);p.put("combination_dot",w.T*v)
    p.put("linearity_residual",(w.T*v)[0]-sum(terms))
    p.info(candidate_in_perp=zmat(dots))
    return p.done()

def decomposition_case(generators,x):
    p=Packet("把一個向量拆成兩個正交分量","decomposition")
    C,B,P,Q=space_data(p,generators);split_data(p,C,B,P,Q,x)
    M=p.put("combined_basis",C.row_join(B));Mi=p.put("combined_inverse",M.inv())
    p.put("combined_coordinates",Mi*vector(x,C.rows));p.put("combined_identity",M*Mi)
    return p.done()

def uniqueness_case(generators,x,shift):
    p=Packet("移動兩個分量時，哪些條件會改變","uniqueness")
    C,B,P,Q=space_data(p,generators);x,w,z=split_data(p,C,B,P,Q,x);h=vector(shift,C.rows)
    ww=w+h;zz=z-h
    for key,M in [("shift",h),("shifted_w",ww),("shifted_z",zz),("shifted_sum",ww+zz),
                  ("shifted_w_perp_part",Q*ww),("shifted_z_space_part",P*zz),
                  ("shift_space_component",P*h),("shift_perp_component",Q*h)]:
        p.put(key,M)
    p.info(first_stays_in_space=zmat(Q*ww),second_stays_in_perp=zmat(P*zz),shift_is_zero=zmat(h))
    return p.done()

def oblique_case(slope,x):
    s=scalar(slope);x=vector(x,2);C=sp.Matrix([1,0]);B=sp.Matrix([s,1]);M=C.row_join(B)
    E=C*sp.Matrix([[1,-s]]);F=sp.eye(2)-E;P=sp.diag(1,0);Q=sp.eye(2)-P
    p=Packet("沿斜方向拆分與正交拆分","oblique")
    for key,A in [("C",C),("B",B),("combined_basis",M),("coordinates",M.inv()*x),("x",x),
                  ("E",E),("F",F),("P",P),("Q",Q),("oblique_w",E*x),("oblique_z",F*x),
                  ("w",P*x),("z",Q*x),("oblique_cross_inner",C.T*B),("oblique_dot",(E*x).T*(F*x)),
                  ("idempotence_difference",E*E-E),("symmetry_difference",E.T-E),
                  ("sum_difference",E+F-sp.eye(2)),("complementary_product",E*F),
                  ("distance_squares",sp.Matrix([[norm2(x-E*x),norm2(x-P*x)]])),("slope",s)]:
        p.put(key,A)
    p.info(orthogonal=zero(s))
    return p.done()

def four_spaces_case(A,x,y):
    A=mat(A);m,n=A.shape
    if min(m,n)<1:raise ValueError("A須至少有一列與一欄。")
    x=vector(x,n);y=vector(y,m);p=Packet("矩形矩陣的兩對正交空間","four_spaces")
    p.put("A",A);R,N,piv=rref(p,A,"A_reduce");_,L,_=rref(p,A.T,"AT_reduce")
    C=A[:,piv] if piv else sp.zeros(m,0)
    W=R[:len(piv),:].T if piv else sp.zeros(n,0)
    PR,_,_=projection(W);PN,_,_=projection(N);PC,_,_=projection(C);PL,_,_=projection(L)
    for key,M in [("row_basis",W),("null_basis",N),("col_basis",C),("left_null_basis",L),
                  ("P_row",PR),("P_null",PN),("P_col",PC),("P_left_null",PL),
                  ("row_null_dot",W.T*N),("col_left_dot",C.T*L),("AN",A*N),("ATL",A.T*L),
                  ("domain_sum_difference",PR+PN-sp.eye(n)),("codomain_sum_difference",PC+PL-sp.eye(m)),
                  ("x",x),("x_row",PR*x),("x_null",PN*x),("y",y),("y_col",PC*y),("y_left",PL*y),
                  ("dimensions",sp.Matrix([[len(piv),n-len(piv),len(piv),m-len(piv)]]))]:
        p.put(key,M)
    p.info(rows=m,columns=n,rank=len(piv),nullity=n-len(piv),left_nullity=m-len(piv))
    return p.done()

def double_case(generators):
    p=Packet("取兩次正交補回到生成空間","double")
    C,B,P,Q=space_data(p,generators)
    p.put("dimension_path",sp.Matrix([[C.cols,B.cols,C.cols]]))
    p.put("double_basis_in_space",Q*mat(p.data["exact"]["double_basis"]))
    return p.done()

def orthogonal_tail_case(V,k,x):
    V=mat(V);n=V.rows;k=integer(k)
    if n<1 or V.cols!=n or k>n:raise ValueError("V須是方陣，K介於0與N之間。")
    G=V.T*V
    if V.rank()!=n or any(not zero(G[i,j]) for i in range(n) for j in range(n) if i!=j):
        raise ValueError("V的各欄須非零且兩兩正交。")
    C=V[:,:k];B=V[:,k:];P,_,_=projection(C);Q,_,_=projection(B);x=vector(x,n)
    p=Packet("正交基底切成前段與後段","orthogonal_tail")
    for key,M in [("V",V),("gram",G),("C",C),("B",B),("P",P),("Q",Q),
                  ("coordinates",G.inv()*V.T*x),("cross_gram",C.T*B),("sum_difference",P+Q-sp.eye(n))]:
        p.put(key,M)
    split_data(p,C,B,P,Q,x);p.info(ambient_dimension=n,dimension=k,perp_dimension=n-k)
    return p.done()

def gram_schmidt_case(generators,x):
    p=Packet("逐步扣掉舊方向，得到正交基底","gram_schmidt")
    C,B,P,Q=space_data(p,generators);orth=[];records=[]
    for j in range(C.cols):
        v=C[:,j];remainder=v.copy();terms=[]
        for i,q in enumerate(orth):
            coefficient=sp.simplify((q.T*v)[0]/norm2(q));term=coefficient*q
            key="gs_"+str(j)+"_"+str(i)
            p.put(key+"_coefficient",coefficient);p.put(key+"_projection",term);remainder-=term
            terms.append({"onto":i,"coefficient":str(coefficient),"projection_array":key+"_projection"})
        remainder=remainder.applyfunc(sp.simplify);orth.append(remainder)
        p.put("gs_"+str(j)+"_input",v);p.put("gs_"+str(j)+"_remainder",remainder)
        records.append({"column":j,"terms":terms})
    U=join(orth,C.rows);G=U.T*U;UP,_,_=projection(U)
    p.put("orthogonal_basis",U);p.put("orthogonal_gram",G);p.put("orthogonal_P",UP);p.put("projection_difference",UP-P)
    x,w,z=split_data(p,C,B,P,Q,x)
    p.put("orthogonal_coordinates",inverse(G)*U.T*x)
    p.info(gram_schmidt_steps=records)
    return p.done()

def gram_formula_case(C,x):
    C=mat(C);P,G,Gi=projection(C)
    if C.rows<1:raise ValueError("請保留空間的列數。")
    x=vector(x,C.rows);a=Gi*C.T*x;w=C*a;z=x-w;p=Packet("從垂直條件解出投影係數","gram_formula")
    for key,M in [("C",C),("gram",G),("gram_inverse",Gi),("x",x),("rhs",C.T*x),("alpha",a),
                  ("w",w),("z",z),("P",P),("normal_residual",G*a-C.T*x),("orthogonality",C.T*z),
                  ("projection_residual",P*x-w)]:
        p.put(key,M)
    p.info(ambient_dimension=C.rows,dimension=C.cols)
    return p.done()

def repeat_case(generators,x,steps):
    steps=integer(steps);p=Packet("投影一次後會停在哪裡","repeat")
    C,B,P,Q=space_data(p,generators);x,w,z=split_data(p,C,B,P,Q,x)
    traj=[x]
    for _ in range(steps):traj.append(P*traj[-1])
    p.put("trajectory",join(traj,C.rows));p.put("steps",sp.Matrix([list(range(steps+1))]))
    p.put("norm_squares_history",sp.Matrix([[norm2(v) for v in traj]]))
    p.info(steps=steps)
    return p.done()

def self_adjoint_case(generators,x,y):
    p=Packet("用兩個向量看投影的對稱性","self_adjoint")
    C,B,P,Q=space_data(p,generators);x=vector(x,C.rows);y=vector(y,C.rows)
    wx,zx,wy,zy=P*x,Q*x,P*y,Q*y
    table=sp.Matrix([[(wx.T*wy)[0],(wx.T*zy)[0]],[(zx.T*wy)[0],(zx.T*zy)[0]]])
    for key,M in [("x",x),("y",y),("Px",wx),("Qx",zx),("Py",wy),("Qy",zy),("inner_table",table),
                  ("left_inner",(P*x).T*y),("right_inner",x.T*(P*y)),
                  ("adjoint_difference",(P*x).T*y-x.T*(P*y))]:
        p.put(key,M)
    return p.done()

def products_case(generators,x):
    p=Packet("兩個互補投影的乘法與加法","products")
    C,B,P,Q=space_data(p,generators);x,w,z=split_data(p,C,B,P,Q,x)
    for key,M in [("PPx",P*P*x),("QQx",Q*Q*x),("PQx",P*Q*x),("QPx",Q*P*x),("sum_action",(P+Q)*x)]:
        p.put(key,M)
    return p.done()

def block_case(C,B,x):
    C=mat(C);B=mat(B);n=C.rows
    if n<1 or B.rows!=n or C.cols+B.cols!=n:raise ValueError("兩組基底須在同一空間，合計N欄。")
    P,G,Gi=projection(C);Q,H,Hi=projection(B);M=C.row_join(B)
    if M.rank()!=n or not zmat(C.T*B):raise ValueError("兩組基底須互相正交並合成整個空間。")
    block=sp.diag(G,H);blockinv=sp.diag(Gi,Hi);MMi=(M.T*M).inv();Mi=M.inv()
    p=Packet("把兩個投影接成一個分塊公式","block")
    for key,A in [("C",C),("B",B),("gram",G),("perp_gram",H),("P",P),("Q",Q),("M",M),
                  ("M_inverse",Mi),("M_gram",M.T*M),("block_gram",block),("block_gram_inverse",blockinv),
                  ("M_gram_inverse",MMi),("factorized_gram_inverse",Mi*Mi.T),
                  ("cross_gram",C.T*B),("block_difference",M.T*M-block),
                  ("inverse_difference",MMi-blockinv),("block_expression",M*blockinv*M.T),
                  ("sum",P+Q),("identity_difference",M*blockinv*M.T-sp.eye(n))]:
        p.put(key,A)
    split_data(p,C,B,P,Q,x);p.info(ambient_dimension=n,dimension=C.cols,perp_dimension=B.cols)
    return p.done()

def nearest_case(generators,x,offsets):
    p=Packet("離目標最近的空間內向量","nearest")
    C,B,P,Q=space_data(p,generators);x,w,z=split_data(p,C,B,P,Q,x)
    deltas=[vector(v,C.cols) for v in offsets]
    if not deltas:raise ValueError("請至少給一組偏移係數。")
    D=join(deltas,C.cols);points=join([w+C*d for d in deltas],C.rows)
    distances=sp.Matrix([[norm2(x-points[:,i]) for i in range(points.cols)]])
    extra=sp.Matrix([[norm2(C*d) for d in deltas]])
    p.put("offsets",D);p.put("candidates",points);p.put("distance_squares",distances)
    p.put("extra_distance_squares",extra);p.put("minimum_distance_square",norm2(z))
    p.put("distance_identity_residual",distances-extra-sp.ones(1,points.cols)*norm2(z))
    p.info(candidate_count=points.cols)
    return p.done()

def basis_change_case(C,change,x):
    C=mat(C);R=mat(change);k=C.cols
    if R.shape!=(k,k) or R.rank()!=k:raise ValueError("換基底矩陣須為可逆K階方陣。")
    P,G,Gi=projection(C);V=C*R;VP,VG,VGi=projection(V);x=vector(x,C.rows)
    a=Gi*C.T*x;b=VGi*V.T*x;p=Packet("換一組基底，投影的位置不變","basis_change")
    for key,M in [("C",C),("change",R),("V",V),("gram",G),("new_gram",VG),("P",P),("new_P",VP),
                  ("x",x),("old_coordinates",a),("new_coordinates",b),("predicted_new_coordinates",inverse(R)*a),
                  ("w",P*x),("new_w",VP*x),("projection_difference",VP-P),("coordinates_difference",b-inverse(R)*a)]:
        p.put(key,M)
    p.info(ambient_dimension=C.rows,dimension=k)
    return p.done()

def matrix_test_case(E,x):
    E=mat(E)
    if E.rows<1 or E.rows!=E.cols:raise ValueError("請輸入方陣。")
    x=vector(x,E.rows);p=Packet("檢查一個矩陣是否為正交投影","matrix_test")
    p.put("E",E);_,N,piv=rref(p,E,"E_reduce");C=E[:,piv] if piv else sp.zeros(E.rows,0)
    P,_,_=projection(C);idiff=E*E-E;sdiff=E.T-E
    for key,M in [("range_basis",C),("kernel_basis",N),("range_projection",P),("idempotence_difference",idiff),
                  ("symmetry_difference",sdiff),("range_projection_difference",E-P),("range_kernel_gram",C.T*N),
                  ("x",x),("Ex",E*x),("residual",x-E*x),("components_dot",(E*x).T*(x-E*x))]:
        p.put(key,M)
    p.info(idempotent=zmat(idiff),symmetric=zmat(sdiff),orthogonal_projection=zmat(idiff) and zmat(sdiff),
           rank=len(piv),kernel_dimension=N.cols)
    return p.done()

def reflection_case(generators,x,steps):
    steps=integer(steps);p=Packet("保留平行分量，反轉正交分量","reflection")
    C,B,P,Q=space_data(p,generators);x,w,z=split_data(p,C,B,P,Q,x);H=2*P-sp.eye(C.rows)
    seq=[x]
    for _ in range(steps):seq.append(H*seq[-1])
    for key,M in [("H",H),("Hx",H*x),("predicted",w-z),("action_difference",H*x-w+z),
                  ("square_difference",H*H-sp.eye(C.rows)),("orthogonality_difference",H.T*H-sp.eye(C.rows)),
                  ("trajectory",join(seq,C.rows)),("steps",sp.Matrix([list(range(steps+1))])),
                  ("norm_squares_history",sp.Matrix([[norm2(v) for v in seq]]))]:
        p.put(key,M)
    p.info(steps=steps)
    return p.done()

def counts(cases):
    return {"packets":len(cases),"arrays":sum(len(p["exact"]) for p in cases.values()),
            "values":sum(sum(r*c for r,c in p["shapes"].values()) for p in cases.values()),
            "rrefs":sum(len(p["info"]["row_reductions"]) for p in cases.values()),
            "row_operations":sum(sum(len(x["operations"]) for x in p["info"]["row_reductions"].values()) for p in cases.values())}
def save_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def build(seed=100,out=None):
    C=sp.Matrix([[1,0],[1,1],[0,1]]);B=sp.Matrix([1,-1,1]);x=[2,-1,3]
    V=[[1,1,1],[1,-1,-1],[0,2,-1]]
    cases={
        "definition_line":complement_case([[1],[2]],[-2,1]),
        "span_redundant":span_case([[1,0,1,0],[1,1,2,0],[0,1,1,0]],[2,-1,3,4],[1,-1,1]),
        "zero_generators":complement_case([[0],[0],[0]],[1,2,3]),
        "full_space":complement_case(sp.eye(3),[1,2,3]),
        "plane_decomposition":decomposition_case(C,x),
        "unique_shift":uniqueness_case(C,x,[1,1,0]),
        "oblique":oblique_case(1,[2,3]),
        "four_spaces":four_spaces_case([[1,2,0],[0,1,1],[1,3,1],[2,5,1]],x,[1,0,2,-1]),
        "double_plane":double_case(C),
        "tail_basis":orthogonal_tail_case(V,2,x),
        "gram_schmidt":gram_schmidt_case(C,x),
        "gram_solve":gram_formula_case(C,x),
        "repeat":repeat_case(C,x,5),
        "self_adjoint":self_adjoint_case(C,x,[-1,4,2]),
        "products":products_case(C,x),
        "block":block_case(C,B,x),
        "nearest_plane":nearest_case(C,x,[[0,0],[1,0],[-1,1],[2,-1]]),
        "nearest_line":nearest_case([[1],[2]],[3,0],[[-2],[-1],[0],[1],[2]]),
        "change_basis":basis_change_case(C,[[1,2],[0,3]],x),
        "idempotent_oblique":matrix_test_case([[1,2],[0,0]],[1,2]),
        "orthogonal_test":matrix_test_case(sp.Rational(1,5)*sp.Matrix([[1,2],[2,4]]),[3,0]),
        "symmetric_not_idempotent":matrix_test_case([[2,0],[0,0]],[1,2]),
        "reflection":reflection_case([[1],[2]],[3,0],4),
        "rank_zero":four_spaces_case(sp.zeros(2,3),[1,2,3],[-1,2]),
        "rank_full":four_spaces_case([[1,0],[0,1],[1,1]],[2,-1],[1,2,3]),
        "empty_generators":complement_case([[],[],[]],[1,2,3]),
        "single_point_repeat":repeat_case(C,x,0),
        "block_boundary":block_case(sp.zeros(3,0),sp.eye(3),x)}
    rng=random.Random(integer(seed))
    for i in range(4):
        n=i+2;k=1+i%2
        while True:
            S=sp.Matrix(n,k,[rng.randint(-3,3) for _ in range(n*k)])
            if S.rank()==k:break
        xx=[rng.randint(-4,4) for _ in range(n)]
        cases["fresh_decomposition_"+str(i)]=decomposition_case(S,xx)
    result={"lesson_id":LESSON,"seed":int(seed),"field":"real","cases":cases,"counts":counts(cases)}
    if out is not None:save_json(Path(out)/"calculations.json",result)
    return result
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,default=100)
    ap.add_argument("--out",default="experiments/output/"+LESSON+"/main")
    args=ap.parse_args();result=build(args.seed,args.out);print(json.dumps(result["counts"],ensure_ascii=False))
