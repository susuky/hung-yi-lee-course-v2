"""Exact, replayable experiments for the reused 2020 midterm review.
Every elimination step and every displayed quantity is saved as rational data.
"""
from pathlib import Path
import argparse,json,random
import sympy as sp

LESSON="linear-algebra-midterm-review-2021"

def q(x):
    y=x if isinstance(x,sp.Basic) else sp.Rational(str(x))
    if y.is_real is False:raise ValueError("本篇使用實數向量。")
    return y
def mat(x):
    if isinstance(x,sp.MatrixBase):return sp.Matrix(x).applyfunc(q)
    if x and all(len(row)==0 for row in x):return sp.zeros(len(x),0)
    return sp.Matrix([[q(v) for v in row] for row in x])
def col(x):return sp.Matrix(len(x),1,[q(v) for v in x])
def packet(label):return {"label":label,"arrays":{},"exact":{},"shapes":{},"info":{}}
def put(p,name,x):
    if not isinstance(x,sp.MatrixBase):x=sp.Matrix([[q(x)]])
    x=x.applyfunc(sp.simplify);p["shapes"][name]=[x.rows,x.cols]
    p["exact"][name]=[[str(x[i,j]) for j in range(x.cols)] for i in range(x.rows)]
    p["arrays"][name]=[[float(sp.N(x[i,j],17)) for j in range(x.cols)] for i in range(x.rows)]
    return x
def get(p,name):
    r,c=p["shapes"][name]
    return sp.Matrix(r,c,[sp.sympify(v) for row in p["exact"][name] for v in row])
def zero(M):return all(sp.simplify(v)==0 for v in M)
def positive(A):
    if min(A.shape)<1:raise ValueError("矩陣至少有一列與一欄。")
def same_rows(A,B):
    if A.rows!=B.rows or A.rows<1:raise ValueError("兩組向量須在同一個正維度的空間。")
def independent(U):
    if U.rows<1 or U.rank()!=U.cols:raise ValueError("這格的輸入欄須線性獨立；空基底請用每列一個空清單。")

def reduction(p,name,A):
    A=mat(A);R=A.copy();P=sp.eye(A.rows);row=0;piv=[];ops=[];states=[];elements=[]
    put(p,name+"_initial",A)
    def act(E,kind,**kw):
        nonlocal R,P
        R=E*R;P=E*P;i=len(ops)
        state=f"{name}_step_{i:03d}";element=f"{name}_E_{i:03d}"
        put(p,state,R);put(p,element,E);states.append(state);elements.append(element)
        ops.append(dict(kind=kind,**kw))
    for j in range(A.cols):
        found=next((i for i in range(row,A.rows) if R[i,j]!=0),None)
        if found is None:continue
        if found!=row:
            E=sp.eye(A.rows);E.row_swap(row,found)
            act(E,"swap",rows=[row,found],label=f"R{row+1} ↔ R{found+1}")
        v=R[row,j]
        if v!=1:
            E=sp.eye(A.rows);E[row,row]=1/v
            act(E,"scale",row=row,factor=str(1/v),label=f"R{row+1} ← ({1/v})R{row+1}")
        for i in range(A.rows):
            if i==row or R[i,j]==0:continue
            v=-R[i,j];E=sp.eye(A.rows);E[i,row]=v
            act(E,"add",target=i,source=row,factor=str(v),label=f"R{i+1} ← R{i+1} + ({v})R{row+1}")
        piv.append(j);row+=1
        if row==A.rows:break
    put(p,name,R);put(p,name+"_left",P);put(p,name+"_residual",P*A-R)
    put(p,name+"_left_determinant",P.det())
    check,cp=A.rref()
    assert R==check and piv==list(cp) and zero(P*A-R) and P.det()!=0
    p["info"].setdefault("row_reductions",{})[name]=dict(pivot_columns=piv,operations=ops,state_arrays=states,
        elementary_arrays=elements,initial_array=name+"_initial",left_array=name+"_left")
    return R,piv,P

def kernel_from(R,piv):
    free=[j for j in range(R.cols) if j not in piv];N=sp.zeros(R.cols,len(free))
    for k,j in enumerate(free):
        N[j,k]=1
        for i,h in enumerate(piv):N[h,k]=-R[i,j]
    return N

def solve_saved(p,prefix,A,b,R,piv,P):
    if b.shape!=(A.rows,1):raise ValueError("目標向量長度須等於矩陣的列數。")
    y=P*b;put(p,prefix+"_transformed_rhs",y)
    put(p,prefix+"_augmented",R.row_join(y))
    bad=[i for i in range(len(piv),A.rows) if y[i]!=0]
    p["info"][prefix+"_consistent"]=not bad
    if bad:
        z=P[bad[0],:].T
        put(p,prefix+"_left_witness",z);put(p,prefix+"_left_zero",z.T*A);put(p,prefix+"_left_rhs",z.T*b)
        return None
    a=sp.zeros(A.cols,1)
    for i,j in enumerate(piv):a[j]=y[i]
    put(p,prefix+"_particular",a);put(p,prefix+"_residual",A*a-b)
    assert zero(A*a-b)
    return a


def space_data(p,prefix,A):
    A=mat(A);positive(A)
    R,piv,P=reduction(p,prefix+"_rref",A)
    C=A[:,piv];Z=R[:len(piv),:].T;N=kernel_from(R,piv)
    RT,pt,PT=reduction(p,prefix+"_transpose_rref",A.T)
    L=kernel_from(RT,pt);F=R[:len(piv),:]
    for k,M in [("matrix",A),("column_basis",C),("row_basis",Z),("null_basis",N),
      ("left_null_basis",L),("factor_coordinates",F),("factor_product",C*F),
      ("factor_residual",C*F-A),("null_residual",A*N),("left_null_residual",L.T*A),
      ("row_null_inner_products",Z.T*N),
      ("dimensions",sp.Matrix([[A.rows,A.cols,len(piv),N.cols,L.cols]]))]:
        put(p,prefix+"_"+k,M)
    p["info"][prefix]=dict(rows=A.rows,columns=A.cols,rank=len(piv),nullity=N.cols,
        left_nullity=L.cols,pivot_columns=piv,injective=len(piv)==A.cols,onto=len(piv)==A.rows)
    assert zero(A*N) and zero(L.T*A) and C*F==A and zero(Z.T*N) and len(piv)==len(pt)
    return R,piv,P

def spaces(A):
    p=packet("同一個矩陣的三個空間");space_data(p,"A",A);return p

def system(A,b,parameters=None):
    A=mat(A);b=col(b);p=packet("列運算、自由變數與通解")
    R,piv,P=space_data(p,"A",A);put(p,"b",b)
    x=solve_saved(p,"solution",A,b,R,piv,P);N=get(p,"A_null_basis")
    if parameters is None: parameters=list(range(1,N.cols+1))
    t=col(parameters)
    if t.rows!=N.cols:raise ValueError("PARAMETERS 的數量要等於自由變數數量。")
    put(p,"parameters",t)
    if x is not None:
        sample=x+N*t
        put(p,"sample_solution",sample);put(p,"sample_output",A*sample)
        put(p,"sample_residual",A*sample-b);assert zero(A*sample-b)
    p["info"]["free_columns"]=[j for j in range(A.cols) if j not in piv]
    p["info"]["solution_kind"]="none" if x is None else ("unique" if N.cols==0 else "infinite")
    return p

def reverse_system(mixing,permutation=(2,1,3,4,5),scales=(1,1,1,1,-1),shift=(0,0,1,0,0),parameters=(2,-1)):
    S=mat(mixing);positive(S)
    if S.shape!=(4,4) or S.det()==0:raise ValueError("MIXING 是可逆的 4×4 矩陣。")
    perm=[int(v)-1 for v in permutation]
    if sorted(perm)!=list(range(5)) or any(int(v)!=v for v in permutation):raise ValueError("PERMUTATION 是 1 到 5 的排列。")
    d=col(scales);s=col(shift);t=col(parameters)
    if d.rows!=5 or s.rows!=5 or t.rows!=2 or any(v==0 for v in d):raise ValueError("SCALES 五個非零值、SHIFT 五個值，PARAMETERS 兩個值。")
    R=sp.Matrix([[1,2,0,0,-1],[0,0,1,0,0],[0,0,0,1,1],[0,0,0,0,0]])
    y=sp.Matrix([-5,-3,2,0]);C=sp.zeros(5)
    for j,i in enumerate(perm):C[i,j]=d[j]
    A=S*R;b=S*y;An=A*C;bn=b+A*s;mid=(R*C).row_join(y+R*s)
    p=packet("從通解反推，再追蹤換欄與右側改動")
    for k,M in [("mixing",S),("mixing_inverse",S.inv()),("original_R",R),("original_rhs",y),
      ("A",A),("b",b),("column_change",C),("shift",s),("new_A",An),("new_b",bn),
      ("common_operations_intermediate",mid),("common_left",S.inv()),
      ("common_operations_residual",S.inv()*An.row_join(bn)-mid)]:put(p,k,M)
    RR,piv,P=reduction(p,"new_R",An)
    xp=solve_saved(p,"new_solution",An,bn,RR,piv,P);N=kernel_from(RR,piv)
    oldN=kernel_from(R,[0,2,3]);oldx=sp.Matrix([-5,0,-3,2,0])
    x=xp+N*t;old=C*x-s
    for k,M in [("old_null_basis",oldN),("old_particular",oldx),("new_null_basis",N),
      ("parameters",t),("new_sample",x),("recovered_old_solution",old),
      ("old_sample_residual",A*old-b),("new_sample_residual",An*x-bn),
      ("new_augmented_RREF",RR.row_join(P*bn))]:put(p,k,M)
    p["info"].update(permutation=[i+1 for i in perm],scales=[str(v) for v in d],
        rank=3,nullity=2,common_intermediate_is_rref=mid==mid.rref()[0],new_free_columns=[j for j in range(5) if j not in piv])
    assert zero(A*old-b) and zero(An*x-bn) and xp is not None
    return p

def parameter_det(family="2018",values=(-5,-4,-2,0,1,2,4,5)):
    c=sp.Symbol("c",real=True)
    if str(family)=="2018":
        A=sp.Matrix([[1,2*c,1-c],[0,3,-1-c],[0,-1-c,3]])
    elif str(family)=="2012":
        A=sp.Matrix([[1,2,3],[0,3,-1],[0,-1,3]])-c*sp.eye(3)
    else:raise ValueError("FAMILY 使用 '2018' 或 '2012'。")
    poly=sp.factor(A.det());roots=sp.solve(poly,c);vs=[q(v) for v in values]
    if not vs:raise ValueError("VALUES 至少一個參數值。")
    p=packet("含參數的行列式與秩")
    put(p,"polynomial_coefficients",sp.Matrix([sp.Poly(poly,c).all_coeffs()]))
    put(p,"roots",sp.Matrix([roots]))
    table=[]
    for i,v in enumerate(vs):
        M=A.subs(c,v);put(p,f"sample_matrix_{i:02d}",M)
        table.append([v,M.det(),M.rank()])
    put(p,"samples",sp.Matrix(table))
    for i,r in enumerate(roots):
        M=A.subs(c,r);R,piv,P=reduction(p,f"root_{i}_rref",M)
        N=kernel_from(R,piv);put(p,f"root_{i}_matrix",M);put(p,f"root_{i}_null_basis",N)
        put(p,f"root_{i}_null_residual",M*N)
    p["info"].update(family=str(family),matrix_expression=[[str(v) for v in row] for row in A.tolist()],
        determinant_expression=str(poly),sample_count=len(vs),roots=[str(v) for v in roots])
    return p

def determinant_case(A):
    A=mat(A);positive(A)
    if A.rows!=A.cols:raise ValueError("行列式使用方陣。")
    p=packet("列運算對行列式留下什麼倍率")
    R,piv,P=reduction(p,"R",A);ops=p["info"]["row_reductions"]["R"]
    multipliers=[get(p,k).det() for k in ops["elementary_arrays"]]
    cumulative=sp.Integer(1);rows=[[0,A.det(),1]]
    for i,(name,d) in enumerate(zip(ops["state_arrays"],multipliers)):
        cumulative*=d;rows.append([i+1,get(p,name).det(),cumulative])
    for k,M in [("A",A),("det_A",A.det()),("det_R",R.det()),("det_P",P.det()),
      ("determinant_history",sp.Matrix(rows)),("row_multiplier_product",cumulative),
      ("determinant_relation_residual",R.det()-P.det()*A.det())]:put(p,k,M)
    assert cumulative==P.det() and R.det()==P.det()*A.det()
    p["info"].update(rank=len(piv),invertible=A.det()!=0,determinants_equal=A.det()==R.det())
    return p

def prescribed_images(U,W):
    U=mat(U);W=mat(W);positive(U);positive(W)
    if U.rows!=U.cols or U.det()==0 or W.cols!=U.cols:raise ValueError("U 是輸入空間的方形基底矩陣，W 的欄數相同。")
    A=W*U.inv();p=packet("已知一組基底的像，找出標準矩陣")
    for k,M in [("U",U),("W",W),("U_inverse",U.inv()),("A",A),("reconstructed_W",A*U),("image_residual",A*U-W)]:put(p,k,M)
    space_data(p,"map",A);assert A*U==W;return p

def composition(A,B,x):
    A=mat(A);B=mat(B);x=col(x);positive(A);positive(B)
    if A.cols!=B.rows or B.cols!=x.rows:raise ValueError("先做 B 再做 A；輸入長度要等於 B 欄數。")
    p=packet("沿著向量走，核對組合映射順序")
    AB=A*B
    for k,M in [("A",A),("B",B),("x",x),("middle",B*x),("output",A*(B*x)),("AB",AB),
      ("direct_output",AB*x),("composition_residual",A*(B*x)-AB*x)]:put(p,k,M)
    space_data(p,"product",AB)
    if B.cols==A.rows:
        put(p,"BA",B*A);space_data(p,"reverse_product",B*A)
    p["info"].update(input_dimension=B.cols,middle_dimension=B.rows,output_dimension=A.rows,
        reverse_product_defined=B.cols==A.rows)
    return p

def inverse_case(A):
    A=mat(A);positive(A)
    if A.rows!=A.cols:raise ValueError("反矩陣題使用方陣。")
    p=packet("把 A 列運算到 I，同步得到反矩陣")
    R,piv,P=reduction(p,"R",A);put(p,"A",A);put(p,"det_A",A.det())
    put(p,"augmented_initial",A.row_join(sp.eye(A.rows)))
    put(p,"augmented_final",R.row_join(P))
    N=kernel_from(R,piv);put(p,"null_basis",N);put(p,"null_residual",A*N)
    p["info"]["invertible"]=len(piv)==A.rows
    if len(piv)==A.rows:
        for k,M in [("inverse",P),("left_product",P*A),("right_product",A*P),
          ("left_residual",P*A-sp.eye(A.rows)),("right_residual",A*P-sp.eye(A.rows))]:put(p,k,M)
        assert P==A.inv()
    return p

def inverse_properties(A,B):
    A=mat(A);B=mat(B);positive(A)
    if A.rows!=A.cols or A.shape!=B.shape or A.det()==0 or B.det()==0:raise ValueError("A、B 為同尺寸可逆方陣。")
    p=packet("和、乘積與純量乘反矩陣")
    C=A*B;D=B.det()*A.inv()
    for k,M in [("A",A),("B",B),("sum",A+B),("product",C),("product_inverse",B.inv()*A.inv()),
      ("scaled_inverse",D),("scaled_inverse_inverse",A/B.det()),
      ("sum_determinant",(A+B).det()),("product_inverse_residual",C*B.inv()*A.inv()-sp.eye(A.rows)),
      ("scaled_inverse_residual",D*(A/B.det())-sp.eye(A.rows))]:put(p,k,M)
    p["info"]["sum_invertible"]=(A+B).det()!=0
    return p

def sum_case(U,W,a,b,scalar=2):
    U=mat(U);W=mat(W);a=col(a);b=col(b);same_rows(U,W);c=q(scalar)
    if a.rows!=U.cols or b.rows!=W.cols:raise ValueError("A_COEFFICIENTS、B_COEFFICIENTS 的長度須等於各生成矩陣欄數。")
    u=U*a;w=W*b;x=u+w;p=packet("子空間和的向量與倍數")
    J=U.row_join(W);R,piv,P=reduction(p,"joined_rref",J)
    for k,M in [("U",U),("W",W),("a",a),("b",b),("u",u),("w",w),("sum",x),
      ("scalar",c),("scaled_sum",c*x),("scaled_u",c*u),("scaled_w",c*w),
      ("closure_residual",c*x-(c*u+c*w)),("sum_basis",J[:,piv])]:put(p,k,M)
    p["info"].update(dimension_U=int(U.rank()),dimension_W=int(W.rank()),dimension_sum=len(piv),
        sum_in_U=U.row_join(x).rank()==U.rank(),sum_in_W=W.row_join(x).rank()==W.rank())
    return p

def independence_case(Q,U,coefficients):
    Q=mat(Q);U=mat(U);a=col(coefficients)
    if Q.rows!=Q.cols or Q.det()==0 or Q.cols!=U.rows or U.cols!=a.rows:raise ValueError("Q 可逆，U 和係數的尺寸須相合。")
    p=packet("可逆變換前後的欄關係")
    V=Q*U;R,piv,P=reduction(p,"U_rref",U);RV,pv,PV=reduction(p,"V_rref",V)
    N=kernel_from(R,piv);NV=kernel_from(RV,pv)
    for k,M in [("Q",Q),("Q_inverse",Q.inv()),("U",U),("V",V),("coefficients",a),
      ("old_combination",U*a),("new_combination",V*a),("recovered_combination",Q.inv()*V*a),
      ("kernel_U",N),("kernel_V",NV),("relation_difference",N-NV)]:put(p,k,M)
    p["info"].update(rank_U=len(piv),rank_V=len(pv),independent=len(piv)==U.cols)
    assert N==NV and Q.inv()*V*a==U*a
    return p

def row_relation_case(A,P):
    A=mat(A);P=mat(P);positive(A)
    if P.shape!=(A.rows,A.rows) or P.det()==0:raise ValueError("P 是列數乘列數的可逆矩陣。")
    R=P*A;p=packet("列關係的係數跟著 P 的轉置改變")
    RA,pa,PA=reduction(p,"A_transpose_rref",A.T)
    RR,pr,PR=reduction(p,"R_transpose_rref",R.T)
    NA=kernel_from(RA,pa);NR=kernel_from(RR,pr);transport=P.T.inv()*NA
    for k,M in [("A",A),("P",P),("R",R),("old_relations",NA),("new_relations",NR),
      ("transported_relations",transport),("transported_zero",R.T*transport),
      ("coefficient_recovery",P.T*transport),("coefficient_residual",P.T*transport-NA)]:put(p,k,M)
    p["info"].update(row_rank=len(pa),row_count=A.rows,all_rows_independent=len(pa)==A.rows,
        same_relation_dimension=NA.cols==NR.cols)
    assert zero(R.T*transport) and P.T*transport==NA
    return p

def product_case(A,B):
    A=mat(A);B=mat(B);positive(A);positive(B)
    if A.cols!=B.rows:raise ValueError("A 的欄數等於 B 的列數。")
    p=packet("乘積的欄組合、包含與秩")
    AB=A*B;RA,pa,PA=space_data(p,"A",A);RB,pb,PB=space_data(p,"B",B)
    RD,pd,PD=space_data(p,"AB",AB)
    C=A[:,pa];coords=RA[:len(pa),:]*B
    for k,M in [("A",A),("B",B),("AB",AB),("product_columns_in_A_basis",coords),
      ("reconstructed_AB",C*coords),("column_residual",C*coords-AB),
      ("ranks",sp.Matrix([[len(pa),len(pb),len(pd)]])),
      ("middle_dimensions",sp.Matrix([[A.cols,B.cols]])),
      ("transpose_product",B.T*A.T),("transpose_difference",(AB).T-B.T*A.T),
      ("rank_bound_gaps",sp.Matrix([[len(pa)-len(pd),len(pb)-len(pd)]]))]:put(p,k,M)
    right_inverse=None
    if len(pb)==B.rows:
        right_inverse=sp.zeros(B.cols,B.rows)
        for j in range(B.rows):
            e=sp.eye(B.rows)[:,j];x=sp.zeros(B.cols,1);y=PB*e
            for i,k in enumerate(pb):x[k]=y[i]
            right_inverse[:,j]=x
        put(p,"B_right_inverse",right_inverse);put(p,"right_inverse_product",B*right_inverse)
        put(p,"recovered_A",AB*right_inverse);put(p,"recovered_A_residual",AB*right_inverse-A)
    p["info"].update(rank_A=len(pa),rank_B=len(pb),rank_AB=len(pd),
       column_spaces_equal=len(pa)==len(pd),B_full_row_rank=len(pb)==B.rows,
       B_square_invertible=B.rows==B.cols and len(pb)==B.rows,bottleneck=A.cols)
    assert zero(C*coords-AB) and len(pd)<=min(len(pa),len(pb))
    if right_inverse is not None:assert B*right_inverse==sp.eye(B.rows) and AB*right_inverse==A
    return p

def coordinate_case(B,x,y,alpha=2,beta=-1):
    B=mat(B);x=col(x);y=col(y);a=q(alpha);b=q(beta);positive(B)
    if B.rows!=B.cols or B.det()==0 or x.rows!=B.rows or y.rows!=B.rows:raise ValueError("B 是方形基底矩陣，兩個向量長度相同。")
    p=packet("用 B 的反矩陣換成座標")
    for k,M in [("B",B),("B_inverse",B.inv()),("x",x),("y",y),("alpha",a),("beta",b),
      ("x_coordinates",B.inv()*x),("y_coordinates",B.inv()*y),("combination",a*x+b*y),
      ("combination_coordinates",B.inv()*(a*x+b*y)),
      ("coordinate_combination",a*B.inv()*x+b*B.inv()*y),
      ("linearity_residual",B.inv()*(a*x+b*y)-(a*B.inv()*x+b*B.inv()*y)),
      ("reconstructed_x",B*(B.inv()*x))]:put(p,k,M)
    return p

def elementary_spaces(A,E1,E2):
    A=mat(A);E1=mat(E1);E2=mat(E2);positive(A)
    if E1.shape!=(A.rows,A.rows) or E2.shape!=(A.cols,A.cols) or E1.det()==0 or E2.det()==0:raise ValueError("左、右變換都須是相合尺寸的可逆矩陣。")
    p=packet("左右乘可逆矩陣，三個空間怎麼走")
    L=E1*A;R=A*E2
    for key,M in [("A",A),("E1",E1),("E2",E2),("left",L),("right",R)]:put(p,key,M)
    for key,M in [("original",A),("left",L),("right",R)]:space_data(p,key,M)
    N=get(p,"original_null_basis");C=get(p,"original_column_basis");Z=get(p,"original_row_basis")
    movedN=E2.inv()*N;movedC=E1*C;movedZ=E2.T*Z
    for k,M in [("transported_right_null_basis",movedN),("right_null_zero",R*movedN),
      ("transported_left_column_basis",movedC),("transported_right_row_basis",movedZ),
      ("left_null_zero",L*N)]:put(p,k,M)
    rank=int(A.rank())
    p["info"].update(column_left_equal=C.row_join(get(p,"left_column_basis")).rank()==rank,
      row_left_equal=Z.row_join(get(p,"left_row_basis")).rank()==rank,
      column_right_equal=C.row_join(get(p,"right_column_basis")).rank()==rank,
      null_right_equal=N.row_join(get(p,"right_null_basis")).rank()==N.cols,
      null_left_equal=N.row_join(get(p,"left_null_basis")).rank()==N.cols)
    assert zero(R*movedN) and zero(L*N) and p["info"]["row_left_equal"] and p["info"]["column_right_equal"] and p["info"]["null_left_equal"]
    return p

def affine_check(A,shift,x,y,alpha=2,beta=-1):
    A=mat(A);d=col(shift);x=col(x);y=col(y);a=q(alpha);b=q(beta);positive(A)
    if d.rows!=A.rows or x.rows!=A.cols or y.rows!=A.cols:raise ValueError("輸入、平移與矩陣尺寸須相合。")
    p=packet("線性映射的兩條規則直接代入")
    f=lambda z:A*z+d
    for k,M in [("A",A),("shift",d),("x",x),("y",y),("alpha",a),("beta",b),
      ("f_zero",d),("f_x",f(x)),("f_y",f(y)),("f_sum",f(x+y)),
      ("additivity_difference",f(x+y)-f(x)-f(y)),("f_scaled_x",f(a*x)),
      ("homogeneity_difference",f(a*x)-a*f(x)),("f_combination",f(a*x+b*y)),
      ("combined_outputs",a*f(x)+b*f(y)),("combination_difference",f(a*x+b*y)-a*f(x)-b*f(y))]:put(p,k,M)
    p["info"]["linear_for_all_inputs"]=zero(d)
    return p

def random_matrix(rng,m,n):
    return sp.Matrix(m,n,lambda i,j:rng.randint(-3,3))

def counts(cases):
    arr=sum(len(p["arrays"]) for p in cases.values())
    vals=sum(sum(r*c for r,c in p["shapes"].values()) for p in cases.values())
    red=sum(len(p["info"].get("row_reductions",{})) for p in cases.values())
    ops=sum(sum(len(v["operations"]) for v in p["info"].get("row_reductions",{}).values()) for p in cases.values())
    return dict(packets=len(cases),arrays=arr,values=vals,exact_arrays=arr,row_reductions=red,row_operations=ops)

def build(seed=96,out=None):
    cases={}
    A13=[[1,2,1,0],[2,4,1,1],[1,2,1,0]]
    A14=[[1,-1,2,1],[-1,1,2,3],[2,-3,2,0],[-3,2,0,3]]
    cases["system_2013"]=system(A13,[0,0,0],[2,-1])
    cases["system_2014"]=system(A14,[2,6,3,9],[2])
    cases["reverse_2015"]=reverse_system([[1,1,0,0],[0,1,1,0],[0,0,1,1],[0,0,0,1]])
    cases["parameter_2018"]=parameter_det("2018")
    cases["parameter_2012"]=parameter_det("2012")
    cases["det_scaled"]=determinant_case([[2,0],[0,2]])
    cases["det_singular"]=determinant_case([[1,2],[2,4]])
    cases["prescribed_2014"]=prescribed_images([[1,2],[0,1]],[[2,1],[3,2],[0,1]])
    A=[[1,1],[1,-3],[4,0]];B=[[1,-1,4],[1,3,0]]
    cases["composition_2015"]=composition(A,B,[1,2,-1])
    cases["composition_counterexample"]=composition([[1,0]],[[1],[0]],[3])
    cases["inverse_2018"]=inverse_case([[1,2,3],[3,4,8],[2,5,6]])
    cases["inverse_linked"]=inverse_case([[1,2,3],[2,5,6],[3,4,8]])
    cases["inverse_singular"]=inverse_case([[1,1,2],[2,1,1],[1,0,-1]])
    cases["inverse_properties"]=inverse_properties([[1,2],[0,1]],[[-1,-2],[0,-1]])
    cases["rowops_2016"]=spaces([[1,3,5,7],[2,4,6,8]])
    cases["sum_axes"]=sum_case([[1],[0]],[[0],[1]],[2],[1],-2)
    cases["independent_2015"]=independence_case([[1,2],[0,1]],[[1,1],[0,1]],[2,-1])
    cases["dependent_preserved"]=independence_case([[1,2],[0,1]],[[1,2,0],[0,0,1]],[2,-1,0])
    cases["row_relations"]=row_relation_case([[1,0],[0,1],[1,1]],[[1,1,0],[0,1,1],[0,0,1]])
    cases["full_column"]=system([[1,0],[0,1],[1,1]],[2,-1,1],[])
    cases["full_column_no_solution"]=system([[1,0],[0,1],[1,1]],[2,-1,2],[])
    cases["full_row"]=system([[1,0,1],[0,1,1]],[2,-1],[3])
    cases["rank_nonzero_rows"]=spaces([[1,2],[2,4],[3,6]])
    cases["product_drop"]=product_case([[1,0],[0,0]],[[0,0],[1,2]])
    cases["product_equal"]=product_case([[1,2],[2,4]],[[1,1],[0,1]])
    cases["product_rectangular"]=product_case([[1,2],[2,4]],[[1,0,1],[0,1,-1]])
    cases["bottleneck"]=product_case([[1,0],[0,1],[1,1]],[[1,2,0,1],[0,1,1,-1]])
    cases["spaces_linked"]=spaces([[1,2,-1,2,1,2],[-1,-2,1,2,3,6],[2,4,-3,2,0,3],[-3,-6,2,0,3,9]])
    cases["coordinates_2016"]=coordinate_case([[1,1],[1,-1]],[3,1],[-1,2],2,-1)
    cases["elementary_2019"]=elementary_spaces([[1,0],[0,0]],[[0,1],[1,0]],[[0,1],[1,0]])
    cases["linear"]=affine_check([[1,2],[-1,1]],[0,0],[1,2],[-1,3],2,-1)
    cases["affine"]=affine_check([[1,2],[-1,1]],[1,-1],[1,2],[-1,3],2,2)
    rng=random.Random(int(seed))
    for i,(m,n,k) in enumerate([(2,3,2),(3,2,4),(4,3,2),(2,2,3)]):
        cases[f"generated_product_{i}"]=product_case(random_matrix(rng,m,n),random_matrix(rng,n,k))
    result=dict(lesson=LESSON,seed=int(seed),cases=cases,counts=counts(cases))
    if out is not None:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        (out/"calculations.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,default=96)
    ap.add_argument("--out",default="experiments/output/"+LESSON+"/main");args=ap.parse_args()
    result=build(args.seed,args.out);print(json.dumps(result["counts"],ensure_ascii=False))
