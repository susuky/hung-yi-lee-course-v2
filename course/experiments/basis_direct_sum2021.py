"""Exact, replayable experiments for bases, direct sums and matrix spaces (2021).
Every elimination step and every displayed quantity is saved as rational data.
"""
from pathlib import Path
import argparse,json,random
import sympy as sp

LESSON="basis-direct-sum-exercises-2021"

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

def basis_test(U,target):
    U=mat(U);x=col(target)
    if U.rows<1:raise ValueError("請給正維度的向量；零支向量可用每列空清單。")
    p=packet("同一個目標，有幾種基底係數")
    put(p,"U",U);put(p,"target",x)
    R,piv,P=reduction(p,"RREF_U",U);N=kernel_from(R,piv)
    put(p,"coefficient_kernel",N);put(p,"kernel_residual",U*N);put(p,"span_basis",U[:,piv])
    a=solve_saved(p,"coordinates",U,x,R,piv,P)
    put(p,"dimension_profile",sp.Matrix([[U.rows,U.cols,len(piv),N.cols]]))
    p["info"].update(ambient_dimension=U.rows,vector_count=U.cols,span_dimension=len(piv),
        independent=len(piv)==U.cols,spans_ambient=len(piv)==U.rows,target_in_span=a is not None,
        unique_coordinates=a is not None and N.cols==0,pivots=piv)
    return p

def basis_change(U,C,old_coordinates):
    U=mat(U);C=mat(C);a=col(old_coordinates);independent(U)
    if C.shape!=(U.cols,U.cols) or a.rows!=U.cols:raise ValueError("C 為 k×k；舊座標有 k 個分量。")
    V=U*C;x=U*a;p=packet("向量沒移動，換一組基底讀座標")
    for k,M in [("U",U),("C",C),("V",V),("old_coordinates",a),("target",x),("det_C",C.det())]:put(p,k,M)
    R,piv,P=reduction(p,"RREF_V",V);N=kernel_from(R,piv)
    put(p,"coefficient_kernel",N);put(p,"new_basis_relation",V-U*C)
    b=solve_saved(p,"new_coordinates",V,x,R,piv,P)
    if b is not None:
        put(p,"new_coordinates",b);put(p,"coordinate_relation_residual",C*b-a);put(p,"reconstructed_target",V*b)
    if C.det()!=0:
        put(p,"C_inverse",C.inv());put(p,"recovered_U",V*C.inv());put(p,"basis_recovery_residual",V*C.inv()-U)
        assert b==C.inv()*a
    put(p,"rank_profile",sp.Matrix([[U.cols,len(piv)]]))
    p["info"].update(dimension=U.cols,invertible_change=C.det()!=0,rank_V=len(piv),
        same_span=len(piv)==U.cols,target_representable=b is not None,unique_coordinates=b is not None and N.cols==0)
    return p

def replacement(U,coefficients,replace_column,old_coordinates):
    U=mat(U);c=col(coefficients);j=int(replace_column)-1
    if int(replace_column)!=replace_column or not 0<=j<U.cols:raise ValueError("REPLACE_COLUMN 從 1 到基底欄數。")
    if c.rows!=U.cols:raise ValueError("替換係數的數量須等於基底欄數。")
    C=sp.eye(U.cols);C[:,j]=c;p=basis_change(U,C,old_coordinates)
    p["label"]="取代一支基底向量，哪個係數決定成敗"
    put(p,"replacement_coefficients",c);put(p,"replacement_vector",U*c);put(p,"deciding_coefficient",c[j])
    put(p,"determinant_difference",C.det()-c[j])
    p["info"].update(replace_column=j+1,replacement_keeps_basis=c[j]!=0)
    assert C.det()==c[j]
    return p

def tail_sums(U,old_coordinates):
    U=mat(U);k=U.cols
    C=sp.Matrix(k,k,lambda i,j:1 if i>=j else 0);p=basis_change(U,C,old_coordinates)
    p["label"]="相鄰尾端總和相減，找回原基底"
    put(p,"tail_sum_coefficients",C);put(p,"difference_coefficients",C.inv())
    return p

def basis_extension(L,S):
    L=mat(L);S=mat(S);same_rows(L,S);independent(L)
    p=packet("先保留 L，再從 S 補齊基底")
    put(p,"L",L);put(p,"S",S)
    RS,ps,PS=reduction(p,"RREF_S",S);J=L.row_join(S)
    R,piv,P=reduction(p,"RREF_joined",J)
    if len(piv)!=len(ps):raise ValueError("L 的每一欄都須在 S 生成的空間裡。")
    basis=J[:,piv];coeff=R[:len(piv),:]
    for k,M in [("joined",J),("extended_basis",basis),("column_coefficients",coeff),
      ("reconstructed_joined",basis*coeff),("reconstruction_residual",basis*coeff-J),
      ("rref_pivot_columns",R[:,piv])]:put(p,k,M)
    ranks=[int(J[:,:k].rank()) for k in range(J.cols+1)]
    put(p,"prefix_ranks",sp.Matrix([[k,r] for k,r in enumerate(ranks)]))
    put(p,"pivot_flags",sp.Matrix([[j,int(j in piv),int(j<L.cols)] for j in range(J.cols)]))
    p["info"].update(ambient_dimension=L.rows,initial_count=L.cols,spanning_count=S.cols,dimension=len(piv),
        pivots=piv,added_from_S=[j-L.cols for j in piv if j>=L.cols],all_L_retained=all(j in piv for j in range(L.cols)),
        selected_original_columns=True)
    assert basis*coeff==J and all(j in piv for j in range(L.cols))
    return p

def image_basis(A,U,coordinates):
    A=mat(A);U=mat(U);a=col(coordinates);positive(A);independent(U)
    if A.cols!=U.rows or a.rows!=U.cols:raise ValueError("A 的輸入維度、U 的列數與座標長度須吻合。")
    p=packet("T 在整個空間或只在 V 上，會不會合併方向")
    V=A*U
    for k,M in [("A",A),("U",U),("images",V),("coordinates",a),("input",U*a),("output",V*a)]:put(p,k,M)
    RA,pa,PA=reduction(p,"RREF_A",A);R,piv,P=reduction(p,"RREF_images",V)
    NA=kernel_from(RA,pa);K=kernel_from(R,piv);lost=U*K
    for k,M in [("kernel_A",NA),("image_coefficient_kernel",K),("lost_directions",lost),
      ("lost_outputs",A*lost),("image_basis",V[:,piv]),("rank_profile",sp.Matrix([[len(pa),U.cols,len(piv),K.cols]]))]:put(p,k,M)
    b=solve_saved(p,"image_coordinates",V,V*a,R,piv,P)
    p["info"].update(global_injective=len(pa)==A.cols,injective_on_V=K.cols==0,
        dimension_V=U.cols,dimension_image=len(piv),lost_dimension=K.cols,image_pivots=piv)
    assert lost.rank()==K.cols and zero(A*lost) and U.cols==len(piv)+K.cols
    return p

def split_spaces(V,W,target,parameters=(-2,-1,0,1,2)):
    V=mat(V);W=mat(W);x=col(target);same_rows(V,W);independent(V);independent(W)
    if x.rows!=V.rows:raise ValueError("目標向量長度須等於環境維度。")
    p=packet("一個向量，拆成 V 與 W 的兩部分")
    J=V.row_join(W);R,piv,P=reduction(p,"RREF_joined",J)
    K=kernel_from(R,piv);I=V*K[:V.cols,:]
    for k,M in [("V",V),("W",W),("target",x),("joined",J),("sum_basis",J[:,piv]),
       ("coefficient_kernel",K),("intersection_basis",I),("intersection_V_coefficients",K[:V.cols,:]),
       ("intersection_W_coefficients",-K[V.cols:,:]),("intersection_difference",I-W*(-K[V.cols:,:])),
       ("dimension_profile",sp.Matrix([[V.cols,W.cols,len(piv),I.cols]]))]:put(p,k,M)
    a=solve_saved(p,"split",J,x,R,piv,P)
    if a is not None:
        cv=a[:V.cols,:];cw=a[V.cols:,:];v=V*cv;w=W*cw
        for k,M in [("V_coordinates",cv),("W_coordinates",cw),("V_component",v),("W_component",w),
             ("component_sum",v+w),("split_residual",v+w-x)]:put(p,k,M)
        ts=[q(t) for t in parameters]
        if not ts:raise ValueError("PARAMETERS 至少放一個實數。")
        h=I[:,0] if I.cols else sp.zeros(V.rows,1)
        put(p,"family_parameters",sp.Matrix([ts]));put(p,"family_V",sp.Matrix.hstack(*[v+t*h for t in ts]))
        put(p,"family_W",sp.Matrix.hstack(*[w-t*h for t in ts]));put(p,"family_sum",sp.Matrix.hstack(*[x for t in ts]))
    full=len(piv)==V.rows;unique=K.cols==0
    if full and unique:
        Cinv=J.inv();PV=V*Cinv[:V.cols,:];PW=W*Cinv[V.cols:,:]
        for k,M in [("joined_inverse",Cinv),("projection_V",PV),("projection_W",PW),
          ("projection_sum",PV+PW),("projection_V_idempotent_residual",PV*PV-PV),
          ("projection_W_idempotent_residual",PW*PW-PW),("projection_cross_residual",PV*PW),
          ("projection_symmetry_difference",PV-PV.T)]:put(p,k,M)
        assert zero(PV*PV-PV) and zero(PW*PW-PW) and PV+PW==sp.eye(V.rows)
    p["info"].update(ambient_dimension=V.rows,dimension_V=V.cols,dimension_W=W.cols,dimension_sum=len(piv),
        dimension_intersection=I.cols,spans_ambient=full,unique_on_sum=unique,target_in_sum=a is not None,
        unique_decomposition=a is not None and unique,direct_sum_of_ambient=full and unique,
        orthogonal_subspaces=zero(V.T*W))
    assert I.rank()==I.cols and V.cols+W.cols==len(piv)+I.cols
    return p

def product_spaces(A,B):
    A=mat(A);B=mat(B);positive(A);positive(B)
    if A.cols!=B.rows:raise ValueError("A 的欄數須等於 B 的列數。")
    p=packet("乘積的欄空間、核與秩一起追")
    AB=A*B
    for k,M in [("A",A),("B",B),("AB",AB)]:put(p,k,M)
    RA,pa,PA=reduction(p,"RREF_A",A);RB,pb,PB=reduction(p,"RREF_B",B);RD,pd,PD=reduction(p,"RREF_AB",AB)
    CA=A[:,pa];CB=B[:,pb];CD=AB[:,pd];NA=kernel_from(RA,pa);NB=kernel_from(RB,pb);ND=kernel_from(RD,pd)
    coeff=RA[:len(pa),:]*B[:,pd]
    lost_candidates=B*ND;RL,pl,PL=reduction(p,"RREF_lost",lost_candidates);lost=lost_candidates[:,pl]
    null_coordinates=(ND.T*ND).inv()*ND.T*NB if ND.cols else sp.zeros(0,NB.cols)
    for k,M in [("column_A",CA),("column_B",CB),("column_AB",CD),("column_AB_in_A_coordinates",coeff),
      ("column_reconstruction",CA*coeff),("column_reconstruction_residual",CA*coeff-CD),
      ("kernel_A",NA),("kernel_B",NB),("kernel_AB",ND),("old_kernel_after_A",AB*NB),
      ("kernel_B_in_AB_coordinates",null_coordinates),("kernel_inclusion_residual",ND*null_coordinates-NB),
      ("lost_candidates",lost_candidates),("lost_basis",lost),("lost_outputs",A*lost),
      ("rank_profile",sp.Matrix([[len(pa),len(pb),len(pd)]])),
      ("nullity_profile",sp.Matrix([[NA.cols,NB.cols,ND.cols]])),
      ("transpose_rank_profile",sp.Matrix([[AB.rank(),AB.T.rank(),(B.T*A.T).rank(),B.T.rank()]])),
      ("middle_span",CB.row_join(NA))]:put(p,k,M)
    p["info"].update(shape_A=list(A.shape),shape_B=list(B.shape),rank_A=len(pa),rank_B=len(pb),rank_AB=len(pd),
       nullity_A=NA.cols,nullity_B=NB.cols,nullity_AB=ND.cols,common_columns_A_AB=A.cols==AB.cols,
       column_spaces_equal=len(pa)==len(pd),kernels_B_AB_equal=NB.cols==ND.cols,
       lost_dimension=lost.cols,rank_loss_from_B=len(pb)-len(pd),
       image_B_plus_kernel_A_full=CB.row_join(NA).rank()==A.cols)
    assert CA*coeff==CD and zero(AB*NB) and ND*null_coordinates==NB and zero(A*lost)
    assert len(pd)<=min(len(pa),len(pb)) and lost.cols==len(pb)-len(pd)
    assert (len(pa)==len(pd))==(CB.row_join(NA).rank()==A.cols)
    return p

def row_null(A,target):
    A=mat(A);x=col(target);positive(A)
    if x.rows!=A.cols:raise ValueError("目標向量的長度是 A 的欄數。")
    p=packet("列空間與核，把輸入分成垂直的兩部分")
    R,piv,P=reduction(p,"RREF_A",A);r=len(piv);Z=R[:r,:].T;N=kernel_from(R,piv);C=Z.row_join(N)
    coefficients=C.inv()*x;ar=coefficients[:r,:];an=coefficients[r:,:];xr=Z*ar;xn=N*an
    PR=Z*(Z.T*Z).inv()*Z.T if r else sp.zeros(A.cols)
    PN=N*(N.T*N).inv()*N.T if N.cols else sp.zeros(A.cols)
    w=P[:r,:].T*ar
    for k,M in [("A",A),("target",x),("row_basis",Z),("null_basis",N),("joined_basis",C),
       ("joined_inverse",C.inv()),("coordinates",coefficients),("row_coordinates",ar),("null_coordinates",an),
       ("row_component",xr),("null_component",xn),("component_sum",xr+xn),("split_residual",xr+xn-x),
       ("cross_inner_products",Z.T*N),("A_null_basis",A*N),("row_as_AT_coefficients",w),
       ("row_as_AT",A.T*w),("projection_row",PR),("projection_null",PN),("projection_sum",PR+PN),
       ("projection_row_idempotent_residual",PR*PR-PR),("projection_cross_residual",PR*PN),
       ("component_dot_product",xr.T*xn),("squared_lengths",sp.Matrix([[x.dot(x),xr.dot(xr),xn.dot(xn)]])),
       ("output_original",A*x),("output_row",A*xr),("output_null",A*xn),
       ("dimension_profile",sp.Matrix([[r,N.cols,A.cols]]))]:put(p,k,M)
    p["info"].update(rows=A.rows,columns=A.cols,rank=r,nullity=N.cols,combined_basis_count=C.cols,
        determinant_combined=str(C.det()),orthogonal=True)
    assert C.det()!=0 and zero(Z.T*N) and xr+xn==x and zero(A*xn) and A.T*w==xr
    assert PR+PN==sp.eye(A.cols) and x.dot(x)==xr.dot(xr)+xn.dot(xn)
    return p

def least_norm(A,b,parameters=(-2,-1,0,1,2)):
    A=mat(A);b=col(b);positive(A)
    p=packet("同一個輸出的全部解，誰的長度最短")
    put(p,"A",A);put(p,"b",b)
    R,piv,P=reduction(p,"RREF_A",A);N=kernel_from(R,piv)
    put(p,"kernel_basis",N);put(p,"kernel_gram",N.T*N)
    x0=solve_saved(p,"solution",A,b,R,piv,P)
    p["info"].update(rank=len(piv),nullity=N.cols,consistent=x0 is not None)
    if x0 is None:return p
    xn=N*(N.T*N).inv()*N.T*x0 if N.cols else sp.zeros(A.cols,1);xmin=x0-xn
    ts=[q(t) for t in parameters]
    if not ts:raise ValueError("PARAMETERS 至少放一個實數。")
    h=N[:,0] if N.cols else sp.zeros(A.cols,1)
    family=sp.Matrix.hstack(*[xmin+t*h for t in ts])
    table=sp.Matrix([[t,(xmin+t*h).dot(xmin+t*h),xmin.dot(xmin),(t*h).dot(t*h)] for t in ts])
    for k,M in [("particular",x0),("removed_null_component",xn),("minimum_solution",xmin),
       ("minimum_residual",A*xmin-b),("minimum_orthogonal",N.T*xmin),
       ("parameters",sp.Matrix([ts])),("family_solutions",family),("family_outputs",A*family),
       ("squared_norm_table",table)]:put(p,k,M)
    assert zero(A*xmin-b) and zero(N.T*xmin)
    assert all(table[i,1]==table[i,2]+table[i,3] for i in range(table.rows))
    return p

def norm_square(vector):
    u=col(vector)
    if u.rows<1:raise ValueError("至少放一個實數分量。")
    p=packet("平方長度為零，逐個分量會發生什麼")
    put(p,"vector",u);put(p,"component_squares",u.applyfunc(lambda x:x*x));put(p,"squared_norm",u.dot(u))
    p["info"].update(dimension=u.rows,is_zero_vector=zero(u),squared_norm_is_zero=u.dot(u)==0)
    assert (u.dot(u)==0)==zero(u)
    return p

def generated_direct_sum(dimension,v_dimension,seed,bound=2):
    values=[dimension,v_dimension,seed,bound]
    if any(int(v)!=v for v in values):raise ValueError("維度、SEED、BOUND 均用整數。")
    n,k,seed,bound=map(int,values)
    if n<1 or not 0<=k<=n or bound<1:raise ValueError("DIMENSION 為正，V_DIMENSION 在 0 到 DIMENSION，BOUND 為正。")
    rng=random.Random(seed);C=sp.eye(n);ops=[]
    for i in range(2*n+1):
        E=sp.eye(n)
        if n==1:
            a=rng.choice([-1,1]);E[0,0]=a;ops.append(dict(kind="scale",row=0,factor=str(a)))
        else:
            a,b=rng.sample(range(n),2);v=rng.choice([j for j in range(-bound,bound+1) if j])
            E[a,b]=v;ops.append(dict(kind="add",target=a,source=b,factor=str(v)))
        C=E*C
    x=sp.Matrix([rng.randint(-3,3) for i in range(n)])
    p=split_spaces(C[:,:k],C[:,k:],list(x));p["label"]="換一組斜的基底，重做唯一分解"
    put(p,"construction_matrix",C);put(p,"construction_determinant",C.det())
    p["info"]["generated"]=dict(dimension=n,v_dimension=k,seed=seed,bound=bound,operations=ops)
    return p

def counts(data):
    ps=list(data.get("cases",{}).values())+list(data.get("fresh",{}).values())
    rr=[v for p in ps for v in p["info"].get("row_reductions",{}).values()]
    return dict(packets=len(ps),arrays=sum(len(p["arrays"]) for p in ps),
      values=sum(r*c for p in ps for r,c in p["shapes"].values()),exact_arrays=sum(len(p["exact"]) for p in ps),
      rrefs=len(rr),row_operations=sum(len(v["operations"]) for v in rr))

def build(seed=75,out=None):
    U=[[1,1],[1,2]];U3=[[1,0,1],[0,1,1],[1,1,0]]
    A=[[1,0,1],[0,1,1]]
    data={"lesson":LESSON,"seed":int(seed),"cases":{
      "basis_unique":basis_test(U,[3,4]),
      "basis_redundant":basis_test([[1,1,2],[1,2,3]],[3,4]),
      "basis_outside":basis_test([[1],[1]],[1,0]),
      "basis_zero":basis_test([[],[]],[0,0]),
      "change_basis":basis_change(U,[[2,1],[1,1]],[2,-1]),
      "replacement":replacement(U,[1,1],1,[2,-1]),
      "replacement_fails":replacement(U,[0,1],1,[2,-1]),
      "tail_sums":tail_sums(U3,[2,-1,3]),
      "extend_plane":basis_extension([[1],[1],[0]],[[1,0,1,2],[0,1,1,1],[1,-1,0,1]]),
      "extend_ambient":basis_extension([[1],[1],[1]],sp.eye(3)),
      "extend_empty":basis_extension([[],[],[]],[[1,2],[0,0],[1,2]]),
      "image_global":image_basis([[1,0],[0,1],[1,1]],U,[2,-1]),
      "image_restriction":image_basis([[1,0,0],[0,1,0]],[[1,0],[0,1],[1,1]],[2,-1]),
      "image_loss":image_basis([[1,0,0],[0,1,0]],[[1,0],[0,0],[0,1]],[2,-1]),
      "direct_oblique":split_spaces([[1],[1]],[[1],[2]],[3,4]),
      "direct_axes":split_spaces([[1],[0]],[[0],[1]],[3,4]),
      "direct_three":split_spaces([[1,0],[0,1],[0,0]],[[1],[1],[1]],[3,2,1]),
      "overlap":split_spaces([[1,0],[0,1],[0,0]],[[0,0],[1,0],[0,1]],[1,2,3]),
      "incomplete_sum":split_spaces([[1],[0],[0]],[[0],[1],[0]],[1,2,3]),
      "product_loss":product_spaces(A,[[1,0,1],[0,-1,-1],[0,1,1]]),
      "product_preserved":product_spaces(A,[[1,0,1],[0,1,1],[0,0,0]]),
      "product_zero":product_spaces([[1,0]],[[0,0],[1,2]]),
      "nullity_square":product_spaces([[1,0],[0,0]],[[0,0],[1,0]]),
      "nullity_rectangular":product_spaces([[1,0]],[[1],[0]]),
      "row_null_one":row_null([[1,2,3],[2,4,6]],[1,0,0]),
      "row_null_two":row_null(A,[3,1,2]),
      "row_null_zero":row_null([[0,0,0],[0,0,0]],[1,2,3]),
      "row_null_full":row_null([[1,1],[0,1]],[3,4]),
      "least_norm":least_norm([[1,1,0],[0,1,1]],[1,2]),
      "least_norm_inconsistent":least_norm([[1,2],[2,4]],[1,3]),
      "norm_square":norm_square([1,-2,"1/2"]),
      "norm_zero":norm_square([0,0,0])
    },"fresh":{}}
    for i,(n,k) in enumerate([(2,1),(3,1),(4,2),(3,0),(3,3)]):
        data["fresh"][f"direct_{i+1}"]=generated_direct_sum(n,k,seed+i)
    data["counts"]=counts(data)
    if out is not None:
        p=Path(out);p.mkdir(parents=True,exist_ok=True)
        (p/"calculations.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return data
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,default=75)
    ap.add_argument("--out",default=f"experiments/output/{LESSON}/main")
    x=ap.parse_args();d=build(x.seed,x.out);print(json.dumps({"out":x.out,**d["counts"]},ensure_ascii=False))
