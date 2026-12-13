"""Exact experiments for Exercise 2.3 (2021).
Save every row operation, its elementary matrix, and all displayed values.
"""
from pathlib import Path
import argparse,json,random
import sympy as sp

LESSON="invertibility-rank-exercises-2021"
WIDE=[[0,2,4,2,0],[0,1,2,0,1],[0,3,6,2,1]]

def q(x):
    if isinstance(x,sp.Basic):return x
    return sp.Rational(str(x))
def mat(x):
    if isinstance(x,sp.MatrixBase):return sp.Matrix(x)
    return sp.Matrix([[q(v) for v in row] for row in x])
def column(x):return sp.Matrix([q(v) for v in x])
def packet(label):return {"label":label,"arrays":{},"exact":{},"shapes":{},"info":{}}
def put(p,name,x):
    if not isinstance(x,sp.MatrixBase):x=sp.Matrix([[q(x)]])
    x=x.applyfunc(sp.simplify)
    p["shapes"][name]=[x.rows,x.cols]
    p["exact"][name]=[[str(x[i,j]) for j in range(x.cols)] for i in range(x.rows)]
    p["arrays"][name]=[[float(sp.N(x[i,j],17)) for j in range(x.cols)] for i in range(x.rows)]
    return x
def get(p,name):
    r,c=p["shapes"][name]
    return sp.Matrix(r,c,[sp.sympify(v) for row in p["exact"][name] for v in row])
def zero(M):return all(sp.simplify(v)==0 for v in M)
def positive_shape(A):
    if min(A.shape)<1:raise ValueError("輸入矩陣至少有一列與一欄。")
def square(A):
    positive_shape(A)
    if A.rows!=A.cols:raise ValueError("此實驗使用方陣。")

def reduction(p,name,A):
    A=mat(A);R=A.copy();P=sp.eye(A.rows);row=0;piv=[];ops=[];states=[];elementaries=[]
    put(p,name+"_initial",A)
    def act(E,kind,**kw):
        nonlocal R,P
        R=E*R;P=E*P;i=len(ops)
        state=f"{name}_step_{i:03d}";element=f"{name}_E_{i:03d}"
        put(p,state,R);put(p,element,E)
        states.append(state);elementaries.append(element);ops.append(dict(kind=kind,**kw))
    for j in range(A.cols):
        pivot=next((i for i in range(row,A.rows) if R[i,j]!=0),None)
        if pivot is None:continue
        if pivot!=row:
            E=sp.eye(A.rows);E.row_swap(row,pivot)
            act(E,"swap",rows=[row,pivot],label=f"R{row+1} ↔ R{pivot+1}")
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
    put(p,name,R);put(p,name+"_left",P);put(p,name+"_residual",P*A-R);put(p,name+"_left_determinant",P.det())
    assert zero(P*A-R) and P.det()!=0
    library_rref,library_piv=A.rref()
    assert R==library_rref and piv==list(library_piv)
    p["info"].setdefault("row_reductions",{})[name]={"pivot_columns":piv,"operations":ops,"state_arrays":states,"elementary_arrays":elementaries,"initial_array":name+"_initial","left_array":name+"_left"}
    return R,piv,P

def kernel_from(R,piv):
    free=[j for j in range(R.cols) if j not in piv];N=sp.zeros(R.cols,len(free))
    for k,j in enumerate(free):
        N[j,k]=1
        for i,pivot in enumerate(piv):N[pivot,k]=-R[i,j]
    return N

def square_system(A,b):
    A=mat(A);b=column(b);square(A)
    if b.rows!=A.rows:raise ValueError("b 的分量數須等於 A 的列數。")
    p=packet("同一個方陣：可逆、核與每個右邊的解")
    put(p,"A",A);put(p,"b",b);R,piv,P=reduction(p,"RREF_A",A);r=len(piv);n=A.rows
    N=kernel_from(R,piv);put(p,"kernel_basis",N);put(p,"kernel_residual",A*N)
    transformed=put(p,"transformed_b",P*b)
    put(p,"augmented",A.row_join(b));put(p,"transformed_augmented",R.row_join(transformed))
    bad=[i for i in range(r,n) if transformed[i]!=0]
    consistent=not bad
    if consistent:
        x=sp.zeros(n,1)
        for i,j in enumerate(piv):x[j]=transformed[i]
        put(p,"particular_solution",x);put(p,"solution_residual",A*x-b)
    else:
        z=P[bad[0],:].T
        put(p,"inconsistency_vector",z);put(p,"left_null_residual",z.T*A);put(p,"inconsistency_value",z.T*b)
    if r==n:
        put(p,"inverse",P);put(p,"left_inverse_product",P*A);put(p,"right_inverse_product",A*P)
    put(p,"determinant",A.det());put(p,"rank_nullity",sp.Matrix([[r,n-r]]))
    flags=[int(A.det()!=0),int(r==n),int(N.cols==0),int(R==sp.eye(n))]
    put(p,"equivalence_flags",sp.Matrix([flags]))
    assert len(set(flags))==1
    p["info"].update(dimension=n,rank=r,nullity=n-r,invertible=r==n,consistent=consistent,unique_solution=consistent and r==n,
                     flag_labels=["det 非零","rank=n","nullity=0","RREF=I"])
    return p

def one_sided(A):
    A=mat(A);positive_shape(A);p=packet("長方形矩陣的一側反矩陣")
    put(p,"A",A);R,piv,P=reduction(p,"RREF_A",A);r=len(piv)
    put(p,"column_gram",A.T*A);put(p,"row_gram",A*A.T)
    if r==A.cols:
        L=(A.T*A).inv()*A.T
        put(p,"left_inverse",L);put(p,"LA",L*A);put(p,"AL",A*L);put(p,"left_residual",L*A-sp.eye(A.cols))
    if r==A.rows:
        B=A.T*(A*A.T).inv()
        put(p,"right_inverse",B);put(p,"AB",A*B);put(p,"BA",B*A);put(p,"right_residual",A*B-sp.eye(A.rows))
    put(p,"rank_shape",sp.Matrix([[A.rows,A.cols,r]]))
    p["info"].update(rows=A.rows,columns=A.cols,rank=r,has_left_inverse=r==A.cols,has_right_inverse=r==A.rows)
    return p

def invertible_change(Q,U):
    Q=mat(Q);U=mat(U);square(Q);positive_shape(U)
    if Q.cols!=U.rows or Q.det()==0:raise ValueError("Q 須可逆，且 Q 的欄數須等於 U 的列數。")
    V=Q*U;p=packet("可逆變換保留每一組相依係數")
    for k,x in [("Q",Q),("Q_inverse",Q.inv()),("U",U),("QU",V),("recovered_U",Q.inv()*V)]:put(p,k,x)
    R,piv,P=reduction(p,"RREF_U",U);S,piv2,P2=reduction(p,"RREF_QU",V)
    N=kernel_from(R,piv);M=kernel_from(S,piv2)
    put(p,"kernel_U",N);put(p,"kernel_QU",M);put(p,"coefficient_kernel_difference",N-M)
    put(p,"U_kernel_residual",U*N);put(p,"QU_kernel_residual",V*N)
    put(p,"rank_profile",sp.Matrix([[len(piv),len(piv2)]]))
    put(p,"rref_difference",R-S);put(p,"recovery_residual",Q.inv()*V-U)
    p["info"].update(rank_U=len(piv),rank_QU=len(piv2),columns=U.cols,independent=len(piv)==U.cols,pivot_columns=piv)
    assert R==S and N==M
    return p

def rank_product(A,B):
    A=mat(A);B=mat(B);positive_shape(A);positive_shape(B)
    if A.cols!=B.rows:raise ValueError("A 的欄數須等於 B 的列數。")
    D=A*B;p=packet("同一個欄位的關係，乘上 A 後繼續成立")
    for k,x in [("A",A),("B",B),("AB",D)]:put(p,k,x)
    R,piv,P=reduction(p,"RREF_B",B);S,piv2,P2=reduction(p,"RREF_AB",D)
    r=len(piv);s=len(piv2);basis=B[:,piv];coeff=R[:r,:]
    put(p,"B_pivot_basis",basis);put(p,"B_column_coefficients",coeff)
    put(p,"B_reconstructed",basis*coeff);put(p,"AB_reconstructed",A*basis*coeff)
    put(p,"B_reconstruction_residual",B-basis*coeff);put(p,"AB_reconstruction_residual",D-A*basis*coeff)
    N=kernel_from(R,piv);M=kernel_from(S,piv2)
    put(p,"kernel_B",N);put(p,"kernel_AB",M);put(p,"old_dependence_after_A",D*N)
    lost=B*M;loss_piv=list(lost.rref()[1]);lost_basis=lost[:,loss_piv]
    put(p,"lost_candidates",lost);put(p,"lost_basis",lost_basis);put(p,"annihilated_lost_basis",A*lost_basis)
    put(p,"rank_profile",sp.Matrix([[r,s,r-s,lost_basis.cols]]))
    put(p,"prefix_ranks",sp.Matrix([[k,int(B[:,:k].rank()),int(D[:,:k].rank())] for k in range(B.cols+1)]))
    put(p,"pivot_flags",sp.Matrix([[int(j in piv),int(j in piv2)] for j in range(B.cols)]))
    p["info"].update(rank_B=r,rank_AB=s,rank_loss=r-s,pivots_B=piv,pivots_AB=piv2,lost_dimension=lost_basis.cols,
                     pivot_subset=set(piv2)<=set(piv),rank_preserved=r==s,
                     nonpivot_columns=[j for j in range(B.cols) if j not in piv])
    assert set(piv2)<=set(piv) and lost_basis.cols==r-s and zero(A*lost_basis)
    return p

def block_diagonal(A,B):
    A=mat(A);B=mat(B);square(A);square(B);M=sp.diag(A,B)
    p=packet("分塊對角矩陣：兩塊各自決定能否反轉")
    for k,x in [("A",A),("B",B),("M",M)]:put(p,k,x)
    RA,pa,PA=reduction(p,"RREF_A",A);RB,pb,PB=reduction(p,"RREF_B",B);RM,pm,PM=reduction(p,"RREF_M",M)
    NA=kernel_from(RA,pa);NB=kernel_from(RB,pb);N=sp.zeros(M.cols,NA.cols+NB.cols)
    N[:A.rows,:NA.cols]=NA;N[A.rows:,NA.cols:]=NB
    put(p,"kernel_A",NA);put(p,"kernel_B",NB);put(p,"block_kernel",N);put(p,"block_kernel_residual",M*N)
    put(p,"rank_profile",sp.Matrix([[len(pa),len(pb),len(pm)]]))
    put(p,"determinants",sp.Matrix([[A.det(),B.det(),M.det(),A.det()*B.det()]]))
    good=len(pm)==M.rows
    if good:
        C=sp.diag(A.inv(),B.inv());put(p,"inverse_A",A.inv());put(p,"inverse_B",B.inv());put(p,"block_inverse",C)
        put(p,"M_times_inverse",M*C);put(p,"inverse_times_M",C*M)
    p["info"].update(block_sizes=[A.rows,B.rows],rank_A=len(pa),rank_B=len(pb),rank_M=len(pm),invertible=good,nullity=N.cols)
    assert len(pm)==len(pa)+len(pb) and M.det()==A.det()*B.det()
    return p

def inverse_columns(A):
    A=mat(A);square(A)
    if A.det()==0:raise ValueError("此格要計算反矩陣，A 須可逆。")
    p=packet("反矩陣的每一欄，各解一個 A x=e_j")
    put(p,"A",A);R,piv,P=reduction(p,"RREF_A",A);n=A.rows
    put(p,"inverse",P);put(p,"augmented_initial",A.row_join(sp.eye(n)));put(p,"augmented_reduced",R.row_join(P))
    for j in range(n):
        e=sp.eye(n)[:,j];x=P[:,j]
        put(p,f"rhs_{j}",e);put(p,f"solution_{j}",x);put(p,f"residual_{j}",A*x-e)
    put(p,"stacked_solutions",sp.Matrix.hstack(*[P[:,j] for j in range(n)]))
    put(p,"all_images",A*P);put(p,"left_product",P*A)
    p["info"].update(dimension=n,rank=len(piv),solution_count=n)
    return p

def cancellation(A,C,parameters):
    A=mat(A);C=mat(C);positive_shape(A);positive_shape(C)
    if C.rows!=A.cols:raise ValueError("C 的列數須等於 A 的欄數。")
    p=packet("輸出相同的兩個矩陣，相差多少個核方向")
    put(p,"A",A);put(p,"C",C);R,piv,P=reduction(p,"RREF_A",A)
    N=kernel_from(R,piv)
    T=sp.zeros(0,C.cols) if N.cols==0 and parameters==[] else mat(parameters)
    if T.shape!=(N.cols,C.cols):raise ValueError("參數矩陣的列數為 nullity(A)，欄數與 C 相同；nullity=0 時填 []。")
    B=C+N*T
    for k,x in [("kernel_basis",N),("parameters",T),("B",B),("difference",B-C),("AB",A*B),("AC",A*C),("output_difference",A*B-A*C)]:put(p,k,x)
    p["info"].update(rank=len(piv),nullity=N.cols,all_left_cancellation=len(piv)==A.cols,same_inputs=B==C,same_outputs=A*B==A*C,
                     dimensions=[A.rows,A.cols,C.cols])
    assert zero(A*(B-C))
    return p

def normal_form(A):
    A=mat(A);positive_shape(A);p=packet("兩輪消去：P A Q^T 只剩 I_r 與零")
    put(p,"A",A);R,piv,P=reduction(p,"RREF_A",A)
    S,piv2,Q=reduction(p,"RREF_RT",R.T);r=len(piv)
    J=sp.zeros(A.rows,A.cols)
    for i in range(r):J[i,i]=1
    for k,x in [("R",R),("RT",R.T),("P",P),("Q",Q),("QT",Q.T),("RREF_transpose",S),("PAQT",P*A*Q.T),("J",J),
                ("P_inverse",P.inv()),("Q_inverse",Q.inv()),("recovered_A",P.inv()*J*Q.T.inv())]:put(p,k,x)
    put(p,"normal_form_residual",P*A*Q.T-J);put(p,"recovery_residual",get(p,"recovered_A")-A)
    put(p,"rank_profile",sp.Matrix([[r,len(piv2),int(A.T.rank())]]))
    put(p,"det_P_Q",sp.Matrix([[P.det(),Q.det()]]))
    p["info"].update(rows=A.rows,columns=A.cols,rank=r,pivots_A=piv,pivots_RT=piv2,P_shape=list(P.shape),Q_shape=list(Q.shape),
                     standard_identity_size=r)
    assert S.T==J and zero(P*A*Q.T-J) and get(p,"recovered_A")==A
    return p

def rref_gram(A):
    A=mat(A);positive_shape(A);p=packet("R^T 的非零欄，就是 R^T R 的主元欄")
    put(p,"A",A);R,piv,P=reduction(p,"RREF_A",A);r=len(piv);G=R.T*R
    H,pg,PG=reduction(p,"RREF_GRAM",G)
    basis=R.T[:,:r];picked=G[:,piv];coeff=R[:r,:]
    selection=sp.zeros(R.cols,R.rows)
    for i,j in enumerate(piv):selection[j,i]=1
    NR=kernel_from(R,piv);NG=kernel_from(H,pg)
    for k,x in [("R",R),("RT",R.T),("G",G),("RT_basis",basis),("G_pivot_basis",picked),("coefficients",coeff),
                ("G_from_RT_basis",basis*coeff),("column_selection",selection),("RT_from_G",G*selection),
                ("kernel_R",NR),("kernel_G",NG),("basis_difference",basis-picked),("kernel_difference",NR-NG),
                ("G_reconstruction_residual",G-basis*coeff),("RT_reconstruction_residual",R.T-G*selection)]:put(p,k,x)
    put(p,"rank_profile",sp.Matrix([[r,len(pg),int(R.T.rank())]]))
    p["info"].update(rows=R.rows,columns=R.cols,rank=r,pivots_R=piv,pivots_G=pg,RT_nonzero_columns=list(range(r)))
    assert basis==picked and NR==NG and piv==pg and G==basis*coeff and R.T==G*selection
    return p

def elementary_factors(A):
    A=mat(A);square(A)
    if A.det()==0:raise ValueError("此格將可逆 A 寫成初等矩陣的乘積。")
    p=packet("把消去步驟反過來，就能組回原矩陣")
    put(p,"A",A);R,piv,P=reduction(p,"RREF_A",A);red=p["info"]["row_reductions"]["RREF_A"]
    product=sp.eye(A.rows);put(p,"reconstruction_0",product)
    for i,key in enumerate(red["elementary_arrays"]):
        E=get(p,key);F=E.inv();put(p,f"factor_{i}",F);product=product*F;put(p,f"reconstruction_{i+1}",product)
    put(p,"factor_product",product);put(p,"reconstruction_residual",product-A)
    put(p,"inverse",P);p["info"].update(factor_count=len(red["operations"]),dimension=A.rows)
    assert product==A
    return p

def inverse_product(A,B):
    A=mat(A);B=mat(B);square(A);square(B)
    if A.shape!=B.shape or A.det()==0 or B.det()==0:raise ValueError("A、B 為同尺寸可逆方陣。")
    p=packet("把串接動作倒回來：反矩陣的次序")
    ai=A.inv();bi=B.inv()
    for k,x in [("A",A),("B",B),("AB",A*B),("A_inverse",ai),("B_inverse",bi),("AB_inverse",(A*B).inv()),
                ("reverse_product",bi*ai),("same_order_product",ai*bi),("correct_residual",(A*B)*(bi*ai)-sp.eye(A.rows)),
                ("same_order_residual",(A*B)*(ai*bi)-sp.eye(A.rows))]:put(p,k,x)
    p["info"].update(dimension=A.rows,same_order_also_works=ai*bi==bi*ai)
    assert (A*B).inv()==bi*ai
    return p

def generated_rank(rows,columns,rank,seed,bound=2):
    vals=[rows,columns,rank,seed,bound]
    if any(int(x)!=x for x in vals):raise ValueError("尺寸、秩、seed、BOUND 使用整數。")
    m,n,r,seed,bound=map(int,vals)
    if min(m,n,bound)<1 or not 0<=r<=min(m,n):raise ValueError("尺寸與 BOUND 為正整數，RANK 在 0 到 min(ROWS,COLUMNS) 之間。")
    rng=random.Random(seed);L=sp.eye(m);H=sp.eye(n);ops=[]
    for side,dim in [("left",m),("right",n)]:
        for j in range(2*dim+1):
            E=sp.eye(dim)
            if dim==1:E[0,0]=rng.choice([-1,1]);record={"kind":"sign","row":0,"factor":str(E[0,0])}
            else:
                a,b=rng.sample(range(dim),2);v=rng.choice([i for i in range(-bound,bound+1) if i])
                E[a,b]=v;record={"kind":"add","target":a,"source":b,"factor":str(v)}
            if side=="left":L=E*L
            else:H=H*E
            ops.append({"side":side,**record})
    J=sp.zeros(m,n)
    for i in range(r):J[i,i]=1
    A=L*J*H;p=normal_form(A);p["label"]="新整數矩陣的指定秩與標準形"
    put(p,"construction_left",L);put(p,"construction_right",H);put(p,"construction_J",J)
    put(p,"construction_residual",A-L*J*H)
    p["info"]["generated"]={"rows":m,"columns":n,"rank":r,"seed":seed,"bound":bound,"operations":ops}
    assert p["info"]["rank"]==r
    return p

def counts(data):
    ps=list(data.get("cases",{}).values())+list(data.get("fresh",{}).values())
    rr=[v for p in ps for v in p["info"].get("row_reductions",{}).values()]
    return dict(packets=len(ps),arrays=sum(len(p["arrays"]) for p in ps),values=sum(r*c for p in ps for r,c in p["shapes"].values()),
                exact_arrays=sum(len(p["exact"]) for p in ps),rrefs=len(rr),row_operations=sum(len(v["operations"]) for v in rr))

def build(seed=73,out=None):
    good=[[2,1],[1,1]];sing=[[1,2],[2,4]];tall=[[1,0],[0,1],[1,1]]
    Aproj=[[1,0,0],[0,1,0]];Q=[[1,2],[0,1]]
    data={"lesson":LESSON,"seed":int(seed),"cases":{
      "invertible":square_system(good,[3,2]),
      "singular_consistent":square_system(sing,[3,6]),
      "singular_inconsistent":square_system(sing,[3,7]),
      "left_inverse":one_sided(tall),
      "right_inverse":one_sided(sp.Matrix(tall).T),
      "change_independent":invertible_change(Q,[[1,1],[0,1]]),
      "change_dependent":invertible_change(Q,[[1,2,3],[1,2,3]]),
      "rank_loss":rank_product(Aproj,[[1,0,1],[0,0,0],[0,1,1]]),
      "rank_preserved":rank_product(Aproj,[[1,0,1],[0,1,1],[0,0,0]]),
      "rank_zero":rank_product([[1,0]],[[0,0],[1,2]]),
      "block_invertible":block_diagonal(good,[[3]]),
      "block_singular":block_diagonal(good,[[0]]),
      "inverse_columns":inverse_columns([[1,1,0],[0,1,1],[1,0,1]]),
      "cancellation_singular":cancellation(sing,[[1,2],[3,4]],[[1,-1]]),
      "cancellation_invertible":cancellation(good,[[1,2],[3,4]],[]),
      "normal_wide":normal_form(WIDE),
      "normal_tall":normal_form(sp.Matrix(WIDE).T),
      "normal_zero":normal_form([[0,0,0],[0,0,0]]),
      "gram":rref_gram(WIDE),
      "gram_zero":rref_gram([[0,0,0],[0,0,0]]),
      "elementary":elementary_factors([[0,1,1],[1,1,0],[1,0,1]]),
      "inverse_product":inverse_product(good,[[1,2],[0,1]])
    },"fresh":{}}
    for i,(m,n,r) in enumerate([(2,3,1),(3,2,2),(3,4,0),(4,4,3),(2,2,2)]):
        data["fresh"][f"generated_{i+1}"]=generated_rank(m,n,r,seed+i)
    data["counts"]=counts(data)
    if out is not None:
        p=Path(out);p.mkdir(parents=True,exist_ok=True);(p/"calculations.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return data
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,default=73);ap.add_argument("--out",default=f"experiments/output/{LESSON}/main")
    args=ap.parse_args();d=build(args.seed,args.out);print(json.dumps({"out":args.out,**d["counts"]},ensure_ascii=False))
