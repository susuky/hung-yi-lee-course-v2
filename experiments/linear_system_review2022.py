"""Exact editable examples for the 2021 introduction and 2022 linear-system review.
The packet and elementary-row machinery follows the existing lesson modules.
All displayed matrices retain exact entries and original row-operation states.
"""
from pathlib import Path
import json,random
import sympy as sp

LESSON="linear-combination-systems-2021"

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


def solve_data(p,A,b,prefix=""):
    A=mat(A);m,n=A.shape
    if min(m,n)<1:raise ValueError("係數矩陣須至少有一列、一欄。")
    b=vector(b,m);put=lambda k,v:p.put(prefix+k,v)
    put("A",A);put("b",b)
    R,N,piv=rref(p,A,prefix+"A_reduce")
    RA,_,pa=rref(p,A.row_join(b),prefix+"augmented")
    E=mat(p.data["exact"][prefix+"A_reduce_left"])
    c=E*b;r=len(piv);bad=[i for i in range(r,m) if not zero(c[i])]
    consistent=not bad;free=[j for j in range(n) if j not in piv]
    C=A[:,piv] if piv else sp.zeros(m,0)
    coordinates=R[:r,:]
    L=join(A.T.nullspace(),m)
    xp=sp.zeros(n,1) if consistent else sp.zeros(n,0)
    if consistent:
        for i,j in enumerate(piv):xp[j]=RA[i,n]
    certificate=E[bad[0],:].T if bad else sp.zeros(m,0)
    for k,v in [("R",R),("augmented_input",A.row_join(b)),("augmented_rref",RA),
                ("row_transform",E),("transformed_b",c),("reduced_augmented",R.row_join(c)),
                ("null_basis",N),("col_basis",C),("column_coordinates",coordinates),
                ("factorization",C*coordinates),("factorization_difference",C*coordinates-A),
                ("left_null_basis",L),("compatibility",L.T*b),("particular",xp),
                ("particular_residual",A*xp-b*sp.ones(1,xp.cols)),
                ("certificate",certificate),("certificate_on_A",certificate.T*A),
                ("certificate_on_b",certificate.T*b)]:
        put(k,v)
    info={"rows":m,"columns":n,"rank":r,"augmented_rank":len(pa),"nullity":n-r,
          "pivots":piv,"free_columns":free,"consistent":consistent,
          "solution_type":"none" if not consistent else "unique" if not free else "infinite",
          "contradiction_rows":bad}
    p.data["info"].setdefault("systems",{})[prefix or "main"]=info
    if not prefix:p.info(**info)
    assert zmat(A*N) and zmat(C*coordinates-A)
    return A,b,R,N,xp,info

def blackbox_case(U,W,weights):
    U=mat(U);W=mat(W)
    if U.rows!=U.cols or U.det()==0 or W.cols!=U.cols:
        raise ValueError("輸入欄須形成方形基底，輸出欄數須相同。")
    c=vector(weights,U.cols);A=W*U.inv()
    p=Packet("從已知輸入與輸出恢復系統","blackbox")
    for k,v in [("U",U),("W",W),("weights",c),("U_inverse",U.inv()),("A",A),
                ("input",U*c),("output_from_weights",W*c),("output_from_A",A*U*c),
                ("known_output_difference",A*U-W),("combination_difference",A*U*c-W*c)]:
        p.put(k,v)
    p.info(input_dimension=U.rows,output_dimension=W.rows)
    return p.done()

def affine_case(A,offset,u,v,k):
    A=mat(A);b=vector(offset,A.rows);u=vector(u,A.cols);v=vector(v,A.cols);k=scalar(k)
    F=lambda x:A*x+b;p=Packet("檢查固定偏移對兩條線性規則的影響","affine")
    for name,value in [("A",A),("offset",b),("u",u),("v",v),("k",k),("zero_output",b),
        ("Fu",F(u)),("Fv",F(v)),("sum_input",u+v),("sum_output",F(u+v)),
        ("sum_of_outputs",F(u)+F(v)),("addition_difference",F(u+v)-F(u)-F(v)),
        ("scaled_input",k*u),("scaled_output",F(k*u)),("scaled_original_output",k*F(u)),
        ("scaling_difference",F(k*u)-k*F(u))]:p.put(name,value)
    p.info(linear=zmat(b))
    return p.done()

def square_case(x,y,k):
    x,y,k=map(scalar,(x,y,k));p=Packet("用具體數字檢查平方映射","square")
    for name,value in [("x",x),("y",y),("k",k),("square_x",x*x),
        ("scale_actual",(k*x)**2),("scale_required",k*x*x),
        ("scale_difference",(k*x)**2-k*x*x),("add_actual",(x+y)**2),
        ("add_required",x*x+y*y),("add_difference",2*x*y)]:
        p.put(name,value)
    points=sp.Matrix([[sp.Rational(i,10) for i in range(-30,31)]])
    p.put("grid",points);p.put("square_curve",points.applyfunc(lambda z:z*z))
    p.put("linear_comparison",points.applyfunc(lambda z:z))
    return p.done()

def transpose_case(A,B,k):
    A,B=mat(A),mat(B);k=scalar(k)
    if A.shape!=B.shape:raise ValueError("A、B 的列數與欄數須一致。")
    p=Packet("矩陣轉置保留兩條線性規則","transpose")
    for name,value in [("A",A),("B",B),("k",k),("A_transpose",A.T),("B_transpose",B.T),
        ("sum",A+B),("sum_transpose",(A+B).T),("sum_of_transposes",A.T+B.T),
        ("scaled_input",k*A),("scaled_transpose",(k*A).T),("scaled_output",k*A.T),
        ("addition_difference",(A+B).T-A.T-B.T),("scaling_difference",(k*A).T-k*A.T)]:
        p.put(name,value)
    p.info(input_shape=list(A.shape),output_shape=list(A.T.shape))
    return p.done()

def calculus_case(f_coefficients,g_coefficients,alpha,beta,a,b):
    fs=[scalar(v) for v in f_coefficients];gs=[scalar(v) for v in g_coefficients]
    if not fs or not gs:raise ValueError("請保留常數項；零多項式可填 [0]。")
    n=max(2,len(fs),len(gs));f=sp.Matrix(fs+[0]*(n-len(fs)));g=sp.Matrix(gs+[0]*(n-len(gs)))
    alpha,beta,a,b=map(scalar,(alpha,beta,a,b));h=alpha*f+beta*g
    D=sp.zeros(n-1,n)
    for j in range(1,n):D[j-1,j]=j
    J=sp.Matrix([[(b**(j+1)-a**(j+1))/sp.Integer(j+1) for j in range(n)]])
    p=Packet("把微分與定積分寫成係數運算","calculus")
    for key,value in [("f_coefficients",f),("g_coefficients",g),("combined_coefficients",h),
        ("alpha",alpha),("beta",beta),("bounds",sp.Matrix([[a,b]])),("D",D),("integral_row",J),
        ("Df",D*f),("Dg",D*g),("Dh",D*h),("derivative_difference",D*h-alpha*D*f-beta*D*g),
        ("integrals",sp.Matrix([[(J*f)[0],(J*g)[0],(J*h)[0]]])),
        ("integral_difference",J*h-alpha*J*f-beta*J*g)]:p.put(key,value)
    lo=min(a,b,-1);hi=max(a,b,1)
    xs=[lo+(hi-lo)*sp.Rational(i,80) for i in range(81)]
    evaluate=lambda coeff:[sum(coeff[j]*x**j for j in range(len(coeff))) for x in xs]
    p.put("x_grid",sp.Matrix([xs]));p.put("function_values",sp.Matrix([evaluate(f),evaluate(g),evaluate(h)]))
    p.put("derivative_values",sp.Matrix([evaluate(D*f),evaluate(D*g),evaluate(D*h)]))
    p.info(degree_bound=n-1)
    return p.done()

def combination_case(A,weights):
    A=mat(A);x=vector(weights,A.cols);p=Packet("同一個乘積，按列或按欄計算","combination")
    contributions=A*sp.diag(*list(x)) if A.cols else sp.zeros(A.rows,0)
    for key,value in [("A",A),("weights",x),("column_contributions",contributions),
        ("output",A*x),("sum_of_columns",contributions*sp.ones(A.cols,1)),
        ("difference",contributions*sp.ones(A.cols,1)-A*x)]:p.put(key,value)
    p.info(rows=A.rows,columns=A.cols)
    return p.done()

def system_case(A,b,parameters=None):
    p=Packet("列出解的類型與完整參數式","system");A,b,R,N,xp,info=solve_data(p,A,b)
    if info["consistent"]:
        t=sp.zeros(N.cols,1) if parameters is None else vector(parameters,N.cols)
        x=xp+N*t;p.put("parameters",t);p.put("sample",x);p.put("sample_output",A*x);p.put("sample_residual",A*x-b)
    else:
        p.put("parameters",sp.zeros(N.cols,0));p.put("sample",sp.zeros(A.cols,0))
        p.put("sample_output",sp.zeros(A.rows,0));p.put("sample_residual",sp.zeros(A.rows,0))
    return p.done()

def family_case(A,b,parameter_rows):
    p=Packet("沿自由方向移動，原方程的輸出保持不變","family");A,b,R,N,xp,info=solve_data(p,A,b)
    if not info["consistent"]:raise ValueError("這格畫有解時的參數族；請選相容的右側。")
    T=mat(parameter_rows).T
    if T.rows!=N.cols or T.cols<1:raise ValueError("每一組參數的個數須等於自由欄數，並至少提供一組。")
    X=xp*sp.ones(1,T.cols)+N*T;Y=A*X
    for key,value in [("parameters",T),("solutions",X),("outputs",Y),("residuals",Y-b*sp.ones(1,T.cols))]:
        p.put(key,value)
    p.info(sample_count=T.cols)
    return p.done()

def elementary_case(A,b,operations):
    A=mat(A);b=vector(b,A.rows);original=A.row_join(b);R=original.copy();Etotal=sp.eye(A.rows)
    p=Packet("整列一起更新，也能逐步改回去","elementary")
    p.put("A",A);p.put("b",b);p.put("initial",original);states=["initial"];ops=[]
    for idx,op in enumerate(operations,1):
        E=sp.eye(A.rows);kind=op["kind"]
        if kind=="swap":
            i,j=[integer(v) for v in op["rows"]]
            if max(i,j)>=A.rows:raise ValueError("列索引超出範圍。")
            E.row_swap(i,j)
        elif kind=="scale":
            i=integer(op["row"]);c=scalar(op["factor"])
            if i>=A.rows or c==0:raise ValueError("列縮放需要有效列索引與非零倍數。")
            E[i,i]=c
        elif kind=="add":
            i=integer(op["target"]);j=integer(op["source"]);c=scalar(op["factor"])
            if max(i,j)>=A.rows or i==j:raise ValueError("請使用不同的有效來源列與目標列。")
            E[i,j]=c
        else:raise ValueError("列運算名稱須是 swap、scale 或 add。")
        R=E*R;Etotal=E*Etotal
        p.put(f"E{idx}",E);p.put(f"state{idx}",R);states.append(f"state{idx}");ops.append(op)
    for key,value in [("final",R),("left",Etotal),("left_inverse",Etotal.inv()),
                      ("recovered",Etotal.inv()*R),("difference",Etotal*original-R)]:
        p.put(key,value)
    solve_data(p,A,b,"original_");solve_data(p,R[:,:A.cols],R[:,A.cols],"final_")
    p.info(operations=ops,state_arrays=states)
    return p.done()

def form_case(M):
    M=mat(M);p=Packet("依零列、領頭位置與主元欄辨認形狀","form");p.put("M",M)
    leading=[next((j for j in range(M.cols) if not zero(M[i,j])),None) for i in range(M.rows)]
    non=[j for j in leading if j is not None]
    bottom=leading==non+[None]*(M.rows-len(non));increasing=all(a<b for a,b in zip(non,non[1:]))
    standard=all(M[i,j]==1 and all(M[k,j]==0 for k in range(M.rows) if k!=i) for i,j in enumerate(leading) if j is not None)
    R,N,piv=rref(p,M,"form_reduce");p.put("R",R)
    p.info(leading_columns=leading,zero_rows_bottom=bottom,leading_increasing=increasing,
           leading_standard=standard,is_ref=bottom and increasing,is_rref=bottom and increasing and standard)
    return p.done()

def correspondence_case(A):
    A=mat(A);p=Packet("從 RREF 的係數回到原矩陣的欄","correspondence")
    p.put("A",A);R,N,piv=rref(p,A,"A_reduce");r=len(piv)
    C=A[:,piv] if piv else sp.zeros(A.rows,0);Q=R[:r,:]
    for key,value in [("R",R),("C",C),("coordinates",Q),("reconstructed",C*Q),
        ("difference",C*Q-A),("null_basis",N),("kernel_on_A",A*N),("kernel_on_R",R*N),
        ("R_pivot_basis",R[:,piv] if piv else sp.zeros(A.rows,0))]:p.put(key,value)
    p.info(rows=A.rows,columns=A.cols,rank=r,nullity=A.cols-r,pivots=piv,
           nonpivot_columns=[j for j in range(A.cols) if j not in piv])
    return p.done()

def preserve_case(A,E,coefficients):
    A,E=mat(A),mat(E)
    if E.shape!=(A.rows,A.rows) or E.det()==0:raise ValueError("E 須是與列數相符的可逆方陣。")
    z=vector(coefficients,A.cols);B=E*A;p=Packet("可逆列運算保留相同係數的欄關係","preserve")
    R,N,piv=rref(p,A,"before");S,NN,pp=rref(p,B,"after")
    for key,value in [("A",A),("E",E),("E_inverse",E.inv()),("B",B),("coefficients",z),
        ("before_combination",A*z),("after_combination",B*z),("recover_combination",E.inv()*B*z),
        ("combination_difference",B*z-E*A*z),("rref_difference",R-S),
        ("before_kernel",N),("after_kernel",NN),("kernel_difference",N-NN)]:
        p.put(key,value)
    p.info(rank=len(piv),zero_relation=zmat(A*z))
    return p.done()

def separator_case(M):
    M=mat(M)
    if M.rows<1 or M.cols<2:raise ValueError("請提供至少兩欄，最後一欄可改讀為右側。")
    p=Packet("同一張數字表，改變欄位用途","separator");p.put("M",M)
    R,N,piv=rref(p,M,"all_columns");p.put("all_columns_R",R);p.put("all_columns_N",N)
    A,b,Rc,Nc,xp,info=solve_data(p,M[:,:-1],M[:,-1],"rhs_")
    p.info(all_columns_count=M.cols,all_columns_rank=len(piv),all_columns_nullity=N.cols,
           rhs_variables=M.cols-1,rhs_solution_type=info["solution_type"],rhs_nullity=info["nullity"])
    return p.done()

def reachable_case(A,b,direction,deltas):
    A=mat(A);b=vector(b,A.rows);v=vector(direction,A.rows);ds=[scalar(d) for d in deltas]
    if not ds:raise ValueError("請至少選一個右側偏移。")
    p=Packet("移動右側，觀察何時出現矛盾","reachable")
    R,N,piv=rref(p,A,"A_reduce");L=join(A.T.nullspace(),A.rows);B=join([b+d*v for d in ds],A.rows)
    compatible=L.T*B
    for key,value in [("A",A),("b",b),("direction",v),("deltas",sp.Matrix([ds])),
        ("targets",B),("left_null_basis",L),("compatibility",compatible),("null_basis",N)]:p.put(key,value)
    flags=[zmat(compatible[:,j]) for j in range(B.cols)]
    p.put("consistent_flags",sp.Matrix([[int(v) for v in flags]]))
    p.info(rank=len(piv),nullity=N.cols,consistent=flags,
           solution_types=[("unique" if N.cols==0 else "infinite") if v else "none" for v in flags])
    return p.done()

def transition_case(k_values,c_values):
    ks=[scalar(x) for x in k_values];cs=[scalar(x) for x in c_values]
    if not ks or not cs:raise ValueError("兩組參數都至少要有一個值。")
    p=Packet("改一個係數與一個右側，看三種解切換","transition")
    types=sp.zeros(len(ks),len(cs));samples=[];pairs=[]
    for i,k in enumerate(ks):
        for j,c in enumerate(cs):
            pairs.append([k,c])
            if k==4:
                types[i,j]=2 if c==6 else 0;samples.append([3,0] if c==6 else [0,0])
            else:
                types[i,j]=1;x2=(c-6)/(k-4);samples.append([3-2*x2,x2])
    for key,value in [("k_values",sp.Matrix([ks])),("c_values",sp.Matrix([cs])),
                      ("types",types),("parameter_pairs",sp.Matrix(pairs)),("samples",sp.Matrix(samples).T)]:
        p.put(key,value)
    p.info(type_codes={"0":"none","1":"unique","2":"infinite"},sample_zero_for_inconsistent=True)
    return p.done()

def generated_case(seed,m,n,rank,consistent=True):
    seed=integer(seed);m=integer(m,1);n=integer(n,1);rank=integer(rank)
    if rank>min(m,n) or (not consistent and rank==m):raise ValueError("rank 須在尺寸範圍內；無解題還需一條非主元列。")
    rng=random.Random(seed);R=sp.zeros(m,n)
    for i in range(rank):
        R[i,i]=1
        for j in range(rank,n):R[i,j]=rng.randint(-3,3)
    c=sp.zeros(m,1)
    for i in range(rank):c[i]=rng.randint(-4,4)
    if not consistent:c[rank]=rng.choice([-2,-1,1,2])
    E=sp.eye(m)
    for k in range(2*m+3):
        F=sp.eye(m)
        if m==1:F[0,0]=rng.choice([-2,-1,1,2])
        else:
            i,j=rng.sample(range(m),2)
            if k%3==0:F.row_swap(i,j)
            else:F[i,j]=rng.choice([-2,-1,1,2])
        E=F*E
    p=Packet("先決定解的形狀，再打亂成新題","generated")
    A=E*R;b=E*c;solve_data(p,A,b)
    for key,value in [("known_R",R),("known_transformed_b",c),("scramble",E),
        ("scramble_inverse",E.inv()),("known_R_difference",mat(p.data["exact"]["R"])-R)]:
        p.put(key,value)
    p.info(seed=seed,requested_rank=rank,requested_consistent=bool(consistent))
    return p.done()

SOURCE_A=[[1,2,-1,2,1,2],[-1,-2,1,2,3,6],[2,4,-3,2,0,3],[-3,-6,2,0,3,9]]
FIVE_A=[[1,-3,0,2,0],[0,0,1,6,0],[0,0,0,0,1],[0,0,0,0,0]]
FIVE_B=[7,9,2,0]
DEPENDENT_A=[[6,1,7],[3,8,11],[3,3,6]]
DEPENDENT_B=[14,22,12]
SMALL_OPS=[{"kind":"add","target":1,"source":0,"factor":"-3"},
           {"kind":"scale","row":1,"factor":"1/10"},{"kind":"add","target":0,"source":1,"factor":"3"}]

def build(seed=109):
    cases={}
    cases["blackbox"]=blackbox_case([[1,5],[2,6]],[[3,7],[4,8],[5,9]],[1,1])
    cases["affine"]=affine_case([[2,1],[-1,3]],[1,-2],[1,2],[-2,1],3)
    cases["square"]=square_case(1,1,2)
    cases["transpose"]=transpose_case([[6,9],[8,0],[9,2]],[[1,4],[2,5],[3,6]],2)
    cases["calculus"]=calculus_case([0,0,1],[0,3],2,-1,0,2)
    cases["combination"]=combination_case([[1,2,3],[4,5,6]],[1,2,3])
    cases["dependent"]=system_case(DEPENDENT_A,DEPENDENT_B,[1])
    cases["unique"]=system_case([[1,-3],[3,1]],[0,10])
    cases["tall_unique"]=system_case([[1,0],[0,1],[1,1]],[2,3,5])
    cases["inconsistent"]=system_case([[1,0],[0,1],[1,1]],[2,3,6])
    cases["five_variables"]=system_case(FIVE_A,FIVE_B,[1,2])
    cases["five_family"]=family_case(FIVE_A,FIVE_B,[[s,t] for s in [-1,0,1] for t in [-1,0,1]])
    cases["zero"]=system_case([[0,0],[0,0]],[0,0],[2,-1])
    cases["zero_inconsistent"]=system_case([[0,0],[0,0]],[0,1])
    cases["elementary"]=elementary_case([[1,-3],[3,1]],[0,10],SMALL_OPS)
    cases["ref"]=form_case([[1,7,2,-3,9,4],[0,0,1,4,6,8],[0,0,0,2,3,5],[0,0,0,0,0,0],[0,0,0,0,0,0]])
    cases["not_ref"]=form_case([[1,0,0,6,3,0],[0,0,1,5,7,0],[0,1,0,2,4,0],[0,0,0,0,0,1]])
    cases["rref"]=form_case(mat(FIVE_A).row_join(mat(FIVE_B)))
    cases["correspondence"]=correspondence_case(SOURCE_A)
    cases["preserve"]=preserve_case(SOURCE_A,[[1,0,0,0],[2,1,0,0],[0,-1,1,0],[0,0,3,1]],[5,0,3,-2,0,1])
    cases["separator"]=separator_case(SOURCE_A)
    cases["reachable"]=reachable_case(DEPENDENT_A,DEPENDENT_B,[0,0,1],[-2,-1,0,1,2])
    cases["transition"]=transition_case([2,3,4,5,6],[4,5,6,7,8])
    cases["generated_free"]=generated_case(seed,4,6,3,True)
    cases["generated_none"]=generated_case(seed+1,4,5,2,False)
    cases["generated_unique"]=generated_case(seed+2,4,3,3,True)
    cases["generated_zero"]=generated_case(seed+3,2,3,0,True)
    return cases

def statistics(cases):
    return {"packets":len(cases),"arrays":sum(len(p["arrays"]) for p in cases.values()),
            "values":sum(s[0]*s[1] for p in cases.values() for s in p["shapes"].values()),
            "exact_arrays":sum(len(p["exact"]) for p in cases.values()),
            "rref_count":sum(len(p["info"].get("row_reductions",{})) for p in cases.values()),
            "row_operations":sum(len(r["operations"]) for p in cases.values() for r in p["info"].get("row_reductions",{}).values())}

def save_bundle(cases,out,seed=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    result={"lesson":LESSON,"seed":seed,"packets":cases,"statistics":statistics(cases)}
    (out/"calculations.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    import numpy as np
    arrays={name+"__"+key:np.array(value,float).reshape(p["shapes"][key])
            for name,p in cases.items() for key,value in p["arrays"].items()}
    np.savez_compressed(out/"arrays.npz",**arrays)
    return result

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--out",default="experiments/output/linear-system-review2022/main")
    parser.add_argument("--seed",type=int,default=109);args=parser.parse_args()
    result=save_bundle(build(args.seed),args.out,args.seed);print(json.dumps(result["statistics"]),flush=True)
