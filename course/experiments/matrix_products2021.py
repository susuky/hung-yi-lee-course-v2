"""Exact experiments for Exercise 2.1 (2021).
Every packet saves rational/algebraic values and every row operation used by Q62.
"""
from pathlib import Path
import argparse,json,random
import sympy as sp

LESSON="matrix-products-exercises-2021"
SOURCE_A=[[1,-1,2,-1],[-2,1,-1,3],[-1,-1,4,3],[-5,3,-4,7]]

def q(x):
    if isinstance(x,sp.Basic): return x
    return sp.Rational(str(x))

def mat(x):
    if isinstance(x,sp.MatrixBase): return sp.Matrix(x)
    return sp.Matrix([[q(v) for v in row] for row in x])

def col(x): return sp.Matrix([q(v) for v in x])

def packet(label):
    return {"label":label,"arrays":{},"exact":{},"shapes":{},"info":{}}

def put(p,name,x):
    if not isinstance(x,sp.MatrixBase): x=sp.Matrix([[q(x)]])
    x=x.applyfunc(sp.simplify)
    p["shapes"][name]=[x.rows,x.cols]
    p["exact"][name]=[[str(x[i,j]) for j in range(x.cols)] for i in range(x.rows)]
    p["arrays"][name]=[[float(sp.N(x[i,j],17)) for j in range(x.cols)] for i in range(x.rows)]
    return x

def get(p,name):
    r,c=p["shapes"][name]
    return sp.Matrix(r,c,[sp.sympify(x) for row in p["exact"][name] for x in row])

def zero(x):return all(sp.simplify(v)==0 for v in x)

def rank(x):return int(x.rank())

def reduction(p,name,A):
    R=sp.Matrix(A);ops=[];states=[];piv=[];row=0
    put(p,name+"_initial",R)
    def save(kind,**kw):
        key=f"{name}_step_{len(ops):03}"
        put(p,key,R);states.append(key);ops.append(dict(kind=kind,**kw))
    for j in range(R.cols):
        pivot=next((i for i in range(row,R.rows) if R[i,j]!=0),None)
        if pivot is None:continue
        if pivot!=row:
            R.row_swap(row,pivot)
            save("swap",rows=[row,pivot],label=f"R{row+1} ↔ R{pivot+1}")
        a=R[row,j]
        if a!=1:
            R.row_op(row,lambda v,k:v/a)
            save("scale",row=row,factor=str(1/a),label=f"R{row+1} ← ({1/a})R{row+1}")
        for i in range(R.rows):
            if i==row or R[i,j]==0:continue
            a=R[i,j];R.row_op(i,lambda v,k:v-a*R[row,k])
            save("add",target=i,source=row,factor=str(-a),label=f"R{i+1} ← R{i+1} + ({-a})R{row+1}")
        piv.append(j);row+=1
        if row==R.rows:break
    put(p,name,R)
    p["info"].setdefault("row_reductions",{})[name]={"pivot_columns":piv,"operations":ops,"state_arrays":states}
    return R,piv

def kernel(p,name,A):
    R,piv=reduction(p,name+"_rref",A)
    free=[j for j in range(A.cols) if j not in piv]
    N=sp.zeros(A.cols,len(free))
    for k,j in enumerate(free):
        N[j,k]=1
        for i,pivot in enumerate(piv):N[pivot,k]=-R[i,j]
    put(p,name+"_basis",N);put(p,name+"_residual",A*N)
    p["info"][name]={"rank":len(piv),"nullity":len(free),"free_columns":free}
    return N

def product(A,B,label="逐項矩陣乘法"):
    A=mat(A);B=mat(B)
    if A.cols!=B.rows:raise ValueError("A 的欄數須等於 B 的列數。")
    p=packet(label);put(p,"A",A);put(p,"B",B);C=put(p,"AB",A*B)
    terms=sp.Matrix(A.rows*B.cols,A.cols,lambda t,k:A[t//B.cols,k]*B[k,t%B.cols])
    cumulative=sp.Matrix(terms.rows,terms.cols,lambda i,j:sum(terms[i,k] for k in range(j+1)))
    put(p,"entry_terms",terms);put(p,"entry_partial_sums",cumulative)
    put(p,"column_reconstruction",sp.Matrix.hstack(*[A*B[:,j] for j in range(B.cols)]))
    put(p,"column_residual",C-get(p,"column_reconstruction"))
    put(p,"rank_profile",sp.Matrix([[rank(A),rank(B),rank(C)]]))
    p["info"].update(dimensions=[A.rows,A.cols,B.cols],entry_order="row-major pairs (i,j), each row lists k=0,...,inner-1",rank_bound=rank(C)<=min(rank(A),rank(B)))
    return p

def composition(A,B,V):
    A=mat(A);B=mat(B);V=mat(V)
    if A.shape!=(2,2) or B.shape!=(2,2) or V.rows!=2:raise ValueError("A、B 為 2×2；V 每欄是一個二維輸入。")
    p=product(A,B,"先 A 後 B，與先 B 後 A")
    put(p,"A",A);put(p,"B",B);put(p,"AB",A*B);put(p,"BA",B*A)
    put(p,"V",V);put(p,"AV",A*V);put(p,"BAV",B*A*V);put(p,"BV",B*V);put(p,"ABV",A*B*V)
    put(p,"commutator",A*B-B*A)
    put(p,"A_then_B_residual",B*(A*V)-(B*A)*V)
    put(p,"B_then_A_residual",A*(B*V)-(A*B)*V)
    put(p,"output_difference",B*A*V-A*B*V)
    put(p,"input_squared_lengths",sp.Matrix([[v.dot(v) for v in [V[:,j] for j in range(V.cols)]]]))
    p["info"].update(commute=zero(A*B-B*A),vector_count=V.cols)
    return p

def rotation_reflection(angle_deg,axis_deg,V):
    a=q(angle_deg)*sp.pi/180;f=q(axis_deg)*sp.pi/180
    A=sp.Matrix([[sp.cos(a),-sp.sin(a)],[sp.sin(a),sp.cos(a)]])
    B=sp.Matrix([[sp.cos(2*f),sp.sin(2*f)],[sp.sin(2*f),-sp.cos(2*f)]])
    p=composition(A,B,V);p["label"]="旋轉與鏡射的串接"
    put(p,"angle_parameters",sp.Matrix([[q(angle_deg),q(axis_deg)]]))
    put(p,"A_orthogonal_residual",A.T*A-sp.eye(2));put(p,"B_orthogonal_residual",B.T*B-sp.eye(2))
    put(p,"determinants",sp.Matrix([[A.det(),B.det(),(B*A).det()]]))
    p["info"].update(angle_deg=str(q(angle_deg)),axis_deg=str(q(axis_deg)))
    return p

def diagonal_pair(a,b):
    a=[q(x) for x in a];b=[q(x) for x in b]
    if len(a)!=len(b) or not a:raise ValueError("兩條對角線需有相同的正長度。")
    A=sp.diag(*a);B=sp.diag(*b);p=product(A,B,"對角矩陣相乘")
    put(p,"BA",B*A);put(p,"diagonal",sp.Matrix([[a[i]*b[i] for i in range(len(a))]]))
    put(p,"commutator",A*B-B*A)
    return p

def diagonal_scaling(M,left,right):
    M=mat(M);l=col(left);r=col(right)
    if l.rows!=M.rows or r.rows!=M.cols:raise ValueError("左倍數對應每一列，右倍數對應每一欄。")
    L=sp.diag(*list(l));R=sp.diag(*list(r));p=packet("左乘縮放列，右乘縮放欄")
    for n,x in [("M",M),("left_factors",l),("right_factors",r),("L",L),("R",R),("LM",L*M),("MR",M*R),("LMR",L*M*R)]:put(p,n,x)
    put(p,"entry_scaled",sp.Matrix(M.rows,M.cols,lambda i,j:l[i]*M[i,j]*r[j]))
    put(p,"residual",L*M*R-get(p,"entry_scaled"))
    return p

def triangular_product(A,B,kind="lower"):
    A=mat(A);B=mat(B)
    if A.rows!=A.cols or B.shape!=A.shape or kind not in ("lower","upper"):raise ValueError("兩個同尺寸方陣，kind 為 lower 或 upper。")
    allowed=lambda i,j:i>=j if kind=="lower" else i<=j
    if any(M[i,j]!=0 for M in [A,B] for i in range(A.rows) for j in range(A.cols) if not allowed(i,j)):raise ValueError("輸入須符合指定的三角型態。")
    p=product(A,B,("下" if kind=="lower" else "上")+"三角矩陣相乘");n=A.rows
    mask=sp.Matrix(n,n,lambda i,j:int(bool(allowed(i,j))))
    termmask=sp.Matrix(n*n,n,lambda t,k:int(bool(allowed(t//n,k) and allowed(k,t%n))))
    put(p,"allowed_output_mask",mask);put(p,"allowed_term_mask",termmask)
    put(p,"outside_triangle",sp.Matrix(n,n,lambda i,j:0 if allowed(i,j) else (A*B)[i,j]))
    put(p,"diagonal_actual",sp.Matrix([[ (A*B)[i,i] for i in range(n)]]))
    put(p,"diagonal_product",sp.Matrix([[ A[i,i]*B[i,i] for i in range(n)]]))
    p["info"].update(kind=kind,closed=zero(get(p,"outside_triangle")))
    return p

def strict_powers(N,max_power):
    N=mat(N);k=int(max_power)
    if k!=max_power or k<0:raise ValueError("MAX_POWER 為非負整數。")
    if N.rows!=N.cols:raise ValueError("N 為方陣。")
    lower=all(N[i,j]==0 for i in range(N.rows) for j in range(N.cols) if i<=j)
    upper=all(N[i,j]==0 for i in range(N.rows) for j in range(N.cols) if i>=j)
    if not (lower or upper):raise ValueError("N 為嚴格上三角或嚴格下三角。")
    p=packet("嚴格三角矩陣的冪");put(p,"N",N);rows=[];P=sp.eye(N.rows)
    for j in range(k+1):
        put(p,f"power_{j}",P);rows.append([j,rank(P),sum(x*x for x in P)]);P=P*N
    put(p,"power_profile",sp.Matrix(rows));put(p,"dimension_power",N**N.rows)
    p["info"].update(dimension=N.rows,max_power=k,kind="lower" if lower else "upper",dimension_power_zero=zero(N**N.rows))
    return p

def kernel_product(A,C):
    A=mat(A);C=mat(C);p=packet("用核的基底組出零乘積")
    put(p,"A",A);N=kernel(p,"kernel",A)
    if C.rows!=N.cols:raise ValueError("C 的列數等於 A 的 nullity。")
    put(p,"N",N);put(p,"C",C);B=put(p,"B",N*C);put(p,"AB",A*B)
    put(p,"rank_profile",sp.Matrix([[rank(A),N.cols,rank(N),rank(C),rank(B)]]))
    p["info"].update(rank_A=rank(A),nullity=N.cols,rank_C=rank(C),rank_B=rank(B),B_columns=B.cols,B_independent=rank(B)==B.cols)
    if C.rows==C.cols:put(p,"det_C",C.det())
    return p

def zero_pair(A,B):
    A=mat(A);B=mat(B)
    if A.rows!=A.cols or B.shape!=A.shape:raise ValueError("A、B 為同尺寸方陣。")
    p=product(A,B,"交換順序後，零乘積與 rank 都可能改變")
    put(p,"BA",B*A);put(p,"commutator",A*B-B*A)
    N=kernel(p,"A_kernel",A);put(p,"kernel_basis",N)
    put(p,"rank_pair",sp.Matrix([[rank(A*B),rank(B*A)]]))
    put(p,"trace_pair",sp.Matrix([[sp.trace(A*B),sp.trace(B*A)]]))
    p["info"].update(AB_zero=zero(A*B),BA_zero=zero(B*A),image_B_in_kernel_A=zero(A*B))
    return p

def zero_example(n):
    n=int(n)
    if n<2:raise ValueError("這個 AB=0、BA≠0 的構造使用 n≥2。")
    A=sp.zeros(n);B=sp.zeros(n);A[0,0]=1;B[1,0]=1
    p=zero_pair(A,B);p["info"]["construction_n"]=n
    return p

def trace_pair(A,B):
    A=mat(A);B=mat(B)
    if A.cols!=B.rows or B.cols!=A.rows:raise ValueError("A 為 m×n，B 為 n×m。")
    p=product(A,B,"長方形乘積的跡")
    put(p,"BA",B*A)
    T=put(p,"trace_terms",sp.Matrix(A.rows,A.cols,lambda i,k:A[i,k]*B[k,i]))
    put(p,"row_sums",sp.Matrix([sum(T[i,k] for k in range(T.cols)) for i in range(T.rows)]))
    put(p,"column_sums",sp.Matrix([[sum(T[i,k] for i in range(T.rows)) for k in range(T.cols)]]))
    put(p,"traces",sp.Matrix([[sp.trace(A*B),sp.trace(B*A)]]))
    put(p,"trace_difference",sp.trace(A*B)-sp.trace(B*A))
    p["info"].update(AB_shape=list((A*B).shape),BA_shape=list((B*A).shape))
    return p

def trace_cycle(A,B,C):
    A=mat(A);B=mat(B);C=mat(C)
    if A.cols!=B.rows or B.cols!=C.rows or C.cols!=A.rows:raise ValueError("A、B、C 的尺寸須能首尾相接。")
    p=packet("跡可以循環移動因子")
    for n,x in [("A",A),("B",B),("C",C),("ABC",A*B*C),("BCA",B*C*A),("CAB",C*A*B)]:put(p,n,x)
    put(p,"cyclic_traces",sp.Matrix([[sp.trace(A*B*C),sp.trace(B*C*A),sp.trace(C*A*B)]]))
    if A.shape==B.shape==C.shape and A.rows==A.cols:
        put(p,"BAC",B*A*C);put(p,"noncyclic_trace",sp.trace(B*A*C))
    return p

def matrix_unit(B,r,s):
    B=mat(B)
    if B.rows!=B.cols:raise ValueError("此格以 n×n 的 B 同時比較左右乘。")
    n=B.rows;r0=int(r)-1;s0=int(s)-1
    if r0+1!=r or s0+1!=s or not(0<=r0<n and 0<=s0<n):raise ValueError("R、S 使用 1 到 n 的列欄編號。")
    E=sp.zeros(n);E[r0,s0]=1;p=packet("矩陣單位搬列、搬欄")
    for name,x in [("B",B),("E",E),("EB",E*B),("BE",B*E)]:put(p,name,x)
    copiedrow=sp.zeros(n);copiedrow[r0,:]=B[s0,:]
    copiedcol=sp.zeros(n);copiedcol[:,s0]=B[:,r0]
    put(p,"expected_row_copy",copiedrow);put(p,"expected_column_copy",copiedcol)
    put(p,"left_residual",E*B-copiedrow);put(p,"right_residual",B*E-copiedcol)
    p["info"].update(r=int(r),s=int(s),dimension=n)
    return p

def unit_product(n,r,s,t,u):
    values=[n,r,s,t,u]
    if any(int(v)!=v for v in values):raise ValueError("尺寸與編號使用整數。")
    n,r,s,t,u=map(int,values)
    if n<1 or not all(1<=v<=n for v in [r,s,t,u]):raise ValueError("編號範圍為 1 到 n。")
    E=sp.zeros(n);F=sp.zeros(n);G=sp.zeros(n);E[r-1,s-1]=1;F[t-1,u-1]=1;G[r-1,u-1]=int(s==t)
    p=product(E,F,"矩陣單位的接點")
    put(p,"expected",G);put(p,"residual",E*F-G);p["info"].update(n=n,r=r,s=s,t=t,u=u,connect=s==t)
    return p

def symmetric_product(A,B):
    A=mat(A);B=mat(B)
    if A.rows!=A.cols or B.shape!=A.shape or A!=A.T or B!=B.T:raise ValueError("A、B 為同尺寸實對稱矩陣。")
    p=product(A,B,"對稱乘積與交換性")
    C=A*B;D=B*A;K=C-D
    for n,x in [("BA",D),("AB_transpose",C.T),("transpose_residual",C.T-D),("commutator",K),("skew_residual",K.T+K),("symmetry_residual",C-C.T),("trace_commutator",sp.trace(K))]:put(p,n,x)
    p["info"].update(AB_symmetric=C==C.T,commute=zero(K),equivalence=(C==C.T)==zero(K))
    return p

def polynomial_pair(A,coefficients):
    A=mat(A)
    if A.rows!=A.cols or A!=A.T:raise ValueError("A 為實對稱方陣。")
    if not coefficients:raise ValueError("至少提供常數項係數。")
    B=sp.zeros(A.rows);coeffs=[q(v) for v in coefficients]
    powers=[];P=sp.eye(A.rows)
    for a in coeffs:powers.append(P);B+=a*P;P=P*A
    p=symmetric_product(A,B);p["label"]="用同一個 A 的多項式造出可交換矩陣"
    put(p,"coefficients",sp.Matrix([coeffs]))
    for i,P in enumerate(powers):put(p,f"A_power_{i}",P);put(p,f"weighted_power_{i}",coeffs[i]*P)
    return p

def generated_product(rows,inner,columns,seed,bound=3):
    r,k,c=int(rows),int(inner),int(columns);bound=int(bound)
    if min(r,k,c,bound)<1:raise ValueError("尺寸與 BOUND 為正整數。")
    rng=random.Random(int(seed))
    A=sp.Matrix(r,k,lambda i,j:rng.randint(-bound,bound))
    B=sp.Matrix(k,c,lambda i,j:rng.randint(-bound,bound))
    p=product(A,B,"新整數資料的每一項乘積")
    p["info"]["generated"]={"rows":r,"inner":k,"columns":c,"seed":int(seed),"bound":bound}
    return p

def counts(data):
    packets=list(data.get("cases",{}).values())+list(data.get("fresh",{}).values())
    reds=[v for p in packets for v in p["info"].get("row_reductions",{}).values()]
    return dict(packets=len(packets),arrays=sum(len(p["arrays"]) for p in packets),
                values=sum(r*c for p in packets for r,c in p["shapes"].values()),
                exact_arrays=sum(len(p["exact"]) for p in packets),
                rrefs=len(reds),row_operations=sum(len(r["operations"]) for r in reds))

def build(seed=69,out=None):
    L=[[2,0,0],[-1,3,0],[4,2,-1]]
    M=[[1,0,0],[2,-2,0],[0,3,5]]
    A=[[1,2,0],[-1,3,2]];B=[[2,1],[0,-1],[4,2]]
    data={"lesson":LESSON,"seed":int(seed),"cases":{
      "entry":product([[1,2,0],[-1,3,2]],[[2,1],[0,-1],[4,2]]),
      "source58":rotation_reflection(180,0,[[2,-1,1],[1,2,-2]]),
      "order":composition([[0,-1],[1,0]],[[2,0],[0,1]],[[1,2,-1],[1,-1,2]]),
      "rotation45":rotation_reflection(45,30,[[2,1],[1,-2]]),
      "diagonal":diagonal_pair([2,0,-1],[3,4,5]),
      "row_column_scaling":diagonal_scaling([[1,2,3],[4,5,6]],[2,-1],[3,0,-2]),
      "lower":triangular_product(L,M,"lower"),
      "upper":triangular_product(sp.Matrix(L).T,sp.Matrix(M).T,"upper"),
      "mixed":product([[1,0],[2,1]],[[1,3],[0,1]],"一個下三角、一個上三角"),
      "strict":strict_powers([[0,1,0,0],[0,0,2,0],[0,0,0,3],[0,0,0,0]],4),
      "source62":kernel_product(SOURCE_A,[[1,0],[0,1]]),
      "kernel_mixed":kernel_product(SOURCE_A,[[1,2],[1,-1]]),
      "kernel_singular":kernel_product(SOURCE_A,[[1,2],[2,4]]),
      "source63":zero_example(2),
      "zero3":zero_example(3),
      "trace":trace_pair(A,B),
      "trace_cycle":trace_cycle([[1,0],[0,0]],[[0,1],[0,0]],[[0,0],[1,0]]),
      "unit":matrix_unit([[1,2,3],[4,5,6],[7,8,9]],1,3),
      "unit_connect":unit_product(3,1,2,2,3),
      "unit_miss":unit_product(3,1,2,3,1),
      "symmetric_counter":symmetric_product([[1,0],[0,2]],[[0,1],[1,0]]),
      "symmetric_commute":polynomial_pair([[2,1],[1,2]],[1,0,1])
    },"fresh":{}}
    for i,(r,k,c) in enumerate([(2,3,4),(3,2,1),(1,4,3),(4,4,2),(3,3,3),(2,1,2)]):
        data["fresh"][f"generated_{i+1}"]=generated_product(r,k,c,seed+i,4)
    data["counts"]=counts(data)
    if out is not None:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        (out/"calculations.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return data

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,default=69);ap.add_argument("--out",default=f"experiments/output/{LESSON}/main");args=ap.parse_args()
    data=build(args.seed,args.out);print(json.dumps(dict(out=args.out,**data["counts"]),ensure_ascii=False))
