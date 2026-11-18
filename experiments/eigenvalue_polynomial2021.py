"""Exact experiments for NTU LA 2021 exercises 5.1 and 5.2.
Convention: f_A(t)=det(A-tI). Inputs are exact rational/complex numbers.
All output packets preserve exact matrices, displayed real parts, optional
imaginary parts, dimensions, and every elementary row operation used.
"""
from pathlib import Path
import json,random,itertools
import sympy as sp

T=sp.Symbol("t")
LESSON="eigenvalue-polynomial-exercises-2021"
def scalar(x):
    if isinstance(x,float):return sp.Rational(str(x))
    return sp.sympify(x,rational=True)
def mat(x):
    if isinstance(x,sp.MatrixBase):return sp.Matrix(x).applyfunc(scalar)
    return sp.Matrix(x).applyfunc(scalar)
def square(x):
    A=mat(x)
    if A.rows!=A.cols or A.rows<1:raise ValueError("請輸入至少1階的方陣。")
    return A
def integer(x,minimum=None):
    q=scalar(x)
    if q.is_integer is not True or (minimum is not None and q<minimum):raise ValueError("整數參數超出此格的定義範圍。")
    return int(q)
def vector(x,n):
    v=mat(x)
    if v.shape!=(n,1):raise ValueError("向量長度須等於矩陣階數。")
    return v
def zero(x):return sp.simplify(x)==0
def zmat(A):return all(zero(x) for x in A)
def basis_join(parts,n):return sp.Matrix.hstack(*parts) if parts else sp.zeros(n,0)
def coefficients(p,n=None):
    p=sp.Poly(sp.expand(p),T)
    n=p.degree() if n is None else n
    return sp.Matrix([[sp.simplify(p.nth(k)) for k in range(n,-1,-1)]])
def char(A):return sp.expand((A-T*sp.eye(A.rows)).det())
def polynomial_matrix(A,c):
    c=[scalar(x) for x in c]
    if not c:raise ValueError("請至少填入常數項。")
    out=sp.zeros(A.rows)
    for x in reversed(c):out=out*A+x*sp.eye(A.rows)
    return out

class Packet:
    def __init__(self,label,kind):
        self.data={"label":label,"kind":kind,"arrays":{},"imaginary_arrays":{},"exact":{},"shapes":{},"info":{"row_reductions":{}}}
    def put(self,key,value):
        M=mat(value) if isinstance(value,(list,tuple,sp.MatrixBase)) else sp.Matrix([[scalar(value)]])
        M=M.applyfunc(sp.simplify)
        self.data["shapes"][key]=[M.rows,M.cols]
        self.data["exact"][key]=[[str(M[i,j]) for j in range(M.cols)] for i in range(M.rows)]
        self.data["arrays"][key]=[[float(sp.re(M[i,j]).evalf(16)) for j in range(M.cols)] for i in range(M.rows)]
        im=[[float(sp.im(M[i,j]).evalf(16)) for j in range(M.cols)] for i in range(M.rows)]
        if any(v!=0 for row in im for v in row):self.data["imaginary_arrays"][key]=im
        return M
    def info(self,**kw):self.data["info"].update(kw)
    def done(self):return self.data

def rref(p,A,name):
    A=mat(A);R=A.copy();P=sp.eye(A.rows);p.put(name+"_initial",A)
    operations=[];states=[];elementaries=[];pivots=[];row=0
    def step(E,operation):
        nonlocal R,P
        R=(E*R).applyfunc(sp.simplify);P=(E*P).applyfunc(sp.simplify)
        k=len(operations)+1
        ek=name+"_E"+str(k);sk=name+"_state"+str(k)
        p.put(ek,E);p.put(sk,R);elementaries.append(ek);states.append(sk);operations.append(operation)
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
        for i,pivot in enumerate(pivots):v[pivot]=-R[i,j]
        cols.append(v)
    N=basis_join(cols,A.cols)
    p.put(name+"_rref",R);p.put(name+"_left",P);p.put(name+"_kernel",N)
    p.put(name+"_kernel_residual",A*N);p.put(name+"_row_residual",P*A-R)
    assert zmat(A*N) and zmat(P*A-R)
    p.data["info"]["row_reductions"][name]={"rank":len(pivots),"nullity":len(free),"pivots":pivots,"free_columns":free,"operations":operations,"state_arrays":states,"elementary_arrays":elementaries,"initial_array":name+"_initial","rref_array":name+"_rref","left_array":name+"_left","kernel_array":name+"_kernel"}
    return R,N,pivots

def eigen_data(p,A,prefix):
    A=square(A);n=A.rows;f=char(A)
    p.put(prefix,A);p.put(prefix+"_coefficients",coefficients(f,n))
    p.put(prefix+"_determinant",A.det());p.put(prefix+"_trace",sp.trace(A))
    p.put(prefix+"_constant_residual",f.subs(T,0)-A.det())
    p.put(prefix+"_leading_residual",sp.Poly(f,T).LC()-(-1)**n)
    p.put(prefix+"_trace_coefficient_residual",sp.Poly(f,T).nth(n-1)-(-1)**(n-1)*sp.trace(A))
    values=sorted(A.eigenvals().items(),key=lambda z:sp.default_sort_key(z[0]))
    records=[];allbases=[];columnvalues=[]
    for i,(lam,multiplicity) in enumerate(values):
        key=prefix+"_eig"+str(i);M=A-lam*sp.eye(n)
        p.put(key+"_value",lam);_,N,piv=rref(p,M,key)
        p.put(key+"_action",A*N);p.put(key+"_eigen_residual",A*N-lam*N)
        records.append({"value":str(lam),"algebraic_multiplicity":int(multiplicity),"geometric_multiplicity":N.cols,"prefix":key,"basis_array":key+"_kernel","real":lam.is_real is True})
        allbases.append(N);columnvalues.extend([lam]*N.cols)
    V=basis_join(allbases,n)
    p.put(prefix+"_eigenvectors",V)
    p.put(prefix+"_vector_eigenvalues",sp.Matrix([columnvalues]) if columnvalues else sp.zeros(1,0))
    p.data["info"][prefix+"_spectrum"]={"polynomial":str(sp.factor(f)),"expanded_polynomial":str(f),"dimension":n,"eigenvalues":records,"total_geometric_dimension":V.cols,"diagonalizable_over_complex":V.cols==n,"all_eigenvalues_real":all(r["real"] for r in records)}
    return records,V,columnvalues

def scalar_case(n,c,x):
    n=integer(n,1);c=scalar(c);x=vector(x,n);A=c*sp.eye(n)
    p=Packet("純量算子的整個特徵空間","scalar")
    eigen_data(p,A,"A");p.put("x",x);p.put("Ax",A*x);p.put("scaled_x",c*x);p.put("residual",A*x-c*x)
    p.info(n=n,scalar=str(c),input_is_nonzero=not zmat(x))
    return p.done()

def eigenpair_case(A,V,values):
    A=square(A);V=mat(V);values=[scalar(x) for x in values]
    if V.rows!=A.rows or V.cols!=len(values):raise ValueError("每一欄向量須有一個對應的特徵值。")
    p=Packet("逐欄檢查特徵向量","eigenpairs")
    p.put("A",A);p.put("V",V);p.put("values",sp.Matrix([values]));p.put("AV",A*V)
    p.put("V_values",V*sp.diag(*values));res=p.put("residual",A*V-V*sp.diag(*values))
    _,N,piv=rref(p,V,"vectors")
    p.info(valid_eigenvectors=[not zmat(V[:,j]) and zmat(res[:,j]) for j in range(V.cols)],nonzero_columns=[not zmat(V[:,j]) for j in range(V.cols)],independent=len(piv)==V.cols)
    return p.done()

def invertibility_case(A):
    A=square(A);p=Packet("零特徵空間與可逆性","invertibility")
    eigen_data(p,A,"A");_,N,piv=rref(p,A,"zero_space")
    inv=not zero(A.det());p.info(invertible=inv,zero_eigenvalue=not inv,zero_eigenspace_dimension=N.cols)
    if inv:
        IA=p.put("inverse",A.inv());p.put("inverse_residual",A*IA-sp.eye(A.rows));eigen_data(p,IA,"inverse_A")
    return p.done()

def row_sum_case(A):
    A=square(A);n=A.rows;o=sp.ones(n,1);p=Packet("由每列總和讀特徵值","row_sum")
    p.put("A",A);p.put("ones",o);rows=p.put("row_sums",A*o);cols=p.put("column_sums",A.T*o)
    common=all(zero(x-rows[0]) for x in rows);common_c=all(zero(x-cols[0]) for x in cols)
    p.put("row_candidate",rows[0]);p.put("row_residual",rows-rows[0]*o)
    p.put("column_candidate",cols[0]);p.put("column_residual",cols-cols[0]*o)
    p.info(common_row_sum=common,common_column_sum=common_c)
    return p.done()

def power_case(A,power,x,value):
    A=square(A);k=integer(power);x=vector(x,A.rows);lam=scalar(value)
    if k<0 and zero(A.det()):raise ValueError("負次方使用可逆矩陣。")
    if k<0 and zero(lam):raise ValueError("負次方的指定特徵值須非零。")
    p=Packet("矩陣次方與同一條特徵方向","power")
    eigen_data(p,A,"A");Ak=p.put("power_matrix",A**k);eigen_data(p,Ak,"powered_A")
    p.put("x",x);p.put("Ax",A*x);p.put("power_x",Ak*x);p.put("value",lam);mapped=sp.Integer(1) if k==0 else lam**k
    p.put("mapped_value",mapped);p.put("predicted_power_x",mapped*x)
    base=p.put("base_residual",A*x-lam*x);res=p.put("power_residual",Ak*x-mapped*x)
    p.info(power=k,base_eigenpair_valid=not zmat(x) and zmat(base),power_eigenpair_valid=not zmat(x) and zmat(res))
    return p.done()

def shift_matrix(n,weights,lam=0):
    n=integer(n,1);weights=[scalar(x) for x in weights]
    if len(weights)!=n-1:raise ValueError("n階上移矩陣有n−1個權重。")
    A=scalar(lam)*sp.eye(n)
    for i,w in enumerate(weights):A[i,i+1]=w
    return A

def nilpotent_case(n,weights,steps,x):
    A=shift_matrix(n,weights);n=A.rows;steps=integer(steps,0);x=vector(x,n);p=Packet("沿座標鏈移動直到零","nilpotent")
    eigen_data(p,A,"A");p.put("weights",sp.Matrix([list(map(scalar,weights))]) if weights else sp.zeros(1,0));p.put("x",x)
    trajectory=[];Ak=sp.eye(n);index=None
    for k in range(max(n,steps)+1):
        p.put("power_"+str(k),Ak)
        if k<=steps:trajectory.append(Ak*x)
        if k>0 and zmat(Ak) and index is None:index=k
        Ak=Ak*A
    p.put("trajectory",sp.Matrix.hstack(*trajectory));p.put("step_indices",sp.Matrix([list(range(steps+1))]))
    p.info(nilpotence_index=index,steps=steps,n=n)
    return p.done()

def independence_case(P,values,c):
    P=square(P);values=list(map(scalar,values));c=vector(c,P.cols)
    if len(values)!=P.cols or zero(P.det()):raise ValueError("P須可逆，且每欄有一個指定特徵值。")
    D=sp.diag(*values);A=P*D*P.inv();p=Packet("用不同特徵值隔離係數","independence")
    p.put("P",P);p.put("D",D);p.put("A",A);p.put("coefficients",c);x=p.put("combination",P*c)
    p.put("eigen_residual",A*P-P*D);_,_,piv=rref(p,P,"eigenvectors")
    denominators=[];isolated=[];projections=[]
    for j,lam in enumerate(values):
        op=sp.eye(P.rows);den=sp.Integer(1)
        for i,mu in enumerate(values):
            if i!=j:op=op*(A-mu*sp.eye(P.rows));den*=lam-mu
        p.put("operator_"+str(j),op);p.put("isolation_residual_"+str(j),op*x-den*c[j]*P[:,j])
        denominators.append(den);isolated.append(op*x)
        if not zero(den):
            E=op/den;p.put("projection_"+str(j),E);projections.append(E)
    p.put("denominators",sp.Matrix([denominators]));p.put("isolated_columns",sp.Matrix.hstack(*isolated))
    distinct=len(set(values))==len(values)
    if distinct:p.put("projection_sum_residual",sum(projections,sp.zeros(P.rows))-sp.eye(P.rows))
    p.info(distinct_eigenvalues=distinct,rank_vectors=len(piv),values=[str(x) for x in values])
    return p.done()

def polynomial_case(A,lo,hi,samples):
    A=square(A);lo=scalar(lo);hi=scalar(hi);samples=integer(samples,2)
    if not lo<hi:raise ValueError("作圖下界須小於上界。")
    p=Packet("從特徵多項式讀常數、最高次與根","polynomial")
    eigen_data(p,A,"A");f=char(A);grid=[lo+(hi-lo)*i/(samples-1) for i in range(samples)]
    p.put("t_samples",sp.Matrix([grid]));p.put("f_samples",sp.Matrix([[f.subs(T,x) for x in grid]]))
    p.info(sample_min=str(lo),sample_max=str(hi),sample_count=samples)
    return p.done()

def negative_case(A):
    A=square(A);n=A.rows;p=Packet("負矩陣的多項式符號","negative")
    eigen_data(p,A,"A");eigen_data(p,-A,"negative_A")
    f=char(A);pred=sp.expand((-1)**n*f.subs(T,-T))
    p.put("predicted_coefficients",coefficients(pred,n));p.put("coefficient_residual",coefficients(char(-A)-pred,n))
    p.put("powers",sp.Matrix([list(range(n,-1,-1))]));p.put("sign_factors",sp.Matrix([[(-1)**(n+k) for k in range(n,-1,-1)]]))
    p.info(dimension=n,predicted_polynomial=str(pred))
    return p.done()

def positive_compositions(n,k):
    if k==1:
        if n>=1:yield (n,)
    else:
        for j in range(1,n-k+2):
            for tail in positive_compositions(n-j,k-1):yield (j,)+tail

def multiplicity_case(n,values,geometric_dimensions):
    n=integer(n,1);values=list(map(scalar,values));g=geometric_dimensions
    if not values or len(set(values))!=len(values) or len(g)!=len(values):raise ValueError("請列出互異特徵值與同長度的維度條件。")
    g=[None if x is None else integer(x,1) for x in g]
    choices=[m for m in positive_compositions(n,len(values)) if all(a>=(b if b is not None else 1) for a,b in zip(m,g))]
    p=Packet("幾何重數限制代數重數的分配","multiplicity")
    p.put("values",sp.Matrix([values]));p.put("candidate_multiplicities",sp.Matrix(choices) if choices else sp.zeros(0,len(values)))
    records=[]
    for j,mults in enumerate(choices):
        blocks=[]
        for lam,m,gi in zip(values,mults,g):
            actual_g=m if gi is None else gi
            blocks.append(shift_matrix(m-actual_g+1,[1]*(m-actual_g),lam))
            blocks.extend([sp.Matrix([[lam]]) for _ in range(actual_g-1)])
        A=sp.diag(*blocks);prefix="example_"+str(j)
        rec,_,_=eigen_data(p,A,prefix)
        actual=[A.rows-(A-lam*sp.eye(n)).rank() for lam in values]
        records.append({"prefix":prefix,"multiplicities":list(mults),"geometric_dimensions":actual,"polynomial":str(sp.factor(char(A)))})
    p.info(dimension=n,values=[str(x) for x in values],prescribed_geometric_dimensions=g,candidate_count=len(choices),examples=records)
    return p.done()

def scale_case(A,c):
    A=square(A);c=scalar(c);p=Packet("純量倍乘改變特徵值的數值","scale")
    original,_,_=eigen_data(p,A,"A");scaled,_,_=eigen_data(p,c*A,"scaled_A")
    p.put("scale",c);n=A.rows
    pred=sp.expand(c**n*char(A).subs(T,T/c)) if not zero(c) else (-T)**n
    p.put("predicted_coefficients",coefficients(pred,n));p.put("coefficient_residual",coefficients(char(c*A)-pred,n))
    mappings=[]
    for i,r in enumerate(original):
        lam=scalar(r["value"]);N=mat(p.data["exact"][r["basis_array"]])
        p.put("mapped_value_"+str(i),c*lam);p.put("mapped_residual_"+str(i),(c*A-c*lam*sp.eye(n))*N)
        mappings.append({"old_value":str(lam),"new_value":str(c*lam),"old_dimension":N.cols,"new_dimension":n-(c*A-c*lam*sp.eye(n)).rank()})
    p.info(scale=str(c),nonzero_scale=not zero(c),mappings=mappings)
    return p.done()

def transpose_case(A):
    A=square(A);p=Packet("轉置後的特徵值與左右向量","transpose")
    right,V,lv=eigen_data(p,A,"A");left,U,lu=eigen_data(p,A.T,"transpose_A")
    p.put("polynomial_difference",coefficients(char(A)-char(A.T),A.rows))
    G=p.put("left_right_products",U.T*V)
    dif=sp.Matrix(len(lu),len(lv),lambda i,j:lu[i]-lv[j])
    p.put("value_differences",dif);p.put("orthogonality_identity",G.multiply_elementwise(dif))
    assert zmat(G.multiply_elementwise(dif))
    p.info(same_geometric_dimensions=all(x["geometric_multiplicity"]==y["geometric_multiplicity"] for x,y in zip(right,left)),pairing="Transpose bilinear products u^T v; for real vectors this is the ordinary dot product.")
    return p.done()

def similarity_case(A,P):
    A=square(A);P=square(P)
    if P.shape!=A.shape or zero(P.det()):raise ValueError("P須與A同階且可逆。")
    B=P.inv()*A*P;p=Packet("相似變換搬動特徵空間的座標","similarity")
    ar,_,_=eigen_data(p,A,"A");br,_,_=eigen_data(p,B,"B");p.put("P",P);p.put("inverse_P",P.inv())
    p.put("similarity_residual",P*B-A*P);p.put("polynomial_difference",coefficients(char(A)-char(B),A.rows))
    mappings=[]
    for i,(r,s) in enumerate(zip(ar,br)):
        lam=scalar(r["value"]);N=mat(p.data["exact"][r["basis_array"]]);M=mat(p.data["exact"][s["basis_array"]]);transport=P.inv()*N
        p.put("transported_"+str(i),transport);p.put("transport_residual_"+str(i),(B-lam*sp.eye(A.rows))*transport);p.put("roundtrip_residual_"+str(i),P*transport-N)
        change=M.gauss_jordan_solve(transport)[0]
        p.put("basis_change_"+str(i),change);p.put("basis_change_residual_"+str(i),M*change-transport)
        mappings.append({"value":str(lam),"dimension":N.cols,"transported_array":"transported_"+str(i),"canonical_B_basis":s["basis_array"],"coordinate_change_determinant":str(change.det())})
    p.info(mappings=mappings)
    return p.done()

def basis_change_case(A,value,C):
    A=square(A);lam=scalar(value);C=mat(C);p=Packet("同一個特徵空間換一組欄向量","basis_change")
    p.put("A",A);p.put("value",lam);_,N,_=rref(p,A-lam*sp.eye(A.rows),"space")
    if C.rows!=N.cols:raise ValueError("變換矩陣的列數須等於此特徵空間維度。")
    V=N*C;p.put("change",C);p.put("new_vectors",V);p.put("new_residual",(A-lam*sp.eye(A.rows))*V)
    _,_,piv=rref(p,V,"new_vectors")
    p.info(eigenspace_dimension=N.cols,new_vector_count=C.cols,new_rank=len(piv),is_basis=len(piv)==C.cols==N.cols,same_span=len(piv)==N.cols)
    return p.done()

def repeated_case(n,value,weight):
    n=integer(n,1);value=scalar(value);weight=scalar(weight);A=value*sp.eye(n);B=shift_matrix(n,[weight]*(n-1),value)
    p=Packet("相同重根，特徵空間可以不同維","repeated")
    ar,_,_=eigen_data(p,A,"scalar_A");br,_,_=eigen_data(p,B,"chain_B")
    p.put("polynomial_difference",coefficients(char(A)-char(B),n));p.put("weight",weight)
    p.info(n=n,value=str(value),scalar_dimension=ar[0]["geometric_multiplicity"],chain_dimension=br[0]["geometric_multiplicity"])
    return p.done()

def shift_case(A,c):
    A=square(A);c=scalar(c);B=A+c*sp.eye(A.rows);p=Packet("加上純量單位矩陣","shift")
    eigen_data(p,A,"A");eigen_data(p,B,"shifted_A");p.put("shift",c)
    pred=char(A).subs(T,T-c);p.put("coefficient_residual",coefficients(char(B)-pred,A.rows))
    return p.done()

def polynomial_action_case(A,c,x,value):
    A=square(A);x=vector(x,A.rows);lam=scalar(value);c=list(map(scalar,c));p=Packet("多項式作用在同一個特徵向量","polynomial_action")
    eigen_data(p,A,"A");PA=polynomial_matrix(A,c);p.put("polynomial_A",PA);p.put("coefficients_ascending",sp.Matrix([c]))
    p.put("x",x);p.put("value",lam);p.put("polynomial_value",sum(ci*lam**i for i,ci in enumerate(c)))
    predicted=sum(ci*lam**i for i,ci in enumerate(c))*x
    p.put("actual",PA*x);p.put("predicted",predicted)
    base=p.put("base_residual",A*x-lam*x);res=p.put("action_residual",PA*x-predicted)
    p.info(base_eigenpair_valid=not zmat(x) and zmat(base),action_identity=zmat(res))
    return p.done()

def generalized_case(n,value,weights):
    A=shift_matrix(n,weights,value);n=A.rows;lam=scalar(value);N=A-lam*sp.eye(n);p=Packet("核空間如何隨次方長大","generalized")
    eigen_data(p,A,"A");p.put("nilpotent_part",N);dims=[]
    for k in range(n+1):
        _,basis,_=rref(p,N**k,"kernel_power_"+str(k));dims.append(basis.cols)
    p.put("kernel_dimensions",sp.Matrix([dims]));p.put("powers",sp.Matrix([list(range(n+1))]))
    p.info(value=str(lam),n=n)
    return p.done()

def counts(cases):
    return {"packets":len(cases),"arrays":sum(len(p["exact"]) for p in cases.values()),"values":sum(sum(r*c for r,c in p["shapes"].values()) for p in cases.values()),"complex_arrays":sum(len(p["imaginary_arrays"]) for p in cases.values()),"rrefs":sum(len(p["info"]["row_reductions"]) for p in cases.values()),"row_operations":sum(sum(len(x["operations"]) for x in p["info"]["row_reductions"].values()) for p in cases.values())}
def save_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def build(seed=98,out=None):
    A=sp.Matrix([[3,2],[-1,0]]);C=sp.Matrix([[5,-2],[1,8]])
    P=sp.Matrix([[1,1,0],[0,1,1],[1,0,1]])
    cases={
    "identity":scalar_case(2,1,[2,-1]),
    "zero":scalar_case(2,0,[2,-1]),
    "valid_and_zero_vectors":eigenpair_case(A,[[1,2,0],[-1,-1,0]],[1,2,1]),
    "singular_zero_space":invertibility_case([[1,2],[2,4]]),
    "inverse_q81":invertibility_case(A),
    "row_sum":row_sum_case([[1,2,-1],[0,3,-1],[4,-2,0]]),
    "square_q81":power_case(A,2,[2,-1],2),
    "power_collision":power_case([[1,0],[0,-1]],2,[1,1],1),
    "inverse_power":power_case(A,-1,[2,-1],2),
    "nilpotent_three":nilpotent_case(3,[1,1],3,[1,2,3]),
    "distinct_two":independence_case([[1,1],[0,1]],[2,5],[3,-2]),
    "distinct_three":independence_case(P,[-1,2,4],[2,-1,3]),
    "polynomial_q81":polynomial_case(A,-1,4,161),
    "negative_even":negative_case(A),
    "negative_odd":negative_case(sp.diag(1,2,3)),
    "multiplicity_q77":multiplicity_case(4,[5,-9],[None,1]),
    "multiplicity_q78":multiplicity_case(5,[4,6,7],[None,2,2]),
    "multiplicity_q77_two":multiplicity_case(4,[5,-9],[None,2]),
    "scale_minus_three":scale_case(A,-3),
    "scale_five":scale_case(A,5),
    "scale_zero":scale_case(A,0),
    "transpose_q83":transpose_case(C),
    "transpose_defective":transpose_case([[2,1],[0,2]]),
    "similarity_q84":similarity_case(C,[[1,1],[0,1]]),
    "similarity_repeated":similarity_case(sp.diag(2,2,5),P),
    "basis_repeated":basis_change_case(sp.diag(2,2,5),2,[[1,1],[1,-1]]),
    "same_polynomial":repeated_case(3,2,1),
    "shift_q81":shift_case(A,-1),
    "polynomial_action":polynomial_action_case(A,[1,-3,2],[2,-1],2),
    "kernel_growth":generalized_case(3,-9,[1,1]),
    "complex_rotation":polynomial_case([[0,-1],[1,0]],-2,2,81)}
    rng=random.Random(integer(seed))
    for i in range(4):
        while True:
            Q=sp.Matrix(2,2,[rng.randint(-3,3) for _ in range(4)])
            if Q.det()!=0:break
        vals=rng.sample([-4,-3,-2,-1,1,2,3,4],2)
        cases["fresh_similarity_"+str(i)]=similarity_case(sp.diag(*vals),Q)
    result={"lesson_id":LESSON,"seed":int(seed),"convention":"f_A(t)=det(A-tI)","cases":cases,"counts":counts(cases)}
    if out is not None:save_json(Path(out)/"calculations.json",result)
    return result
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,default=98);ap.add_argument("--out",default="experiments/output/"+LESSON+"/main")
    args=ap.parse_args();r=build(args.seed,args.out);print(json.dumps(r["counts"],ensure_ascii=False))
