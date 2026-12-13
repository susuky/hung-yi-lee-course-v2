"""Beyond Vectors (2016): exact examples and numerical curves used by the lesson."""
from pathlib import Path
from datetime import datetime, timezone
import argparse,json,math
import numpy as np
import sympy as sp
x=sp.Symbol("x",real=True)
BASE="20261116-fiftyseventh-beyond-vectors2016"
LID="beyond-vectors-2016"
def rat(v):
    q=sp.sympify(str(v))
    if q.free_symbols or q.is_real is not True or q.is_finite is not True:
        raise ValueError("請輸入有限實數。")
    return q
def mat(v):return sp.Matrix([[rat(z) for z in row] for row in v])
def coeff_expr(coeff):return sp.expand(sum(rat(c)*x**i for i,c in enumerate(coeff)))
def coeff_vector(p,n):
    p=sp.Poly(sp.expand(p),x)
    if p.degree()>n:raise ValueError("多項式次數超過指定空間。")
    return sp.Matrix([p.nth(i) for i in range(n+1)])
def integrate_inner(f,g,left=-1,right=1):
    a,b=rat(left),rat(right)
    if not bool(a<b):raise ValueError("左端點要小於右端點。")
    return sp.simplify(sp.integrate(sp.expand(f*g),(x,a,b)))
def zero(M):
    M=sp.Matrix(M)
    return all(sp.simplify(z)==0 for z in M)
def derivative_matrix(n):
    if not isinstance(n,(int,np.integer)) or n<0:raise ValueError("次數需為非負整數。")
    A=sp.zeros(n+1)
    for j in range(1,n+1):A[j-1,j]=j
    return A
def gram_matrix(n,left=-1,right=1):
    return sp.Matrix(n+1,n+1,lambda i,j:integrate_inner(x**i,x**j,left,right))
def gram_schmidt_polynomials(n,left=-1,right=1):
    if not isinstance(n,(int,np.integer)) or n<0 or n>8:raise ValueError("本實驗使用0至8次多項式。")
    vs=[];qs=[];steps=[]
    for k in range(n+1):
        u=x**k;v=u;terms=[]
        for j,prev in enumerate(vs):
            numerator=integrate_inner(u,prev,left,right)
            denominator=integrate_inner(prev,prev,left,right)
            c=sp.simplify(numerator/denominator);v=sp.expand(v-c*prev)
            terms.append({"onto":j,"numerator":str(numerator),"denominator":str(denominator),"coefficient":str(c),"after":str(v)})
        norm2=integrate_inner(v,v,left,right)
        if norm2<=0:raise ValueError("基底在這個內積下退化。")
        vs.append(v);qs.append(sp.simplify(v/sp.sqrt(norm2)))
        steps.append({"degree":k,"input":str(u),"terms":terms,"orthogonal":str(v),"norm_squared":str(norm2),"orthonormal":str(qs[-1])})
    return vs,qs,steps
def project_polynomial(coeff,degree,left=-1,right=1):
    f=coeff_expr(coeff)
    vs,qs,steps=gram_schmidt_polynomials(degree,left,right)
    c=sp.Matrix([integrate_inner(f,v,left,right)/integrate_inner(v,v,left,right) for v in vs])
    p=sp.expand(sum(c[i]*v for i,v in enumerate(vs)))
    r=sp.expand(f-p)
    orth=sp.Matrix([integrate_inner(r,x**i,left,right) for i in range(degree+1)])
    assert zero(orth)
    return {"target":f,"projection":p,"residual":r,"basis":vs,"coefficients":c,"residual_inner_products":orth,"error_squared":integrate_inner(r,r,left,right),"target_norm_squared":integrate_inner(f,f,left,right),"projection_norm_squared":integrate_inner(p,p,left,right),"steps":steps}
def sample_gram(nodes,degree,weights=None):
    if not isinstance(degree,(int,np.integer)) or degree<0:raise ValueError("次數需為非負整數。")
    nodes=[rat(t) for t in nodes]
    if not nodes:raise ValueError("至少需要一個採樣點。")
    if weights is None:weights=[sp.Integer(1)]*len(nodes)
    else:weights=[rat(t) for t in weights]
    if len(weights)!=len(nodes) or any(z<=0 for z in weights):raise ValueError("採樣權重需逐點為正。")
    V=sp.Matrix([[t**j for j in range(degree+1)] for t in nodes])
    G=V.T*sp.diag(*weights)*V
    return V,G,V.rank()
def transpose_operator(m,n=None):
    n=m if n is None else n
    if any(not isinstance(k,(int,np.integer)) or k<1 for k in (m,n)):raise ValueError("矩陣列數、欄數需為正整數。")
    K=sp.zeros(m*n)
    for i in range(m):
        for j in range(n):K[j*m+i,i*n+j]=1
    return K
def matrix_split(A):
    A=sp.Matrix(A)
    if A.rows!=A.cols:raise ValueError("對稱/反對稱分解使用方陣。")
    S=(A+A.T)/2;K=(A-A.T)/2
    return S,K
def exponential_derivative(growth,frequency,coeff):
    a,b=rat(growth),rat(frequency)
    if b==0:raise ValueError("頻率需非零，cos與sin兩支函數才構成這裡的基底。")
    c=sp.Matrix([rat(t) for t in coeff])
    if c.shape!=(2,1):raise ValueError("請輸入兩個係數。")
    A=sp.Matrix([[a,b],[-b,a]])
    basis=[sp.exp(a*x)*sp.cos(b*x),sp.exp(a*x)*sp.sin(b*x)]
    f=sum(c[i]*basis[i] for i in range(2))
    dc=A*c;ic=A.inv()*c
    df=sum(dc[i]*basis[i] for i in range(2));anti=sum(ic[i]*basis[i] for i in range(2))
    assert sp.simplify(sp.diff(f,x)-df)==0
    assert sp.simplify(sp.diff(anti,x)-f)==0
    return {"matrix":A,"inverse":A.inv(),"coefficients":c,"derivative_coefficients":dc,"antiderivative_coefficients":ic,"function":f,"derivative":df,"antiderivative":anti,"determinant":A.det()}
def phase_form(cosine,sine):
    a,b=float(rat(cosine)),float(rat(sine));r=math.hypot(a,b)
    return {"amplitude":r,"phase":math.atan2(b,a) if r else 0.0,"phase_defined":bool(r)}
def fourier_signal(dc,cosine,sine,grid=None):
    if len(cosine)!=len(sine):raise ValueError("cos與sin係數長度需一致。")
    dc=rat(dc);a=[rat(z) for z in cosine];b=[rat(z) for z in sine]
    grid=np.linspace(0,2*np.pi,1601) if grid is None else np.asarray(grid,dtype=float)
    y=np.full(grid.shape,float(dc))
    components=[]
    for n,(aa,bb) in enumerate(zip(a,b),1):
        part=float(aa)*np.cos(n*grid)+float(bb)*np.sin(n*grid)
        components.append(part);y+=part
    expr=dc+sum(aa*sp.cos(n*x)+bb*sp.sin(n*x) for n,(aa,bb) in enumerate(zip(a,b),1))
    norm2=sp.simplify(2*sp.pi*dc**2+sp.pi*sum(aa**2+bb**2 for aa,bb in zip(a,b)))
    return {"dc":dc,"a":sp.Matrix(a),"b":sp.Matrix(b),"grid":grid,"values":y,"components":np.array(components),"expression":expr,"norm_squared":norm2,"phase_forms":[phase_form(aa,bb) for aa,bb in zip(a,b)]}
def periodic_approximation(waveform,cutoff,grid=None):
    if waveform not in ("square","sawtooth","triangle"):raise ValueError("waveform可選square/sawtooth/triangle。")
    if not isinstance(cutoff,(int,np.integer)) or cutoff<0 or cutoff>201:raise ValueError("最高諧波需為0至201的整數。")
    t=np.linspace(-np.pi,np.pi,1601) if grid is None else np.asarray(grid,dtype=float)
    a=[];b=[]
    dc=sp.pi/2 if waveform=="triangle" else sp.Integer(0)
    for n in range(1,cutoff+1):
        a.append(2*((-1)**n-1)/(sp.pi*n*n) if waveform=="triangle" else sp.Integer(0))
        b.append((4/(sp.pi*n) if n%2 else sp.Integer(0)) if waveform=="square" else (sp.Rational(2*(-1)**(n+1),n) if waveform=="sawtooth" else sp.Integer(0)))
    signal=fourier_signal(dc,a,b,t)
    target=np.where(np.sin(t)>0,1.0,-1.0) if waveform=="square" else (t.copy() if waveform=="sawtooth" else np.abs(t))
    if waveform=="square":target[np.isclose(np.sin(t),0,atol=1e-14)]=0
    norm2=2*sp.pi if waveform=="square" else 2*sp.pi**3/3
    error2=sp.simplify(norm2-signal["norm_squared"])
    result={**signal,"target":target,"waveform":waveform,"cutoff":int(cutoff),"target_norm_squared":norm2,"error_squared":error2}
    if waveform=="square" and cutoff>=1:
        odd=[n for n in range(1,cutoff+1,2)]
        peak_t=np.pi/(odd[-1]+1)
        peak=float(sum(4/(np.pi*n)*np.sin(n*peak_t) for n in odd))
        result.update(first_peak_time=peak_t,first_peak_value=peak,overshoot_fraction_of_jump=(peak-1)/2)
    return result
def rref_trace(A):
    B=sp.Matrix(A);snap=[B.copy()];operations=[];row=0;pivots=[]
    for col in range(B.cols):
        pivot=next((r for r in range(row,B.rows) if B[r,col]!=0),None)
        if pivot is None:continue
        if pivot!=row:
            B.row_swap(row,pivot);operations.append({"op":"swap","rows":[row,pivot]});snap.append(B.copy())
        q=B[row,col]
        if q!=1:
            B.row_op(row,lambda v,j:v/q);operations.append({"op":"scale","row":row,"factor":str(1/q)});snap.append(B.copy())
        for r in range(B.rows):
            if r!=row and B[r,col]!=0:
                q=B[r,col];B.row_op(r,lambda v,j:v-q*B[row,j]);operations.append({"op":"add","target":r,"source":row,"factor":str(-q)});snap.append(B.copy())
        pivots.append(col);row+=1
        if row==B.rows:break
    assert B==sp.Matrix(A).rref()[0]
    return B,pivots,operations,snap
class Recorder:
    def __init__(self):self.arrays={};self.expressions={};self.details={};self.checks=[]
    def put(self,name,value,description="",exact=True):
        if name in self.arrays:raise ValueError(name)
        if isinstance(value,sp.MatrixBase):
            shape=[value.rows,value.cols];items=list(value)
        else:
            arr=np.asarray(value,dtype=object if exact else float);shape=list(arr.shape);items=list(arr.flat)
        numbers=[float(sp.N(v,17)) if exact else float(v) for v in items]
        row={"shape":shape,"values":np.array(numbers).reshape(shape).tolist(),"description":description}
        if exact:row["exact"]=[str(sp.simplify(v)) for v in items]
        self.arrays[name]=row;return value
    def expr(self,name,value):self.expressions[name]={"sympy":str(value),"latex":sp.latex(value)};return value
    def check(self,name,value):
        assert value,name
        self.checks.append({"name":name,"passed":True})
    def trace(self,name,A):
        R,piv,ops,snaps=rref_trace(A);self.put(name+"_input",A);self.put(name+"_rref",R)
        for i,S in enumerate(snaps):self.put(name+f"_step_{i:02}",S)
        self.details[name]={"pivots":piv,"operations":ops,"snapshots":len(snaps)}
        return R
    def projection(self,name,coeff,degree,left=-1,right=1):
        d=project_polynomial(coeff,degree,left,right)
        for k in ("target","projection","residual"):self.expr(name+"_"+k,d[k])
        for k in ("coefficients","residual_inner_products","error_squared","target_norm_squared","projection_norm_squared"):self.put(name+"_"+k,d[k])
        self.details[name]={"degree":degree,"interval":[str(left),str(right)],"target_coefficients":[str(rat(v)) for v in coeff],"basis":[str(v) for v in d["basis"]],"steps":d["steps"]}
        self.check(name+"_pythagoras",sp.simplify(d["target_norm_squared"]-d["projection_norm_squared"]-d["error_squared"])==0)
        return d
    def periodic(self,name,waveform,cutoff):
        d=periodic_approximation(waveform,cutoff)
        for k in ("a","b","norm_squared","target_norm_squared","error_squared"):self.put(name+"_"+k,d[k])
        for k in ("grid","values","target"):self.put(name+"_"+k,d[k],exact=False)
        self.details[name]={k:d[k] for k in ("waveform","cutoff","first_peak_time","first_peak_value","overshoot_fraction_of_jump") if k in d}
        return d
    def save(self,out,seed):
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        packet={"lesson_id":LID,"seed":seed,"arrays":self.arrays,"expressions":self.expressions,"details":self.details,"checks":self.checks}
        (out/"calculations.json").write_text(json.dumps(packet,ensure_ascii=False,indent=2),encoding="utf-8")
        summary={"lesson_id":LID,"seed":seed,"array_count":len(self.arrays),"saved_values":sum(np.asarray(z["values"]).size for z in self.arrays.values()),"exact_arrays":sum("exact" in z for z in self.arrays.values()),"expressions":len(self.expressions),"checks_passed":len(self.checks),"rref_count":sum(isinstance(z,dict) and "operations" in z for z in self.details.values()),"row_operations":sum(len(z.get("operations",[])) for z in self.details.values() if isinstance(z,dict)),"created_at":datetime.now(timezone.utc).isoformat(),"output":(out/"calculations.json").as_posix()}
        (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
        return summary
def run(out,seed=57):
    rng=np.random.default_rng(seed);r=Recorder()
    A=sp.Matrix([[1,2],[3,4]]);B=sp.Matrix([[5,6],[7,8]])
    for name,v in [("matrix_A",A),("matrix_B",B),("matrix_2A_minus_B",2*A-B),("row_vectorization_A",sp.Matrix(list(A))),("row_vectorization_B",sp.Matrix(list(B))),("frobenius_AB",sp.trace(A*B.T)),("frobenius_A_norm2",sp.trace(A*A.T))]:r.put(name,v)
    r.check("Frobenius_equals_entry_products",sp.trace(A*B.T)==sum(a*b for a,b in zip(A,B))==70)
    r.expr("pointwise_f",sp.exp(x));r.expr("pointwise_g",x*x-1);r.expr("pointwise_sum",sp.exp(x)+x*x-1)
    C=sp.Matrix([[1,0,0],[0,1,0],[0,0,1],[-1,0,0]]);r.put("trace_zero_basis",C);r.trace("trace_zero_rank",C)
    r.put("trace_zero_example",C*sp.Matrix([2,-3,5]))
    structured=sp.Matrix([[1,0],[1,1],[0,1],[0,0]]);r.put("structured_basis",structured);r.trace("structured_rank",structured)
    r.put("structured_example",structured*sp.Matrix([2,-3]))
    P=sp.Matrix([[2,0,-3],[-3,-5,2],[1,3,0]])
    r.trace("dependent_polynomials",P);relation=sp.Matrix([3,-1,2]);r.put("dependent_relation",relation);r.put("dependent_zero",P*relation);r.check("dependent_relation_exact",zero(P*relation))
    E=sp.Matrix([[1,1,1],[1,2,3],[1,4,9]])
    r.trace("exponential_independence",E);r.put("exponential_wronskian_det",E.det())
    r.check("exponential_independence_det",E.det()==2)
    beta=sp.diag(1,1,sp.Rational(1,2));r.put("coordinate_basis_beta",beta);r.put("coordinate_beta_inverse",beta.inv())
    c=sp.Matrix([2,-3,5]);r.put("coordinate_monomial_c",c);r.put("coordinate_beta_c",beta.inv()*c)
    D=derivative_matrix(2);r.put("derivative_P2",D);r.put("derivative_P2_squared",D**2);r.put("derivative_P2_cubed",D**3)
    r.put("derivative_P2_original_input",c);r.put("derivative_P2_original_output",D*c)
    r.put("derivative_P2_second_input",sp.Matrix([5,-4,3]));r.put("derivative_P2_second_output",D*sp.Matrix([5,-4,3]))
    r.put("derivative_beta",beta.inv()*D*beta);r.trace("derivative_kernel",D);r.put("derivative_kernel_basis",sp.Matrix.hstack(*D.nullspace()))
    D3=derivative_matrix(3);r.put("derivative_P3",D3);r.put("derivative_P3_to_P2",D3[:3,:])
    r.put("derivative_P3_rank_nullity",[D3.rank(),len(D3.nullspace()),4])
    r.put("integral_P2_minus1_1_row",sp.Matrix([[2,0,sp.Rational(2,3)]]))
    r.put("integral_original_poly",sp.Matrix([[2,0,sp.Rational(2,3)]])*c)
    for name,a,b,cc in [("exptrig_original",1,1,[0,1]),("exptrig_new",2,3,[2,-1])]:
        d=exponential_derivative(a,b,cc)
        for k in ("matrix","inverse","coefficients","derivative_coefficients","antiderivative_coefficients","determinant"):r.put(name+"_"+k,d[k])
        for k in ("function","derivative","antiderivative"):r.expr(name+"_"+k,d[k])
        r.check(name+"_inverse",zero(d["matrix"]*d["inverse"]-sp.eye(2)))
    for n in [1,2,3,4]:
        K=transpose_operator(n);r.put(f"transpose_K{n}",K);r.put(f"transpose_Pplus{n}",(sp.eye(n*n)+K)/2);r.put(f"transpose_Pminus{n}",(sp.eye(n*n)-K)/2)
        r.put(f"transpose_dims{n}",[(K-sp.eye(n*n)).nullspace().__len__(),(K+sp.eye(n*n)).nullspace().__len__()])
        r.check(f"transpose_twice_{n}",K*K==sp.eye(n*n))
    S,K=matrix_split(A);r.put("transpose_symmetric_part",S);r.put("transpose_skew_part",K)
    r.put("transpose_parts_inner",sp.trace(S*K.T));r.put("transpose_parts_norm2",[sp.trace(A*A.T),sp.trace(S*S.T),sp.trace(K*K.T)])
    r.check("transpose_orthogonal_split",sp.trace(S*K.T)==0 and S+K==A)
    root2=sp.sqrt(2)
    Q=sp.Matrix([[1,0,0,0],[0,1/root2,0,1/root2],[0,1/root2,0,-1/root2],[0,0,1,0]])
    r.put("transpose_eigen_Q",Q);r.put("transpose_eigen_D",Q.T*transpose_operator(2)*Q)
    r.check("transpose_eigenbasis_orthonormal",sp.simplify(Q.T*Q)==sp.eye(4))
    r.expr("transpose_charpoly",sp.factor(transpose_operator(2).charpoly(x).as_expr()))
    metric=sp.diag(1,4);u=sp.Matrix([1,1]);v=sp.Matrix([4,-1]);r.put("weighted_metric",metric);r.put("weighted_u",u);r.put("weighted_v",v)
    r.put("weighted_inner_vs_dot",[(u.T*metric*v)[0],u.dot(v)])
    G=gram_matrix(2);r.put("continuous_gram_P2",G);r.put("continuous_gram_det",G.det())
    V,Gs,rank=sample_gram(range(-10,11),2)
    r.put("sampling_nodes21",list(range(-10,11)));r.put("sampling_V21_P2",V);r.put("sampling_gram21_P2",Gs);r.put("sampling_gram21_det",Gs.det())
    r.put("sampling_sinpi_all_zero",sp.Matrix([sp.simplify(sp.sin(sp.pi*i)) for i in range(-10,11)]))
    r.expr("sampling_blind_sin",sp.sin(sp.pi*x))
    r.expr("sampling_blind_polynomial",sp.prod(x-i for i in range(-10,11)))
    for deg in [2,20,21]:
        VV,GG,rr=sample_gram(range(-10,11),deg)
        r.put(f"sampling_degree{deg}_rank_nullity",[rr,deg+1-rr]);r.check(f"sampling_rank_{deg}",rr==min(21,deg+1))
    for name,left,right in [("legendre",-1,1),("shifted",0,1)]:
        vs,qs,steps=gram_schmidt_polynomials(5,left,right);r.details[name+"_gs"]={"interval":[left,right],"steps":steps}
        coeff=sp.Matrix.hstack(*[coeff_vector(v,5) for v in vs]);qcoeff=sp.Matrix.hstack(*[coeff_vector(q,5) for q in qs]);gram=gram_matrix(5,left,right)
        r.put(name+"_orthogonal_coefficients",coeff);r.put(name+"_orthonormal_coefficients",qcoeff);r.put(name+"_norm2",[integrate_inner(v,v,left,right) for v in vs])
        r.put(name+"_basis_gram",coeff.T*gram*coeff);r.put(name+"_normalized_gram",sp.simplify(qcoeff.T*gram*qcoeff))
        for i,(v,q) in enumerate(zip(vs,qs)):r.expr(name+f"_v{i}",v);r.expr(name+f"_q{i}",q)
        r.check(name+"_gram_identity",sp.simplify(qcoeff.T*gram*qcoeff)==sp.eye(6))
    for name,coeff,deg in [("project_x3",[0,0,0,1],2),("project_x4",[0,0,0,0,1],2),("project_original_poly",[2,-3,5],2),("project_new_poly",[1,2,-1,3,-2],2)]:
        d=r.projection(name,coeff,deg)
    # |x| is integrated piecewise: odd powers cancel on the symmetric interval.
    vs,_,_=gram_schmidt_polynomials(2)
    abs_c=sp.Matrix([sp.simplify(2*sp.integrate(x*v,(x,0,1))/integrate_inner(v,v)) if sp.simplify(v.subs(x,-x)-v)==0 else 0 for v in vs])
    abs_p=sp.expand(sum(abs_c[i]*v for i,v in enumerate(vs)));abs_error=sp.simplify(2*sp.integrate((x-abs_p)**2,(x,0,1)))
    r.put("project_abs_coefficients",abs_c);r.expr("project_abs_projection",abs_p);r.put("project_abs_error_squared",abs_error)
    f=sp.exp(x);exp_c=sp.Matrix([integrate_inner(f,v)/integrate_inner(v,v) for v in vs]);exp_p=sp.expand(sum(exp_c[i]*v for i,v in enumerate(vs)))
    r.put("project_exp_coefficients",exp_c);r.expr("project_exp_projection",exp_p);r.put("project_exp_error_squared",sp.simplify(sp.integrate((f-exp_p)**2,(x,-1,1))))
    trig=[sp.Integer(1)]
    for n in range(1,5):trig.extend([sp.cos(n*x),sp.sin(n*x)])
    trigG=sp.Matrix(len(trig),len(trig),lambda i,j:sp.integrate(trig[i]*trig[j],(x,0,2*sp.pi)))
    r.put("fourier_gram_N4",trigG);r.check("fourier_orthogonality",trigG==sp.diag(2*sp.pi,*([sp.pi]*8)))
    sig=fourier_signal(1,[3,2,0],[-4,0,-1])
    for k in ("a","b","dc","norm_squared"):r.put("signal_"+k,sig[k])
    for k in ("grid","values","components"):r.put("signal_"+k,sig[k],exact=False)
    r.expr("signal_function",sig["expression"]);r.details["signal_phase_forms"]=sig["phase_forms"]
    r.put("signal_integral_coefficients",sp.Matrix([sp.integrate(sig["expression"]*g,(x,0,2*sp.pi))/trigG[i,i] for i,g in enumerate(trig[:7])]))
    for wave in ["square","sawtooth","triangle"]:
        for cut in [0,1,3,5,11,21,51]:r.periodic(f"{wave}_N{cut:02}",wave,cut)
    for n in range(1,7):
        square_b=sp.simplify((sp.integrate(sp.sin(n*x),(x,0,sp.pi))-sp.integrate(sp.sin(n*x),(x,-sp.pi,0)))/sp.pi)
        saw_b=sp.simplify(sp.integrate(x*sp.sin(n*x),(x,-sp.pi,sp.pi))/sp.pi)
        tri_a=sp.simplify(2*sp.integrate(x*sp.cos(n*x),(x,0,sp.pi))/sp.pi)
        r.put(f"fourier_integrals_n{n}",[square_b,saw_b,tri_a])
        r.check(f"fourier_coefficients_n{n}",square_b==(4/(sp.pi*n) if n%2 else 0) and saw_b==sp.Rational(2*(-1)**(n+1),n) and tri_a==2*((-1)**n-1)/(sp.pi*n*n))
    N=8;tn=sp.Matrix([2*sp.pi*j/N for j in range(N)]);f1=tn.applyfunc(sp.sin);f7=tn.applyfunc(lambda z:-sp.sin(7*z))
    r.put("alias_t8",tn);r.put("alias_sin1",f1);r.put("alias_minus_sin7",f7);r.put("alias_difference",sp.simplify(f1-f7));r.check("alias_exact_samples",zero(f1-f7))
    N=16;t=np.arange(N)*2*np.pi/N;y=fourier_signal(1,[3,2,0],[-4,0,-1],t)["values"];z=np.fft.rfft(y)/N
    aa=2*z.real;bb=-2*z.imag;aa[0]=z[0].real;bb[0]=0;aa[-1]=z[-1].real;bb[-1]=0
    r.put("dft_t16",t,exact=False);r.put("dft_samples16",y,exact=False);r.put("dft_real_coefficients",aa,exact=False);r.put("dft_sine_coefficients",bb,exact=False)
    expected_a=np.array([1,3,2,0,0,0,0,0,0.]);expected_b=np.array([0,-4,0,-1,0,0,0,0,0.])
    r.put("dft_coefficient_residual",np.r_[aa-expected_a,bb-expected_b],exact=False)
    r.check("DFT_bandlimited_recovery",np.max(np.abs(np.r_[aa-expected_a,bb-expected_b]))<1e-12)
    fresh=[]
    for k in range(8):
        degree=int(rng.integers(2,6));order=int(rng.integers(0,degree+2));cc=[int(z) for z in rng.integers(-5,6,size=degree+1)]
        DM=derivative_matrix(degree);cv=sp.Matrix(cc);ans=DM**order*cv;expected=coeff_vector(sp.diff(coeff_expr(cc),x,order),degree)
        r.put(f"fresh_derivative{k}_input",cv);r.put(f"fresh_derivative{k}_matrix",DM);r.put(f"fresh_derivative{k}_output",ans);r.put(f"fresh_derivative{k}_symbolic",expected);r.check(f"fresh_derivative{k}",ans==expected)
        fresh.append({"id":f"derivative{k}","degree":degree,"order":order,"coefficients":cc})
    for k in range(6):
        n=2+k%2;AA=sp.Matrix(rng.integers(-5,6,size=(n,n)));ss,kk=matrix_split(AA);op=transpose_operator(n)
        r.put(f"fresh_transpose{k}_A",AA);r.put(f"fresh_transpose{k}_S",ss);r.put(f"fresh_transpose{k}_K",kk);r.put(f"fresh_transpose{k}_via_operator",op*sp.Matrix(list(AA)))
        r.check(f"fresh_transpose{k}",op*sp.Matrix(list(AA))==sp.Matrix(list(AA.T)) and sp.trace(ss*kk.T)==0)
        fresh.append({"id":f"transpose{k}","size":n})
    for k in range(5):
        cc=[int(z) for z in rng.integers(-4,5,size=6)];degree=k%4;r.projection(f"fresh_projection{k}",cc,degree)
        fresh.append({"id":f"projection{k}","degree":degree,"coefficients":cc})
    r.details["fresh_cases"]=fresh
    return r.save(out,seed)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",default="experiments/output/beyond-vectors-2016/main");p.add_argument("--seed",type=int,default=57);a=p.parse_args()
    print(json.dumps(run(a.output,a.seed),ensure_ascii=False),flush=True)
