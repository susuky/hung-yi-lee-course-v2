"""Exact, editable calculations for the 2022 coordinate/eigenvalue review.
Matrix arrays keep exact real entries alongside numeric values for plotting.
Polynomial coefficients are stored from the constant term upward.
"""
from pathlib import Path
import json, math, cmath
import sympy as sp
import numpy as np
LESSON="eigenvalue-polynomial-exercises-2021"
t=sp.symbols("t")
A4=[[1,6,-6,-6],[6,7,-6,-12],[3,3,-2,-6],[3,9,-9,-11]]
A3=[[-5,6,1],[-1,2,1],[-8,6,4]]
VALUES4=[-5,-2,1]
VALUES3=[2,3,-4]

def scalar(x):
    q=sp.Rational(str(x)) if isinstance(x,float) else sp.sympify(x,rational=True)
    if q.is_real is not True or q.is_finite is not True:raise ValueError("請使用有限實數。")
    return q
def mat(x):
    if isinstance(x,sp.MatrixBase):return sp.Matrix(x).applyfunc(scalar)
    if isinstance(x,(list,tuple)) and x and all(isinstance(r,(list,tuple)) and not r for r in x):return sp.zeros(len(x),0)
    return sp.Matrix(x).applyfunc(scalar)
def vec(x,n):
    M=mat(x)
    if M.shape!=(n,1):raise ValueError("向量的分量數須等於矩陣階數。")
    return M
def integer(x,minimum=0):
    q=scalar(x)
    if q.is_integer is not True or q<minimum:raise ValueError("請使用範圍內的整數。")
    return int(q)
def zmat(M):return all(sp.simplify(v)==0 for v in M)
def join(cols,n):return sp.Matrix.hstack(*cols) if cols else sp.zeros(n,0)
def square(A):
    A=mat(A)
    if A.rows!=A.cols or not A.rows:raise ValueError("這個例子使用非空方陣。")
    return A
def coefficients(poly,n=None):
    p=sp.Poly(sp.expand(poly),t);n=p.degree() if n is None else n
    return sp.Matrix([p.nth(i) for i in range(n+1)])
def polynomial(A,c):
    A=square(A);out=sp.zeros(A.rows)
    for k,a in enumerate(c):out+=scalar(a)*A**k
    return out
def polynomial_value(x,c):return sp.simplify(sum(scalar(a)*x**k for k,a in enumerate(c)))
def primitive(v):
    v=mat(v)
    if all(q.is_Rational for q in v):
        den=sp.ilcm(*[sp.denom(q) for q in v]) if len(v)>1 else sp.denom(v[0])
        v=v*den;g=sp.igcd(*[int(q) for q in v]) if len(v)>1 else abs(int(v[0]))
        if g:v=v/g
        first=next((q for q in v if q!=0),sp.Integer(1))
        if first<0:v=-v
    return v

class Packet:
    def __init__(self,label,kind):
        self.data={"label":label,"kind":kind,"exact":{},"arrays":{},"shapes":{},"info":{}}
    def put(self,key,value):
        M=mat(value) if isinstance(value,(list,tuple,sp.MatrixBase)) else sp.Matrix([[scalar(value)]])
        M=M.applyfunc(sp.simplify)
        self.data["exact"][key]=[[str(M[i,j]) for j in range(M.cols)] for i in range(M.rows)]
        self.data["arrays"][key]=[[float(M[i,j].evalf(16)) for j in range(M.cols)] for i in range(M.rows)]
        self.data["shapes"][key]=[M.rows,M.cols]
        return M
    def info(self,**kw):self.data["info"].update(kw)
    def done(self):return self.data

def eigendata(p,A,values,prefix=""):
    A=square(A);cols=[];column_values=[];spaces=[]
    for i,lam in enumerate(map(scalar,values)):
        M=A-lam*sp.eye(A.rows);N=join([primitive(v) for v in M.nullspace()],A.rows)
        if not N.cols:raise ValueError(f"{lam} 不是這個矩陣的特徵值。")
        R,piv=M.rref();p.put(prefix+f"shift_{i}",M);p.put(prefix+f"rref_{i}",R)
        p.put(prefix+f"basis_{i}",N);p.put(prefix+f"basis_residual_{i}",M*N)
        cols.extend([N[:,j] for j in range(N.cols)]);column_values.extend([lam]*N.cols)
        spaces.append({"value":str(lam),"dimension":N.cols,"pivots":list(piv),"basis":prefix+f"basis_{i}","rref":prefix+f"rref_{i}"})
    if len(set(map(str,values)))!=len(values):raise ValueError("VALUES 請各列一次互異特徵值。")
    R=join(cols,A.rows)
    if R.cols!=A.rows or R.det()==0:raise ValueError("這組 VALUES 須提供完整的特徵向量基底。")
    p.info(**{prefix+"spaces":spaces})
    return R,sp.diag(*column_values),column_values

def gram_transport_case(A,value,v):
    A=square(A);lam=scalar(value);v=vec(v,A.cols);G=A.T*A;H=A*A.T
    if lam==0 or zmat(v) or not zmat(G*v-lam*v):raise ValueError("請給 AᵀA 的非零特徵值與非零特徵向量。")
    u=A*v;back=A.T*u/lam;p=Packet("非零特徵方向經 A 搬到另一端","gram_transport")
    for k,M in [("A",A),("G",G),("H",H),("lambda",lam),("v",v),("u",u),("back",back),
        ("Gv",G*v),("Hu",H*u),("input_residual",G*v-lam*v),("output_residual",H*u-lam*u),
        ("return_residual",back-v),("v_norm_squared",(v.T*v)[0]),("u_norm_squared",(u.T*u)[0]),
        ("G_basis",join(G.nullspace(),A.rows)),("H_basis",join(H.nullspace(),A.rows))]:p.put(k,M)
    p.info(dimension=A.rows,transport_nonzero=not zmat(u),value=str(lam))
    assert not zmat(u) and zmat(H*u-lam*u) and zmat(back-v)
    return p.done()

def gram_zero_case(A):
    A=square(A);G=A.T*A;H=A*A.T;n=A.rows;p=Packet("零特徵值由兩端的核決定","gram_zero")
    NG=join([primitive(v) for v in G.nullspace()],n);NH=join([primitive(v) for v in H.nullspace()],n)
    NA=join([primitive(v) for v in A.nullspace()],n);NT=join([primitive(v) for v in A.T.nullspace()],n)
    for k,M in [("A",A),("G",G),("H",H),("G_kernel",NG),("H_kernel",NH),("A_kernel",NA),("AT_kernel",NT),
        ("A_on_G_kernel",A*NG),("AT_on_H_kernel",A.T*NH),("G_kernel_residual",G*NG),("H_kernel_residual",H*NH),
        ("determinants",[[A.det(),G.det(),H.det()]]),("ranks",[[A.rank(),G.rank(),H.rank()]])]:p.put(k,M)
    p.info(dimension=n,zero_appears=NG.cols>0,nullity=NG.cols)
    assert NG.cols==NH.cols==n-A.rank() and zmat(A*NG) and zmat(A.T*NH)
    assert G.det()==H.det()==A.det()**2
    return p.done()

def spectral_case(A,values,poly_coefficients):
    A=square(A);p=Packet("沿同一組方向計算反矩陣、平方與多項式","spectral")
    R,D,vals=eigendata(p,A,values);F=polynomial(A,poly_coefficients);fd=[polynomial_value(v,poly_coefficients) for v in vals]
    inverse_defined=A.det()!=0;Inv=A.inv() if inverse_defined else sp.zeros(0)
    for k,M in [("A",A),("R",R),("R_inverse",R.inv()),("D",D),("A2",A*A),("F",F),
        ("poly_coefficients",sp.Matrix(list(map(scalar,poly_coefficients)))),("mapped_values",sp.Matrix(fd)),
        ("original_values",sp.Matrix(vals)),("squared_values",sp.Matrix([v*v for v in vals])),
        ("AR_residual",A*R-R*D),("A2R_residual",A*A*R-R*D**2),
        ("FR_residual",F*R-R*sp.diag(*fd)),("charpoly_coefficients",coefficients((A-t*sp.eye(A.rows)).det())),
        ("inverse",Inv),("inverse_values",sp.Matrix([1/v for v in vals]) if inverse_defined else sp.zeros(0,1)),
        ("inverse_residual",Inv*R-R*D.inv() if inverse_defined else sp.zeros(0))]:p.put(k,M)
    p.info(dimension=A.rows,inverse_defined=inverse_defined,polynomial=str(sum(scalar(c)*t**k for k,c in enumerate(poly_coefficients))),
           characteristic_polynomial=str(sp.factor((A-t*sp.eye(A.rows)).det())))
    assert zmat(A*R-R*D) and zmat(F*R-R*sp.diag(*fd))
    return p.done()

def projector_case(B,keep,x):
    B=square(B);n=B.rows
    if B.det()==0:raise ValueError("B 的欄須形成基底。")
    flags=[integer(k) for k in keep]
    if len(flags)!=n or any(k not in [0,1] for k in flags):raise ValueError("KEEP 逐欄使用 0 或 1。")
    x=vec(x,n);D=sp.diag(*flags);P=B*D*B.inv();y=P*x;z=x-y;p=Packet("一次作用把向量拆成保留與歸零兩部分","projector")
    image=join([B[:,i] for i in range(n) if flags[i]],n);kernel=join([B[:,i] for i in range(n) if not flags[i]],n)
    for k,M in [("B",B),("keep",sp.Matrix(flags)),("P",P),("D",D),("x",x),("kept",y),("removed",z),
        ("coordinates",B.inv()*x),("image_basis",image),("kernel_basis",kernel),("P_squared",P*P),
        ("idempotent_residual",P*P-P),("kept_residual",P*y-y),("removed_residual",P*z),
        ("sum_residual",y+z-x),("image_residual",P*image-image),("kernel_residual",P*kernel)]:p.put(k,M)
    p.info(dimension=n,rank=sum(flags),zero_dimension=n-sum(flags),has_zero=0 in flags,has_one=1 in flags,orthogonal=zmat(P-P.T))
    assert zmat(P*P-P) and zmat(P*y-y) and zmat(P*z)
    return p.done()

def companion_case(n,a,x,steps):
    n=integer(n,2);a=scalar(a);steps=integer(steps);x=vec(x,n);C=sp.zeros(n)
    for i in range(n-1):C[i+1,i]=1
    C[0,n-1]=a;p=Packet("循環矩陣把多項式變成具體動作","companion")
    states=join([C**k*x for k in range(steps+1)],n)
    pc=sp.expand((C-t*sp.eye(n)).det());qc=sp.expand((C*C-t*sp.eye(n)).det())
    radius=abs(float(a))**(1/n) if a else 0.;angle=0. if a>=0 else math.pi
    roots=[radius*cmath.exp(1j*(angle+2*math.pi*k)/n) for k in range(n)]
    root_xy=sp.Matrix([[z.real for z in roots],[z.imag for z in roots]])
    squared_xy=sp.Matrix([[(z*z).real for z in roots],[(z*z).imag for z in roots]])
    for k,M in [("C",C),("a",a),("x",x),("states",states),("C_to_n",C**n),("cycle_residual",C**n-a*sp.eye(n)),
        ("C_squared",C*C),("charpoly_coefficients",coefficients(pc,n)),("squared_coefficients",coefficients(qc,n)),
        ("roots_xy",root_xy),("squared_roots_xy",squared_xy),
        ("root_equation_real",sp.Matrix([(z**n-complex(float(a))).real for z in roots])),
        ("root_equation_imag",sp.Matrix([(z**n-complex(float(a))).imag for z in roots]))]:p.put(k,M)
    p.info(dimension=n,steps=steps,characteristic_polynomial=str(pc),squared_polynomial=str(qc),root_coordinates="numerical approximation",coefficient=str(a))
    assert zmat(C**n-a*sp.eye(n))
    assert sp.expand(pc-((-1)**n)*(t**n-a))==0
    return p.done()

def square_polynomial_case(poly_coefficients):
    c=list(map(scalar,poly_coefficients));n=len(c)-1
    if n<1 or c[-1]!=(-1)**n:raise ValueError("係數由常數項往上列；最高次須符合 det(A−tI) 的 (−1)^n。")
    s=sp.symbols("s");p=sum(c[k]*s**k for k in range(n+1));product=sp.Poly(sp.expand(p*p.subs(s,-s)),s)
    assert all(product.nth(k)==0 for k in range(1,2*n+1,2))
    q=sum(product.nth(2*k)*t**k for k in range(n+1))
    C=sp.zeros(n);monic=[(-1)**n*v for v in c]
    for i in range(n-1):C[i+1,i]=1
    for i in range(n):C[i,n-1]=-monic[i]
    packet=Packet("以 s² 代入，整段運算都保留整數次方","square_polynomial")
    for k,M in [("input_coefficients",sp.Matrix(c)),("product_coefficients",sp.Matrix([product.nth(k) for k in range(2*n+1)])),
        ("output_coefficients",coefficients(q,n)),("example_matrix",C),("example_square",C*C),
        ("det_trace",[[c[0],(-1)**(n-1)*c[n-1]]]),
        ("direct_input_coefficients",coefficients((C-t*sp.eye(n)).det(),n)),
        ("direct_output_coefficients",coefficients((C*C-t*sp.eye(n)).det(),n))]:packet.put(k,M)
    packet.info(dimension=n,input_polynomial=str(p.subs(s,t)),product=str(product.as_expr()),output_polynomial=str(q))
    assert sp.expand((C-t*sp.eye(n)).det()-p.subs(s,t))==0
    assert sp.expand((C*C-t*sp.eye(n)).det()-q)==0
    return packet.done()

def dual_case(A,values,scales):
    A=square(A);p=Packet("右基底的反矩陣逐列讀出左特徵方向","dual")
    R,D,vals=eigendata(p,A,values);scales=list(map(scalar,scales))
    if len(scales)!=A.rows or 0 in scales:raise ValueError("每個右特徵方向各給一個非零倍率。")
    R=R*sp.diag(*scales);U=R.inv().T
    for k,M in [("A",A),("R",R),("U",U),("R_inverse",R.inv()),("D",D),("scales",sp.Matrix(scales)),
        ("right_residual",A*R-R*D),("left_residual",A.T*U-U*D),("pairing",U.T*R),
        ("pairing_residual",U.T*R-sp.eye(A.rows))]:p.put(k,M)
    p.info(dimension=A.rows,values=list(map(str,vals)),characteristic_polynomial=str(sp.factor((A-t*sp.eye(A.rows)).det())))
    assert zmat(A*R-R*D) and zmat(A.T*U-U*D) and U.T*R==sp.eye(A.rows)
    return p.done()

def collision_case(A,values,poly_coefficients,weights,transpose=True):
    A=square(A);p=Packet("多項式把不同倍率送進同一個特徵空間","collision")
    R,D,vals=eigendata(p,A,values);S=R.inv().T if transpose else R
    F0=polynomial(A,poly_coefficients);F=F0.T if transpose else F0
    mapped=[polynomial_value(v,poly_coefficients) for v in vals];c=vec(weights,A.rows);x=S*c
    active=list(dict.fromkeys(str(mapped[i]) for i in range(A.rows) if c[i]!=0))
    is_eigenvector=len(active)==1 and not zmat(x);mu=scalar(active[0]) if is_eigenvector else sp.Integer(0)
    spaces=[]
    for i,value in enumerate(dict.fromkeys(mapped)):
        indices=[j for j,w in enumerate(mapped) if w==value];N=S[:,indices];M=F-value*sp.eye(A.rows);RR,piv=M.rref()
        p.put(f"eigenspace_{i}",N);p.put(f"eigenspace_shift_{i}",M);p.put(f"eigenspace_rref_{i}",RR)
        p.put(f"eigenspace_residual_{i}",M*N)
        spaces.append({"value":str(value),"dimension":N.cols,"basis":f"eigenspace_{i}","indices":indices})
        assert len(M.nullspace())==N.cols and zmat(M*N)
    for k,M in [("A",A),("F",F),("basis",S),("original_values",sp.Matrix(vals)),("mapped_values",sp.Matrix(mapped)),
        ("poly_coefficients",sp.Matrix(list(map(scalar,poly_coefficients)))),("weights",c),("x",x),("Fx",F*x),
        ("original_action",A.T*x if transpose else A*x),("F_basis_residual",F*S-S*sp.diag(*mapped)),
        ("eigenvalue_if_single",mu),("chosen_residual",F*x-mu*x if is_eigenvector else sp.zeros(0,1))]:p.put(k,M)
    p.info(dimension=A.rows,transpose=bool(transpose),spaces=spaces,is_eigenvector=is_eigenvector,
           active_mapped_values=active,polynomial=str(sum(scalar(a)*t**k for k,a in enumerate(poly_coefficients))))
    return p.done()

def mode_case(A,values,x,power,side):
    A=square(A);p=Packet(("左基底讀係數，右基底把輸出組回來" if side=="right" else "右基底讀係數，左基底把輸出組回來"),"modes")
    R,D,vals=eigendata(p,A,values);power=integer(power)
    if side not in ["right","left"]:raise ValueError("SIDE 使用 right 或 left。")
    S=R if side=="right" else R.inv().T;operator=A if side=="right" else A.T
    x=vec(x,A.rows);c=S.inv()*x;updated=D**power*c
    for k,M in [("A",A),("operator",operator),("basis",S),("readout",S.inv()),("D",D),("x",x),
        ("coordinates",c),("updated_coordinates",updated),("components",S*sp.diag(*list(c))),
        ("output_components",S*sp.diag(*list(updated))),("output",operator**power*x),
        ("reconstructed",S*updated),("input_residual",S*c-x),("output_residual",S*updated-operator**power*x)]:p.put(k,M)
    p.info(dimension=A.rows,power=power,side=side,values=list(map(str,vals)))
    assert zmat(S*c-x) and zmat(S*updated-operator**power*x)
    return p.done()

def build():
    return {
      "gram_eight":gram_transport_case([[2,1],[2,-1]],8,[1,0]),
      "gram_two":gram_transport_case([[2,1],[2,-1]],2,[0,1]),
      "gram_singular_five":gram_transport_case([[1,2],[0,0]],5,[1,2]),
      "gram_zero":gram_zero_case([[1,2],[0,0]]),
      "four_matrix":spectral_case(A4,VALUES4,[0,2,0,1]),
      "oblique_projector":projector_case([[1,-2],[0,1]],[1,0],[1,3]),
      "zero_projector":projector_case([[1,-2],[0,1]],[0,0],[1,3]),
      "identity_projector":projector_case([[1,-2],[0,1]],[1,1],[1,3]),
      "fifth_cycle":companion_case(5,2,[1,0,0,0,0],6),
      "fourth_cycle":companion_case(4,2,[1,0,0,0],5),
      "fifth_polynomial":square_polynomial_case([2,0,0,0,0,-1]),
      "fourth_polynomial":square_polynomial_case([-2,0,0,0,1]),
      "three_dual":dual_case(A3,VALUES3,[1,1,1]),
      "three_collision":collision_case(A3,VALUES3,[0,2,1],[1,0,1],True),
      "three_modes":mode_case(A3,VALUES3,[2,-1,3],2,"right")
    }
def statistics(cases):
    return {"packets":len(cases),"arrays":sum(len(p["arrays"]) for p in cases.values()),
      "values":sum(s[0]*s[1] for p in cases.values() for s in p["shapes"].values())}
def save_bundle(cases,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    result={"lesson":LESSON,"packets":cases,"statistics":statistics(cases),"coefficients_order":"constant_first"}
    (out/"calculations.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    arrays={name+"__"+key:np.array(v,float).reshape(p["shapes"][key]) for name,p in cases.items() for key,v in p["arrays"].items()}
    np.savez_compressed(out/"arrays.npz",**arrays)
    return result
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--out",default="experiments/output/coordinate-eigen-review2022/main")
    args=parser.parse_args();result=save_bundle(build(),args.out);print(json.dumps(result["statistics"]),flush=True)
