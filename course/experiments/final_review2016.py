"""Editable calculations for the 2016 final review; exact values and sampled curves."""
from pathlib import Path
import argparse,json
import numpy as np
import sympy as sp
x,t=sp.symbols("x t",real=True)

def rat(v):
    if isinstance(v,(sp.Basic,int,np.integer)):return sp.sympify(v)
    return sp.Rational(str(v))
def matrix(v):return sp.Matrix([[rat(a) for a in row] for row in v])
def coeff(poly,var=t):return sp.Matrix(sp.Poly(sp.expand(poly),var).all_coeffs())
def sample(expr,grid):
    y=sp.lambdify(x,expr,"numpy")(grid)
    return np.full_like(grid,float(y)) if np.ndim(y)==0 else np.asarray(y,dtype=float)
def nil(n,w):
    A=sp.zeros(n)
    for i in range(n-1):A[i,i+1]=w
    return A
def nonnegative_integer(n,maximum=12):
    if isinstance(n,bool) or int(n)!=n or n<0 or n>maximum:raise ValueError(f"integer from 0 to {maximum} required")
    return int(n)
def char(A):return sp.expand((A-t*sp.eye(A.rows)).det())
def polynomial_matrix(A,p):
    z=sp.zeros(A.rows)
    for k,c in enumerate(reversed(sp.Poly(p,t).all_coeffs())):z+=c*A**k
    return sp.simplify(z)
def eigen_pair(a=3,b=-2,scale=-2):
    a,b,c=map(rat,(a,b,scale));A=sp.Matrix([[a,1],[0,a+1]]);B=sp.Matrix([[b,2],[0,b-1]]);v=sp.Matrix([1,0])
    return {"A":A,"B":B,"v":v,"scaled_v":c*v,"Av":A*v,"Bv":B*v,"sum_v":(A+B)*v,"product_v":A*B*v,
            "sum_eigenvalue":a+b,"product_eigenvalue":a*b,"commutator":A*B-B*A,
            "sum_residual":(A+B)*v-(a+b)*v,"product_residual":A*B*v-a*b*v,"scaled_is_eigenvector":int(c!=0)}
def nilpotent(n=4,weight=2):
    n=nonnegative_integer(n,8)
    if n<1:raise ValueError("n must be positive")
    w=rat(weight);A=nil(n,w);v=sp.eye(n)[:,n-1];out={"A":A,"v":v,"char_coeff":coeff(char(A)),"chain":sp.Matrix.hstack(*[A**k*v for k in range(n+1)])}
    out["ranks"]=sp.Matrix([ (A**k).rank() for k in range(n+1)])
    out["power_norm2"]=sp.Matrix([sum(z*z for z in A**k) for k in range(n+1)])
    for k in range(n+1):out[f"power_{k}"]=A**k
    return out
def sign_transpose(diagonal=(-2,1,4),shear=2):
    vals=list(map(rat,diagonal));n=len(vals)
    if not 1<=n<=5:raise ValueError("one to five diagonal values required")
    A=sp.diag(*vals)
    for k in range(n-1):A[k,k+1]=rat(shear)
    p=char(A);q=char(-A);grid=np.linspace(float(min(vals)-3),float(max(vals)+3),241)
    return {"A":A,"transpose":A.T,"negative":-A,"char_coeff":coeff(p),"transpose_coeff":coeff(char(A.T)),
            "negative_coeff":coeff(q),"negative_identity":coeff(sp.expand(q-(-1)**n*p.subs(t,-t))),
            "eigenvalues":sp.Matrix(vals),"negative_eigenvalues":sp.Matrix([-v for v in vals]),
            "t_grid":grid,"p_curve":np.array([float(p.subs(t,z)) for z in grid]),"negative_curve":np.array([float(q.subs(t,z)) for z in grid])}
def similarity(shear=2,second_shear=-1,lam=3,other=-2):
    s,h,l,m=map(rat,(shear,second_shear,lam,other));P=sp.Matrix([[1,s,0],[0,1,h],[0,0,1]]);D=sp.diag(l,l,m)
    A=P*D*P.inv();B=P.inv()*D*P;E=sp.eye(3) if l==m else sp.eye(3)[:,:2];F=P.inv()*E
    return {"P":P,"Pinv":P.inv(),"D":D,"A_PDPinv":A,"A_PinvDP":B,"right_columns":P.inv(),"wrong_columns":P,
            "correct_residual":B*P.inv()-P.inv()*D,"wrong_residual":B*P-P*D,
            "source_basis":E,"mapped_basis":F,"basis_residual":B*F-l*F,"basis_rank":F.rank(),
            "source_eigenspace_dimension":3 if l==m else 2,"target_eigenspace_dimension":3 if l==m else 2}
def multiplicity(lam=3,link=1):
    l,h=map(rat,(lam,link));A=sp.Matrix([[l,h],[0,l]]);K=A-l*sp.eye(2);basis=K.nullspace()
    return {"A":A,"shift":K,"char_coeff":coeff(char(A)),"algebraic":2,"geometric":len(basis),
            "basis":sp.Matrix.hstack(*basis),"diagonalizable":int(h==0),"square_shift":K*K}
def rotation(scale=2):
    a=rat(scale);A=sp.Matrix([[0,-a],[a,0]]);grid=np.linspace(0,2*np.pi,241);circle=np.vstack([np.cos(grid),np.sin(grid)])
    return {"A":A,"char_coeff":coeff(char(A)),"square":A*A,"circle":circle,"output":np.array(A,dtype=float)@circle,
            "real_eigenvectors_dimension":2 if a==0 else 0,"complex_eigenvalues_real":sp.zeros(2,1),"complex_eigenvalues_imag":sp.Matrix([a,-a])}
def cayley(a=2,b=3,c=1,d=4,max_power=8):
    n=nonnegative_integer(max_power,20);A=matrix([[a,b],[c,d]]);p=char(A);tr=sp.trace(A);det=A.det()
    out={"A":A,"char_coeff":coeff(p),"polynomial_residual":polynomial_matrix(A,p),"trace":tr,"det":det}
    norms=[]
    for k in range(n+1):
        out[f"power_{k}"]=A**k;norms.append(sum(v*v for v in A**k))
    out["power_norm2"]=sp.Matrix(norms)
    out["recurrence_residuals"]=sp.Matrix.hstack(*[sp.Matrix(A**(k+2)-tr*A**(k+1)+det*A**k).reshape(4,1) for k in range(max(0,n-1))]) if n>=2 else sp.zeros(4,0)
    return out
def closure(n=3,scalar=2):
    n=nonnegative_integer(n,8)
    if n<1:raise ValueError("n must be positive")
    c=rat(scalar);A=sp.diag(*([1]*(n-1)+[0]));B=sp.diag(*([0]*(n-1)+[1])) if n>1 else sp.zeros(1)
    P=sp.eye(n);P[-1,-1]=0 if n>1 else 1
    return {"singular_A":A,"singular_B":B,"sum":A+B,"determinants":sp.Matrix([A.det(),B.det(),(A+B).det()]),
            "P":P,"scaled_P":c*P,"idempotent_residual":(c*P)**2-c*P,"scalar":c,"singular_set_is_subspace":int(n==1)}
def evaluation(s1=0,s2=2):
    a,b=map(rat,(s1,s2));grid=np.linspace(min(float(a),float(b))-1,max(float(a),float(b))+1,241)
    if a==b:f=x-a;g=2*(x-a)
    else:f=(x-b)/(a-b);g=(x-a)/(b-a)
    values=sp.Matrix([[f.subs(x,a),f.subs(x,b)],[g.subs(x,a),g.subs(x,b)],[(f+g).subs(x,a),(f+g).subs(x,b)]])
    return {"points":sp.Matrix([a,b]),"values":values,"products":sp.Matrix([values[k,0]*values[k,1] for k in range(3)]),
            "same_point":int(a==b),"grid":grid,"f":sample(f,grid),"g":sample(g,grid),"sum":sample(f+g,grid),
            "f_coeff":coeff(f,x),"g_coeff":coeff(g,x)}
def integration(coefficients=(2,-1,3),a=-1,b=2):
    aa,bb=map(rat,(a,b))
    if not aa<bb:raise ValueError("a must be smaller than b")
    cs=list(map(rat,coefficients))
    if not 1<=len(cs)<=8:raise ValueError("one to eight coefficients required")
    p=sum(c*x**i for i,c in enumerate(cs));F=sp.integrate(p,(x,aa,x));h=x-(aa+bb)/2;grid=np.linspace(float(aa),float(bb),241)
    return {"coefficients":sp.Matrix(cs),"bounds":sp.Matrix([aa,bb]),"fixed_integral":sp.integrate(p,(x,aa,bb)),
            "integral_coeff":coeff(F,x),"derivative_residual":coeff(sp.diff(F,x)-p,x),"anchor":F.subs(x,aa),
            "fixed_kernel_integral":sp.integrate(h,(x,aa,bb)),"grid":grid,"p":sample(p,grid),"F":sample(F,grid),"kernel_function":sample(h,grid)}
def ode(omega=3,c1=1,c2=-1):
    w,a,b=map(rat,(omega,c1,c2))
    if w<=0:raise ValueError("omega must be positive")
    yp=-x*sp.cos(w*x)/(2*w);y=yp+a*sp.cos(w*x)+b*sp.sin(w*x);g=sp.sin(w*x);grid=np.linspace(0,2*np.pi/float(w)*2,321)
    L=lambda z:sp.simplify(sp.diff(z,x,2)+w*w*z)
    return {"parameters":sp.Matrix([w,a,b]),"grid":grid,"particular":sample(yp,grid),"solution":sample(y,grid),
            "homogeneous":sample(y-yp,grid),"rhs":sample(g,grid),"sum_rhs":sample(2*g,grid),
            "particular_residual":sp.simplify(L(yp)-g),"solution_residual":sp.simplify(L(y)-g),"difference_residual":L(y-yp),
            "zero_is_solution":0,"at_zero":sp.Matrix([yp.subs(x,0),y.subs(x,0)])}
def skew(coefficients=(2,-3,1)):
    if len(coefficients)!=3:raise ValueError("three coefficients required")
    cs=list(map(rat,coefficients));basis=[]
    for i,j in [(0,1),(0,2),(1,2)]:
        E=sp.zeros(3);E[i,j]=1;E[j,i]=-1;basis.append(E)
    A=sum((c*E for c,E in zip(cs,basis)),sp.zeros(3));C=sp.Matrix.hstack(*[E.reshape(9,1) for E in basis])
    return {"coefficients":sp.Matrix(cs),"A":A,"basis_0":basis[0],"basis_1":basis[1],"basis_2":basis[2],
            "basis_columns":C,"basis_rank":C.rank(),"transpose_residual":A.T+A,"basis_gram":C.T*C}
def polynomial_kernel(degree=4,root=1):
    n=nonnegative_integer(degree,8);r=rat(root);E=sp.Matrix([[r**k for k in range(n+1)]]);B=sp.zeros(n+1,n)
    for k in range(n):B[k,k]=-r;B[k+1,k]=1
    grid=np.linspace(float(r)-1.5,float(r)+1.5,201);curves=np.array([sample(x**k*(x-r),grid) for k in range(n)]) if n else np.zeros((0,len(grid)))
    return {"degree":n,"root":r,"evaluation":E,"basis":B,"kernel_residual":E*B,"basis_rank":B.rank(),"dimension":n,"grid":grid,"curves":curves}
def derivative(degree=3,leading=1):
    n=nonnegative_integer(degree,8);D=sp.zeros(n+1)
    for k in range(1,n+1):D[k-1,k]=k
    a=rat(leading);p=a*x**n;grid=np.linspace(-1.2,1.2,241)
    out={"degree":n,"D":D,"char_coeff":coeff(char(D)),"kernel_basis":sp.Matrix.hstack(*D.nullspace()),"kernel_dimension":len(D.nullspace()),
         "grid":grid,"curves":np.array([sample(sp.diff(p,x,k),grid) for k in range(n+2)])}
    for k in range(n+2):out[f"power_{k}"]=D**k
    out["power_ranks"]=sp.Matrix([(D**k).rank() for k in range(n+2)])
    return out
def exponential(rate=1,amplitude=2):
    a,c=map(rat,(rate,amplitude));f=c*sp.exp(a*x);grid=np.linspace(-2,2,241)
    return {"rate":a,"amplitude":c,"grid":grid,"f":sample(f,grid),"derivative":sample(sp.diff(f,x),grid),
            "residual":sp.simplify(sp.diff(f,x)-a*f),"is_eigenfunction":int(c!=0)}
def coordinate_metric(shear=1,scale=2):
    s,a=map(rat,(shear,scale))
    if a==0:raise ValueError("basis scale must be nonzero")
    P=sp.Matrix([[1,s],[0,a]]);G=P.inv().T*P.inv();angle=np.linspace(0,2*np.pi,241);circle=np.vstack([np.cos(angle),np.sin(angle)])
    return {"P":P,"Pinv":P.inv(),"G":G,"basis_gram":P.T*G*P,"ordinary_basis_gram":P.T*P,"circle":circle,
            "metric_unit_curve":np.array(P,dtype=float)@circle,"det_G":G.det(),"eigenvalues":np.linalg.eigvalsh(np.array(G,dtype=float))}
def transform_metric(a=2,shear=1,scale=1):
    A=matrix([[a,shear],[0,scale]]);G=A.T*A;line=np.linspace(-2.5,2.5,101);X,Y=np.meshgrid(line,line);v=np.stack([X,Y],axis=-1);gn=np.array(G,dtype=float)
    Z=np.einsum("...i,ij,...j->...",v,gn,v);basis=A.nullspace()
    return {"A":A,"G":G,"rank":A.rank(),"positive_definite":int(A.rank()==2),"null_basis":sp.Matrix.hstack(*basis) if basis else sp.zeros(2,0),
            "eigenvalues":np.linalg.eigvalsh(gn),"grid":line,"quadratic":Z}
def symmetric_skew(off=1,skew_part=2):
    r,k=map(rat,(off,skew_part))
    if not abs(r)<2:raise ValueError("abs(off) must be smaller than 2")
    S=sp.Matrix([[2,r],[r,2]]);K=sp.Matrix([[0,k],[-k,0]]);A=S+K;angle=np.linspace(0,2*np.pi,241);U=np.vstack([np.cos(angle),np.sin(angle)])
    return {"S":S,"K":K,"A":A,"pairings":A.T,"symmetric":int(k==0),"quadratic_difference":sp.expand((sp.Matrix([x,t]).T*K*sp.Matrix([x,t]))[0]),
            "min_quadratic_on_unit_circle":2-abs(r),"angle":angle,"circle_quadratic":np.einsum("ij,ik,jk->k",np.array(A,dtype=float),U,U)}
def partial_integral(cutoff=1,power=1,measure_end=1,domain_end=2):
    c,m,d=map(rat,(cutoff,measure_end,domain_end));p=nonnegative_integer(power,6)
    if p<1 or not (0<=c<=d and 0<=m<=d and d>0):raise ValueError("positive power, 0<=cutoff,measure_end<=domain_end required")
    grid=np.linspace(0,float(d),321);f=np.maximum(grid-float(c),0)**p
    partial=sp.Max(m-c,0)**(2*p+1)/(2*p+1);full=(d-c)**(2*p+1)/(2*p+1)
    return {"cutoff":c,"power":p,"measure_end":m,"domain_end":d,"partial_norm2":partial,"full_norm2":full,
            "function_is_zero":int(c==d),"grid":grid,"f":f,"square":f*f}
def polynomial_inner(degree=3,a=0,b=1,seed=78):
    n=nonnegative_integer(degree,6);aa,bb=map(rat,(a,b))
    if not aa<bb:raise ValueError("a must be smaller than b")
    G=sp.Matrix(n+1,n+1,lambda i,j:(bb**(i+j+1)-aa**(i+j+1))/(i+j+1));rng=np.random.default_rng(seed);cs=sp.Matrix([int(z) for z in rng.integers(-3,4,size=n+1)])
    if all(z==0 for z in cs):cs[0]=1
    p=sum(cs[k]*x**k for k in range(n+1));integral=sp.integrate(p*p,(x,aa,bb));grid=np.linspace(float(aa),float(bb),241)
    return {"degree":n,"bounds":sp.Matrix([aa,bb]),"G":G,"leading_minors":sp.Matrix([G[:k,:k].det() for k in range(1,n+2)]),
            "coefficients":cs,"quadratic":(cs.T*G*cs)[0],"integral":integral,"identity_residual":sp.simplify((cs.T*G*cs)[0]-integral),
            "grid":grid,"p":sample(p,grid),"square":sample(p*p,grid)}
FUNCTIONS={f.__name__:f for f in [eigen_pair,nilpotent,sign_transpose,similarity,multiplicity,rotation,cayley,closure,evaluation,integration,ode,skew,polynomial_kernel,derivative,exponential,coordinate_metric,transform_metric,symmetric_skew,partial_integral,polynomial_inner]}
DEFAULTS=[
("eigen_pair",{}),("nilpotent",{}),("sign_transpose",{}),("similarity",{}),("multiplicity",{}),("rotation",{}),
("cayley",{}),("closure",{}),("evaluation",{}),("integration",{}),("ode",{}),("skew",{}),("polynomial_kernel",{}),
("derivative",{}),("exponential",{}),("coordinate_metric",{}),("transform_metric",{}),("symmetric_skew",{}),("partial_integral",{}),("polynomial_inner",{})]
class Store:
    def __init__(self):self.arrays={};self.exact={};self.float_keys=[]
    def put(self,prefix,values):
        keys=[]
        for name,v in values.items():
            key=prefix+"_"+name
            if isinstance(v,np.ndarray):
                a=np.array(v,dtype=float);self.float_keys.append(key)
            else:
                M=v if isinstance(v,sp.MatrixBase) else sp.Matrix([v]);a=np.array(M.evalf(),dtype=float)
                self.exact[key]={"shape":list(M.shape),"values":[str(z) for z in M]}
            self.arrays[key]=a;keys.append(key)
        return keys
    def save(self,out,cases,seed):
        out=Path(out);out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"arrays.npz",**self.arrays)
        report={"seed":seed,"cases":cases,"exact_arrays":self.exact,"float_keys":self.float_keys,"array_count":len(self.arrays),
                "saved_values":sum(a.size for a in self.arrays.values()),"exact_array_count":len(self.exact),"float_array_count":len(self.float_keys),"training_updates":0}
        (out/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8");return report
def build(out,seed=78,fresh_count=8):
    S=Store();cases=[]
    for kind,params0 in DEFAULTS:
        params=dict(params0)
        if kind=="polynomial_inner":params["seed"]=seed
        values=FUNCTIONS[kind](**params);keys=S.put(kind,values);cases.append({"name":kind,"kind":kind,"parameters":params,"array_keys":keys})
    rng=np.random.default_rng(seed)
    for i in range(fresh_count):
        params={k:int(z) for k,z in zip(["a","b","c","d"],rng.integers(-4,5,size=4))};params["max_power"]=5
        name=f"fresh_{i:02d}";keys=S.put(name,cayley(**params));cases.append({"name":name,"kind":"cayley","parameters":params,"array_keys":keys})
    report=S.save(out,cases,seed);return report,S.arrays
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",default="experiments/output/final-review-2016/main");ap.add_argument("--seed",type=int,default=78);args=ap.parse_args()
    report,_=build(args.out,args.seed);print(json.dumps({k:v for k,v in report.items() if k not in ["exact_arrays","float_keys","cases"]},ensure_ascii=False))
