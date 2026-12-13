from pathlib import Path
import json
import sympy as s
x=s.Symbol("x",real=True)
rows=[];data={}
def pack(v):
 if isinstance(v,s.MatrixBase):return {"shape":[v.rows,v.cols],"exact":[str(s.simplify(z)) for z in v]}
 return {"expression":str(s.simplify(v))}
def check(name,actual,expected):
 if isinstance(actual,s.MatrixBase) or isinstance(expected,s.MatrixBase):
  a,b=s.Matrix(actual),s.Matrix(expected);ok=a.shape==b.shape and all(s.simplify(z)==0 for z in a-b);count=len(a)
 else:ok=s.simplify(actual-expected)==0;count=1
 rows.append({"name":name,"actual":pack(actual),"expected":pack(expected),"values":count,"passed":bool(ok)})
 assert ok,name
 return actual
def inner(f,g,a=-1,b=1,w=1):return s.simplify(s.integrate(s.expand(f*g*w),(x,a,b)))
def projection(f,degree,a=-1,b=1):
 G=s.Matrix(degree+1,degree+1,lambda i,j:inner(x**i,x**j,a,b));d=s.Matrix([inner(f,x**i,a,b) for i in range(degree+1)]);c=G.inv()*d;p=s.expand(sum(c[i]*x**i for i in range(degree+1)));r=s.expand(f-p)
 return p,inner(r,r,a,b),s.Matrix([inner(r,x**i,a,b) for i in range(degree+1)])
check("q4_polynomial_relation",(1+x)+(x+x*x)-(1+2*x+x*x),0)
check("q6_exponential_det",s.Matrix([[1,1,1],[0,1,3],[0,1,9]]).det(),6)
p=2-x+3*x*x-2*x**3;check("q7_first_derivative",s.diff(p,x),-1+6*x-6*x*x);check("q7_second",s.diff(p,x,2),6-12*x)
check("q9_integral",s.integrate(2-3*x+5*x*x,(x,-1,1)),s.Rational(22,3))
B=s.Matrix([[1,1,1],[0,1,1],[0,0,1]]);D=s.Matrix([[0,1,0],[0,0,2],[0,0,0]])
check("q10_basis_matrix",B.inv()*D*B,s.Matrix([[0,1,-1],[0,0,2],[0,0,0]]))
check("q10_coordinates",B.inv()*s.Matrix([2,-3,5]),s.Matrix([5,-8,5]))
check("q10_derivative_coordinates",B.inv()*D*s.Matrix([2,-3,5]),s.Matrix([-13,10,0]))
f=s.exp(2*x)*(2*s.cos(3*x)-s.sin(3*x));h=s.exp(2*x)*(7*s.cos(3*x)+4*s.sin(3*x))/13
check("q11_antiderivative",s.simplify(s.diff(h,x)-f),0);check("q11_derivative_coefficients",s.Matrix([[2,3],[-3,2]])*s.Matrix([2,-1]),s.Matrix([1,-8]))
A=s.Matrix([[1,2,3],[4,5,6]]);K=s.zeros(6)
for i in range(2):
 for j in range(3):K[j*2+i,i*3+j]=1
check("q13_transpose",K*s.Matrix(list(A)),s.Matrix([1,4,2,5,3,6]));data["q13_K"]=pack(K);data["q13_K_squared"]=pack(K*K)
A=s.Matrix([[2,1,-3],[5,0,4],[1,-2,7]]);S=(A+A.T)/2;J=(A-A.T)/2
check("q14_S",S,s.Matrix([[2,3,-1],[3,0,1],[-1,1,7]]));check("q14_K",J,s.Matrix([[0,-2,-2],[2,0,3],[2,-3,0]]))
check("q14_norms",s.Matrix([s.trace(A*A.T),s.trace(S*S.T),s.trace(J*J.T),s.trace(S*J.T)]),s.Matrix([109,75,34,0]))
n=5;T=s.zeros(n*n)
for i in range(n):
 for j in range(n):T[j*n+i,i*n+j]=1
check("q15_dimensions",s.Matrix([n*n-(T-s.eye(n*n)).rank(),n*n-(T+s.eye(n*n)).rank(),T.det(),s.trace(T)]),s.Matrix([15,10,1,5]))
A=s.Matrix([[1,-2],[0,3]]);B=s.Matrix([[2,1],[-1,0]])
check("q16_inner_and_norms",s.Matrix([s.trace(A*B.T),s.trace(A*A.T),s.trace(B*B.T),s.trace((A+B)*(A+B).T)]),s.Matrix([0,14,6,20]))
G=s.Matrix([[2,1],[1,2]]);u=s.Matrix([1,0]);v=s.Matrix([1,-2]);w=s.Matrix([3,1]);p=u*(u.T*G*w)[0]/(u.T*G*u)[0]
check("q17_inner_norms",s.Matrix([(u.T*G*v)[0],(u.T*G*u)[0],(v.T*G*v)[0],(w.T*G*w)[0],((w-p).T*G*(w-p))[0]]),s.Matrix([0,2,6,26,s.Rational(3,2)]))
check("q17_projection",p,s.Matrix([s.Rational(7,2),0]))
A=s.Matrix([[1,4],[0,2]]);S=(A+A.T)/2;check("q18_distance",s.trace((A-S)*(A-S).T),8)
G=s.Matrix(3,3,lambda i,j:inner(x**i,x**j));check("q19_det",G.det(),s.Rational(32,135));check("q19_norm",inner(1+2*x+3*x*x,1+2*x+3*x*x),s.Rational(184,15))
V=s.Matrix([[t**j for j in range(3)] for t in [-1,0,1]]);check("q20_gram",V.T*V,s.Matrix([[3,0,2],[0,2,0],[2,0,2]]));check("q20_det",(V.T*V).det(),4)
check("q21_norms",s.Matrix([inner(v,v) for v in [1,x,x*x-s.Rational(1,3)]]),s.Matrix([2,s.Rational(2,3),s.Rational(8,45)]))
check("q22_norms",s.Matrix([inner(v,v,0,1) for v in [1,x-s.Rational(1,2),x*x-x+s.Rational(1,6)]]),s.Matrix([1,s.Rational(1,12),s.Rational(1,180)]))
vs=[1,x,x*x-s.Rational(2,5)];GG=s.Matrix(3,3,lambda i,j:inner(vs[i],vs[j],w=1+x*x))
check("q23_weighted_gram",GG,s.diag(s.Rational(8,3),s.Rational(16,15),s.Rational(136,525)))
for name,f,expected,error in [
 ("q24",x**4,s.Rational(6,7)*x*x-s.Rational(3,35),s.Rational(128,11025)),
 ("q25",x**3,s.Rational(3,5)*x,s.Rational(8,175)),
 ("q27",1+2*x-x*x+3*x**3-2*x**4,s.Rational(41,35)+s.Rational(19,5)*x-s.Rational(19,7)*x*x,s.Rational(5048,11025))]:
 p,e,o=projection(f,2);check(name+"_projection",p,expected);check(name+"_error",e,error);check(name+"_orthogonality",o,s.zeros(3,1))
p=s.Rational(3,16)+s.Rational(15,16)*x*x;check("q26_abs_error",2*s.integrate((x-p)**2,(x,0,1)),s.Rational(1,96))
p,e,o=projection(x*x,1,0,1);check("q28_projection",p,x-s.Rational(1,6));check("q28_error",e,s.Rational(1,180));check("q28_interpolant_error",inner(x*x-x,x*x-x,0,1),s.Rational(1,30))
alpha=s.Symbol("alpha",real=True);p=s.Rational(6,7)*x*x-s.Rational(3,35)
check("q30_perturbed_error",inner(x**4-p-alpha*(1+x),x**4-p-alpha*(1+x)),s.Rational(128,11025)+s.Rational(8,3)*alpha**2)
f=1+3*s.cos(x)-4*s.sin(x)+2*s.cos(2*x)-s.sin(3*x);check("q31_energy",s.integrate(f*f,(x,0,2*s.pi)),32*s.pi)
phase=s.atan2(4,-3);check("q32_cos",5*s.cos(phase),-3);check("q32_sin",5*s.sin(phase),4);data["q32_phase_radians"]=str(s.N(phase,17))
p=4/s.pi*(s.sin(x)+s.sin(3*x)/3);check("q33_error",2*s.integrate((1-p)**2,(x,0,s.pi)),2*s.pi-160/(9*s.pi));check("q33_peak",p.subs(x,s.pi/4),8*s.sqrt(2)/(3*s.pi));data["q33_overshoot_fraction"]=str(s.N((p.subs(x,s.pi/4)-1)/2,17))
p=s.pi/2-4/s.pi*s.cos(x)-4/(9*s.pi)*s.cos(3*x);check("q34_error",2*s.integrate((x-p)**2,(x,0,s.pi)),s.pi**3/6-1312/(81*s.pi))
check("q35_alias",s.Matrix([s.simplify(-s.sin(7*2*s.pi*j/8)-s.sin(2*s.pi*j/8)) for j in range(8)]),s.zeros(8,1))
N=8;ts=[2*s.pi*j/N for j in range(N)];ys=[s.simplify(2+3*s.cos(t)-2*s.sin(2*t)+s.cos(4*t)) for t in ts]
z=s.Matrix([s.simplify(s.expand_complex(sum(ys[j]*s.exp(-2*s.pi*s.I*k*j/N) for j in range(N))/N)) for k in range(N)])
check("q36_dft",z,s.Matrix([2,s.Rational(3,2),s.I,0,1,0,-s.I,s.Rational(3,2)]));check("q36_sample_energy",sum(y*y for y in ys)/N,s.Rational(23,2))
f=2+3*s.cos(x)-2*s.sin(2*x)+s.cos(4*x);check("q36_continuous_energy",s.integrate(f*f,(x,0,2*s.pi)),22*s.pi);data["q36_samples"]=pack(s.Matrix(ys))
out=Path("experiments/output/beyond-vectors-2016/main/practice-calculations.json");record={"status":"passed","comparisons":len(rows),"compared_values":sum(z["values"] for z in rows),"checks":rows,"additional_data":data};out.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({k:record[k] for k in ["status","comparisons","compared_values"]},ensure_ascii=False),flush=True)
