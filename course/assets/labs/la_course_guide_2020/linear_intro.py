"""Six small calculations accompanying the 2020 linear-algebra course guide."""
from fractions import Fraction as F
from pathlib import Path
import argparse, cmath, json, math

def q(x):
    return F(str(x))
def vec(xs):
    return [q(x) for x in xs]
def encode(x):
    if isinstance(x, F):
        return {"value":float(x),"exact":str(x)}
    if isinstance(x, complex):
        return {"real":x.real,"imag":x.imag}
    if isinstance(x, dict):
        return {k:encode(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):
        return [encode(v) for v in x]
    return x
def mv(A,x):
    return [sum((q(a)*q(b) for a,b in zip(row,x)),F(0)) for row in A]
def add(u,v):
    return [a+b for a,b in zip(u,v)]
def scale(a,u):
    return [a*x for x in u]
def T(A):
    return [list(row) for row in zip(*A)]

def score(c):
    h=sorted(vec(c["homework"]),reverse=True)
    exam=q("0.35")*(q(c["midterm"])+q(c["final"]))
    hw=q("0.06")*sum(h[:5],F(0))
    return {"sorted_homework":h,"selected":h[:5],"excluded":h[5],
            "selected_sum":sum(h[:5],F(0)),"exam_contribution":exam,
            "homework_contribution":hw,"weighted_total":exam+hw}
def linear(c):
    A=[vec(row) for row in c["matrix"]]
    u,v=vec(c["u"]),vec(c["v"])
    a,b=q(c["a"]),q(c["b"])
    Fu,Fv=mv(A,u),mv(A,v)
    w=add(scale(a,u),scale(b,v))
    det=u[0]*v[1]-v[0]*u[1]
    Uinv=[[v[1]/det,-v[0]/det],[-u[1]/det,u[0]/det]]
    Y=[[Fu[i],Fv[i]] for i in range(len(Fu))]
    recovered=[[sum(Y[i][k]*Uinv[k][j] for k in range(2)) for j in range(2)] for i in range(len(Y))]
    return {"u":u,"v":v,"Fu":Fu,"Fv":Fv,"a":a,"b":b,"combined_input":w,
            "direct_output":mv(A,w),"combined_outputs":add(scale(a,Fu),scale(b,Fv)),
            "input_determinant":det,"inverse_input_matrix":Uinv,"recovered_matrix":recovered,
            "probe":vec(c["probe"]),"probe_output":mv(recovered,vec(c["probe"]))}
def square(c):
    x,k,u,v=(q(c[n]) for n in ["x","k","u","v"])
    return {"x":x,"k":k,"F_kx":(k*x)**2,"k_Fx":k*x*x,
            "homogeneity_difference":(k*x)**2-k*x*x,
            "u":u,"v":v,"F_u_plus_v":(u+v)**2,"Fu_plus_Fv":u*u+v*v,
            "additivity_difference":2*u*v}
def transpose(c):
    A,B=[vec(row) for row in c["A"]],[vec(row) for row in c["B"]]
    k=q(c["k"]); total=[add(a,b) for a,b in zip(A,B)]
    AT,BT=T(A),T(B)
    return {"A_plus_B":total,"transpose_sum":T(total),
            "sum_transposes":[add(a,b) for a,b in zip(AT,BT)],
            "transpose_scaled":T([scale(k,row) for row in A]),
            "scaled_transpose":[scale(k,row) for row in AT]}
def poly_add(a,f,b,g):
    return [(a*f[i] if i<len(f) else F(0))+(b*g[i] if i<len(g) else F(0)) for i in range(max(len(f),len(g)))]
def derivative(f):
    return [i*f[i] for i in range(1,len(f))] or [F(0)]
def integral_terms(f,lo,hi):
    return [coef*(hi**(i+1)-lo**(i+1))/(i+1) for i,coef in enumerate(f)]
def calculus(c):
    f,g=vec(c["f"]),vec(c["g"])
    a,b,lo,hi=(q(c[n]) for n in ["a","b","lo","hi"])
    h=poly_add(a,f,b,g)
    If=sum(integral_terms(f,lo,hi),F(0)); Ig=sum(integral_terms(g,lo,hi),F(0))
    terms=integral_terms(h,lo,hi)
    return {"coefficient_order":"ascending powers","f":f,"g":g,"h":h,
            "f_derivative":derivative(f),"g_derivative":derivative(g),
            "h_derivative":derivative(h),"combined_derivatives":poly_add(a,derivative(f),b,derivative(g)),
            "bounds":[lo,hi],"integral_f":If,"integral_g":Ig,
            "integral_h_terms":terms,"integral_h":sum(terms,F(0)),
            "combined_integrals":a*If+b*Ig}
def dft(x):
    n=len(x)
    return [sum((complex(x[t])*cmath.exp(-2j*math.pi*k*t/n) for t in range(n)),0j) for k in range(n)]
def frequency(c):
    x,y=c["x"],c["y"];a,b=c["a"],c["b"]
    combined=[a*u+b*v for u,v in zip(x,y)]
    X,Y=dft(x),dft(y);Z=dft(combined);expected=[a*u+b*v for u,v in zip(X,Y)]
    return {"x":x,"y":y,"combined_samples":combined,"X":X,"Y":Y,"direct_DFT":Z,
            "combined_DFTs":expected,"maximum_absolute_difference":max(abs(u-v) for u,v in zip(Z,expected))}
CASES={"L01":score,"L02":linear,"L03":square,"L04":transpose,"L05":calculus,"L06":frequency}
def solve(config):
    return {key:encode(fn(config[key])) for key,fn in CASES.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();result=solve(json.loads(Path(a.input).read_text(encoding="utf-8")))
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(a.output)
if __name__=="__main__":
    main()
