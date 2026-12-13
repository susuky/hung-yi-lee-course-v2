"""Exact calculations for the parameter-matrix example in FIlfves7mD4."""
from pathlib import Path
import json
import sympy as sp
import numpy as np

def rat(x):
    return sp.Rational(str(x)) if not isinstance(x,sp.Basic) else x
def mat(x):
    return sp.Matrix(x).applyfunc(rat)
def A(c):
    c=rat(c)
    return sp.Matrix([[1,0,-1],[-2,c,-2],[2,0,4]])
def P(c):
    c=rat(c)
    return sp.Matrix([[0,1,3-c],[1,0,2],[0,-1,2*c-6]])
def D(c):
    return sp.diag(rat(c),2,3)
def exact(M):
    M=sp.Matrix(M)
    return [[str(sp.simplify(M[i,j])) for j in range(M.cols)] for i in range(M.rows)]
def packet(kind,info=None):
    return {"kind":kind,"info":info or {},"exact":{},"arrays":{},"shapes":{}}
def add(p,key,M):
    if not isinstance(M,sp.MatrixBase): M=sp.Matrix([[M]])
    p["exact"][key]=exact(M);p["shapes"][key]=[M.rows,M.cols]
    p["arrays"][key]=[float(v.evalf()) for v in M]
    return M
def matrix(p,key):
    return sp.Matrix(p["shapes"][key][0],p["shapes"][key][1],
                     [sp.sympify(v) for row in p["exact"][key] for v in row])
def rref_steps(M):
    original=M.copy();steps=[M.copy()];ops=[];r=0
    for col in range(M.cols):
        pivot=next((i for i in range(r,M.rows) if M[i,col]!=0),None)
        if pivot is None:continue
        if pivot!=r:
            M.row_swap(pivot,r);ops.append({"op":"swap","a":r,"b":pivot});steps.append(M.copy())
        value=M[r,col]
        if value!=1:
            M.row_op(r,lambda v,j:v/value)
            ops.append({"op":"scale","row":r,"factor":str(1/value)});steps.append(M.copy())
        for i in range(M.rows):
            if i==r or M[i,col]==0:continue
            factor=-M[i,col]
            M.row_op(i,lambda v,j:v+factor*M[r,j])
            ops.append({"op":"add","target":i,"source":r,"factor":str(factor)});steps.append(M.copy())
        r+=1
        if r==M.rows:break
    assert M==original.rref()[0]
    return steps,ops
def kernel(c,lam):
    c,lam=rat(c),rat(lam);N=A(c)-lam*sp.eye(3)
    q=packet("kernel",{"c":str(c),"lambda":str(lam)})
    add(q,"A",A(c));add(q,"shifted",N);add(q,"rref",N.rref()[0])
    ns=N.nullspace();K=sp.Matrix.hstack(*ns) if ns else sp.zeros(3,0)
    add(q,"kernel_basis",K);add(q,"kernel_residual",N*K)
    add(q,"rank",N.rank());add(q,"nullity",len(ns))
    steps,ops=rref_steps(N.copy());q["row_operations"]=ops
    for i,S in enumerate(steps):add(q,f"row_step_{i}",S)
    return q
def basis(c):
    c=rat(c);Ac,Pc,Dc=A(c),P(c),D(c)
    eig=Ac.eigenvals()
    spaces=[{"lambda":str(l),"multiplicity":int(m),
             "dimension":len((Ac-l*sp.eye(3)).nullspace())}
            for l,m in sorted(eig.items(),key=lambda kv:float(kv[0]))]
    q=packet("basis",{"c":str(c),"spaces":spaces,"diagonalizable":sum(v["dimension"] for v in spaces)==3})
    for key,M in [("A",Ac),("P",Pc),("D",Dc),("AP",Ac*Pc),("PD",Pc*Dc),
                  ("column_residual",Ac*Pc-Pc*Dc),("detP",Pc.det()),("detA",Ac.det())]:add(q,key,M)
    if Pc.det()!=0:
        Pi=Pc.inv()
        for key,M in [("Pinv",Pi),("PinvAP",Pi*Ac*Pc),("reconstructed",Pc*Dc*Pi),
                      ("inverse_residual",Pi*Pc-sp.eye(3))]:add(q,key,M)
        assert Ac==Pc*Dc*Pi
    else:
        add(q,"P_null",sp.Matrix.hstack(*Pc.nullspace()))
    return q
def spectrum(c_values):
    cs=list(map(rat,c_values));qs=[basis(c) for c in cs]
    q=packet("spectrum",{"c_values":[str(c) for c in cs],
                         "cases":[v["info"] for v in qs]})
    add(q,"c",sp.Matrix(cs));add(q,"roots",sp.Matrix([[c,2,3] for c in cs]))
    add(q,"directions",sp.Matrix([sum(t["dimension"] for t in v["info"]["spaces"]) for v in qs]))
    add(q,"detP",sp.Matrix([P(c).det() for c in cs]))
    add(q,"volume",sp.Matrix([abs(P(c).det()) for c in cs]))
    return q
def coordinates(c,x):
    q=basis(c);q["kind"]="coordinates";x=mat(x)
    if x.shape!=(3,1):raise ValueError("x 請填三個分量。")
    add(q,"x",x);add(q,"Ax",A(c)*x)
    if P(c).det()!=0:
        z=P(c).inv()*x;Dz=D(c)*z
        for key,M in [("z",z),("Dz",Dz),("PDz",P(c)*Dz),("route_residual",P(c)*Dz-A(c)*x)]:add(q,key,M)
    return q
def near_coordinates(c_values,x):
    cs=list(map(rat,c_values));x=mat(x);q=packet("near_coordinates",{"c_values":[str(c) for c in cs]})
    if any(c==3 for c in cs):raise ValueError("座標係數這格請用 c≠3；c=3 的核空間在第二格可直接查看。")
    zs=[P(c).inv()*x for c in cs]
    add(q,"c",sp.Matrix(cs));add(q,"x",x);add(q,"coefficients",sp.Matrix.hstack(*zs).T)
    for i,(c,z) in enumerate(zip(cs,zs)):
        add(q,f"P_{i}",P(c));add(q,f"z_{i}",z)
        add(q,f"components_{i}",P(c)*sp.diag(*z))
        add(q,f"sum_{i}",P(c)*z)
        assert P(c)*z==x
    return q
def basis_mix(c,H,x):
    c=rat(c);H=mat(H);x=mat(x)
    if H.shape!=(2,2) or H.det()==0:raise ValueError("H 請填可逆的 2×2 矩陣。")
    if c==3:raise ValueError("這格用 c≠3 的三方向基底；c=3 請看核空間與短鏈格。")
    S=sp.diag(H,sp.ones(1));Q=P(c)*S;B=Q.inv()*A(c)*Q
    q=packet("basis_mix",{"c":str(c),"diagonal_after_mix":B.is_diagonal()})
    for key,M in [("A",A(c)),("P",P(c)),("H",H),("S",S),("Q",Q),("B",B),("x",x),
                  ("z",Q.inv()*x),("Bz",B*Q.inv()*x),("Q_Bz",Q*B*Q.inv()*x),
                  ("Ax",A(c)*x),("detQ",Q.det()),("route_residual",Q*B*Q.inv()*x-A(c)*x)]:add(q,key,M)
    return q
def powers(c,k,x):
    c=rat(c);k=int(k);x=mat(x)
    if k<0:raise ValueError("本格先比較非負整數次方。")
    u=sp.Matrix([0,1,0]);v=sp.Matrix([1,0,-1]);g=sp.Matrix([sp.Rational(1,2),0,-1])
    if c==3:
        Q=sp.Matrix.hstack(v,u,g);B=sp.Matrix([[2,0,0],[0,3,1],[0,0,3]])
        mode="Jordan";N=A(c)-3*sp.eye(3)
    else:
        Q=P(c);B=D(c);mode="diagonal";N=A(c)-3*sp.eye(3)
    q=packet("powers",{"c":str(c),"k":k,"mode":mode})
    for key,M in [("A",A(c)),("Q",Q),("B",B),("Qinv",Q.inv()),("x",x),
                  ("z",Q.inv()*x),("B_power",B**k),("A_power",A(c)**k),
                  ("from_basis",Q*(B**k)*Q.inv()*x),("direct",(A(c)**k)*x),
                  ("power_residual",Q*(B**k)*Q.inv()-A(c)**k),
                  ("u",u),("v",v),("g",g),("Ng",N*g),("N2g",N*N*g)]:add(q,key,M)
    assert Q*B*Q.inv()==A(c)
    add(q,"steps",sp.Matrix.hstack(*[(A(c)**j)*x for j in range(k+1)]))
    if c==3:
        add(q,"chain_formula",3**k*g+(k*3**(k-1) if k else 0)*u)
        assert (A(c)**k)*g==matrix(q,"chain_formula")
    return q
def symbolic_reference():
    c,t=sp.symbols("c t",real=True);Ac,Pc,Dc=A(c),P(c),D(c)
    assert sp.simplify(Pc.det()-(3-c))==0
    assert Ac*Pc==Pc*Dc
    assert sp.simplify(Pc*Dc*Pc.inv()-Ac)==sp.zeros(3)
    return {"A":exact(Ac),"P":exact(Pc),"D":exact(Dc),"Pinv":exact(Pc.inv()),
            "detP":str(sp.factor(Pc.det())),"detA":str(sp.factor(Ac.det())),
            "det_A_minus_tI":str(sp.factor((Ac-t*sp.eye(3)).det())),
            "chi_monic":str(sp.factor((t*sp.eye(3)-Ac).det())),
            "AP":exact(Ac*Pc),"PD":exact(Pc*Dc)}
def save_packets(folder,packets,extra=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    arrays={f"{i:03d}__{key}":np.array(vals,dtype=float).reshape(p["shapes"][key])
            for i,p in enumerate(packets) for key,vals in p["arrays"].items()}
    np.savez(folder/"arrays.npz",**arrays)
    doc={"packets":packets,"packet_count":len(packets),"array_count":len(arrays),
         "value_count":sum(v.size for v in arrays.values()),"extra":extra or {}}
    (folder/"calculations.json").write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding="utf-8")
    return {"packets":len(packets),"arrays":len(arrays),"values":doc["value_count"]}
def main_packets():
    out=[spectrum([-1,0,1,2,"5/2",3,4])]
    out += [basis(c) for c in [-1,0,1,2,"5/2","14/5","29/10",3,"31/10",4]]
    out += [kernel(c,l) for c in [0,2,3,4] for l in sorted(set([rat(c),sp.Integer(2),sp.Integer(3)]))]
    out += [coordinates(2,[1,2,3]),coordinates(3,[2,-1,1]),
            near_coordinates([2,"29/10","31/10",4],[0,0,1]),
            basis_mix(2,[[1,1],[1,-1]],[1,2,3]),basis_mix(4,[[2,1],[1,1]],[2,-1,1]),
            powers(3,3,["1/2",0,-1]),powers(2,4,[1,2,3])]
    return out
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--out",default="experiments/output/diagonalization-review2022/main")
    args=parser.parse_args()
    counts=save_packets(args.out,main_packets(),{"symbolic":symbolic_reference()})
    print(json.dumps({"status":"passed","output":args.out,**counts},ensure_ascii=False))
