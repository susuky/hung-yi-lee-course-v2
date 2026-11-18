"""Exact coordinate maps and source conics for Coordinate System (2016).
Run: python experiments/coordinate_system2016.py --out ... --seed 42
All algebra is exact SymPy rational/radical arithmetic. Curve samples use float64.
"""
from __future__ import annotations
import argparse, itertools, json, math, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import sympy as sp

class Saved:
    def __init__(self):
        self.arrays = {}
        self.exact = {}
        self.schema = {}
    def put(self, key, value, exact=True, description=""):
        if exact:
            value = sp.Matrix(value) if not isinstance(value, sp.MatrixBase) else value
            self.exact[key] = [[str(sp.simplify(x)) for x in row] for row in value.tolist()]
            arr = np.array(value.evalf(17).tolist(), dtype=np.float64)
        else:
            arr = np.asarray(value)
        self.arrays[key] = arr
        self.schema[key] = {"shape":list(arr.shape),"dtype":str(arr.dtype),
                            "exact":exact,"description":description}
        return value if exact else arr

def serial(M):
    return [[str(sp.simplify(x)) for x in row] for row in sp.Matrix(M).tolist()]

def rref_trace(A, pivot_columns=None):
    M=sp.Matrix(A); E=sp.eye(M.rows); steps=[]; row=0
    stop=M.cols if pivot_columns is None else pivot_columns
    for col in range(stop):
        piv=next((r for r in range(row,M.rows) if M[r,col]!=0),None)
        if piv is None: continue
        if piv!=row:
            U=sp.eye(M.rows); U.row_swap(piv,row)
            M=U*M; E=U*E
            steps.append({"operation":"swap","rows":[row,piv],"elementary":serial(U),"state":serial(M),"accumulated":serial(E)})
        if M[row,col]!=1:
            factor=1/M[row,col]; U=sp.eye(M.rows); U[row,row]=factor
            M=U*M; E=U*E
            steps.append({"operation":"scale","row":row,"factor":str(factor),"elementary":serial(U),"state":serial(M),"accumulated":serial(E)})
        for r in range(M.rows):
            if r==row or M[r,col]==0: continue
            factor=-M[r,col]; U=sp.eye(M.rows); U[r,row]=factor
            M=U*M; E=U*E
            steps.append({"operation":"add","target":r,"source":row,"factor":str(factor),"elementary":serial(U),"state":serial(M),"accumulated":serial(E)})
        row+=1
        if row==M.rows: break
    return M,E,steps

def rotation(angle):
    a=sp.pi*sp.Rational(angle,180)
    return sp.Matrix([[sp.cos(a),-sp.sin(a)],[sp.sin(a),sp.cos(a)]])

def random_basis(rng,n):
    while True:
        M=sp.Matrix(rng.integers(-3,4,size=(n,n)).tolist())
        if M.det()!=0: return M

def run(out, seed=42):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    s=Saved(); results={"seed":seed,"training_updates":0,"exact_arrays":s.exact,"array_schema":s.schema}
    E=sp.eye(2)
    B=sp.Matrix([[1,-1],[1,1]])
    S=sp.Matrix([[2,0],[sp.Rational(1,2),sp.Rational(1,2)]])
    H=sp.Matrix([[1,1],[0,1]])
    v=sp.Matrix([8,4]); cb=B.inv()*v
    for name,M in [("standard_basis",E),("lecture_B2",B),("lecture_B2_inverse",B.inv()),
                   ("lecture_v84",v),("lecture_v84_B_coordinates",cb),
                   ("lecture_v84_reconstruction",B*cb),
                   ("lecture_skew_S",S),("lecture_skew_inverse",S.inv()),
                   ("lecture_same_tuple",sp.Matrix([2,3])),
                   ("lecture_standard_point",E*sp.Matrix([2,3])),
                   ("lecture_skew_point",S*sp.Matrix([2,3])),
                   ("appendix_H",H),("appendix_H_inverse",H.inv()),
                   ("appendix_point",sp.Matrix([2,1])),
                   ("appendix_coordinates",H.inv()*sp.Matrix([2,1]))]:
        s.put(name,M)
    perm=sp.Matrix([[0,1],[1,0]])
    s.put("ordered_swap",perm)
    s.put("ordered_basis",B*perm)
    s.put("ordered_coordinates",perm.T*cb)
    s.put("ordered_reconstruction",B*perm*perm.T*cb)
    c=sp.Matrix([2,3]); d=sp.Matrix([-1,2]); G=S.T*S
    for name,M in [("metric_c",c),("metric_d",d),("metric_Sc",S*c),("metric_Sd",S*d),
                   ("metric_Gram",G),("metric_B2_Gram",B.T*B)]:
        s.put(name,M)
    s.put("metric_table",sp.Matrix([[c.dot(c), (S*c).dot(S*c), (c.T*G*c)[0]],
                                    [d.dot(d), (S*d).dot(S*d), (d.T*G*d)[0]],
                                    [c.dot(d), (S*c).dot(S*d), (c.T*G*d)[0]]]),
          description="Rows c length squared, d length squared, c/d dot product; columns coordinate Euclidean, physical Euclidean, Gram.")
    B3=sp.Matrix([[1,1,1],[1,-1,2],[1,1,2]])
    c3=sp.Matrix([3,6,-2]); v3=B3*c3; target=sp.Matrix([1,-4,4])
    for name,M in [("lecture_B3",B3),("lecture_B3_inverse",B3.inv()),("lecture_c3",c3),
                   ("lecture_B3_forward",v3),("lecture_B3_target",target),
                   ("lecture_B3_target_coordinates",B3.inv()*target),
                   ("lecture_B3_column_coordinates",B3.inv()*B3)]:
        s.put(name,M)
    initial=B3.row_join(sp.eye(3)).row_join(target)
    R,P,steps=rref_trace(initial,3)
    s.put("inverse_trace_initial",initial); s.put("inverse_trace_final",R); s.put("inverse_trace_P",P)
    for i,step in enumerate(steps):
        s.put(f"inverse_trace_state_{i:02d}",sp.Matrix(step["state"]))
        s.put(f"inverse_trace_elementary_{i:02d}",sp.Matrix(step["elementary"]))
    results["inverse_trace"]={"initial":serial(initial),"steps":steps,"final":serial(R),"row_operations":len(steps)}

    C=sp.Matrix([[1,4,7],[2,5,8],[3,6,9]]); z=sp.Matrix([1,-2,1]); u=C*c3
    K=C[:,:2]; J=sp.Matrix([[1,1],[0,1]]); L=K*J
    ts=list(range(-3,4)); coeff=sp.Matrix.hstack(*(c3+t*z for t in ts))
    kc=sp.Matrix([5,2]); lc=J.inv()*kc; outside=u+z
    for name,M in [("dependent_C",C),("dependent_C_rref",C.rref()[0]),("dependent_null",z),
                   ("dependent_target",u),("dependent_t_values",sp.Matrix([ts])),
                   ("dependent_coefficients",coeff),("dependent_outputs",C*coeff),
                   ("plane_K",K),("plane_K_coordinates",kc),("plane_L",L),
                   ("plane_L_coordinates",lc),("plane_transition_J",J),("plane_outside",outside),
                   ("plane_left_normal",z),("plane_augmented_outside",K.row_join(outside))]:
        s.put(name,M)
    results["dependent_source"]={"rank_C":int(C.rank()),"rank_K":int(K.rank()),
        "nullity_C":C.cols-C.rank(),"inside_residual":str((z.T*u)[0]),
        "outside_normal_dot":str((z.T*outside)[0]),"outside_augmented_rank":int(K.row_join(outside).rank()),
        "coefficient_family":"(3+t,6-2t,-2+t)","unique_K_coordinates":["5","2"]}

    P_SB=S.inv()*B; P_HS=H.inv()*S; P_HB=H.inv()*B
    grid=sp.Matrix(list(itertools.product(range(-2,3),repeat=2))).T
    for name,M in [("transition_P_S_from_B",P_SB),("transition_P_B_from_S",P_SB.inv()),
                   ("transition_P_H_from_S",P_HS),("transition_P_H_from_B",P_HB),
                   ("transition_composed",P_HS*P_SB),("transition_cB",cb),
                   ("transition_cS",P_SB*cb),("transition_cH",P_HB*cb),
                   ("transition_wrong_order",B*S.inv()),("transition_wrong_coordinates",B*S.inv()*cb),
                   ("transition_correct_world",S*P_SB*cb),
                   ("transition_wrong_world",S*B*S.inv()*cb),
                   ("transition_grid_cB",grid),("transition_grid_world",B*grid),
                   ("transition_grid_cS",P_SB*grid),("transition_grid_cH",P_HB*grid)]:
        s.put(name,M)
    s.put("direction_same_input",v)
    s.put("direction_B_times_input",B*v)
    s.put("direction_inverse_times_input",B.inv()*v)
    s.put("linearity_coefficients",sp.Matrix([[2,-3]]))
    x=sp.Matrix([2,-1]); y=sp.Matrix([-1,4])
    s.put("linearity_xy",sp.Matrix.hstack(x,y))
    s.put("linearity_both_sides",sp.Matrix.hstack(B*(2*x-3*y),2*(B*x)-3*(B*y)))

    R45=rotation(45); D=sp.diag(sp.Rational(1,9),sp.Rational(1,4))
    Q=sp.simplify(R45*D*R45.T); Qwrong=sp.simplify(R45.T*D*R45)
    R30=rotation(30); Qh=sp.Matrix([[-sp.sqrt(3),1],[1,sp.sqrt(3)]])
    R75=rotation(75)
    for name,M in [("rotation_45",R45),("rotation_30",R30),("rotation_75",R75),
                   ("ellipse_local_Q",D),("ellipse_world_Q",Q),
                   ("ellipse_wrong_direction_Q",Qwrong),
                   ("ellipse_correct_recovered_Q",sp.simplify(R45.T*Q*R45)),
                   ("hyperbola_world_Q",Qh),("hyperbola_product_Q",sp.simplify(R30.T*Qh*R30)),
                   ("hyperbola_principal_Q",sp.simplify(R75.T*Qh*R75)),
                   ("rotation_active_v",sp.simplify(R45*v)),
                   ("rotation_passive_coordinates",sp.simplify(R45.T*v)),
                   ("rotation_orthogonality",sp.simplify(R45.T*R45))]:
        s.put(name,M)
    ellipse_local_cardinal=sp.Matrix([[3,0,-3,0],[0,2,0,-2]])
    ec=sp.simplify(R45*ellipse_local_cardinal)
    s.put("ellipse_cardinal_local",ellipse_local_cardinal); s.put("ellipse_cardinal_world",ec)
    s.put("ellipse_cardinal_correct_values",sp.Matrix([[(ec[:,i].T*Q*ec[:,i])[0].simplify() for i in range(4)]]))
    s.put("ellipse_cardinal_wrong_values",sp.Matrix([[(ec[:,i].T*Qwrong*ec[:,i])[0].simplify() for i in range(4)]]))
    hc=sp.Matrix([[1,3,-1,-3],[3,1,-3,-1]])
    hw=sp.simplify(R30*hc)
    s.put("hyperbola_exact_local",hc); s.put("hyperbola_exact_world",hw)
    s.put("hyperbola_exact_principal",sp.simplify(R75.T*hw))
    s.put("hyperbola_exact_values",sp.Matrix([[(hw[:,i].T*Qh*hw[:,i])[0].simplify() for i in range(4)]]))
    X,Y=sp.symbols("X Y",real=True)
    xy=R30*sp.Matrix([X,Y])
    contributions=sp.Matrix([sp.expand(-sp.sqrt(3)*xy[0]**2),sp.expand(2*xy[0]*xy[1]),sp.expand(sp.sqrt(3)*xy[1]**2)])
    coeffs=sp.Matrix([[sp.expand(term).coeff(X,2).coeff(Y,0),sp.expand(term).coeff(X,1).coeff(Y,1),sp.expand(term).coeff(Y,2).coeff(X,0)] for term in contributions])
    s.put("hyperbola_substitution_coefficients",coeffs,
          description="Rows original -sqrt(3)x^2, 2xy, sqrt(3)y^2; columns X^2,XY,Y^2.")
    results["conic_exact"]={"ellipse_expanded":"13*x**2-10*x*y+13*y**2=72",
        "hyperbola_original":"-sqrt(3)*x**2+2*x*y+sqrt(3)*y**2=12",
        "hyperbola_product":"X*Y=3","hyperbola_principal":"U**2-V**2=6",
        "hyperbola_substitution_terms":[str(x) for x in contributions],
        "hyperbola_substitution_sum":str(sp.expand(sum(contributions))),
        "ellipse_transform_identity":sp.simplify(R45.T*Q*R45-D)==sp.zeros(2),
        "hyperbola_transform_identity":sp.simplify(R30.T*Qh*R30-sp.Matrix([[0,2],[2,0]]))==sp.zeros(2)}
    th=np.linspace(0,2*np.pi,361)
    local=np.vstack([3*np.cos(th),2*np.sin(th)])
    r45=np.array(R45.evalf().tolist(),float); q=np.array(Q,float); qw=np.array(Qwrong,float)
    world=r45@local; recovered=r45.T@world
    for name,a in [("ellipse_theta",th),("ellipse_local_samples",local),("ellipse_world_samples",world),
                   ("ellipse_recovered_samples",recovered),
                   ("ellipse_world_values",np.einsum("ij,ij->j",world,q@world)),
                   ("ellipse_wrong_values",np.einsum("ij,ij->j",world,qw@world))]:
        s.put(name,a,False)
    tt=np.r_[-np.geomspace(10,.3,180),np.geomspace(.3,10,180)]
    hl=np.vstack([tt,3/tt]); r30=np.array(R30.evalf().tolist(),float)
    r75=np.array(R75.evalf().tolist(),float); qh=np.array(Qh.evalf().tolist(),float)
    wh=r30@hl; principal=r75.T@wh
    for name,a in [("hyperbola_parameters",tt),("hyperbola_local_samples",hl),
                   ("hyperbola_world_samples",wh),("hyperbola_principal_samples",principal),
                   ("hyperbola_world_values",np.einsum("ij,ij->j",wh,qh@wh)),
                   ("hyperbola_principal_values",2*(principal[0]**2-principal[1]**2))]:
        s.put(name,a,False)
    angles=np.linspace(0,90,181); sweep_e=[]; sweep_h=[]
    for angle in angles:
        a=np.deg2rad(angle); rr=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        qe=rr.T@q@rr; qhh=rr.T@qh@rr
        sweep_e.append([qe[0,0],2*qe[0,1],qe[1,1]])
        sweep_h.append([qhh[0,0],2*qhh[0,1],qhh[1,1]])
    s.put("angle_sweep_degrees",angles,False)
    s.put("ellipse_angle_coefficients",sweep_e,False)
    s.put("hyperbola_angle_coefficients",sweep_h,False)
    results["sample_diagnostics"]={
        "ellipse_count":len(th),"hyperbola_count":len(tt),
        "ellipse_max_equation_residual":float(np.max(np.abs(s.arrays["ellipse_world_values"]-1))),
        "ellipse_max_roundtrip_residual":float(np.max(np.abs(local-recovered))),
        "hyperbola_max_equation_residual":float(np.max(np.abs(s.arrays["hyperbola_world_values"]-12))),
        "hyperbola_max_principal_residual":float(np.max(np.abs(s.arrays["hyperbola_principal_values"]-12)))}

    rng=np.random.default_rng(seed); fresh=[]; nops=len(steps)
    for case,n in enumerate([2,3,4]*4):
        BB=random_basis(rng,n); DD=random_basis(rng,n); FF=random_basis(rng,n)
        cc=sp.Matrix(rng.integers(-4,5,size=(n,1)).tolist())
        vv=BB*cc; dc=DD.inv()*vv; fc=FF.inv()*vv
        pdb=DD.inv()*BB; pfd=FF.inv()*DD; pfb=FF.inv()*BB
        rr,ee,ops=rref_trace(BB.row_join(vv),n); nops+=len(ops)
        values={"B":BB,"D":DD,"F":FF,"cB":cc,"world":vv,"cD":dc,"cF":fc,
                "P_D_from_B":pdb,"P_F_from_D":pfd,"P_F_from_B":pfb,
                "composition":pfd*pdb,"roundtrip_B":BB.inv()*DD*dc,
                "B_Gram":BB.T*BB,"rref_augmented":rr,"elimination_E":ee,
                "physical_and_Gram_norm2":sp.Matrix([[vv.dot(vv),(cc.T*BB.T*BB*cc)[0]]])}
        for suffix,value in values.items(): s.put(f"fresh_{case:02d}_{suffix}",value)
        fresh.append({"case":case,"dimension":n,"det_B":str(BB.det()),"det_D":str(DD.det()),"det_F":str(FF.det()),
                      "initial_augmented":serial(BB.row_join(vv)),"row_operations":ops,
                      "coordinates":serial(cc),"composition_exact":pfd*pdb==pfb,
                      "roundtrip_exact":BB.inv()*DD*dc==cc})
    results["fresh_cases"]=fresh
    results["counts"]={"arrays":len(s.arrays),"saved_values":sum(a.size for a in s.arrays.values()),
                       "exact_arrays":len(s.exact),"fresh_cases":len(fresh),"row_operations":nops,
                       "training_updates":0}
    results["protocol"]={"seed":seed,"algebra":"SymPy exact rational and radical arithmetic",
        "sample_arithmetic":"NumPy float64","coordinate_convention":"column vectors; B columns are ordered physical basis vectors",
        "transition":"P_target_from_source = target_basis.inv() * source_basis",
        "conic_substitution":"world = basis * local; local_Q = basis.T * world_Q * basis",
        "source_C":"rank-2 spanning family; three coefficients are nonunique",
        "fresh_generator":"12 cases dimensions 2,3,4 repeated four times; independent integer invertible B,D,F, entries -3..3; coordinate entries -4..4",
        "versions":{"python":platform.python_version(),"numpy":np.__version__,"sympy":sp.__version__},
        "completed_at":datetime.now(timezone.utc).isoformat()}
    np.savez_compressed(out/"arrays.npz",**s.arrays)
    (out/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"protocol.json").write_text(json.dumps(results["protocol"],ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"out":str(out),**results["counts"],"diagnostics":results["sample_diagnostics"]},ensure_ascii=False),flush=True)
    return results

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="experiments/output/coordinate-system-2016/main")
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    run(args.out,args.seed)
