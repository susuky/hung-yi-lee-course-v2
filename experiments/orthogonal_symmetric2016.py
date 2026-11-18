"""Exact and floating-point examples for Orthogonal Matrices & Symmetric Matrices (2016)."""
from pathlib import Path
import argparse, json, time
import numpy as np
import sympy as s

class Ledger:
    def __init__(self):
        self.arrays={}
        self.exact={}
        self.rows=[]
    def put(self,key,value):
        m=s.Matrix(value).applyfunc(s.simplify)
        self.exact[key]=[[str(m[i,j]) for j in range(m.cols)] for i in range(m.rows)]
        self.arrays[key]=np.array(m.evalf(17).tolist(),dtype=np.float64).reshape(m.rows,m.cols)
        return key
    def numeric(self,key,value):
        self.arrays[key]=np.asarray(value)
        return key

def rref_steps(a,ledger,prefix):
    a=s.Matrix(a); r=a.copy(); acc=s.eye(a.rows); ops=[]; piv=[]; row=0
    ledger.put(prefix+"_input",a)
    def apply(e,kind,detail):
        nonlocal r,acc
        r=(e*r).applyfunc(s.simplify); acc=(e*acc).applyfunc(s.simplify)
        n=len(ops)+1
        ops.append({"kind":kind,**detail,
                    "elementary":ledger.put(f"{prefix}_step{n}_E",e),
                    "state":ledger.put(f"{prefix}_step{n}_state",r),
                    "accumulated":ledger.put(f"{prefix}_step{n}_accumulated",acc)})
    for col in range(a.cols):
        p=next((i for i in range(row,a.rows) if r[i,col]!=0),None)
        if p is None: continue
        if p!=row:
            e=s.eye(a.rows);e.row_swap(p,row);apply(e,"swap",{"rows":[row,p]})
        if r[row,col]!=1:
            factor=s.simplify(1/r[row,col]);e=s.eye(a.rows);e[row,row]=factor
            apply(e,"scale",{"row":row,"factor":str(factor)})
        for i in range(a.rows):
            if i!=row and r[i,col]!=0:
                factor=-r[i,col];e=s.eye(a.rows);e[i,row]=factor
                apply(e,"add",{"target":i,"source":row,"factor":str(factor)})
        piv.append(col);row+=1
        if row==a.rows:break
    free=[j for j in range(a.cols) if j not in piv]
    n=s.zeros(a.cols,len(free))
    for k,f in enumerate(free):
        n[f,k]=1
        for i,p in enumerate(piv):n[p,k]=-r[i,f]
    data={"prefix":prefix,"pivots":piv,"free_columns":free,"operations":ops,
          "rref":ledger.put(prefix+"_rref",r),"null_basis":ledger.put(prefix+"_null",n)}
    ledger.rows.append(data)
    return data,n

def gram_schmidt(a,ledger,prefix):
    a=s.Matrix(a);orth=[];unit=[];steps=[]
    ledger.put(prefix+"_input",a)
    for j in range(a.cols):
        v=a[:,j];w=v.copy();terms=[]
        for k,u in enumerate(orth):
            c=s.simplify((v.dot(u))/u.dot(u));p=c*u;w-=p
            terms.append({"previous":k,"coefficient":str(c),"projection":ledger.put(f"{prefix}_{j}_proj{k}",p)})
        w=w.applyfunc(s.simplify);norm2=s.simplify(w.dot(w))
        record={"column":j,"terms":terms,"residual":ledger.put(f"{prefix}_{j}_residual",w),"norm_squared":str(norm2)}
        if norm2!=0:
            q=(w/s.sqrt(norm2)).applyfunc(s.simplify);orth.append(w);unit.append(q)
            record["unit"]=ledger.put(f"{prefix}_{j}_unit",q)
        steps.append(record)
    q=s.Matrix.hstack(*unit) if unit else s.zeros(a.rows,0)
    return q,{"steps":steps,"orthonormal":ledger.put(prefix+"_Q",q)}

def spectral_case(name,a,p,d,v,ledger,origin):
    a,p,d,v=map(s.Matrix,(a,p,d,v));n=a.rows;t=s.Symbol("t")
    keys={}
    for k,m in {"A":a,"P":p,"D":d,"v":v,"PTP":p.T*p,"PTAP":p.T*a*p,
                "reconstructed":p*d*p.T,"coordinates":p.T*v,"scaled_coordinates":d*p.T*v,
                "output":a*v,"gram_residual":p.T*p-s.eye(n),"eigen_residual":a*p-p*d}.items():
        keys[k]=ledger.put(name+"_"+k,m)
    vals=list(dict.fromkeys(d.diagonal()));spaces=[]
    for k,lam in enumerate(vals):
        rr,nb=rref_steps(a-lam*s.eye(n),ledger,f"{name}_eig{k}")
        q,gs=gram_schmidt(nb,ledger,f"{name}_eig{k}_gs")
        ix=[i for i in range(n) if d[i,i]==lam];pc=p[:,ix]
        spaces.append({"eigenvalue":str(lam),"multiplicity":len(ix),"dimension":nb.cols,
                       "rref":rr["prefix"],"gram_schmidt":gs,
                       "projector":ledger.put(f"{name}_E{k}",pc*pc.T)})
    singles=[]
    for i in range(n):
        e=p[:,i]*p[:,i].T
        singles.append({"index":i,"eigenvalue":str(d[i,i]),
                        "projector":ledger.put(f"{name}_single{i}",e),
                        "component":ledger.put(f"{name}_component{i}",e*v)})
    powers=[]
    for k in [-2,-1,0,1,2,5]:
        if k<0 and 0 in vals:continue
        direct=a**k;via=p*d**k*p.T
        powers.append({"k":k,"matrix":ledger.put(f"{name}_power{k}",direct),
                       "spectral":ledger.put(f"{name}_spectral_power{k}",via),
                       "output":ledger.put(f"{name}_power{k}_output",direct*v)})
    af=np.array(a.evalf(17).tolist(),float)
    ev,eq=np.linalg.eigh(af)
    for k,m in {"eigh_values":ev,"eigh_vectors":eq,"eigh_residual":af@eq-eq*ev,
                "eigh_gram_residual":eq.T@eq-np.eye(n)}.items():ledger.numeric(name+"_"+k,m)
    return {"name":name,"origin":origin,"keys":keys,"polynomial_monic":str(s.expand((t*s.eye(n)-a).det())),
            "eigenspaces":spaces,"single_projectors":singles,"powers":powers,
            "eigh_residual_fro":float(np.linalg.norm(af@eq-eq*ev,"fro")),
            "eigh_orthogonality_fro":float(np.linalg.norm(eq.T@eq-np.eye(n),"fro"))}

def orthogonal_case(name,a,ledger):
    a=s.Matrix(a);n=a.cols;vectors=[s.eye(n)[:,i] for i in range(n)]
    labels=[f"e{i+1}" for i in range(n)]
    for i in range(n):
        for j in range(i+1,n):vectors.append(s.eye(n)[:,i]+s.eye(n)[:,j]);labels.append(f"e{i+1}+e{j+1}")
    vectors.append(s.Matrix(list(range(1,n+1))));labels.append("general")
    x=s.Matrix.hstack(*vectors);y=a*x
    norm_in=s.Matrix([[s.simplify(x[:,i].dot(x[:,i])) for i in range(x.cols)]])
    norm_out=s.Matrix([[s.simplify(y[:,i].dot(y[:,i])) for i in range(y.cols)]])
    return {"name":name,"shape":[a.rows,a.cols],"labels":labels,
            "keys":{k:ledger.put(name+"_"+k,m) for k,m in
                    {"A":a,"ATA":a.T*a,"AAT":a*a.T,"inputs":x,"outputs":y,
                     "norm2_in":norm_in,"norm2_out":norm_out,"norm2_change":norm_out-norm_in}.items()},
            "isometry":a.T*a==s.eye(n),
            "determinant":str(s.simplify(a.det())) if a.rows==a.cols else None}

def householder(v):
    v=s.Matrix(v)
    return s.eye(v.rows)-2*v*v.T/v.dot(v)

def rotation_experiment(ledger,steps=300,vector=(3.,4.)):
    v=np.array(vector,dtype=np.float64);true=np.array([[np.cos(np.pi/4),-np.sin(np.pi/4)],[np.sin(np.pi/4),np.cos(np.pi/4)]])
    choices={"float64":true,"decimal2":np.array([[.71,-.71],[.71,.71]]),
             "decimal3":np.array([[.707,-.707],[.707,.707]])}
    choices["normalized_decimal2"]=choices["decimal2"]/np.linalg.norm(choices["decimal2"][:,0])
    rows=[]
    for name,q in choices.items():
        path=[v.copy()]
        for _ in range(steps):path.append(q@path[-1])
        path=np.array(path);norms=np.linalg.norm(path,axis=1)
        ledger.numeric("rotation_"+name+"_Q",q);ledger.numeric("rotation_"+name+"_path",path)
        ledger.numeric("rotation_"+name+"_norms",norms)
        ledger.numeric("rotation_"+name+"_gram",q.T@q)
        factor={"decimal2":s.Rational(5041,5000),"decimal3":s.Rational(499849,500000)}.get(name)
        predicted=np.array([float(s.sqrt(factor**k))*np.linalg.norm(v) for k in range(steps+1)]) if factor is not None else np.full(steps+1,np.linalg.norm(v))
        ledger.numeric("rotation_"+name+"_intended_norms",predicted)
        rows.append({"name":name,"steps":steps,"initial_norm":float(norms[0]),"final_norm":float(norms[-1]),
                     "norm_ratio":float(norms[-1]/norms[0]),"gram_error_fro":float(np.linalg.norm(q.T@q-np.eye(2),"fro")),
                     "intended_decimal_norm2_factor":str(factor) if factor is not None else "1",
                     "max_norm_minus_intended":float(np.max(np.abs(norms-predicted)))})
    ledger.numeric("rotation_steps",np.arange(steps+1))
    return rows

def run(out,seed=54):
    start=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=True);led=Ledger();root2=s.sqrt(2)
    q9=s.Matrix([[1/root2,0,1/root2],[1/root2,0,-1/root2],[0,1,0]])
    q11=s.Matrix([[1/root2,0,-1/root2],[1/root2,0,1/root2],[0,1,0]])
    qflip=q11.copy();qflip[0,:]=-qflip[0,:]
    reflection=s.diag(1,-1);projection=s.diag(1,0);quarter=s.Matrix([[0,-1],[1,0]])
    unit_not_orth=s.Matrix([[1,s.Rational(3,5)],[0,s.Rational(4,5)]])
    rectangular=s.Matrix([[s.Rational(3,5),0],[s.Rational(4,5),0],[0,1]])
    matrices={"identity2":s.eye(2),"reflection":reflection,"projection":projection,"quarter_turn":quarter,
              "unit_columns":unit_not_orth,"det_one":s.diag(2,s.Rational(1,2)),
              "Q9":q9,"Q11":q11,"Q11_alternative":qflip,"Q9Q11":q9*q11,"Q11Q9":q11*q9,
              "rectangular":rectangular}
    orth=[orthogonal_case(name,a,led) for name,a in matrices.items()]
    v=s.Matrix([3,4])
    for name in ["reflection","projection","quarter_turn","unit_columns","det_one"]:
        a=matrices[name];led.put(name+"_v34",v);led.put(name+"_output34",a*v)
        led.put(name+"_norm234",[[v.dot(v),(a*v).dot(a*v)]])
    vin=s.Matrix([1/root2,0,1/root2]);e2=s.Matrix([0,1,0])
    for name,q in [("Q11",q11),("Q11_alternative",qflip)]:
        led.put(name+"_target_input",vin);led.put(name+"_target_output",q*vin)
        led.put(name+"_transpose_column2",q.T*e2)
    led.put("rectangular_projector",rectangular*rectangular.T)
    led.put("rectangular_projector_eigen_basis",s.Matrix.hstack(rectangular,s.Matrix([-s.Rational(4,5),s.Rational(3,5),0])))
    a2=s.Matrix([[2,-2],[-2,5]]);p2=s.Matrix([[-1,2],[2,1]])/s.sqrt(5);d2=s.diag(6,1)
    a3=s.Matrix([[4,2,2],[2,4,2],[2,2,4]])
    p3=s.Matrix.hstack(s.Matrix([-1,1,0])/s.sqrt(2),s.Matrix([1,1,-2])/s.sqrt(6),s.ones(3,1)/s.sqrt(3));d3=s.diag(2,2,8)
    a5=s.Matrix([[3,-4],[-4,-3]]);p5=s.Matrix([[-2,1],[1,2]])/s.sqrt(5);d5=s.diag(5,-5)
    cases=[spectral_case("source2",a2,p2,d2,v,led,"PDF18"),
           spectral_case("source3",a3,p3,d3,s.Matrix([1,2,3]),led,"PDF19"),
           spectral_case("source5",a5,p5,d5,v,led,"PDF24")]
    raw_repeated=s.Matrix([[-1,-1],[1,0],[0,1]])
    qr,gsr=gram_schmidt(raw_repeated,led,"source3_raw")
    rot=s.Matrix([[s.Rational(3,5),-s.Rational(4,5)],[s.Rational(4,5),s.Rational(3,5)]])
    prot=p3*s.diag(rot,1)
    for k,m in {"rotation2":rot,"P":prot,"PTAP":prot.T*a3*prot,"first_projector":prot[:,0]*prot[:,0].T,
                "second_projector":prot[:,1]*prot[:,1].T,
                "combined_projector":prot[:,:2]*prot[:,:2].T,
                "original_combined_projector":p3[:,:2]*p3[:,:2].T}.items():led.put("repeated_"+k,m)
    b,gsb=gram_schmidt(s.Matrix([[3,1,0],[4,0,0],[0,0,1]]),led,"induction_extend")
    block=s.diag(-3,a2);ai=(b*block*b.T).applyfunc(s.simplify)
    lift=s.diag(1,p2);pi=b*lift;di=s.diag(-3,6,1)
    for k,m in {"A":ai,"B":b,"BTAB":b.T*ai*b,"trailing_S":a2,"C":p2,"lift":lift,"P":pi,
                "PTP":pi.T*pi,"PTAP":pi.T*ai*pi}.items():led.put("induction_"+k,m)
    cases.append(spectral_case("induction",ai,pi,di,s.Matrix([1,2,-1]),led,"worked extension of spoken induction"))
    reflections=[]
    for j,theta in enumerate([s.Integer(0),s.pi/6,s.pi/4,s.pi/3,s.pi/2]):
        u=s.Matrix([s.cos(theta),s.sin(theta)]);up=s.Matrix([-s.sin(theta),s.cos(theta)])
        p=s.Matrix.hstack(u,up);h=(p*s.diag(1,-1)*p.T).applyfunc(s.simplify)
        reflections.append({"angle_radians":str(theta),"keys":{k:led.put(f"line_reflection{j}_"+k,m) for k,m in
                            {"unit":u,"perpendicular":up,"P":p,"H":h,"outer_formula":2*u*u.T-s.eye(2),
                             "square":h*h,"input":v,"output":h*v,"parallel":u*u.T*v,"perpendicular_part":up*up.T*v}.items()}})
    led.put("two_reflections",led_exact_matrix(led,"line_reflection2_H")*led_exact_matrix(led,"line_reflection1_H"))
    led.put("source5_scaled_reflection",a5/5)
    theta=np.linspace(0,2*np.pi,361);circle=np.stack([np.cos(theta),np.sin(theta)])
    led.numeric("circle_angles",theta);led.numeric("circle",circle)
    for name,a in {**{k:matrices[k] for k in ["reflection","projection","quarter_turn","unit_columns","det_one"]},
                   "source2":a2,"source5":a5}.items():
        led.numeric("circle_"+name,np.array(a.evalf(17).tolist(),float)@circle)
    rotation=rotation_experiment(led)
    rng=np.random.default_rng(seed);fresh=[]
    for i in range(12):
        n=2+i%3;vectors=[];hs=[];q=s.eye(n)
        for j in range(2):
            z=[int(x) for x in rng.integers(-2,3,size=n)]
            if not any(z):z[0]=1
            h=householder(z);vectors.append(led.put(f"fresh{i+1}_householder_vector{j}",s.Matrix(z)))
            hs.append(led.put(f"fresh{i+1}_householder{j}",h));q=(q*h).applyfunc(s.simplify)
        values=([-2,5] if n==2 else [-1,2,2] if n==3 else [-3,1,1,4])
        if i in [3,6,9]:values=[2]*n
        if i in [4,8]:values[0]=0
        d=s.diag(*values);a=(q*d*q.T).applyfunc(s.simplify);vv=s.Matrix([int(x) for x in rng.integers(-3,4,size=n)])
        info=spectral_case(f"fresh{i+1}",a,q,d,vv,led,"seeded exact exercise")
        info["householder_vectors"]=vectors;info["householder_matrices"]=hs;fresh.append(info)
    # A real diagonalizable matrix with a nonorthogonal eigenbasis.
    nonsym=s.Matrix([[1,1],[0,2]]);ns_p=s.Matrix([[1,1],[0,1]])
    for k,m in {"A":nonsym,"P":ns_p,"PTP":ns_p.T*ns_p,"PinvAP":ns_p.inv()*nonsym*ns_p,
                "PTAP":ns_p.T*nonsym*ns_p}.items():led.put("nonsymmetric_"+k,m)
    result={"seed":seed,"training_updates":0,"orthogonal_cases":orth,"spectral_cases":cases,
            "source3_explicit_gram_schmidt":gsr,"induction_gram_schmidt":gsb,
            "reflection_cases":reflections,"rotation_experiment":rotation,"fresh_cases":fresh,
            "row_operations":led.rows,"exact_arrays":led.exact,
            "array_schema":{k:{"shape":list(a.shape),"dtype":str(a.dtype),"size":int(a.size),
                               "exact":k in led.exact} for k,a in led.arrays.items()},
            "counts":{"arrays":len(led.arrays),"values":sum(a.size for a in led.arrays.values()),
                      "exact_arrays":len(led.exact),"rref_runs":len(led.rows),
                      "row_operations":sum(len(x["operations"]) for x in led.rows),
                      "fresh_cases":len(fresh)}}
    result["elapsed_seconds"]=time.perf_counter()-start
    np.savez(out/"arrays.npz",**led.arrays)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    protocol={"source":"2016 Orthogonal Matrices & Symmetric Matrices","seed":seed,
              "exact":"SymPy rational/radical arithmetic; full elementary matrices and cumulative products saved.",
              "rref":"First nonzero row, normalized pivot, eliminate all other rows; 0-based row/column indices.",
              "gram_schmidt":"Unnormalized previous residuals in projection denominators; zero residuals omitted.",
              "charpoly":"Monic det(tI-A).",
              "fresh":"12 known spectral factorizations; Q product of two exact rational Householder reflectors.",
              "floating":"NumPy float64; eigh eigenvalues ascending, eigenvectors columns; circle361 and rotation301 states.",
              "rotation":"Actual float64 recurrence Q@v; decimal2=.71, decimal3=.707. Intended norm curve uses exact decimal rational factors separately.",
              "numpy_version":np.__version__,"sympy_version":s.__version__,"no_training":True}
    (out/"protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"out":out.as_posix(),"counts":result["counts"],"rotation":rotation,"elapsed_seconds":result["elapsed_seconds"]},ensure_ascii=False),flush=True)
    return result

def led_exact_matrix(ledger,key):
    return s.Matrix([[s.sympify(v) for v in row] for row in ledger.exact[key]])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="experiments/output/orthogonal-symmetric-matrices-2016/main")
    parser.add_argument("--seed",type=int,default=54)
    args=parser.parse_args()
    run(args.out,args.seed)
