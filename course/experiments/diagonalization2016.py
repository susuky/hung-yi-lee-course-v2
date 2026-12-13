"""Exact diagonalization and finite-state dynamics for Lee's 2016 lecture.
All exact inputs, row operations and states are preserved as Fraction strings.
The NumPy archive holds plotting copies plus explicitly identified float studies.
"""
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path
import argparse, json, math
import numpy as np

def mat(a):
    return [[x if isinstance(x,F) else F(str(x)) for x in row] for row in a]
def eye(n):
    return [[F(int(i==j)) for j in range(n)] for i in range(n)]
def zeros(m,n):
    return [[F(0) for _ in range(n)] for _ in range(m)]
def tr(a):
    return [list(x) for x in zip(*a)]
def mm(a,b):
    assert len(a[0])==len(b)
    return [[sum((a[i][k]*b[k][j] for k in range(len(b))),F(0)) for j in range(len(b[0]))] for i in range(len(a))]
def add(a,b):
    return [[x+y for x,y in zip(ar,br)] for ar,br in zip(a,b)]
def mul(c,a):
    return [[F(c)*x for x in row] for row in a]
def shift(a,l):
    return [[a[i][j]-F(l)*int(i==j) for j in range(len(a))] for i in range(len(a))]
def columns(a,indices):
    return [[row[j] for j in indices] for row in a]
def cat(*items):
    return [sum((a[i] for a in items),[]) for i in range(len(items[0]))]
def strings(x):
    return [strings(y) for y in x] if isinstance(x,(list,tuple)) else str(x)
def asfloat(x):
    return np.asarray(x,dtype=float)
def rref(a,record=False):
    a=[r[:] for r in a]; m=len(a); n=len(a[0]); e=eye(m)
    states=[[r[:] for r in a]] if record else []
    es=[[r[:] for r in e]] if record else []
    ops=[]; piv=[]; r=0
    def take(kind,i,j=None,c=None):
        if kind=='swap':
            a[i],a[j]=a[j],a[i]; e[i],e[j]=e[j],e[i]
        elif kind=='scale':
            a[i]=[c*x for x in a[i]];e[i]=[c*x for x in e[i]]
        else:
            a[i]=[x+c*y for x,y in zip(a[i],a[j])]
            e[i]=[x+c*y for x,y in zip(e[i],e[j])]
        op={'kind':kind,'target':i}
        if j is not None:op['source']=j
        if c is not None:op['factor']=str(c)
        ops.append(op)
        if record:states.append([v[:] for v in a]);es.append([v[:] for v in e])
    for col in range(n):
        k=next((i for i in range(r,m) if a[i][col]),None)
        if k is None:continue
        if k!=r:take('swap',r,k)
        if a[r][col]!=1:take('scale',r,c=1/a[r][col])
        for i in range(m):
            if i!=r and a[i][col]:take('add',i,r,-a[i][col])
        piv.append(col);r+=1
        if r==m:break
    return a,piv,ops,states,es,e
def inverse(a):
    n=len(a); r,p,*_=rref(cat(a,eye(n)))
    if p[:n]!=list(range(n)):raise ValueError('singular matrix')
    return [row[n:] for row in r]
def determinant(a):
    n=len(a)
    if n==0:return F(1)
    if n==1:return a[0][0]
    return sum(((-1)**j*a[0][j]*determinant([row[:j]+row[j+1:] for row in a[1:]]) for j in range(n)),F(0))
def null_basis(r,piv):
    n=len(r[0]);free=[j for j in range(n) if j not in piv];b=zeros(n,len(free))
    for k,f in enumerate(free):
        b[f][k]=F(1)
        for i,p in enumerate(piv):b[p][k]=-r[i][f]
    return b,free
def rank(a):
    return len(rref(a)[1]) if a and a[0] else 0
def poly_mul(a,b):
    c=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):c[i+j]+=x*y
    return c
def charpoly(a):
    """Coefficients of det(tI-A), descending, from permutation expansion."""
    n=len(a);p=[F(0)]*(n+1)
    for perm in permutations(range(n)):
        sign=(-1)**sum(perm[i]>perm[j] for i in range(n) for j in range(i+1,n))
        term=[F(sign)]
        for i,j in enumerate(perm):term=poly_mul(term,[-a[i][j],F(int(i==j))])
        for i,x in enumerate(term):p[i]+=x
    return list(reversed(p))
def lambda_key(l):
    l=F(l);return ('m' if l<0 else 'p')+str(abs(l.numerator))+('d'+str(l.denominator) if l.denominator!=1 else '')
def eigen_pair(a,v):
    av=mm(a,v);idx=next((i for i,row in enumerate(v) if row[0]),None)
    if idx is None:return False,None,av
    l=av[idx][0]/v[idx][0]
    return av==mul(l,v),l,av



def power(a,k):
    ans=eye(len(a))
    for _ in range(k): ans=mm(ans,a)
    return ans
def diag(values):
    return [[F(values[i]) if i==j else F(0) for j in range(len(values))] for i in range(len(values))]
def flatten(x):
    if isinstance(x,(list,tuple)):
        for v in x: yield from flatten(v)
    else: yield x

def run(out,seed=48):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    arrays={};exact_arrays={};array_roles={};traces={};diagnostics={};notes={}
    def put(key,value,role="exact"):
        if key in arrays: raise ValueError("duplicate key "+key)
        arrays[key]=np.asarray(value,dtype=np.float64)
        array_roles[key]=role
        if role=="exact": exact_arrays[key]=strings(value)
        return value
    def trace(name,a):
        r,p,ops,states,es,e=rref(a,True)
        for suffix,value in [("input",a),("rref",r),("states",states),("E_states",es),("E",e)]:
            put(name+"_"+suffix,value)
        traces[name]={"pivots":p,"operations":ops,"row_count":len(a),"column_count":len(a[0]),"state_count":len(states)}
        return r,p,e
    def analyze(name,a,roots):
        n=len(a);put(name+"_A",a);put(name+"_charpoly",charpoly(a))
        records=[];bases=[];diagonal_values=[]
        for lam,multiplicity in roots:
            lam=F(lam);key=name+"_lambda_"+lambda_key(lam)
            r,p,_=trace(key,shift(a,lam))
            b,free=null_basis(r,p);put(key+"_null_basis",b)
            bases.append(b);diagonal_values.extend([lam]*len(free))
            records.append({"lambda":str(lam),"algebraic_multiplicity":multiplicity,
                            "geometric_multiplicity":len(free),"free_columns":free,"prefix":key})
        all_basis=cat(*bases) if bases else [[] for _ in range(n)]
        put(name+"_all_eigenvectors",all_basis)
        rr,p,_=trace(name+"_combined_basis",all_basis) if all_basis[0] else (all_basis,[],eye(n))
        complete=sum(m for _,m in roots)==n
        valid=complete and len(p)==n
        diagnostics[name]={"n":n,"roots":records,"split_over_Q":complete,
                           "eigenvector_rank":len(p),"diagonalizable_over_Q":valid}
        if valid:
            pinv=inverse(all_basis);d=diag(diagonal_values)
            put(name+"_eigenvector_inverse",pinv);put(name+"_diagonal",d)
            put(name+"_reconstructed",mm(mm(all_basis,d),pinv))
        return diagnostics[name]
    M=mat([[-1,0,0],[0,1,2],[0,2,1]])
    N=mat([[0,1],[0,0]])
    T=mat([["17/20","3/100"],["3/20","97/100"]])
    S=mul(F(1,12),mat([[5,5,2],[3,3,6],[4,4,4]]))
    source_specs=[("source_M",M,[(3,1),(-1,2)]),("source_N",N,[(0,2)]),
                  ("source_T",T,[(F(41,50),1),(1,1)]),("speyer_S",S,[(0,2),(1,1)]),
                  ("identity_2",eye(2),[(1,2)]),("jordan_1",add(eye(2),N),[(1,2)]),
                  ("rotation_90",mat([[0,-1],[1,0]]),[])]
    for name,a,roots in source_specs: analyze(name,a,roots)
    P=mat([[0,1,0],[1,0,1],[1,0,-1]]);D=diag([3,-1,-1]);Pinv=inverse(P)
    for key,value in [("M_P",P),("M_D",D),("M_P_inverse",Pinv),("M_AP",mm(M,P)),
                      ("M_PD",mm(P,D)),("M_PDP_inverse",mm(mm(P,D),Pinv)),
                      ("M_Gram",mm(tr(P),P))]:put(key,value)
    trace("M_inverse_recovery",cat(P,eye(3)))
    x=mat([[2],[3],[1]]);c=mm(Pinv,x)
    for key,value in [("M_input",x),("M_coordinates",c),("M_scaled_coordinates",mm(D,c)),
                      ("M_output",mm(M,x)),("M_from_coordinates",mm(P,mm(D,c)))]:put(key,value)
    variants=[]
    for i,perm in enumerate(permutations(range(3))):
        pv=columns(P,list(perm));dv=diag([D[j][j] for j in perm]);iv=inverse(pv);prefix=f"permutation_{i}"
        for suffix,value in [("P",pv),("D",dv),("P_inverse",iv),("AP",mm(M,pv)),
                             ("PD",mm(pv,dv)),("reconstructed",mm(mm(pv,dv),iv))]:put(prefix+"_"+suffix,value)
        variants.append({"prefix":prefix,"column_order":list(perm)})
    scale=diag([F(-2),F(3),F(1,2)])
    within=mat([[1,0,0],[0,1,2],[0,-1,1]])
    cross=mat([[1,1,0],[0,1,0],[0,0,1]])
    for name,h in [("scaled_basis",scale),("same_eigenspace_basis",within),("mixed_eigenvalue_basis",cross)]:
        q=mm(P,h);qi=inverse(q);representation=mm(mm(qi,M),q)
        for suffix,value in [("H",h),("P",q),("P_inverse",qi),("representation",representation),
                             ("reconstructed",mm(mm(q,representation),qi))]:put(name+"_"+suffix,value)
    wrong=diag([-1,3,-1]);put("mismatched_D",wrong);put("mismatched_reconstruction",mm(mm(P,wrong),Pinv))
    put("mismatched_residual",add(mm(M,P),mul(-1,mm(P,wrong))))
    pi3=mul(F(1,4),add(M,eye(3)));pim=mul(F(1,4),add(mul(3,eye(3)),mul(-1,M)))
    for key,v in [("projector_3",pi3),("projector_minus1",pim),("projector_product",mm(pi3,pim)),
                  ("projector_sum",add(pi3,pim))]:put(key,v)
    mpowers=[power(M,k) for k in range(11)]
    mspectral=[add(mul(F(3)**k,pi3),mul(F(-1)**k,pim)) for k in range(11)]
    put("M_powers_direct",mpowers);put("M_powers_spectral",mspectral)
    put("M_power_inputs",[mm(a,x) for a in mpowers])
    put("M_power_coordinates",[mm(power(D,k),c) for k in range(11)])
    put("nilpotent_squared",mm(N,N))
    put("jordan_1_powers",[power(add(eye(2),N),k) for k in range(11)])
    put("jordan_1_power_formula",[add(eye(2),mul(k,N)) for k in range(11)])
    # The original course uses columns as source states.
    Q=mat([[-1,1],[1,5]]);Qinv=inverse(Q)
    put("T_Q",Q);put("T_Q_inverse",Qinv);put("T_D",diag([F(41,50),1]))
    trace("T_inverse_recovery",cat(Q,eye(2)))
    tp=[eye(2)]
    for k in range(80):tp.append(mm(T,tp[-1]))
    closed=[]
    for k in range(81):
        r=F(41,50)**k
        closed.append(mul(F(1,6),mat([[1+5*r,1-r],[5-5*r,5+r]])))
    put("T_steps",list(range(81)));put("T_powers_direct",tp);put("T_powers_closed",closed)
    starts=[mat([[F(j,10)],[1-F(j,10)]]) for j in range(11)]
    trajectories=[[mm(a,v) for a in tp] for v in starts]
    put("T_initial_distributions",starts);put("T_trajectories",trajectories)
    stationary=mat([[F(1,6)],[F(5,6)]]);put("T_stationary",stationary)
    tv=[[sum(abs(q[i][0]-stationary[i][0]) for i in range(2))/2 for q in seq] for seq in trajectories]
    put("T_total_variation",tv)
    tv_threshold=next(k for k,v in enumerate(tv[-1]) if v<F(1,100))
    general_initial=mat([[2],[3]]);put("T_nonunit_initial",general_initial)
    put("T_nonunit_trajectory",[mm(a,general_initial) for a in tp])
    put("T_nonunit_limit",mul(5,stationary))
    markov_specs=[("course",F(3,20),F(3,100)),("slow",F(1,100),F(1,100)),
                  ("oscillating",F(4,5),F(7,10)),("one_step",F(3,4),F(1,4)),
                  ("absorbing_study",F(0),F(1,4)),("identity",F(0),F(0)),("swap",F(1),F(1))]
    markov_records=[]
    for name,alpha,beta in markov_specs:
        a=mat([[1-alpha,beta],[alpha,1-beta]]);r=1-alpha-beta;prefix="markov_"+name
        pows=[power(a,k) for k in range(41)];put(prefix+"_A",a);put(prefix+"_powers",pows)
        put(prefix+"_trajectory",[mm(q,mat([[1],[0]])) for q in pows])
        rec={"name":name,"prefix":prefix,"alpha":str(alpha),"beta":str(beta),"second_eigenvalue":str(r),
             "converges_to_unique_stationary_for_all_probability_starts":abs(r)<1}
        if alpha+beta:
            station=mat([[beta/(alpha+beta)],[alpha/(alpha+beta)]])
            q=mat([[1,beta],[-1,alpha]]);qi=inverse(q);d=diag([r,1])
            for suffix,value in [("stationary",station),("P",q),("P_inverse",qi),("D",d),
                                 ("spectral_powers",[mm(mm(q,power(d,k)),qi) for k in range(41)])]:
                put(prefix+"_"+suffix,value)
        markov_records.append(rec)
    # Speyer (2011), cited in the official PPT notes: a positive doubly stochastic example.
    pi=mul(F(1,3),mat([[1,1,1],[1,1,1],[1,1,1]]));sn=add(S,mul(-1,pi));w=mat([[0],[1],[-1]]);u=mm(S,w)
    for key,value in [("speyer_stationary_projector",pi),("speyer_nilpotent_part",sn),
                      ("speyer_nilpotent_squared",mm(sn,sn)),("speyer_projector_left",mm(pi,sn)),
                      ("speyer_projector_right",mm(sn,pi)),("speyer_w",w),("speyer_Sw",u),
                      ("speyer_S2w",mm(S,u)),("speyer_powers",[power(S,k) for k in range(8)])]:put(key,value)
    jb=cat(mat([[1],[1],[1]]),u,w);ji=inverse(jb)
    put("speyer_chain_basis",jb);put("speyer_chain_basis_inverse",ji);put("speyer_chain_representation",mm(mm(ji,S),jb))
    trace("speyer_chain_inverse",cat(jb,eye(3)))
    probability_grid=[mat([[F(a,4)],[F(b,4)],[F(4-a-b,4)]]) for a in range(5) for b in range(5-a)]
    put("speyer_probability_grid",probability_grid)
    put("speyer_grid_trajectories",[[mm(power(S,k),v) for k in range(4)] for v in probability_grid])
    # Exact real/imaginary components make the real-versus-complex field explicit.
    cp=np.array([[1,1],[-1j,1j]],complex);cd=np.diag([1j,-1j]);ci=np.linalg.inv(cp)
    for key,a in [("complex_rotation_P",cp),("complex_rotation_D",cd),("complex_rotation_P_inverse",ci),
                  ("complex_rotation_reconstruction",cp@cd@ci)]:
        put(key+"_real",a.real.tolist());put(key+"_imag",a.imag.tolist())
    # A nearly dependent eigenbasis: compare the mathematical input and the stored float input.
    near_records=[]
    for q in [4,12,24,40,52,54]:
        eps=F(1,2**q);lam=1+eps;a=mat([[1,1],[0,lam]]);p=mat([[1,1],[0,eps]]);d=diag([1,lam])
        prefix=f"near_q{q}";af=asfloat(a);pf=asfloat(p);df=asfloat(d)
        stored=mat([[F.from_float(float(v)) for v in row] for row in af])
        for suffix,value in [("A",a),("P",p),("D",d),("P_inverse",inverse(p)),("stored_A_exact",stored)]:
            put(prefix+"_"+suffix,value)
        rec={"q":q,"epsilon":str(eps),"lambda_exact":str(lam),"lambda_stored":str(stored[1][1]),
             "stored_input_diagonalizable":stored[1][1]!=1,"condition_P_2":float(np.linalg.cond(pf)),
             "power_checks":[]}
        for k in [10,100]:
            exact=power(a,k);stored_power=power(stored,k)
            direct=np.linalg.matrix_power(af,k);spectral=pf@np.linalg.matrix_power(df,k)@np.linalg.inv(pf)
            ratio=(lam**k-1)/eps;formula=mat([[1,ratio],[0,lam**k]])
            for suffix,value in [(f"power{k}_exact",exact),(f"power{k}_formula",formula),
                                 (f"power{k}_stored_exact",stored_power)]:put(prefix+"_"+suffix,value)
            put(prefix+f"_power{k}_direct_float",direct,"float64")
            put(prefix+f"_power{k}_spectral_float",spectral,"float64")
            rec["power_checks"].append({"k":k,"direct_max_error_vs_stored_exact":float(np.max(abs(direct-asfloat(stored_power)))),
                 "spectral_max_error_vs_stored_exact":float(np.max(abs(spectral-asfloat(stored_power)))),
                 "input_rounding_max_error":float(np.max(abs(asfloat(exact)-asfloat(stored_power))))})
        near_records.append(rec)
    # Twelve seed-specific similarity examples: full eigenspaces and a retained Jordan chain.
    fresh=[]
    for index in range(12):
        n=2+index%3;kind=["distinct","repeated","defective","includes_zero"][index//3]
        h=eye(n);generation=[]
        for j in range(7):
            i,k=rng.choice(n,2,replace=False).tolist();c0=int(rng.choice([-2,-1,1,2]))
            h[i]=[x+c0*y for x,y in zip(h[i],h[k])]
            generation.append({"kind":"add","target":i,"source":k,"factor":str(c0)})
        hi=inverse(h)
        if kind=="distinct":vals=[F(int(v)) for v in rng.choice(np.arange(-4,5),n,replace=False)]
        elif kind in ["repeated","defective"]:vals=[F(2),F(2)]+[F(v) for v in [-1,3][:n-2]]
        else:vals=[F(0),F(0)]+[F(v) for v in [2,-1][:n-2]]
        j=diag(vals)
        if kind=="defective":j[0][1]=F(1)
        a=mm(mm(h,j),hi);name=f"fresh_{index:02d}"
        roots=[(v,vals.count(v)) for v in sorted(set(vals))]
        analyze(name,a,roots)
        for suffix,value in [("H",h),("H_inverse",hi),("J",j),("powers",[power(a,k) for k in range(6)]),
                             ("similarity_powers",[mm(mm(h,power(j,k)),hi) for k in range(6)])]:
            put(name+"_"+suffix,value)
        trace(name+"_H_inverse_trace",cat(h,eye(n)))
        fresh.append({"index":index,"kind":kind,"n":n,"prefix":name,"generator_row_operations":generation})
    summary={"seed":seed,"array_count":len(arrays),"stored_value_count":sum(a.size for a in arrays.values()),
             "exact_array_count":len(exact_arrays),"float_array_count":len(arrays)-len(exact_arrays),
             "eliminations":len(traces),"row_operations":sum(len(t["operations"]) for t in traces.values()),
             "fresh_cases":len(fresh),"T_first_TV_below_one_percent_from_all_study":tv_threshold,
             "T_TV_at_22":str(tv[-1][22]),"T_TV_at_23":str(tv[-1][23]),
             "source_M_coordinate":strings(c),"source_M_output":strings(mm(M,x)),
             "training_updates":0}
    results={"schema":"diagonalization2016-v1","summary":summary,"array_roles":array_roles,
             "array_shapes":{k:list(a.shape) for k,a in arrays.items()},"exact_arrays":exact_arrays,
             "traces":traces,"diagnostics":diagnostics,"basis_permutations":variants,
             "markov_cases":markov_records,"near_dependent_basis":near_records,"fresh_cases":fresh,
             "protocol":{"exact_arithmetic":"Fraction; charpoly is det(tI-A), coefficients descending",
                "npz":"float64 plotting copies of all exact arrays, plus labelled float64 calculation arrays",
                "matrix_convention":"column vectors; T rows are destinations and columns are origins",
                "Speyer_source":"https://mathoverflow.net/questions/51887/non-diagonalizable-doubly-stochastic-matrices",
                "seed_scope":"12 similarity examples; source matrices and designed mechanism examples are fixed",
                "near_basis_scope":"compare direct and spectral float algorithms against powers of stored float input",
                "row_operations":"zero-based indices; each trace stores input, every state, every cumulative E and operations"}}
    (out/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(out/"arrays.npz",**arrays)
    (out/"protocol.json").write_text(json.dumps(results["protocol"],ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False))
    return results

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",default="experiments/output/diagonalization-2016/main")
    ap.add_argument("--seed",type=int,default=48);args=ap.parse_args();run(args.out,args.seed)
