"""Exact and floating-point experiments for Inverse of Matrix (NTU LA 2016).
Run: python experiments/matrix_inverse2016.py --seed 34 --out experiments/output/matrix-inverse-2016/main
The Fraction calculations keep the original classroom matrices and every row operation.
"""
from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
from pathlib import Path
from fractions import Fraction as Q
from itertools import product
from datetime import datetime, timezone
import argparse, json, platform
import numpy as np

def mat(a):
    return [[v if isinstance(v,Q) else Q(str(v)) for v in row] for row in a]
def eye(n):
    return [[Q(int(i==j)) for j in range(n)] for i in range(n)]
def mm(a,b):
    return [[sum((x*y for x,y in zip(row,col)),Q(0)) for col in zip(*b)] for row in a]
def tr(a): return [list(row) for row in zip(*a)]
def add(a,b): return [[x+y for x,y in zip(r,s)] for r,s in zip(a,b)]
def sub(a,b): return [[x-y for x,y in zip(r,s)] for r,s in zip(a,b)]
def scale(a,c): return [[c*x for x in row] for row in a]
def cat(a,b): return [r+s for r,s in zip(a,b)]
def qjson(a):
    if isinstance(a,Q): return str(a)
    if isinstance(a,(list,tuple)): return [qjson(x) for x in a]
    if isinstance(a,dict): return {k:qjson(v) for k,v in a.items()}
    if isinstance(a,np.generic): return a.item()
    return a
def op(a, kind, i, j=None, c=None):
    z=[row[:] for row in a]
    if kind=="swap": z[i],z[j]=z[j],z[i]
    elif kind=="scale": z[i]=[c*x for x in z[i]]
    elif kind=="add": z[i]=[x+c*y for x,y in zip(z[i],z[j])]
    else: raise ValueError(kind)
    return z
def inverse_op(o):
    if o["kind"]=="swap": return o.copy()
    return dict(o,c=1/o["c"] if o["kind"]=="scale" else -o["c"])
def trace(a, operations, rhs=None):
    n=len(a);m=len(a[0])
    w=cat(a,rhs) if rhs is not None else [r[:] for r in a]
    p=eye(n);states=[w];ps=[p];es=[]
    for o in operations:
        e=op(eye(n),**o);w=op(w,**o);p=mm(e,p)
        states.append(w);ps.append(p);es.append(e)
    return {"matrix":a,"rhs":rhs,"operations":operations,"states":states,"P_states":ps,"elementary":es,"P":p,"R":[r[:m] for r in w],"right":[r[m:] for r in w] if rhs is not None else None}
def reduce(a, rhs=None):
    n,m=len(a),len(a[0]); w=[r[:] for r in a];operations=[];pivots=[];row=0
    def do(kind,i,j=None,c=None):
        nonlocal w
        o={"kind":kind,"i":i}
        if j is not None:o["j"]=j
        if c is not None:o["c"]=c
        w=op(w,**o);operations.append(o)
    for col in range(m):
        k=next((i for i in range(row,n) if w[i][col]),None)
        if k is None:continue
        if k!=row:do("swap",row,k)
        if w[row][col]!=1:do("scale",row,c=1/w[row][col])
        for i in range(n):
            if i!=row and w[i][col]:do("add",i,row,-w[i][col])
        pivots.append(col);row+=1
        if row==n:break
    d=trace(a,operations,rhs);d["pivots"]=pivots;d["rank"]=len(pivots)
    return d
def inv(a):
    d=reduce(a,eye(len(a)))
    if len(a)!=len(a[0]) or d["rank"]!=len(a):raise ValueError("singular or non-square")
    return d["right"]
def null_basis(a):
    d=reduce(a);m=len(a[0]);free=[j for j in range(m) if j not in d["pivots"]]
    out=[]
    for f in free:
        v=[Q(0)]*m;v[f]=Q(1)
        for i,p in enumerate(d["pivots"]):v[p]=-d["R"][i][f]
        out.append(v)
    return tr(out) if out else [[] for _ in range(m)]
def norm_inf(a):return max(sum(abs(v) for v in row) for row in a)
def vec_inf(a):return max(abs(row[0]) for row in a)
def run(seed=34,out="experiments/output/matrix-inverse-2016/main"):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(seed)
    arrays={};exact={};cases=[]
    def put(name,x):
        a=np.asarray(x)
        if a.dtype==object:a=np.array(x,dtype=np.float64)
        arrays[name]=a
        return a
    def record_trace(name,d):
        for key in ("matrix","R","P","states","P_states","elementary"):
            if d[key] is not None and len(d[key]):put(name+"_"+key,d[key])
        if d["rhs"] is not None:put(name+"_rhs",d["rhs"]);put(name+"_right",d["right"])
        exact[name]=qjson(d)
    a2=mat([[1,2],[3,5]]);b2=inv(a2);b=mat([[4],[7]])
    for k,v in {"A":a2,"inverse":b2,"AB":mm(a2,b2),"BA":mm(b2,a2),"b":b,"x":mm(b2,b)}.items():put("basic_"+k,v)
    grid=np.array(list(product(np.linspace(-2,2,9),repeat=2))).T
    put("basic_grid",grid);put("basic_mapped",put("basic_A_float",a2)@grid);put("basic_recovered",put("basic_inverse_float",b2)@arrays["basic_mapped"])
    singular=mat([[1,2],[0,0]]);put("singular_A",singular);put("singular_grid",np.array(singular,dtype=float)@grid)
    exact["basic"]={"A":qjson(a2),"inverse":qjson(b2),"b":qjson(b),"solution":qjson(mm(b2,b))}
    # Original rectangular example, all right inverses, and selected solutions.
    ar=mat([[1,1,0],[1,2,1]]);c0=mat([[2,1],[-1,-1],[0,2]]);z=mat([[1],[-1],[1]])
    cmin=mm(tr(ar),inv(mm(ar,tr(ar))));br=mat([[1],[2]])
    p0=mm(c0,ar);pmin=mm(cmin,ar);x0=mm(c0,br);xmin=mm(cmin,br)
    for k,v in {"A":ar,"C0":c0,"Cmin":cmin,"z":z,"AC0":mm(ar,c0),"C0A":p0,"P0_squared":mm(p0,p0),"P0_transpose":tr(p0),"ACmin":mm(ar,cmin),"Pmin":pmin,"Pmin_squared":mm(pmin,pmin),"b":br,"x0":x0,"xmin":xmin,"unreachable_y":z,"unreachable_reconstruction":mm(c0,mm(ar,z))}.items():put("rect_"+k,v)
    family_params=list(product([-2,-1,0,1,2],repeat=2));cs=[];ps=[];xs=[]
    for alpha,beta in family_params:
        c=add(c0,mm(z,mat([[alpha,beta]])));cs.append(c);ps.append(mm(c,ar));xs.append(mm(c,br))
    put("right_family_parameters",family_params);put("right_family_C",cs);put("right_family_AC",[mm(ar,c) for c in cs]);put("right_family_P",ps);put("right_family_P_squared",[mm(p,p) for p in ps]);put("right_family_x",xs)
    ts=[Q(i,20) for i in range(-120,41)]
    xf=[add(x0,scale(z,t)) for t in ts];norms=[sum(row[0]**2 for row in x) for x in xf]
    put("solution_family_t",ts);put("solution_family_x",xf);put("solution_family_norm2",norms)
    put("solution_family_Ax",[mm(ar,x) for x in xf]);put("solution_minimum",xmin)
    probes=mat([[2,1,-1,3],[1,-2,0,4],[3,0,2,-1]])
    put("rect_probes",probes);put("rect_probe_y",mm(ar,probes));put("rect_probe_P0",mm(p0,probes));put("rect_probe_Pmin",mm(pmin,probes))
    exact["rectangular"]={"A":qjson(ar),"C0":qjson(c0),"Cmin":qjson(cmin),"z":qjson(z),"x0":qjson(x0),"xmin":qjson(xmin),"min_t":"-11/3","min_norm2":"2/3","norm2_polynomial":["3","22","41"],"C0_minus_Cmin":qjson(sub(c0,cmin))}
    # Inverse of a product uses reverse order.
    shear=mat([[1,1],[0,1]]);sinv=inv(shear);ab=mm(a2,shear)
    for k,v in {"A":a2,"B":shear,"AB":ab,"Ainv":b2,"Binv":sinv,"correct":mm(sinv,b2),"wrong":mm(b2,sinv),"correct_left":mm(mm(sinv,b2),ab),"correct_right":mm(ab,mm(sinv,b2)),"wrong_right":mm(ab,mm(b2,sinv)),"transpose_inverse":inv(tr(a2)),"inverse_transpose":tr(b2)}.items():put("product_"+k,v)
    # Three elementary operations from the lecture.
    g=mat([[1,4],[2,5],[3,6]])
    es=[mat([[1,0,0],[0,0,1],[0,1,0]]),mat([[1,0,0],[0,-4,0],[0,0,1]]),mat([[1,0,0],[0,1,0],[2,0,1]])]
    eis=[inv(e) for e in es]
    put("elementary_A",g);put("elementary_E",es);put("elementary_inverse",eis);put("elementary_EA",[mm(e,g) for e in es]);put("elementary_undo",[mm(ei,mm(e,g)) for ei,e in zip(eis,es)])
    p=mm(es[2],mm(es[1],es[0]));pi=mm(eis[0],mm(eis[1],eis[2]));wrong=mm(eis[2],mm(eis[1],eis[0]))
    for k,v in {"P":p,"Pinv":pi,"PA":mm(p,g),"restored":mm(pi,mm(p,g)),"wrong_inverse_order":wrong,"wrong_restored":mm(wrong,mm(p,g))}.items():put("elementary_"+k,v)
    exact["elementary"]={"E":qjson(es),"inverses":qjson(eis),"P":qjson(p),"Pinv":qjson(pi)}
    # The six operations shown as five arrows in PDF43.
    a3=mat([[1,2,3],[2,5,6],[3,4,8]])
    source_ops=[{"kind":"add","i":1,"j":0,"c":Q(-2)},{"kind":"add","i":2,"j":0,"c":Q(-3)},{"kind":"add","i":2,"j":1,"c":Q(2)},{"kind":"scale","i":2,"c":Q(-1)},{"kind":"add","i":0,"j":2,"c":Q(-3)},{"kind":"add","i":0,"j":1,"c":Q(-2)}]
    source=trace(a3,source_ops,eye(3));source["displayed_state_indices"]=[0,2,3,4,5,6];record_trace("source43",source)
    put("source43_displayed",np.array(source["states"],dtype=float)[[0,2,3,4,5,6]])
    multiple=trace(a3,source_ops,g);record_trace("multiple_rhs",multiple);put("multiple_rhs_inverse_product",mm(inv(a3),g))
    for name,a in [("source2",a2),("source3",a3),("source_singular3",mat([[1,1,2],[2,1,1],[1,0,-1]])),("identity3",eye(3)),("zero3",mat([[0,0,0]]*3)),("swap2",mat([[0,1],[1,0]]))]:
        d=reduce(a,eye(len(a)));record_trace(name,d)
        cases.append({"name":name,"shape":[len(a),len(a[0])],"rank":d["rank"],"injective":d["rank"]==len(a[0]),"onto":d["rank"]==len(a),"invertible":d["rank"]==len(a)==len(a[0]),"row_operations":len(d["operations"])})
    # Twelve fresh, reproducible small systems.
    for n in [2,3,4]:
        for j in range(4):
            a=eye(n);construction=[]
            for k in range(3*n):
                i,r=[int(x) for x in rng.choice(n,2,replace=False)]
                kind=["swap","add","scale"][k%3]
                o={"kind":kind,"i":i}
                if kind in ("swap","add"):o["j"]=r
                if kind in ("add","scale"):o["c"]=Q(int(rng.choice([-2,-1,1,2])))
                a=op(a,**o);construction.append(o)
            if j==3:a[-1]=[sum(a[i][k] for i in range(n-1)) for k in range(n)]
            rhs=mat(rng.integers(-3,5,size=(n,3)).tolist());d=reduce(a,rhs)
            name=f"fresh_n{n}_{j}";record_trace(name,d)
            ri=reduce(a,eye(n));put(name+"_P",ri["P"]);put(name+"_null",null_basis(a))
            exact[name]["construction"]=qjson(construction);exact[name]["singular_row_replacement"]=j==3
            if d["rank"]==n:put(name+"_inverse",ri["right"]);put(name+"_inverse_rhs",mm(ri["right"],rhs))
            cases.append({"name":name,"shape":[n,n],"rank":d["rank"],"injective":d["rank"]==n,"onto":d["rank"]==n,"invertible":d["rank"]==n,"row_operations":len(d["operations"])})
    for name,a in [("rect_wide",ar),("rect_tall",c0)]:
        r=reduce(a);cases.append({"name":name,"shape":[len(a),len(a[0])],"rank":r["rank"],"injective":r["rank"]==len(a[0]),"onto":r["rank"]==len(a),"invertible":False,"row_operations":len(r["operations"])})
    # All 625 matrices with entries -2,-1,0,1,2.
    small=[];dets=[];ranks=[];adjs=[];inverses=[];valid=[]
    for a,b,c,d in product(range(-2,3),repeat=4):
        m=mat([[a,b],[c,d]]);det=a*d-b*c;adj=mat([[d,-b],[-c,a]])
        small.append(m);dets.append(det);adjs.append(adj);ranks.append(reduce(m)["rank"])
        inverses.append(scale(adj,Q(1,det)) if det else mat([[0,0],[0,0]]));valid.append(det!=0)
    for k,v in {"matrices":small,"determinants":dets,"ranks":ranks,"adjugates":adjs,"inverses_with_zero_placeholder":inverses,"invertible":valid}.items():put("small2_"+k,v)
    # Exact input-output model. Columns of C describe inputs per product.
    c=mat([[".1",".2",".1"],[".2",".4",".2"],[".3",".1",".1"]]);imc=sub(eye(3),c);leontief=inv(imc)
    initial=mat([[100],[150],[80]]);demand=mat([[90],[80],[60]]);solution=mm(leontief,demand);unit=mat([[1],[0],[0]])
    for k,v in {"C":c,"table":tr(c),"IminusC":imc,"inverse":leontief,"initial_x":initial,"initial_consumption":mm(c,initial),"initial_net":sub(initial,mm(c,initial)),"demand":demand,"solution":solution,"consumption_at_solution":mm(c,solution),"unit_food_response":mm(leontief,unit),"wrong_table_consumption":mm(tr(c),initial),"wrong_table_solution":mm(inv(sub(eye(3),tr(c))),demand)}.items():put("io_"+k,v)
    series_info={}
    for label,rhs in [("demand",demand),("unit_food",unit)]:
        term=rhs;s=mat([[0],[0],[0]]);terms=[];partial=[];err=[];res=[];bound=[];solution_ref=mm(leontief,rhs)
        for k in range(61):
            s=add(s,term);terms.append(term);partial.append(s)
            err.append(vec_inf(sub(solution_ref,s)));res.append(sub(rhs,mm(imc,s)))
            bound.append(Q(4,5)**(k+1)/(1-Q(4,5))*vec_inf(rhs))
            term=mm(c,term)
        for key,value in {"terms":terms,"partial":partial,"error_inf_exact":err,"residual_exact":res,"bound_inf":bound}.items():put("io_"+label+"_"+key,value)
        series_info[label]={"first_six_terms":qjson(terms[:6]),"first_six_partial":qjson(partial[:6]),"final_error_inf":str(err[-1]),"norm_inf_bound":"4/5"}
    shocks=mat([[1,0,0,10,0],[0,1,0,5,0],[0,0,1,0,20]])
    put("io_shocks",shocks);put("io_shock_responses",mm(leontief,shocks))
    changed=[r[:] for r in c];changed[0][1]+=Q(1,20)
    xchanged=mm(inv(sub(eye(3),changed)),demand);linear=scale(mm(leontief,unit),Q(1,20)*solution[1][0])
    put("io_changed_C",changed);put("io_changed_solution",xchanged);put("io_changed_delta",sub(xchanged,solution));put("io_first_order_delta",linear)
    exact["input_output"]={"C":qjson(c),"inverse":qjson(leontief),"solution":qjson(solution),"unit_response":qjson(mm(leontief,unit)),"series":series_info,"changed_C":qjson(changed),"changed_solution":qjson(xchanged),"first_order_delta":qjson(linear)}
    # Conditioning with exact power-of-two epsilon, and fixed demand perturbation.
    epsilon_q=[0,2,4,8,12,16,20,24,28,40,52,54]
    cond_a=[];cond_inv=[];cond_x=[];cond_pert=[];kappa=[];eps=[];delta=Q(1,10**6)
    for q in epsilon_q:
        e=Q(1,2**q);a=mat([[1,1],[1,1+e]]);ai=inv(a);b=mat([[2],[2+e]]);bp=add(b,mat([[0],[delta]]))
        eps.append(e);cond_a.append(a);cond_inv.append(ai);cond_x.append(mm(ai,b));cond_pert.append(mm(ai,bp));kappa.append(norm_inf(a)*norm_inf(ai))
    for key,value in {"epsilon":eps,"A":cond_a,"inverse":cond_inv,"x":cond_x,"perturbed_x":cond_pert,"kappa_inf":kappa}.items():put("conditioning_"+key,value)
    put("conditioning_delta_b",[0,float(delta)])
    alpha=Q(1,2**20);put("scaled_identity",scale(eye(2),alpha));put("scaled_identity_inverse",scale(eye(2),1/alpha))
    exact["conditioning"]={"epsilon_powers":epsilon_q,"delta_b":["0",str(delta)],"scaled_identity_alpha":str(alpha),"scaled_identity_det":str(alpha**2),"scaled_identity_kappa_inf":"1","formula_kappa_inf":"(2+epsilon)^2/epsilon"}
    floating=[]
    for dtype in [np.float32,np.float64]:
        for q,e in zip(epsilon_q,eps):
            a=np.array([[1,1],[1,1+float(e)]],dtype=dtype);bf=np.array([2,2+float(e)],dtype=dtype)
            name=f"floating_{np.dtype(dtype).name}_q{q}"
            put(name+"_A",a);put(name+"_b",bf)
            aq=[[Q.from_float(float(v)) for v in row] for row in a];bq=[[Q.from_float(float(v))] for v in bf]
            rank=reduce(aq)["rank"];entry={"name":name,"dtype":np.dtype(dtype).name,"q":q,"represented_rank":rank,"represented_A":qjson(aq),"represented_b":qjson(bq)}
            if rank==2:
                represented_solution=mm(inv(aq),bq);put(name+"_represented_exact_solution",represented_solution);entry["represented_exact_solution"]=qjson(represented_solution)
            for method in ["solve","inverse"]:
                try:
                    if method=="solve":xf=np.linalg.solve(a,bf)
                    else:
                        af=np.linalg.inv(a);put(name+"_inverse",af);xf=af@bf
                    put(name+"_"+method+"_x",xf);residual=bf.astype(np.float64)-a.astype(np.float64)@xf.astype(np.float64);put(name+"_"+method+"_residual",residual)
                    entry[method]={"status":"returned","solution":xf.astype(float).tolist(),"residual_inf":float(np.max(np.abs(residual))),"intended_solution_error_inf":float(np.max(np.abs(xf.astype(np.float64)-1)))}
                except np.linalg.LinAlgError as ex:entry[method]={"status":"LinAlgError","message":str(ex)}
            floating.append(entry)
    summary={"seed":seed,"created_at":datetime.now(timezone.utc).isoformat(),"python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform(),"source":{"pdf":"sources/pdf/la2016-inverse-v3.pdf","original_pages":[6,7,8,9,10,11,12,13,19,20,21,32,40,43,44,47]},"cases":cases,"exact":exact,"small2_counts":{"total":625,"invertible":sum(valid),"singular":625-sum(valid),"rank0":ranks.count(0),"rank1":ranks.count(1),"rank2":ranks.count(2)},"floating":floating,"array_count":len(arrays),"array_values":sum(a.size for a in arrays.values()),"row_operations_saved":sum(len(v.get("operations",[])) for v in exact.values() if isinstance(v,dict)),"notes":["Right-inverse families, the series, sensitivity and floating examples are new calculations using the classroom matrices.","Series errors and residuals are computed as Fractions before conversion to float for plotting.","Zero inverse entries for singular matrices in small2 arrays are placeholders; use the invertible mask.","The reduction routine pivots in the original coefficient block; a singular left block is reported without claiming an inverse."]}
    np.savez_compressed(out/"arrays.npz",**arrays)
    (out/"results.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({"out":out.as_posix(),"seed":seed,"arrays":len(arrays),"values":summary["array_values"],"operations":summary["row_operations_saved"],"small2_counts":summary["small2_counts"]},ensure_ascii=False),flush=True)
    return summary
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,default=34);ap.add_argument("--out",default="experiments/output/matrix-inverse-2016/main");a=ap.parse_args();run(a.seed,a.out)
