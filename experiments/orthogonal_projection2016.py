"""Exact orthogonal projection, least squares, and finite-precision examples.

Rational inputs and all elimination steps use Fraction. NumPy is used for
sampled drawing coordinates and explicitly labelled float64 calculations.
"""
from __future__ import annotations
from fractions import Fraction as F
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, platform
import numpy as np

def mat(x):
    a=np.asarray(x,dtype=object)
    return np.array([v if isinstance(v,F) else F(str(v)) for v in a.flat],
                    dtype=object).reshape(a.shape)
def eye(n): return mat(np.eye(n,dtype=int))
def zeros(m,n): return mat(np.zeros((m,n),dtype=int))
def col(x): return mat(x).reshape(-1,1)

def rref(a):
    a=mat(a).copy();m,n=a.shape;acc=eye(m);steps=[];piv=[];r=0
    def apply(e,label):
        nonlocal a,acc
        a=e@a;acc=e@acc
        steps.append(dict(label=label,elementary=e.copy(),state=a.copy(),
                          accumulated=acc.copy()))
    for c in range(n):
        candidates=[i for i in range(r,m) if a[i,c]!=0]
        if not candidates: continue
        k=candidates[0]
        if k!=r:
            e=eye(m);e[[r,k]]=e[[k,r]]
            apply(e,dict(operation="swap",rows=[r,k]))
        if a[r,c]!=1:
            s=1/a[r,c];e=eye(m);e[r,r]=s
            apply(e,dict(operation="scale",row=r,factor=str(s)))
        for i in range(m):
            if i!=r and a[i,c]!=0:
                s=-a[i,c];e=eye(m);e[i,r]=s
                apply(e,dict(operation="add",target=i,source=r,factor=str(s)))
        piv.append(c);r+=1
        if r==m: break
    return a,piv,steps

def null_basis(a):
    a=mat(a);rr,p,steps=rref(a);n=a.shape[1]
    free=[j for j in range(n) if j not in p];z=zeros(n,len(free))
    for k,j in enumerate(free):
        z[j,k]=F(1)
        for i,c in enumerate(p): z[c,k]=-rr[i,j]
    return z,rr,p,steps

def inverse(a):
    a=mat(a);n=a.shape[0]
    if a.shape!=(n,n): raise ValueError("square matrix required")
    if n==0:return zeros(0,0)
    rr,p,_=rref(np.hstack((a,eye(n))))
    if not np.array_equal(rr[:,:n],eye(n)):raise ValueError("singular")
    return rr[:,n:]

def rank(a):return len(rref(a)[1])
def solve_consistent(a,b):
    a=mat(a);b=mat(b);rr,p,steps=rref(np.hstack((a,b)))
    n=a.shape[1];k=b.shape[1]
    if any(c>=n for c in p):return None,rr,p,steps
    x=zeros(n,k)
    for i,c in enumerate(p):x[c,:]=rr[i,n:]
    return x,rr,p,steps

def projection(c):
    c=mat(c);m,n=c.shape;_,p,_=rref(c);b=c[:,p]
    return b@inverse(b.T@b)@b.T if p else zeros(m,m)

class Recorder:
    def __init__(self):self.arrays={};self.exact={};self.row_count=0
    def exact_array(self,key,a):
        a=mat(a);self.arrays[key]=np.asarray(a,dtype=np.float64)
        self.exact[key]=dict(shape=list(a.shape),values=[str(v) for v in a.flat])
        return key
    def floating(self,key,a):
        self.arrays[key]=np.asarray(a);return key
    def audit(self,prefix,steps):
        result=[]
        for k,s in enumerate(steps):
            stem=f"{prefix}_step{k:02d}"
            result.append(dict(label=s["label"],**{
                field:self.exact_array(stem+"_"+field,s[field])
                for field in ("elementary","state","accumulated")}))
        self.row_count+=len(steps);return result

    def case(self,name,c,v,source):
        c=mat(c);v=col(v);m,n=c.shape
        rr,p,st=rref(c);b=c[:,p];r=len(p);gram=b.T@b
        gi=inverse(gram);projector=b@gi@b.T if r else zeros(m,m)
        cb=gi@b.T@v;fit=projector@v;res=v-fit
        a0,ar,ap,ast=solve_consistent(c,fit)
        null,_,_,_=null_basis(c)
        amin=a0-null@inverse(null.T@null)@null.T@a0 if null.shape[1] else a0.copy()
        z,zr,zp,zst=null_basis(b.T)
        gr,gp,gst=rref(np.hstack((gram,eye(r)))) if r else (zeros(0,0),[],[])
        fields=dict(c=c,v=v,rref=rr,basis=b,gram=gram,gram_inverse=gi,
                    basis_coefficients=cb,projector=projector,projected=fit,residual=res,
                    coefficients=a0,minimum_norm_coefficients=amin,
                    coefficient_null_basis=null,coefficient_solve_rref=ar,
                    complement_basis=z,complement_rref=zr,
                    combined_basis=np.hstack((b,z)),gram_augmented_rref=gr,
                    normal_residual=c.T@res,
                    idempotence_residual=projector@projector-projector,
                    symmetry_residual=projector.T-projector,
                    image_residual=projector@c-c,
                    complement_projector=eye(m)-projector,
                    coefficient_rebuild=c@a0,
                    coefficient_minimum_rebuild=c@amin,
                    basis_orthogonality=b.T@z)
        out=dict(id=name,source=source,ambient_dimension=m,column_count=n,
                 rank=r,pivot_columns_zero_based=p,
                 nullity=n-r,complement_dimension=m-r,
                 squared_distance=str((res.T@res)[0,0]),
                 projected_squared_norm=str((fit.T@fit)[0,0]),
                 original_squared_norm=str((v.T@v)[0,0]),
                 orthogonal_dot=str((fit.T@res)[0,0]),
                 arrays={k:self.exact_array(name+"_"+k,a) for k,a in fields.items()},
                 row_operations={
                    "c":self.audit(name+"_c",st),
                    "coefficient_solve":self.audit(name+"_solve",ast),
                    "complement":self.audit(name+"_complement",zst),
                    "gram_inverse":self.audit(name+"_gram",gst)})
        return out

def vandermonde(x,degree):
    return mat([[F(str(t))**k for k in range(degree+1)] for t in x])

def exact_poly_product_roots(roots):
    a=[F(1)]
    for r in roots:
        r=F(str(r));q=[F(0)]*(len(a)+1)
        for k,v in enumerate(a):q[k]-=r*v;q[k+1]+=v
        a=q
    return a

def run(out,seed=51):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rec=Recorder();cases=[];rng=np.random.default_rng(seed)
    def add(name,c,v,source):
        d=rec.case(name,c,v,source);cases.append(d);return d
    def arr(case,key):
        name=case["arrays"][key];spec=rec.exact[name]
        return mat(spec["values"]).reshape(spec["shape"])
    r4=add("r4",[[1,1],[1,-1],[-1,1],[4,2]],[1,2,3,4],"lecture p7")
    line=add("line",[[2],[1]],[4,1],"lecture p16-17 and PPT notes")
    plane=add("plane",[[1,-2],[1,0],[0,1]],[1,3,4],"lecture p20")
    c=arr(plane,"c");s=mat([[1,2],[-1,1]])
    changed=add("plane_changed",c@s,[1,3,4],"author basis-change extension")
    rec.exact_array("plane_basis_change",s)
    rec.exact_array("plane_coordinate_change_check",s@arr(changed,"coefficients"))
    redundant=add("plane_redundant",np.column_stack((c,c[:,0]+c[:,1])),[1,3,4],
                  "author same-plane redundant-column extension")
    zero=add("zero_space",zeros(3,0),[1,-2,3],"zero subspace")
    whole=add("whole_space",eye(3),[1,-2,3],"whole ambient space")
    oblique=mat([[1,-2],[0,0]])
    rec.exact_array("oblique_matrix",oblique)
    rec.exact_array("oblique_idempotence",oblique@oblique)
    rec.exact_array("oblique_image",oblique@col([1,1]))
    rec.exact_array("orthogonal_x_axis",mat([[1,0],[0,0]])@col([1,1]))
    rec.exact_array("normal_vector",col([1,-1,2]))
    rec.exact_array("normal_projector",eye(3)-col([1,-1,2])@mat([[1,-1,2]])/F(6))

    tiny=add("three_points",[[1,0],[1,1],[1,2]],[1,2,2],
             "author three-observation line")
    constant=add("constant_x",[[1,2],[1,2],[1,2]],[1,3,5],
                 "author all-x-equal example")
    rx=["2.60","2.72","2.75","2.67","2.68"];ry=["2.00","2.10","2.10","2.03","2.04"]
    rod=add("rod",vandermonde(rx,1),ry,"lecture p27, pounds")
    ra=col([".056",".745"]);rc=arr(rod,"c");rv=arr(rod,"v")
    rec.exact_array("rod_displayed_coefficients",ra)
    rec.exact_array("rod_displayed_fitted",rc@ra)
    rec.exact_array("rod_displayed_residual",rv-rc@ra)
    qx=mat([[1,F("2.65")]])
    rod_comparison=dict(
        exact_prediction=str((qx@arr(rod,"coefficients"))[0,0]),
        displayed_prediction=str((qx@ra)[0,0]),
        exact_sse=rod["squared_distance"],
        displayed_sse=str(((rv-rc@ra).T@(rv-rc@ra))[0,0]))
    px=["0","1","2","3","3.5"];py=["100","118","92","48","7"]
    polynomial_cases=[]
    for d in range(6):
        q=add("quadratic_d"+str(d),vandermonde(px,d),py,
              "lecture p30 data; chosen polynomial degree "+str(d))
        polynomial_cases.append(q)
    quad=polynomial_cases[2];qa=col(["101","29.77","-16.11"])
    rec.exact_array("quadratic_displayed_coefficients",qa)
    rec.exact_array("quadratic_displayed_fitted",arr(quad,"c")@qa)
    rec.exact_array("quadratic_displayed_residual",arr(quad,"v")-arr(quad,"c")@qa)
    roots_poly=col(exact_poly_product_roots(px))
    p4=arr(polynomial_cases[4],"coefficients");base5=np.vstack((p4,[[F(0)]]))
    rec.exact_array("interpolation_vanishing_coefficients",roots_poly)
    rec.exact_array("interpolation_family_coefficients",
                    np.hstack((base5-roots_poly,base5,base5+roots_poly)))
    rec.exact_array("interpolation_family_observed",
                    vandermonde(px,5)@np.hstack((base5-roots_poly,base5,base5+roots_poly)))
    rec.exact_array("interpolation_family_at4",
                    vandermonde(["4"],5)@np.hstack((base5-roots_poly,base5,base5+roots_poly)))
    rec.exact_array("polynomial_sse",
                    [[F(q["squared_distance"]) for q in polynomial_cases]])
    mx=mat([[1,0,0],[1,0,1],[1,1,0],[1,1,1],[1,2,0],[1,2,1]])
    ma=col([2,3,-1]);me=col(["1/2","-1/2","-1","1","1/2","-1/2"])
    multi=add("multi_small",mx,mx@ma+me,"author six observations, two predictors")
    rec.exact_array("multi_small_new_input",mat([[1,F("1.5"),F(".5")]]))
    rec.exact_array("multi_small_new_prediction",
                    mat([[1,F("1.5"),F(".5")]])@arr(multi,"coefficients"))
    trilobite_rows=[
      ["23.14","3.50","3.77"],["14.32","3.97","4.08"],
      ["51.69","10.91","10.72"],["21.15","4.90","4.69"],
      ["31.74","9.33","12.11"],["36.81","11.35","10.10"],
      ["25.13","6.39","6.81"],["32.93","8.46","6.08"],
      ["21.81","6.92","9.01"],["13.88","5.03","4.34"],
      ["21.43","7.03","6.79"],["27.23","5.30","8.19"],
      ["38.15","9.40","8.71"],["40.11","14.98","12.98"],
      ["62.17","12.25","8.71"],["55.94","19.00","13.10"],
      ["23.31","3.84","4.60"],["46.12","8.15","11.42"],
      ["89.43","23.18","21.52"],["47.89","13.56","11.78"]]
    tri=add("trilobite",[[1,r[1],r[2]] for r in trilobite_rows],
            [r[0] for r in trilobite_rows],"MacLeod2005 printed p46 Table1")
    ty=arr(tri,"v");tmean=sum(ty[:,0])/len(ty)
    tsst=sum((v-tmean)**2 for v in ty[:,0]);tsse=F(tri["squared_distance"])
    tri_stats=dict(mean_y=str(tmean),sst=str(tsst),sse=str(tsse),
                   ssr=str(tsst-tsse),r_squared=str(1-tsse/tsst),
                   f_2_17=str(((tsst-tsse)/2)/(tsse/17)),
                   printed_anova_total="32827.24",
                   raw_sum_y_squared=str(sum(v*v for v in ty[:,0])))
    t=mat([F(-1)+F(j,40) for j in range(201)])
    lp=arr(line,"c")@t.reshape(1,-1);lv=arr(line,"v")
    rec.exact_array("line_parameter_grid",t)
    rec.exact_array("line_candidate_points",lp)
    rec.exact_array("line_distance_squared",
                    [[sum((lv[i,0]-lp[i,j])**2 for i in range(2))
                      for j in range(lp.shape[1])]])
    rnull=arr(redundant,"coefficient_null_basis")
    rcoef=arr(redundant,"coefficients")
    rt=mat([F(j,10) for j in range(-30,31)])
    rec.exact_array("redundant_parameter_grid",rt)
    rec.exact_array("redundant_coefficient_family",rcoef+rnull@rt.reshape(1,-1))
    rec.exact_array("redundant_fitted_family",
                    arr(redundant,"c")@(rcoef+rnull@rt.reshape(1,-1)))
    sample_x=np.linspace(-.25,4.25,361)
    rec.floating("polynomial_sample_x",sample_x)
    rec.floating("polynomial_sample_values",np.vstack([
        np.polynomial.polynomial.polyval(sample_x,np.asarray(arr(q,"coefficients"),
                                                            float).ravel())
        for q in polynomial_cases]))
    family=np.asarray(rec.arrays["interpolation_family_coefficients"],float)
    rec.floating("interpolation_sample_values",np.vstack([
        np.polynomial.polynomial.polyval(sample_x,family[:,j]) for j in range(3)]))
    # Exact fresh cases: random invertible row operations preserve the chosen rank.
    fresh=[]
    dimensions=[(2,0),(2,1),(2,2),(3,1),(3,2),(3,3),
                (4,1),(4,2),(4,3),(4,4),(5,2),(5,4)]
    for idx,(m,r) in enumerate(dimensions):
        e=eye(m);generation=[]
        for step in range(5):
            i,j=rng.choice(m,2,replace=False).tolist()
            scale=int(rng.choice([-2,-1,1,2]));el=eye(m);el[i,j]=F(scale)
            e=el@e;generation.append(dict(
                label=dict(operation="add",target=i,source=j,factor=str(scale)),
                elementary=el.copy(),state=e.copy(),accumulated=e.copy()))
        b=e[:,:r]
        if r:
            redundant_column=b@col(rng.integers(-2,3,size=r).tolist())
            fc=np.hstack((b,redundant_column)) if idx%2 else b.copy()
        else:fc=zeros(m,2)
        fv=col(rng.integers(-5,6,size=m).tolist())
        q=add("fresh_%02d"%idx,fc,fv,"author seed%d fresh exact case"%seed)
        q["generation_row_operations"]=rec.audit("fresh_%02d_generation"%idx,generation)
        q["expected_rank"]=r;fresh.append(q["id"])

    near_rows=[]
    q_values=[0,10,20,24,25,26,27,30,40,48,49,50,51,52,53,54,60]
    for q in q_values:
        eps=F(1,2**q);c=mat([[1,1],[0,eps],[0,0]]);v=col([1,1,1])
        exact_a=col([1-F(2**q),F(2**q)]);exact_fit=c@exact_a
        prefix="near_q%02d"%q
        rec.exact_array(prefix+"_c_exact",c)
        rec.exact_array(prefix+"_gram_exact",c.T@c)
        rec.exact_array(prefix+"_coefficients_exact",exact_a)
        rec.exact_array(prefix+"_fitted_exact",exact_fit)
        cf=np.asarray(c,float);vf=np.asarray(v,float)
        gf=cf.T@cf;rhs=cf.T@vf;sv=np.linalg.svd(cf,compute_uv=False)
        tol=float(sv[0]*max(cf.shape)*np.finfo(float).eps)
        Q,R=np.linalg.qr(cf,mode="reduced")
        aqr=np.linalg.solve(R,Q.T@vf)
        als,lsres,lsrank,lss=np.linalg.lstsq(cf,vf,rcond=None)
        values={"c":cf,"gram":gf,"rhs":rhs,"singular_values":sv,
                "qr_q":Q,"qr_r":R,"qr_coefficients":aqr,"qr_fitted":cf@aqr,
                "lstsq_coefficients":als,"lstsq_fitted":cf@als,
                "lstsq_residual_array":lsres,
                "converted_exact_coefficients":np.asarray(exact_a,float),
                "converted_exact_fitted":cf@np.asarray(exact_a,float)}
        normal_status="solved"
        try:
            an=np.linalg.solve(gf,rhs)
            values["normal_coefficients"]=an;values["normal_fitted"]=cf@an
        except np.linalg.LinAlgError:
            normal_status="singular"
        reference=np.asarray(exact_fit,float)
        errors={name:float(np.max(np.abs(values[name+"_fitted"]-reference)))
                for name in ["qr","lstsq","converted_exact"]}
        if normal_status=="solved":errors["normal"]=float(
            np.max(np.abs(values["normal_fitted"]-reference)))
        near_rows.append(dict(q=q,epsilon=str(eps),exact_rank=2,
            default_numeric_rank=int(np.linalg.matrix_rank(cf)),
            default_tolerance=tol,lstsq_rank=int(lsrank),
            gram_lower_right=float(gf[1,1]),normal_status=normal_status,
            fitted_max_errors=errors,
            coefficient_rounding_error=[
                str(F.from_float(float(x))-y)
                for x,y in zip(np.asarray(exact_a,float).flat,exact_a.flat)],
            arrays={name:rec.floating(prefix+"_"+name,x) for name,x in values.items()}))

    # Geometric samples are generated from the fixed exact matrices.
    theta=np.linspace(0,2*np.pi,181)
    circle=np.vstack((np.cos(theta),np.sin(theta)))
    rec.floating("unit_circle",circle)
    rec.floating("line_projected_circle",np.asarray(arr(line,"projector"),float)@circle)
    gx,gy=np.meshgrid(np.linspace(-2,3,31),np.linspace(-2,3,31))
    points=np.vstack((gx.ravel(),gy.ravel()))
    rec.floating("plane_coefficient_grid",points)
    rec.floating("plane_point_grid",np.asarray(arr(plane,"c"),float)@points)
    a0=np.linspace(-1,3,81);a1=np.linspace(-1,2,81)
    ag0,ag1=np.meshgrid(a0,a1);aa=np.vstack((ag0.ravel(),ag1.ravel()))
    tc=np.asarray(arr(tiny,"c"),float);tv=np.asarray(arr(tiny,"v"),float)
    rec.floating("three_point_coefficient_grid",aa)
    rec.floating("three_point_sse_grid",np.sum((tv-tc@aa)**2,axis=0).reshape(81,81))
    cc=np.asarray(arr(constant,"c"),float);cv=np.asarray(arr(constant,"v"),float)
    rec.floating("constant_x_sse_grid",np.sum((cv-cc@aa)**2,axis=0).reshape(81,81))
    result=dict(
        lesson_id="orthogonal-projection-2016",seed=int(seed),
        created_at=datetime.now(timezone.utc).isoformat(),
        runtime=dict(python=platform.python_version(),numpy=np.__version__),
        cases=cases,fresh_case_ids=fresh,rod_comparison=rod_comparison,
        trilobite_statistics=tri_stats,near_parallel=near_rows,
        polynomial_degree_cases=[q["id"] for q in polynomial_cases],
        exact_arrays=rec.exact,
        array_schema={k:dict(shape=list(v.shape),dtype=str(v.dtype),
                            exact=k in rec.exact) for k,v in rec.arrays.items()},
        counts=dict(cases=len(cases),fresh_cases=len(fresh),
                    arrays=len(rec.arrays),exact_arrays=len(rec.exact),
                    saved_values=sum(a.size for a in rec.arrays.values()),
                    row_operations=rec.row_count,near_parallel_cases=len(near_rows)))
    protocol=dict(
        seed=int(seed),arithmetic="Fraction for exact work; float64 for named near-parallel cases and plot samples",
        rank_basis="first pivot columns of original C, obtained by full exact RREF",
        projection="B(B^TB)^(-1)B^T, where B contains the independent original columns",
        zero_space="m-by-0 basis, zero m-by-m projector",
        coefficient_solution="free coefficients=0 particular solution of C a=P v; null(C) saved",
        minimum_norm_coefficients="subtract orthogonal projection of particular coefficients onto null(C)",
        near_parallel=dict(C="[ [1,1],[0,2^-q],[0,0] ]",v=[1,1,1],
            exact_coefficients=["1-2^q","2^q"],reference_fit=[1,1,0],
            methods=["solve(C.T@C,C.T@v)","reduced QR then triangular solve","numpy.linalg.lstsq(rcond=None)"],
            errors="fitted output compared with exact [1,1,0]; coefficient conversion error uses Fraction.from_float",
            normal_singularity="recorded as status, no replacement output"),
        source_data=dict(rod="lecture p27",quadratic="lecture p30",
                         trilobites="MacLeod2005 Table1 printed p46"),
        row_operations="zero-based indices; each elementary/state/accumulated matrix saved",
        training_updates=0)
    np.savez_compressed(out/"arrays.npz",**rec.arrays)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(dict(output=str(out),counts=result["counts"],
          rod=rod_comparison,trilobite=tri_stats,
          near_summary=[{k:v for k,v in n.items() if k not in ["arrays"]}
                        for n in near_rows]),ensure_ascii=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="experiments/output/orthogonal-projection-2016/main")
    p.add_argument("--seed",type=int,default=51)
    args=p.parse_args();run(args.out,args.seed)
