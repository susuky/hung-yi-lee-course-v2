"""Exact basis experiments for Hung-yi Lee's 2016 Basis lecture."""
from __future__ import annotations
from fractions import Fraction as F
from pathlib import Path
import argparse, itertools, json, platform
import numpy as np

def qmatrix(a):
    a=np.asarray(a,dtype=object)
    return np.array([F(v) for v in a.flat],dtype=object).reshape(a.shape)

def rref(a, record=False):
    a=qmatrix(a).copy(); m,n=a.shape; r=0; piv=[]; events=[]
    def keep(op):
        if record: events.append({"operation":op,"matrix":a.copy()})
    for j in range(n):
        p=next((k for k in range(r,m) if a[k,j]),None)
        if p is None: continue
        if p!=r:
            a[[r,p]]=a[[p,r]]; keep({"type":"swap","rows":[r,p]})
        if a[r,j]!=1:
            c=1/a[r,j]; a[r]*=c; keep({"type":"scale","row":r,"factor":str(c)})
        for k in range(m):
            if k!=r and a[k,j]:
                c=-a[k,j]; a[k]+=c*a[r]; keep({"type":"add","target":k,"source":r,"factor":str(c)})
        piv.append(j); r+=1
        if r==m: break
    return a,piv,events

def rank(a):
    return len(rref(a)[1])

def nullspace(a):
    a=qmatrix(a); rr,piv,_=rref(a); n=a.shape[1]
    free=[j for j in range(n) if j not in piv]
    out=qmatrix(np.zeros((n,len(free)),dtype=int))
    for k,j in enumerate(free):
        out[j,k]=F(1)
        for i,p in enumerate(piv):out[p,k]=-rr[i,j]
    return out

def solve_any(a,b):
    a=qmatrix(a); b=qmatrix(b)
    if b.ndim==1:b=b[:,None]
    m,n=a.shape; rr,piv,_=rref(np.hstack([a,b]))
    if any(all(v==0 for v in row[:n]) and any(v!=0 for v in row[n:]) for row in rr):
        return None
    out=qmatrix(np.zeros((n,b.shape[1]),dtype=int))
    for i,p in enumerate(piv):
        if p<n:out[p]=rr[i,n:]
    return out

def inverse(a):
    a=qmatrix(a); x=solve_any(a,np.eye(len(a),dtype=int))
    if x is None or rank(a)!=len(a):raise ValueError("singular")
    return x

def basis_check(a,b):
    a=qmatrix(a);b=qmatrix(b)
    d=rank(a); r=rank(b); joined=rank(np.hstack([a,b]))
    return {"dimension":d,"candidate_count":b.shape[1],"candidate_rank":r,
            "augmented_rank":joined,"contained":joined==d,"independent":r==b.shape[1],
            "generates":joined==d and r==d,"basis":joined==d and r==d==b.shape[1]}

def reduce_generators(a,order):
    a=qmatrix(a);active=list(range(a.shape[1]));d=rank(a);trace=[]
    for j in order:
        rest=[k for k in active if k!=j]; rr=rank(a[:,rest]); removed=rr==d
        if removed:active=rest
        trace.append({"candidate":j,"trial_rank":rr,"removed":removed,"remaining":active.copy()})
    return {"basis_indices":active,"trace":trace}

def extend_independent(a,start,order):
    a=qmatrix(a);active=list(start);d=rank(a)
    if rank(a[:,active])!=len(active):raise ValueError("starting vectors must be independent")
    trace=[]
    for j in order:
        if j in active:continue
        before=len(active);rr=rank(a[:,active+[j]]);accepted=rr>before
        if accepted:active.append(j)
        trace.append({"candidate":j,"rank_before":before,"trial_rank":rr,"accepted":accepted,
                      "remaining":active.copy(),"complete":len(active)==d})
    return {"basis_indices":active,"trace":trace}

def run(out_dir,seed=11,fresh_count=12):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    arrays={};exact={}; events=[]
    def save(name,a):
        a=np.asarray(a)
        arrays[name]=np.asarray(a,dtype=float)
        if a.dtype==object or np.issubdtype(a.dtype,np.integer):
            exact[name]=[[str(v) for v in row] for row in a] if a.ndim==2 else [str(v) for v in a.flat]
        return a
    def analyze(name,a,track=False):
        a=qmatrix(a);rr,piv,steps=rref(a,record=track);n=nullspace(a)
        save(name,a);save(name+"_rref",rr);save(name+"_null",n)
        basis=a[:,piv];save(name+"_basis",basis);coordinates=solve_any(basis,a)
        save(name+"_coordinates",coordinates)
        for k,e in enumerate(steps):
            key=name+f"_operation_{k:03}";save(key,e["matrix"])
            events.append({"source":name,"array":key,"operation":e["operation"]})
        assert np.all(a@n==0) and np.all(basis@coordinates==a)
        return {"name":name,"shape":list(a.shape),"rank":len(piv),"nullity":a.shape[1]-len(piv),
                "pivot_indices":piv,"operations":len(steps)}

    # Four bases shown on PDF/PPT page 4.
    r2_bases=[[[1,0],[0,1]],[[1,1],[1,-1]],[[1,-3],[3,1]],[[1,1],[1,2]]]
    r2=[];target=qmatrix([[3],[1]]);save("r2_target",target)
    for i,b in enumerate(r2_bases):
        b=qmatrix(b);rec=analyze(f"r2_{i}",b)
        co=solve_any(b,target);save(f"r2_{i}_target_coordinates",co)
        rec["determinant"]=str(b[0,0]*b[1,1]-b[0,1]*b[1,0])
        rec["target_coordinates"]=[str(v) for v in co.flat]
        rec["condition_2"]=float(np.linalg.cond(np.array(b,dtype=float)))
        r2.append(rec)

    # Page 5 matrix / page 9 matrix. The vector list on page 9 prints +6.
    a=qmatrix([[1,2,-1,2,1,2],[-1,-2,1,2,3,6],[2,4,-3,2,0,3],[-3,-6,2,0,3,9]])
    wrong=a.copy();wrong[3,1]=F(6)
    a_info=analyze("source_A",a,True); wrong_info=analyze("source_A_plus6",wrong,True)
    normal=qmatrix([[3,-2,-1,1]])
    save("source_normal",normal);save("source_normal_A",normal@a);save("source_normal_plus6",normal@wrong)
    subsets={}
    for label,matrix in [("correct",a),("plus6",wrong)]:
        rows=[];bases=[]
        for mask in range(2**matrix.shape[1]):
            idx=[j for j in range(matrix.shape[1]) if mask>>j&1];r=rank(matrix[:,idx]);d=rank(matrix)
            rows.append([mask,len(idx),r,int(r==len(idx)),int(r==d),int(r==d==len(idx))])
            if r==d==len(idx):bases.append(idx)
        save(label+"_subset_table",np.array(rows,dtype=int))
        save(label+"_all_bases",np.array(bases,dtype=int))
        subsets[label]={"basis_count":len(bases),"bases_zero_based":bases}
    reductions=[reduce_generators(a,list(reversed(range(6)))),reduce_generators(a,list(range(6)))]
    extensions=[extend_independent(a,[],list(range(6))),
                extend_independent(a,[1],list(range(6))),
                extend_independent(a,[4,5],list(range(6)))]
    for kind,items in [("reduction",reductions),("extension",extensions)]:
        for i,z in enumerate(items):
            b=a[:,z["basis_indices"]];save(f"{kind}_{i}_basis",b);save(f"{kind}_{i}_coordinates",solve_any(b,a))
    # A concrete instance of the AC=B proof, including both coordinate directions.
    h=a[:,[0,2,3]];c=qmatrix([[1,0,1],[1,1,0],[0,1,1]])
    b=h@c;cinv=inverse(c);u=qmatrix([[2],[-1],[3]]);v=b@u
    save("proof_H",h);save("proof_C",c);save("proof_B",b);save("proof_C_inverse",cinv)
    save("proof_B_coordinates",u);save("proof_target",v);save("proof_H_coordinates",c@u)
    save("proof_CB",h@c-b);save("proof_inverse_product",cinv@c)
    extra=np.hstack([h,(h[:,0]+h[:,1])[:,None]])
    save("proof_four_vectors",extra);save("proof_four_relation",nullspace(extra))
    # Page 15 hyperplane and pages 19-20 plane.
    h4=qmatrix([[3,-5,6],[1,0,0],[0,1,0],[0,0,1]])
    plane_h=qmatrix([[1,-2],[1,0],[0,1]])
    plane_c=qmatrix([[1,-1],[1,1],[0,1]])
    hyper_info=analyze("hyperplane_H",h4)
    plane_info=analyze("plane_H",plane_h)
    plane_c_info=analyze("plane_C",plane_c)
    save("hyperplane_equation",qmatrix([[1,-3,5,-6]]))
    save("hyperplane_equation_values",qmatrix([[1,-3,5,-6]])@h4)
    save("plane_equation",qmatrix([[1,-1,2]]))
    save("plane_equation_values",qmatrix([[1,-1,2]])@plane_c)
    save("plane_C_in_H",solve_any(plane_h,plane_c))
    grid=qmatrix(np.array(list(itertools.product(range(-2,3),repeat=2))).T)
    save("plane_grid_coordinates",grid);save("plane_grid_points",plane_c@grid)
    # Three written parameters can still describe a two-dimensional space.
    redundant=np.hstack([plane_c,(plane_c[:,0]+plane_c[:,1])[:,None]])
    analyze("redundant_parameterization",redundant)
    t=qmatrix(np.arange(-3,4)); co=np.array([[F(2)-s,-F(1)-s,s] for s in t],dtype=object).T
    save("redundant_family_t",t);save("redundant_family_coefficients",co)
    save("redundant_family_outputs",redundant@co)
    # PDF/PPT page 22.
    b22=qmatrix([[1,1,0],[-1,0,1],[1,1,1],[0,-1,-1]])
    h22=qmatrix([[-1,0,-1],[1,0,0],[0,1,0],[0,0,1]])
    analyze("page22_B",b22,True);analyze("page22_H",h22)
    save("page22_equation",qmatrix([[1,1,0,1]]))
    save("page22_membership_values",qmatrix([[1,1,0,1]])@b22)
    save("page22_B_in_H",solve_any(h22,b22))
    target22=b22@qmatrix([[2],[-1],[3]])
    save("page22_target",target22);save("page22_target_in_B",solve_any(b22,target22))
    # Page 23: establish membership and independence separately.
    a23=qmatrix([[1,-1,3,1],[1,3,1,1],[1,1,-1,-1],[2,-1,1,-1]])
    b23=qmatrix([[1,1,0],[2,0,1],[0,0,1],[0,1,1]])
    analyze("page23_A",a23,True);analyze("page23_B",b23,True)
    save("page23_joined",np.hstack([a23,b23]))
    save("page23_B_in_A",solve_any(a23,b23))
    save("page23_A_in_B",solve_any(b23,a23))
    save("page23_normal",qmatrix([[-2,1,-3,2]]))
    save("page23_normal_B",qmatrix([[-2,1,-3,2]])@b23)
    outside=b23.copy();outside[0,2]+=1
    save("page23_outside_candidate",outside)
    save("page23_outside_residual",qmatrix([[-2,1,-3,2]])@outside)

    # A complete logical checklist, including the zero subspace.
    empty=qmatrix(np.empty((3,0),dtype=int));zero=qmatrix(np.zeros((3,1),dtype=int))
    cases=[
       ("plane_basis",plane_h,plane_c),
       ("plane_one_vector",plane_h,plane_c[:,:1]),
       ("plane_redundant",plane_h,redundant),
       ("independent_wrong_space",plane_h,qmatrix([[1,0],[0,1],[0,0]])),
       ("same_dimension_wrong_space",a23,outside),
       ("source_page23",a23,b23),
       ("zero_empty_basis",empty,empty),
       ("zero_with_zero_vector",empty,zero)]
    checklist=[]
    for name,aa,bb in cases:
        save("check_"+name+"_space",aa);save("check_"+name+"_candidate",bb)
        checklist.append({"name":name,**basis_check(aa,bb)})
    # Numerical coordinates for exact bases of the same R^2.
    floats=[]
    for power in [0,4,8,16,24,32,40,48,50,52,53,54,60]:
        eps=F(1,2**power);bb=qmatrix([[1,1],[0,eps]]);tar=qmatrix([[1],[1]])
        co=solve_any(bb,tar);bf=np.array(bb,dtype=float);tf=np.array(tar,dtype=float)
        cf=np.linalg.solve(bf,tf);reconstructed=bf@cf
        sv=np.linalg.svd(bf,compute_uv=False);tol=float(sv[0]*2*np.finfo(float).eps)
        save(f"near_q{power}_basis",bb);save(f"near_q{power}_coordinates_exact",co)
        arrays[f"near_q{power}_coordinates_float"]=cf
        arrays[f"near_q{power}_reconstructed"]=reconstructed
        arrays[f"near_q{power}_singular_values"]=sv
        floats.append({"q":power,"epsilon":str(eps),"exact_rank":2,
            "numpy_rank":int(np.linalg.matrix_rank(bf)),"threshold":tol,
            "condition_2":float(np.linalg.cond(bf)),
            "exact_coordinates":[str(x) for x in co.flat],
            "float_coordinates":[float(x) for x in cf.flat],
            "reconstructed":[float(x) for x in reconstructed.flat],
            "residual_norm_2":float(np.linalg.norm(reconstructed-tf))})
    save("near_summary",np.array([[x["q"],float(F(x["epsilon"])),x["numpy_rank"],
          x["condition_2"],x["residual_norm_2"]] for x in floats]))
    save("stable_alternative_basis",qmatrix(np.eye(2,dtype=int)))
    save("stable_alternative_coordinates",qmatrix([[1],[1]]))
    # New reproducible problems: construct an exact independent basis, then mix it.
    rng=np.random.default_rng(seed);fresh=[]
    for i in range(fresh_count):
        n=3+i%3;d=1+i%(n-1);m=d+2
        u=np.vstack([np.eye(d,dtype=int),rng.integers(-3,4,size=(n-d,d))])
        transform=np.eye(n,dtype=int)
        for step in range(4):
            rr,ss=rng.choice(n,2,replace=False);k=int(rng.choice([-2,-1,1,2]))
            transform[rr]+=k*transform[ss]
        base=qmatrix(transform@u)
        mix=np.hstack([np.eye(d,dtype=int),rng.integers(-3,4,size=(d,2))])
        perm=rng.permutation(m);mix=qmatrix(mix[:,perm]);aa=base@mix
        label=f"fresh_{i:02}";info=analyze(label,aa,True)
        save(label+"_constructor_basis",base);save(label+"_constructor_mix",mix)
        save(label+"_constructor_transform",qmatrix(transform))
        co=qmatrix(rng.integers(-3,4,size=(d,5)));targets=base@co
        bb=aa[:,info["pivot_indices"]];ans=solve_any(bb,targets)
        save(label+"_target_constructor_coordinates",co);save(label+"_targets",targets)
        save(label+"_target_basis_coordinates",ans)
        start=[info["pivot_indices"][-1]]
        ext=extend_independent(aa,start,list(range(m)))
        fresh.append({**info,"constructor_dimension":d,"column_permutation":perm.tolist(),
                      "extension":ext,"reduction":reduce_generators(aa,list(reversed(range(m))))})
        assert np.all(bb@ans==targets)
    results={"seed":seed,"numpy_version":np.__version__,"python_version":platform.python_version(),
        "arithmetic":"Fraction for algebra; float64 only in explicitly labeled numerical coordinate experiments",
        "indexing":"matrix and subset indices saved zero-based; lesson displays one-based",
        "r2":r2,"source_correct":a_info,"source_plus6":wrong_info,"subsets":subsets,
        "reductions":reductions,"extensions":extensions,"hyperplane":hyper_info,
        "plane":plane_info,"plane_candidate":plane_c_info,"basis_checks":checklist,
        "floating_coordinates":floats,"fresh_cases":fresh,"row_operations":events,
        "exact_arrays":exact,"array_count":len(arrays),"array_values":sum(v.size for v in arrays.values())}
    np.savez_compressed(out/"arrays.npz",**arrays)
    # Row-operation matrices are stored in arrays.npz; JSON keeps the operation list.
    for e in results["row_operations"]:e.pop("matrix",None)
    (out/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return results

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="experiments/output/basis-dimension-2016")
    parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--fresh-count",type=int,default=12)
    args=parser.parse_args();r=run(args.out,args.seed,args.fresh_count)
    print(json.dumps({k:r[k] for k in ["seed","array_count","array_values","source_correct","source_plus6","subsets"]},
          ensure_ascii=False),flush=True)
