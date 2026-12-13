"""Exact experiments for Review & Complement (Linear Algebra, 2016).
The examples below are constructed for this lesson, not quoted numerical examples.
"""
from __future__ import annotations
from fractions import Fraction as F
from pathlib import Path
import argparse, itertools, json, math, platform
import numpy as np

def qm(a):
    a=np.asarray(a,dtype=object)
    return np.array([F(v) for v in a.flat],dtype=object).reshape(a.shape)

def eye(n): return qm(np.eye(n,dtype=int))

def rref(a,record=False):
    a=qm(a).copy();m,n=a.shape;p=eye(m);row=0;piv=[];events=[]
    def apply(e,operation):
        nonlocal a,p
        a=e@a;p=e@p
        if record:events.append({"operation":operation,"elementary":e.copy(),"state":a.copy(),"accumulated":p.copy()})
    for col in range(n):
        source=next((i for i in range(row,m) if a[i,col]),None)
        if source is None:continue
        if source!=row:
            e=eye(m);e[[source,row]]=e[[row,source]]
            apply(e,{"type":"swap","rows":[row,source]})
        if a[row,col]!=1:
            factor=1/a[row,col];e=eye(m);e[row,row]=factor
            apply(e,{"type":"scale","row":row,"factor":str(factor)})
        for i in range(m):
            if i!=row and a[i,col]:
                factor=-a[i,col];e=eye(m);e[i,row]=factor
                apply(e,{"type":"add","target":i,"source":row,"factor":str(factor)})
        piv.append(col);row+=1
        if row==m:break
    return a,piv,events,p

def rank(a):return len(rref(a)[1])

def nullspace(a):
    a=qm(a);rr,piv,_,_=rref(a);n=a.shape[1]
    free=[j for j in range(n) if j not in piv]
    z=qm(np.zeros((n,len(free)),dtype=int))
    for k,j in enumerate(free):
        z[j,k]=F(1)
        for i,p in enumerate(piv):z[p,k]=-rr[i,j]
    return z

def solve(a,b):
    a=qm(a);b=qm(b)
    if b.ndim==1:b=b[:,None]
    m,n=a.shape
    rr,piv,_,_=rref(np.hstack([a,b]))
    if any(all(v==0 for v in row[:n]) and any(v!=0 for v in row[n:]) for row in rr):return None
    x=qm(np.zeros((n,b.shape[1]),dtype=int))
    for i,j in enumerate(piv):
        if j<n:x[j]=rr[i,n:]
    return x

def inverse(a):
    a=qm(a);rr,piv,_,p=rref(a)
    if a.shape[0]!=a.shape[1] or len(piv)!=len(a):raise ValueError("The matrix is not invertible.")
    return p

def parity(p):
    return -1 if sum(p[i]>p[j] for i in range(len(p)) for j in range(i+1,len(p)))%2 else 1

def det_terms(a):
    a=qm(a);n=len(a)
    if a.shape!=(n,n):raise ValueError("A determinant requires a square matrix.")
    perms=list(itertools.permutations(range(n)));terms=[]
    for p in perms:
        product=F(1)
        for i,j in enumerate(p):product*=a[i,j]
        terms.append(F(parity(p))*product)
    return perms,terms

def det(a):return sum(det_terms(a)[1],F(0))

def rank2(a):
    a=np.asarray(a,dtype=object)
    if not np.any(a):return 0
    return 2 if a[0,0]*a[1,1]-a[0,1]*a[1,0] else 1

def unimodular(n,rng):
    u=eye(n)
    for _ in range(2*n+2):
        if n<2:break
        i,j=map(int,rng.choice(n,2,replace=False))
        u[i]+=int(rng.choice([-2,-1,1,2]))*u[j]
    if n and rng.integers(2):u[0]*=-1
    return u

def run(out_dir,seed=11,fresh_count=12):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    arrays={};exact={};schema={};matrices=[];events=[]
    def save(name,a,is_exact=True):
        a=np.asarray(a)
        arrays[name]=np.asarray(a,dtype=float)
        if is_exact:exact[name]=np.array([str(v) for v in a.flat],dtype=object).reshape(a.shape).tolist()
        schema[name]={"shape":list(a.shape),"dtype":str(arrays[name].dtype),"exact":bool(is_exact)}
        return a
    def analyze(name,a,track=False):
        a=qm(a);rr,piv,steps,p=rref(a,record=track);z=nullspace(a)
        save(name,a);save(name+"_rref",rr);save(name+"_null",z);save(name+"_basis",a[:,piv]);save(name+"_P",p)
        for k,e in enumerate(steps):
            stem=name+f"_op{k:02}"
            for field in ["elementary","state","accumulated"]:save(stem+"_"+field,e[field])
            events.append({"source":name,"stem":stem,"operation":e["operation"]})
        rec={"name":name,"shape":list(a.shape),"rank":len(piv),"nullity":a.shape[1]-len(piv),
             "pivot_columns":piv,"nonzero_rows_before":sum(any(v!=0 for v in row) for row in a),
             "nonzero_rows_rref":sum(any(v!=0 for v in row) for row in rr),"operations":len(steps)}
        matrices.append(rec)
        return rec
    def product_case(name,a,b,track=False):
        a=qm(a);b=qm(b);ab=a@b
        ia=analyze(name+"_A",a,track);ib=analyze(name+"_B",b);iab=analyze(name+"_AB",ab,track)
        u=b[:,rref(b)[1]];c=nullspace(a@u);intersection=u@c
        save(name+"_image_B_basis",u);save(name+"_image_B_coordinates_killed",c)
        save(name+"_intersection_basis",intersection);save(name+"_A_intersection",a@intersection)
        r_a,r_b,r_ab=ia["rank"],ib["rank"],iab["rank"]
        return {"name":name,"shape_A":list(a.shape),"shape_B":list(b.shape),"rank_A":r_a,"rank_B":r_b,
                "rank_AB":r_ab,"intersection_dimension":intersection.shape[1],
                "lower_bound":max(0,r_a+r_b-a.shape[1]),"upper_bound":min(r_a,r_b),
                "A_full_column":r_a==a.shape[1],"B_full_row":r_b==b.shape[0],
                "A_full_rank":r_a==min(a.shape),"B_full_rank":r_b==min(b.shape)}

    # The reduction proof uses a matrix with three nonzero rows but rank two.
    a=qm([[1,2,1],[2,4,2],[1,2,2]]);b=qm([[2,0],[-1,0],[0,1]])
    products=[product_case("reduction",a,b,True)]
    rr,_,_,p=rref(a)
    save("reduction_RB",rr@b);save("reduction_PAB",p@(a@b))
    grid=qm(np.array(list(itertools.product(range(-2,3),repeat=2))).T)
    save("latent_grid",grid);save("reduction_B_grid",b@grid);save("reduction_AB_grid",a@b@grid)

    products.append(product_case("full_minimum_but_zero",[[1,0]],[[0],[1]],True))
    products.append(product_case("rectangular_nonzero",[[1,1]],[[1],[1]]))
    save("rectangular_nonzero_BA",qm([[1],[1]])@qm([[1,1]]))
    products.append(product_case("B_full_row",[[1,2,0],[0,1,1]],[[1,0,0,1],[0,1,0,2],[0,0,1,-1]]))
    products.append(product_case("A_full_column",[[1,0,0],[0,1,0],[0,0,1],[1,1,1]],[[1,2],[2,4],[0,0]]))
    products.append(product_case("rank_preserved_without_full",[[1,0],[0,0]],[[2,4],[0,0]]))
    products.append(product_case("nilpotent",[[0,1],[0,0]],[[0,1],[0,0]]))
    products.append(product_case("two_directions_preserved",[[1,0,0],[0,1,0]],[[1,0],[0,1],[1,1]]))
    # Right/left inverses supply explicit equality certificates.
    full_b=qm([[1,0,0,1],[0,1,0,2],[0,0,1,-1]])
    right=qm([[1,0,0],[0,1,0],[0,0,1],[0,0,0]])
    full_a=qm([[1,0,0],[0,1,0],[0,0,1],[1,1,1]])
    left=qm([[1,0,0,0],[0,1,0,0],[0,0,1,0]])
    save("B_full_row_right_inverse",right);save("B_full_row_BR",full_b@right)
    save("B_full_row_ABR",qm([[1,2,0],[0,1,1]])@full_b@right)
    save("A_full_column_left_inverse",left);save("A_full_column_LA",left@full_a)
    save("A_full_column_LAB",left@full_a@qm([[1,2],[2,4],[0,0]]))

    # Every 2x2 integer pair with entries in {-1,0,1}: possible rank triples.
    small=np.array(list(itertools.product([-1,0,1],repeat=4)),dtype=int).reshape(-1,2,2)
    table=[]
    for i,u in enumerate(small):
        for j,v in enumerate(small):
            ru,rv=rank2(u),rank2(v);rp=rank2(u@v)
            table.append([i,j,ru,rv,rp,max(0,ru+rv-2),min(ru,rv)])
    save("small_integer_matrices",small);save("rank_pair_table",np.array(table,dtype=int))
    rank_triples={}
    for row in table:
        key=f"{row[2]},{row[3]},{row[4]}";rank_triples[key]=rank_triples.get(key,0)+1

    # The homework sum inequality includes the same-shape condition.
    sum_specs=[("disjoint_directions",[[1,0],[0,0]],[[0,0],[0,1]]),
               ("complete_cancellation",[[1,0],[0,0]],[[-1,0],[0,0]]),
               ("same_output_line",[[1,0],[0,0]],[[0,1],[0,0]]),
               ("invertible_cancellation",[[1,2],[0,1]],[[-1,-2],[0,-1]])]
    sums=[]
    for name,aa,bb in sum_specs:
        aa=qm(aa);bb=qm(bb);joined=np.hstack([aa,bb]);stack=np.vstack([eye(aa.shape[1]),eye(aa.shape[1])])
        analyze("sum_"+name+"_A",aa);analyze("sum_"+name+"_B",bb);info=analyze("sum_"+name,aa+bb)
        save("sum_"+name+"_joined",joined);save("sum_"+name+"_stack",stack)
        save("sum_"+name+"_block_product",joined@stack)
        sums.append({"name":name,"rank_A":rank(aa),"rank_B":rank(bb),"rank_sum":info["rank"],
                     "rank_joined":rank(joined),"rank_bound":rank(aa)+rank(bb)})

    # Equal dimension with and without containment; an explicit basis extension.
    v=qm([[1],[1],[0]]);w=qm([[1,0],[1,0],[0,1]])
    same=w@qm([[1,2],[0,1]]);other=qm([[1,0],[1,1],[0,0]])
    for name,mat in [("contained_line",v),("containing_plane",w),("same_plane",same),("other_plane",other)]:
        analyze(name,mat)
    save("contained_line_coordinates",solve(w,v));save("same_plane_coordinates",solve(w,same))
    save("same_plane_reverse_coordinates",solve(same,w))
    save("plane_join_same",np.hstack([w,same]));save("plane_join_other",np.hstack([w,other]))
    subspaces={"line_dimension":rank(v),"plane_dimension":rank(w),"same_join_rank":rank(np.hstack([w,same])),
               "other_join_rank":rank(np.hstack([w,other]))}

    # Relations survive every linear map. Independent columns can be killed.
    dep=qm([[1,0,1],[0,1,1]]);relation=qm([[-1],[-1],[1]])
    transform=qm([[1,2],[0,0]]);save("dependent_inputs",dep);save("dependent_relation",relation)
    save("dependent_outputs",transform@dep);save("dependent_output_relation",transform@dep@relation)
    save("linear_transform",transform);save("independent_inputs",eye(2));save("independent_outputs",transform)
    save("nonlinear_inputs",qm([[1,2]]));save("nonlinear_outputs",qm([[1,2],[1,4]]))
    singleton=[]
    for name,vec in [("nonzero",[[2],[-1]]),("zero",[[0],[0]])]:
        rec=analyze("singleton_"+name,vec);singleton.append(rec)
    generators=qm([[1,0,1,2],[0,1,1,2]])
    active=list(range(4));reduction_trace=[]
    for j in [3,2,1,0]:
        rest=[k for k in active if k!=j];keep=rank(generators[:,rest])==rank(generators)
        if keep:active=rest
        reduction_trace.append({"candidate":j,"removed":keep,"remaining":active.copy()})
    save("minimal_generators",generators);save("minimal_basis",generators[:,active])
    save("minimal_all_coordinates",solve(generators[:,active],generators))

    # Three elementary types: prove the determinant factor before multiplying factors.
    e1=eye(3);e1[[0,2]]=e1[[2,0]]
    e2=eye(3);e2[1,1]=F(-2)
    e3=eye(3);e3[2,0]=F(3)
    det_b=qm([[1,2,0],[0,1,1],[2,0,1]]);prefix=eye(3);det_chain=[]
    save("det_B",det_b)
    for j,e in enumerate([e1,e2,e3],1):
        prefix=e@prefix
        save(f"det_E{j}",e);save(f"det_prefix{j}",prefix);save(f"det_product{j}",prefix@det_b)
        det_chain.append({"step":j,"det_E":str(det(e)),"det_prefix":str(det(prefix)),
                          "det_product":str(det(prefix@det_b))})
    save("det_A",prefix);save("det_AB",prefix@det_b)
    det_summary={"det_A":str(det(prefix)),"det_B":str(det(det_b)),"det_AB":str(det(prefix@det_b)),
                 "singular_det_A":str(det(a)),"singular_det_AB":str(det(a@eye(3)))}

    # Pair each original permutation with its inverse in the transpose.
    trans=qm([[1,2,0,1],[3,-1,2,0],[0,1,1,2],[2,0,-1,1]])
    perms,terms=det_terms(trans);inverse_perms=[];transpose_terms=[];signs=[]
    for perm in perms:
        ip=tuple(perm.index(j) for j in range(len(perm)));inverse_perms.append(ip);signs.append(parity(perm))
        prod=F(parity(ip))
        for i,j in enumerate(ip):prod*=trans.T[i,j]
        transpose_terms.append(prod)
    save("transpose_matrix",trans);save("transpose_matrix_T",trans.T)
    save("transpose_permutations",np.array(perms,dtype=int));save("transpose_inverse_permutations",np.array(inverse_perms,dtype=int))
    save("transpose_signs",np.array(signs,dtype=int));save("transpose_terms",qm(terms));save("transpose_matched_terms",qm(transpose_terms))
    det_summary["transpose_det"]=str(det(trans));det_summary["transpose_det_T"]=str(det(trans.T))

    # Rational points on the unit circle make the rotation equalities exact.
    def rot(c,s):return qm([[c,-s],[s,c]])
    r=rot(F(3,5),F(4,5));s=rot(F(5,13),F(12,13));j=rot(F(0),F(1));p2=qm([[1,0],[0,0]])
    target=qm([[1],[2]]);scale=qm([[2,0],[0,1]])
    for name,mat in [("rotation_R",r),("rotation_S",s),("rotation_J",j),("projection_P",p2),
                     ("rotation_RS",r@s),("rotation_SR",s@r),("rotation_inverse",inverse(r)),
                     ("rotation_transpose",r.T),("rotation_identity",r.T@r),
                     ("scale_D",scale),("rotation_scale_DR",scale@r),("rotation_scale_RD",r@scale),
                     ("projection_PRP",p2@r@p2),("projection_PJP",p2@j@p2)]:
        save(name,mat)
    save("rotation_target",target);save("rotation_R_target",r@target);save("rotation_back",r.T@r@target)
    save("rotation_DR_target",scale@r@target);save("rotation_RD_target",r@scale@target)
    angle=np.linspace(0,2*np.pi,361);circle=np.vstack([np.cos(angle),np.sin(angle)])
    save("circle_angles",angle,False);save("unit_circle",circle,False)
    for name,mat in [("rotation",r),("scaled_after_rotation",scale@r),("projected_rotation",p2@r@p2)]:
        save(name+"_circle",np.asarray(mat,dtype=float)@circle,False)
    rotations={"R_cos":"3/5","R_sin":"4/5","S_cos":"5/13","S_sin":"12/13",
               "product_cos":str((r@s)[0,0]),"product_sin":str((r@s)[1,0]),
               "det_R":str(det(r)),"norm_squared_before":str((target.T@target)[0,0]),
               "norm_squared_after":str(((r@target).T@(r@target))[0,0])}

    # A direction approaches the kernel; exact and tolerance-based ranks are both saved.
    near=[];aa=qm([[1,0,0],[0,1,0],[0,0,0]])
    for q in [0,20,40,49,50,51,52,53,54,60]:
        eps=F(1,2**q);bb=qm([[1,0,0],[0,eps,0],[0,1,0]]);cc=aa@bb;cf=np.asarray(cc,dtype=float)
        sigma=np.linalg.svd(cf,compute_uv=False);threshold=float(sigma[0]*max(cf.shape)*np.finfo(float).eps)
        stem=f"near_q{q}";save(stem+"_A",aa);save(stem+"_B",bb);save(stem+"_AB",cc);save(stem+"_singular_values",sigma,False)
        near.append({"q":q,"epsilon":str(eps),"rank_A":rank(aa),"rank_B":rank(bb),"exact_rank_AB":rank(cc),
                     "numpy_rank_AB":int(np.linalg.matrix_rank(cf)),"sigma_min_nonzero":float(sigma[1]),
                     "default_threshold":threshold})
    zero_b=qm([[1,0,0],[0,0,0],[0,1,0]])
    products.append(product_case("exact_kernel_alignment",aa,zero_b))
    save("near_rank_table",np.array([[d["q"],float(F(d["epsilon"])),d["exact_rank_AB"],d["numpy_rank_AB"],
                                    d["sigma_min_nonzero"],d["default_threshold"]] for d in near]),False)

    # Fresh examples: construct prescribed image/kernel intersections, then mix coordinates.
    rng=np.random.default_rng(seed);fresh=[]
    for t in range(fresh_count):
        m,n,k=[(2,3,2),(3,3,4),(4,3,2),(3,4,3)][t%4]
        ra=int(rng.integers(1,min(m,n)+1));rb=int(rng.integers(1,min(n,k)+1))
        low=max(0,ra+rb-n);high=min(ra,rb);rp=int(rng.integers(low,high+1))
        inside=list(rng.choice(ra,rp,replace=False)) if rp else []
        outside=list(rng.choice(np.arange(ra,n),rb-rp,replace=False)) if rb-rp else []
        indices=inside+outside
        a0=qm(np.zeros((m,n),dtype=int));b0=qm(np.zeros((n,k),dtype=int))
        for i in range(ra):a0[i,i]=F(1)
        for col,row in enumerate(indices):b0[row,col]=F(1)
        l=unimodular(m,rng);qmat=unimodular(n,rng);h=unimodular(k,rng)
        af=l@a0@inverse(qmat);bf=qmat@b0@h;stem=f"fresh_{t:02}"
        for suffix,mat in [("A0",a0),("B0",b0),("L",l),("Q",qmat),("Q_inverse",inverse(qmat)),("H",h)]:
            save(stem+"_"+suffix,mat)
        rec=product_case(stem,af,bf,True);rec["expected_ranks"]=[ra,rb,rp];fresh.append(rec)

    results={"seed":seed,"matrix_records":matrices,"product_cases":products,"sum_cases":sums,
             "rank_triples":rank_triples,"pair_count":len(table),"subspaces":subspaces,
             "singleton":singleton,"minimal_reduction":reduction_trace,"minimal_basis_columns":active,
             "det_chain":det_chain,"determinants":det_summary,"rotations":rotations,"near_kernel":near,
             "fresh_cases":fresh,"row_operations":events,"exact_arrays":exact,"array_schema":schema,
             "counts":{"arrays":len(arrays),"values":sum(v.size for v in arrays.values()),
                       "matrices":len(matrices),"row_operations":len(events),"product_cases":len(products),
                       "fresh_cases":len(fresh),"training_updates":0}}
    protocol={"source":"2016 Review & Complement, rank again (v4)",
              "source_role":"All numerical matrices in this script are teaching examples constructed for this lesson.",
              "exact_arithmetic":"fractions.Fraction; full Gauss-Jordan operations saved with elementary and accumulated matrices",
              "determinant":"signed permutation expansion, at most four rows",
              "indices":"All saved indices are zero-based; reader-facing labels use one-based indices.",
              "seed":seed,"numpy":np.__version__,"python":platform.python_version(),
              "floating_cases":"circle samples and NumPy SVD/matrix_rank for prescribed powers of two",
              "rank_threshold":"NumPy default: largest singular value * max(shape) * float64 machine epsilon",
              "fresh_generation":"prescribed ranks and intersection, mixed by random integer unimodular matrices",
              "training_updates":0}
    np.savez_compressed(out/"arrays.npz",**arrays)
    (out/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")
    return {"out":str(out),**results["counts"],"determinants":det_summary,"rank_triples":rank_triples}

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--out",default="experiments/output/rank-review-complement-2016/main")
    parser.add_argument("--seed",type=int,default=11);parser.add_argument("--fresh-count",type=int,default=12)
    args=parser.parse_args()
    print(json.dumps(run(args.out,args.seed,args.fresh_count),ensure_ascii=False))
