"""Exact experiments for Linear Algebra 2021 Exercise 4.1."""
from pathlib import Path
import argparse,json
import numpy as np
import sympy as sp

LESSON="subspace-image-preimage-exercises-2021"

def M(x):
    if isinstance(x,sp.MatrixBase):return sp.Matrix(x)
    return sp.Matrix([[sp.Rational(str(v)) for v in row] for row in x])

def col(values,n):
    a=sp.Matrix([sp.Rational(str(v)) for v in values])
    return a.reshape(n,1) if n else sp.zeros(0,1)

def basis(a):
    a=M(a);v=a.columnspace()
    return sp.Matrix.hstack(*v) if v else sp.zeros(a.rows,0)

def null_basis(a):
    a=M(a);v=a.nullspace()
    return sp.Matrix.hstack(*v) if v else sp.zeros(a.cols,0)

def contains(v,w):
    v,w=M(v),M(w)
    return v.rows==w.rows and v.row_join(w).rank()==v.rank()

def solve_one(a,b):
    a,b=M(a),M(b)
    if b.shape!=(a.rows,1):raise ValueError("The target must be a column of the same height.")
    aug=a.row_join(b);r,pivots=aug.rref()
    if a.cols in pivots:return None
    x=sp.zeros(a.cols,1)
    for row,pivot in enumerate(pivots):
        if pivot<a.cols:x[pivot,0]=r[row,a.cols]
    return x

def solve_columns(a,b):
    a,b=M(a),M(b)
    if b.cols==0:return sp.zeros(a.cols,0)
    answers=[solve_one(a,b[:,j]) for j in range(b.cols)]
    if any(x is None for x in answers):raise ValueError("A requested target is outside the span.")
    return sp.Matrix.hstack(*answers)

def intersection(v,w):
    v,w=basis(v),basis(w)
    if v.rows!=w.rows:raise ValueError("Both spaces must have the same ambient dimension.")
    block=v.row_join(-w);z=null_basis(block)
    vectors=v*z[:v.cols,:]
    return basis(vectors),block,z

def packet(kind,matrices,info):
    return {"kind":kind,"matrices":{k:M(v) for k,v in matrices.items()},"info":info}

def image_case(a,v,coefficients=None):
    a,v=M(a),M(v)
    if a.cols!=v.rows:raise ValueError("The generator vectors must lie in the input space of A.")
    c=basis(v);av=a*v;ac=a*c;im=basis(ac)
    z=null_basis(ac);intersection_basis=c*z
    coeff=col(list(range(1,v.cols+1)) if coefficients is None else coefficients,v.cols)
    if coeff.rows!=v.cols:raise ValueError("Use one coefficient per supplied generator.")
    x=v*coeff;y=a*x
    return packet("image",{"A":a,"V":v,"V_basis":c,"AV":av,"restricted_map":ac,
        "image_basis":im,"restricted_kernel":z,"V_intersect_kernel":intersection_basis,
        "coefficients":coeff,"input":x,"output":y,"kernel_A":null_basis(a)},
        {"input_dimension":a.cols,"output_dimension":a.rows,"dim_V":c.cols,
         "dim_image":im.cols,"dim_V_intersect_kernel":z.cols,
         "supplied_generators":v.cols,"injective_on_V":z.cols==0})

def preimage_case(a,w):
    a,w=M(a),M(w)
    if a.rows!=w.rows:raise ValueError("The target subspace generators must lie in A's output space.")
    c=basis(w);ann=null_basis(c.T).T;constraints=ann*a;k=null_basis(constraints)
    image=basis(a);reachable,block_inter,z_inter=intersection(c,image)
    block=a.row_join(-w);z=null_basis(block);projected=z[:a.cols,:]
    projected_basis=basis(projected);wcoeff=solve_columns(w,a*k)
    return packet("preimage",{"A":a,"W":w,"W_basis":c,"annihilator":ann,
        "constraints":constraints,"preimage_basis":k,"kernel_A":null_basis(a),
        "image_A":image,"reachable_W":reachable,"intersection_block":block_inter,
        "intersection_coefficients":z_inter,"block_equations":block,
        "block_kernel":z,"projected_kernel":projected_basis,"mapped_basis":a*k,
        "W_coefficients":wcoeff},
        {"input_dimension":a.cols,"output_dimension":a.rows,"rank_A":a.rank(),
         "dim_W":c.cols,"dim_kernel_A":a.cols-a.rank(),"dim_preimage":k.cols,
         "dim_reachable_W":reachable.cols,"W_fully_reachable":contains(image,c),
         "all_inputs_qualify":k.cols==a.cols})

def equalizer_case(a,b):
    a,b=M(a),M(b)
    if a.shape!=b.shape:raise ValueError("A and B must have the same shape.")
    d=a-b;k=null_basis(d)
    return packet("equalizer",{"A":a,"B":b,"difference":d,"basis":k,"A_basis":a*k,"B_basis":b*k},
        {"dimension":k.cols,"ambient_dimension":a.cols,"rank_difference":d.rank(),
         "same_maps":a==b})

def sum_case(v,w):
    v,w=M(v),M(w)
    if v.rows!=w.rows:raise ValueError("V and W must have the same ambient dimension.")
    c,d=basis(v),basis(w);u=c.row_join(d);s=basis(u)
    inter,block,z=intersection(c,d)
    return packet("sum",{"V":v,"W":w,"V_basis":c,"W_basis":d,"combined":u,
        "sum_basis":s,"intersection_basis":inter,"intersection_block":block,
        "intersection_coefficients":z,"decomposition_kernel":null_basis(u)},
        {"ambient_dimension":v.rows,"dim_V":c.cols,"dim_W":d.cols,"dim_sum":s.cols,
         "dim_intersection":inter.cols,"direct_sum":inter.cols==0,
         "V_inside_W":contains(d,c),"W_inside_V":contains(c,d)})

def decomposition_case(v,w,target):
    p=sum_case(v,w);m=p["matrices"];c,d=m["V_basis"],m["W_basis"]
    t=col(target,c.rows);u=c.row_join(d);coeff=solve_one(u,t)
    mats=dict(m);mats.update(target=t)
    info=dict(p["info"]);info.update(target_in_sum=coeff is not None)
    if coeff is not None:
        vc=coeff[:c.cols,:];wc=coeff[c.cols:,:]
        mats.update(coefficients=coeff,V_coefficients=vc,W_coefficients=wc,
            v_part=c*vc,w_part=d*wc,reconstructed=u*coeff)
        info["unique_vector_decomposition"]=info["dim_intersection"]==0
    return packet("decomposition",mats,info)

def union_case(v,w):
    p=sum_case(v,w);m=p["matrices"];c,d=m["V_basis"],m["W_basis"]
    info=dict(p["info"]);is_space=info["V_inside_W"] or info["W_inside_V"]
    info["union_is_subspace"]=is_space
    if not is_space:
        v0=next(c[:,j] for j in range(c.cols) if not contains(d,c[:,j]))
        w0=next(d[:,j] for j in range(d.cols) if not contains(c,d[:,j]))
        total=v0+w0
        m.update(v_witness=v0,w_witness=w0,sum_witness=total)
        info.update(sum_in_V=contains(c,total),sum_in_W=contains(d,total))
    return packet("union",m,info)

def affine_case(a,b):
    a=M(a);b=col(b,a.rows);x=solve_one(a,b);n=null_basis(a)
    mats={"A":a,"b":b,"kernel":n,"augmented":a.row_join(b),"augmented_rref":a.row_join(b).rref()[0]}
    info={"rank_A":a.rank(),"rank_augmented":a.row_join(b).rank(),"consistent":x is not None,
        "is_subspace":b==sp.zeros(a.rows,1),"nullity":n.cols,"contains_zero":b==sp.zeros(a.rows,1)}
    if x is not None:
        mats.update(particular=x,zero_input=sp.zeros(a.cols,1),
                    doubled=x*2,doubled_output=a*(x*2))
    return packet("affine",mats,info)

def closure_case(a,v,c1,c2,alpha,beta):
    a,v=M(a),M(v)
    if a.cols!=v.rows:raise ValueError("A must act on the generator vectors.")
    c1,c2=col(c1,v.cols),col(c2,v.cols)
    alpha,beta=sp.Rational(str(alpha)),sp.Rational(str(beta))
    u1,u2=v*c1,v*c2;combined=alpha*u1+beta*u2
    y1,y2=a*u1,a*u2;out=alpha*y1+beta*y2
    return packet("closure",{"A":a,"V":v,"c1":c1,"c2":c2,"u1":u1,"u2":u2,
        "combined_input":combined,"image1":y1,"image2":y2,
        "combined_output":out,"mapped_combination":a*combined},
        {"alpha":str(alpha),"beta":str(beta),"dim_V":v.rank(),"dim_image":(a*v).rank()})

def inverse_relations_case(a,v,w):
    a,v,w=M(a),M(v),M(w)
    if a.cols!=v.rows or a.rows!=w.rows:raise ValueError("V is an input subspace and W an output subspace.")
    image_v=basis(a*v);pre_image=image_v
    pre_of_image=preimage_case(a,pre_image)["matrices"]["preimage_basis"]
    v_plus_kernel=basis(basis(v).row_join(null_basis(a)))
    pre_w=preimage_case(a,w)["matrices"]["preimage_basis"]
    image_of_pre=basis(a*pre_w);reachable,_,_=intersection(w,basis(a))
    return packet("inverse_relations",{"A":a,"V":v,"W":w,"image_V":image_v,
        "preimage_of_image":pre_of_image,"V_plus_kernel":v_plus_kernel,
        "preimage_W":pre_w,"image_of_preimage":image_of_pre,"W_intersect_image":reachable},
        {"dim_V":v.rank(),"dim_preimage_of_image":pre_of_image.cols,
         "dim_W":w.rank(),"dim_image_of_preimage":image_of_pre.cols,
         "input_round_trip_equal":contains(basis(v),pre_of_image),
         "output_round_trip_equal":contains(image_of_pre,basis(w))})

def chain_case(a,b,v):
    a,b,v=M(a),M(b),M(v)
    if b.cols!=v.rows or a.cols!=b.rows:raise ValueError("The maps must compose as A(Bx).")
    first=b*v;second=a*first;direct=(a*b)*v
    return packet("chain",{"A":a,"B":b,"V":v,"B_V":first,"A_B_V":second,
        "AB":a*b,"AB_V":direct,"first_basis":basis(first),"second_basis":basis(second)},
        {"dim_V":v.rank(),"dim_first":first.rank(),"dim_final":second.rank(),
         "rank_A":a.rank(),"rank_B":b.rank(),"rank_AB":(a*b).rank()})

def verify(p):
    m,i=p["matrices"],p["info"];k=p["kind"]
    if k=="image":
        assert m["AV"]==m["A"]*m["V"]
        assert i["dim_V"]==i["dim_image"]+i["dim_V_intersect_kernel"]
        assert m["A"]*m["V_intersect_kernel"]==sp.zeros(m["A"].rows,m["V_intersect_kernel"].cols)
        assert m["output"]==m["A"]*m["input"]==m["AV"]*m["coefficients"]
    elif k=="preimage":
        assert m["constraints"]*m["preimage_basis"]==sp.zeros(m["constraints"].rows,m["preimage_basis"].cols)
        assert m["mapped_basis"]==m["W"]*m["W_coefficients"]
        assert contains(m["preimage_basis"],m["kernel_A"])
        assert contains(m["preimage_basis"],m["projected_kernel"]) and contains(m["projected_kernel"],m["preimage_basis"])
        assert i["dim_preimage"]==i["dim_kernel_A"]+i["dim_reachable_W"]
    elif k=="equalizer":assert m["A_basis"]==m["B_basis"] and i["dimension"]+i["rank_difference"]==i["ambient_dimension"]
    elif k in ("sum","decomposition","union"):
        assert i["dim_sum"]==i["dim_V"]+i["dim_W"]-i["dim_intersection"]
        assert contains(m["V_basis"],m["intersection_basis"]) and contains(m["W_basis"],m["intersection_basis"])
        if k=="decomposition" and i["target_in_sum"]:
            assert m["v_part"]+m["w_part"]==m["target"]
        if k=="union" and not i["union_is_subspace"]:
            assert not i["sum_in_V"] and not i["sum_in_W"]
    elif k=="affine":
        if i["consistent"]:assert m["A"]*m["particular"]==m["b"]
        assert m["A"]*m["kernel"]==sp.zeros(m["A"].rows,m["kernel"].cols)
    elif k=="closure":assert m["combined_output"]==m["mapped_combination"]
    elif k=="inverse_relations":
        assert contains(m["preimage_of_image"],m["V_plus_kernel"]) and contains(m["V_plus_kernel"],m["preimage_of_image"])
        assert contains(m["image_of_preimage"],m["W_intersect_image"]) and contains(m["W_intersect_image"],m["image_of_preimage"])
    elif k=="chain":
        assert m["A_B_V"]==m["AB_V"] and i["dim_final"]<=i["dim_first"]<=i["dim_V"]
    return True

def _clean(x):
    if isinstance(x,dict):return {str(k):_clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [_clean(v) for v in x]
    if isinstance(x,(sp.Integer,np.integer)):return int(x)
    if isinstance(x,(sp.logic.boolalg.BooleanTrue,sp.logic.boolalg.BooleanFalse)):return bool(x)
    if isinstance(x,sp.Basic):return str(x)
    return x

def save_cases(cases,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    records={};arrays={};values=0
    for name,p in cases.items():
        matrices={}
        for key,a in p["matrices"].items():
            arrkey=f"{name}__{key}"
            arrays[arrkey]=np.array(a.tolist(),dtype=float).reshape(a.rows,a.cols)
            matrices[key]={"shape":[a.rows,a.cols],"values":[[str(a[r,c]) for c in range(a.cols)] for r in range(a.rows)],"array":arrkey}
            values+=a.rows*a.cols
        records[name]={"kind":p["kind"],"info":_clean(p["info"]),"matrices":matrices}
    counts={"cases":len(cases),"arrays":len(arrays),"exact_values":values}
    np.savez_compressed(out/"arrays.npz",**arrays)
    (out/"results.json").write_text(json.dumps({"lesson":LESSON,"counts":counts,"cases":records},ensure_ascii=False,indent=2),encoding="utf-8")
    return counts

def main_cases(seed=174):
    a=M([[1,0,1],[0,1,1]])
    v=M([[1,0],[0,1],[1,1]])
    cases={
       "image_plane":image_case(a,v,[2,-1]),
       "image_collapse":image_case([[1,0],[0,0]],sp.eye(2),[2,3]),
       "image_zero":image_case(sp.zeros(2,3),sp.eye(3),[1,-2,3]),
       "image_redundant":image_case(a,[[1,0,1],[0,1,1],[1,1,2]],[1,2,-1]),
       "image_zero_subspace":image_case(a,sp.zeros(3,0),[]),
       "preimage_line":preimage_case(a,[[1],[0]]),
       "preimage_whole":preimage_case(a,sp.eye(2)),
       "preimage_zero":preimage_case(a,sp.zeros(2,0)),
       "preimage_unreachable":preimage_case([[1,0],[0,0]],[[0],[1]]),
       "preimage_zero_map":preimage_case(sp.zeros(2,3),[[1],[2]]),
       "preimage_redundant_W":preimage_case(a,[[1,2],[1,2]]),
       "equalizer_line":equalizer_case([[1,2],[0,1]],[[2,1],[1,0]]),
       "equalizer_identical":equalizer_case(a,a),
       "equalizer_zero":equalizer_case(sp.eye(3),sp.zeros(3,3)),
       "sum_plane":sum_case([[1],[0]],[[0],[1]]),
       "sum_overlapping":sum_case([[1,0],[0,1],[0,0]],[[0,0],[1,0],[0,1]]),
       "sum_same_line":sum_case([[1],[2]],[[2],[4]]),
       "sum_zero":sum_case(sp.zeros(3,0),sp.zeros(3,0)),
       "decomposition_unique":decomposition_case([[1],[0]],[[1],[1]],[3,2]),
       "decomposition_nonunique":decomposition_case([[1,0],[0,1],[0,0]],[[0,0],[1,0],[0,1]],[2,3,4]),
       "decomposition_outside":decomposition_case([[1],[0],[0]],[[0],[1],[0]],[0,0,1]),
       "union_axes":union_case([[1],[0]],[[0],[1]]),
       "union_nested":union_case([[1],[0]],sp.eye(2)),
       "homogeneous":affine_case([[1,1]],[0]),
       "affine_offset":affine_case([[1,1]],[1]),
       "empty_solution":affine_case([[0,0]],[1]),
       "closure_example":closure_case(a,v,[1,2],[-1,1],2,-3),
       "round_trip":inverse_relations_case([[1,0],[0,0]],[[1],[1]],sp.eye(2)),
       "chain":chain_case([[1,0],[0,0]],[[1,0,1],[0,1,1]],sp.eye(3))
    }
    rng=np.random.default_rng(seed)
    for j in range(3):
        x=rng.integers(-2,3,size=(2,3)).tolist()
        w=rng.integers(-2,3,size=(2,1)).tolist()
        cases[f"fresh_preimage_{j+1}"]=preimage_case(x,w)
    return cases

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="output/"+LESSON+"/main")
    parser.add_argument("--seed",type=int,default=174)
    args=parser.parse_args();cases=main_cases(args.seed)
    for p in cases.values():verify(p)
    counts=save_cases(cases,args.out)
    print(json.dumps({"status":"passed","seed":args.seed,"out":args.out,**counts},ensure_ascii=False))

if __name__=="__main__":main()
