"""Matrix multiplication: exact worked examples and reproducible fresh exercises."""
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
import argparse,json,platform
import numpy as np

def rank_exact(a):
    rows=[[Fraction(int(v)) for v in row] for row in np.asarray(a)]
    m,n=len(rows),len(rows[0]);p=0
    for j in range(n):
        q=next((q for q in range(p,m) if rows[q][j]),None)
        if q is None: continue
        rows[p],rows[q]=rows[q],rows[p];d=rows[p][j]
        rows[p]=[v/d for v in rows[p]]
        for q in range(m):
            if q!=p:
                d=rows[q][j];rows[q]=[v-d*w for v,w in zip(rows[q],rows[p])]
        p+=1
        if p==m: break
    return p

def explicit_product(a,b):
    a=np.asarray(a);b=np.asarray(b)
    m,k=a.shape;k2,n=b.shape
    if k!=k2:raise ValueError(f"inner sizes differ: {k} and {k2}")
    terms=np.empty((m,n,k),dtype=np.int64)
    for i in range(m):
        for j in range(n):
            for r in range(k):terms[i,j,r]=int(a[i,r])*int(b[r,j])
    return terms.sum(axis=-1),terms,terms.cumsum(axis=-1)

def four_views(a,b):
    p,terms,partial=explicit_product(a,b)
    col=np.column_stack([sum((int(b[r,j])*a[:,r] for r in range(a.shape[1])),start=np.zeros(a.shape[0],dtype=np.int64)) for j in range(b.shape[1])])
    row=np.vstack([sum((int(a[i,r])*b[r,:] for r in range(b.shape[0])),start=np.zeros(b.shape[1],dtype=np.int64)) for i in range(a.shape[0])])
    outer=np.stack([a[:,r,None]*b[None,r,:] for r in range(a.shape[1])])
    return {"product":p,"terms":terms,"partial":partial,"columns":col,"rows":row,"outer_terms":outer,"outer_sum":outer.sum(0)}

def chain_plans(mats):
    @lru_cache(None)
    def sub(i,j):
        if i==j:return [(0,f"A{i+1}",mats[i],[])]
        out=[]
        for k in range(i,j):
            for lc,ls,lv,le in sub(i,k):
                for rc,rs,rv,re in sub(k+1,j):
                    count=lv.shape[0]*lv.shape[1]*rv.shape[1]
                    event={"left":ls,"right":rs,"left_shape":list(lv.shape),"right_shape":list(rv.shape),"output_shape":[lv.shape[0],rv.shape[1]],"multiplications":count}
                    out.append((lc+rc+count,f"({ls}{rs})",lv@rv,le+re+[event]))
        return out
    return sub(0,len(mats)-1)

def run(output,seed=33):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    z={};res={"seed":seed,"runtime":{"python":platform.python_version(),"numpy":np.__version__},"examples":{}}
    def put(k,v):z[k]=np.asarray(v);return z[k]
    a=put("source_A",[[1,2],[3,4],[5,6]])
    b=put("source_B",[[-1,1],[3,2]])
    for k,v in four_views(a,b).items():put("source_"+k,v)
    points=put("input_grid",np.array([(x,y) for x in range(-2,3) for y in range(-2,3)],dtype=np.int64).T)
    put("composition_intermediate",b@points)
    put("composition_stepwise",a@(b@points));put("composition_combined",(a@b)@points)
    put("standard_basis",np.eye(2,dtype=np.int64));put("basis_after_B",b@z["standard_basis"])
    put("basis_after_A",a@b)
    res["examples"]["source"]={"A_shape":list(a.shape),"B_shape":list(b.shape),"output_shape":[3,2],"scalar_multiplications":12,"scalar_additions":6,"outer_term_ranks":[rank_exact(q) for q in z["source_outer_terms"]],"product_rank":rank_exact(a@b)}
    ca=put("noncomm_A",[[1,2],[1,1]]);cb=put("noncomm_B",[[1,1],[1,-1]])
    put("noncomm_AB",ca@cb);put("noncomm_BA",cb@ca)
    rot180=put("rotation180",-np.eye(2,dtype=np.int64));reflect=put("reflection_x",np.diag([1,-1]));rot90=put("rotation90",[[0,-1],[1,0]])
    shape=put("shape_points",[[0,2,2,1,0,0],[0,0,1,2,1,0]])
    put("geometry_180_first",rot180@shape);put("geometry_180_then_reflect",reflect@rot180@shape)
    put("geometry_reflect_then_180",rot180@reflect@shape)
    put("geometry_90_then_reflect",reflect@rot90@shape);put("geometry_reflect_then_90",rot90@reflect@shape)
    ra=put("rectangular_A",[[1,2,0],[0,1,1]]);rb=put("rectangular_B",[[1,0],[0,1],[1,1]])
    put("rectangular_AB",ra@rb);put("rectangular_BA",rb@ra)
    put("left_identity",np.eye(3,dtype=np.int64)@a);put("right_identity",a@np.eye(2,dtype=np.int64))
    put("scalar_left",(3*a)@b);put("scalar_right",a@(3*b))
    d=put("distributive_D",[[2,0],[-1,3]])
    put("distribute_before",a@(b+d));put("distribute_after",a@b+a@d)
    put("transpose_product",(a@b).T);put("transpose_reversed",b.T@a.T)
    put("transpose_wrong_order",ca.T@cb.T);put("transpose_square_correct",(ca@cb).T)
    d1=put("diagonal_D1",np.diag([1,2,3]));d2=put("diagonal_D2",np.diag([3,-1,2]));put("diagonal_product",d1@d2)
    sym=put("symmetric_source",[[1,2,4],[2,3,-1],[4,-1,5]])
    put("nonsymmetric_source",[[1,2],[3,4]])
    put("gram_rows",a@a.T);put("gram_columns",a.T@a)
    sx=put("gram_input",[2,-1]);put("gram_transformed",a@sx)
    res["examples"]["gram"]={"row_gram_rank":rank_exact(a@a.T),"column_gram_rank":rank_exact(a.T@a),"quadratic_form":int(sx@(a.T@a)@sx),"squared_output_norm":int((a@sx)@(a@sx))}
    sa=put("symmetric_factors_A",[[1,0],[0,2]]);sb=put("symmetric_factors_B",[[1,1],[1,1]])
    put("symmetric_factors_product",sa@sb)
    ba=put("block_A",[[1,3,4,2],[0,5,-1,6],[1,0,3,-1]])
    bb=put("block_B",[[1,0,3],[1,2,0],[2,-1,2],[0,3,1]])
    put("block_product",ba@bb)
    rowcuts=[0,2,3];innercuts=[0,2,4];colcuts=[0,2,3]
    blocks=[]
    for i in range(2):
        for j in range(2):
            vv=[]
            for k in range(2):
                aa=ba[rowcuts[i]:rowcuts[i+1],innercuts[k]:innercuts[k+1]]
                bbb=bb[innercuts[k]:innercuts[k+1],colcuts[j]:colcuts[j+1]]
                put(f"block_A{i+1}{k+1}",aa);put(f"block_B{k+1}{j+1}",bbb)
                vv.append(aa@bbb);put(f"block_term_{i+1}{j+1}_{k+1}",vv[-1])
            total=sum(vv);put(f"block_C{i+1}{j+1}",total)
            blocks.append({"block":[i+1,j+1],"shape":list(total.shape),"terms":[v.tolist() for v in vv],"sum":total.tolist()})
    res["examples"]["blocks"]={"row_partition":[2,1],"inner_partition":[2,2],"column_partition":[2,1],"block_grid":[2,2],"scalar_output_shape":[3,3],"blocks":blocks}
    g=put("power_G",[[6,8],[-7,9]])
    kk=put("power_K",np.block([[np.eye(2,dtype=np.int64),np.zeros((2,2),dtype=np.int64)],[g,5*np.eye(2,dtype=np.int64)]]))
    powers=np.stack([np.linalg.matrix_power(kk,k) for k in range(9)])
    put("power_matrices",powers);put("power_coefficients",[(5**k-1)//4 for k in range(9)])
    put("power_formula",np.stack([np.block([[np.eye(2,dtype=np.int64),np.zeros((2,2),dtype=np.int64)],[((5**k-1)//4)*g,(5**k)*np.eye(2,dtype=np.int64)]]) for k in range(9)]))
    input4=put("power_input",[1,-1,0,0]);put("power_states",powers@input4)
    u=put("outer_u",[1,2,3]);v=put("outer_v",[2,-1])
    put("outer_nonzero",np.outer(u,v));put("outer_zero",np.outer(u,np.zeros(2,dtype=np.int64)))
    put("outer_cancellation",np.stack([np.outer(u,v),-np.outer(u,v)]))
    annihila=put("annihilation_A",[[1,1],[1,1]]);annihilb=put("annihilation_B",[[1,-1],[-1,1]])
    put("annihilation_product",annihila@annihilb)
    res["examples"]["outer_ranks"]={"nonzero":rank_exact(z["outer_nonzero"]),"zero":rank_exact(z["outer_zero"]),"cancel_sum":rank_exact(z["outer_cancellation"].sum(0)),"nonzero_factors_zero_product":[rank_exact(annihila),rank_exact(annihilb),rank_exact(annihila@annihilb)]}
    rng=np.random.default_rng(seed)
    aa=put("chain_A",rng.integers(-2,3,size=(1,1000),dtype=np.int64));cc=put("chain_C",rng.integers(-2,3,size=(1000,1),dtype=np.int64));pp=put("chain_P",rng.integers(-2,3,size=(1,1000),dtype=np.int64))
    put("chain_CP",cc@pp);put("chain_AC",aa@cc)
    put("chain_A_CP",aa@(cc@pp));put("chain_AC_P",(aa@cc)@pp)
    res["examples"]["source_chain"]={"dims":[1,1000,1,1000],"A_CP_multiplications":2000000,"AC_P_multiplications":2000,"A_CP_intermediate_scalars":1000000,"AC_P_intermediate_scalars":1,"int64_intermediate_bytes":[8000000,8],"dot":int((aa@cc).item())}
    dims=[12,80,4,50,3,20]
    mats=[put(f"plan_A{i+1}",rng.integers(-2,3,size=(dims[i],dims[i+1]),dtype=np.int64)) for i in range(5)]
    plans=chain_plans(mats);put("plan_outputs",np.stack([p[2] for p in plans]));put("plan_costs",[p[0] for p in plans])
    res["examples"]["chain_plans"]={"dims":dims,"plans":[{"index":i,"cost":p[0],"expression":p[1],"events":p[3]} for i,p in enumerate(plans)],"optimal_index":int(np.argmin([p[0] for p in plans]))}
    precision=[]
    for tag,dtype,pow2 in [("float32",np.float32,24),("float64",np.float64,53)]:
        mm=2**pow2
        ai=put(f"precision_{tag}_A_exact",[[mm,1]]);bi=put(f"precision_{tag}_B_exact",[[1,-1],[1,0]]);ci=put(f"precision_{tag}_C_exact",[[1],[1]])
        put(f"precision_{tag}_AB_exact",ai@bi);put(f"precision_{tag}_BC_exact",bi@ci)
        put(f"precision_{tag}_left_exact",(ai@bi)@ci);put(f"precision_{tag}_right_exact",ai@(bi@ci))
        af=ai.astype(dtype);bf=bi.astype(dtype);cf=ci.astype(dtype)
        put(f"precision_{tag}_AB",af@bf);put(f"precision_{tag}_BC",bf@cf)
        put(f"precision_{tag}_left",(af@bf)@cf);put(f"precision_{tag}_right",af@(bf@cf))
        first=np.asarray(dtype(mm)+dtype(1),dtype=dtype).item()
        precision.append({"dtype":tag,"M":mm,"M_plus_1_exact":mm+1,"M_plus_1_float":first,"left_float":float(z[f"precision_{tag}_left"].item()),"right_float":float(z[f"precision_{tag}_right"].item()),"exact":1})
    res["examples"]["precision"]=precision
    na=put("numpy_A",[[1,2],[3,4]]);nb=put("numpy_B",[[5,6],[7,8]])
    put("numpy_matmul",na@nb);put("numpy_elementwise",na*nb)
    bv=put("numpy_vector",[2,-1]);put("numpy_1d_result",a@bv);put("numpy_column_result",a@bv[:,None])
    batch=put("numpy_input_batch",[[2,0,-1],[-1,1,2]]);put("numpy_batch_result",a@batch)
    fresh=[]
    for i in range(12):
        m,k,n,q=map(int,rng.integers(2,7,size=4))
        fa=put(f"fresh_{i:02d}_A",rng.integers(-3,4,size=(m,k),dtype=np.int64));fb=put(f"fresh_{i:02d}_B",rng.integers(-3,4,size=(k,n),dtype=np.int64));fc=put(f"fresh_{i:02d}_C",rng.integers(-3,4,size=(n,q),dtype=np.int64))
        for key,val in four_views(fa,fb).items():put(f"fresh_{i:02d}_{key}",val)
        put(f"fresh_{i:02d}_left",(fa@fb)@fc);put(f"fresh_{i:02d}_right",fa@(fb@fc))
        put(f"fresh_{i:02d}_transpose",(fa@fb).T);put(f"fresh_{i:02d}_transpose_reversed",fb.T@fa.T)
        fresh.append({"index":i,"dims":[m,k,n,q],"rank_A":rank_exact(fa),"rank_B":rank_exact(fb),"rank_AB":rank_exact(fa@fb),"left_multiplications":m*k*n+m*n*q,"right_multiplications":k*n*q+m*k*q})
    res["fresh"]=fresh
    res["arrays"]={"count":len(z),"values":sum(a.size for a in z.values()),"file":"arrays.npz"}
    np.savez_compressed(out/"arrays.npz",**z)
    (out/"results.json").write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":out.as_posix(),"seed":seed,"arrays":res["arrays"],"plan_min":int(z["plan_costs"].min()),"plan_max":int(z["plan_costs"].max()),"precision":precision},ensure_ascii=False),flush=True)
    return res,z

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="experiments/output/matrix-multiplication-2016/main");p.add_argument("--seed",type=int,default=33);a=p.parse_args();run(a.out,a.seed)
