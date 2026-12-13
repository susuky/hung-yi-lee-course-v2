"""Actual numerical examples for the 2016 lecture on linear combinations and span."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import argparse,json,platform
import numpy as np

def fraction_vector(xs): return [str(F(x)) for x in xs]
def dump(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def compute(seed=2016,out="experiments/output/span-linear-combinations-2016"):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    arrays={}
    result={"seed":seed,"runtime":{"python":platform.python_version(),"numpy":np.__version__},
            "method":"direct arithmetic, exact rational identities, and NumPy least-squares; no trained model"}
    # The two solutions in slide 3 and their entire affine line.
    A0=np.array([[2,-3,1],[1,0,1]],dtype=np.int64);b0=np.array([-10,3])
    p0=np.array([2,5,1]);d0=np.array([3,1,-3])
    ts=np.linspace(-4,4,81);xs=p0[None,:]+ts[:,None]*d0
    arrays.update(solution_A=A0,solution_b=b0,solution_particular=p0,
                  solution_direction=d0,solution_parameters=ts,solution_points=xs,
                  solution_outputs=xs@A0.T)
    result["first_solution_set"]={"A":A0.tolist(),"b":b0.tolist(),
        "particular":p0.tolist(),"direction":d0.tolist(),
        "second_solution_parameter":-2,"second_solution":(p0-2*d0).tolist(),
        "A_direction":(A0@d0).tolist(),"maximum_residual":float(np.abs(xs@A0.T-b0).max())}
    # Slide 4's unique / infinite / empty solution sets.
    row_cases=[
      ("unique",[[3,1],[1,-3]],[10,0],[3,1],None),
      ("infinite",[[3,1],[6,2]],[10,20],[3,1],[-1,3]),
      ("empty",[[3,1],[6,2]],[10,0],None,None)]
    result["row_cases"]=[]
    for name,a,b,x,n in row_cases:
        a=np.array(a);b=np.array(b)
        rec={"name":name,"A":a.tolist(),"b":b.tolist(),"particular":x,"direction":n}
        if x is not None:rec["Ax"]=(a@np.array(x)).tolist()
        if n is not None:rec["A_direction"]=(a@np.array(n)).tolist()
        if name=="empty":rec.update(left_certificate=[2,-1],certificate_A=[0,0],certificate_b=20)
        result["row_cases"].append(rec)
    # Main lecture examples, with exact formulas for an arbitrary target (p,q).
    cases=[
      ("no-solution",np.array([[3,6],[2,4]]),np.array([3,4])),
      ("unique-solution",np.array([[2,3],[3,1]]),np.array([4,-1])),
      ("many-solutions",np.array([[2,6],[1,3]]),np.array([-4,-2]))]
    targets=np.array(list(product(range(-5,6),repeat=2)),dtype=np.int64)
    arrays["targets"]=targets
    result["examples"]=[]
    for i,(name,a,b) in enumerate(cases,1):
        x,res,rank,s=np.linalg.lstsq(a.astype(float),b.astype(float),rcond=None)
        fitted=a@x;r=b-fitted
        if i==1:
            certificate=np.array([2,-3]);possible=(2*targets[:,0]-3*targets[:,1])==0
            exact_x=[F(17,65),F(34,65)]
            exact_fit=[F(51,13),F(34,13)];exact_r=[F(-12,13),F(18,13)]
            status=np.where(possible,2,0)
        elif i==2:
            certificate=None;possible=np.ones(len(targets),dtype=bool)
            exact_x=[F(-1),F(2)];exact_fit=[F(4),F(-1)];exact_r=[F(0),F(0)]
            status=np.ones(len(targets),dtype=np.int64)
        else:
            certificate=np.array([1,-2]);possible=(targets[:,0]-2*targets[:,1])==0
            exact_x=[F(-1,5),F(-3,5)]
            exact_fit=[F(-4),F(-2)];exact_r=[F(0),F(0)]
            status=np.where(possible,2,0)
        # Solve every target by the public least-squares API, preserving its outputs.
        all_x,api_res,all_rank,all_s=np.linalg.lstsq(a.astype(float),targets.T.astype(float),rcond=None)
        all_fit=(a@all_x).T;all_r=targets-all_fit
        arrays.update({f"case{i}_A":a,f"case{i}_b":b,f"case{i}_x":x,
            f"case{i}_fitted":fitted,f"case{i}_residual":r,f"case{i}_api_residuals":res,
            f"case{i}_status":status,f"case{i}_grid_x":all_x.T,
            f"case{i}_grid_fitted":all_fit,f"case{i}_grid_residual":all_r})
        rec={"name":name,"A":a.tolist(),"b":b.tolist(),"numpy_x":x.tolist(),
             "exact_minimum_norm_x":fraction_vector(exact_x),
             "exact_fitted":fraction_vector(exact_fit),"exact_residual":fraction_vector(exact_r),
             "numpy_residual_norm":float(np.linalg.norm(r)),"numpy_residual_squared":float(r@r),
             "api_residual_array":res.tolist(),"rank":int(rank),"singular_values":s.tolist(),
             "grid":{"total":len(targets),"no_solution":int((status==0).sum()),
                     "unique":int((status==1).sum()),"infinitely_many":int((status==2).sum())}}
        if certificate is not None:
            rec["left_certificate"]={"y":certificate.tolist(),"yA":(certificate@a).tolist(),
                                     "yb":int(certificate@b)}
        if i==2:rec["arbitrary_target_formula"]=["(3*q-p)/7","(3*p-2*q)/7"]
        if i==3:rec["all_solutions"]=["-2-3*t","t"]
        result["examples"].append(rec)
    # The lecture's S0 ... S4. Integer coefficient grids are finite samples.
    sets=[
      np.array([[0],[0]]),np.array([[1],[-1]]),np.array([[1,-2],[-1,2]]),
      np.array([[1,-2,2],[-1,2,1]]),np.array([[1,-2,2,-1],[-1,2,1,3]])]
    result["span_sets"]=[]
    for k,a in enumerate(sets):
        cs=np.array(list(product(range(-2,3),repeat=a.shape[1])),dtype=np.int64)
        pts=cs@a.T;unique=np.unique(pts,axis=0)
        if k==0:member=np.all(targets==0,axis=1)
        elif k<=2:member=targets.sum(axis=1)==0
        else:member=np.ones(len(targets),dtype=bool)
        arrays.update({f"S{k}_A":a,f"S{k}_coefficients":cs,f"S{k}_sample_points":pts,
                       f"S{k}_unique_samples":unique,f"S{k}_grid_membership":member})
        result["span_sets"].append({"name":f"S{k}","A":a.tolist(),"members":a.shape[1],
             "rank":int(np.linalg.matrix_rank(a.astype(float))),"sampled_coefficient_vectors":len(cs),
             "distinct_sampled_outputs":len(unique),"members_among_121_targets":int(member.sum())})
    result["redundant_relations"]={"S2":"u2=-2*u1","S4":"3*u4=-7*u1+2*u3",
      "target":[5,1],"S3_coefficients":[[1,0,2],[3,1,2]],
      "S4_coefficients":[[1,0,2,0],[8,0,0,3]]}
    arrays["S3_same_target_coefficients"]=np.array([[1,0,2],[3,1,2]])
    arrays["S4_same_target_coefficients"]=np.array([[1,0,2,0],[8,0,0,3]])
    # The instructor's actual R3 counterexample: (1,1,0),(1,-1,0),(3,6,0).
    A3=np.array([[1,1,3],[1,-1,6],[0,0,0]],dtype=float);b3=np.array([0.,0.,1.])
    crosses=np.stack([np.cross(A3[:,i],A3[:,j]) for i,j in [(0,1),(0,2),(1,2)]])
    grid3=np.array(list(product(np.linspace(-1,1,9),repeat=3)))
    arrays.update(coplanar_A=A3,coplanar_target=b3,coplanar_cross_products=crosses,
                  coplanar_coefficients=grid3,coplanar_outputs=grid3@A3.T)
    result["coplanar"]={"A":A3.tolist(),"target":b3.tolist(),
      "pairwise_cross_products":crosses.tolist(),"relation":"w=(9/2)u-(3/2)v",
      "left_certificate":[0,0,1],"certificate_A":[0,0,0],"certificate_b":1}
    eps=np.array([1.,.3,.1,.03,.01])
    tilted=[];tiltedx=[];tiltedr=[]
    for e in eps:
        a=A3.copy();a[2,2]=e;x=np.linalg.solve(a,b3)
        tilted.append(a);tiltedx.append(x);tiltedr.append(a@x-b3)
    arrays.update(tilt_eps=eps,tilt_matrices=np.array(tilted),tilt_x=np.array(tiltedx),
                  tilt_residual=np.array(tiltedr))
    result["tilt"]={"epsilon":eps.tolist(),"x":np.array(tiltedx).tolist(),
        "coefficient_norms":np.linalg.norm(tiltedx,axis=1).tolist(),
        "exact_x":["-9/(2*epsilon)","3/(2*epsilon)","1/epsilon"],
        "norm_formula":"sqrt(47/2)/abs(epsilon)"}
    # Finite coefficient budgets for two generating sets of the same line.
    budgets=np.linspace(-1,1,101);a=np.array([1.,-1.])
    arrays.update(budget_coefficients=budgets,budget_unit=budgets[:,None]*a,
                  budget_scaled=budgets[:,None]*(100*a))
    # Explicit RGB convention: C-order (row, column, then R/G/B), values 0..255.
    rgb=np.array([[[101,3,96],[3,100,9]],[[230,120,20],[40,80,160]]],dtype=np.uint8)
    arrays["rgb_2x2"]=rgb;arrays["rgb_flat"]=rgb.reshape(-1)
    result["rgb_convention"]={"shape":list(rgb.shape),"flat_R_G_B":rgb.reshape(-1).tolist(),
        "lecture_300x300_RGB_dimension":300*300*3}
    va=np.array([230,120,20],dtype=np.uint8);vb=np.array([80,50,90],dtype=np.uint8)
    raw=va.astype(float)+vb.astype(float);clipped=np.clip(raw,0,255);wrapped=va+vb
    result["one_pixel"]={"u":va.tolist(),"v":vb.tolist(),"float_sum":raw.tolist(),
                         "clipped":clipped.tolist(),"uint8_sum":wrapped.tolist()}
    # Deterministic 64x64 RGB data: gradient field, sparse snow dots and diagonal line.
    H=W=64;y,x=np.mgrid[:H,:W];u1=np.stack([30+140*x/(W-1),20+50*y/(H-1),70-30*x/(W-1)],axis=-1)
    u1=np.rint(u1).astype(np.uint8)
    rng=np.random.default_rng(seed);u2=np.zeros((H,W,3),dtype=np.uint8)
    ids=rng.choice(H*W,160,replace=False)
    u2.reshape(-1,3)[ids]=np.array([210,210,230],dtype=np.uint8)
    u3=np.zeros_like(u2);line=np.abs(x-(18+.45*y+5*np.sin(y/5)))<=1.0
    u3[line]=np.array([190,220,255],dtype=np.uint8)
    images=np.stack([u1,u2,u3],axis=-1);design=images.reshape(-1,3).astype(float)
    coeffs=np.array([[1,.5,0],[1,1,0],[1,.5,1],[.5,.5,0],[-1,1,0]],dtype=float)
    raws=np.einsum("hwcs,ks->khwc",images.astype(float),coeffs)
    clips=np.clip(raws,0,255)
    result["image_combinations"]=[]
    fits=[];fit_cs=[];residual_images=[]
    for k,(c,rr,cc) in enumerate(zip(coeffs,raws,clips)):
        fit_c,api_res,rank,sv=np.linalg.lstsq(design,cc.reshape(-1),rcond=None)
        fitted=(design@fit_c).reshape(H,W,3);resid=cc-fitted
        fits.append(fitted);fit_cs.append(fit_c);residual_images.append(resid)
        result["image_combinations"].append({"coefficients":c.tolist(),
          "raw_min":float(rr.min()),"raw_max":float(rr.max()),
          "negative_channels":int((rr<0).sum()),"above255_channels":int((rr>255).sum()),
          "changed_pixels":int(np.any(rr!=cc,axis=2).sum()),"total_pixels":H*W,
          "raw_matrix_multiply_max_difference":float(np.abs((design@c).reshape(H,W,3)-rr).max()),
          "fit_to_clipped_coefficients":fit_c.tolist(),
          "clipped_target_fit_RMSE":float(np.sqrt(np.mean(resid**2))),
          "clipped_target_fit_residual_norm":float(np.linalg.norm(resid))})
    arrays.update(image_sources=images,image_design=design,image_coefficients=coeffs,
       image_raw=raws,image_display=clips,image_clipped_fit=np.array(fits),
       image_clipped_fit_coefficients=np.array(fit_cs),image_clipped_residual=np.array(residual_images))
    result["image_shape"]={"height":H,"width":W,"channels":3,"vector_dimension":H*W*3,
       "design_shape":list(design.shape),"rank":int(np.linalg.matrix_rank(design)),
       "source_order":["gradient","sparse dots","diagonal line"],"seed":seed}
    # Three grayscale pixels give an exact certificate that clipping left the span.
    Ac=np.array([[200,0],[100,100],[0,200]],dtype=np.int64)
    c=np.array([2,1]);rawc=Ac@c;bc=np.clip(rawc,0,255);witness=np.array([1,-2,1])
    xc,_,_,_=np.linalg.lstsq(Ac.astype(float),bc.astype(float),rcond=None)
    arrays.update(clip_A=Ac,clip_coefficients=c,clip_raw=rawc,clip_display=bc,
                  clip_certificate=witness,clip_least_squares_x=xc,clip_fitted=Ac@xc)
    result["clip_certificate"]={"A":Ac.tolist(),"coefficients":c.tolist(),
        "raw":rawc.tolist(),"display":bc.tolist(),"y":witness.tolist(),
        "yA":(witness@Ac).tolist(),"y_raw":int(witness@rawc),"y_display":int(witness@bc),
        "fit_coefficients":xc.tolist(),"fitted":(Ac@xc).tolist(),
        "residual_norm":float(np.linalg.norm(bc-Ac@xc))}
    result["counts"]={"main_target_decisions":3*len(targets),"span_set_target_decisions":5*len(targets),
       "three_dimensional_coefficient_samples":len(grid3),"tilted_systems":len(eps),
       "image_combinations":len(coeffs),"training_updates":0}
    np.savez_compressed(out/"arrays.npz",**arrays);dump(out/"results.json",result)
    print(json.dumps({"output":out.as_posix(),"counts":result["counts"],
        "example_grid_counts":[r["grid"] for r in result["examples"]],
        "image_combinations":result["image_combinations"],"runtime":result["runtime"]},ensure_ascii=False),flush=True)
    return result,arrays

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=2016)
    p.add_argument("--out",default="experiments/output/span-linear-combinations-2016")
    a=p.parse_args();compute(a.seed,a.out)
