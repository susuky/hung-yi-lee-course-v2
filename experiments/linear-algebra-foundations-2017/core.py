"""Numerical companions for the 2017 Fall linear algebra readings."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np

DEFAULT_CONFIG = {
    "seed": 20170918,
    "pca_shift": [10.0, 0.0],
    "rank_rcond": 1e-12,
    "ridge_alpha": 1e-4,
    "fd_eps": 1e-6,
    "gd_lr": 0.15,
    "gd_steps": 20,
}

def serializable(value):
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {"real": value.real.tolist(), "imag": value.imag.tolist()}
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k:serializable(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [serializable(v) for v in value]
    return value

def finite_gradient(fun, x, eps=1e-6):
    x=np.asarray(x,dtype=float)
    grad=np.empty_like(x)
    for idx in np.ndindex(x.shape):
        plus=x.copy();minus=x.copy()
        plus[idx]+=eps;minus[idx]-=eps
        grad[idx]=(fun(plus)-fun(minus))/(2*eps)
    return grad

def cofactor_matrix(A):
    A=np.asarray(A,dtype=float)
    if A.shape == (1,1):
        return np.ones((1,1))
    n=A.shape[0]
    return np.array([[(-1)**(i+j)*np.linalg.det(np.delete(np.delete(A,i,axis=0),j,axis=1))
                      for j in range(n)] for i in range(n)])

def svd_pseudoinverse(A,rcond=1e-12):
    U,s,Vt=np.linalg.svd(A,full_matrices=False)
    threshold=rcond*s[0] if len(s) else 0.
    inv=np.divide(1.,s,out=np.zeros_like(s),where=s>threshold)
    return (Vt.T*inv)@U.T

def pca_fit(X,k=1,center=True):
    X=np.asarray(X,dtype=float)
    mean=X.mean(axis=0) if center else np.zeros(X.shape[1])
    Z=X-mean
    U,s,Vt=np.linalg.svd(Z,full_matrices=False)
    D=Vt[:k].T
    codes=Z@D
    reconstructed=codes@D.T+mean
    return {"mean":mean,"centered":Z,"singular_values":s,"directions":D,"codes":codes,
            "reconstruction":reconstructed,"squared_error":float(np.sum((X-reconstructed)**2)),
            "explained_energy_ratio":float(np.sum(s[:k]**2)/np.sum(s**2)) if np.sum(s**2)>0 else 0.,
            "projector":D@D.T}

def compute_examples(config=None):
    cfg={**DEFAULT_CONFIG,**(config or {})}
    cfg["pca_shift"]=list(cfg["pca_shift"])
    if cfg["rank_rcond"]<0 or cfg["ridge_alpha"]<=0 or cfg["fd_eps"]<=0:
        raise ValueError("rank_rcond must be nonnegative; ridge_alpha and fd_eps must be positive")
    if cfg["gd_steps"]<1 or not 0<cfg["gd_lr"]<1/3:
        raise ValueError("For this quadratic, choose gd_steps>=1 and 0<gd_lr<1/3")
    R={"configuration":cfg}
    X=np.array([[1.,2.,0.],[0.,1.,3.]])
    W=np.array([[1.,-1.],[2.,0.],[0.,1.]])
    bias=np.array([.5,-.5])
    A=np.array([[1.,2.,0.],[-1.,3.,1.]])
    B=np.array([[2.,0.],[1.,-1.],[4.,2.]])
    C=A@B
    outer_terms=np.array([np.outer(A[:,j],B[j,:]) for j in range(A.shape[1])])
    S=np.array([[1.,2.],[0.,1.]])
    T=np.diag([2.,1.])
    swap=np.array([[0.,1.],[1.,0.]])
    R["products"]={
        "X":X,"W":W,"bias":bias,"XW":X@W,"broadcast":X@W+bias,
        "A":A,"B":B,"AB":C,"outer_terms":outer_terms,
        "row_view":np.array([A[i]@B for i in range(2)]),
        "column_view":np.column_stack([A@B[:,j] for j in range(2)]),
        "dot_x":np.array([1.,-2.,3.]),"dot_y":np.array([4.,0.,1.]),"dot":7.,
        "outer_u_v":np.outer([1.,2.],[3.,4.,5.]),
        "S":S,"T":T,"ST":S@T,"TS":T@S,"hadamard":S*T,
        "trace_AB":float(np.trace(A@B)),"trace_BA":float(np.trace(B@A)),
        "cyclic_trace":[float(np.trace(S@T@swap)),float(np.trace(T@swap@S)),float(np.trace(swap@S@T))],
        "swapped_trace":float(np.trace(S@swap@T)),
        "associative_scalar_multiplications":{"left":100*2*100+100*100*2,"right":2*100*2+100*2*2},
    }
    exact_A=np.array([[4.,-5.],[-2.,3.]])
    exact_b=np.array([-13.,9.])
    dependency=np.array([[1.,4.,2.],[2.,1.,-3.],[3.,5.,-1.]])
    tall=np.array([[1.,0.],[0.,1.],[1.,1.]])
    wide=tall.T
    bad=np.array([1.,2.,4.])
    least=np.linalg.lstsq(tall,bad,rcond=cfg["rank_rcond"])[0]
    under=np.linalg.pinv(wide,rcond=cfg["rank_rcond"])@np.array([1.,2.])
    rankdef=np.array([[1.,2.],[2.,4.]])
    rankdef_b=np.array([1.,0.])
    rdsol=np.linalg.pinv(rankdef,rcond=cfg["rank_rcond"])@rankdef_b
    null=np.array([-1.,-1.,1.])
    P=tall@np.linalg.pinv(tall,rcond=cfg["rank_rcond"])
    inconsistent_wide=np.array([[1.,0.,0.],[0.,0.,0.]])
    inconsistent_wide_b=np.array([0.,1.])
    inconsistent_wide_solution=np.linalg.pinv(inconsistent_wide,rcond=cfg["rank_rcond"])@inconsistent_wide_b
    dependence_counterexample=np.array([[1.,2.,0.],[0.,0.,1.]])
    R["systems"]={
        "original_A":exact_A,"original_b":exact_b,"original_solution":np.linalg.solve(exact_A,exact_b),
        "original_inverse":np.linalg.inv(exact_A),"original_determinant":float(np.linalg.det(exact_A)),
        "dependency_matrix":dependency,"dependency_coefficients":np.array([2.,-1.,1.]),
        "dependency_product":dependency@np.array([2.,-1.,1.]),"dependency_rank":int(np.linalg.matrix_rank(dependency)),
        "tall_A":tall,"consistent_b":np.array([1.,2.,3.]),"consistent_solution":np.array([1.,2.]),
        "inconsistent_b":bad,"least_squares":least,"projection":tall@least,"residual_b_minus_Ax":bad-tall@least,
        "normal_equation_residual":tall.T@(bad-tall@least),"squared_residual":float(np.sum((bad-tall@least)**2)),
        "projector":P,"projector_squared":P@P,"projector_rank":int(np.linalg.matrix_rank(P)),
        "wide_A":wide,"wide_b":np.array([1.,2.]),"minimum_norm_solution":under,"wide_null_vector":null,
        "wide_null_product":wide@null,
        "wide_solution_family":[{"t":t,"x":np.array([1-t,2-t,t]),"squared_norm":(1-t)**2+(2-t)**2+t*t} for t in [-1,0,1,2]],
        "rankdef_A":rankdef,"rankdef_b":rankdef_b,"rankdef_solution":rdsol,
        "inconsistent_wide_A":inconsistent_wide,
        "inconsistent_wide_b":inconsistent_wide_b,
        "inconsistent_wide_min_norm":inconsistent_wide_solution,
        "inconsistent_wide_residual_b_minus_Ax":inconsistent_wide_b-inconsistent_wide@inconsistent_wide_solution,
        "last_column_outside_but_dependent":dependence_counterexample,
        "last_column_outside_but_dependent_rank":int(np.linalg.matrix_rank(dependence_counterexample)),
        "last_column_outside_dependency":dependence_counterexample@np.array([2.,-1.,0.]),
        "rankdef_prediction":rankdef@rdsol,"rankdef_squared_residual":float(np.sum((rankdef@rdsol-rankdef_b)**2)),
        "rowspace_component":np.linalg.pinv(wide)@wide@np.array([2.,-1.,3.]),
        "nullspace_component":(np.eye(3)-np.linalg.pinv(wide)@wide)@np.array([2.,-1.,3.]),
    }
    v=np.array([3.,-4.,0.]);M=np.array([[1.,-2.],[3.,0.]])
    a=np.array([1.,2.]);y=np.array([3.,1.])
    projection=a*(a@y)/(a@a)
    Q=np.array([[.6,-.8],[.8,.6]])
    U=np.array([[1.,0.],[0.,1.],[0.,0.]])
    nonsym=np.array([[1.,4.],[-2.,3.]])
    sym=(nonsym+nonsym.T)/2;skew=(nonsym-nonsym.T)/2
    qx=np.array([2.,-1.])
    R["geometry"]={
        "vector":v,"l1":float(np.linalg.norm(v,1)),"l2":float(np.linalg.norm(v)),
        "linf":float(np.linalg.norm(v,np.inf)),"nonzero_count":int(np.count_nonzero(v)),
        "squared_l2":float(v@v),"frobenius_matrix":M,"frobenius":float(np.linalg.norm(M,"fro")),
        "spectral_norm":float(np.linalg.norm(M,2)),"trace_MtM":float(np.trace(M.T@M)),
        "projection_direction":a,"projection_target":y,"projection_coefficient":float(a@y/(a@a)),
        "projection":projection,"orthogonal_residual":y-projection,"orthogonal_dot":float(a@(y-projection)),
        "projection_length":float(a@y/np.linalg.norm(a)),"cosine":float(a@y/(np.linalg.norm(a)*np.linalg.norm(y))),
        "Q":Q,"rotated":Q@np.array([3.,4.]),"Q_inverse":np.linalg.inv(Q),
        "tall_orthonormal":U,"UtU":U.T@U,"UUt":U@U.T,
        "rectangular_diagonal":np.array([[2.,0.],[0.,-1.],[0.,0.]]),
        "rectangular_scaled":np.array([6.,-4.,0.]),
        "nonsymmetric":nonsym,"symmetric_part":sym,"skew_part":skew,"quadratic_x":qx,
        "quadratic_values":[float(qx@nonsym@qx),float(qx@sym@qx),float(qx@skew@qx)],
    }
    area_A=np.array([[1.,3.],[3.,2.]])
    A3=np.array([[1.,2.,3.],[0.,4.,5.],[1.,0.,6.]])
    cofactor=cofactor_matrix(A3)
    def incomplete_axioms_f(a):
        det=np.linalg.det(a);normprod=np.linalg.norm(a[0])*np.linalg.norm(a[1])
        return float(det*(1+(a[0]@a[1]/normprod)**2)) if normprod else 0.
    F=np.array([[1.,1.],[0.,1.]])
    R["determinants"]={
        "area_matrix":area_A,"signed_determinant":float(np.linalg.det(area_A)),"area":float(abs(np.linalg.det(area_A))),
        "row_swap_determinant":float(np.linalg.det(area_A[[1,0]])),
        "scale_one_row_by_minus2":float(np.linalg.det(np.diag([-2.,1.])@area_A)),
        "scale_all_by_minus2":float(np.linalg.det(-2*area_A)),
        "add_three_times_row2_to_row1":float(np.linalg.det(np.array([[1.,3.],[0.,1.]])@area_A)),
        "A3":A3,"cofactor":cofactor,"adjugate":cofactor.T,"det3":float(np.linalg.det(A3)),
        "cofactor_first_row_sum":float(A3[0]@cofactor[0]),"inverse3":np.linalg.inv(A3),
        "three_properties_need_additivity":{"matrix":F,"det":float(np.linalg.det(F)),
            "alternative_f":incomplete_axioms_f(F),
            "split_row_f_sum":incomplete_axioms_f(np.eye(2))+incomplete_axioms_f(np.array([[0.,1.],[0.,1.]]))},
    }
    H=np.array([[2.,1.],[1.,2.]])
    eig,evec=np.linalg.eigh(H);order=np.argsort(eig)[::-1];eig=eig[order];evec=evec[:,order]
    N=np.array([[0.,1.],[0.,0.]])
    rotation=np.array([[0.,-1.],[1.,0.]])
    positive_spectrum=np.array([[1.,3.],[0.,1.]])
    positive_spectrum_x=np.array([1.,-1.])
    repeated_vectors=np.array([[1.,1/np.sqrt(2)],[0.,1/np.sqrt(2)]])
    forms={"PD":H,"PSD":np.diag([2.,0.]),"ND":-H,"NSD":np.diag([-2.,0.]),"indefinite":np.diag([2.,-1.])}
    R["eigen"]={
        "H":H,"values":eig,"vectors":evec,"reconstructed":evec@np.diag(eig)@evec.T,
        "sign_flipped_reconstruction":(evec*np.array([-1.,1.]))@np.diag(eig)@(evec*np.array([-1.,1.])).T,
        "trace":float(np.trace(H)),"determinant":float(np.linalg.det(H)),
        "positive_spectrum_nonsymmetric":positive_spectrum,
        "positive_spectrum_test_x":positive_spectrum_x,
        "positive_spectrum_quadratic":float(positive_spectrum_x@positive_spectrum@positive_spectrum_x),
        "positive_spectrum_eigenvalues":np.linalg.eigvals(positive_spectrum),
        "nilpotent":N,"nilpotent_rank":int(np.linalg.matrix_rank(N)),"nilpotent_eigenvalues":np.linalg.eigvals(N),
        "nilpotent_singular_values":np.linalg.svd(N,compute_uv=False),"nilpotent_squared":N@N,
        "rotation":rotation,"rotation_eigenvalues":np.linalg.eigvals(rotation),
        "repeated_eigenvectors":repeated_vectors,"repeated_gram":repeated_vectors.T@repeated_vectors,
        "forms":{name:{"matrix":mat,"eigenvalues":np.linalg.eigvalsh(mat)} for name,mat in forms.items()},
        "gram":tall.T@tall,"gram_eigenvalues":np.linalg.eigvalsh(tall.T@tall),
        "rayleigh_at_0_pi4_minuspi4":[2.,3.,1.],
    }
    V=np.array([[.6,-.8],[.8,.6]])
    Sigma=np.array([[3.,0.],[0.,2.],[0.,0.]])
    As=Sigma@V.T
    Us,sv,Vts=np.linalg.svd(As,full_matrices=True)
    plus=svd_pseudoinverse(As,cfg["rank_rcond"])
    An=np.diag([1.,1e-8]);bn=np.array([1.,1e-6])
    ridge_alpha=float(cfg["ridge_alpha"])
    ridge=np.linalg.solve(An.T@An+ridge_alpha*np.eye(2),An.T@bn)
    R["svd"]={
        "A":As,"known_U":np.eye(3),"known_Sigma":Sigma,"known_V":V,
        "computed_U":Us,"values":sv,"computed_Vt":Vts,"AtA":As.T@As,"AAt":As@As.T,
        "pseudoinverse":plus,"left_identity":plus@As,"right_projection":As@plus,
        "penrose_equation_max_errors":[float(np.max(abs(As@plus@As-As))),
            float(np.max(abs(plus@As@plus-plus))),float(np.max(abs((As@plus).T-As@plus))),
            float(np.max(abs((plus@As).T-plus@As)))],
        "near_singular_A":An,"near_singular_b":bn,
        "singular_values":np.linalg.svd(An,compute_uv=False),
        "condition_number":float(np.linalg.cond(An)),
        "inverse_solution":np.linalg.solve(An,bn),
        "truncated_solution":svd_pseudoinverse(An,1e-6)@bn,
        "selected_cutoff_solution":svd_pseudoinverse(An,cfg["rank_rcond"])@bn,
        "ridge_solution":ridge,"ridge_alpha":ridge_alpha,
        "rank_by_threshold":[{"threshold":t,"rank":int(np.linalg.matrix_rank(An,tol=t))} for t in [1e-12,1e-6]],
        "ridge_path":[{"alpha":float(alpha),"x":np.linalg.solve(An.T@An+alpha*np.eye(2),An.T@bn)}
                      for alpha in np.logspace(-20,-2,37)],
    }
    eps=cfg["fd_eps"];x=np.array([1.,2.]);z=tall@x
    Wm=np.array([[.1,-.2],[.3,.4],[-.1,.2]]);Y=np.array([[1.,-1.],[.5,.25]])
    E=X@Wm-Y;gradW=X.T@E
    spd=np.array([[2.,1.],[1.,3.]])
    nonsym_det=np.array([[2.,1.],[0.,3.]])
    direction=np.array([[.2,-.1],[-.1,.3]])
    qgrad=(nonsym+nonsym.T)@qx
    Hq=nonsym+nonsym.T
    fdH=np.column_stack([((nonsym+nonsym.T)@(qx+eps*np.eye(2)[j])-(nonsym+nonsym.T)@(qx-eps*np.eye(2)[j]))/(2*eps) for j in range(2)])
    R["calculus"]={
        "chain_A":tall,"x":x,"z":z,"gradient_wrt_z":2*z,"gradient_wrt_x":2*tall.T@z,
        "chain_fd":finite_gradient(lambda xx:np.sum((tall@xx)**2),x,eps),
        "chain_hessian":2*tall.T@tall,"general_quadratic_gradient":qgrad,"general_quadratic_hessian":Hq,
        "general_quadratic_fd":finite_gradient(lambda xx:xx@nonsym@xx,qx,eps),"hessian_fd":fdH,
        "X":X,"W":Wm,"Y":Y,"matrix_residual":E,"matrix_loss":float(.5*np.sum(E**2)),
        "matrix_gradient":gradW,"matrix_gradient_fd":finite_gradient(lambda w:.5*np.sum((X@w-Y)**2),Wm,eps),
        "bias_gradient":E.sum(axis=0),
        "spd":spd,"det_spd":float(np.linalg.det(spd)),"det_gradient":cofactor_matrix(spd),
        "det_gradient_fd":finite_gradient(np.linalg.det,spd,eps),
        "singular_det_gradient":cofactor_matrix(N),"singular_det_gradient_fd":finite_gradient(np.linalg.det,N,eps),
        "logdet_gradient":np.linalg.inv(spd),
        "logdet_gradient_fd":finite_gradient(lambda a:np.linalg.slogdet(a)[1],spd,eps),
        "logdet_direction":direction,"logdet_directional":float(np.sum(np.linalg.inv(spd)*direction)),
        "logdet_directional_fd":float((np.linalg.slogdet(spd+eps*direction)[1]-np.linalg.slogdet(spd-eps*direction)[1])/(2*eps)),
        "positive_determinant_nonsymmetric":nonsym_det,
        "general_logdet_gradient":np.linalg.inv(nonsym_det).T,
        "general_logdet_gradient_fd":finite_gradient(lambda a:np.linalg.slogdet(a)[1],nonsym_det,eps),
        "symmetric_shared_offdiag_derivative":float(2*np.linalg.inv(spd)[0,1]),
    }
    t=np.array([0.,1.,2.]);lineA=np.column_stack([np.ones(3),t]);liney=np.array([1.,2.,2.])
    linefit=np.linalg.lstsq(lineA,liney,rcond=cfg["rank_rcond"])[0]
    R["least_squares_line"]={"t":t,"A":lineA,"y":liney,"coefficients":linefit,"prediction":lineA@linefit,
        "residual":liney-lineA@linefit,"squared_error":float(np.sum((liney-lineA@linefit)**2)),
        "normal_lhs":lineA.T@lineA,"normal_rhs":lineA.T@liney,"normal_gradient":2*lineA.T@(lineA@linefit-liney)}
    base=np.array([[4.,4.],[-4.,-4.],[1.,-1.],[-1.,1.]])
    shifted=base+np.asarray(cfg["pca_shift"])
    centered=pca_fit(shifted,1,True);uncentered=pca_fit(shifted,1,False)
    rng=np.random.default_rng(cfg["seed"])
    cloud=rng.normal(size=(120,2))@np.diag([2.,.4])@np.array([[1.,1.],[-1.,1.]])/np.sqrt(2)+np.asarray(cfg["pca_shift"])
    R["pca"]={
        "base_data":base,"shifted_data":shifted,"base_gram":base.T@base,
        "centered":centered,"uncentered":uncentered,"two_components":pca_fit(shifted,2,True),
        "random_cloud":cloud,"cloud_fit":pca_fit(cloud,1,True),
        "rank_sweep":[{"k":k,"squared_error":pca_fit(shifted,k,True)["squared_error"],
             "discarded_singular_energy":float(np.sum(centered["singular_values"][k:]**2))} for k in [0,1,2]],
    }
    gd=np.array([3.,-2.]);history=[]
    for step in range(cfg["gd_steps"]+1):
        history.append({"step":step,"x":gd.copy(),"loss":float(gd@H@gd),"gradient":2*H@gd})
        gd=gd-cfg["gd_lr"]*(2*H@gd)
    R["gradient_descent"]={"matrix":H,"history":history,"stable_lr_interval":"0 < lr < 1/3",
        "hessian_eigenvalues":2*np.linalg.eigvalsh(H),
        "newton_from_start":np.array([3.,-2.])-np.linalg.solve(2*H,2*H@np.array([3.,-2.]))}
    return R

def save_results(results,path):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(serializable(results),ensure_ascii=False,indent=2),encoding="utf-8")
