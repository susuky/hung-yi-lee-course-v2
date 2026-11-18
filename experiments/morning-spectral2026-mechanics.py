"""Exact and NumPy examples for spectral decomposition and SVD.
Run: .qa/torch-env/Scripts/python.exe experiments/morning-spectral2026-mechanics.py
"""
from pathlib import Path
import json
import math
import platform
import sympy as sp
import numpy as np

OUT=Path("experiments/output/morning-spectral2026")
OUT.mkdir(parents=True,exist_ok=True)
def exact(M):
    if isinstance(M,sp.MatrixBase):
        return [[str(sp.simplify(M[i,j])) for j in range(M.cols)] for i in range(M.rows)]
    return str(sp.simplify(M))
def arr(M):
    return np.array(M.evalf(),dtype=np.float64)
def zero(M):
    return all(sp.simplify(v)==0 for v in M)
def f(M):
    return np.asarray(M,dtype=np.float64).tolist()

A=sp.Matrix([[2,-2],[-2,5]])
Q=sp.Matrix([[-1,2],[2,1]])/sp.sqrt(5)
D=sp.diag(6,1)
assert zero(Q.T*Q-sp.eye(2)) and zero(Q*D*Q.T-A)
P1=Q[:,0]*Q[:,0].T
P2=Q[:,1]*Q[:,1].T
S=sp.sqrt(6)*P1+P2
W=P1/sp.sqrt(6)+P2
assert zero(S*S-A) and zero(W*A*W-sp.eye(2))
assert zero(S*W-sp.eye(2))
An,Qn,Sn,Wn=map(arr,[A,Q,S,W])
rayleigh=[]
for degrees in [0,30,45,60,90]:
    theta=degrees*np.pi/180
    x=Qn@np.array([np.cos(theta),np.sin(theta)])
    rayleigh.append({"angle_from_q1_degrees":degrees,"x":x.tolist(),
                     "value":float(x@An@x),"formula":float(6*np.cos(theta)**2+np.sin(theta)**2)})
# Four samples are rows. Their mean is zero, and X.T @ X / 4 is A.
X=np.vstack([np.sqrt(2)*Sn[:,0],-np.sqrt(2)*Sn[:,0],
             np.sqrt(2)*Sn[:,1],-np.sqrt(2)*Sn[:,1]])
Y=X@Wn
np.testing.assert_allclose(X.mean(axis=0),np.zeros(2),atol=1e-14)
np.testing.assert_allclose(X.T@X/4,An,atol=1e-14)
np.testing.assert_allclose(Y.T@Y/4,np.eye(2),atol=1e-14)
b=sp.Matrix([0,3])
ridge=[]
for rho in [sp.Rational(0),sp.Rational(1),sp.Rational(5)]:
    solution=(A+rho*sp.eye(2)).inv()*b
    ridge.append({"rho":str(rho),"solution":exact(solution),
                  "eigenvalues":[str(6+rho),str(1+rho)],
                  "condition_2":str((6+rho)/(1+rho))})
sym={
    "A":exact(A),"Q":exact(Q),"eigenvalues":[6,1],
    "square_root":exact(S),"inverse_square_root":exact(W),
    "square_root_numeric":f(Sn),"inverse_square_root_numeric":f(Wn),
    "rayleigh":rayleigh,"probe_x":[1,2],"probe_rayleigh":14/5,
    "X_rows":f(X),"X_covariance_divide_n":f(X.T@X/4),
    "whitened_rows":f(Y),"whitened_covariance_divide_n":f(Y.T@Y/4),
    "whiten_error":float(np.max(np.abs(Y.T@Y/4-np.eye(2)))),
    "ridge":ridge
}

B=sp.Matrix([[2,2,0,0],[2,2,0,0],[0,0,2,0]])
U=sp.Matrix([[1/sp.sqrt(2),0,1/sp.sqrt(2)],
             [1/sp.sqrt(2),0,-1/sp.sqrt(2)],[0,1,0]])
V=sp.Matrix([[1/sp.sqrt(2),0,1/sp.sqrt(2),0],
             [1/sp.sqrt(2),0,-1/sp.sqrt(2),0],[0,1,0,0],[0,0,0,1]])
Sigma=sp.Matrix([[4,0,0,0],[0,2,0,0],[0,0,0,0]])
assert zero(U.T*U-sp.eye(3)) and zero(V.T*V-sp.eye(4))
assert zero(U*Sigma*V.T-B)
assert zero(B*V-U*Sigma)
x=sp.Matrix([1,3,2,5]);z=V.T*x;y=B*x
row_projection=V[:,:2]*V[:,:2].T*x
null_component=x-row_projection
assert zero(B*null_component)
assert zero(U[:,2:].T*B)
B1=4*U[:,0]*V[:,0].T
Bplus=V[:,:2]*sp.diag(sp.Rational(1,4),sp.Rational(1,2))*U[:,:2].T
target=sp.Matrix([1,2,3]);xstar=Bplus*target
fitted=B*xstar;residual=target-fitted
assert zero(B.T*residual)
assert zero(B*Bplus*B-B) and zero(Bplus*B*Bplus-Bplus)
Bn=arr(B)
un,sn,vtn=np.linalg.svd(Bn,full_matrices=False)
uf,sf,vtf=np.linalg.svd(Bn,full_matrices=True)
np.testing.assert_allclose((un*sn)@vtn,Bn,atol=1e-14)
np.testing.assert_allclose(np.linalg.pinv(Bn),arr(Bplus),atol=1e-14)
np.testing.assert_allclose(np.linalg.lstsq(Bn,arr(target).ravel(),rcond=None)[0],arr(xstar).ravel(),atol=1e-14)
rect={
    "A":exact(B),"U":exact(U),"Sigma":exact(Sigma),"V":exact(V),
    "AtA":exact(B.T*B),"AAt":exact(B*B.T),"rank":int(B.rank()),
    "singular_values_exact":[4,2,0],
    "singular_values_numpy":sn.tolist(),
    "full_shapes":{"U":list(uf.shape),"s":list(sf.shape),"Vt":list(vtf.shape)},
    "economy_shapes":{"U":list(un.shape),"s":list(sn.shape),"Vt":list(vtn.shape)},
    "compact_shapes":{"U":[3,2],"Sigma":[2,2],"Vt":[2,4]},
    "x":exact(x),"input_coordinates":exact(z),"scaled_coordinates":exact(Sigma*z),"output":exact(y),
    "row_projection":exact(row_projection),"null_component":exact(null_component),
    "null_A_basis":exact(V[:,2:]),"null_At_basis":exact(U[:,2:]),
    "rank1":exact(B1),"rank1_squared_frobenius_error":exact(sum(v*v for v in B-B1)),
    "rank1_spectral_error":2,"total_squared_frobenius":20,"rank1_energy_fraction":.8,
    "pseudo_inverse":exact(Bplus),"target":exact(target),"minimum_norm_solution":exact(xstar),
    "fitted":exact(fitted),"residual":exact(residual),
    "residual_squared":exact((residual.T*residual)[0]),
    "minimum_solution_norm_squared":exact((xstar.T*xstar)[0]),
    "null_solution_norm_increment":"alpha**2 + beta**2 for orthonormal null directions",
    "numpy_rank":int(np.linalg.matrix_rank(Bn)),
    "numpy_rank_tolerance":float(sn.max()*max(Bn.shape)*np.finfo(np.float64).eps)
}

# Singular directions may differ from eigenvectors.
N=sp.Matrix([[0,3],[0,0]])
NU=sp.eye(2);NV=sp.Matrix([[0,1],[1,0]]);NS=sp.diag(3,0)
assert zero(NU*NS*NV.T-N)
H=sp.Matrix([[3,-4],[-4,-3]])
HQ=sp.Matrix([[-2,1],[1,2]])/sp.sqrt(5)
HU=HQ*sp.diag(1,-1)
assert zero(HU*sp.diag(5,5)*HQ.T-H)
# Equal values at the cutoff give multiple best rank-2 approximations.
Tie=np.diag([3.,2.,2.])
tie_cases=[]
for angle in [0.,np.pi/6,np.pi/2]:
    w=np.array([0.,np.cos(angle),np.sin(angle)])
    approx=3*np.diag([1.,0.,0.])+2*np.outer(w,w)
    tie_cases.append({"angle_degrees":float(angle*180/np.pi),"rank":int(np.linalg.matrix_rank(approx)),
                      "approximation":approx.tolist(),"sse":float(np.sum((Tie-approx)**2)),
                      "operator_error":float(np.linalg.norm(Tie-approx,2))})
    np.testing.assert_allclose(np.sum((Tie-approx)**2),4,atol=1e-14)

# Exact full-column rank can be lost when A.T@A is formed in float64.
small=[]
for eps in [1e-4,1e-8,1e-12,1e-16]:
    C=np.array([[1.,1.],[0.,eps]],dtype=np.float64)
    direct=np.linalg.svd(C,compute_uv=False)
    gram=C.T@C
    gram_eig=np.linalg.eigvalsh(gram)
    small.append({"epsilon":eps,"A":C.tolist(),"direct_singular_values":direct.tolist(),
                  "gram":gram.tolist(),"gram_eigenvalues":gram_eig.tolist(),
                  "gram_sqrt_values":np.sqrt(np.maximum(gram_eig,0))[::-1].tolist(),
                  "direct_numerical_rank":int(np.linalg.matrix_rank(C)),
                  "gram_numerical_rank":int(np.linalg.matrix_rank(gram)),
                  "rank_tol":float(direct[0]*max(C.shape)*np.finfo(float).eps)})
# A fixed 3x3 example verifies that different low-rank choices leave different tails.
C=np.array([[3.5,1.5,0.],[1.5,3.5,0.],[0.,0.,1.]])
cu,cs,cvt=np.linalg.svd(C)
rank_cases=[]
for k in range(4):
    ck=(cu[:,:k]*cs[:k])@cvt[:k]
    rank_cases.append({"rank":k,"sse":float(np.sum((C-ck)**2)),
                       "tail_squared":float(np.sum(cs[k:]**2)),
                       "operator_error":float(np.linalg.norm(C-ck,2))})
    np.testing.assert_allclose(rank_cases[-1]["sse"],rank_cases[-1]["tail_squared"],atol=1e-14)

# Analytic grayscale image: gradient + Gaussian + disk + diagonal line + small checker region.
m,n=96,144
yy,xx=np.mgrid[0:m,0:n]
xx=xx/(n-1);yy=yy/(m-1)
im=.10+.15*xx+.12*yy
im=im+.38*np.exp(-(((xx-.28)/.14)**2+((yy-.35)/.20)**2))
im=im+.30*(((xx-.73)/.10)**2+((yy-.67)/.14)**2<1)
im=im+.25*(np.abs(yy-.72*xx-.10)<.012)
checker=((np.floor(xx*32)+np.floor(yy*24))%2)
im=im+.16*checker*((xx>.60)&(xx<.88)&(yy>.12)&(yy<.30))
im=np.clip(im,0,1)
iu,isv,ivt=np.linalg.svd(im,full_matrices=False)
np.save(OUT/"synthetic-array.npy",im)
np.savez(OUT/"synthetic-svd.npz",U=iu,s=isv,Vt=ivt)
image_rows=[]
total=float(np.sum(im**2))
for k in [0,1,2,4,8,16,24,48,96]:
    approx=(iu[:,:k]*isv[:k])@ivt[:k]
    sse=float(np.sum((im-approx)**2));tail=float(np.sum(isv[k:]**2))
    np.testing.assert_allclose(sse,tail,rtol=1e-10,atol=1e-20)
    image_rows.append({"rank":k,"sse":sse,"tail_squared":tail,
                       "relative_frobenius_error":float(np.sqrt(sse/total)),
                       "energy_fraction":float(np.sum(isv[:k]**2)/total),
                       "factor_count":k*(m+n+1),"raw_count":m*n,
                       "same_dtype_storage_ratio":k*(m+n+1)/(m*n),
                       "float32_factors_vs_uint8_pixels":4*k*(m+n+1)/(m*n),
                       "raw_min":float(approx.min()),"raw_max":float(approx.max())})
image_example={"shape":[m,n],"formula":"0.10+0.15*x+0.12*y+0.38*exp(-((x-.28)/.14)^2-((y-.35)/.20)^2)+0.30*ellipse_mask+0.25*diagonal_mask+0.16*checker_mask; clipped once to [0,1] before SVD",
               "total_squared":total,"singular_values":isv.tolist(),"rows":image_rows,
               "error_convention":"Errors use raw SVD reconstruction before any display clipping; plots clip display to [0,1].",
               "arrays":"experiments/output/morning-spectral2026/synthetic-svd.npz"}
cumulative=np.r_[0.,np.cumsum(isv**2)]/np.sum(isv**2)
image_example['relative_error_targets']=[]
for eps in [.1,.05,.01]:
    k=int(np.flatnonzero(cumulative>=1-eps**2)[0])
    actual=float(np.sqrt(np.sum(isv[k:]**2)/np.sum(isv**2)))
    assert actual<=eps
    assert k==0 or np.sqrt(np.sum(isv[k-1:]**2)/np.sum(isv**2))>eps
    image_example['relative_error_targets'].append({'relative_frobenius_target':eps,'energy_threshold':1-eps**2,'minimum_rank':k,'actual_energy':float(cumulative[k]),'actual_relative_frobenius_error':actual})
# General 2D SVD geometry with different orthogonal bases.
def rot(a):return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
G_U=rot(-np.pi/6);G_V=rot(np.pi/4);G_S=np.diag([4.,1.])
G=G_U@G_S@G_V.T
geometry={"A":G.tolist(),"U":G_U.tolist(),"V":G_V.tolist(),"singular_values":[4,1],
          "angles_degrees":{"U":-30,"V":45}}
result={"runtime":{"python":platform.python_version(),"numpy":np.__version__,"sympy":sp.__version__,"device":"CPU"},
        "symmetric":sym,"rectangular":rect,"nilpotent":{"A":exact(N),"U":exact(NU),"Sigma":exact(NS),"V":exact(NV),"eigenvalues":[0,0],"singular_values":[3,0]},
        "indefinite":{"A":exact(H),"Q":exact(HQ),"U":exact(HU),"eigenvalues":[5,-5],"singular_values":[5,5]},
        "tied_cutoff":tie_cases,"small_singular_value":small,"old_5_2_1_example":rank_cases,
        "image":image_example,"geometry":geometry,"checks_passed":True}
(OUT/"mechanics-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"passed":True,"output":str(OUT/"mechanics-results.json"),"rectangular_sse":rect["residual_squared"],
                  "whiten_error":sym["whiten_error"],"rank1_error":rect["rank1_squared_frobenius_error"],
                  "image_rows":image_rows,"small_singular_value":small},ensure_ascii=False),flush=True)
