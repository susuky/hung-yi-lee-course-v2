"""Exact calculations for orthogonal operators, positive quadratic forms and spectral projectors."""
from pathlib import Path
import argparse,json
import numpy as np
import sympy as sp

t=sp.Symbol("t")
def scalar(v):
    value=sp.sympify(str(v),rational=True)
    if value.is_real is not True:raise ValueError("參數使用有限實數。")
    if value.is_finite is not True:raise ValueError("參數使用有限實數。")
    return value
def mat(A):
    if isinstance(A,sp.MatrixBase):return A.applyfunc(sp.simplify)
    return sp.Matrix([[scalar(v) for v in row] for row in A])
def col(x):return sp.Matrix([scalar(v) for v in x])
def simp(A):return sp.Matrix(A).applyfunc(sp.simplify)
def zero(A):return all(sp.simplify(v)==0 for v in A)
def square(A):
    A=mat(A)
    if A.rows!=A.cols or A.rows<1:raise ValueError("請提供非空方陣。")
    return A
def symmetric(A):
    A=square(A)
    if not zero(A-A.T):raise ValueError("此格使用實對稱矩陣。")
    return A
def orthobase(U):
    U=square(U)
    if not zero(U.T*U-sp.eye(U.rows)):raise ValueError("U 的各欄須為正交單位基底。")
    return U
def vector(x,n):
    x=col(x)
    if x.rows!=n:raise ValueError("向量長度須與矩陣相符。")
    return x
def kernel(A):
    v=A.nullspace()
    return sp.Matrix.hstack(*v) if v else sp.zeros(A.cols,0)
def eigen_data(A):
    entries=sorted(A.eigenvals().items(),key=lambda pair:sp.default_sort_key(pair[0]))
    return [(sp.simplify(lam),int(mult)) for lam,mult in entries]
def signature(A):
    e=eigen_data(A);counts=[0,0,0]
    for lam,mult in e:
        if lam.is_positive is True:counts[0]+=mult
        elif lam.is_zero is True:counts[1]+=mult
        elif lam.is_negative is True:counts[2]+=mult
        else:raise ValueError("此數值的特徵值符號尚未判定。")
    p,z,n=counts
    name=("正定" if p==A.rows else "負定" if n==A.rows else
          "零矩陣" if z==A.rows else "半正定" if n==0 else "半負定" if p==0 else "不定")
    return {"positive":p,"zero":z,"negative":n,"classification":name,
            "positive_definite":p==A.rows,"positive_semidefinite":n==0,
            "eigenvalues":[[lam,mult] for lam,mult in e]}
def require_pd(A):
    A=symmetric(A)
    if not signature(A)["positive_definite"]:raise ValueError("此格使用正定矩陣。")
    return A
def polynomial(A,coefficients):
    out=sp.zeros(A.rows)
    for c in coefficients:out=simp(out*A+scalar(c)*sp.eye(A.rows))
    return out
def encoded(v):
    if isinstance(v,sp.MatrixBase):return [[encoded(x) for x in row] for row in v.tolist()]
    if isinstance(v,dict):return {str(k):encoded(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [encoded(x) for x in v]
    if isinstance(v,(str,bool,int,float)) or v is None:return v
    return str(v)
def packet(kind,settings,matrices,facts=None):
    return {"kind":kind,"settings":encoded(settings),
            "matrices":{k:simp(v) for k,v in matrices.items()},"facts":encoded(facts or {})}

def orthogonal(Q,x,y):
    settings=locals().copy();Q=square(Q);x=vector(x,Q.cols);y=vector(y,Q.cols)
    qx=Q*x;qy=Q*y;I=sp.eye(Q.rows);G=Q.T*Q
    metrics=sp.Matrix([[x.dot(x),qx.dot(qx)],[y.dot(y),qy.dot(qy)],[x.dot(y),qx.dot(qy)],[(x-y).dot(x-y),(qx-qy).dot(qx-qy)]])
    return packet("orthogonal",settings,{"Q":Q,"x":x,"y":y,"Qx":qx,"Qy":qy,"QtQ":G,"QQt":Q*Q.T,
        "gram_residual":G-I,"metrics":metrics,"eigenvalues":sp.Matrix([list(Q.eigenvals())])},
        {"orthogonal":zero(G-I),"determinant":Q.det(),"invertible":Q.det()!=0,
         "metrics_rows":["x 的長度平方","y 的長度平方","兩者內積","距離平方"]})
def norm_tests(A):
    settings=locals().copy();A=square(A);n=A.rows
    samples=[sp.eye(n)[:,i] for i in range(n)]
    labels=["e"+str(i+1) for i in range(n)]
    for i in range(n):
        for j in range(i+1,n):samples.append(sp.eye(n)[:,i]+sp.eye(n)[:,j]);labels.append("e"+str(i+1)+"+e"+str(j+1))
    X=sp.Matrix.hstack(*samples);Y=A*X
    norms=sp.Matrix([[v.dot(v),(A*v).dot(A*v)] for v in samples])
    G=A.T*A
    return packet("norm_tests",settings,{"A":A,"inputs":X,"outputs":Y,"norm_squared":norms,
        "AtA":G,"gram_residual":G-sp.eye(n)},{"labels":labels,"all_test_norms_preserved":all(norms[i,0]==norms[i,1] for i in range(norms.rows)),
        "orthogonal":zero(G-sp.eye(n))})
def reflection(W,x):
    settings=locals().copy();x=col(x);n=x.rows
    if n<1:raise ValueError("x 至少有一個分量。")
    W=sp.zeros(n,0) if W==[] else mat(W)
    if W.rows!=n or W.rank()!=W.cols:raise ValueError("W 的各欄須是所在空間中的線性獨立向量；空子空間可填 []。")
    P=W*(W.T*W).inv()*W.T if W.cols else sp.zeros(n)
    H=2*P-sp.eye(n);w=P*x;z=x-w;hx=H*x;K=kernel(W.T)
    return packet("reflection",settings,{"W":W,"perpendicular_basis":K,"x":x,"P":P,"H":H,
        "w":w,"z":z,"Hx":hx,"midpoint":(x+hx)/2,"H_squared":H*H,"HtH":H.T*H,
        "projection_residual":P*P-P,"reflection_on_W":H*W,"reflection_on_perpendicular":H*K,
        "norm_squared":sp.Matrix([[x.dot(x),hx.dot(hx)]]),"inner_w_z":sp.Matrix([[w.dot(z)]])},
        {"dimension":n,"subspace_dimension":W.cols,"perpendicular_dimension":K.cols,
         "determinant_H":H.det(),"trace_H":sp.trace(H)})
def rotation(a,b,x):
    settings=locals().copy();a=scalar(a);b=scalar(b)
    if a*a+b*b==0:raise ValueError("a、b 至少有一個非零。")
    c=(a*a-b*b)/(a*a+b*b);s=2*a*b/(a*a+b*b);Q=sp.Matrix([[c,-s],[s,c]])
    r=orthogonal(Q,x,[1,0]);r["kind"]="rotation";r["settings"]=encoded(settings)
    r["matrices"].update(cos_sin=sp.Matrix([[c,s]]))
    r["facts"].update(real_eigenvalues=all(v.is_real for v in Q.eigenvals()))
    return r
def basis_map(V,W,x):
    settings=locals().copy();V=orthobase(V);W=orthobase(W)
    if V.shape!=W.shape:raise ValueError("兩組基底的維度須相同。")
    x=vector(x,V.rows);T=W*V.T;a=V.T*x
    return packet("basis_map",settings,{"V":V,"W":W,"T":T,"TV":T*V,"TtT":T.T*T,
        "x":x,"coordinates":a,"Tx":T*x,"Wa":W*a,"image_coordinates":W.T*T*x},
        {"unique_linear_map":True,"orthogonal":zero(T.T*T-sp.eye(T.rows)),"determinant":T.det()})
def basis_images(T,V):
    settings=locals().copy();T=square(T);V=orthobase(V)
    if T.shape!=V.shape:raise ValueError("T 與 V 的維度須相同。")
    Y=T*V;G=Y.T*Y
    return packet("basis_images",settings,{"T":T,"V":V,"images":Y,"input_gram":V.T*V,
        "image_gram":G,"TtT":T.T*T,"reconstructed_T":Y*V.T},
        {"images_orthonormal":zero(G-sp.eye(T.rows)),"orthogonal":zero(T.T*T-sp.eye(T.rows))})
def coordinate_orthogonality(Q,B):
    settings=locals().copy();Q=orthobase(Q);B=square(B)
    if B.shape!=Q.shape or B.det()==0:raise ValueError("B 須為相同維度的可逆基底矩陣。")
    M=B.inv()*Q*B;G=B.T*B
    return packet("coordinate_orthogonality",settings,{"Q":Q,"B":B,"M":M,"G":G,
        "MtM":M.T*M,"MtGM":M.T*G*M,"metric_residual":M.T*G*M-G},
        {"M_orthogonal_in_coefficient_dot":zero(M.T*M-sp.eye(M.rows)),
         "metric_preserved":zero(M.T*G*M-G)})
def symmetric_parts(C,x):
    settings=locals().copy();C=square(C);x=vector(x,C.rows);S=(C+C.T)/2;K=(C-C.T)/2
    return packet("symmetric_parts",settings,{"C":C,"symmetric_part":S,"skew_part":K,"x":x,
        "Cx":C*x,"Sx":S*x,"Kx":K*x,"quadratic_values":sp.Matrix([[x.dot(C*x),x.dot(S*x),x.dot(K*x)]]),
        "C_eigenvalues":sp.Matrix([list(C.eigenvals())])},
        {"C_symmetric":zero(C-C.T),"symmetric_part_signature":signature(S)})
def quadratic(A,x):
    settings=locals().copy();A=symmetric(A);x=vector(x,A.rows);facts=signature(A)
    entries=eigen_data(A);eig=[lam for lam,mult in entries for _ in range(mult)]
    facts.update(quadratic_value=x.dot(A*x),rank=A.rank(),determinant=A.det())
    return packet("quadratic",settings,{"A":A,"x":x,"Ax":A*x,"quadratic":sp.Matrix([[x.dot(A*x)]]),
        "eigenvalues":sp.Matrix([eig]),"leading_principal_minors":sp.Matrix([[A[:i,:i].det() for i in range(1,A.rows+1)]]),
        "kernel":kernel(A)},facts)
def congruence(B,S,x):
    settings=locals().copy();B=require_pd(B);S=square(S)
    if S.shape!=B.shape:raise ValueError("S 與 B 的維度須相同。")
    x=vector(x,B.rows);A=S*B*S.T;y=S.T*x;facts=signature(A)
    facts.update(S_invertible=S.det()!=0,S_orthogonal=zero(S.T*S-sp.eye(S.rows)))
    return packet("congruence",settings,{"B":B,"S":S,"A":A,"x":x,"y":y,"quadratic_values":sp.Matrix([[x.dot(A*x),y.dot(B*y)]]),
        "S_transpose_kernel":kernel(S.T),"B_eigenvalues":sp.Matrix([[lam for lam,m in eigen_data(B) for _ in range(m)]]),
        "A_eigenvalues":sp.Matrix([[lam for lam,m in eigen_data(A) for _ in range(m)]])},facts)
def inverse_pd(A,x):
    settings=locals().copy();A=require_pd(A);x=vector(x,A.rows);B=A.inv();y=B*x
    return packet("inverse_pd",settings,{"A":A,"inverse":B,"product":A*B,"x":x,"y":y,
        "quadratic_values":sp.Matrix([[x.dot(B*x),y.dot(A*y)]]),
        "A_eigenvalues":sp.Matrix([[lam for lam,m in eigen_data(A) for _ in range(m)]]),
        "inverse_eigenvalues":sp.Matrix([[lam for lam,m in eigen_data(B) for _ in range(m)]])},
        {"inverse_symmetric":zero(B-B.T),"inverse_positive_definite":signature(B)["positive_definite"]})
def gram(A,x,y):
    settings=locals().copy();A=mat(A)
    if min(A.shape)<1:raise ValueError("A 的列數與欄數須大於零。")
    x=vector(x,A.cols);y=vector(y,A.rows);G=A.T*A;H=A*A.T;r=A.rank()
    return packet("gram",settings,{"A":A,"AtA":G,"AAt":H,"x":x,"y":y,"Ax":A*x,"Aty":A.T*y,
        "kernel_A":kernel(A),"kernel_At":kernel(A.T),"kernel_AtA":kernel(G),"kernel_AAt":kernel(H),
        "quadratic_values":sp.Matrix([[x.dot(G*x),(A*x).dot(A*x)],[y.dot(H*y),(A.T*y).dot(A.T*y)]]),
        "AtA_eigenvalues":sp.Matrix([[lam for lam,m in eigen_data(G) for _ in range(m)]]),
        "AAt_eigenvalues":sp.Matrix([[lam for lam,m in eigen_data(H) for _ in range(m)]])},
        {"shape":list(A.shape),"rank":r,"AtA_positive_definite":r==A.cols,"AAt_positive_definite":r==A.rows,
         "kernel_A_dimension":A.cols-r,"kernel_At_dimension":A.rows-r})
def gram_regularized(A,alpha,x):
    settings=locals().copy();A=mat(A);alpha=scalar(alpha)
    if min(A.shape)<1 or alpha<0:raise ValueError("A 須非空，alpha 須為非負數。")
    x=vector(x,A.cols);G=A.T*A;R=G+alpha*sp.eye(A.cols)
    return packet("gram_regularized",settings,{"A":A,"gram":G,"regularized":R,"x":x,
        "quadratic_terms":sp.Matrix([[(A*x).dot(A*x),alpha*x.dot(x),x.dot(R*x)]]),
        "gram_eigenvalues":sp.Matrix([[lam for lam,m in eigen_data(G) for _ in range(m)]]),
        "regularized_eigenvalues":sp.Matrix([[lam for lam,m in eigen_data(R) for _ in range(m)]])},
        {"alpha":alpha,"positive_definite":signature(R)["positive_definite"]})
def weighted_norm(A,x,y):
    settings=locals().copy();A=require_pd(A);x=vector(x,A.rows);y=vector(y,A.rows)
    R=A.cholesky().T;rx=R*x;ry=R*y
    return packet("weighted_norm",settings,{"A":A,"R":R,"RtR":R.T*R,"x":x,"y":y,"Rx":rx,"Ry":ry,
        "inner_products":sp.Matrix([[x.dot(A*y),rx.dot(ry)]]),
        "norms_squared":sp.Matrix([[x.dot(A*x),rx.dot(rx)],[y.dot(A*y),ry.dot(ry)],[(x-y).dot(A*(x-y)),(rx-ry).dot(rx-ry)]])},
        {"weighted_inner_product":x.dot(A*y),"distance_squared":(x-y).dot(A*(x-y))})
def spectral_base(U,values,x):
    U=orthobase(U);vals=[scalar(v) for v in values]
    if len(vals)!=U.rows:raise ValueError("倍率數須與基底維度相同。")
    x=vector(x,U.rows);D=sp.diag(*vals);A=U*D*U.T;Ps=[U[:,i]*U[:,i].T for i in range(U.rows)]
    parts=[P*x for P in Ps];weighted=[lam*part for lam,part in zip(vals,parts)]
    matrices={"U":U,"D":D,"A":A,"x":x,"coordinates":U.T*x,"components":sp.Matrix.hstack(*parts),
        "weighted_components":sp.Matrix.hstack(*weighted),"Ax":A*x,
        "sum_components":sum(parts,sp.zeros(U.rows,1)),"sum_weighted":sum(weighted,sp.zeros(U.rows,1)),
        "sum_projectors":sum(Ps,sp.zeros(U.rows)),
        "projector_products_trace":sp.Matrix([[sp.trace(P*Q) for Q in Ps] for P in Ps])}
    for i,P in enumerate(Ps,1):matrices["P"+str(i)]=P
    unique=list(dict.fromkeys(vals));dims=[]
    for i,lam in enumerate(unique,1):
        E=sum([P for v,P in zip(vals,Ps) if v==lam],sp.zeros(U.rows));matrices["grouped_P"+str(i)]=E;dims.append(E.rank())
    facts={"values":vals,"distinct_values":unique,"grouped_dimensions":dims,"projector_count":len(Ps),
           "quadratic_value":x.dot(A*x),"quadratic_from_coordinates":sum(vals[i]*(U.T*x)[i]**2 for i in range(U.rows))}
    return matrices,facts
def spectral(U,values,x):
    settings=locals().copy();M,facts=spectral_base(U,values,x)
    return packet("spectral",settings,M,facts)
def spectral_power(U,values,power,x):
    settings=locals().copy();power=int(power)
    if power<0:raise ValueError("power 使用非負整數。")
    M,facts=spectral_base(U,values,x);n=M["A"].rows;A=M["A"];U=M["U"];D=M["D"]
    valpowers=sp.diag(*[D[i,i]**power for i in range(n)])
    M.update(power_diagonal=valpowers,direct_power=A**power,from_spectrum=U*valpowers*U.T,
             power_output=A**power*M["x"],power_residual=A**power-U*valpowers*U.T)
    facts["power"]=power
    return packet("spectral_power",settings,M,facts)
def spectral_root(U,values):
    settings=locals().copy();M,facts=spectral_base(U,values,[0]*len(values));U=M["U"];D=M["D"]
    R=sp.diag(*[sp.real_root(D[i,i],3) for i in range(D.rows)]);C=simp(U*R*U.T)
    M.update(root_diagonal=R,C=C,C_squared=C*C,C_cubed=C*C*C,root_residual=C*C*C-M["A"])
    facts.update(real_scalar_roots=[R[i,i] for i in range(R.rows)],root_symmetric=zero(C-C.T))
    return packet("spectral_root",settings,M,facts)
def spectral_polynomial(U,values,coefficients):
    settings=locals().copy()
    if not coefficients:raise ValueError("至少提供一個多項式係數。")
    M,facts=spectral_base(U,values,[0]*len(values));A=M["A"];D=M["D"];U=M["U"]
    F=polynomial(A,coefficients);FD=polynomial(D,coefficients)
    M.update(coefficients=sp.Matrix([[scalar(c) for c in coefficients]]),f_A=F,f_D=FD,
             from_spectrum=U*FD*U.T,polynomial_residual=F-U*FD*U.T)
    facts["polynomial"]=str(sp.Poly.from_list([scalar(c) for c in coefficients],t).as_expr())
    return packet("spectral_polynomial",settings,M,facts)
def spectral_characteristic(U,values):
    settings=locals().copy();M,facts=spectral_base(U,values,[0]*len(values));A=M["A"]
    f=sp.Poly((A-t*sp.eye(A.rows)).det(),t);c=f.all_coeffs()
    M.update(coefficients=sp.Matrix([c]),f_A=polynomial(A,c))
    facts.update(characteristic=str(f.as_expr()),factorization=str(sp.factor(f.as_expr())),
                 trace=sp.trace(A),determinant=A.det())
    return packet("spectral_characteristic",settings,M,facts)
def repeated_projectors(U,values,H,x):
    settings=locals().copy();M,facts=spectral_base(U,values,x);H=orthobase(H);U=M["U"];D=M["D"]
    if H.shape!=U.shape:raise ValueError("H 與 U 的維度須相同。")
    V=U*H;N,newfacts=spectral_base(V,values,x)
    M.update(H=H,new_U=V,new_A=N["A"],A_difference=N["A"]-M["A"],HD_minus_DH=H*D-D*H)
    for k,value in N.items():
        if k.startswith("P") or k.startswith("grouped_P"):M["new_"+k]=value
    facts.update(commutes_with_D=zero(H*D-D*H),same_operator=zero(N["A"]-M["A"]))
    return packet("repeated_projectors",settings,M,facts)
def unit_projection(u,x):
    settings=locals().copy();u=col(u);n2=u.dot(u)
    if n2==0:raise ValueError("投影方向 u 須非零。")
    x=vector(x,u.rows);P=u*u.T/n2;v=u/sp.sqrt(n2);px=P*x;r=x-px
    return packet("unit_projection",settings,{"u":u,"unit_u":v,"x":x,"raw_outer":u*u.T,"P":P,
        "unit_outer":v*v.T,"Px":px,"residual":r,"projection_squared":P*P,
        "orthogonality":sp.Matrix([[u.dot(r)]])},
        {"u_norm_squared":n2,"u_is_unit":n2==1,"projection_coefficient":u.dot(x)/n2})
def quadratic_family(a,b,c,x):
    settings=locals().copy();a=scalar(a);b=scalar(b);c=scalar(c);A=sp.Matrix([[a,b],[b,c]])
    r=quadratic(A,x);r["kind"]="quadratic_family";r["settings"]=encoded(settings)
    if a!=0:
        L=sp.Matrix([[1,b/a],[0,1]]);D=sp.diag(a,c-b*b/a)
        r["matrices"].update(square_coordinates=L*r["matrices"]["x"],square_matrix=L,
            square_weights=D,reconstruction=L.T*D*L)
        r["facts"].update(completed_square_available=True,second_weight=str(sp.simplify(c-b*b/a)))
    else:r["facts"]["completed_square_available"]=False
    return r

FUNCTIONS={f.__name__:f for f in [orthogonal,norm_tests,reflection,rotation,basis_map,basis_images,coordinate_orthogonality,
    symmetric_parts,quadratic,congruence,inverse_pd,gram,gram_regularized,weighted_norm,spectral,
    spectral_power,spectral_root,spectral_polynomial,spectral_characteristic,repeated_projectors,unit_projection,quadratic_family]}
def run(kind,**settings):return FUNCTIONS[kind](**settings)
def save(cases,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);out={"schema":1,"cases":{}};arrays={}
    for name,p in cases.items():
        record={k:p[k] for k in ["kind","settings","facts"]};record["matrices"]={}
        for key,M in p["matrices"].items():
            record["matrices"][key]={"shape":[M.rows,M.cols],"data":[[str(M[i,j]) for j in range(M.cols)] for i in range(M.rows)]}
            iscomplex=any(v.is_real is False for v in M)
            arrays[name+"__"+key]=np.array([complex(v.evalf()) if iscomplex else float(v.evalf()) for v in M],
                dtype=complex if iscomplex else float).reshape(M.rows,M.cols)
        out["cases"][name]=record
    (directory/"results.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(directory/"arrays.npz",**arrays)
    counts={"cases":len(cases),"arrays":len(arrays),"values":sum(a.size for a in arrays.values())}
    (directory/"counts.json").write_text(json.dumps(counts,indent=2)+"\n",encoding="utf-8")
    return counts
def load(directory):
    d=json.loads((Path(directory)/"results.json").read_text(encoding="utf-8"));out={}
    for name,p in d["cases"].items():
        out[name]={**p,"matrices":{k:sp.Matrix(m["shape"][0],m["shape"][1],[sp.sympify(x) for row in m["data"] for x in row]) for k,m in p["matrices"].items()}}
    return out
def main_cases():
    Q=[["3/5","-4/5"],["4/5","3/5"]];U=[["3/5","-4/5",0],["4/5","3/5",0],[0,0,1]]
    B=[[3,1],[1,3]];cases={}
    def add(name,kind,**settings):cases[name]=run(kind,**settings)
    add("orthogonal_rotation","orthogonal",Q=Q,x=[3,1],y=[-1,2])
    add("nonorthogonal_shear","orthogonal",Q=[[1,1],[0,1]],x=[1,0],y=[0,1])
    add("norm_tests_rotation","norm_tests",A=Q)
    add("unit_columns_not_orthogonal","norm_tests",A=[[1,"3/5"],[0,"4/5"]])
    add("line_reflection","reflection",W=[[1],[2]],x=[3,1])
    add("plane_reflection","reflection",W=[[1,0],[0,1],[0,0]],x=[2,-1,3])
    add("zero_space_reflection","reflection",W=[],x=[1,-2])
    add("whole_space_reflection","reflection",W=[[1,0],[0,1]],x=[1,-2])
    add("rational_rotation","rotation",a=2,b=1,x=[3,1])
    add("half_turn","rotation",a=0,b=1,x=[3,1])
    add("basis_map","basis_map",V=Q,W=[[0,-1],[1,0]],x=[3,1])
    add("basis_images_valid","basis_images",T=Q,V=[[0,-1],[1,0]])
    add("basis_images_stretch","basis_images",T=[[2,0],[0,1]],V=Q)
    add("oblique_coordinates","coordinate_orthogonality",Q=[[0,-1],[1,0]],B=[[1,1],[0,1]])
    add("nonsymmetric_original","symmetric_parts",C=[[1,1],[-1,1]],x=[1,-1])
    add("positive_eigen_counterexample","symmetric_parts",C=[[1,4],[0,2]],x=[1,-1])
    add("positive_definite","quadratic",A=B,x=[1,-1])
    add("semidefinite","quadratic",A=[[1,1],[1,1]],x=[1,-1])
    add("indefinite","quadratic",A=[[1,2],[2,1]],x=[1,-1])
    add("negative_definite","quadratic",A=[[-2,0],[0,-3]],x=[1,1])
    add("zero_quadratic","quadratic",A=[[0,0],[0,0]],x=[1,-1])
    add("orthogonal_congruence","congruence",B=B,S=Q,x=[2,-1])
    add("general_congruence","congruence",B=B,S=[[2,0],[0,1]],x=[1,-1])
    add("singular_congruence","congruence",B=B,S=[[1,0],[0,0]],x=[0,1])
    add("inverse_positive","inverse_pd",A=B,x=[1,-1])
    add("gram_tall","gram",A=[[1,0],[1,1],[0,1]],x=[1,-1],y=[1,-1,1])
    add("gram_wide","gram",A=[[1,1,0],[0,1,1]],x=[1,-1,1],y=[1,-1])
    add("gram_dependent","gram",A=[[1,2],[2,4],[0,0]],x=[-2,1],y=[2,-1,0])
    add("gram_regularized","gram_regularized",A=[[1,2],[2,4]],alpha="1/2",x=[-2,1])
    add("weighted_geometry","weighted_norm",A=B,x=[1,0],y=[0,1])
    add("spectral_plane","spectral",U=Q,values=[2,5],x=[3,1])
    add("spectral_mixed","spectral",U=U,values=[-8,0,27],x=[1,2,-1])
    add("spectral_power","spectral_power",U=U,values=[-8,0,27],power=4,x=[1,2,-1])
    add("spectral_power_zero","spectral_power",U=U,values=[-8,0,27],power=0,x=[1,2,-1])
    add("spectral_cube","spectral_root",U=U,values=[-8,0,27])
    add("spectral_cube_irrational","spectral_root",U=Q,values=[2,-2])
    add("spectral_polynomial","spectral_polynomial",U=Q,values=[2,5],coefficients=[1,-3,2])
    add("spectral_constant","spectral_polynomial",U=Q,values=[2,5],coefficients=[4])
    add("spectral_characteristic","spectral_characteristic",U=U,values=[-8,0,27])
    add("repeated_projectors","repeated_projectors",U=U,values=[2,2,5],H=U,x=[1,2,-1])
    add("unit_projection","unit_projection",u=["1/3","2/3","2/3"],x=[3,0,0])
    add("nonunit_projection","unit_projection",u=[1,2],x=[3,1])
    add("completed_square","quadratic_family",a=2,b=1,c=2,x=[1,-1])
    return cases
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",default="output/orthogonal-operators-positive-definite-exercises-2021/main")
    args=parser.parse_args();cases=main_cases();counts=save(cases,args.output)
    print(json.dumps({"status":"passed","output":args.output,**counts},ensure_ascii=False))
