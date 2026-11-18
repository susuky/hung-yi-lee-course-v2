"""SVD lesson: exact examples and editable numerical experiments."""
from pathlib import Path
import argparse,json
import numpy as np
import sympy as sp

class Store:
    def __init__(self):
        self.arrays={}
        self.exact={}
        self.float_keys=[]
    def put(self,prefix,values,exact=False):
        keys=[]
        for name,value in values.items():
            key=prefix+"_"+name
            if exact:
                matrix=value if isinstance(value,sp.MatrixBase) else sp.Matrix([[sp.sympify(value)]])
                self.arrays[key]=np.array(matrix.evalf(17),dtype=float)
                self.exact[key]={"shape":list(matrix.shape),"values":[[str(z) for z in row] for row in matrix.tolist()]}
            else:
                self.arrays[key]=np.asarray(value,dtype=float)
                if key not in self.float_keys:self.float_keys.append(key)
            keys.append(key)
        return keys

def f2(A):
    return sp.simplify(sum(x*x for x in A))

def exact_case(A,U,s,V,r=1):
    A,U,V=map(sp.Matrix,(A,U,V))
    m,n=A.shape;p=min(m,n);s=list(map(sp.sympify,s))
    if len(s)!=p:raise ValueError("Use min(m,n) singular values.")
    if not 0<=r<=p:raise ValueError("r must be between 0 and min(m,n).")
    Sigma=sp.zeros(m,n)
    for i,z in enumerate(s):Sigma[i,i]=z
    zero=lambda M:all(sp.simplify(x)==0 for x in M)
    assert zero(U.T*U-sp.eye(m)) and zero(V.T*V-sp.eye(n))
    assert zero(U*Sigma*V.T-A)
    k=sum(z!=0 for z in s)
    parts=[sp.simplify(s[i]*U[:,i]*V[:,i].T) for i in range(p)]
    sums=[sp.zeros(m,n)]
    for z in parts:sums.append(sp.simplify(sums[-1]+z))
    Ar=sums[r];E=sp.simplify(A-Ar)
    inv=sp.zeros(n,m)
    for i,z in enumerate(s):
        if z!=0:inv[i,i]=1/z
    Ap=sp.simplify(V*inv*U.T);P=sp.simplify(U[:,:k]*U[:,:k].T)
    values={"A":A,"U":U,"Sigma":Sigma,"V":V,"Vh":V.T,"s":sp.Matrix([s]),
      "Gram":A.T*A,"left_Gram":A*A.T,"UtU":U.T*U,"VtV":V.T*V,
      "reconstructed":sp.simplify(U*Sigma*V.T),"rank":sp.Integer(k),
      "Ar":Ar,"residual":E,"energy":f2(A),"error2":f2(E),"retained2":f2(Ar),
      "ranks":sp.Matrix([[z.rank() for z in sums]]),
      "errors2":sp.Matrix([[f2(A-z) for z in sums]]),
      "tail2":sp.Matrix([[sp.simplify(sum(z*z for z in s[j:])) for j in range(p+1)]]),
      "part_inner":sp.Matrix(p,p,lambda i,j:sp.simplify(sum(a*b for a,b in zip(parts[i],parts[j])))),
      "Z":sp.simplify(U[:,:r].T*A),"Ur":U[:,:r],"Vr":V[:,:r],
      "P_selected":sp.simplify(U[:,:r]*U[:,:r].T),"Pcol":P,
      "pseudoinverse":Ap,"left_projection":sp.simplify(A*Ap),"right_projection":sp.simplify(Ap*A),
      "compact_U":U[:,:k],"compact_Sigma":sp.diag(*s[:k]) if k else sp.zeros(0,0),"compact_Vh":V[:,:k].T}
    for i,z in enumerate(parts,1):values["part_"+str(i)]=z
    for j,z in enumerate(sums):values["rank_"+str(j)]=z
    assert zero(values["errors2"]-values["tail2"])
    assert sp.simplify(values["energy"]-values["retained2"]-values["error2"])==0
    assert zero(A*Ap*A-A) and zero(Ap*A*Ap-Ap)
    return values

def exact_presets():
    q=sp.sqrt
    A=sp.Matrix([[1,-2],[1,0],[0,1]])
    U=sp.Matrix.hstack(sp.Matrix([5,1,-2])/q(30),sp.Matrix([0,2,1])/q(5),sp.Matrix([1,-1,2])/q(6))
    V=sp.Matrix.hstack(sp.Matrix([1,-2])/q(5),sp.Matrix([2,1])/q(5))
    H=sp.Matrix([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/2
    W=sp.Matrix.hstack(sp.Matrix([1,2,3])/q(14),sp.Matrix([2,-1,0])/q(5),sp.Matrix([3,6,-5])/q(70))
    L=sp.Matrix.hstack(sp.Matrix([1,2])/q(5),sp.Matrix([-2,1])/q(5))
    image=H*sp.diag(480,160,80,0)*H.T
    return {
      "main":(A,U,[q(6),1],V,1),
      "wide":(A.T,V,[q(6),1],U,1),
      "square_zero":(A.row_join(sp.zeros(3,1)),U,[q(6),1,0],sp.diag(V,1),2),
      "nilpotent":(sp.Matrix([[0,1],[0,0]]),sp.eye(2),[1,0],sp.Matrix([[0,1],[1,0]]),1),
      "negative":(sp.diag(-3,2),sp.diag(-1,1),[3,2],sp.eye(2),1),
      "repeated":(2*sp.eye(2),sp.eye(2),[2,2],sp.eye(2),1),
      "zero":(sp.zeros(3,2),sp.eye(3),[0,0],sp.eye(2),0),
      "rankone":(sp.Matrix([[1,2,3],[2,4,6]]),L,[q(70),0],W,1),
      "image":(image,H,[480,160,80,0],H,2)}

def matrix_input(A):
    A=np.asarray(A,dtype=float)
    if A.ndim!=2 or min(A.shape)==0 or not np.all(np.isfinite(A)):
        raise ValueError("A needs a finite, nonempty two-dimensional matrix.")
    return A

def analyze(A,r=1,relative_cutoff=1e-12):
    A=matrix_input(A);m,n=A.shape;p=min(m,n)
    if not isinstance(r,(int,np.integer)) or not 0<=r<=p:raise ValueError("r must be an integer between 0 and min(m,n).")
    if not np.isfinite(relative_cutoff) or relative_cutoff<0:raise ValueError("relative_cutoff must be finite and nonnegative.")
    U,s,Vh=np.linalg.svd(A,full_matrices=True)
    Sigma=np.zeros((m,n));Sigma[np.arange(p),np.arange(p)]=s
    cutoff=relative_cutoff*(s[0] if p else 0)
    active=s>cutoff;k=int(active.sum())
    parts=[s[i]*np.outer(U[:,i],Vh[i,:]) for i in range(p)]
    Ar=(U[:,:r]*s[:r])@Vh[:r,:]
    residual=A-Ar;Ur=U[:,:r]
    inv=np.zeros_like(s);inv[active]=1/s[active]
    Ap=(Vh[:p,:].T*inv)@U[:,:p].T
    errors=np.array([np.linalg.norm(A-(U[:,:j]*s[:j])@Vh[:j,:],"fro")**2 for j in range(p+1)])
    tails=np.array([np.dot(s[j:],s[j:]) for j in range(p+1)])
    energy=np.sum(A*A)
    values={"A":A,"U":U,"Sigma":Sigma,"V":Vh.T,"Vh":Vh,"s":s.reshape(1,-1),
      "Gram":A.T@A,"left_Gram":A@A.T,"UtU":U.T@U,"VtV":Vh@Vh.T,
      "reconstructed":U@Sigma@Vh,"rank":np.array([k]),"r":np.array([r]),"cutoff":np.array([cutoff]),
      "Ar":Ar,"residual":residual,"energy":np.array([energy]),
      "error2":np.array([np.sum(residual**2)]),"retained2":np.array([np.sum(Ar**2)]),
      "errors2":errors.reshape(1,-1),"tail2":tails.reshape(1,-1),
      "Z":Ur.T@A,"Ur":Ur,"Vr":Vh[:r,:].T,"P_selected":Ur@Ur.T,
      "Pcol":U[:,:k]@U[:,:k].T,"pseudoinverse":Ap,
      "left_projection":A@Ap,"right_projection":Ap@A,
      "compact_U":U[:,:k],"compact_Sigma":np.diag(s[:k]),"compact_Vh":Vh[:k,:],
      "part_inner":np.array([[np.sum(x*y) for y in parts] for x in parts]),
      "storage":np.array([m*n,r*(m+n+1),r*(m+n+1)/(m*n)]),
      "relative_errors":np.sqrt(errors/energy).reshape(1,-1) if energy else np.zeros((1,p+1))}
    for i,z in enumerate(parts,1):values["part_"+str(i)]=z
    for j in range(p+1):values["rank_"+str(j)]=(U[:,:j]*s[:j])@Vh[:j,:]
    return values

def geometry(sigma1=3.,sigma2=1.,input_angle=35.,output_angle=-20.,points=181):
    if not np.isfinite([sigma1,sigma2,input_angle,output_angle]).all() or not sigma1>=sigma2>=0:raise ValueError("Use finite sigma1 >= sigma2 >= 0.")
    def rotation(degrees):
        t=np.deg2rad(degrees);return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    U=rotation(output_angle);V=rotation(input_angle);S=np.diag([sigma1,sigma2])
    t=np.linspace(0,2*np.pi,int(points));circle=np.vstack((np.cos(t),np.sin(t)))
    rotated=V.T@circle;stretched=S@rotated;output=U@stretched
    return {"U":U,"V":V,"Sigma":S,"A":U@S@V.T,"circle":circle,"rotated":rotated,"stretched":stretched,"output":output,"s":np.array([[sigma1,sigma2]])}

def triplets(A,permutation=None,signs=None):
    d=analyze(A,1);p=min(d["A"].shape)
    permutation=list(reversed(range(p))) if permutation is None else list(permutation)
    signs=np.asarray([-1]+[1]*(p-1) if signs is None else signs,dtype=float)
    if sorted(permutation)!=list(range(p)) or signs.shape!=(p,) or not np.all(np.isin(signs,[-1,1])):raise ValueError("Use a permutation of all indices and one ±1 sign per triplet.")
    U=d["U"][:,:p];s=d["s"].ravel();Vh=d["Vh"][:p,:]
    Up=U[:,permutation]*signs;sp_=s[permutation];Vp=Vh[permutation,:]*signs[:,None]
    return {"A":d["A"],"U_original":U,"s_original":s.reshape(1,-1),"Vh_original":Vh,
      "U_changed":Up,"s_changed":sp_.reshape(1,-1),"Vh_changed":Vp,
      "reconstructed":(Up*sp_)@Vp,"sigma_only_changed":(U*sp_)@Vh,
      "permutation":np.array(permutation),"signs":signs}

def projection(A,r,x):
    d=analyze(A,r);x=np.asarray(x,dtype=float).reshape(-1,1)
    if x.shape[0]!=d["A"].shape[0]:raise ValueError("x needs one entry per row of A.")
    d.update({"x":x,"x_coordinates":d["Ur"].T@x,"x_projection":d["P_selected"]@x,
      "x_residual":x-d["P_selected"]@x})
    return d

def repeated_rotation(angle=35.,scale=2.):
    if not np.isfinite([angle,scale]).all() or scale<0:raise ValueError("Use a finite angle and nonnegative scale.")
    t=np.deg2rad(angle);Q=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    A=scale*np.eye(2);B=scale*np.outer(Q[:,0],Q[:,0])
    return {"A":A,"Q":Q,"B":B,"residual":A-B,"error2":np.array([np.sum((A-B)**2)]),"factor_reconstruction":Q@(scale*np.eye(2))@Q.T}

def image_matrix(height=48,width=64,seed=55,noise=4.):
    if height<4 or width<4 or not np.isfinite(noise) or noise<0:raise ValueError("Image dimensions must be at least 4 and noise nonnegative.")
    yy,xx=np.mgrid[0:height,0:width];x=xx/max(width-1,1);y=yy/max(height-1,1)
    rng=np.random.default_rng(seed)
    A=35+55*x+30*y+100*np.exp(-((x-.38)**2/.025+(y-.42)**2/.075))
    A+=45*((x>.62)&(x<.82)&(y>.2)&(y<.75))+14*np.sin(6*np.pi*x)*np.cos(4*np.pi*y)
    return np.clip(A+noise*rng.standard_normal((height,width)),0,255)

def storage(height=256,width=256,ranks=(1,5,10,20,50,100,256)):
    if height<=0 or width<=0:raise ValueError("Image dimensions must be positive.")
    r=np.asarray(ranks,dtype=float)
    if np.any(r<0) or np.any(r>min(height,width)) or np.any(r!=np.floor(r)):raise ValueError("Each rank must be an allowed nonnegative integer.")
    counts=r*(height+width+1)
    return {"ranks":r,"counts":counts,"original":np.array([height*width]),"ratios":counts/(height*width),"threshold":np.array([height*width/(height+width+1)])}

def reduction(A,r=2,center=True):
    A=matrix_input(A);mean=A.mean(axis=1,keepdims=True) if center else np.zeros((A.shape[0],1))
    X=A-mean;d=analyze(X,r);d["data_original"]=A;d["mean"]=mean
    d["coordinates"]=d["Ur"].T@X;d["reconstruction"]=d["Ur"]@d["coordinates"]+mean
    d["data_residual"]=A-d["reconstruction"]
    return d

def least_squares(A,b,relative_cutoff=1e-12,keep=None):
    d=analyze(A,min(np.asarray(A).shape),relative_cutoff);A=d["A"];b=np.asarray(b,dtype=float).reshape(-1,1)
    if b.shape[0]!=A.shape[0]:raise ValueError("b needs one entry per row of A.")
    s=d["s"].ravel();p=s.size
    if keep is not None and (not isinstance(keep,(int,np.integer)) or not 0<=keep<=p):raise ValueError("keep must be an integer between 0 and min(m,n).")
    active=s>d["cutoff"][0]
    if keep is not None:active[np.arange(p)>=keep]=False
    inv=np.zeros(p);inv[active]=1/s[active]
    Ap=(d["Vh"][:p].T*inv)@d["U"][:,:p].T;x=Ap@b;fit=A@x
    d.update({"b":b,"effective_pseudoinverse":Ap,"x":x,"fitted":fit,"fit_residual":b-fit,"normal_residual":A.T@(b-fit),"reciprocal_s":inv.reshape(1,-1),"x_norm":np.array([np.linalg.norm(x)])})
    return d

def data_cloud(seed=55,count=12):
    rng=np.random.default_rng(seed);latent=rng.normal(size=(2,count))
    basis=np.array([[1.,0.],[0.,1.],[1.,1.]])
    return basis@latent+np.array([[5.],[-2.],[3.]])+0.12*rng.normal(size=(3,count))

def build(output,seed=55,fresh_count=8):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);st=Store();cases=[]
    def save(name,kind,parameters,values,exact=False):
        st.put(name,values,exact);cases.append({"name":name,"kind":kind,"parameters":parameters,"exact":exact})
    for name,args in exact_presets().items():
        vals=exact_case(*args);save(name,"exact_svd",{"A":str(args[0]),"r":args[4]},vals,True)
    main=np.array([[1.,-2.],[1.,0.],[0.,1.]])
    save("geometry","geometry",{"sigma1":3,"sigma2":1,"input_angle":35,"output_angle":-20},geometry())
    save("triplets","triplets",{"A":main.tolist(),"permutation":[1,0],"signs":[-1,1]},triplets(main))
    save("projection","projection",{"A":main.tolist(),"r":1,"x":[1,3,4]},projection(main,1,[1,3,4]))
    save("repeat_rot","repeated_rotation",{"angle":35,"scale":2},repeated_rotation())
    save("storage","storage",{"height":256,"width":256,"ranks":[1,5,10,20,50,100,256]},storage())
    im=image_matrix(seed=seed);save("bigimage","analyze",{"generated":"image_matrix","height":48,"width":64,"seed":seed,"noise":4,"r":8},analyze(im,8))
    cloud=data_cloud(seed)
    save("cloud_centered","reduction",{"A":cloud.tolist(),"r":2,"center":True},reduction(cloud,2,True))
    save("cloud_raw","reduction",{"A":cloud.tolist(),"r":2,"center":False},reduction(cloud,2,False))
    save("ls","least_squares",{"A":main.tolist(),"b":[1,3,4],"relative_cutoff":1e-12},least_squares(main,[1,3,4]))
    small=np.diag([1.,1e-6,0.]);b=[1.,1.,0.]
    save("ill_full","least_squares",{"A":small.tolist(),"b":b,"relative_cutoff":1e-12},least_squares(small,b))
    save("ill_truncated","least_squares",{"A":small.tolist(),"b":b,"relative_cutoff":1e-12,"keep":1},least_squares(small,b,keep=1))
    rng=np.random.default_rng(seed)
    for i in range(fresh_count):
        m,n=[(3,2),(2,4),(4,3),(3,3)][i%4];A=rng.integers(-4,5,(m,n)).astype(float);r=min(1+i%3,min(m,n))
        save(f"fresh{i+1}","analyze",{"A":A.tolist(),"r":r},analyze(A,r))
    checks=[]
    for case in cases:
        p=case["name"]+"_";a=st.arrays
        if p+"errors2" in a:
            err=float(np.max(np.abs(a[p+"errors2"]-a[p+"tail2"])))
            checks.append({"name":p+"error_tail","max_absolute_difference":err})
            assert np.allclose(a[p+"errors2"],a[p+"tail2"],rtol=2e-10,atol=2e-8)
        if p+"reconstructed" in a:
            err=float(np.linalg.norm(a[p+"reconstructed"]-a[p+"A"]))
            checks.append({"name":p+"reconstruction","norm":err})
            assert np.allclose(a[p+"reconstructed"],a[p+"A"],rtol=2e-10,atol=2e-10)
    np.savez_compressed(output/"arrays.npz",**st.arrays)
    report={"status":"passed","seed":seed,"fresh_cases":fresh_count,"cases":cases,"exact_arrays":st.exact,"float_keys":st.float_keys,"checks":checks,"array_count":len(st.arrays),"saved_values":sum(x.size for x in st.arrays.values()),"training_updates":0}
    (output/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report,st.arrays

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",default="experiments/output/singular-value-decomposition-2016/main");parser.add_argument("--seed",type=int,default=55)
    args=parser.parse_args();report,_=build(args.output,args.seed)
    print(json.dumps({k:report[k] for k in ["status","seed","fresh_cases","array_count","saved_values","training_updates"]}))
