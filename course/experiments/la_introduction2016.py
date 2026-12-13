"""Linear Algebra 2016 introduction: exact small examples and editable numerical experiments."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import sympy as sp

LESSON = "linear-algebra-introduction-2016"

def number(x):
    if isinstance(x, sp.Basic):
        return x
    if isinstance(x, (int, np.integer)):
        return sp.Integer(int(x))
    return sp.Rational(str(x))

def matrix(values):
    a = sp.Matrix(values)
    return a.applyfunc(number)

def column(values):
    a = matrix(values)
    if a.cols != 1:
        if a.rows == 1:
            a = a.T
        else:
            raise ValueError("向量請輸入一維串列或單欄。")
    return a

def scalar(a):
    return float(sp.N(a, 17))

class Packet:
    def __init__(self, label, **info):
        self.data = {"label": label, "arrays": {}, "exact": {}, "info": info}
    def add(self, name, value, exact=True):
        if isinstance(value, sp.MatrixBase):
            a = value
        elif isinstance(value, sp.Basic) or np.isscalar(value):
            a = sp.Matrix([[value]])
        else:
            a = sp.Matrix(value)
        self.data["arrays"][name] = [[scalar(a[i, j]) for j in range(a.cols)] for i in range(a.rows)]
        if exact:
            self.data["exact"][name] = [[str(sp.simplify(a[i, j])) for j in range(a.cols)] for i in range(a.rows)]
        return self
    def floats(self, name, value):
        a = np.asarray(value, dtype=float)
        if a.ndim == 0:
            a = a.reshape(1, 1)
        elif a.ndim == 1:
            a = a.reshape(-1, 1)
        if a.ndim != 2 or not np.all(np.isfinite(a)):
            raise ValueError("數據必須是有限的二維陣列。")
        self.data["arrays"][name] = a.tolist()
        return self
    def done(self):
        return self.data

def analyze(A, b):
    A, b = matrix(A), column(b)
    if A.rows != b.rows:
        raise ValueError("A 的列數必須等於 b 的長度。")
    aug = A.row_join(b)
    rank, aug_rank = A.rank(), aug.rank()
    kind = "inconsistent" if rank != aug_rank else ("unique" if rank == A.cols else "infinite")
    rref, pivots = aug.rref()
    p = Packet("方程式的解", kind=kind, rank=int(rank), augmented_rank=int(aug_rank),
               nullity=int(A.cols-rank), rows=A.rows, cols=A.cols, pivot_columns=list(pivots))
    p.add("A", A).add("b", b).add("augmented", aug).add("rref", rref)
    null = A.nullspace()
    N = sp.Matrix.hstack(*null) if null else sp.zeros(A.cols, 0)
    p.add("null_basis", N).add("null_residual", A*N)
    if kind != "inconsistent":
        xp = sp.zeros(A.cols, 1)
        for row, pivot in enumerate(pivots):
            if pivot < A.cols:
                xp[pivot] = rref[row, A.cols]
        p.add("particular", xp).add("particular_residual", A*xp-b)
    return p.done()

def original_elimination():
    A = matrix([[2,3,5],[3,1,-1],[-2,1,1]])
    b = column([5,2,1])
    M = A.row_join(b)
    p = Packet("原課三條方程式的消去", operations=["原式","R2 ← 2R2","R2 ← R2 − 3R1",
                  "R3 ← R3 + R1","R3 ← 7R3","R3 ← R3 + 4R2"])
    p.add("step_0",M)
    M[1,:] = 2*M[1,:]; p.add("step_1",M)
    M[1,:] = M[1,:]-3*M[0,:]; p.add("step_2",M)
    M[2,:] = M[2,:]+M[0,:]; p.add("step_3",M)
    M[2,:] = 7*M[2,:]; p.add("step_4",M)
    M[2,:] = M[2,:]+4*M[1,:]; p.add("step_5",M)
    x = A.inv()*b
    p.add("x",x).add("Ax",A*x).add("back_substitution_residual",M[:,:3]*x-M[:,3])
    return p.done()

def basis(A, x):
    A,x = matrix(A),column(x)
    if A.cols != x.rows:
        raise ValueError("x 的長度必須等於 A 的欄數。")
    contributions = A*sp.diag(*x)
    p = Packet("各欄的加權和", rows=A.rows, cols=A.cols)
    p.add("A",A).add("x",x).add("basis_inputs",sp.eye(A.cols))
    p.add("basis_outputs",A).add("contributions",contributions).add("output",A*x)
    p.add("sum_residual",contributions*sp.ones(A.cols,1)-A*x)
    return p.done()

def superposition(A, u, v, alpha=2, beta=-1):
    A,u,v = matrix(A),column(u),column(v)
    alpha,beta=number(alpha),number(beta)
    if u.rows != A.cols or v.rows != A.cols:
        raise ValueError("u、v 的長度必須等於 A 的欄數。")
    left=A*(alpha*u+beta*v); right=alpha*(A*u)+beta*(A*v)
    p=Packet("線性組合的兩條計算路徑")
    for name,value in [("A",A),("u",u),("v",v),("alpha",alpha),("beta",beta),
        ("Au",A*u),("Av",A*v),("input",alpha*u+beta*v),("left",left),("right",right),("difference",left-right)]:
        p.add(name,value)
    return p.done()

def model_checks(u=1, v=1, k=2, gain=2, bias=3):
    u,v,k,gain,bias=map(number,[u,v,k,gain,bias])
    p=Packet("倍數與相加的實際檢查", models=["gain*x","x^2","gain*x+bias"])
    p.add("parameters",sp.Matrix([[u,v,k,gain,bias]]))
    funcs=[lambda x:gain*x,lambda x:x*x,lambda x:gain*x+bias]
    zero=[]; scale=[]; add=[]
    for f in funcs:
        zero.append([f(0)])
        scale.append([f(k*u),k*f(u),f(k*u)-k*f(u)])
        add.append([f(u+v),f(u)+f(v),f(u+v)-f(u)-f(v)])
    p.add("zero_output",zero).add("scaling",scale).add("addition",add)
    return p.done()

def recover_matrix(B, Y, x):
    B,Y,x=matrix(B),matrix(Y),column(x)
    if B.rows != B.cols or B.det()==0:
        raise ValueError("B 的欄必須是一組基底：B 為可逆方陣。")
    if Y.cols!=B.cols or x.rows!=B.rows:
        raise ValueError("Y 欄數與 x 長度須配合 B。")
    A=Y*B.inv(); c=B.inv()*x
    p=Packet("從另一組基底的回應找回矩陣")
    for name,val in [("B",B),("Y",Y),("x",x),("coordinates",c),("A",A),
                     ("output",A*x),("output_by_basis",Y*c),("basis_residual",A*B-Y)]:
        p.add(name,val)
    return p.done()

def nonlinear_probe(x=1, y=1):
    x,y=number(x),number(y)
    p=Packet("只量兩個基底，平方交互項仍可藏起來")
    E=sp.eye(2); basis_outputs=matrix([[1,0],[0,1],[0,0]])
    actual=column([x,y,x*y]); predicted=basis_outputs*column([x,y])
    p.add("basis_inputs",E).add("basis_outputs",basis_outputs).add("input",[x,y])
    p.add("actual",actual).add("linear_prediction",predicted).add("difference",actual-predicted)
    return p.done()

def least_squares(A, b):
    A,b=matrix(A),column(b)
    if A.rows!=b.rows:
        raise ValueError("A 的列數必須等於 b 的長度。")
    x=A.pinv()*b; fitted=A*x; residual=b-fitted
    p=Packet("最小平方解", rank=int(A.rank()), minimizer_unique=bool(A.rank()==A.cols))
    for name,value in [("A",A),("b",b),("x_hat",x),("fitted",fitted),("residual",residual),
                      ("normal_residual",A.T*residual),("squared_error",(residual.T*residual)[0])]:
        p.add(name,value)
    return p.done()

def near_singular(epsilon="1/100", delta="1/1000"):
    epsilon,delta=number(epsilon),number(delta)
    if epsilon==0:
        raise ValueError("此實驗請使用非零 epsilon；epsilon=0 可改用 analyze 看無窮多解。")
    A=matrix([[1,1],[1,1+epsilon]]); truth=column([1,1]); b=A*truth
    noise=column([0,delta]); perturbed=A.inv()*(b+noise)
    p=Packet("兩條線幾乎平行時", epsilon=str(epsilon), delta=str(delta))
    for name,val in [("A",A),("truth",truth),("b",b),("noise",noise),("perturbed_b",b+noise),
                     ("perturbed_solution",perturbed),("solution_change",perturbed-truth),
                     ("residual",A*perturbed-b-noise)]:
        p.add(name,val)
    return p.done()

def divider(R1=1,R2=2,inputs=(3,6,-3)):
    R1,R2=number(R1),number(R2)
    if R1<=0 or R2<=0:
        raise ValueError("電阻值須為正。")
    inputs=column(inputs); gain=R2/(R1+R2)
    p=Packet("固定電阻分壓")
    p.add("resistors",[R1,R2]).add("gain",gain).add("inputs",inputs).add("outputs",gain*inputs)
    p.add("currents",inputs/(R1+R2)).add("voltage_residual",inputs-inputs/(R1+R2)*(R1+R2))
    return p.done()

def resistor_network(Rg1=2,Rg2=6,Rlink=3,injections=(1,0)):
    Rg1,Rg2,Rlink=map(number,[Rg1,Rg2,Rlink])
    if min(Rg1,Rg2,Rlink)<=0:
        raise ValueError("三個電阻值都須為正。")
    i=column(injections)
    if i.rows!=2: raise ValueError("此電路有兩個節點，請給兩個注入電流。")
    G=matrix([[1/Rg1+1/Rlink,-1/Rlink],[-1/Rlink,1/Rg2+1/Rlink]])
    v=G.inv()*i
    currents=column([v[0]/Rg1,v[1]/Rg2,(v[0]-v[1])/Rlink])
    balances=column([currents[0]+currents[2],currents[1]-currents[2]])
    p=Packet("兩節點的電流平衡")
    for name,value in [("resistors",[Rg1,Rg2,Rlink]),("G",G),("injections",i),("voltages",v),
                     ("branch_currents",currents),("balances",balances),("balance_residual",balances-i)]:
        p.add(name,value)
    return p.done()

def channel(A=((1,"1/2"),(0,1)), message=(2,-1), noise=(0,0)):
    A,x,e=matrix(A),column(message),column(noise)
    if A.rows!=A.cols or A.det()==0:
        raise ValueError("這個解碼實驗使用可逆方陣 A。")
    if A.cols!=x.rows or A.rows!=e.rows:
        raise ValueError("訊息、雜訊的長度須配合 A。")
    received=A*x; recovered=A.inv()*(received+e)
    p=Packet("通道、接收與解碼")
    for name,value in [("A",A),("inverse",A.inv()),("message",x),("noise",e),("received",received),
                      ("noisy_received",received+e),("recovered",recovered),("recovery_error",recovered-x),
                      ("noise_response",A.inv()*e)]:
        p.add(name,value)
    return p.done()

def convolution(h=(1,"1/2"), x=(1,2,-1)):
    h,x=column(h),column(x)
    if not h.rows or not x.rows: raise ValueError("h 與 x 至少各有一個數值。")
    H=sp.zeros(h.rows+x.rows-1,x.rows)
    for i in range(H.rows):
        for j in range(H.cols):
            if 0<=i-j<h.rows: H[i,j]=h[i-j]
    p=Packet("零延伸的有限卷積", input_length=x.rows, impulse_length=h.rows, output_length=H.rows)
    p.add("h",h).add("x",x).add("H",H).add("output",H*x)
    return p.done()

def time_varying(x=(1,2,-1,0), delay=1):
    x=column(x); n=x.rows
    if not isinstance(delay,(int,np.integer)) or delay<0 or delay>=n:
        raise ValueError("delay 請用 0 到長度減 1 的整數。")
    D=sp.zeros(n,n)
    for i in range(delay,n): D[i,i-delay]=1
    T=sp.diag(*range(n))
    p=Packet("線性而隨時間改變的增益", delay=int(delay))
    for name,value in [("x",x),("time",list(range(n))),("T",T),("D",D),("output",T*x),
                     ("delayed_input",D*x),("apply_after_delay",T*D*x),
                     ("delay_after_apply",D*T*x),("difference",T*D*x-D*T*x)]:
        p.add(name,value)
    return p.done()

def prediction(x=(1,2,3), y=(2,3,5), new_x=(0,4)):
    x,y,new_x=column(x),column(y),column(new_x)
    if x.rows!=y.rows or x.rows<2:
        raise ValueError("x、y 要等長，且至少有兩筆資料。")
    X=x.row_join(sp.ones(x.rows,1))
    if X.rank()<2: raise ValueError("至少要有兩個不同的 x，才能唯一估計斜率與截距。")
    theta=(X.T*X).inv()*X.T*y; fitted=X*theta; residual=y-fitted
    newX=new_x.row_join(sp.ones(new_x.rows,1))
    p=Packet("小型教學資料的仿射擬合", parameters=["slope","intercept"])
    for name,value in [("x",x),("y",y),("X",X),("theta",theta),("fitted",fitted),
                     ("residual",residual),("normal_residual",X.T*residual),
                     ("squared_error",(residual.T*residual)[0]),("new_x",new_x),("prediction",newX*theta)]:
        p.add(name,value)
    return p.done()

def direction_filter(direction=(1,1),x=(5,1),gain_parallel=1,gain_perpendicular=0):
    u,x=column(direction),column(x)
    a,b=number(gain_parallel),number(gain_perpendicular)
    if u.rows!=2 or x.rows!=2 or u.dot(u)==0:
        raise ValueError("此圖使用二維向量，保留方向須非零。")
    P=u*u.T/u.dot(u); Q=sp.eye(2)-P; A=a*P+b*Q
    p=Packet("沿兩個正交方向分別調整增益")
    for name,value in [("direction",u),("x",x),("gains",[a,b]),("P",P),("Q",Q),("A",A),
                     ("parallel",P*x),("perpendicular",Q*x),("output",A*x),("twice",A*A*x),
                     ("projector_residual",P*P-P),("orthogonality",(P*x).dot(Q*x)),
                     ("parallel_eigen_residual",A*u-a*u),("perpendicular_direction",[-u[1],u[0]])]:
        p.add(name,value)
    return p.done()

def svd_image(M=((3,1),(1,3)), rank=1):
    M=matrix(M)
    if not isinstance(rank,(int,np.integer)) or not 0<=rank<=min(M.rows,M.cols):
        raise ValueError("rank 請用 0 到較小邊長的整數。")
    A=np.array(M.tolist(),dtype=float)
    U,s,Vt=np.linalg.svd(A,full_matrices=False)
    reconstructed=(U[:,:rank]*s[:rank])@Vt[:rank]
    residual=A-reconstructed
    p=Packet("矩陣的秩 r 重建", rank=int(rank), rows=M.rows, cols=M.cols,
             original_numbers=M.rows*M.cols, factor_numbers=int(rank*(M.rows+M.cols+1)))
    p.add("A",M)
    for name,value in [("U",U),("singular_values",s),("Vt",Vt),("reconstructed",reconstructed),
                     ("residual",residual),("squared_error",np.sum(residual**2)),
                     ("tail_squared_error",np.sum(s[rank:]**2)),
                     ("full_reconstruction_residual",(U*s)@Vt-A)]:
        p.floats(name,value)
    return p.done()

def synthetic_image(height=24,width=32,seed=60,noise=0.03,ranks=(1,3,6,12)):
    if not isinstance(height,(int,np.integer)) or not isinstance(width,(int,np.integer)) or min(height,width)<2:
        raise ValueError("影像的兩邊至少都是 2 個像素。")
    if noise<0: raise ValueError("noise 須為非負數。")
    ranks=list(ranks)
    if not ranks or any(not isinstance(r,(int,np.integer)) or not 0<=r<=min(height,width) for r in ranks):
        raise ValueError("每個 rank 須是 0 到較小邊長的整數。")
    xx,yy=np.meshgrid(np.linspace(-1,1,width),np.linspace(-1,1,height))
    clean=(0.15+0.18*(xx+1)/2+0.22*(yy+1)/2+
           0.30*((xx>-0.65)&(xx<-0.15)&(yy>-0.6)&(yy<0.55))+
           0.28*((xx-0.45)**2+(yy+0.10)**2<0.28**2)+
           0.08*np.sin(5*xx+3*yy))
    rng=np.random.default_rng(seed)
    noisy=clean+float(noise)*rng.normal(size=(height,width))
    A=np.clip(noisy,0,1)
    U,s,Vt=np.linalg.svd(A,full_matrices=False)
    p=Packet("明確數值生成的灰階圖", seed=int(seed), noise=float(noise), height=int(height),width=int(width),
             ranks=[int(r) for r in ranks], display_limits=[0,1],
             formula="clip(0.15+0.18*(x+1)/2+0.22*(y+1)/2+0.30*rectangle+0.28*circle+0.08*sin(5*x+3*y)+noise*normal,0,1)")
    p.floats("grid_x",xx).floats("grid_y",yy).floats("clean",clean).floats("preclip",noisy).floats("A",A)
    p.floats("U",U).floats("singular_values",s).floats("Vt",Vt)
    errors=[]; counts=[]
    for r in range(min(height,width)+1):
        rec=(U[:,:r]*s[:r])@Vt[:r]
        errors.append([r,float(np.sum((A-rec)**2)),float(np.sum(s[r:]**2))])
        counts.append([r,height*width,r*(height+width+1)])
        if r in ranks: p.floats("rank_"+str(r),rec)
    p.floats("errors",errors).floats("counts",counts)
    return p.done()

def storage(m=500,n=500,ranks=(10,20,50,100)):
    if not isinstance(m,(int,np.integer)) or not isinstance(n,(int,np.integer)) or min(m,n)<1:
        raise ValueError("m、n 須為正整數。")
    ranks=list(ranks)
    if not ranks or any(not isinstance(r,(int,np.integer)) or not 0<=r<=min(m,n) for r in ranks):
        raise ValueError("r 須是 0 到較小邊長的整數。")
    counts=[]; ratios=[]
    for r in ranks:
        uv=r*(m+n); full=r*(m+n+1)
        counts.append([r,m*n,uv,full])
        ratios.append({"rank":int(r),"without_sigma":float(m*n/uv) if uv else "∞",
                       "with_sigma":float(m*n/full) if full else "∞"})
    p=Packet("相同精度下要存幾個數字",m=int(m),n=int(n),columns=["rank","original","U_and_V","U_sigma_V"],
             ratios=ratios,break_even_rank=float(m*n/(m+n+1)))
    p.add("counts",counts)
    return p.done()

def build(seed=60,out=None):
    A=[[2,3,5],[3,1,-1],[-2,1,1]]; b=[5,2,1]
    cases={
        "equations":analyze(A,b),
        "elimination":original_elimination(),
        "basis_original":basis(A,["3/13","18/13","1/13"]),
        "rectangular":basis([[2,-1],[1,3],[0,1]],[2,-1]),
        "unique":analyze([[1,1],[1,-1]],[3,1]),
        "infinite":analyze([[1,1],[2,2]],[3,6]),
        "inconsistent":analyze([[1,1],[2,2]],[3,7]),
        "least_squares":least_squares([[1,0],[0,1],[1,1]],[1,2,4]),
        "sum_difference":superposition([[1,1],[1,-1]],[2,1],[-1,3],3,1),
        "model_checks":model_checks(),
        "basis_recovery":recover_matrix([[1,1],[1,-1]],[[1,3],[4,-2],[1,-1]],[2,-1]),
        "nonlinear_probe":nonlinear_probe(),
        "divider":divider(),
        "resistor_network":resistor_network(),
        "channel":channel(),
        "convolution":convolution(),
        "time_varying":time_varying(),
        "prediction":prediction(),
        "filter":direction_filter(),
        "toy_svd":svd_image(),
        "image":synthetic_image(seed=seed),
        "storage":storage(),
        "tiny_storage":storage(2,2,[1]),
        "near_singular":near_singular(),
    }
    rng=np.random.default_rng(seed)
    fresh={}
    for k in range(8):
        n=2+(k%2)
        if k<2:
            while True:
                A=matrix(rng.integers(-4,5,size=(n,n)).tolist())
                if A.det()!=0: break
            x=column(rng.integers(-3,4,size=n).tolist()); fresh[f"fresh_{k+1}"]=analyze(A,A*x)
        elif k<6:
            a=column(rng.integers(1,5,size=n+1).tolist())
            c=matrix([rng.integers(1,5,size=n).tolist()])
            A=a*c; b=2*a
            if k>=4: b[0]+=1
            fresh[f"fresh_{k+1}"]=analyze(A,b)
        else:
            while True:
                A=matrix(rng.integers(-4,5,size=(n+2,n)).tolist())
                if A.rank()==n: break
            b=column(rng.integers(-5,6,size=n+2).tolist())
            fresh[f"fresh_{k+1}"]=least_squares(A,b)
    document={"lesson":LESSON,"seed":int(seed),"cases":cases,"fresh":fresh}
    if out:
        path=Path(out); path.mkdir(parents=True,exist_ok=True)
        (path/"calculations.json").write_text(json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    return document

def counts(document):
    packets=list(document.get("cases",{}).values())+list(document.get("fresh",{}).values())
    return {"packets":len(packets),"arrays":sum(len(p["arrays"]) for p in packets),
            "numeric_values":sum(sum(len(row) for row in a) for p in packets for a in p["arrays"].values()),
            "exact_arrays":sum(len(p["exact"]) for p in packets),
            "fresh_cases":len(document.get("fresh",{}))}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=60)
    parser.add_argument("--out",default="experiments/output/linear-algebra-introduction-2016/main")
    args=parser.parse_args()
    result=build(args.seed,args.out)
    print(json.dumps({"status":"completed","output":str(Path(args.out)/"calculations.json"),**counts(result)},ensure_ascii=False))
