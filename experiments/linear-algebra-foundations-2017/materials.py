"""Build the editable teaching notebook."""
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parent
def build():
    cells=[]
    def md(s):cells.append(nbformat.v4.new_markdown_cell(s.strip()))
    def code(s,tag=None):
        c=nbformat.v4.new_code_cell(s.strip())
        if tag:c.metadata["tags"]=[tag]
        cells.append(c)
    md(r"""
# 線性代數：從一層神經網路算到 PCA

這本 Notebook 對照 2017 Fall foundations 的三份閱讀。所有矩陣與資料都在程式裡建立，從上到下執行即可重算圖與結果。

路線是：形狀與乘法 → 解方程與投影 → norm / trace / determinant → eigen / SVD / pseudoinverse → 微分 → gradient descent → PCA。

- [Deep Learning，第 2 章，原書頁 29–50](https://www.deeplearningbook.org/contents/linear_algebra.html)
- [Goodfellow 線代投影片，23 頁](https://www.deeplearningbook.org/slides/02_linear_algebra.pdf)
- [Kolter / Do，CS229 線代複習，26 頁](https://cs229.stanford.edu/section/cs229-linalg.pdf)

數學索引從 1 開始，NumPy 索引從 0 開始。本文用 row=列、column=欄。
""")
    code("""
from pathlib import Path
import sys, json
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown
from core import DEFAULT_CONFIG, compute_examples, save_results, finite_gradient, cofactor_matrix, svd_pseudoinverse, pca_fit
from make_figures import make_figures
np.set_printoptions(precision=6, suppress=True)
print("Python", sys.version.split()[0], "NumPy", np.__version__)
""")
    md("""
## 先改這一格

`pca_shift` 改四個點的整體平移；`rank_rcond` 改小奇異值截斷；`ridge_alpha` 改連續抑制；`fd_eps` 改差分步長；`gd_lr` 與 `gd_steps` 改二次式更新。`seed` 用於最後 120 點的延伸例，前面的手算矩陣固定。

這個二次式的穩定步長區間是 **0 < gd_lr < 1/3**。先試 0.1、0.15、0.3，再看兩個本徵方向的縮小倍率。
""")
    code("""
CONFIG = DEFAULT_CONFIG.copy()
CONFIG.update({
    "seed": 20170918,
    "pca_shift": [10.0, 0.0],
    "rank_rcond": 1e-12,
    "ridge_alpha": 1e-4,
    "fd_eps": 1e-6,
    "gd_lr": 0.15,
    "gd_steps": 20,
})
RUN_NAME = "notebook"
print(json.dumps(CONFIG, indent=2))
""","parameters")
    code("""
OUT = Path("outputs") / RUN_NAME
OUT.mkdir(parents=True, exist_ok=True)
R = compute_examples(CONFIG)
save_results(R, OUT / "results.json")
manifest = make_figures(R, OUT / "figures")
def show(name):
    display(Image(filename=str(OUT / "figures" / (name + ".png"))))
def maxdiff(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
print("Numerical sections:", list(R))
print("Generated figures:", len(manifest), "Output:", OUT)
""")
    md(r"""
## 1. 每個軸代表什麼？

兩筆資料、每筆三個特徵，通過 3→2 的線性層。把 bias 寫成 `(2,)`，沿最後的輸出軸相加；寫成 `(2,1)` 則改成每列加一個數。這個小例子兩種形狀都能廣播，請對照結果。
""")
    code("""
X = np.array([[1.,2.,0.],[0.,1.,3.]])
W = np.array([[1.,-1.],[2.,0.],[0.,1.]])
b = np.array([.5,-.5])
print("Shapes:", X.shape, W.shape, b.shape)
print("XW =\\n", X @ W)
print("Add one bias per output:\\n", X @ W + b)
print("Add one value per row:\\n", X @ W + b[:,None])
print("A 1-D array and its transpose:", b.shape, b.T.shape)
print("Explicit row / column:", b[None,:].shape, b[:,None].shape)
""")
    md(r"""
## 2. 同一個 AB，四種拆法

每一格、每一欄、每一列，以及外積相加，都計算同一個乘積。下面把每個中間特徵 j 的外積留下，看看結果的 5 從哪裡來。
""")
    code("""
A = np.array([[1.,2.,0.],[-1.,3.,1.]])
B = np.array([[2.,0.],[1.,-1.],[4.,2.]])
terms = np.array([np.outer(A[:,j], B[j,:]) for j in range(3)])
print("AB =\\n", A @ B)
print("Each row:\\n", np.stack([A[i,:] @ B for i in range(2)]))
print("Each column:\\n", np.column_stack([A @ B[:,j] for j in range(2)]))
print("Outer terms:\\n", terms)
print("Outer sum:\\n", terms.sum(axis=0))
show("outer-product-sum")
""")
    md(r"""
## 3. 換順序與換括號

順序可改答案；結合律保持乘法順序，只改括號。100×2、2×100、100×2 的普通矩陣乘法，用純量乘法次數比較兩種括號。
""")
    code("""
S=np.array([[1.,2.],[0.,1.]])
T=np.diag([2.,1.])
print("ST =\\n", S@T, "\\nTS =\\n", T@S, "\\nHadamard =\\n", S*T)
print("Scalar multiplication counts:", R["products"]["associative_scalar_multiplications"])
print("x dot y =", np.array([1.,-2.,3.]) @ np.array([4.,0.,1.]))
print("Outer u v^T =\\n", np.outer([1,2],[3,4,5]))
""")
    md(r"""
## 4. 欄向量、span 與獨立性

CS229 原例的第三欄等於 −2 倍第一欄加第二欄。另一個反例則讓最後一欄在前面的 span 外，但前兩欄已經相依；因此判斷整組時要找非全零係數的線性組合。
""")
    code("""
M=np.array([[1.,4.,2.],[2.,1.,-3.],[3.,5.,-1.]])
print("Original dependence:", M @ np.array([2.,-1.,1.]), "rank", np.linalg.matrix_rank(M))
N=np.array([[1.,2.,0.],[0.,0.,1.]])
print("Last outside, whole set dependent:", N @ np.array([2.,-1.,0.]), "rank", np.linalg.matrix_rank(N))
show("column-combination")
show("solution-cases")
""")
    md(r"""
## 5. 原閱讀講義的兩條方程

解 \(4x_1-5x_2=-13\)、\(-2x_1+3x_2=9\)，預期得到 (3,5)。把答案乘回 A，檢查兩條限制。
""")
    code("""
A0=np.array([[4.,-5.],[-2.,3.]])
b0=np.array([-13.,9.])
x0=np.linalg.solve(A0,b0)
print("solution:",x0,"A x:",A0@x0,"residual:",A0@x0-b0)
print("inverse:\\n",np.linalg.inv(A0),"det:",np.linalg.det(A0))
""")
    md(r"""
## 6. 三條方程、兩個未知數

把最後一個 b 從 3 改成 4，系統不相容。Least squares 的殘差平方和為 1/3，並滿足 Aᵀr=0。P 把 b 投影到 column space，再投一次保留相同位置。
""")
    code("""
At=np.array([[1.,0.],[0.,1.],[1.,1.]])
bt=np.array([1.,2.,4.])
xt=np.linalg.lstsq(At,bt,rcond=CONFIG["rank_rcond"])[0]
res=bt-At@xt
P=At@np.linalg.pinv(At,rcond=CONFIG["rank_rcond"])
print("x:",xt,"prediction:",At@xt,"residual b-Ax:",res,"SSE:",res@res)
print("A^T residual:",At.T@res)
print("P =\\n",P,"\\nP^2-P max:",maxdiff(P@P,P))
""")
    md(r"""
## 7. 寬矩陣的最小範數解，以及寬矩陣無精確解的情況

第一個系統全部解為 (1−t,2−t,t)，平方長度為 3(t−1)²+2。第二個系統的第二個輸出永遠是 0，所以目標 (0,1) 有一個不可消去的殘差。
""")
    code("""
Aw=At.T;bw=np.array([1.,2.])
xmin=np.linalg.pinv(Aw)@bw
print("min-norm:",xmin,"prediction:",Aw@xmin,"norm squared:",xmin@xmin)
for t in [-1.,0.,1.,2.]:
    x=np.array([1-t,2-t,t])
    print("t =",t,"x =",x,"norm squared =",x@x)
Ai=np.array([[1.,0.,0.],[0.,0.,0.]])
bi=np.array([0.,1.]);xi=np.linalg.pinv(Ai)@bi
print("inconsistent wide:",xi,"residual:",bi-Ai@xi)
""")
    md(r"""
## 8. Row space 與 nullspace 的正交拆分

\(A^+A\) 取出 row-space 分量，剩下的分量在 nullspace。兩者相加回到輸入，點積為 0。
""")
    code("""
w=np.array([2.,-1.,3.]);Pr=np.linalg.pinv(Aw)@Aw
row=Pr@w;null=(np.eye(3)-Pr)@w
print("row component:",row,"null component:",null)
print("sum:",row+null,"dot:",row@null,"A null:",Aw@null)
Ar=np.array([[1.,2.],[2.,4.]]);br=np.array([1.,0.]);xr=np.linalg.pinv(Ar)@br
print("rank-deficient LS:",xr,"prediction:",Ar@xr,"SSE:",np.sum((Ar@xr-br)**2))
""")
    md(r"""
## 9. 長度有不同的幾何

比較 L1、L2、L∞、平方 L2 與非零計數。矩陣的 Frobenius norm 把每格平方加總，spectral norm 則是最大奇異值。
""")
    code("""
v=np.array([3.,-4.,0.])
M=np.array([[1.,-2.],[3.,0.]])
print("L1 / L2 / Linf:",*[np.linalg.norm(v,p) for p in [1,2,np.inf]])
print("Squared L2 / nonzeros:",v@v,np.count_nonzero(v))
print("Frobenius / spectral:",np.linalg.norm(M,"fro"),np.linalg.norm(M,2))
print("Frobenius squared / trace:",np.sum(M*M),np.trace(M.T@M))
show("norm-unit-balls")
""")
    md(r"""
## 10. 投影到一條線

係數 c=(aᵀy)/(aᵀa)，投影 p=ca；帶正負投影長度是 (aᵀy)/‖a‖。這兩個分母各對應不同的輸出。
""")
    code("""
a=np.array([1.,2.]);y=np.array([3.,1.])
c=(a@y)/(a@a);p=c*a;r=y-p
print("coefficient:",c,"projection:",p,"residual:",r,"a dot residual:",a@r)
print("projection length:",a@y/np.linalg.norm(a),"cos:",a@y/(np.linalg.norm(a)*np.linalg.norm(y)))
show("projection-residual")
""")
    md(r"""
## 11. Trace 的循環性，以及 tall U 的投影

tr(AB)=tr(BA) 可以跨不同大小的方形乘積。三個因子則保持循環順序。Tall orthonormal U 有 UᵀU=I，但 UUᵀ 會投影。
""")
    code("""
A=np.array([[1.,2.,0.],[-1.,3.,1.]])
B=np.array([[2.,0.],[1.,-1.],[4.,2.]])
Rswap=np.array([[0.,1.],[1.,0.]])
print("Trace AB, BA:",np.trace(A@B),np.trace(B@A))
print("Cyclic:",np.trace(S@T@Rswap),np.trace(T@Rswap@S),np.trace(Rswap@S@T))
print("Swapped:",np.trace(S@Rswap@T))
U=np.array([[1.,0.],[0.,1.],[0.,0.]])
print("UtU:\\n",U.T@U,"\\nUUt:\\n",U@U.T)
Q=np.array([[.6,-.8],[.8,.6]])
print("Q(3,4):",Q@np.array([3.,4.]),"length:",np.linalg.norm(Q@np.array([3.,4.])))
""")
    md(r"""
## 12. 行列式：面積、定向、消去規則

原 CS229 例子的兩列（也剛好等於兩欄）形成面積 7 的平行四邊形，det=−7。單列乘 −2 與整個 2×2 矩陣乘 −2，縮放次數不同。
""")
    code("""
D=np.array([[1.,3.],[3.,2.]])
print("det / area:",np.linalg.det(D),abs(np.linalg.det(D)))
print("row swap:",np.linalg.det(D[[1,0]]))
print("one row * -2:",np.linalg.det(np.diag([-2.,1.])@D))
print("whole matrix * -2:",np.linalg.det(-2*D))
print("row1 += 3 row2:",np.linalg.det(np.array([[1.,3.],[0.,1.]])@D))
show("determinant-area")
""")
    md(r"""
## 13. 餘因子與原稿規則需要的可加性

第一列餘因子 24、5、−4，展開得到 22。下面也列出原稿「單位／單列縮放／交換列」三條尚未固定行列式的反例：額外的 row-angle 因子保留這三條，卻破壞可加性。
""")
    code("""
A3=np.array([[1.,2.,3.],[0.,4.,5.],[1.,0.,6.]])
C=cofactor_matrix(A3)
print("Cofactors:\\n",C,"det via first row:",A3[0]@C[0])
print("A adj(A):\\n",A3@C.T)
print("inverse vs adj/det max:",maxdiff(np.linalg.inv(A3),C.T/np.linalg.det(A3)))
def alternative_f(a):
    q=np.linalg.norm(a[0])*np.linalg.norm(a[1])
    return np.linalg.det(a)*(1+(a[0]@a[1]/q)**2) if q else 0.
F=np.array([[1.,1.],[0.,1.]])
print("alternative f:",alternative_f(F),"row split sum:",alternative_f(np.eye(2))+alternative_f(np.array([[0.,1.],[0.,1.]])))
""")
    md(r"""
## 14. 對稱部分、本徵方向與符號自由

二次式只留下 M 的對稱部分。H 的兩個本徵值是 1、3；把一個單位本徵向量反號，重建 H 保持相同。
""")
    code("""
M=np.array([[1.,4.],[-2.,3.]])
sym=(M+M.T)/2;skew=(M-M.T)/2;x=np.array([2.,-1.])
print("symmetric:\\n",sym,"skew:\\n",skew)
print("quadratic M / sym / skew:",x@M@x,x@sym@x,x@skew@x)
H=np.array([[2.,1.],[1.,2.]])
vals,Q=np.linalg.eigh(H)
print("eigenvalues:",vals,"vectors:\\n",Q)
print("reconstruction error:",maxdiff(Q@np.diag(vals)@Q.T,H))
Qflip=Q*np.array([-1.,1.])
print("sign-flipped reconstruction error:",maxdiff(Qflip@np.diag(vals)@Qflip.T,H))
show("eigen-circle-ellipse")
""")
    md(r"""
## 15. 本徵值為零不等於 rank 為零

N 的兩個本徵值都是 0，但它仍產生一條水平線，rank=1。九十度旋轉則有複數本徵值 ±i。
""")
    code("""
N=np.array([[0.,1.],[0.,0.]])
Rot=np.array([[0.,-1.],[1.,0.]])
print("N eigen / singular / rank:",np.linalg.eigvals(N),np.linalg.svd(N,compute_uv=False),np.linalg.matrix_rank(N))
print("N squared:\\n",N@N)
print("90-degree rotation eigenvalues:",np.linalg.eigvals(Rot))
show("nilpotent-rank")
""")
    md(r"""
## 16. 正定判準要帶著實對稱條件

H 是正定、diag(2,0) 是半正定、diag(2,−1) 不定。一般非對稱矩陣即使全部 eigenvalues 為正，二次式仍可取負值。
""")
    code("""
for name,A in [("PD",H),("PSD",np.diag([2.,0.])),("indefinite",np.diag([2.,-1.]))]:
    print(name,np.linalg.eigvalsh(A))
M=np.array([[1.,3.],[0.,1.]]);x=np.array([1.,-1.])
print("nonsymmetric positive spectrum:",np.linalg.eigvals(M),"quadratic:",x@M@x)
print("Gram AtA eigenvalues:",np.linalg.eigvalsh(At.T@At))
show("quadratic-form-contours")
""")
    md(r"""
## 17. Rayleigh 的最大最小與完整限制

單位方向 u 的 uᵀHu 落在 1、3 之間。完整 Lagrangian 是 xᵀHx−λ(xᵀx−1)；對 x 和 λ 的 stationary conditions 同時給出本徵方程與單位長度。
""")
    code("""
for theta in [0.,np.pi/4,-np.pi/4]:
    u=np.array([np.cos(theta),np.sin(theta)])
    print("theta/pi:",theta/np.pi,"Rayleigh:",u@H@u,"directional second derivative of xTHx:",2*u@H@u)
for lam,v in zip(vals,Q.T):
    print("constraint:",v@v-1,"stationarity:",2*H@v-2*lam*v,"objective:",v@H@v)
show("rayleigh-quotient")
""")
    md(r"""
## 18. 一個完整 3×2 SVD

U=I₃、Σ 的對角線為 3、2、V 的兩欄為 (0.6,0.8) 與 (−0.8,0.6)。把因子乘回去，再看兩個 Gram matrix 的非零本徵值。
""")
    code("""
V=np.array([[.6,-.8],[.8,.6]])
Sigma=np.array([[3.,0.],[0.,2.],[0.,0.]])
As=Sigma@V.T
Us,sv,Vt=np.linalg.svd(As,full_matrices=False)
print("A:\\n",As,"\\ncomputed shapes:",Us.shape,sv.shape,Vt.shape)
print("singular values:",sv,"reconstruction error:",maxdiff((Us*sv)@Vt,As))
print("AtA:\\n",As.T@As,"\\nAAt:\\n",As@As.T)
print("AtA eigen:",np.linalg.eigvalsh(As.T@As),"AAt eigen:",np.linalg.eigvalsh(As@As.T))
rank1=sv[0]*np.outer(Us[:,0],Vt[0])
print("rank-1 squared error:",np.sum((As-rank1)**2),"discarded energy:",sv[1]**2)
show("svd-three-maps")
""")
    md(r"""
## 19. Pseudoinverse 的四個條件

先按 SVD 定義自己組出 A⁺，再檢查：AA⁺A=A、A⁺AA⁺=A⁺，以及兩個投影對稱。對此矩形例子，A⁺A 是 I₂，AA⁺ 是三維裡的平面投影。
""")
    code("""
Ap=svd_pseudoinverse(As,CONFIG["rank_rcond"])
errors=[maxdiff(As@Ap@As,As),maxdiff(Ap@As@Ap,Ap),maxdiff((As@Ap).T,As@Ap),maxdiff((Ap@As).T,Ap@As)]
print("A+ =\\n",Ap,"\\nA+A =\\n",Ap@As,"\\nAA+ =\\n",As@Ap)
print("Four equation max errors:",errors)
""")
    md(r"""
## 20. 截斷與 ridge 讓反推的放大量可調

A=diag(1,10⁻⁸)、b=(1,10⁻⁶)。無抑制的第二係數為 100。Ridge 的第二係數為 10⁻¹⁴/(10⁻¹⁶+α)；cutoff 則依相對閾值捨棄模式。
""")
    code("""
An=np.diag([1.,1e-8]);bn=np.array([1.,1e-6])
xcut=svd_pseudoinverse(An,CONFIG["rank_rcond"])@bn
xr=np.linalg.solve(An.T@An+CONFIG["ridge_alpha"]*np.eye(2),An.T@bn)
print("condition number:",np.linalg.cond(An))
print("inverse:",np.linalg.solve(An,bn),"cutoff:",xcut,"ridge:",np.array2string(xr,precision=8,suppress_small=False))
print("ridge x2 formula:",1e-14/(1e-16+CONFIG["ridge_alpha"]))
show("ridge-path")
""")
    md(r"""
## 21. 梯度對誰微分？

z=Ax 時，對 z 的梯度是 2z；對 x 的梯度是 Aᵀ(2z)。下面逐座標做中心差分，看轉置把輸出貢獻加回了哪些輸入。
""")
    code("""
x=np.array([1.,2.]);z=At@x
gx=2*At.T@z
fd=finite_gradient(lambda q:np.sum((At@q)**2),x,CONFIG["fd_eps"])
print("z:",z,"grad z:",2*z,"grad x:",gx,"finite difference:",fd,"max error:",maxdiff(gx,fd))
M=np.array([[1.,4.],[-2.,3.]])
xq=np.array([2.,-1.]);gq=(M+M.T)@xq
fdq=finite_gradient(lambda q:q@M@q,xq,CONFIG["fd_eps"])
print("general quadratic gradient:",gq,"FD:",fdq,"Hessian:\\n",M+M.T)
""")
    md(r"""
## 22. 整批 W 與 bias 梯度

L=½ΣE²，E=XW−Y。對 W 的梯度為 XᵀE；每個 bias 在兩筆樣本都出現，所以把 E 沿樣本軸相加。改成 L=ΣE²/(2 B d_out) 時，兩個梯度再除以元素數。
""")
    code("""
X=np.array([[1.,2.,0.],[0.,1.,3.]])
W=np.array([[.1,-.2],[.3,.4],[-.1,.2]])
Y=np.array([[1.,-1.],[.5,.25]])
E=X@W-Y
gW=X.T@E
fdW=finite_gradient(lambda w:.5*np.sum((X@w-Y)**2),W,CONFIG["fd_eps"])
print("residual:\\n",E,"loss:",.5*np.sum(E**2))
print("grad W:\\n",gW,"\\nFD max error:",maxdiff(gW,fdW))
print("grad bias:",E.sum(axis=0),"half-mean-squared grad W:\\n",gW/E.size)
""")
    md(r"""
## 23. 行列式梯度：singular 時仍可用餘因子

沿固定欄展開後，餘因子不依賴該欄元素。可逆時 cofactor=det(A)A⁻ᵀ；singular 時直接保留 cofactor。
""")
    code("""
Apos=np.array([[2.,1.],[1.,3.]])
N=np.array([[0.,1.],[0.,0.]])
for label,a in [("invertible",Apos),("singular",N)]:
    analytic=cofactor_matrix(a)
    fd=finite_gradient(np.linalg.det,a,CONFIG["fd_eps"])
    print(label,"det:",np.linalg.det(a),"gradient:\\n",analytic,"FD max error:",maxdiff(analytic,fd))
""")
    md(r"""
## 24. log det 的轉置與共享參數

在 det>0 的區域，gradient 為 A⁻ᵀ；SPD 時可寫成 A⁻¹。若一個參數同時控制兩個對稱 off-diagonal 位置，兩格的導數要相加。
""")
    code("""
for label,a in [("SPD",Apos),("nonsymmetric",np.array([[2.,1.],[0.,3.]]))]:
    analytic=np.linalg.inv(a).T
    fd=finite_gradient(lambda q:np.linalg.slogdet(q)[1],a,CONFIG["fd_eps"])
    print(label,"gradient:\\n",analytic,"FD max error:",maxdiff(analytic,fd))
Delta=np.array([[.2,-.1],[-.1,.3]])
h=CONFIG["fd_eps"]
directional=(np.linalg.slogdet(Apos+h*Delta)[1]-np.linalg.slogdet(Apos-h*Delta)[1])/(2*h)
print("directional analytic / FD:",np.trace(np.linalg.inv(Apos)@Delta),directional)
print("shared off-diagonal derivative:",2*np.linalg.inv(Apos)[0,1])
""")
    md(r"""
## 25. Hessian 需要的連續性條件

C² 函數的 Hessian 對稱。下面這個額外例子在原點定為 0：
f(x,y)=xy(x²−y²)/(x²+y²)。
沿軸可得 f_x(0,y)=−y、f_y(x,0)=x，因此原點兩個混合偏導為 −1、+1；二階偏導在原點不連續。它讓原稿「always symmetric」需要的條件看得見。
""")
    code("""
def mixed_example(x,y):
    return x*y*(x*x-y*y)/(x*x+y*y) if x*x+y*y else 0.
eps=1e-5
for y in [-.1,.1]:
    approx=(mixed_example(eps,y)-mixed_example(-eps,y))/(2*eps)
    print("f_x(0,y), y =",y,":",approx,"expected",-y)
for x in [-.1,.1]:
    approx=(mixed_example(x,eps)-mixed_example(x,-eps))/(2*eps)
    print("f_y(x,0), x =",x,":",approx,"expected",x)
""")
    md(r"""
## 26. Gradient descent 的每個方向各自縮放

f=xᵀHx，H 本徵值 1、3，Hessian 本徵值 2、6。更新倍率是 1−2ηλ。預設 η=.15，兩倍率為 .7、.1。
""")
    code("""
hist=R["gradient_descent"]["history"]
print("direction factors:",1-2*CONFIG["gd_lr"]*np.array([1.,3.]))
for row in hist[:4]+hist[-2:]:
    print(row["step"],row["x"],"objective",row["loss"])
print("Newton from the same start:",R["gradient_descent"]["newton_from_start"])
show("gradient-curvature")
""")
    md(r"""
## 27. 三點擬合直線：把 normal equations 解到數字

截距為 7/6、斜率為 1/2。這裡的誤差沿 y 軸；下一段 PCA 使用資料到投影子空間的正交距離。
""")
    code("""
t=np.array([0.,1.,2.]);y=np.array([1.,2.,2.])
Aline=np.column_stack([np.ones(3),t])
beta=np.linalg.lstsq(Aline,y,rcond=CONFIG["rank_rcond"])[0]
res=y-Aline@beta
print("normal lhs:\\n",Aline.T@Aline,"rhs:",Aline.T@y)
print("beta:",beta,"prediction:",Aline@beta,"residual:",res,"SSE:",res@res)
show("least-squares-line")
""")
    md(r"""
## 28. PCA 固定 decoder 時，最佳 code 是投影

DᵀD=I，對 c 微分 ‖x−Dc‖²，得到 c=Dᵀx。以資料為列時，整批 code 是 ZD，重建為 ZDDᵀ。
""")
    code("""
Z=np.array([[4.,4.],[-4.,-4.],[1.,-1.],[-1.,1.]])
d=np.array([1.,1.])/np.sqrt(2)
codes=Z@d
recon=np.outer(codes,d)
print("ZtZ:\\n",Z.T@Z,"codes:",codes,"reconstruction:\\n",recon)
print("Per-point squared errors:",np.sum((Z-recon)**2,axis=1),"total:",np.sum((Z-recon)**2))
print("trace objective:",np.trace(Z.T@Z)-d@(Z.T@Z)@d)
""")
    md(r"""
## 29. 讓 NumPy 用 SVD 找 PCA 方向

參數格的平移只改資料平均，中心化後仍是同一組四點。SVD 可以把方向反號，對應 code 也反號，重建不變。
""")
    code("""
data=Z+np.asarray(CONFIG["pca_shift"])
centered=pca_fit(data,1,True)
origin=pca_fit(data,1,False)
print("Data:\\n",data)
print("Mean:",centered["mean"],"direction:\\n",centered["directions"])
print("Codes:\\n",centered["codes"],"reconstruction:\\n",centered["reconstruction"])
print("SSE:",centered["squared_error"],"per-feature MSE:",centered["squared_error"]/data.size)
show("pca-centered-versus-origin")
""")
    md(r"""
## 30. 前 k 個方向、尾端奇異值與變異量比例

ZᵀZ 的本徵值是 σ²；樣本協方差除以 N−1。保留 k 個方向時，平方重建誤差等於捨棄的奇異值平方和。
""")
    code("""
singular=np.linalg.svd(data-data.mean(axis=0),compute_uv=False)
print("singular values:",singular,"sample variance:",singular**2/(len(data)-1))
for k in range(3):
    fit=pca_fit(data,k,True)
    print("k =",k,"reconstruction SSE =",fit["squared_error"],"tail energy =",np.sum(singular[k:]**2))
print("retained centered energy ratio:",centered["explained_energy_ratio"])
print("through-origin energy ratio:",origin["explained_energy_ratio"])
show("pca-rank-error")
""")
    md(r"""
## 31. 改 seed：再看 120 點的同一個投影問題

這組資料是明確生成的延伸例：先抽兩軸標準常態，再以 2 與 .4 的尺度縮放、旋轉 45 度、加上同一個平移。它讓主方向的估計有有限樣本的變動。
""")
    code("""
cloud=np.asarray(R["pca"]["random_cloud"])
fit=pca_fit(cloud,1,True);mu=fit["mean"];d=fit["directions"][:,0]
fig,ax=plt.subplots(figsize=(6,4),layout="constrained")
ax.scatter(*cloud.T,s=18,alpha=.7,label="generated data")
line=mu+np.linspace(-6,6,2)[:,None]*d
ax.plot(*line.T,color="#c4483f",label="first principal direction")
ax.scatter(*mu,c="black",marker="x",label="mean")
ax.set_aspect("equal");ax.grid(alpha=.2);ax.legend()
ax.set_xlabel("$x_1$");ax.set_ylabel("$x_2$")
ax.set_title(f"seed {CONFIG['seed']}; SSE {fit['squared_error']:.3f}")
fig.savefig(OUT/"random-cloud-pca.png",dpi=150)
display(Image(filename=str(OUT/"random-cloud-pca.png")));plt.close(fig)
print("Estimated direction:",d,"SSE:",fit["squared_error"],"retained ratio:",fit["explained_energy_ratio"])
""")
    md(r"""
## 32. 自己換一個矩陣與參數組

這一格是可編輯的小入口。`custom_A` / `custom_b` 換成你自己的線性問題；再把試驗參數傳給同一個 `compute_examples`。先觀察預測、殘差、係數長度與 rank，再決定要如何解讀。
""")
    code("""
custom_A=np.array([[1.,1.],[2.,2.],[1.,-1.]])
custom_b=np.array([1.,2.,0.])
custom_x=np.linalg.lstsq(custom_A,custom_b,rcond=CONFIG["rank_rcond"])[0]
print("Custom solution:",custom_x,"residual:",custom_b-custom_A@custom_x,"norm:",np.linalg.norm(custom_x))
changed={**CONFIG,"pca_shift":[-4.,6.],"rank_rcond":1e-6,"ridge_alpha":1e-12,"gd_lr":.1,"gd_steps":15}
trial=compute_examples(changed)
save_results(trial,OUT/"changed-example.json")
print("Changed centered / origin SSE:",trial["pca"]["centered"]["squared_error"],trial["pca"]["uncentered"]["squared_error"])
print("Changed cutoff / ridge:",trial["svd"]["selected_cutoff_solution"],trial["svd"]["ridge_solution"])
print("Changed final GD objective:",trial["gradient_descent"]["history"][-1]["loss"])
""")
    md(r"""
## 33. 留下這次執行的結果

下面列出差分誤差、PCA 與梯度下降的結果，寫入這次輸出資料夾。`results.json` 保留所有矩陣與逐步紀錄，`figures/` 保留 16 張重新產生的圖；隨機點 PCA 圖另存於此資料夾。
""")
    code("""
c=R["calculus"]
pairs=[
("chain","gradient_wrt_x","chain_fd"),
("quadratic","general_quadratic_gradient","general_quadratic_fd"),
("hessian","general_quadratic_hessian","hessian_fd"),
("W","matrix_gradient","matrix_gradient_fd"),
("det","det_gradient","det_gradient_fd"),
("singular_det","singular_det_gradient","singular_det_gradient_fd"),
("logdet","logdet_gradient","logdet_gradient_fd"),
("general_logdet","general_logdet_gradient","general_logdet_gradient_fd")]
fd_errors={label:maxdiff(c[a],c[b]) for label,a,b in pairs}
record={
"configuration":CONFIG,"finite_difference_max_abs_errors":fd_errors,
"penrose_errors":R["svd"]["penrose_equation_max_errors"],
"centered_pca_sse":R["pca"]["centered"]["squared_error"],
"origin_pca_sse":R["pca"]["uncentered"]["squared_error"],
"gd_final":R["gradient_descent"]["history"][-1]["loss"],
"figures_generated":len(manifest)}
(OUT/"notebook-results.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
print(json.dumps(record,indent=2))
""")
    md(r"""
## 接著怎麼練

1. 把兩個矩陣的順序與形狀先寫出來，再算乘法。
2. 換 b，觀察精確解、殘差與 nullspace。
3. 用奇異值看小方向的放大，再改 cutoff / ridge。
4. 選一個梯度，逐座標差分，核對平均因子與共享參數。
5. 平移 PCA 資料，對照中心化與穿原點的兩個目標。

原文頁碼與條件補充見 `SOURCE_NOTES.md`；完整講義另有逐題解析。這本 Notebook 的額外小例子均標明計算目標，全部數值由本次程式執行產生。
""")
    nb=nbformat.v4.new_notebook(cells=cells)
    nb.metadata.update({"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                        "language_info":{"name":"python","version":"3.12"},
                        "title":"Linear Algebra Foundations 2017"})
    path=ROOT/"linear-algebra-foundations-2017.ipynb"
    nbformat.write(nb,path)
    print({"notebook":str(path),"cells":len(cells),"code_cells":sum(c.cell_type=="code" for c in cells)})
    return path
if __name__=="__main__":build()
