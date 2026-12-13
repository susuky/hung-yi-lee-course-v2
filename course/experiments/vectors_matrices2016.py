"""Executed numerical companion for LA2016 Vectors, Matrices and their Products."""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/vectors-matrices-products-2016"
FIG=ROOT/"assets/experiments/vectors-matrices-products-2016"
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
for fp in ["C:/Windows/Fonts/msjh.ttc","C:/Windows/Fonts/NotoSansTC-Regular.ttf"]:
 if Path(fp).exists():
  font_manager.fontManager.addfont(fp);plt.rcParams["font.family"]=["DejaVu Sans",font_manager.FontProperties(fname=fp).get_name()];break
plt.rcParams.update({"font.size":12,"axes.titlesize":15,"axes.labelsize":12,"figure.dpi":150,"savefig.dpi":150,"axes.unicode_minus":False})
BLUE="#2864b4";ORANGE="#d97721";GREEN="#1b8767";RED="#bd3b4a";GRAY="#56616d"
A=np.array([[1.,4.],[-3.,2.]])
x=np.array([-2.,.5]); b=A@x
U=np.array([[1.,4.],[2.,5.],[3.,6.]])
V=np.array([[6.,9.],[8.,0.],[9.,2.]])
Aprime=np.array([[1.,-1.],[2.,3.],[1.,4.]])
Adouble=np.array([[2.,1.],[3.,2.],[0.,-1.],[1.,-3.]])
D=np.array([[2.,-2.],[3.,-3.]])
B=A+D;w=np.ones(2);u=np.array([1.,-1.])
cases={
 "basis":np.eye(2),
 "diagonal_independent":np.array([[1.,1.],[1.,-1.]]),
 "same_direction":np.array([[1.,2.,-1.,3.],[1.,2.,-1.,3.]]),
 "near_parallel_0.01":np.array([[1.,1.],[1.,1.01]]),
 "zero_only":np.zeros((2,4))
}
grid1=np.linspace(-2,2,81)
gx,gy=np.meshgrid(grid1,grid1); grid=np.stack([gx.ravel(),gy.ravel()])
arrays={"A":A,"x":x,"b":b,"U":U,"V":V,"D":D,"B":B,"w":w,"u":u,
        "Aprime":Aprime,"Adouble":Adouble,"grid":grid,"true_grid_outputs":A@grid}
fits={}
for name,P in cases.items():
 Y=A@P; fitted=Y@np.linalg.pinv(P)
 train=fitted@P-Y; err=fitted@grid-A@grid
 fits[name]={"probe_count":P.shape[1],"rank":int(np.linalg.matrix_rank(P)),
  "matrix":fitted.tolist(),"max_probe_residual":float(abs(train).max()),
  "frobenius_parameter_error":float(np.linalg.norm(fitted-A)),
  "grid_mean_squared_output_norm":float(np.mean(np.sum(err**2,axis=0))),
  "unseen_input":u.tolist(),"unseen_output":(fitted@u).tolist(),
  "unseen_l2_error":float(np.linalg.norm(fitted@u-A@u))}
 arrays[name+"_P"]=P;arrays[name+"_Y"]=Y;arrays[name+"_fit"]=fitted
 arrays[name+"_grid_error"]=np.linalg.norm(err,axis=0)
eps=1e-4
deltas=np.array([1.,.1,.01,.001,.0001,.00001,.000001])
sweep=[]
for d in deltas:
 P=np.array([[1.,1.],[1.,1+d]])
 E=np.array([[0.,eps],[0.,0.]])
 Y=A@P+E
 recovered=np.linalg.solve(P.T,Y.T).T
 predicted=np.array([[-eps/d,eps/d],[0.,0.]])
 sweep.append({"delta":float(d),"epsilon":eps,"estimate":recovered.tolist(),
  "matrix_error":float(np.linalg.norm(recovered-A)),
  "formula_matrix_error":float(np.sqrt(2)*eps/d),
  "unseen_output_error":((recovered-A)@u).tolist(),
  "formula_unseen_first_error":float(-2*eps/d),
  "max_formula_difference":float(np.max(abs(recovered-A-predicted)))})
arrays["deltas"]=deltas;arrays["deterministic_noise_estimates"]=np.array([z["estimate"] for z in sweep])
rng=np.random.default_rng(2016);R=500;sigma=.001
noise=rng.normal(0,sigma,(R,2,2))
random_specs={"basis":np.eye(2),"diagonal_unit":np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)}
for d in deltas[:5]:random_specs["parallel_"+str(d)]=np.array([[1.,1.],[1.,1+d]])
random_results={}
for name,P in random_specs.items():
 Y=A@P
 estimated=np.stack([np.linalg.solve(P.T,(Y+e).T).T for e in noise])
 err=np.linalg.norm(estimated-A,axis=(1,2))
 random_results[name]={"probe_matrix":P.tolist(),"median_error":float(np.median(err)),
   "quantiles_10_90":np.quantile(err,[.1,.9]).tolist(),"mean_squared_error":float(np.mean(err**2))}
 arrays["random_"+name+"_estimates"]=estimated;arrays["random_"+name+"_errors"]=err
arrays["measurement_noise"]=noise
checks=[]
def close(name,lhs,rhs,atol=1e-10):
 l=np.asarray(lhs);r=np.asarray(rhs);e=float(np.max(abs(l-r))) if l.size else 0.
 assert np.allclose(l,r,rtol=1e-10,atol=atol),(name,e)
 checks.append({"name":name,"max_abs_error":e,"values":int(l.size)})
close("original_example",b,[0,7])
close("row_product",np.array([sum(A[i,j]*x[j] for j in range(2)) for i in range(2)]),b)
close("column_combination",A[:,0]*x[0]+A[:,1]*x[1],b)
close("subtract_middle_right",U[1,1]-V[1,1],5)
close("Aprime_example",Aprime@u,[2,-1,-3])
close("Adouble_example",Adouble@u,[1,1,1,4])
close("transpose_twice",V.T.T,V)
close("transpose_addition",(U+V).T,U.T+V.T)
close("transpose_scalar",(9*V).T,9*V.T)
close("basis_columns",A@np.eye(2),A)
close("linearity_add",A@(x+u),A@x+A@u)
close("linearity_scale",A@(-2*x),-2*(A@x))
close("matrix_add_distribute",(A+B)@x,A@x+B@x)
close("all_collinear_equal",(A-B)@cases["same_direction"],np.zeros((2,4)))
close("counterexample_probe",A@w,B@w)
close("counterexample_e1_difference",(B-A)@np.array([1,0]),[2,3])
close("collinear_minimum_norm",np.array(fits["same_direction"]["matrix"]),[[2.5,2.5],[-.5,-.5]])
close("collinear_parameter_error",fits["same_direction"]["frobenius_parameter_error"],np.sqrt(17))
close("collinear_unseen_error",fits["same_direction"]["unseen_l2_error"],np.sqrt(34))
close("zero_output_shape",Aprime@np.zeros(2),np.zeros(3))
close("identity",np.eye(2)@x,x)
for z in sweep:close("noise_formula_"+str(z["delta"]),z["matrix_error"],z["formula_matrix_error"],atol=2e-8)
np.savez_compressed(OUT/"calculations.npz",**arrays)
result={"lesson_id":"vectors-matrices-products-2016","seed":2016,"precision":"float64",
 "method":"Exact matrix products; Moore-Penrose minimum-Frobenius-norm fit for possibly deficient probes; linear solve for invertible 2x2 probes.",
 "training_updates":0,"source_example":{"A":A.tolist(),"x":x.tolist(),"b":b.tolist(),
 "row_terms":(A*x).tolist(),"column_terms":(A*x).tolist()},
 "arithmetic":{"U":U.tolist(),"V":V.tolist(),"sum":(U+V).tolist(),"difference":(U-V).tolist(),"9V":(9*V).tolist()},
 "transpose":V.T.tolist(),"rectangular_products":{"Aprime_u":(Aprime@u).tolist(),"Adouble_u":(Adouble@u).tolist()},
 "counterexample":{"B":B.tolist(),"Aw":(A@w).tolist(),"Bw":(B@w).tolist(),"Au":(A@u).tolist(),"Bu":(B@u).tolist()},
 "fits":fits,"noise_sweep":sweep,"random_measurement":{"draws":R,"sigma":sigma,"same_noise_across_designs":True,"results":random_results},
 "checks":checks,"figure_paths":[]}
manifest=[]
def save(name,title,caption):
 p=FIG/(name+".png");fig=plt.gcf();fig.tight_layout(rect=(0,0,1,.90) if fig._suptitle is not None else (0,0,1,1));plt.savefig(p,bbox_inches="tight",facecolor="white");plt.close()
 manifest.append({"path":str(p.relative_to(ROOT)).replace("\\","/"),"title":title,"caption":caption})
def base_axes(ax,lim=(-4,5)):
 ax.axhline(0,c="#aaaaaa",lw=.8);ax.axvline(0,c="#aaaaaa",lw=.8);ax.grid(alpha=.18);ax.set_aspect("equal");ax.set_xlim(*lim);ax.set_ylim(*lim)
def arrow(ax,v,color,label,start=(0,0)):
 start=np.array(start);v=np.array(v);ax.annotate("",xy=start+v,xytext=start,arrowprops={"arrowstyle":"->","color":color,"lw":2.5});ax.text(*(start+v),label,color=color,ha="left",va="bottom",fontsize=11)
def matrix(ax,M,title,cmap="Blues",vmin=None,vmax=None):
 M=np.asarray(M);ax.imshow(M,cmap=cmap,vmin=vmin,vmax=vmax)
 ax.set_xticks(range(M.shape[1]),[f"欄 {j+1}" for j in range(M.shape[1])]);ax.set_yticks(range(M.shape[0]),[f"列 {i+1}" for i in range(M.shape[0])])
 for ij,val in np.ndenumerate(M):ax.text(ij[1],ij[0],f"{val:g}",ha="center",va="center",c="black",bbox={"facecolor":"white","alpha":.8,"edgecolor":"none","pad":2})
 ax.set_title(title)
fig,axs=plt.subplots(1,3,figsize=(12,3.8))
v=np.array([1.5,1])
for ax,c in zip(axs,[2,.5,-1.5]):
 base_axes(ax,(-3.2,3.5));arrow(ax,v,GRAY,"v=(1.5,1)");arrow(ax,c*v,BLUE,"");ax.text(.03,.04,f"{c:g}v=({c*v[0]:g}, {c*v[1]:g})",transform=ax.transAxes,color=BLUE);ax.set_title(f"乘上 {c:g}")
fig.suptitle("每個分量同乘一個數，方向與長度一起讀")
save("01-scaling","縮放與反向","三個面板分別顯示 2v、0.5v、−1.5v，原向量一致。")
fig,ax=plt.subplots(figsize=(6.4,4.8));base_axes(ax,(-1.5,2.5))
xx=np.linspace(-1.5,2.5,100);ax.plot(xx,1-xx,c=BLUE,label="x₁+x₂=1")
for vv,cc,tt in [([1,0],BLUE,"(1,0)"),([0,1],BLUE,"(0,1)"),([.5,.5],BLUE,"(.5,.5)"),([1,1],RED,"(1,1) 不在直線上")]:arrow(ax,vv,cc,tt)
ax.scatter([0],[0],c=RED,s=50);ax.text(.05,-.25,"(0,0) 也不在這條直線上",color=RED)
ax.set_xlabel("x₁");ax.set_ylabel("x₂");ax.set_title("集合 L 收的是「箭頭終點落在直線上」的向量")
save("02-vector-set","向量集合","L 的三個成員與相加後離開 L 的 (1,1)。")
fig,axs=plt.subplots(1,2,figsize=(9,4));matrix(axs[0],V,"A：3 列 × 2 欄");matrix(axs[1],V.T,"Aᵀ：2 列 × 3 欄")
fig.suptitle("轉置交換位置 (i,j) → (j,i)")
save("03-transpose","矩陣轉置","數字 2 從 (3,2) 移到 (2,3)，右下角的位置序號也跟著換。")
fig,axs=plt.subplots(1,3,figsize=(11,4));matrix(axs[0],U+V,"A+B");matrix(axs[1],U-V,"A−B",cmap="RdBu",vmin=-8,vmax=8);matrix(axs[2],9*V,"9B")
fig.suptitle("對齊同一格：第二列第二欄的 5−0 = 5")
save("04-arithmetic","逐格加減與純量乘法","A−B 的第二列第二欄為正 5。")
fig,axs=plt.subplots(1,2,figsize=(10,4))
terms=A*x;matrix(axs[0],terms,"逐格乘上對應輸入 xⱼ",cmap="RdBu",vmin=-6,vmax=6)
for i in range(2):
 axs[1].barh(i-.17,terms[i,0],height=.28,color=BLUE,label="第一項" if i==0 else None)
 axs[1].barh(i+.17,terms[i,1],height=.28,color=ORANGE,label="第二項" if i==0 else None)
 axs[1].scatter(b[i],i,c=GREEN,marker="D",s=50,label="相加結果" if i==0 else None)
 axs[1].text(b[i]+.15,i,f"b{i+1}={b[i]:g}",va="center")
axs[1].set_yticks([0,1],["列1：−2 + 2","列2：6 + 1"]);axs[1].invert_yaxis();axs[1].set_xlim(-3,9);axs[1].axvline(0,c=GRAY,lw=.8);axs[1].legend(loc="upper right",fontsize=10);axs[1].set_title("沿著每一列加起來")
save("05-row-products","橫列觀點","第一列的 −2 與 2 抵消；第二列 6+1 得到 7。")
fig,axs=plt.subplots(1,2,figsize=(10,5))
base_axes(axs[0],(-4.5,5));arrow(axs[0],A[:,0],BLUE,"a₁=(1,−3)");arrow(axs[0],A[:,1],ORANGE,"a₂=(4,2)");axs[0].set_title("先讀出兩個直欄")
base_axes(axs[1],(-3,8));arrow(axs[1],x[0]*A[:,0],BLUE,"");axs[1].text(-2.5,7.45,"−2a₁=(−2,6)",color=BLUE,fontsize=11,va="bottom");arrow(axs[1],x[1]*A[:,1],ORANGE,"",start=x[0]*A[:,0]);axs[1].text(2,6.5,"0.5a₂=(2,1)",color=ORANGE);arrow(axs[1],b,GREEN,"b=(0,7)");axs[1].set_title("各自縮放，再頭尾相接")
save("06-column-combination","直欄觀點","從原點沿 (−2,6) 再走 (2,1)，抵達 (0,7)。")
fig,axs=plt.subplots(1,2,figsize=(10,4.8))
for ax in axs:ax.axhline(0,c="#aaa");ax.axvline(0,c="#aaa");ax.set_aspect("equal")
for c in np.linspace(-1,1,9):
 for P in [np.stack([np.full(50,c),np.linspace(-1,1,50)]),np.stack([np.linspace(-1,1,50),np.full(50,c)])]:
  axs[0].plot(*P,c=BLUE,alpha=.5,lw=1);axs[1].plot(*(A@P),c=BLUE,alpha=.5,lw=1)
arrow(axs[0],[1,0],ORANGE,"e₁");arrow(axs[0],[0,1],GREEN,"e₂")
arrow(axs[1],A[:,0],ORANGE,"Ae₁=a₁");arrow(axs[1],A[:,1],GREEN,"Ae₂=a₂")
axs[0].set_title("輸入：等距方格");axs[1].set_title("輸出：每條線依 A 改變方向與尺度")
save("07-linear-map","同一系統作用在整個方格","標準基底的兩個輸出決定方格中所有向量的輸出。")
fig,axs=plt.subplots(1,3,figsize=(11,4));matrix(axs[0],A,"系統 A");matrix(axs[1],B,"系統 B");M=np.column_stack([A@w,B@w,A@np.array([1,0]),B@np.array([1,0])]);matrix(axs[2],M,"相同探測與不同探測")
axs[2].set_xticklabels(["Aw","Bw","Ae₁","Be₁"],rotation=25)
fig.suptitle("餵入 w=(1,1) 時相同；改餵 e₁ 就分開")
save("08-counterexample","一個共同輸出","兩個不同矩陣對 (1,1) 都輸出 (5,−1)，對 e₁ 分別輸出 (1,−3) 與 (3,0)。")
fig,axs=plt.subplots(1,3,figsize=(12,4))
for ax,(name,label) in zip(axs,[("basis","兩個標準方向"),("diagonal_independent","兩個斜方向"),("same_direction","四筆同方向")]):
 base_axes(ax,(-3.2,3.2))
 for i,vv in enumerate(cases[name].T):arrow(ax,vv,[BLUE,ORANGE,GREEN,RED][i],f"p{i+1}")
 ax.set_title(label)
save("09-probe-designs","怎樣選輸入","斜方向也能辨識系統；只沿同一條直線加資料會留下未測方向。")
fig,axs=plt.subplots(1,3,figsize=(12,4))
matrix(axs[0],A,"原矩陣 A",cmap="RdBu",vmin=-4,vmax=4)
matrix(axs[1],np.array(fits["same_direction"]["matrix"]),"同方向資料的一個最小範數解",cmap="RdBu",vmin=-4,vmax=4)
im=axs[2].imshow(arrays["same_direction_grid_error"].reshape(81,81),origin="lower",extent=(-2,2,-2,2),cmap="magma")
axs[2].set_xlabel("輸入 x₁");axs[2].set_ylabel("輸入 x₂");axs[2].set_title("新輸入的輸出誤差長度");plt.colorbar(im,ax=axs[2],shrink=.8)
fig.suptitle("四筆探測全對，直線外的預測仍有大幅偏差")
save("10-collinear-reconstruction","同方向資料留下的空缺","黑色對角線為已測方向；離開該方向後，重建矩陣與原系統的輸出逐漸不同。")
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
axs[0].loglog(deltas,[z["matrix_error"] for z in sweep],"o-",c=BLUE,label="實算矩陣誤差")
axs[0].loglog(deltas,np.sqrt(2)*eps/deltas,"--",c=ORANGE,label="√2 ε/δ")
axs[0].set_xlabel("兩個探測的垂直差 δ");axs[0].set_ylabel("矩陣誤差 ‖Â−A‖F");axs[0].invert_xaxis();axs[0].grid(alpha=.25);axs[0].legend()
axs[1].loglog(deltas,[abs(z["unseen_output_error"][0]) for z in sweep],"o-",c=RED,label="新輸入 (1,−1) 的第一分量誤差")
axs[1].loglog(deltas,2*eps/deltas,"--",c=GREEN,label="2ε/δ")
axs[1].set_xlabel("δ（越往右越接近平行）");axs[1].set_ylabel("絕對誤差");axs[1].invert_xaxis();axs[1].grid(alpha=.25);axs[1].legend(fontsize=9)
fig.suptitle("只改一個量測值 ε=0.0001，近乎平行的探測會放大誤差")
save("11-noise-amplification","誤差為何被放大","七個 δ 的實算結果與逐項解方程得到的 1/δ 公式重合。")
names=list(random_specs);med=[random_results[n]["median_error"] for n in names];qq=np.array([random_results[n]["quantiles_10_90"] for n in names])
fig,ax=plt.subplots(figsize=(10,4.6));ax.errorbar(np.arange(len(names)),med,yerr=np.stack([np.array(med)-qq[:,0],qq[:,1]-np.array(med)]),fmt="o",capsize=5,c=BLUE)
ax.set_yscale("log");ax.set_xticks(range(len(names)),["標準基底","旋轉基底","δ=1","δ=.1","δ=.01","δ=.001","δ=.0001"],rotation=20);ax.set_ylabel("矩陣誤差 ‖Â−A‖F");ax.grid(axis="y",alpha=.25)
ax.set_title("500 組噪聲共用於七種設計：點為中位數，線為第 10–90 百分位")
save("12-random-noise","重複量測的誤差分布","所有設計使用同一批 500 組 Gaussian 誤差，σ=0.001；接近平行後整個誤差分布上升。")
result["figure_paths"]=[x["path"] for x in manifest]
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
(OUT/"figure-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"output":str(OUT),"figures":len(manifest),"checks":len(checks),"probe_designs":len(cases),"noise_draws":R,"training_updates":0,"fits":fits,"noise_sweep":sweep},ensure_ascii=False))
