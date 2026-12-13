"""Create measured figures from the saved ML2016 bias/variance experiment."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from numpy.polynomial.legendre import legvander
from bias_variance2016 import truth
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/bias-variance-2016"
DEST=ROOT/"assets/experiments/bias-variance-2016"
DEST.mkdir(parents=True,exist_ok=True)
font=Path("C:/Windows/Fonts/msjh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=["DejaVu Sans", font_manager.FontProperties(fname=str(font)).get_name()]
plt.rcParams.update({"font.size":12,"axes.titlesize":15,"axes.labelsize":12,
                     "xtick.labelsize":10,"ytick.labelsize":10,"legend.fontsize":10,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.unicode_minus":False,"savefig.facecolor":"white",
                     "axes.edgecolor":"#cbd5e1","text.color":"#182339",
                     "axes.labelcolor":"#182339","xtick.color":"#334155","ytick.color":"#334155"})
C={"blue":"#2563eb","red":"#e45858","green":"#0d9488","amber":"#d97706",
   "purple":"#8b5cf6","ink":"#17243b","gray":"#8795aa"}
R=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
D=np.load(OUT/"training-draws.npz");F=np.load(OUT/"fitted-models.npz")
E=np.load(OUT/"estimators.npz");FIX=np.load(OUT/"fixed-design.npz")
S=np.load(OUT/"selection.npz");CV=np.load(OUT/"cross-validation.npz")
qx=D["query_x"]; records={x["key"]:x for x in R["ordinary"]+R["regularized"]}
manifest=[]
def finish(fig,name,description):
    fig.savefig(DEST/(name+".png"),dpi=140,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)
    from PIL import Image
    im=Image.open(DEST/(name+".png"))
    manifest.append({"path":str((DEST/(name+".png")).relative_to(ROOT)).replace("\\","/"),
                     "width":im.width,"height":im.height,"description":description})
def grid(ax):
    ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)

# 01: identical population, three sample sizes.
fig,axs=plt.subplots(1,3,figsize=(12,3.7),sharex=True,sharey=True,layout="constrained")
for ax,n,color in zip(axs,[5,20,100],[C["red"],C["blue"],C["green"]]):
    vals=E[f"mean_n{n}"]
    ax.hist(vals,bins=np.linspace(-1.5,5.5,101),density=True,color=color,alpha=.8)
    ax.axvline(2,color=C["ink"],ls="--",label="母體平均 2")
    ax.set_title(f"N = {n}");ax.set_xlabel("每次抽樣得到的平均值")
    ax.text(.04,.96,f"理論 Var(m) = {4/n:g}\n實跑 = {vals.var():.4f}",
            transform=ax.transAxes,va="top",fontsize=11)
    ax.set_xlim(-1.5,5.5);grid(ax)
axs[0].set_ylabel("機率密度");axs[-1].legend(loc="upper right")
fig.suptitle("同一個平均值，樣本越多，抽樣結果越集中",fontsize=18)
finish(fig,"01-sample-means","N5/20/100 each 50000 samples from Normal(2,4).")

# 02: bias of variance estimator versus actual estimation MSE.
fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
r=R["estimators"]["records"][0]["variance_estimators"]
xs=np.arange(2);labels=["除以 N","除以 N-1"]; keys=["divide_N","divide_N_minus_1"]
for ax,key,title in [(axs[0],"mean_empirical","估計值的平均"),(axs[1],"mse_empirical","估計變異數的平方誤差")]:
    vv=[r[k][key] for k in keys]
    bars=ax.bar(xs,vv,color=[C["blue"],C["green"]],width=.55)
    ax.bar_label(bars,fmt="%.3f",padding=4);ax.set_xticks(xs,labels);ax.set_title(title)
    ax.set_ylim(0,max(vv)*1.2);grid(ax)
axs[0].axhline(4,color=C["ink"],ls="--",label="母體變異數 4");axs[0].legend(loc="lower right")
axs[1].set_ylabel("MSE")
fig.suptitle("N=5：無偏與較小平方誤差，可以由不同估計式勝出",fontsize=17)
finish(fig,"02-variance-estimators","50000 experiments; biased denominator N versus unbiased N-1.")

# 03: fully calculable decomposition.
fig,axs=plt.subplots(1,2,figsize=(10.8,3.9),layout="constrained")
axs[0].scatter([1,2,3],[1,2,3],s=95,color=C["blue"],zorder=3,label="三次預測")
axs[0].axhline(2,color=C["blue"],ls="--",label="平均預測 2")
axs[0].axhline(2.5,color=C["ink"],label="真值 2.5")
axs[0].set(xticks=[1,2,3],xlabel="重抽資料後，第幾次擬合",ylabel="同一個 x 的預測",ylim=(.5,3.6))
axs[0].legend(loc="upper left");grid(axs[0])
vals=[.25,2/3,.25];bottom=0
for value,name,color in zip(vals,["偏差² = 0.25","變異 = 0.6667","新標籤雜訊 = 0.25"],[C["red"],C["blue"],C["gray"]]):
    axs[1].bar([0],[value],bottom=bottom,color=color,width=.6,label=name)
    axs[1].text(0,bottom+value/2,f"{value:.4f}",ha="center",va="center",color="white")
    bottom+=value
axs[1].set(xlim=(-.7,.7),xticks=[0],xticklabels=["預期新標籤平方誤差"],ylabel="MSE",ylim=(0,1.45))
axs[1].text(0,bottom+.04,f"合計 {bottom:.4f}",ha="center");axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncols=2,fontsize=9)
fig.suptitle("把 [1, 2, 3] 對真值 2.5 的誤差拆開",fontsize=18)
finish(fig,"03-three-predictions","Exact finite-population decomposition: .25 + 2/3 + .25 = 7/6.")

# 04: first 100 datasets from saved 5000.
fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True,layout="constrained")
for ax,d in zip(axs,[1,3,5]):
    key=f"n30_d{d}_lambda0"; pred=F[key+"_coef"][:100]@legvander(qx,d).T
    ax.plot(qx,pred.T,color=C["red"],alpha=.12,lw=.75)
    ax.plot(qx,truth(qx),color=C["ink"],lw=2.2,label="真正函數")
    ax.plot(qx,records[key]["mean_prediction"],color=C["blue"],lw=2,label="5,000 次平均")
    ax.set(title=f"{d} 次曲線；每次 30 點",xlabel="x");grid(ax)
axs[0].set_ylabel("預測 y");axs[0].legend(loc="upper left")
fig.suptitle("資料換一批，學到的曲線就換一條",fontsize=18)
finish(fig,"04-parallel-universes","First 100 fits shown without clipped axes; average over all 5000; n30.")

# 05: bias and variance depend on the query location.
fig,axs=plt.subplots(1,2,figsize=(12.2,4),layout="constrained")
for d,color in zip([1,3,5],[C["amber"],C["blue"],C["green"]]):
    rec=records[f"n30_d{d}_lambda0"]
    axs[0].plot(qx,rec["point_bias_squared"],color=color,label=f"{d} 次曲線")
    axs[1].plot(qx,rec["point_variance"],color=color,label=f"{d} 次曲線")
for ax,title in zip(axs,["平均預測離真值有多遠：偏差²","每次預測散得多開：變異"]):
    ax.set(title=title,xlabel="要預測的位置 x",ylabel="平方誤差");ax.legend();grid(ax)
fig.suptitle("同一個模型，區間兩端和中央的風險不同",fontsize=18)
finish(fig,"05-location-matters","Pointwise empirical bias squared and variance over 5000 n30 fits.")

# 06: complexity against train and expected fresh response MSE.
fig,axs=plt.subplots(1,2,figsize=(12,4.3),layout="constrained")
rows=[records[f"n30_d{d}_lambda0"] for d in range(1,6)];ds=np.arange(1,6)
axs[0].plot(ds,[x["mean_train_mse"] for x in rows],marker="o",color=C["green"],label="訓練誤差")
axs[0].plot(ds,[x["expected_new_y_mse"] for x in rows],marker="o",color=C["blue"],label="預期新標籤誤差")
axs[0].axhline(.09,color=C["gray"],ls="--",label="標籤雜訊 0.09")
axs[0].set(xticks=ds,xlabel="多項式最高次數",ylabel="平均平方誤差",ylim=(0,.39));axs[0].legend();grid(axs[0])
bias=np.array([x["mean_bias_squared"] for x in rows]);var=np.array([x["mean_variance"] for x in rows])
axs[1].bar(ds,bias,color=C["red"],label="偏差²")
axs[1].bar(ds,var,bottom=bias,color=C["blue"],label="變異")
axs[1].bar(ds,np.full(5,.09),bottom=bias+var,color=C["gray"],label="標籤雜訊")
axs[1].set(xticks=ds,xlabel="多項式最高次數",ylabel="預期新標籤 MSE",ylim=(0,.39));axs[1].legend();grid(axs[1])
fig.suptitle("每次 30 點：訓練分數下降，三次曲線的平均新誤差最低",fontsize=18)
finish(fig,"06-complexity-and-error","n30, all degrees 1..5, train MSE and finite-ensemble risk decomposition.")

# 07: learning curves on log scale to preserve extreme values.
fig,axs=plt.subplots(1,2,figsize=(12,4.2),layout="constrained")
for d,color in zip([1,3,5],[C["amber"],C["blue"],C["green"]]):
    rows=[records[f"n{n}_d{d}_lambda0"] for n in [10,30,100]]
    axs[0].plot([10,30,100],[r["expected_new_y_mse"] for r in rows],"-o",color=color,label=f"{d} 次曲線")
    axs[1].plot([10,30,100],[r["mean_bias_squared"] for r in rows],"-o",color=color,label=f"{d} 次：偏差²")
    axs[1].plot([10,30,100],[r["mean_variance"] for r in rows],"--s",color=color,label=f"{d} 次：變異")
axs[0].axhline(.09,color=C["gray"],ls=":",label="標籤雜訊 0.09")
for ax in axs:
    ax.set_xscale("log");ax.set_yscale("log");ax.set_xticks([10,30,100],["10","30","100"]);ax.set_xlabel("每次訓練使用的資料量 N")
    grid(ax);ax.legend(fontsize=9)
axs[0].set_ylabel("預期新標籤 MSE（對數軸）");axs[1].set_ylabel("偏差²／變異（對數軸）")
fig.suptitle("加資料後，複雜模型的排名改變了",fontsize=18)
finish(fig,"07-more-data","Three sample sizes and degrees; logarithmic y axes preserve all finite-ensemble values.")

# 08: keep the rare, severe failures visible.
key="n10_d5_lambda0";risks=F[key+"_truth_mse"];worst=int(risks.argmax())
coef=F[key+"_coef"][worst];pred=legvander(qx,5)@coef
fig,axs=plt.subplots(1,3,figsize=(14,4.2),layout="constrained")
ordered=np.sort(risks);axs[0].plot(ordered,np.arange(1,len(ordered)+1)/len(ordered),color=C["blue"])
axs[0].axvline(np.median(risks),color=C["green"],ls="--",label=f"中位數 {np.median(risks):.3f}")
axs[0].axvline(risks.mean(),color=C["red"],ls="--",label=f"平均 {risks.mean():.1f}")
axs[0].set(xscale="log",xlabel="對真函數的 MSE（對數軸）",ylabel="累積比例",title="5,000 次的誤差分布");axs[0].legend(loc="lower right");grid(axs[0])
x=D["x"][worst,:10];y=D["y"][worst,:10]
axs[1].axvspan(x.min(),x.max(),color=C["gray"],alpha=.12,label="訓練 x 的涵蓋區")
axs[1].plot(qx,pred,color=C["red"],label="五次擬合")
axs[1].plot(qx,truth(qx),color=C["ink"],label="真函數")
axs[1].scatter(x,y,color=C["blue"],s=24,zorder=3)
axs[1].set_yscale("symlog",linthresh=2);axs[1].set(xlabel="x",ylabel="y（±2 內線性，其外對數）",title=f"最壞一批：索引 {worst}");axs[1].legend(fontsize=9);grid(axs[1])
running=np.cumsum(risks)/np.arange(1,len(risks)+1)
axs[2].plot(np.arange(1,len(risks)+1),running,color=C["red"])
axs[2].set(yscale="log",xlabel="納入幾次擬合",ylabel="累積平均 MSE（對數軸）",title="極端抽樣會拉動平均");grid(axs[2])
fig.suptitle("10 點擬合五次曲線：少數抽樣的代價很大",fontsize=18)
finish(fig,"08-rare-failures","All 5000 risks; full worst-fit curve on symmetric-log y axis; no observations discarded.")

# 09: same exact datasets, changing only ridge strength.
fig,axs=plt.subplots(1,2,figsize=(12.4,4.3),layout="constrained")
ks=["n10_d5_lambda0"]+[f"n10_d5_lambda{v:g}" for v in [.001,.01,.1,1.]]
labs=["0","0.001","0.01","0.1","1"];pos=np.arange(5)
for field,label,color,marker in [("expected_new_y_mse","新標籤誤差",C["ink"],"o"),("mean_bias_squared","偏差²",C["red"],"s"),("mean_variance","變異",C["blue"],"^")]:
    axs[0].plot(pos,[records[k][field] for k in ks],marker=marker,label=label,color=color)
axs[0].set(xticks=pos,xticklabels=labs,yscale="log",xlabel="λ（等距列出五個設定）",ylabel="平方誤差（對數軸）");axs[0].legend();grid(axs[0])
for k,label,color in zip([ks[0],ks[2],ks[4]],["λ=0","λ=0.01","λ=1"],[C["red"],C["blue"],C["green"]]):
    axs[1].plot(qx,legvander(qx,5)@F[k+"_coef"][worst],label=label,color=color)
axs[1].plot(qx,truth(qx),color=C["ink"],ls="--",label="真函數")
axs[1].scatter(x,y,color=C["gray"],s=20,zorder=3)
axs[1].set_yscale("symlog",linthresh=2)
axs[1].set(xlabel="x",ylabel="y（±2 內線性，其外對數）",title="固定剛才最壞的同一批資料");axs[1].legend();grid(axs[1])
fig.suptitle("係數加上代價後，曲線對少量資料的反應改變了",fontsize=18)
finish(fig,"09-ridge-on-same-data","L2 on nonintercept Legendre coefficients; mean-MSE normalization; same 5000 n10 datasets.")

# 10: exact analytic values at fixed design.
fig,axs=plt.subplots(1,2,figsize=(12,4.1),layout="constrained")
for row,color in zip(R["fixed_design"]["records"],[C["amber"],C["blue"],C["green"]]):
    d=row["degree"];axs[0].plot(qx,row["mean_prediction_theory"],label=f"{d} 次的解析平均",color=color)
    axs[1].plot(qx,row["point_variance_theory"],label=f"{d} 次：解析式",color=color)
    pred=FIX[f"coef_degree{d}"]@legvander(qx,d).T
    axs[1].plot(qx[::10],pred.var(axis=0)[::10],".",color=color,ms=6)
axs[0].plot(qx,truth(qx),color=C["ink"],ls="--",label="真函數")
axs[0].scatter(FIX["x"],truth(FIX["x"]),color=C["ink"],s=20,zorder=3)
for ax in axs:ax.set_xlabel("x");ax.legend(fontsize=9);grid(ax)
axs[0].set_ylabel("預測的平均");axs[1].set_ylabel("預測變異");axs[1].set_title("實線：解析；圓點：5,000 次實跑")
fig.suptitle("固定十個 x，只重抽標籤雜訊，可以直接算出平均與變異",fontsize=18)
finish(fig,"10-fixed-design","Fixed evenly spaced x; projection-matrix analytic moments versus 5000 realized fits.")

# 11: selection optimism compared with a declared candidate.
fig,axs=plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
g=R["selection"]["candidate_groups"]
labels=["先指定一組","比較 5 組","比較 10 組","比較 25 組"]
validation=[R["selection"]["declared_validation_mse"]]+[x["selected_validation_mse"] for x in g]
fresh=[R["selection"]["declared_expected_fresh_y_mse"]]+[x["selected_expected_fresh_y_mse"] for x in g]
pos=np.arange(4)
a=axs[0].bar(pos-.18,validation,width=.36,color=C["blue"],label="驗證集分數")
b=axs[0].bar(pos+.18,fresh,width=.36,color=C["amber"],label="相同模型的新標籤預期誤差")
axs[0].set(xticks=pos,xticklabels=labels,ylim=(0,.135),ylabel="600 次實驗的平均 MSE")
axs[0].bar_label(a,fmt="%.4f",padding=3,fontsize=8);axs[0].bar_label(b,fmt="%.4f",padding=3,fontsize=8);axs[0].legend(loc="upper center",bbox_to_anchor=(.5,-.12),fontsize=9);grid(axs[0])
vals=np.array(fresh)-np.array(validation)
bars=axs[1].bar(pos,vals,color=[C["gray"],C["red"],C["red"],C["red"]])
axs[1].bar_label(bars,fmt="%.4f",padding=4);axs[1].axhline(0,color=C["gray"],lw=.8)
axs[1].set(xticks=pos,xticklabels=labels,ylabel="新誤差 - 被選中的驗證分數",ylim=(-.002,.014))
grid(axs[1]);fig.suptitle("同一份驗證資料挑贏家，贏家的分數會偏樂觀",fontsize=18)
finish(fig,"11-selection-optimism","600 repeated actual train/validation selections; fresh-y expectation evaluated on fixed 201-point grid.")

# 12: cross validation scores, all three folds and the mean.
rows=R["cross_validation"]["records"]
top=np.argsort([r["mean_cv_mse"] for r in rows])[:8]
mat=np.array([rows[k]["fold_mse"]+[rows[k]["mean_cv_mse"]] for k in top])
labels=[f'd={rows[k]["degree"]}, λ={rows[k]["lambda"]:g}' for k in top]
fig,ax=plt.subplots(figsize=(9.5,5.5),layout="constrained")
im=ax.imshow(mat,cmap="Blues",aspect="auto",vmin=0,vmax=mat.max())
for i in range(mat.shape[0]):
    for j in range(4):ax.text(j,i,f"{mat[i,j]:.4f}",ha="center",va="center",color="white" if mat[i,j]>.6*mat.max() else C["ink"],fontsize=12)
ax.set_xticks(range(4),["第 1 折","第 2 折","第 3 折","三折平均"]);ax.set_yticks(range(8),labels)
ax.set_title("25 組候選中的前 8 名；每折 40 點訓練、20 點驗證",pad=16)
ax.tick_params(length=0);fig.colorbar(im,ax=ax,label="驗證 MSE",shrink=.8)
finish(fig,"12-cross-validation","Three-fold CV top8 of25 candidates; all per-fold scores retained in output arrays and JSON.")

# 13: refit all 60, then evaluate test 2000.
fig,axs=plt.subplots(1,2,figsize=(12,4.3),layout="constrained")
for fold,color in zip(CV["folds"],[C["blue"],C["green"],C["amber"]]):
    axs[0].scatter(CV["x"][fold],CV["y"][fold],s=22,color=color,alpha=.75)
choice=R["cross_validation"]["selected"]
axs[0].plot(qx,legvander(qx,choice["degree"])@CV["final_coef"],color=C["red"],lw=2.5,label="用全部 60 點重訓")
axs[0].plot(qx,truth(qx),color=C["ink"],ls="--",lw=1.8,label="真函數")
axs[0].set(xlabel="x",ylabel="y",title=f'選到 d={choice["degree"]}, λ={choice["lambda"]:g}');axs[0].legend();grid(axs[0])
residual=CV["test_prediction"]-CV["test_y"]
axs[1].hist(residual,bins=45,color=C["blue"],alpha=.8)
axs[1].axvline(0,color=C["ink"],ls="--")
axs[1].set(xlabel="預測 - 新標籤",ylabel="筆數",title=f'最後 2,000 筆測試 MSE = {R["cross_validation"]["untouched_test_mse"]:.5f}');grid(axs[1])
fig.suptitle("先選設定，再重訓，最後才看保留的測試資料",fontsize=18)
finish(fig,"13-refit-and-test","CV selection fixed before test draw; final fit uses all60; untouched test2000.")

# 14: an optimization problem with a model capable of exact fitting.
fig,axs=plt.subplots(1,2,figsize=(11.5,4.2),layout="constrained")
trace=R["optimization"]["trace"]
axs[0].plot([x["step"] for x in trace],[x["loss"] for x in trace],color=C["blue"])
axs[0].set(yscale="log",xlabel="梯度下降更新次數",ylabel="訓練 MSE（對數軸）",title="同一個一次模型");grid(axs[0])
xx=np.linspace(-1,1,21)
for step,color in zip([0,5,100],[C["red"],C["amber"],C["blue"]]):
    row=trace[step];axs[1].plot(xx,row["intercept"]+row["slope"]*xx,color=color,label=f"第 {step} 次更新")
axs[1].scatter(xx,1+2*xx,s=25,facecolor="none",edgecolor=C["ink"],label="資料：y=1+2x",zorder=3)
axs[1].set(xlabel="x",ylabel="y");axs[1].legend();grid(axs[1])
fig.suptitle("模型裝得下答案時，先把最佳化做完",fontsize=18)
finish(fig,"14-optimization","100 actual gradient updates for a noiseless linear target; exact least-squares solution retained.")

(OUT/"figures.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"figures":len(manifest),"paths":manifest},ensure_ascii=False))
