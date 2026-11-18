"""Figures from saved Structured/Gibbs experiments; no training."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter,LogLocator,ScalarFormatter
sys.path.insert(0,str(Path(__file__).parent))
import structured_gibbs2017 as sg
ROOT=Path("experiments/output/structured-gibbs-2017")
OUT=Path("assets/diagrams/structured-gibbs-2017");OUT.mkdir(parents=True,exist_ok=True)
FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
 font_manager.fontManager.addfont(str(FONT))
 plt.rcParams["font.family"]=["DejaVu Sans",font_manager.FontProperties(fname=str(FONT)).get_name()]
 plt.rcParams["mathtext.fontset"]="dejavusans"
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":12,"figure.dpi":140,"savefig.dpi":160,"axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})
COL=["#155f91","#b44d32","#3b875a","#925a9c","#c08018"]
C=ListedColormap(["#172a3a","#f3f7fa"])
R=json.loads((ROOT/"results.json").read_text(encoding="utf-8"))
M=json.loads((ROOT/"mechanisms.json").read_text(encoding="utf-8"))
Z=np.load(ROOT/"mechanisms.npz")
ST=sg.STATES
manifest=[]
def save(fig,name,title,alt):
 fig.savefig(OUT/(name+".png"),bbox_inches="tight",facecolor="white")
 plt.close(fig)
 from PIL import Image
 with Image.open(OUT/(name+".png")) as im:wh=im.size
 manifest.append({"id":name,"path":str(OUT/(name+".png")).replace("\\","/"),"width":wh[0],"height":wh[1],"title":title,"alt":alt})
def bw(ax,y,title="",tiny=False):
 a=np.asarray(y)
 if a.size==4:a=a[[2,3,0,1]].reshape(2,2)
 else:a=a.reshape(3,3)
 ax.imshow(a,cmap=C,vmin=-1,vmax=1,interpolation="nearest")
 ax.set_xticks(np.arange(-.5,a.shape[1],1),minor=True);ax.set_yticks(np.arange(-.5,a.shape[0],1),minor=True)
 ax.grid(which="minor",color="#bdc7ce",linewidth=1);ax.tick_params(which="both",bottom=False,left=False,labelbottom=False,labelleft=False)
 if tiny:
  for r in range(2):
   for c in range(2):
    j=[[2,3],[0,1]][r][c]
    ax.text(c,r,f"y{j+1}\n{int(a[r,c]):+d}",ha="center",va="center",color="white" if a[r,c]<0 else "#172a3a",fontsize=11)
 ax.set_title(title)
def metric_rows():
 rows=[]
 for rs in R["results"]:
  for run in rs["runs"]:
   es=run.get("estimates",{"raw":run})
   for est,q in es.items():rows.append((rs["seed"],run["method"],est,q))
 return rows
rows=metric_rows()
types=[("exact_perceptron","raw"),("exact_perceptron","averaged"),("gibbs5_perceptron","raw"),("gibbs5_perceptron","averaged"),("conditional_likelihood","raw")]
labels=["精確 P\n原權重","精確 P\n平均權重","短鏈 P\n原權重","短鏈 P\n平均權重","條件 MLE"]
D=np.load(ROOT/"data-s11.npz")
A=np.load(ROOT/"exact_perceptron-s11.npz")
G=np.load(ROOT/"gibbs5_perceptron-s11.npz")
L=np.load(ROOT/"conditional_likelihood-s11.npz")
# 01 same input, different joint features
ix=int(D["test_xid"][0]);truth=int(D["test_yid"][0])
cand=[ix,truth,0,511]
fig,axs=plt.subplots(1,5,figsize=(13,3.4))
bw(axs[0],ST[ix],"觀測 x")
for ax,j,lab in zip(axs[1:],cand,["照抄 x","真實 y","全黑","全白"]):
 f=sg.FEATURES[ix,j];bw(ax,ST[j],lab)
 ax.set_xlabel(f"φ=({f[0]:.0f}, {f[1]:.0f}, {f[2]:.0f})\nF={f@sg.TRUE_W:.3f}")
fig.suptitle("同一張 x，候選 y 改變時，三個特徵一起改變",y=1.04)
save(fig,"01-joint-features","同一輸入的候選特徵","觀測圖與四個候選圖，下方列出一致像素、相鄰像素乘積、白黑偏向及分數")
# 02 a real perceptron update
k=int(np.flatnonzero((np.any(A["delta"]!=0,axis=1))&(np.linalg.norm(A["weights"][:-1],axis=1)>0))[0])
xi=int(A["input_xid"][k]);yi=int(A["true_yid"][k]);pi=int(A["predicted"][k])
fig=plt.figure(figsize=(12,5));gs=fig.add_gridspec(2,4,width_ratios=[1,1,1,1.5])
for col,(j,title) in enumerate([(xi,"觀測 x"),(yi,"標註 y*"),(pi,"目前最高分 ŷ")]):bw(fig.add_subplot(gs[0,col]),ST[j],title)
ax=fig.add_subplot(gs[1,:3]);v=np.stack([sg.FEATURES[xi,yi],sg.FEATURES[xi,pi],A["delta"][k]])
for j in range(3):ax.bar(np.arange(3)+(j-1)*.24,v[j],.24,label=["φ(x,y*)","φ(x,ŷ)","更新 Δφ"][j],color=COL[j])
ax.set_xticks(range(3),["x·y","相鄰 y·y","Σy"]);ax.axhline(0,color="black",lw=.7);ax.legend(ncol=3,fontsize=10)
ax=fig.add_subplot(gs[:,3]);ax.axis("off")
ax.text(0,.85,f"seed 11，呈現第 {k+1} 筆\n\n更新前 w\n{A['weights'][k].astype(int)}\n\nΔφ\n{A['delta'][k].astype(int)}\n\n更新後 w\n{A['weights'][k+1].astype(int)}\n\nw·Δφ={A['mistaken_margin'][k]:.0f}",va="top",linespacing=1.6)
fig.tight_layout()
save(fig,"02-perceptron-update","實際一次更新","一筆保存的真實訓練步驟，觀測、標註與預測圖，三項特徵差和更新前後權重")
# 03 angle
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
W=Z["angle_weights"]
axs[0].plot(W[:,0],W[:,1],"-o",markersize=2,color=COL[0])
for n in [0,1,2,51]:axs[0].annotate(str(n),(W[n,0],W[n,1]),xytext=((-12,-18) if n==0 else (5,8)),textcoords="offset points")
axs[0].axhline(0,color="gray",lw=.8);axs[0].set(xlabel="w₁",ylabel="w₂",title="51 次更新，終點 (51, −50)")
t=np.arange(1,52);axs[1].plot(t,Z["angle_cosine"],label="實際 cos(夾角)",color=COL[0])
axs[1].plot(t,np.sqrt(t)/np.sqrt(10001),"--",label="證明中的下界 √k / R",color=COL[1])
axs[1].scatter([1,2],Z["angle_cosine"][:2],color=COL[1],zorder=5)
axs[1].set(xlabel="累計更新 k",ylabel="相對分隔向量 (1,0) 的 cosine",title="第 2 步的夾角先變大");axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=1,fontsize=10)
fig.tight_layout()
save(fig,"03-angle-bound","更新角度與下界","左圖是兩維權重的 51 次更新軌跡，右圖實際 cosine 第一步 0.707、第二步 0.0202，隨 k 增長的只是證明下界")
# 04 training curves five estimates
fig,axs=plt.subplots(2,3,figsize=(14,8),sharex=True,sharey=True)
for j,(method,est) in enumerate(types):
 ax=axs.flat[j]
 for si,rs in enumerate(R["results"]):
  run=next(q for q in rs["runs"] if q["method"]==method);q=run.get("estimates",{"raw":run})[est]
  h=[e["dev"]["map_pixel_accuracy"] for e in q["history"]]
  ax.plot(h,color=COL[si],label=f"seed {rs['seed']}")
  ep=q["selected_epoch"];ax.scatter(ep,h[ep],s=35,color=COL[si],edgecolor="black",zorder=4)
 ax.set_title(labels[j].replace("\n"," / "));ax.set(xlabel="epoch",ylabel="dev MAP 像素正確率");ax.yaxis.set_major_formatter(PercentFormatter(1))
axs.flat[5].axis("off");axs.flat[5].legend(*axs.flat[0].get_legend_handles_labels(),loc="center",frameon=False)
axs.flat[5].text(.05,.2,"每條線為一個 seed。\n圓點：依 dev 規則選出的 epoch。\n平均權重取自同一訓練軌跡。",transform=axs.flat[5].transAxes)
fig.tight_layout()
save(fig,"04-training-curves","保存的驗證曲線","五種權重估計各有三個 seed 的完整 dev 像素正確率曲線與選模停點")
# 05 final metrics
fig,axs=plt.subplots(1,2,figsize=(13,5))
for ax,key,title in zip(axs,["map_pixel_accuracy","map_image_accuracy"],["逐像素答對","整張圖全對"]):
 vals=np.array([[q["metrics"]["test"][key] for s,m,e,q in rows if (m,e)==typ] for typ in types])*100
 ax.bar(range(5),vals.mean(1),color=COL,alpha=.55)
 for j in range(5):ax.scatter(j+np.array([-.13,0,.13]),vals[j],color="black",s=20,zorder=4)
 base=[rs["baseline"]["test"]["input_pixel_accuracy" if "pixel" in key else "input_image_accuracy"] for rs in R["results"]]
 ax.axhline(np.mean(base)*100,color="gray",ls="--",label="照抄輸入：三 seed 平均")
 ax.set_xticks(range(5),labels);ax.set(ylabel="test 正確率（%）",title=title);ax.legend(fontsize=9)
fig.tight_layout()
save(fig,"05-test-metrics","兩種評分下的測試排名","五種估計的測試逐像素與整圖正確率，柱為三 seed 平均，黑點為各 seed，虛線為輸入基準")
# 06 NLL and confidence
fig,axs=plt.subplots(1,2,figsize=(13,5))
nll=np.array([[q["metrics"]["test"]["nll"] for s,m,e,q in rows if (m,e)==typ] for typ in types])
axs[0].bar(range(5),nll.mean(1),color=COL,alpha=.65)
for j in range(5):axs[0].scatter(j+np.array([-.12,0,.12]),nll[j],c="black",s=20)
axs[0].set_xticks(range(5),labels);axs[0].set(ylabel="每張 test 圖的平均 NLL",title="分數尺度也影響機率品質")
for prob,name,c in [(A["averaged_test_probabilities"],"精確 P 平均",COL[0]),(G["averaged_test_probabilities"],"短鏈 P 平均",COL[1]),(L["test_probabilities"],"條件 MLE",COL[2])]:
 axs[1].hist(prob.max(1),bins=np.linspace(0,1,26),density=False,histtype="step",linewidth=2,label=name,color=c)
axs[1].set(xlabel="模型給最高機率整張圖的機率",ylabel="張數（seed 11 test 共 2,048 張）",title="perceptron 分數經 softmax 後偏尖");axs[1].legend()
fig.tight_layout()
save(fig,"06-nll-confidence","機率與判對率","左圖三 seed NLL，右圖 seed 11 三種模型給最高機率候選的信心分布")
# 07 real reconstructions use varied disagreement samples
pm=A["averaged_test_map_id"];pg=G["averaged_test_map_id"];pl=L["test_map_id"];ml=L["test_pixel_prediction"]
candidate=np.flatnonzero((pm!=pg)|(pm!=pl))
selected=[]
for i in candidate:
 if len(selected)<6 and len(set([int(D["test_xid"][i]),int(D["test_yid"][i]),int(pm[i]),int(pg[i]),int(pl[i])]))>=3:selected.append(int(i))
 if len(selected)==6:break
fig,axs=plt.subplots(6,7,figsize=(12,11))
for ri,i in enumerate(selected):
 images=[ST[D["test_xid"][i]],ST[D["test_yid"][i]],ST[pm[i]],ST[pg[i]],ST[pl[i]],ml[i],sg.evaluate(sg.TRUE_W,D["test_xid"][[i]],D["test_yid"][[i]],True)[1]["pixel_prediction"][0]]
 for cj,y in enumerate(images):
  bw(axs[ri,cj],y,["觀測","標註","精確 P 平均","短鏈 P 平均","MLE MAP","MLE 逐像素","真分布逐像素"][cj] if ri==0 else "")
  if cj==0:axs[ri,cj].set_ylabel(f"test[{i}]")
  if cj>=2:axs[ri,cj].set_xlabel(f"{np.sum(y==ST[D['test_yid'][i]])}/9")
fig.tight_layout()
save(fig,"07-reconstructions","同一張圖的重建差異","六個模型有分歧的 seed 11 測試樣本，每列列出輸入、標註、五種重建與答對像素數；依分歧挑圖")
# 08 approximate inference violations
fig,axs=plt.subplots(1,2,figsize=(12,4.8))
for si,s in enumerate(sg.SEEDS):
 g=np.load(ROOT/f"gibbs5_perceptron-s{s}.npz");gap=g["score_gap"];inner=g["mistaken_margin"]
 axs[0].bar(si-.17,np.count_nonzero(gap>1e-12),.34,color=COL[0],label="找到的候選非最高分" if si==0 else None)
 axs[0].bar(si+.17,np.count_nonzero(inner>1e-12),.34,color=COL[1],label="w·Δφ > 0" if si==0 else None)
 axs[1].hist(gap[gap>1e-12],bins=np.arange(0,130,4),histtype="step",lw=1.8,label=f"seed {s}",color=COL[si])
axs[0].set_xticks(range(3),["11","29","47"]);axs[0].set(xlabel="seed",ylabel="10,240 筆呈現中的次數",title="短鏈會改變證明用到的條件");axs[0].legend(fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.22),ncol=2)
axs[1].set(xlabel="精確最大分數 − 短鏈找到的分數",ylabel="次數",title="只畫分數差大於 0 的步驟");axs[1].legend()
fig.tight_layout()
save(fig,"08-short-chain-gaps","短鏈推論的訓練差異","每個 seed 的非最大候選次數與正內積次數，以及正分數差的直方圖")
# 09 scale, same MAP but different NLL
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
scales=np.logspace(-2,1,61);scale_metrics={}
for method,est,lab,col in [("exact_perceptron","averaged","精確 P 平均",COL[0]),("conditional_likelihood","raw","條件 MLE",COL[2])]:
 q=next(q for s,m,e,q in rows if s==11 and (m,e)==(method,est));w=np.array(q["selected_weight"])
 metrics=[sg.evaluate(c*w,D["test_xid"],D["test_yid"]) for c in scales]
 scale_metrics[lab]=metrics
 axs[0].semilogx(scales,[m["nll"] for m in metrics],label=lab,color=col)
 axs[1].semilogx(scales,[m["map_pixel_accuracy"]*100 for m in metrics],label=lab+" / MAP",color=col)
 axs[1].semilogx(scales,[m["marginal_pixel_accuracy"]*100 for m in metrics],"--",label=lab+" / 逐像素",color=col)
for ax in axs:ax.axvline(1,color="gray",ls=":");ax.set_xlabel("把三個權重同乘 c（正數）");ax.legend(fontsize=9)
axs[0].set(ylabel="test NLL",title="正倍率不變更分數排序");axs[1].set(ylabel="test 像素正確率（%）",title="逐像素決策會受分布尖銳度影響")
fig.tight_layout()
save(fig,"09-score-scaling","權重尺度與機率","seed 11 固定權重正比例縮放，左 NLL，右 MAP 和邊際決策的像素正確率")
# 10 all 16 states
fig,axs=plt.subplots(4,4,figsize=(9,10))
for j,ax in enumerate(axs.flat):
 bw(ax,Z["tiny_states"][j],f"ID {j} · F={Z['tiny_scores'][j]:.1f}")
 ax.set_xlabel(f"P={Z['tiny_probability'][j]:.5f}")
fig.suptitle("2×2：完整列出 16 張候選圖",fontsize=17);fig.tight_layout()
save(fig,"10-sixteen-states","16 種輸出全部攤開","2×2 黑白圖的全部 16 個狀態，每格列出精確分數與正規化機率")
# 11 conditional first site
fig,axs=plt.subplots(1,3,figsize=(11,4))
y=Z["tiny_x"].copy()
for ax,value,p,score in zip(axs[:2],[-1,1],[1-M["first_sweep"][0]["p_plus"],M["first_sweep"][0]["p_plus"]],M["first_sweep"][0]["candidate_scores"]):
 q=y.copy();q[0]=value;bw(ax,q,f"y₁={value:+d}",True);ax.set_xlabel(f"F={score:.1f}\n條件機率={p:.6f}")
ax=axs[2];h=np.linspace(-2,2,200);ax.plot(h,1/(1+np.exp(-2*h)),color=COL[0]);ax.scatter([-1.1],[M["first_sweep"][0]["p_plus"]],color=COL[1]);ax.set(xlabel="局部場 h = 0.1x₁ + 0.5Σ鄰居",ylabel="P(y₁=+1 | 其餘)",title="sigmoid(2h)");ax.grid(alpha=.2)
fig.tight_layout()
save(fig,"11-local-conditional","只剩兩個候選的條件機率","第一個像素保持其餘三點不變，分數 0.4 與 -1.8 導出 P(+1)=0.0997505")
# 12 first complete sweep
fig,axs=plt.subplots(1,5,figsize=(13,3.6))
bw(axs[0],Z["tiny_x"],"初始狀態",True)
for ax,step in zip(axs[1:],M["first_sweep"]):
 bw(ax,step["after"],f"更新 y{step['coordinate']}",True)
 ax.set_xlabel(f"P(+1)={step['p_plus']:.3f}\nu={step['uniform']:.1f}")
fig.suptitle("新抽到的值立即留在陣列，供下一個位置使用",y=1.04);fig.tight_layout()
save(fig,"12-first-sweep","完整一次逐點掃描","四步使用自訂均勻亂數 0.5、0.2、0.6、0.8，狀態由 -1,-1,-1,+1 走到 -1,+1,-1,-1")
# 13 sampling frequencies
fig,axs=plt.subplots(1,2,figsize=(13,4.8))
x=np.arange(16)
for n,col in [(100,COL[1]),(1000,COL[2]),(100000,COL[0])]:
 counts=np.bincount(Z["chain_start0"][:n],minlength=16)/n
 axs[0].plot(x,counts,"o-",label=f"{n:,} samples",color=col,markersize=3)
axs[0].plot(x,Z["tiny_probability"],"k--",label="精確機率");axs[0].set(xlabel="狀態 ID",ylabel="比例",title="每掃完一輪，記錄一次完整狀態");axs[0].set_xticks(x);axs[0].legend(fontsize=9)
for start,col in zip(["0","8","15"],COL):
 records=M["sampling"][start];axs[1].loglog([q["samples"] for q in records],[q["tv"] for q in records],"o-",label=f"起點 ID {start}",color=col)
axs[1].set(xlabel="累計樣本數",ylabel="經驗頻率與精確分布的 TV",title="同一組亂數、三種起點");axs[1].legend()
fig.tight_layout()
save(fig,"13-frequency-convergence","樣本頻率逐步接近分布","左圖全黑起點的 100、1000、100000 個樣本頻率，右圖三起點的總變差距離")
# 14 stationary distributions
fig,axs=plt.subplots(1,2,figsize=(13,4.8))
x=np.arange(16);p=Z["tiny_probability"]
for j,(a,lab,col) in enumerate([(p,"目標 π",COL[0]),(Z["stationary_systematic_sweep"],"逐點新值",COL[2]),(Z["stationary_stale_parallel"],"全部用舊值平行更新",COL[1])]):
 axs[0].bar(x+(j-1)*.25,a,.25,label=lab,color=col,alpha=.8)
axs[0].set_xticks(x);axs[0].set(xlabel="狀態 ID",ylabel="穩態機率",title="stale 平行更新收斂到另一個分布");axs[0].legend(fontsize=9)
names=["random_scan","systematic_sweep","checkerboard_sweep","stale_parallel"]
lab=["隨機一點","依序新值","棋盤兩色","全部舊值"]
for j,(name,col) in enumerate(zip(names,COL)):
 axs[1].bar(j,M["kernels"][name]["stationary_tv_from_target"],color=col)
axs[1].set_xticks(range(4),lab);axs[1].set(ylabel="穩態與目標 π 的 TV",title="以 16×16 轉移矩陣精確求解")
fig.tight_layout()
save(fig,"14-scan-stationarity","更新次序與穩態","左圖目標、順序掃描與舊值平行掃描的 16-state 分布，右圖四種更新法的穩態偏差")
# 15 reversibility matrices
fig,axs=plt.subplots(1,3,figsize=(13,4))
maxv=.022
for ax,name,title in zip(axs,["random_scan","systematic_sweep","stale_parallel"],["隨機一點","依序完整一輪","全部用舊值"]):
 flux=p[:,None]*Z["kernel_"+name];err=flux-flux.T
 im=ax.imshow(err,cmap="coolwarm",vmin=-maxv,vmax=maxv,origin="lower")
 ax.set(title=title,xlabel="到達狀態",ylabel="出發狀態");ax.set_xticks([0,5,10,15]);ax.set_yticks([0,5,10,15])
fig.colorbar(im,ax=axs.ravel().tolist(),fraction=.022,pad=.02,label="πᵢ Kᵢⱼ − πⱼ Kⱼᵢ")
save(fig,"15-detailed-balance","穩態與逐對流量","三種轉移法的正反流量差矩陣；順序掃描有穩態但單輪流量不逐對對稱")
# 16 mixing and sharper distributions
fig,axs=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
times=Z["mix_times"]
for ax,c in zip(axs.flat,[.25,1,4,16]):
 target=Z[f"target_c{c:g}"];dist=Z[f"mix_c{c:g}"]
 for j,(lab,col) in enumerate([("全黑起點",COL[0]),("全白起點",COL[1])]):
  tv=.5*np.abs(dist[j]-target).sum(1)
  ax.semilogx(np.maximum(times,1),tv,label=lab,color=col)
 ax.set(title=f"c={c:g}；最高機率={target.max():.4f}",xlabel="完整掃描輪數",ylabel="目前分布與目標的 TV")
 ax.legend(fontsize=10);ax.grid(alpha=.2)
fig.tight_layout()
save(fig,"16-sharpening-mixing","分布變尖與混合速度","四種正倍率 c、兩種起點的精確分布演化；c=16 全白起點到十萬輪仍接近 TV=1")
# 17 exit vs mode
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
cs=[r["c"] for r in M["sharpening"]]
axs[0].plot(cs,[r["mode_probability"] for r in M["sharpening"]],"o-",color=COL[0])
axs[0].set(xscale="log",xlabel="c",ylabel="最高分狀態機率",title="目標變得集中")
axs[1].loglog(cs,[r["leave_all_plus_per_sweep"] for r in M["sharpening"]],"o-",color=COL[1])
axs[1].set(xlabel="c",ylabel="一輪後不在全白狀態的機率",title="跨出次佳狀態卻更難")
for ax in axs:ax.set_xticks(cs,[str(c) for c in cs]);ax.grid(alpha=.2)
fig.tight_layout()
save(fig,"17-sharpening-exit","最高機率與離開次佳狀態","左邊最高分狀態的目標機率，右邊全白起點一輪後移到其他狀態的機率")
# 18 accepted-only jump
fig,axs=plt.subplots(1,2,figsize=(12,4.7))
axs[0].bar(x-.18,p,.36,label="保留拒絕：正確目標",color=COL[0])
axs[0].bar(x+.18,Z["accepted_only_stationary"],.36,label="只記接受的跳步",color=COL[1])
axs[0].set(xlabel="狀態 ID",ylabel="穩態比例",title="省略留在原地的紀錄，頻率會改變");axs[0].legend(fontsize=9);axs[0].set_xticks(x)
axs[1].bar(x,np.diag(Z["kernel_metropolis_step"]),color=COL[2])
axs[1].set(xlabel="狀態 ID",ylabel="本步留在原狀態的機率",title="高分狀態本來就常拒絕翻轉");axs[1].set_xticks(x)
fig.tight_layout()
save(fig,"18-metropolis-rejections","拒絕時仍記錄原狀態","正確 Metropolis 分布和只保留接受跳步的穩態對照；右圖各狀態自我轉移機率")
# 19 periodicity
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
uniform=np.ones(16)/16;t=np.arange(21);even=(Z["tiny_states"]==1).sum(1)%2==0
for name,lab,col in [("metropolis_step","每次強制翻一點",COL[1]),("random_scan","Gibbs 隨機一點",COL[0])]:
 arr=Z["zero_"+name];axs[0].plot(t,.5*np.abs(arr-uniform).sum(1),"o-",label=lab,color=col,markersize=3)
 axs[1].plot(t,arr[:,even].sum(1),"o-",label=lab,color=col,markersize=3)
axs[0].set(xlabel="單點更新數",ylabel="與均勻分布的 TV",title="c=0：所有分數相同")
axs[1].set(xlabel="單點更新數",ylabel="白點數為偶數的機率",title="強制翻轉的奇偶來回");axs[1].axhline(.5,color="gray",ls="--")
for ax in axs:ax.legend(fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.22),ncol=2)
fig.tight_layout()
save(fig,"19-periodicity","均勻目標仍可能週期振盪","同為均勻目標，強制翻轉的 TV 停在 0.5 並奇偶交替，Gibbs 允許留在原地而收斂")
# 20 Karpathy half coupling
fig,ax=plt.subplots(figsize=(10,4.5))
ax.bar(x-.18,p,.36,label="畫面式子：完整係數",color=COL[0])
ax.bar(x+.18,Z["karpathy_half_target"],.36,label="程式接受率：一半係數",color=COL[1])
ax.set_xticks(x);ax.set(xlabel="狀態 ID",ylabel="目標機率",title="把同一接受率放回 2×2 圖，會對應哪個分布？");ax.legend()
fig.tight_layout()
save(fig,"20-demo-couplings","網頁程式的係數","原式完整係數與依網頁接受率推得的一半係數，在 16 個狀態上的目標機率")
# 21 higher order
fig,axs=plt.subplots(1,2,figsize=(12,4.3))
bits=Z["parity_states"];target=Z["parity_target"];pred=Z["parity_fit"]
im=axs[0].imshow(bits.T,cmap="coolwarm",vmin=-1,vmax=1,aspect="auto")
axs[0].set_xticks(range(8),[str(i) for i in range(8)]);axs[0].set_yticks(range(3),["y₁","y₂","y₃"]);axs[0].set_title("8 個三位元狀態")
for i in range(8):
 for j in range(3):axs[0].text(i,j,f"{bits[i,j]:+d}",ha="center",va="center",color="white")
axs[1].plot(range(8),target,"o-",label="三階分數 y₁y₂y₃",color=COL[0]);axs[1].plot(range(8),pred,"s--",label="常數＋所有一階／二階項最佳擬合",color=COL[1])
axs[1].set(xlabel="狀態 ID",ylabel="分數",title="七個低階特徵擬合後仍為 0");axs[1].legend(fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.22),ncol=1)
fig.tight_layout()
save(fig,"21-higher-order","三階因子的作用","三個二元變量的全部狀態；三階乘積分數與所有常數一階二階特徵的最小平方擬合")
# 22 exact population risk
fig,ax=plt.subplots(figsize=(10,6))
pop=M["population"]
for name,lab,col,marker in [("input","照抄輸入","#666666","x"),("oracle_map","真分布 MAP",COL[0],"*"),("oracle_marginal","真分布逐像素",COL[2],"*")]:
 r=pop[name];ax.scatter(r["pixel_accuracy"]*100,r["image_accuracy"]*100,s=140 if marker=="*" else 70,marker=marker,c=col,label=lab,zorder=5)
for j,typ in enumerate(types):
 points=[q["map"] for q in pop["learned"] if (q["method"],q["estimate"])==typ]
 ax.scatter([q["pixel_accuracy"]*100 for q in points],[q["image_accuracy"]*100 for q in points],s=50,c=COL[j],marker=["o","s","^","D","v"][j],label=labels[j].replace("\n"," / "))
ax.set(xlabel="母體期望：逐像素正確率（%）",ylabel="母體期望：整張圖全對（%）",title="對 512×512 組 (x,y) 完整加權，不靠測試抽樣")
ax.legend(loc="lower right",fontsize=9);ax.grid(alpha=.2);fig.tight_layout()
save(fig,"22-population-objectives","兩種損失各自的最佳決策","精確枚舉整個有限母體的像素與整圖期望正確率；MAP 與邊際決策各自在一個方向最佳")
# 23 hard constraint
fig,axs=plt.subplots(1,3,figsize=(11,3.6))
for ax,key,title in [(axs[0],"hard_constraint_single_site_on_support","一次改一點：兩個吸收態"),(axs[1],"hard_constraint_block_on_support","整塊抽樣：可跨到另一態")]:
 mat=Z[key];ax.imshow(mat,cmap="Blues",vmin=0,vmax=1)
 for i in range(2):
  for j in range(2):ax.text(j,i,f"{mat[i,j]:.1f}",ha="center",va="center",color="white" if mat[i,j]>.5 else "black",fontsize=16)
 ax.set_xticks([0,1],["--","++"]);ax.set_yticks([0,1],["--","++"]);ax.set(title=title,xlabel="下一態",ylabel="目前態")
axs[2].bar(range(4),Z["hard_constraint_target"],color=COL[0]);axs[2].set_xticks(range(4),["--","+-","-+","++"]);axs[2].set(title="約束：兩點必須同色",ylabel="目標機率")
fig.tight_layout()
save(fig,"23-hard-constraints","硬限制與成塊更新","單點更新在兩個合法狀態各自停住；整塊更新能在兩個狀態之間移動")
# 24 selection rule
q=next(q for s,m,e,q in rows if s==11 and m=="conditional_likelihood")
h=q["history"];ep=q["selected_epoch"]
fig,axs=plt.subplots(1,2,figsize=(12,4.6))
for split,col in [("train",COL[0]),("dev",COL[1])]:
 axs[0].plot([e[split]["map_pixel_accuracy"]*100 for e in h],label=split,color=col)
 axs[1].plot([e[split]["nll"] for e in h],label=split,color=col)
for ax in axs:ax.axvline(ep,color="black",ls="--",label=f"依 dev MAP 選 epoch {ep}");ax.set_xlabel("epoch");ax.legend(fontsize=9)
axs[0].set(ylabel="像素正確率（%）",title="共用的選模規則");axs[1].set(ylabel="每張圖的 NLL",title="此實驗沒有依 NLL 挑停點")
fig.tight_layout()
save(fig,"24-checkpoint-selection","選模指標","seed 11 條件 MLE 的 train/dev 像素正確率與 NLL，標出依 dev MAP 選出的 epoch")
(OUT/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
extra={"reconstruction_test_indices":selected,"update_presentation_index":k,"scaling_c":scales.tolist(),"scaling_metrics":scale_metrics}
(ROOT/"figure-details.json").write_text(json.dumps(extra,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"figures":len(manifest),"manifest":str(OUT/"manifest.json"),"selected_examples":selected,"update_index":k},ensure_ascii=False))
