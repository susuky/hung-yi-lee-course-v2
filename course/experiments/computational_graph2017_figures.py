"""Figures from saved computational-graph experiments."""
from pathlib import Path
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import computational_graph2017 as cg
OUT=ROOT/"output/computational-graph-2017"
ASSET=ROOT/"assets/diagrams/computational-graph-2017"
ASSET.mkdir(parents=True,exist_ok=True)
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
font_manager.fontManager.addfont("C:/Windows/Fonts/msjhbd.ttc")
plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft JhengHei"],"font.size":12,
    "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,
    "axes.titleweight":"bold","figure.facecolor":"#faf9f5",
    "axes.facecolor":"#faf9f5","savefig.facecolor":"#faf9f5"})
colors=["#007b83","#dc613c","#7155a4"]
M=np.load(OUT/"mechanisms.npz")
H=np.load(OUT/"hessian.npz")
D=np.load(OUT/"rings-data.npz")
R=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
manifest=[]
def save(fig,name,title,description):
    fig.suptitle(title,fontsize=18,fontweight="bold")
    png=ASSET/(name+".png");webp=ASSET/(name+".webp")
    fig.savefig(png,dpi=150,bbox_inches="tight")
    Image.open(png).convert("RGB").save(webp,quality=92,method=6)
    with Image.open(webp) as im:w,h=im.size
    manifest.append(dict(id=name,path=webp.relative_to(ROOT).as_posix(),png=png.relative_to(ROOT).as_posix(),width=w,height=h,title=title,description=description,native_reviewed=False))
    plt.close(fig)
def heat(ax,a,title,fmt=".3f",cmap="coolwarm",vmax=None):
    a=np.asarray(a);vmax=np.max(abs(a)) if vmax is None else vmax
    im=ax.imshow(a,cmap=cmap,vmin=-max(vmax,1e-15),vmax=max(vmax,1e-15),aspect="auto")
    for (i,j),v in np.ndenumerate(a):ax.text(j,i,format(v,fmt),ha="center",va="center",fontsize=11,color="white" if abs(v)>.65*vmax else "#172632")
    ax.set_xticks(range(a.shape[1]));ax.set_yticks(range(a.shape[0]));ax.set_title(title,pad=12)
    return im

# Exact scalar graph.
fig,ax=plt.subplots(figsize=(10,5.5));ax.set(xlim=(0,10),ylim=(0,6));ax.axis("off")
pos={"a":(1,4.5),"b":(1,1.6),"c":(4.8,4.5),"d":(4.8,1.6),"e":(8.8,3.1)}
labels={"a":"a = 3\n∂e/∂a = 3","b":"b = 2\n∂e/∂b = 8","c":"c = a + b = 5\n∂e/∂c = 3","d":"d = b + 1 = 3\n∂e/∂d = 5","e":"e = cd = 15\n∂e/∂e = 1"}
for p,q in [("a","c"),("b","c"),("b","d"),("c","e"),("d","e")]:
    ax.annotate("",xy=pos[q],xytext=pos[p],arrowprops=dict(arrowstyle="-|>",lw=2,color="#68838c",shrinkA=58,shrinkB=58))
for k,(x,y) in pos.items():
    ax.text(x,y,labels[k],ha="center",va="center",bbox=dict(boxstyle="round,pad=.7",fc="#fff",ec=colors[0],lw=2))
ax.text(5,.2,"b 的兩條路徑：1 × 3 ＋ 1 × 5 ＝ 8",ha="center",fontsize=16,color=colors[1])
save(fig,"01-scalar-branches","同一個 b 走兩條路，梯度在起點相加","a=3,b=2 的前向值與反向伴隨值；b 經 c、d 收到 3 和 5。")

fig,ax=plt.subplots(figsize=(9,5))
rows=R["mechanisms"]["modes"]["operation_counts"];x=[v["n"] for v in rows]
ax.plot(x,[v["reverse_edge_visits"] for v in rows],"o-",label="反向：1 個輸出種子",color=colors[0])
ax.plot(x,[v["forward_all_columns_edge_visits"] for v in rows],"s-",label="前向：逐一求 n 個輸入方向",color=colors[1])
ax.set(xscale="log",yscale="log",xlabel="輸入座標數 n",ylabel="實際走訪的局部導數邊數")
ax.set_xticks(x,[str(a) for a in x]);ax.grid(alpha=.25);ax.legend()
ax.text(.04,.93,"f(x) = Σ exp(xᵢ²)\nn = 64：318 vs 20,352",transform=ax.transAxes,va="top")
save(fig,"02-mode-work","求一個 loss 的全部梯度，反向共用中間結果","對相同純量函數逐邊計數；線代表本實作的邊走訪數。")

fig,ax=plt.subplots(figsize=(8,5))
vals=R["mechanisms"]["sharing"]["occurrences"]
ax.bar(["外面的 x","平方左側 x","平方右側 x"],vals,color=colors)
for i,v in enumerate(vals):ax.text(i,v+.06,f"{v:.6f}",ha="center")
ax.set(ylim=(0,4.1),ylabel="該次使用對 dy/dx 的貢獻")
ax.text(.5,.94,"x = 1，y = x exp(x²)\n總梯度 = 3e = 8.154845",transform=ax.transAxes,ha="center",va="top")
save(fig,"03-shared-input","三次使用同一個 x，三份貢獻都要留下","把三次使用暫時視為獨立輸入，各偏導均為 e，再合併到共享 x。")

fig,ax=plt.subplots(figsize=(9,5))
for k,l,c in [("fd_forward","單邊差分",colors[1]),("fd_center","中心差分",colors[0])]:
    ax.loglog(M["fd_h"],abs(M[k]-M["fd_exact"]),label=l,color=c)
ax.invert_xaxis();ax.set(xlabel="擾動 h（往右越小）",ylabel="與解析導數 3e 的絕對差")
ax.grid(alpha=.25);ax.legend()
save(fig,"04-finite-difference","h 變小後，差分誤差先降再升","float64 計算 x exp(x²) 在 x=1 的導數；中心差分最佳 h 約 10^-6。")

fig,axs=plt.subplots(1,3,figsize=(12,4),gridspec_kw={"width_ratios":[2.2,1,1.6]})
heat(axs[0],M["jacobian"],"J：2 個輸出 × 3 個輸入",".2f")
heat(axs[1],M["jvp"][:,None],"Jv：輸出方向",".2f")
heat(axs[2],M["vjp"][None,:],"wᵀJ：輸入伴隨",".2f")
axs[0].set_xlabel("v = (2, −1, 0.5)");axs[2].set_xlabel("w = (0.25, −2)")
fig.tight_layout(rect=(0,0,1,.88))
save(fig,"05-jvp-vjp","同一張 Jacobian，可以從兩邊乘","x=(1,2,3)，Jv=(0,1)，w^TJ=(.25,.75,-3.5)；兩種乘法保留不同的方向。")

fig,axs=plt.subplots(1,3,figsize=(12,4),gridspec_kw={"width_ratios":[2,1.2,1.2]})
heat(axs[0],M["softmax_jacobian"],"softmax Jacobian")
heat(axs[1],M["ce_dp"][:,None],"∂C/∂p")
heat(axs[2],M["ce_dz"][:,None],"∂C/∂z = p − y")
for ax in axs:ax.set_yticks([0,1,2],["類別 0","類別 1","類別 2"])
fig.tight_layout(rect=(0,0,1,.88))
save(fig,"06-softmax-ce","答案只有一個 1，logit 梯度仍會碰到全部類別","z=(1,0,-1)，正解類別 1；softmax 的非對角項把 CE 的訊號傳到全部 logits。")

a=np.array([1.,-2.,.5]);g=np.array([2.,-1.])
J=np.zeros((2,6));J[0,:3]=a;J[1,3:]=a
fig,axs=plt.subplots(1,2,figsize=(11,4),gridspec_kw={"width_ratios":[2,1]})
heat(axs[0],J,"∂z/∂vec(W)：2 × 6",".1f");heat(axs[1],np.outer(g,a),"∂C/∂W = g aᵀ：2 × 3",".1f")
axs[0].set_xticks(range(6),["W₁₁","W₁₂","W₁₃","W₂₁","W₂₂","W₂₃"])
axs[0].set_xlabel("a = (1, −2, 0.5)");axs[1].set_xlabel("g = (2, −1)")
fig.tight_layout(rect=(0,0,1,.88))
save(fig,"07-affine-weights","展平成六個座標後，外積公式就浮出來","W 依列展平；先乘上游 g 得六個權重導數，再還原成 2×3。")

fig,axs=plt.subplots(1,2,figsize=(8,4))
heat(axs[0],M["broadcast_upstream"],"三筆資料的上游梯度",".0f")
heat(axs[1],M["broadcast_bias_gradient"][None,:],"同一個 bias 收到總和",".0f")
axs[0].set_ylabel("batch 座標");axs[1].set_xlabel("1+3+5=9；2+4+6=12")
fig.tight_layout(rect=(0,0,1,.88))
save(fig,"08-broadcast-bias","廣播使用幾次，反向就加回幾次","同一個二維 bias 用在三筆資料，上游沿 batch 軸求和。")

theta=M["check_theta"];xx=M["check_x"][:3];yy=M["check_y"][:3]
cost,pars,nodes=cg.mlp_graph(theta,xx,yy);cost.backward()
fig,axs=plt.subplots(2,2,figsize=(11,7.2))
heat(axs[0,0],nodes["a1"].data,"前向：3 × 8 隱藏值",fmt=".2f")
heat(axs[0,1],nodes["z2"].data,"前向：3 × 3 logits",fmt=".2f")
heat(axs[1,0],nodes["z1"].grad,"反向：∂C/∂Z₁",fmt=".3f")
heat(axs[1,1],nodes["z2"].grad,"反向：(P−Y)/3",fmt=".3f")
fig.tight_layout(rect=(0,0,1,.92))
save(fig,"09-mlp-trace","把三筆資料的前向值和反向訊號放在一起","seed 7 初始模型、三筆訓練資料；CE 對三筆取平均。")

fig,axs=plt.subplots(1,3,figsize=(12,4),sharex=True,sharey=True)
for ax,split,label in zip(axs,["train","validation","test"],["訓練 240 筆","驗證 120 筆","測試 600 筆"]):
    xx=D[split+"_x"];yy=D[split+"_y"];ax.scatter(xx[:,0],xx[:,1],c=yy,cmap=ListedColormap(colors),s=12,alpha=.75)
    ax.set_title(label);ax.set_aspect("equal");ax.set_xlabel("x₁（訓練統計標準化）")
axs[0].set_ylabel("x₂（訓練統計標準化）");fig.tight_layout(rect=(0,0,1,.88))
save(fig,"10-rings-data","用同一張計算圖，學會分辨三個圓環","半徑 .4、1.2、2.0，加徑向標準差 .08 的雜訊；三個資料集獨立產生。")

fig,axs=plt.subplots(1,2,figsize=(11,4.8))
for r,c in zip(R["mlp"],colors):
    met=r["metrics"];steps=[v["step"] for v in met]
    axs[0].semilogy(steps,[v["train_loss"] for v in met],color=c,label=f"seed {r['seed']} train")
    axs[0].semilogy(steps,[v["test_loss"] for v in met],"--",color=c,label=f"seed {r['seed']} test")
    axs[1].plot(steps,[v["test_accuracy"]*100 for v in met],color=c,label=f"seed {r['seed']}")
axs[0].set(xlabel="Adam 更新",ylabel="平均 CE");axs[1].set(xlabel="Adam 更新",ylabel="測試正確率（%）",ylim=(25,102))
for ax in axs:ax.grid(alpha=.25);ax.legend(fontsize=9)
fig.tight_layout(rect=(0,0,1,.9))
save(fig,"11-mlp-learning","51 個參數，三次從零開始的訓練","每組固定 1,000 更新，batch=60 有放回抽樣，Adam lr=.02。")

grid=np.linspace(-2.6,2.6,220);gx,gy=np.meshgrid(grid,grid);points=np.c_[gx.ravel(),gy.ravel()]
weights=np.load(OUT/"mlp-seed7.npz")["weights"]
fig,axs=plt.subplots(1,3,figsize=(12,4))
for ax,step in zip(axs,[0,200,1000]):
    pred=cg.mlp_np(weights[step],points).argmax(1).reshape(gx.shape)
    ax.contourf(gx,gy,pred,levels=[-.5,.5,1.5,2.5],cmap=ListedColormap(colors),alpha=.2)
    ax.scatter(D["test_x"][:,0],D["test_x"][:,1],c=D["test_y"],cmap=ListedColormap(colors),s=6,alpha=.7)
    ax.set_title(f"更新 {step}");ax.set_aspect("equal");ax.set_xlabel("x₁")
axs[0].set_ylabel("x₂");fig.tight_layout(rect=(0,0,1,.88))
save(fig,"12-mlp-boundaries","反向算出梯度後，分類邊界逐步包住圓環","seed 7 固定三個 checkpoint；點為全部 600 筆測試資料，底色為模型預測。")

fig,ax=plt.subplots(figsize=(9,5))
ax.plot(M["saturation_z"],M["bce_gradient"],color=colors[0],label="CE：p − 1")
ax.plot(M["saturation_z"],M["mse_gradient"],color=colors[1],label="½(p−1)²：(p−1)p(1−p)")
ax.set(xlabel="二元 logit z（正解 = 1）",ylabel="∂C/∂z")
ax.axvline(0,color="#879596",lw=.8);ax.axhline(0,color="#879596",lw=.8);ax.legend();ax.grid(alpha=.2)
save(fig,"13-saturation","答錯得很有把握時，兩種 loss 傳回不同訊號","sigmoid 的 p 接到平方誤差時多乘 p(1-p)；二元 CE 化簡成 p-1。")

fig,axs=plt.subplots(1,3,figsize=(12,4.2))
heat(axs[0],M["rnn_hidden"],"h₁、h₂、h₃")
heat(axs[1],M["rnn_probabilities"],"各時刻的兩類機率")
axs[2].bar(np.arange(1,4),M["rnn_losses"],color=colors)
axs[2].set(xticks=[1,2,3],xlabel="時刻",ylabel="該時刻 CE",title="總 loss = 三柱相加")
for i,v in enumerate(M["rnn_losses"]):axs[2].text(i+1,v+.02,f"{v:.4f}",ha="center")
fig.tight_layout(rect=(0,0,1,.9))
save(fig,"14-rnn-forward","同一組矩陣重複使用，三步得到三份 loss","2 維 hidden 的手算例，固定 h0=(.2,-.1)，總 CE=1.914408。")

pieces=M["rnn_loss_occurrence_gradients"]
norms=np.linalg.norm(pieces,axis=(2,3))
fig,ax=plt.subplots(figsize=(7.5,5.5))
im=ax.imshow(norms,cmap="YlGnBu")
for (i,j),v in np.ndenumerate(norms):
    ax.text(j,i,"無路徑" if j>i else f"{v:.5f}",ha="center",va="center",color="white" if v>.6*norms.max() else "#172632",fontsize=14)
ax.set_xticks([0,1,2],["Wʰ 第 1 次使用","Wʰ 第 2 次使用","Wʰ 第 3 次使用"])
ax.set_yticks([0,1,2],["loss C₁","loss C₂","loss C₃"])
ax.set_xlabel("每格是該份 2×2 梯度的 Frobenius 範數",labelpad=15)
fig.colorbar(im,ax=ax,shrink=.8)
save(fig,"15-rnn-path-triangle","第 1 次使用有三個去處，第 3 次只剩一個","loss 時刻為列、權重使用時刻為欄；未來權重不影響過去 loss，因此右上角為零。")

fig,axs=plt.subplots(2,2,figsize=(10,7))
vmax=max(abs(M["rnn_occurrence_gradients"]).max(),abs(M["rnn_shared_gradient"]).max())
for i,ax in enumerate(axs.flat):
    a=M["rnn_occurrence_gradients"][i] if i<3 else M["rnn_shared_gradient"]
    heat(ax,a,f"第 {i+1} 次使用的貢獻" if i<3 else "共享 Wʰ：前三項相加",".4f",vmax=vmax)
fig.tight_layout(rect=(0,0,1,.92))
save(fig,"16-rnn-shared-sum","同一組 Wʰ 的梯度，來自三個使用位置","每個位置先收到所有後續 loss，再把三個 2×2 梯度加到同一個參數。")

runs=[json.loads((OUT/f"rnn-{mode}-seed{seed}.json").read_text()) for mode in ["full","detached"] for seed in [7,19,43]]
fig,axs=plt.subplots(1,2,figsize=(12,4.8))
for r in runs:
    seed=r["seed"];c=colors[[7,19,43].index(seed)];style="--" if r["detached_state_each_step"] else "-"
    label=f"{'detach' if r['detached_state_each_step'] else '完整'} / {seed}"
    met=r["metrics"];st=[a["step"] for a in met]
    axs[0].semilogy(st,[a["train"]["loss"] for a in met],style,color=c,label=label)
    axs[1].plot(st,[a["length8"]["accuracy"]*100 for a in met],style,color=c,label=label)
axs[0].set(xlabel="Adam 更新",ylabel="長度 5 訓練 CE")
axs[1].set(xlabel="Adam 更新",ylabel="長度 8 全座標正確率（%）",ylim=(45,102))
for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=9,ncol=2)
fig.tight_layout(rect=(0,0,1,.9))
save(fig,"17-rnn-training","六組都學會五步，八步表現開始分岔","完整 BPTT 與每步 detach 各三個種子，固定 2,000 更新；32 個五位元序列全部列舉訓練。")

fig,axs=plt.subplots(1,3,figsize=(12,4.2),sharey=True)
for ax,seed,c in zip(axs,[7,19,43],colors):
    for mode,style in [("full","-"),("detached","--")]:
        r=next(r for r in runs if r["seed"]==seed and r["detached_state_each_step"]==(mode=="detached"))
        vals=np.array(r["metrics"][-1]["length8"]["per_step_accuracy"])*100
        ax.plot(range(1,9),vals,"o"+style,color=c,label="完整" if mode=="full" else "detach",alpha=1 if mode=="full" else .65)
    ax.axvspan(5.5,8.3,color="#f1d9a8",alpha=.35);ax.set(xlim=(.8,8.2),xticks=range(1,9),ylim=(75,101),title=f"seed {seed}",xlabel="輸出時刻")
    ax.grid(alpha=.2);ax.legend()
axs[0].set_ylabel("長度 8 的每步正確率（%）");fig.tight_layout(rect=(0,0,1,.9))
save(fig,"18-rnn-longer-sequence","新增三個時間點後，錯誤出現在哪裡？","完整列舉 256 個八位元序列；淡黃區為超出訓練長度的第 6–8 步，保留全部種子。")

fig,axs=plt.subplots(1,2,figsize=(11,4.5))
full,det,fd=M["stop_full_gradient"],M["stop_detached_gradient"],M["stop_fd_gradient"]
axs[0].scatter(full,det,s=24,color=colors[0],alpha=.75)
lo,hi=min(full.min(),det.min()),max(full.max(),det.max());axs[0].plot([lo,hi],[lo,hi],"k--",lw=1)
axs[0].set(xlabel="完整反向的梯度座標",ylabel="每步 detach 的梯度座標")
axs[1].semilogy(abs(full-fd)+1e-18,color=colors[0],label="完整 vs 重新前向差分")
axs[1].semilogy(abs(det-fd)+1e-18,color=colors[1],label="detach vs 重新前向差分")
axs[1].set(xlabel="106 個參數座標",ylabel="絕對差");axs[1].legend(fontsize=9)
fig.tight_layout(rect=(0,0,1,.9))
save(fig,"19-stop-gradient","前向值相同，指定的反向路徑不同","seed 7 初值；差分擾動後重算整段前向，對應完整梯度。detach 會把跨時間的導數指定為零。")

fig,axs=plt.subplots(1,2,figsize=(11,4.5))
g=M["check_engine_gradient"]
axs[0].plot(g,color=colors[0],label="手寫計算圖");axs[0].plot(M["check_torch_gradient"],"--",color=colors[1],label="PyTorch")
axs[0].set(xlabel="51 個參數座標",ylabel="平均 CE 梯度");axs[0].legend()
axs[1].semilogy(abs(g-M["check_fd_gradient"])+1e-18,color=colors[2],label="中心差分")
axs[1].semilogy(abs(g-M["check_torch_gradient"])+1e-18,color=colors[0],label="PyTorch")
axs[1].set(xlabel="參數座標",ylabel="與手寫圖的絕對差");axs[1].legend()
fig.tight_layout(rect=(0,0,1,.9))
save(fig,"20-gradient-comparison","把每個參數的導數逐一對上","同一組初始權重與 12 筆資料，51 座標全部比較；中心差分 h=10^-6。")

fig,axs=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
for ax,key,label in zip(axs,["initial","trained"],["初始化","1,000 更新後"]):
    eig=H[key+"_eigenvalues"];ax.scatter(range(1,52),eig,s=25,color=colors[0]);ax.axhline(0,color="#777",lw=.8)
    ax.axhspan(-1e-8,1e-8,color="#e7c083",alpha=.5)
    ax.set(yscale="symlog",xlabel="由小到大排序",title=label);ax.set_yscale("symlog",linthresh=1e-8)
    ax.grid(alpha=.2);ax.text(.03,.94,f"梯度範數 {np.linalg.norm(H[key+'_gradient']):.5f}",transform=ax.transAxes,va="top")
axs[0].set_ylabel("Hessian 特徵值");fig.tight_layout(rect=(0,0,1,.9))
save(fig,"21-hessian-spectrum","loss 下降後，曲率和梯度一起看","全部 240 筆訓練資料的 51×51 Hessian；近零區間為 [-10^-8,10^-8]。")

fig,axs=plt.subplots(1,2,figsize=(11,4.6))
v=H["directions"][0];explicit=H["trained_H"]@v;manual=H["trained_manual_hvp"][0];auto=H["trained_automatic_hvp"][0];fd=H["trained_fd_hvp"][0]
axs[0].plot(explicit,color=colors[0],label="完整 H 再乘 v")
axs[0].plot(manual,"--",color=colors[1],label="方向微分反向公式")
axs[0].plot(auto,":",color=colors[2],label="∇(∇C·v)")
axs[0].set(xlabel="51 個參數座標",ylabel="Hv");axs[0].legend(fontsize=9)
axs[1].semilogy(abs(manual-explicit)+1e-18,label="手寫方向微分",color=colors[1])
axs[1].semilogy(abs(auto-explicit)+1e-18,label="自動二次微分",color=colors[2])
axs[1].semilogy(abs(fd-explicit)+1e-18,label="梯度中心差分",color=colors[0])
axs[1].set(xlabel="參數座標",ylabel="與 H@v 的絕對差");axs[1].legend(fontsize=9)
fig.tight_layout(rect=(0,0,1,.9))
save(fig,"22-hessian-vector","只問一個方向，就直接算 Hv","seed 7 最後權重、固定單位方向 v；梯度中心差分使用 h=10^-5。")


fig,axs=plt.subplots(1,2,figsize=(11,4.6))
for r,c in zip(R["mlp"],colors):
    met=r["metrics"];steps=[v["step"] for v in met]
    axs[0].semilogy(steps,[v["train_loss"] for v in met],color=c,label=f"seed {r['seed']}")
    axs[1].semilogy(steps,[v["full_train_gradient_norm"] for v in met],color=c,label=f"seed {r['seed']}")
axs[0].set(xlabel="Adam 更新",ylabel="完整訓練集平均 CE",title="loss")
axs[1].set(xlabel="Adam 更新",ylabel="完整訓練集梯度 L2 範數",title="gradient norm")
for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=10)
fig.tight_layout(rect=(0,0,1,.9))
save(fig,"23-loss-gradient-norm","同一個 checkpoint，把 loss 和梯度範數一起看","每 50 次更新用完整 240 筆訓練資料重新計算；梯度範數是全部 51 個參數導數平方和再開根號。")

path=ROOT/"sources/notes/20261115-twentysecond-computationalgraph2017-computed-assets.json"
path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"figures":len(manifest),"paths":[r["path"] for r in manifest]},ensure_ascii=False))
