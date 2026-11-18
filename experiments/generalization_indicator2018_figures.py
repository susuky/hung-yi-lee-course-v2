"""Figures from saved Generalization Indicator experiments. No training."""
from pathlib import Path
import json,os
os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1";os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LogNorm
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"mathtext.fontset":"dejavusans","mathtext.default":"it","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white","axes.titleweight":"bold"})
ROOT=Path("experiments/results/generalization-indicator2018")
DEST=Path("assets/figures/generalization-indicator-2018");DEST.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads((ROOT/p).read_text(encoding="utf-8"))
main=read("results.json");runs=main["runs"];ext=read("extended-results.json")["runs"]
sens=read("sensitivity/results.json");curv=read("curvature/results.json");planes=read("input-planes/results.json")
C={32:"#0b7285",64:"#c26d0a",128:"#7851a9",512:"#39723c",1024:"#b23a48"}
LR={.03:"#147d92",.1:"#c26d0a"}
B=[32,64,128,512,1024];labels=[str(b) for b in B];manifest=[]
def save(fig,name,title,description):
    from matplotlib.ticker import FuncFormatter,NullFormatter
    for ax in fig.axes:
        for scale,axis in [(ax.get_xscale(),ax.xaxis),(ax.get_yscale(),ax.yaxis)]:
            if scale=="log":
                axis.set_major_formatter(FuncFormatter(lambda value,pos:format(value,".3g")))
                axis.set_minor_formatter(NullFormatter())
    fig.savefig(DEST/(name+".webp"),dpi=140,bbox_inches="tight",pil_kwargs={"quality":92})
    from PIL import Image
    w,h=Image.open(DEST/(name+".webp")).size
    manifest.append({"path":(DEST/(name+".webp")).as_posix(),"title":title,"description":description,"width":w,"height":h})
    plt.close(fig)
def values(batch,lr,split,metric,which="final"):
    return np.array([r[which][split][metric] for r in runs if r["batch_size"]==batch and r["learning_rate"]==lr])
def finish(ax):
    ax.grid(alpha=.18);ax.set_axisbelow(True)
summary=[]
for b in B:
 for lr in LR:
    row={"batch_size":b,"learning_rate":lr,"runs":3,"updates_per_run":next(r["updates"] for r in runs if r["batch_size"]==b)}
    for cp in ["final","selected"]:
     row[cp]={}
     for sp in ["train","validation","test"]:
      row[cp][sp]={}
      for met in ["ce","accuracy"]:
       a=values(b,lr,sp,met,cp);row[cp][sp][met]={"mean":float(a.mean()),"sample_sd":float(a.std(ddof=1))}
    summary.append(row)
(ROOT/"summary-by-setting.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
# 01 fixed epoch metrics
fig,axs=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
for ax,(split,metric,title) in zip(axs.flat,[("train","ce","訓練交叉熵"),("test","ce","測試交叉熵"),("train","accuracy","訓練準確率"),("test","accuracy","測試準確率")]):
 for lr,color in LR.items():
    v=[values(b,lr,split,metric) for b in B];scale=100 if metric=="accuracy" else 1
    ax.errorbar(range(5),[x.mean()*scale for x in v],yerr=[x.std(ddof=1)*scale for x in v],marker="o",capsize=4,label=f"learning rate {lr}",color=color)
 ax.set_xticks(range(5),labels);ax.set_xlabel("batch size");ax.set_ylabel("%" if metric=="accuracy" else "平均交叉熵")
 ax.set_title(title);finish(ax)
 if split=="train" and metric=="ce":ax.set_yscale("log");ax.legend(fontsize=10)
fig.suptitle("同樣看過 150,000 個訓練例子：10 種設定 × 3 seeds\n點是平均，誤差線是 3 次訓練的樣本標準差",fontsize=14)
save(fig,"01-fixed-epochs","固定25輪的十種設定","30組主實驗，固定25 epochs；均值與樣本標準差。")
# 02/03 curves
for idx,lr in enumerate(LR,2):
 fig,axs=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
 for b in B:
    name=next(r["name"] for r in runs if r["seed"]==17 and r["batch_size"]==b and r["learning_rate"]==lr)
    h=read(name+"/history.json");x=[z["epoch"] for z in h]
    axs[0].plot(x,[z["train"]["ce"] for z in h],color=C[b],label=f"B={b}")
    axs[1].plot(x,[100*z["test"]["accuracy"] for z in h],color=C[b],label=f"B={b}")
 axs[0].set_yscale("log");axs[0].set_ylabel("訓練交叉熵");axs[1].set_ylabel("測試準確率 (%)")
 axs[0].legend(ncol=2,fontsize=9);axs[1].set_ylim(80,97)
 for ax in axs:ax.set_xlabel("epoch");finish(ax)
 fig.suptitle(f"seed 17：learning rate = {lr}，曲線保留每一輪的起伏",fontsize=14)
 save(fig,f"{idx:02}-learning-curves-lr{str(lr).replace('.','p')}",f"learning rate {lr} 的逐輪曲線","所有曲線來自保存的epoch0至25；右圖顯示80%以上範圍，epoch0約隨機準確率在範圍外。")
# 04 matched updates
fig,axs=plt.subplots(1,3,figsize=(13,4.5),constrained_layout=True)
for name,lab,col in [("b64-lr0p1-s17","B64，25 epochs",C[64]),("extended-b1024-lr0p1-s17","B1024，延長至同更新數",C[1024])]:
 h=read(name+("/history-with-test.json" if name.startswith("extended-") else "/history.json"))
 for ax,(sp,met) in zip(axs,[("train","ce"),("test","ce"),("test","accuracy")]):
    ax.plot([z["updates"] for z in h],[z[sp][met]*(100 if met=="accuracy" else 1) for z in h],label=lab,color=col)
for ax,title in zip(axs,["訓練交叉熵","測試交叉熵","測試準確率 (%)"]):
 ax.set_xlabel("SGD 更新次數");ax.set_title(title);ax.axvline(150,ls=":",color="#888",lw=1);finish(ax)
axs[0].set_yscale("log");axs[2].set_ylim(80,97);axs[1].legend(fontsize=9)
fig.suptitle("同為 2,350 次更新：B1024 累計資料量是 B64 的約 15.7 倍",fontsize=14)
save(fig,"04-matched-updates","把大batch延長到相同更新次數","同seed17與learning rate0.1，延長時保留原權重及momentum；虛線為大batch原先150次更新。")
# 05 sensitivity settings
fig,axs=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
for ax,key,title in zip(axs,["probability_norm","loss_gradient_norm"],["機率 Jacobian 的 Frobenius norm","單筆交叉熵的輸入梯度 norm"]):
 for lr,col in LR.items():
    v=[np.array([r["test"][key]["mean"] for r in sens["runs"] if not r["extended"] and r["batch_size"]==b and r["learning_rate"]==lr]) for b in B]
    ax.errorbar(range(5),[a.mean() for a in v],yerr=[a.std(ddof=1) for a in v],color=col,marker="o",capsize=4,label=f"lr={lr}")
 ax.set_xticks(range(5),labels);ax.set_xlabel("batch size");ax.set_ylabel("固定 1,000 張測試影像的平均");ax.set_title(title,fontsize=12);finish(ax)
axs[0].legend()
fig.suptitle("同一批模型，用兩個定義計算「敏感度」",fontsize=14)
save(fig,"05-sensitivity-settings","兩種敏感度按batch比較","每次先算單筆norm，再平均1000張固定分層取樣測試影像；誤差線為3seeds樣本標準差。")
# 06 associations
fig,axs=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
sr=[r for r in sens["runs"] if not r["extended"]]
for ax,key,title in zip(axs,["probability_norm","loss_gradient_norm"],["機率 Jacobian","交叉熵輸入梯度"]):
 for b in B:
    subset=[r for r in sr if r["batch_size"]==b]
    for lr,mark in [(.03,"o"),(.1,"^")]:
     a=[r for r in subset if r["learning_rate"]==lr]
     ax.scatter([r["test"][key]["mean"] for r in a],[100*r["accuracy_gap"] for r in a],c=C[b],marker=mark,s=55,label=f"B{b}" if lr==.03 else None,edgecolors="white",lw=.4)
 ax.set_xlabel("1,000 張測試影像的平均 norm");ax.set_ylabel("全資料 train − test 準確率（百分點）");ax.set_title(title);finish(ax)
axs[0].legend(fontsize=9,ncol=2);fig.suptitle("30 個模型：圓點 lr=.03，三角形 lr=.1",fontsize=14)
save(fig,"06-sensitivity-gap","敏感度與泛化落差散點","這批模型的訓練準確率未全達100%；gap以6000訓練與10000測試例子計算。")
# 07 distribution
fig,axs=plt.subplots(1,2,figsize=(11,4.6),constrained_layout=True)
for f,col in zip(sens["full_test"],["#147d92","#b23a48"]):
 ds=f["deciles"];lab="B64 / lr .03" if not f["name"].startswith("extended") else "B1024 / 延長訓練"
 axs[0].plot(range(1,11),[d["error_rate"]*100 for d in ds],marker="o",color=col,label=lab)
 axs[1].plot([d["Jp_mean"] for d in ds],[d["error_rate"]*100 for d in ds],marker="o",color=col,label=lab)
axs[0].set_xlabel("依機率 Jacobian norm 排序的十分位（每組 1,000 張）")
axs[1].set_xlabel("該組機率 Jacobian norm 平均");axs[1].set_xscale("log")
for ax in axs:ax.set_ylabel("錯誤率 (%)");finish(ax)
axs[0].legend(fontsize=9);fig.suptitle("逐筆看：敏感度大的影像較容易出錯，低敏感度組也有錯例",fontsize=14)
save(fig,"07-sensitivity-deciles","兩個模型的測試敏感度十分位","兩個預先指定模型各計算完整10000測試影像，依Jp排序後等分；線連接分組摘要。")
# 08 mistakes
inputs=np.load(ROOT/"inputs.npz")
fig,axs=plt.subplots(2,3,figsize=(10,6),constrained_layout=True)
wrong=sens["full_test"][0]["low_sensitivity_errors"]
for ax,r in zip(axs.flat,wrong):
 ax.imshow(inputs["test_images"][r["test_index"]],cmap="gray_r",vmin=0,vmax=255)
 ax.set_title(f'答案 {r["label"]} → 預測 {r["prediction"]}\nJp={r["Jp"]:.2g}；loss 梯度={r["loss_gradient"]:.1f}',fontsize=11)
 ax.set_xticks([]);ax.set_yticks([])
fig.suptitle("B64 / lr .03 / seed17：機率變化很小的 6 張錯例",fontsize=14)
save(fig,"08-confident-mistakes","六張低敏感度錯例","以Jp由小到大取出六張判錯的MNIST測試影像；第一張test_index9587。")
# 09 analytic softmax
s=np.linspace(-8,8,501);p=1/(1+np.exp(-s));jp=np.sqrt(2)*p*(1-p);loss=np.logaddexp(0,s)
fig,axs=plt.subplots(1,2,figsize=(10.5,4.5),constrained_layout=True)
axs[0].plot(s,p,label="p(類別 0)",color="#147d92");axs[0].plot(s,jp,label="機率 Jacobian norm",color="#7851a9")
axs[0].plot(s,p,ls="--",label="CE 對 x 梯度（正確答案為類別 1）",color="#c26d0a",lw=1.4)
axs[1].plot(s,loss,color="#b23a48",label="CE = log(1 + exp(x))")
for ax in axs:ax.axvline(0,color="#888",ls=":",lw=1);ax.set_xlabel("x：logits 為 (x, 0)");finish(ax);ax.legend(fontsize=9)
axs[0].set_ylabel("數值");axs[1].set_ylabel("交叉熵")
fig.suptitle("答案固定為類別 1：越往右越自信地答錯，Jp 卻趨近 0",fontsize=14)
save(fig,"09-softmax-confidence","二分類softmax的精確曲線","解析公式直接計算：Jp=√2p(1−p)，loss輸入梯度=p。")
# 10/11 input planes
for idx,name in enumerate(["three-sixes","three-digits"],10):
 arr=[np.load(ROOT/"input-planes"/f"{name}-{stage}.npz") for stage in ["initial","trained"]]
 allmask=np.concatenate([a["grid_mask2"].reshape(-1,16) for a in arr])
 _,uniqueids=np.unique(allmask,axis=0,return_inverse=True)
 fig,axs=plt.subplots(2,2,figsize=(10,8.3),constrained_layout=True)
 lim=max(a["grid_probability_norm"].max() for a in arr)
 norm=LogNorm(vmin=1e-5,vmax=max(1e-4,lim))
 for j,(a,stage) in enumerate(zip(arr,["初始化","訓練 25 epochs"])):
    extent=[a["axes"][0],a["axes"][-1],a["axes"][0],a["axes"][-1]]
    im=axs[0,j].imshow(np.maximum(a["grid_probability_norm"],1e-5),origin="lower",extent=extent,norm=norm,cmap="viridis",aspect="equal")
    masks=uniqueids[j*65*65:(j+1)*65*65].reshape(65,65)
    axs[1,j].imshow(masks%20,origin="lower",extent=extent,cmap="tab20",vmin=0,vmax=19,interpolation="nearest",aspect="equal")
    for ax in axs[:,j]:
     ax.plot(a["circle"][:,0],a["circle"][:,1],color="white",lw=1.2)
     for k,(x,y) in enumerate(.8*np.c_[np.cos(np.arange(3)*2*np.pi/3),np.sin(np.arange(3)*2*np.pi/3)]):
      ax.scatter(x,y,c="#f1b733",edgecolor="black",s=35,zorder=4);ax.annotate(str(a["labels"][k]),(x,y),xytext=(5,5),textcoords="offset points",color="black",bbox=dict(facecolor="white",alpha=.85,edgecolor="none",pad=1),fontsize=10)
     ax.set_xlabel("平面座標 α");ax.set_ylabel("平面座標 β")
    axs[0,j].set_title(stage+"：機率 Jacobian norm")
    axs[1,j].set_title(stage+"：第二隱藏層開關樣式")
 fig.colorbar(im,ax=axs[0,:],shrink=.85,label="Jp（對數色階，下限 1e−5）")
 label="三張 6" if name=="three-sixes" else "1、6、9"
 fig.suptitle(f"穿過 {label} 的輸入平面；白線是穿過三張影像的橢圓\n下排顏色標示開關樣式，顏色循環重用",fontsize=13)
 save(fig,f"{idx:02}-plane-{name}",label+"的輸入平面","65×65合成輸入格點未裁切像素；下排為16個第二隱藏層ReLU的聯合開關樣式，並非分類標籤。")
# 12 ellipse + anchors
fig,axs=plt.subplots(2,1,figsize=(10.5,7),constrained_layout=True)
for ax,name,lab in zip(axs,["three-sixes","three-digits"],["穿過三張 6","穿過 1、6、9"]):
 for stage,col in [("initial","#888888"),("trained","#147d92")]:
    a=np.load(ROOT/"input-planes"/f"{name}-{stage}.npz")
    ax.semilogy(a["angles"]/np.pi,np.maximum(a["curve_probability_norm"],1e-10),color=col,label="初始化" if stage=="initial" else "訓練後")
 for t,label in zip([0,2/3,4/3],a["labels"]):
    ax.axvline(t,ls=":",lw=1,color="#b23a48");ax.text(t+.02,ax.get_ylim()[1]*.4,f"影像 {label}",fontsize=9)
 ax.set_title(lab);ax.set_xlabel("橢圓角度 / π");ax.set_ylabel("機率 Jacobian norm");finish(ax);ax.legend(fontsize=9)
save(fig,"12-ellipse-sensitivity","沿兩條輸入橢圓量敏感度","各取720點包含迴圈封口的開關計數；虛線對應三張真實影像，沿途大多為合成影像。")
# 13 anchor images
fig,axs=plt.subplots(2,3,figsize=(8,5),constrained_layout=True)
for row,name in enumerate(["three-sixes","three-digits"]):
 a=np.load(ROOT/"input-planes"/f"{name}-initial.npz")
 for col in range(3):
    axs[row,col].imshow(a["anchors"][col].reshape(28,28),cmap="gray_r",vmin=0,vmax=1)
    axs[row,col].set_title(f'測試 #{a["ids"][col]}，答案 {a["labels"][col]}',fontsize=10);axs[row,col].axis("off")
fig.suptitle("輸入平面的六個端點影像",fontsize=14)
save(fig,"13-plane-anchors","兩個平面的端點影像","三張6的測試索引11、21、22；不同數字的索引2、11、7。")
# 14/15/16 interpolations
interp=read("interpolation/results.json")
ititles={"batch-same-epochs":"B64 與 B1024：兩者皆 25 epochs","batch-matched-updates":"B64 與 B1024：兩者皆 2,350 次更新","learning-rate":"B64：learning rate .03 與 .1"}
for idx,pair in enumerate(interp["pairs"],14):
 fig,axs=plt.subplots(1,2,figsize=(11,4.7),constrained_layout=True);rows=pair["rows"];xx=[r["alpha"] for r in rows]
 for sp,col,lab in [("train","#147d92","訓練"),("test","#b23a48","測試")]:
    axs[0].plot(xx,[r[sp]["ce"] for r in rows],label=lab,color=col)
    axs[1].plot(xx,[100*r[sp]["accuracy"] for r in rows],label=lab,color=col)
 for ax in axs:
    ax.axvline(0,color="#777",ls=":",lw=1);ax.axvline(1,color="#777",ls=":",lw=1)
    ax.set_xlabel("α：θ(α) = (1−α)θA + αθB");finish(ax);ax.legend(fontsize=10)
 axs[0].set_yscale("log");axs[0].set_ylabel("平均交叉熵（對數刻度）");axs[1].set_ylabel("準確率 (%)");fig.suptitle(ititles[pair["name"]],fontsize=14)
 save(fig,f"{idx:02}-interpolation-{pair['name']}",ititles[pair["name"]],"61個alpha點範圍−1至2；每點完整計算6000訓練及10000測試，α=0是A、α=1是B。")
# 17 curvature/gradient
fig,axs=plt.subplots(1,2,figsize=(11,4.7),constrained_layout=True)
for lr,col in LR.items():
 rows=[next(r for r in curv["runs"] if r["name"]==f"b{b}-lr{str(lr).replace('.','p')}-s17") for b in B]
 for ax,key in zip(axs,["lambda_max_ritz","gradient_norm"]):
    ax.plot(range(5),[r[key] for r in rows],marker="o",color=col,label=f"lr={lr}");ax.set_yscale("log")
for ax,title in zip(axs,["最大 Ritz 值（Hessian 曲率估計）","目前停點的完整參數梯度 norm"]):
 ax.set_title(title,fontsize=12);ax.set_xticks(range(5),labels);ax.set_xlabel("batch size");finish(ax);ax.legend()
fig.suptitle("seed17 的 10 種設定：固定同一批 500 張訓練影像",fontsize=14)
save(fig,"17-curvature-and-gradient","曲率與梯度一起看","完整25818參數HVP，32維Rayleigh–Ritz保留跨層區塊；此圖最大值residual均保存。")
# 18 first order
rows=curv["runs"][:11];ix=np.arange(len(rows))
fig,ax=plt.subplots(figsize=(12,5),constrained_layout=True)
for key,col,lab,marker in [("normalized_increase","#147d92","投影上升找到的 loss 增幅","o"),("first_order_scale","#c26d0a","一階尺度 ε‖g‖ / (1+L)","s"),("critical_point_quadratic_prediction","#7851a9","駐點二階式 ε²λmax / 2(1+L)","^")]:
 ax.plot(ix,[r["searches"][0][key] for r in rows],marker=marker,color=col,label=lab)
ax.set_xticks(ix,[f'{r["name"].split("-s")[0].replace("-lr"," / ")}' for r in rows],rotation=38,ha="right",fontsize=9)
ax.set_yscale("log");ax.set_ylabel("正規化 loss 增幅");ax.legend(fontsize=10);finish(ax)
ax.set_title("ε=10⁻⁴ 的 L2 球：這些停點的一階項比二階項大")
save(fig,"18-linear-quadratic","L2擾動搜尋與一階二階比較","13模型中的10主設定加延長模型；每組3起點×16投影上升步，這裡顯示ε=1e−4。")
# 19 box sharpness
fig,ax=plt.subplots(figsize=(8.5,5.8),constrained_layout=True)
for r in curv["runs"][:11]:
 sr=next(s for s in sens["runs"] if s["name"]==r["name"])
 b=sr["batch_size"];v=r["searches"][2]["percent_increase"];error=100*(1-sr["test_accuracy"])
 ax.scatter(v,error,s=80,marker="*" if sr["extended"] else ("o" if sr["learning_rate"]==.03 else "^"),color=C[b])
 ax.annotate("延長 B1024" if sr["extended"] else f'B{b} / {sr["learning_rate"]}',(v,error),xytext=(4,5),textcoords="offset points",fontsize=9)
ax.set_xlabel("scaled box 中找到的 sharpness (%)");ax.set_ylabel("完整測試集錯誤率 (%)");ax.set_title("同一個 sharpness 定義下，保留所有 11 個結果");finish(ax)
save(fig,"19-box-and-test","scaled-box sharpness與測試錯誤率","ε=.001(|θi|+1)，A=I；3起點×16投影上升步，記錄找到的最大值。")
# 20 scaling
sel=[next(r for r in curv["runs"] if r["name"]==n) for n in ["rescaled-c0p1","b64-lr0p03-s17","rescaled-c10p0"]]
fig,axs=plt.subplots(1,3,figsize=(12,4.5),constrained_layout=True)
for ax,key,title in zip(axs,["lambda_max_ritz","gradient_norm","box"],["最大 Ritz 值","參數梯度 norm","scaled-box sharpness (%)"]):
 vals=[r["searches"][2]["percent_increase"] if key=="box" else r[key] for r in sel]
 ax.bar(range(3),vals,color=["#7851a9","#147d92","#c26d0a"])
 for i,v in enumerate(vals):ax.text(i,v*1.12,f"{v:.4g}",ha="center",fontsize=10)
 ax.set_yscale("log");ax.set_xticks(range(3),["c = 0.1","c = 1","c = 10"]);ax.set_title(title,fontsize=12);ax.set_ylim(min(vals)*.5,max(vals)*2);finish(ax)
fig.suptitle("同一個函數：第一層權重與 bias ×c，下一層權重 ÷c",fontsize=14)
save(fig,"20-rescaling","函數保持相同的權重縮放","ReLU正齊次縮放；三個模型的輸出函數和輸入Jacobian相同，參數座標中的曲率與擾動尺度改變。")
# 21 checkpoint
fig,axs=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
x=np.arange(10)
for ax,met,title in zip(axs,["ce","accuracy"],["測試交叉熵","測試準確率 (%)"]):
 for cp,col,offset,lab in [("final","#147d92",-.17,"固定第25輪"),("selected","#c26d0a",.17,"validation CE 選出的輪次")]:
    v=[np.array([r[cp]["test"][met] for r in runs if r["batch_size"]==s["batch_size"] and r["learning_rate"]==s["learning_rate"]]) for s in summary]
    sc=100 if met=="accuracy" else 1
    ax.bar(x+offset,[a.mean()*sc for a in v],width=.32,yerr=[a.std(ddof=1)*sc for a in v],capsize=2,color=col,label=lab)
 ax.set_xticks(x,[f'{s["batch_size"]}\n{s["learning_rate"]}' for s in summary],fontsize=9);ax.set_xlabel("batch size / learning rate");ax.set_title(title);finish(ax)
axs[0].legend(fontsize=9);axs[1].set_ylim(80,96)
fig.suptitle("用 validation 交叉熵選模：測試 CE 與測試 accuracy 各自呈現",fontsize=14)
save(fig,"21-validation-selection","固定停點與驗證選模","每個模型只用1000張validation的CE選epoch；均值與3seeds樣本標準差。accuracy圖縱軸從80%開始。")
# 22 examples
fig,axs=plt.subplots(2,5,figsize=(10,4.5),constrained_layout=True)
for label,ax in enumerate(axs.flat):
 idx=np.flatnonzero(inputs["train_labels"]==label)[0];ax.imshow(inputs["train_images"][idx],cmap="gray_r",vmin=0,vmax=255);ax.set_title(str(label));ax.axis("off")
fig.suptitle("固定分層取樣：每類 600 張訓練、100 張驗證，測試集保留 10,000 張",fontsize=13)
save(fig,"22-mnist-data","MNIST固定資料切分","顯示訓練集每類第一張影像，原始28×28灰階。")
# 23 budget
fig,ax=plt.subplots(figsize=(8.5,4.8),constrained_layout=True)
u=[next(r["updates"] for r in runs if r["batch_size"]==b) for b in B]
ax.bar(range(5),u,color=[C[b] for b in B]);ax.set_xticks(range(5),labels)
for i,n in enumerate(u):ax.text(i,n+80,f"{n:,}",ha="center")
ax.set_ylabel("25 epochs 內的 SGD 更新次數");ax.set_xlabel("batch size");ax.set_ylim(0,5300);finish(ax)
ax.set_title("同樣讀過 150,000 筆例子，更新次數相差超過 31 倍")
save(fig,"23-update-budget","固定輪數下的更新預算","最後不足一個batch的資料仍保留：每輪ceil(6000/B)次更新，共25輪。")
# 24 geometry
xx=np.linspace(-1.3,1.3,501)
fig,axs=plt.subplots(1,2,figsize=(10,4.7),constrained_layout=True)
for ax in axs:
 for h,col in [(1,"#147d92"),(9,"#b23a48")]:ax.plot(xx,.5*h*xx**2,color=col,label=f"L = {h}δ² / 2")
 ax.set_ylim(0,1.5);ax.set_xlabel("參數位移 δ");ax.set_ylabel("loss 增幅");finish(ax)
axs[0].axhline(.5,color="#666",ls="--");axs[0].set_title("固定高度 0.5：平坦者能走得更遠")
axs[0].scatter([-1,1,-1/3,1/3],[.5]*4,c=["#147d92"]*2+["#b23a48"]*2)
axs[1].axvspan(-.3,.3,alpha=.13,color="#7851a9");axs[1].set_title("固定半徑 0.3：陡峭者 loss 上升更多")
axs[0].legend(fontsize=9)
save(fig,"24-flatness-two-definitions","固定高度與固定半徑","解析二次函數示意，兩種平坦度的比較方式。")
(ROOT/"figure-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"figures":len(manifest),"paths":[r["path"] for r in manifest]},ensure_ascii=False),flush=True)
