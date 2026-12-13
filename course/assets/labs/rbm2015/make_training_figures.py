"""MNIST plots from the saved RBM and classifier experiment."""
from pathlib import Path
import json, math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
BLUE="#26749a"; ORANGE="#d77a24"; GREEN="#39866d"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"white","savefig.facecolor":"white"})
def read_json(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def load_state(path):return torch.load(path,map_location="cpu",weights_only=True)
def array(t):return t.detach().cpu().numpy()
def reconstruction(model,x):
    with torch.no_grad():
        v=torch.tensor(x,dtype=torch.float32)
        h=torch.sigmoid(v@model["W"].T+model["b"])
        return array(torch.sigmoid(h@model["W"]+model["c"]))

def make_training_figures(run_dir,output_dir):
    run=Path(run_dir);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    result=read_json(run/"results.json");cfg=result["config"];data=np.load(run/"data.npz")
    manifest=[]
    def save(fig,name,caption):
        p=out/(name+".png");fig.savefig(p,dpi=165,bbox_inches="tight");plt.close(fig)
        manifest.append({"file":p.name,"caption":caption})
    def digit(ax,values,title=None):
        ax.imshow(np.asarray(values).reshape(28,28),cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        ax.set_xticks([]);ax.set_yticks([])
        if title:ax.set_title(title,fontsize=9)
    selected=[int(np.flatnonzero(data["fit_labels"]==i)[0]) for i in range(10)]
    fig,axs=plt.subplots(2,10,figsize=(14,3.5),layout="constrained")
    for j,i in enumerate(selected):
        digit(axs[0,j],data["fit_images"][i]/255,f"{j}; ID {data['fit_original_ids'][i]}")
        digit(axs[1,j],data["fit_binary"][i])
    axs[0,0].set_ylabel("Gray /255");axs[1,0].set_ylabel("Fixed binary")
    save(fig,"mnist-gray-binary","依數字 0 到 9 各取 fitting 集儲存順序中的第一筆。上排為原灰階除以 255，下排是這次 RBM 訓練固定使用的 Bernoulli 抽樣；圖上 ID 可回到原始 MNIST 訓練集。")

    histories={m:read_json(run/m/"history.json") for m in ["CD1","PCD"]}
    metrics=[("reconstruction_bce_per_image","Reconstruction BCE / image"),
             ("reconstruction_mse_per_pixel","Reconstruction MSE / pixel"),
             ("one_bit_pseudologlikelihood_estimate","One-bit pseudo-log-likelihood estimate"),
             ("active_hidden_mean","Mean hidden activation")]
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for ax,(key,title) in zip(axs.flat,metrics):
        for m,color in [("CD1",BLUE),("PCD",ORANGE)]:
            ax.plot([r["epoch"] for r in histories[m]],[r[key] for r in histories[m]],"o-",label=m,color=color)
        ax.set(xlabel="RBM epoch",ylabel=title);ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.legend();ax.grid(alpha=.15)
    save(fig,"mnist-rbm-history","每個 epoch 都用相同 validation 圖片計算四個診斷值。BCE 每張圖加總 784 像素，MSE 則除以像素數；左下為固定翻轉位置的一位元 pseudo-log-likelihood 估計，計算式與數值表列在 Notebook。")

    states={"Initial":load_state(run/"shared-rbm-initial.pt"),
            "CD1":load_state(run/"CD1/last.pt"),"PCD":load_state(run/"PCD/last.pt"),
            "PCD fine-tuned":load_state(run/"PCD-finetuned/best.pt")}
    limit=max(float(s["W"].abs().max()) for s in states.values())
    for title,stem in [("Initial","initial"),("CD1","cd1"),("PCD","pcd"),("PCD fine-tuned","finetuned")]:
        w=array(states[title]["W"]);n=len(w);cols=min(8,n);rows=math.ceil(n/cols)
        fig,axs=plt.subplots(rows,cols,figsize=(max(7,cols*1.25),rows*1.25+.6),layout="constrained",squeeze=False)
        for j,ax in enumerate(axs.flat):
            if j<n:
                im=ax.imshow(w[j].reshape(28,28),cmap="RdBu_r",vmin=-limit,vmax=limit,interpolation="nearest")
                ax.set_title(f"h{j}",fontsize=8);ax.set_xticks([]);ax.set_yticks([])
            else:ax.axis("off")
        fig.suptitle(f"{title}: all {n} hidden filters",fontsize=13)
        fig.colorbar(im,ax=list(axs.flat),label="Weight; shared scale for all four banks",shrink=.7)
        save(fig,"mnist-features-"+stem,f"{title} 的全部 {n} 個 hidden 權重各還原成 28×28。四組權重圖共用對稱色階與相同單元順序，可逐格比較隨機初始化、CD1、PCD 與 PCD 微調後的改變。")

    chosen=[int(np.flatnonzero(data["validation_labels"]==i)[0]) for i in range(10)]
    x=data["validation_images"][chosen].astype(np.float32)/255
    rows=[("Input",x)]+[(m,reconstruction(states[m],x)) for m in ["Initial","CD1","PCD"]]
    fig,axs=plt.subplots(4,10,figsize=(14,6.2),layout="constrained")
    for row,(name,values) in enumerate(rows):
        for j in range(10):
            digit(axs[row,j],values[j],f"{j}; ID {data['validation_original_ids'][chosen[j]]}" if row==0 else None)
        axs[row,0].set_ylabel(name)
    save(fig,"mnist-reconstruction","從 validation 集依儲存順序各取一個數字。由灰階輸入算 hidden 條件平均，再算 visible sigmoid，得到三排確定性的平均重建；所有圖片共用 0 到 1 灰階。")

    chains={m:np.load(run/m/"sampled-chain.npz") for m in ["CD1","PCD"]}
    nsteps=min(6,len(chains["CD1"]["offsets"])-1)
    particles=min(4,min(np.diff(chains["CD1"]["offsets"])[:nsteps]))
    fig,axs=plt.subplots(nsteps,particles*2,figsize=(particles*2*1.45,nsteps*1.4+.5),layout="constrained",squeeze=False)
    for row in range(nsteps):
        for mi,m in enumerate(["CD1","PCD"]):
            start=int(chains[m]["offsets"][row])
            for p in range(particles):
                ax=axs[row,mi*particles+p]
                digit(ax,chains[m]["visible"][start+p],f"{m} particle {p}" if row==0 else None)
        axs[row,0].set_ylabel(f"Update {row+1}")
    save(fig,"mnist-first-samples",f"保留前 {nsteps} 次更新、各前 {particles} 個 negative 粒子的實際二元影像。PCD 接續前次粒子；CD1 每次由當批資料起步。每步亂數種子、抽樣 offset 與完整二元陣列都保留在執行目錄。")

    names=list(result["classifiers"])
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout="constrained",sharex=True,sharey=True)
    for ax,name in zip(axs.flat,names):
        history=read_json(run/name/"history.json");epochs=[r["epoch"] for r in history]
        for split,color in [("train",BLUE),("validation",ORANGE)]:
            ax.plot(epochs,[r[split]["mean_cross_entropy"] for r in history],label=split,color=color)
        best=result["classifiers"][name]["best_epoch"];value=result["classifiers"][name]["best_validation"]["mean_cross_entropy"]
        ax.scatter([best],[value],marker="*",s=120,c="black",zorder=5,label=f"Selected epoch {best}")
        ax.set(title=name,xlabel="Classifier epoch",ylabel="Mean cross-entropy");ax.legend(fontsize=8);ax.grid(alpha=.15)
    save(fig,"mnist-classifier-history","六個條件全部呈現，橫軸與縱軸尺度相同。星號依 validation cross-entropy 最小值選取；train 曲線僅使用那批有標記的 fitting 子集。")

    fig,ax=plt.subplots(figsize=(12,6),layout="constrained")
    xx=np.arange(len(names))
    for j,(split,color) in enumerate([("best_train",BLUE),("best_validation",ORANGE),("best_test",GREEN)]):
        values=[100*result["classifiers"][name][split]["correct"]/result["classifiers"][name][split]["count"] for name in names]
        bars=ax.bar(xx+(j-1)*.26,values,.26,label=split.replace("best_",""),color=color)
        ax.bar_label(bars,labels=[f"{v:.2f}" for v in values],fontsize=8,padding=3)
    ax.set_xticks(xx,[s.replace("-","\n",1) for s in names]);ax.set(ylim=(0,110),ylabel="Accuracy (%)",title="All six conditions, each selected by validation CE")
    ax.legend(loc="upper left",ncols=3)
    save(fig,"mnist-six-condition-accuracy","六組模型各自選定 checkpoint 後，再一起列出訓練、validation 與原始 10,000 筆 test 的準確率。每個數字都用 correct/count 計算，表格另保留樣本數與 cross-entropy。")

    matrices=[]
    for name in names:
        ev=np.load(run/name/"best-test.npz");cm=np.zeros((10,10),dtype=int)
        np.add.at(cm,(ev["labels"],ev["predictions"]),1);matrices.append(cm)
    limit=max(int(cm.max()) for cm in matrices)
    fig,axs=plt.subplots(2,3,figsize=(13,8),layout="constrained")
    for ax,name,cm in zip(axs.flat,names,matrices):
        im=ax.imshow(cm,cmap="Blues",vmin=0,vmax=limit)
        ax.set(title=name,xlabel="Predicted digit",ylabel="True digit",xticks=range(10),yticks=range(10))
    fig.colorbar(im,ax=list(axs.flat),label="Test-image count; shared scale",shrink=.75)
    save(fig,"mnist-test-confusions","六組測試集 confusion matrix 共用計數色階。橫軸是預測、縱軸是真值；每一列的樣本數由原始 MNIST 測試集決定，完整 10×10 數表另存 CSV。")

    ev=np.load(run/"PCD-finetuned/best-test.npz")
    errors=np.flatnonzero(ev["predictions"]!=ev["labels"])[:12]
    cols=6;rows=max(1,math.ceil(len(errors)/cols))
    fig,axs=plt.subplots(rows,cols,figsize=(12,rows*2.1),layout="constrained",squeeze=False)
    for j,ax in enumerate(axs.flat):
        if j<len(errors):
            i=int(errors[j]);pred=int(ev["predictions"][i]);truth=int(ev["labels"][i]);prob=ev["probabilities"][i,pred]
            digit(ax,data["test_images"][i]/255,f"ID {i}: {truth} -> {pred}\nP(pred)={prob:.3f}")
        else:ax.axis("off")
    save(fig,"mnist-first-errors","PCD 微調模型依原始 test ID 順序列出的前 12 個錯誤。每格附真值、預測與該預測的模型機率；全部 10,000 筆預測保留於 best-test.npz 與 Notebook 匯出的 CSV。")

    (out/"training-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    data.close()
    for v in chains.values():v.close()
    return manifest

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--run",default=str(Path(__file__).with_name("training")))
    p.add_argument("--output",default=str(Path(__file__).with_name("figures")))
    a=p.parse_args()
    rows=make_training_figures(a.run,a.output)
    print(json.dumps({"figures":len(rows),"output":a.output},ensure_ascii=False))
