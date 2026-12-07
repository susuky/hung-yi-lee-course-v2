"""Figures computed directly from the RBM lesson's numerical results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BLUE="#26749a"
ORANGE="#d77a24"
GREEN="#39866d"
RED="#b64a57"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "savefig.facecolor":"white","figure.facecolor":"white"})
def labels(values):
    return ["".join(str(int(x)) for x in row) for row in values]
def heat(ax, data, title, xlabels=None, ylabels=None, vmin=None, vmax=None, cmap="Blues", annotate=False):
    a=np.asarray(data)
    im=ax.imshow(a, aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_title(title)
    if xlabels is not None: ax.set_xticks(range(len(xlabels)),xlabels,rotation=90 if len(xlabels)>8 else 0)
    if ylabels is not None: ax.set_yticks(range(len(ylabels)),ylabels)
    if annotate:
        low,high=im.get_clim()
        for (i,j),v in np.ndenumerate(a):
            t=(v-low)/(high-low) if high>low else .5
            dark=(cmap=="Blues" and t>.55) or (cmap=="RdBu_r" and abs(2*t-1)>.65)
            ax.text(j,i,f"{v:.3f}",ha="center",va="center",fontsize=9,color="white" if dark else "#17252b")
    return im

def make_figures(result, output_dir):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    g=result["groups"]; manifest=[]
    def save(fig,name,group,caption):
        path=out/(name+".png")
        fig.savefig(path,dpi=165,bbox_inches="tight")
        plt.close(fig)
        manifest.append({"file":path.name,"group":group,"caption":caption})

    d=g["score_features"]; xs=labels(d["states"]); xx=np.arange(16)
    fig,axs=plt.subplots(2,1,figsize=(10,7),layout="constrained",sharex=True)
    axs[0].bar(xx,d["score"],color=BLUE); axs[0].set_ylabel("Score S(x)")
    axs[0].set_title("Four binary units: four single-unit and six pair features")
    axs[1].bar(xx,d["probabilities"],color=ORANGE); axs[1].set_ylabel("exp(S) / Z")
    axs[1].set_xticks(xx,xs,rotation=60); axs[1].set_xlabel("All 16 visible states")
    save(fig,"score-probabilities","score_features","四個二元單元共有 16 種狀態。此例明列四個單點、六個成對特徵；上圖為自訂參數算出的分數，下圖將 exp(S) 正規化成機率。")

    d=g["rbm_exact"]; xs=labels(d["X"]); hs=labels(d["H"])
    fig,axs=plt.subplots(1,2,figsize=(11,8),layout="constrained",gridspec_kw={"width_ratios":[1.25,1]})
    im=heat(axs[0],d["joint"],"All 64 joint probabilities",hs,xs,vmin=0,annotate=True)
    axs[0].set_xlabel("Hidden h"); axs[0].set_ylabel("Visible x")
    fig.colorbar(im,ax=axs[0],label="P(x,h)",shrink=.8)
    yy=np.arange(16); axs[1].barh(yy,d["px"],color=BLUE); axs[1].set_yticks(yy,xs)
    axs[1].set_ylim(15.5,-.5); axs[1].set_xlabel("P(x) = sum over h")
    axs[1].set_title(f"Marginal visible law; Z = {d['Z']:.6f}")
    save(fig,"exact-joint","rbm_exact","16 種可見狀態乘上 4 種隱藏狀態，64 格全部列出。將每一列的四個聯合機率相加，得到右側的 P(x)。")

    mats=[np.asarray(d["conditional_hidden_covariance"]),np.asarray(d["hidden_marginal_covariance"])]
    lim=max(float(np.abs(a).max()) for a in mats)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,a,title in zip(axs,mats,["Cov(h | x=1100)","Cov(h), after summing over x"]):
        im=heat(ax,a,title,["h0","h1"],["h0","h1"],-lim,lim,"RdBu_r",True)
    fig.colorbar(im,ax=axs,label="Covariance",shrink=.8)
    save(fig,"conditional-independence","rbm_exact","固定可見層 x=1100 後，兩個隱藏單元的條件共變異數為零；把 x 積分掉後，隱藏單元的邊際共變異數為負。兩張圖使用相同色階。")

    d=g["likelihood_gradient"]
    names=[f"W{h}{v}" for h in range(2) for v in range(4)]+["b0","b1"]+[f"c{v}" for v in range(4)]
    xx=np.arange(14)
    fig,axs=plt.subplots(2,1,figsize=(11,7),layout="constrained",sharex=True)
    axs[0].bar(xx-.18,d["positive"],.36,label="Data statistic",color=BLUE)
    axs[0].bar(xx+.18,d["negative"],.36,label="Exact model statistic",color=ORANGE)
    axs[0].set_ylabel("Expected sufficient statistic");axs[0].legend()
    axs[1].plot(xx,d["gradient"],"o-",label="Exact likelihood gradient",color=BLUE)
    axs[1].plot(xx,d["cd1_expected_gradient"],"x--",label="Expected CD-1 gradient",color=RED)
    axs[1].axhline(0,color="grey",lw=.7);axs[1].set_xticks(xx,names);axs[1].legend()
    axs[1].set_ylabel("Ascent direction");axs[1].set_xlabel("All 14 parameters")
    save(fig,"likelihood-gradient","likelihood_gradient","上圖把資料端與模型端的期望分開；相減後得到 14 個參數的對數概似梯度。下圖另列 CD-1 的期望更新，兩條線之差就是有限步抽樣帶來的偏差。")

    cases=g["gibbs_kernel"]["cases"]
    fig,axs=plt.subplots(2,2,figsize=(12,10),layout="constrained")
    hi=max(float(np.max(c["kernel"])) for c in cases)
    for ax,c in zip(axs.flat,cases):
        im=heat(ax,c["kernel"],f"Weight scale = {c['scale']:g}",xs,xs,0,hi)
        ax.set_xlabel("Next visible state");ax.set_ylabel("Current visible state")
    fig.colorbar(im,ax=list(axs.flat),label="One full Gibbs-step probability",shrink=.75)
    save(fig,"gibbs-kernels","gibbs_kernel","每格是由某個可見狀態，經 h 再回到 x 的一步轉移機率。四張圖共用色階；每一列的 16 格加起來都是 1。")

    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    for c in cases:
        tr=c["trajectory"];ax.plot([v["step"] for v in tr],[v["total_variation"] for v in tr],"o-",label=f"Weight scale {c['scale']:g}")
    ax.set(xlabel="Full Gibbs steps, starting at x=1100",ylabel="Total variation from the stationary law",ylim=(-.02,1.02))
    ax.set_xscale("symlog",linthresh=1)
    ticks=sorted({v["step"] for c in cases for v in c["trajectory"]})
    ax.set_xticks(ticks,[str(v) for v in ticks]);ax.set_xlim(0,ticks[-1]);ax.grid(alpha=.2);ax.legend()
    save(fig,"gibbs-mixing","gibbs_kernel","從同一個 x=1100 出發，逐步比較抽樣分布與模型穩態分布。縱軸為總變異距離；橫軸保留第 0、1 步，之後採對數間距，點位以實際步數標示。")

    d=g["sampled_learning"]
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    # The sampled experiment always begins from the original W, independent of the exact-example scale.
    import rbm2015_examples as core
    original=core.exact_example(1.0)
    initial=float(np.mean(np.log(np.asarray(original["px"])[[12,3,15]])))
    for j,(method,records) in enumerate(d["methods"].items()):
        a=np.asarray([v["sampled_visible"] for v in records]).reshape(len(records),12)
        im=heat(axs[0,j],a,method+": sampled negative particles",
                [f"p{p}:x{v}" for p in range(3) for v in range(4)],
                [str(v["update"]) for v in records],0,1,"Greys")
        axs[0,j].set_ylabel("Update");axs[0,j].axvline(3.5,color=BLUE);axs[0,j].axvline(7.5,color=BLUE)
        steps=[0]+[v["update"] for v in records]
        vals=[initial]+[v["exact_mean_log_likelihood"] for v in records]
        axs[1,j].plot(steps,vals,"o-",color=BLUE if j==0 else ORANGE)
        axs[1,j].set(xlabel="Update",ylabel="Exact mean log-likelihood on A/B/C")
        axs[1,j].grid(alpha=.2)
    lo=min([initial]+[v["exact_mean_log_likelihood"] for records in d["methods"].values() for v in records]);hi=max([initial]+[v["exact_mean_log_likelihood"] for records in d["methods"].values() for v in records])
    pad=max((hi-lo)*.1,.001)
    for ax in axs[1]:ax.set_ylim(lo-pad,hi+pad)
    fig.colorbar(im,ax=list(axs[0]),ticks=[0,1],label="Sampled binary value",shrink=.8)
    save(fig,"cd-pcd-sampling","sampled_learning","兩種更新使用相同的均勻亂數。CD-1 每輪從三筆資料重開，PCD 接續上一輪粒子。上圖保留每輪三個四維粒子，下圖以相同尺度呈現更新後的精確對數概似。")

    d=g["gaussian_poisson"];ga=d["gaussian"];po=d["poisson"]
    hi=labels(d["hidden_states"]).index("".join(str(int(v)) for v in ga["chosen_hidden"]))
    means=np.asarray(ga["means"])[hi];var=ga["variance"]
    xx=np.linspace(float(means.min()-3*np.sqrt(var)),float(means.max()+3*np.sqrt(var)),300)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for j,mu in enumerate(means):
        density=np.exp(-(xx-mu)**2/(2*var))/np.sqrt(2*np.pi*var)
        axs[0].plot(xx,density,label=f"x{j}: mean={mu:.3f}, variance={var:g}")
        axs[0].axvline(mu,color=[BLUE,ORANGE][j],ls=":",alpha=.7)
    axs[0].set(title="Gaussian conditional densities, h=10",xlabel="Visible value",ylabel="Probability density");axs[0].legend(loc="lower center",bbox_to_anchor=(.5,-.33),fontsize=9)
    for j,values in enumerate(po["count_probabilities"]):
        axs[1].plot(po["counts"],values,"o-",label=f"x{j}: rate={po['rates'][hi][j]:.3f}")
    axs[1].set(title="Poisson probabilities, h=10 (counts 0 to 5)",xlabel="Count",ylabel="Probability mass");axs[1].legend()
    save(fig,"gaussian-poisson","gaussian_poisson","沿用第 40 張投影片的 −(x−c)²，Gaussian 條件變異數為 1/2、平均為 c+Wᵀh/2。右圖以相同 h=10 比較 Poisson 的計數機率，只畫出 n=0 到 5，分布本身延伸至所有非負整數。")

    d=g["dbm_mean_field"];tr=d["trajectory"];steps=[v["iteration"] for v in tr]
    fig,axs=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    xx=np.arange(8);qs=np.asarray(tr[-1]["q"])
    axs[0].bar(xx-.18,np.asarray(d["posterior"]).ravel(),.36,label="Exact posterior",color=BLUE)
    axs[0].bar(xx+.18,qs,.36,label="Final factorized q",color=ORANGE)
    axs[0].set_xticks(xx,labels(d["hidden_states"]),rotation=60);axs[0].set_ylabel("Probability");axs[0].legend()
    axs[0].set_title("Joint hidden states, observed x=10")
    mus=np.array([v["mu1"]+v["mu2"] for v in tr])
    for j in range(3):
        line=axs[1].plot(steps,mus[:,j],"o-",label=f"Mean-field unit {j}")[0]
        axs[1].axhline(d["posterior_means"][j],color=line.get_color(),ls=":",lw=1.2)
    axs[1].set(title="Dotted lines: exact marginal means",xlabel="Coordinate update",ylabel="Hidden mean",ylim=(0,1));axs[1].legend()
    axs[2].plot(steps,[v["elbo"] for v in tr],"o-",label="ELBO",color=BLUE)
    axs[2].axhline(tr[-1]["log_p_x"],label="Exact log P(x)",color=ORANGE,ls="--")
    axs[2].set(title=f"Final KL gap = {tr[-1]['kl']:.6f}",xlabel="Coordinate update",ylabel="Nats");axs[2].legend()
    save(fig,"dbm-mean-field","dbm_mean_field","DBM 的兩層隱藏單元彼此影響。圖中逐輪更新三個平均值，並把完整八狀態後驗與最後的分解近似 q 並排；ELBO 與 log P(x) 的差等於 KL(q‖posterior)。")

    d=g["dbn_bound"];tr=d["trajectory"];steps=[v["update"] for v in tr]
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    axs[0].plot(steps,[v["mean_log_likelihood"] for v in tr],"o-",label="Mean exact log P(x)",color=ORANGE)
    axs[0].plot(steps,[v["mean_elbo"] for v in tr],"x--",label="Mean fixed-q lower bound",color=BLUE)
    axs[0].ticklabel_format(axis="y",useOffset=False);axs[0].set(xlabel="Top RBM update",ylabel="Data-weighted mean (nats)",title="Fixed decoder and fixed bottom posterior q");axs[0].legend()
    for j,label in enumerate(labels(d["visible_states"])):
        axs[1].plot(steps,[v["kl"][j] for v in tr],label="x="+label)
    axs[1].set(xlabel="Top RBM update",ylabel="KL(q(h|x) || new posterior)",title="Gap of each visible state's lower bound");axs[1].legend()
    for ax in axs:ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig,"dbn-lower-bound","dbn_bound","先把底層權重轉置，建立重現舊隱藏先驗的頂層 RBM；第 0 步下界與原模型概似重合。之後固定 decoder 與 q，只更新頂層先驗。右圖保留各個可見狀態的下界差距。")

    d=g["tied_autoencoder"]
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for row,(name,vals) in enumerate(d["losses"].items()):
        p=np.array(vals["after"]);w=p[:6].reshape(2,3);b=p[6:8];c=p[8:]
        after=core.ae_value_grad(w,b,c,np.array(d["x"]),loss=name)
        xx=np.arange(3)
        axs[row,0].bar(xx-.25,d["x"],.25,label="Target",color="#9aa8ae")
        axs[row,0].bar(xx,vals["reconstruction"],.25,label="Before",color=BLUE)
        axs[row,0].bar(xx+.25,after["reconstruction"],.25,label="After one step",color=ORANGE)
        axs[row,0].set(xticks=xx,xticklabels=["x0","x1","x2"],ylim=(0,1),ylabel="Value",title=f"{name}: loss {vals['loss']:.5f} to {vals['after_loss']:.5f}")
        axs[row,0].legend(fontsize=8)
        xx=np.arange(6)
        axs[row,1].bar(xx-.2,np.array(vals["encoder_W_gradient"]).ravel(),.4,label="Encoder contribution",color=BLUE)
        axs[row,1].bar(xx+.2,np.array(vals["decoder_W_gradient"]).ravel(),.4,label="Decoder contribution",color=ORANGE)
        axs[row,1].plot(xx,np.array(vals["W_gradient"]).ravel(),"ko",label="Sum")
        axs[row,1].set_xticks(xx,[f"W{h}{v}" for h in range(2) for v in range(3)])
        axs[row,1].axhline(0,color="grey",lw=.7);axs[row,1].set_ylabel("Loss gradient");axs[row,1].legend(fontsize=8)
    save(fig,"tied-autoencoder","tied_autoencoder","同一個 W 同時用於 encoder 與轉置 decoder，梯度須把兩條路徑相加。此圖分別使用逐維相加的 binary cross-entropy 與半平方和，完整列出六個共享權重的兩項貢獻。")

    d=g["denoising_contractive"];cases=d["denoising_cases"]
    fig,axs=plt.subplots(1,3,figsize=(14,4.3),layout="constrained")
    xx=np.arange(4);masklabels=labels([v["mask"] for v in cases])
    axs[0].bar(xx,[v["probability"] for v in cases],color=BLUE)
    axs[0].set(xticks=xx,xticklabels=masklabels,xlabel="Keep mask",ylabel="Mask probability",title=f"Independent retention p={d['keep_probability']:g}")
    axs[1].bar(xx,[v["loss"] for v in cases],color=ORANGE)
    axs[1].axhline(d["expected_denoising_loss"],color=BLUE,ls="--",label="Probability-weighted mean")
    axs[1].set(xticks=xx,xticklabels=masklabels,xlabel="Keep mask",ylabel="Reconstruction BCE",title="Every corrupted input uses the clean target");axs[1].legend(fontsize=8);axs[1].set_ylim(0,max(v["loss"] for v in cases)*1.22)
    names=["W00","W01","b0","c0","c1"];xx=np.arange(5)
    axs[2].bar(xx-.2,d["clean"]["gradient"],.4,label="Clean BCE gradient",color=BLUE)
    axs[2].bar(xx+.2,np.array(d["penalty_gradient"])*d["lambda_contractive"],.4,label="Weighted Jacobian-penalty gradient",color=ORANGE)
    axs[2].plot(xx,d["total_gradient"],"ko",label="Sum")
    axs[2].set_xticks(xx,names);axs[2].set_ylabel("Loss gradient");axs[2].set_title(f"Contractive lambda={d['lambda_contractive']:g}");axs[2].legend(fontsize=7)
    save(fig,"denoising-contractive","denoising_contractive","左、中圖列完兩個輸入單元的四種遮罩，依各自機率加權重建損失。右圖另算乾淨輸入的 contractive objective，把 BCE 梯度與 λ‖∂h/∂x‖² 的梯度逐參數相加。")

    d=g["margin_bound"]
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    for key,label,color in [("nll","log(1+exp(-2s))",BLUE),("hinge","max(0, gamma-s)",GREEN),("upper","2 hinge + log(1+exp(-2 gamma))",ORANGE)]:
        ax.plot(d["margins"],d[key],"o-",label=label,color=color)
    ax.set(xlabel="Signed margin s = y f(x), y in {-1, +1}",ylabel="Loss",title=f"Large-margin comparison, gamma={d['gamma']:g}")
    ax.legend();ax.grid(alpha=.2)
    save(fig,"margin-bound","margin_bound","六個帶正負號的 margin 逐一代入 logistic negative log-likelihood、hinge 與 Lemma 3.1 的上界。上界含有係數 2 與常數 log(1+exp(−2γ))，兩項都列出。")

    d=g["text_similarity"];words=d["synonym_vocabulary"]
    fig,axs=plt.subplots(1,3,figsize=(13,4.2),layout="constrained")
    for ax,key,title in [(axs[0],"bow_cosines","One-hot bag-of-words cosine"),(axs[1],"code_cosines","Chosen 2D encoder cosine")]:
        im=heat(ax,d[key],title,words,words,-1,1,"RdBu_r",True)
        ax.tick_params(axis="x",rotation=30)
    fig.colorbar(im,ax=list(axs[:2]),label="Cosine similarity",shrink=.8)
    codes=np.asarray(d["codes"])
    for j,word in enumerate(words):
        axs[2].annotate("",xy=codes[j],xytext=(0,0),arrowprops={"arrowstyle":"->","color":[BLUE,ORANGE,GREEN][j],"lw":2})
        axs[2].text(codes[j,0]+.025,codes[j,1]+.025,word,fontsize=9)
    axs[2].axhline(0,color="grey",lw=.6);axs[2].axvline(0,color="grey",lw=.6)
    axs[2].set(xlim=(-.45,1.45),ylim=(-.15,1.3),xlabel="Code dimension 0",ylabel="Code dimension 1",title="Explicitly chosen mapping")
    axs[2].set_aspect("equal")
    save(fig,"text-code-similarity","text_similarity","三個單詞的 one-hot 表示互相垂直。此處直接指定二維 encoder，讓 airplane 與 aircraft 的向量接近，再計算全部 cosine；映射係數完整列在 Notebook，這一圖示未經語料訓練。")

    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--results",default=str(Path(__file__).with_name("results.json")))
    parser.add_argument("--output",default=str(Path(__file__).with_name("figures")))
    args=parser.parse_args()
    rows=make_figures(json.loads(Path(args.results).read_text(encoding="utf-8")),args.output)
    print(json.dumps({"figures":len(rows),"output":args.output},ensure_ascii=False))
