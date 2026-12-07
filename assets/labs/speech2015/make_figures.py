"""Figures calculated from the speech lesson's saved numerical groups."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator

BLUE="#26749a"; ORANGE="#d77a24"; GREEN="#39866d"; RED="#b64a57"; PURPLE="#78619e"
COLORS=[BLUE,ORANGE,GREEN,RED,PURPLE]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
    "axes.spines.top":False,"axes.spines.right":False,
    "figure.facecolor":"white","savefig.facecolor":"white"})

def heat(ax,a,title,x=None,y=None,signed=False,annot=True,limits=None):
    a=np.asarray(a,dtype=float)
    kw={"cmap":"RdBu_r" if signed else "Blues"}
    if signed:
        limit=max(float(np.abs(a).max()),1e-12);kw.update(vmin=-limit,vmax=limit)
    if limits is not None:kw.update(vmin=limits[0],vmax=limits[1])
    im=ax.imshow(a,aspect="auto",interpolation="nearest",**kw)
    ax.set_title(title)
    if x is not None:ax.set_xticks(range(len(x)),x,rotation=55 if len(x)>6 else 0)
    if y is not None:ax.set_yticks(range(len(y)),y)
    if annot and a.size<=90:
        lo,hi=im.get_clim()
        for (i,j),v in np.ndenumerate(a):
            t=(v-lo)/(hi-lo) if hi>lo else .5
            dark=abs(2*t-1)>.65 if signed else t>.6
            ax.text(j,i,f"{v:.3g}",ha="center",va="center",fontsize=8,
                    color="white" if dark else "#18313a")
    return im

def bars(ax,labels,values,title,ylabel,color=BLUE):
    xs=np.arange(len(values));ax.bar(xs,values,color=color)
    ax.set_xticks(xs,labels,rotation=35 if max(map(len,map(str,labels)),default=0)>12 else 0)
    ax.set_title(title);ax.set_ylabel(ylabel)
    ax.axhline(0,color="#adb8bc",lw=.6)

def token_label(seq):
    return "".join("_ABCD"[int(v)] for v in seq) or "(empty)"

def build(groups,output_dir):
    g=groups;out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);manifest=[]
    def save(fig,name,keys,lesson,caption):
        fig.savefig(out/(name+".png"),dpi=160,bbox_inches="tight");plt.close(fig)
        manifest.append(dict(filename=name+".png",title=caption.split("。")[0],
            groups=keys,lesson=lesson,caption=caption))
    d=g["bayes_words"];fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout="constrained")
    for ax,key,title in zip(axes,["acoustic","language_probability","posterior_within_candidates"],
                            ["Acoustic likelihood","Language prior","Posterior within 3 candidates"]):
        ax.barh(range(3),d[key],color=BLUE);ax.set_yticks(range(3),["A","B","C"])
        ax.invert_yaxis();ax.set_title(title);ax.set_xlabel("Value")
    save(fig,"bayes-word-candidates",["bayes_words"],"acoustic",
         "聲學分數、語言機率與候選句後驗。A、B、C 的完整句子列在算例表；最後一欄只在這三個候選內正規化。")

    d=g["framing_splicing"];fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    heat(axes[0],d["source_indices"],"Source frame indices",["offset -1","offset 0","offset +1"],list(range(5)))
    heat(axes[1],d["spliced"],"Five spliced inputs: 3 frames x 3 features",list(range(9)),list(range(5)))
    axes[0].set_ylabel("Current frame");axes[1].set_ylabel("Current frame")
    save(fig,"frame-splicing",["framing_splicing"],"acoustic",
         "拼接前後的每一格。最左與最右的上下文用邊界幀補齊，因此索引會重複；五筆三維特徵變成五筆九維輸入。")

    d=g["hmm_paths"];paths=d["paths"];fig,axes=plt.subplots(2,1,figsize=(11,7),layout="constrained")
    labs=["".join(map(str,p["path"])) for p in paths]
    bars(axes[0],labs,[p["joint_probability"] for p in paths],"All eight state paths","Joint probability")
    heat(axes[1],np.array([p["path"] for p in paths]),"The paths whose probabilities are summed",
         ["t0","t1","t2"],labs)
    axes[0].set_title(f"Sum = {d['likelihood']:.6f}; best path = {''.join(map(str,d['best_path']))}")
    save(fig,"hmm-all-paths",["hmm_paths"],"acoustic",
         "八條 HMM 路徑逐條算完。上圖的八個機率相加得到觀測概似；取最大值才是 Viterbi 要找的路徑。")

    fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for ax,key,title in zip(axes.flat,["alpha","beta","gamma","viterbi_scores"],
        ["Forward alpha: includes current emission","Backward beta: excludes current emission",
         "Posterior state occupancy gamma","Viterbi partial-path scores"]):
        heat(ax,d[key],title,["state 0","state 1"],["t0","t1","t2"]);ax.set_ylabel("Time")
    save(fig,"hmm-forward-backward",["hmm_paths"],"acoustic",
         "同一筆觀測的 forward、backward、後驗占用與 Viterbi 表。alpha 含當前幀的 emission，beta 從下一幀開始；兩者乘起來再除以整句概似得到 gamma。")

    d=g["hmm_learning"];fig,axes=plt.subplots(2,2,figsize=(10,8),layout="constrained")
    for ax,key in zip(axes.flat,["A_before","A_after","B_before","B_after"]):
        a=np.asarray(d[key]);im=heat(ax,a,key.replace("_"," "),list(range(a.shape[1])),list(range(a.shape[0])),limits=(0,1))
    fig.colorbar(im,ax=list(axes.flat),label="Probability",shrink=.8)
    fig.suptitle(f"One EM update: likelihood {d['likelihood_before']:.6f} -> {d['likelihood_after']:.6f}")
    save(fig,"hmm-em-update",["hmm_learning"],"acoustic",
         "一次 Baum–Welch 更新前後的轉移與 emission 矩陣。新參數由 gamma、xi 的期望計數正規化而來，完整計數與初始機率另列在表中。")

    d=g["hmm_long_scaling"];fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    axes[0].plot(np.arange(1,d["frames"]+1),np.cumsum(np.log(d["local_normalizers"])),color=BLUE)
    axes[0].set(xlabel="Frames processed",ylabel="Cumulative log likelihood",title="Add log normalizers instead of multiplying tiny values")
    bars(axes[1],["state 0","state 1"],d["last_scaled_alpha"],"Last normalized forward vector","Probability")
    save(fig,"hmm-long-sequence",["hmm_long_scaling"],"acoustic",
         "長序列中的縮放。每幀把 forward 向量正規化，另外累加正規化常數的 log；算例保留所有中間常數，能直接和 log-domain forward 對照。")

    d=g["gaussian_mixture"];fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    x=np.linspace(min(d["means"])-1,max(d["means"])+1,500);total=np.zeros_like(x)
    for j,(w,mu,sd) in enumerate(zip(d["weights"],d["means"],d["std"])):
        curve=w*np.exp(-.5*((x-mu)/sd)**2)/(sd*np.sqrt(2*np.pi));total+=curve
        axes[0].plot(x,curve,"--",label=f"Weighted component {j}",color=COLORS[j])
    axes[0].plot(x,total,color=GREEN,label="Mixture density")
    axes[0].scatter(d["x"],d["density"],color=RED,zorder=3)
    axes[0].set(xlabel="Observed feature",ylabel="Density",title="A density may be greater than one");axes[0].legend()
    heat(axes[1],d["responsibilities"],"Component responsibilities",["component 0","component 1"],d["x"])
    axes[1].set_ylabel("Observed feature")
    save(fig,"gaussian-mixture",["gaussian_mixture"],"acoustic",
         "高斯混合的密度與責任值。曲線高度是密度；指定區間的機率要看面積。右圖把各成分的加權密度除以總密度。")

    d=g["frame_dnn"];fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    heat(axes[0,0],d["hidden"],"Sigmoid hidden activations",["h0","h1"],["sample 0","sample 1"])
    heat(axes[0,1],d["probabilities"],"Frame-class probabilities",["class 0","class 1","class 2"],["sample 0","sample 1"])
    bars(axes[1,0],list(map(str,range(len(d["gradient"])))),d["gradient"],"All 17 parameter gradients","dL / dtheta")
    axes[1,0].set_xlabel("Flattened order: W, b, V, c")
    bars(axes[1,1],["before","after"],[d["loss"],d["loss_after"]],"One gradient-descent update","Mean cross entropy")
    save(fig,"frame-dnn-gradient",["frame_dnn"],"acoustic",
         "逐幀 DNN 的 forward 與一次參數更新。17 個梯度依 W、b、V、c 順序排列；表格同時保存每層輸入、鏈式梯度與更新前後的參數。")

    d=g["low_rank"];fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    bound=max(float(np.max(np.abs(a))) for a in [d["W"]]+[c["approximation"] for c in d["cases"][:2]])
    heat(axes[0,0],d["W"],"Dense W",list(range(3)),list(range(4)),True,limits=(-bound,bound))
    for ax,case in zip([axes[0,1],axes[1,0]],d["cases"][:2]):
        im=heat(ax,case["approximation"],f"Rank {case['rank']}; error {case['frobenius_error']:.4f}",
             list(range(3)),list(range(4)),True,limits=(-bound,bound))
    fig.colorbar(im,ax=[axes[0,0],axes[0,1],axes[1,0]],label="Weight",shrink=.8)
    axes[1,1].plot(d["dense_output"],"ko-",label="Dense")
    for case in d["cases"]:axes[1,1].plot(case["output"],"o--",label=f"Rank {case['rank']}")
    axes[1,1].set(title="Output W x",xlabel="Output coordinate",ylabel="Value");axes[1,1].legend()
    save(fig,"low-rank-factorization",["low_rank"],"acoustic",
         "低秩分解如何改變矩陣與輸出。這個 4×3 小例子的 rank 2 分解需 14 次乘法，原矩陣只需 12 次；是否省計算要一起看維度與 rank。")

    d=g["tandem_features"];fig,ax=plt.subplots(figsize=(7,6),layout="constrained")
    X=np.asarray(d["training_hidden_features"]);y=np.asarray(d["training_labels"])
    for j in sorted(set(y)):
        ax.scatter(X[y==j,0],X[y==j,1],color=COLORS[j],label=f"State {j}",s=80)
    test=d["test_feature"];ax.scatter(*test,marker="*",s=170,color=RED,label="Test feature")
    ax.set(xlabel="Hidden feature 0",ylabel="Hidden feature 1",title="A neural representation becomes the GMM input")
    ax.legend()
    save(fig,"tandem-hidden-features",["tandem_features"],"acoustic",
         "Tandem 算例先取神經網路的隱層特徵，再估各狀態的高斯模型。圖中標出四筆訓練特徵與一筆測試特徵；均值、變異數與密度另列完整表格。")

    d=g["hybrid_prior"];fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
    heat(axes[0],d["posterior"],"DNN posterior q(s|x)",["state 0","state 1"],["t0","t1","t2"])
    heat(axes[1],d["likelihood_ratio"],"Acoustic ratio q(s|x) / prior(s)",["state 0","state 1"],["t0","t1","t2"])
    cand=d["candidates"];xs=np.arange(2);raw=np.array([c["raw_posterior_product"]*c["lm"] for c in cand])
    ratio=np.array([c["joint_score"] for c in cand])
    axes[2].bar(xs-.18,raw/raw.sum(),.36,label="Using q",color=BLUE)
    axes[2].bar(xs+.18,ratio/ratio.sum(),.36,label="Using q / prior",color=ORANGE)
    axes[2].set_xticks(xs,["001","111"]);axes[2].set(title="Candidate ranking changes",ylabel="Normalized score within these 2 paths");axes[2].legend()
    save(fig,"hybrid-prior-correction",["hybrid_prior"],"acoustic",
         "除以 state prior 會改變解碼排名。左圖是後驗，中央是聲學比例分數；右圖都乘入同一份語言機率，再各自在兩條候選路徑內正規化。")

    d=g["sequence_mmi"];fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    heat(axes[0],d["features"],"Features of 3 complete hypotheses",list(range(4)),["reference","other 1","other 2"])
    bars(axes[1],["h0","h1","h2"],d["posterior"],"Sequence posterior","Probability")
    bars(axes[2],list(map(str,range(4))),d["gradient"],"Expected minus reference features","Loss gradient")
    save(fig,"sequence-mmi-gradient",["sequence_mmi"],"acoustic",
         "整句 MMI 的梯度從候選句的期望特徵減去正解特徵。三個候選、四個特徵與語言分數全部保留，能逐項重算 softmax 與更新。")

    d=g["ctc_collapse"];fig,ax=plt.subplots(figsize=(12,4.5),layout="constrained");ax.axis("off")
    rows=[]
    for case in d["cases"]:rows.append([" ".join(case["path"]),case["collapsed"] or "(empty)"])
    tab=ax.table(cellText=rows,colLabels=["Raw frame path","Collapse adjacent repeats, then remove blanks"],
                 loc="center",cellLoc="left",colWidths=[.48,.52])
    tab.auto_set_font_size(False);tab.set_fontsize(11);tab.scale(1,2.2)
    ax.set_title("Blank separates two occurrences of the same label",pad=12)
    save(fig,"ctc-collapse-rules",["ctc_collapse"],"acoustic",
         "CTC 先合併相鄰重複，再刪 blank。E blank E 會留下兩個 E；EE 只留一個。DEEP 的兩個 E 之間要有 blank，因此至少需要五幀。")

    d=g["ctc_enumeration"];fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    heat(axes[0],d["probabilities"],"Three frames x three labels",d["alphabet"],["t0","t1","t2"])
    labs=[token_label(z["label"]) for z in d["labels"]];vals=[z["probability"] for z in d["labels"]]
    bars(axes[1],labs,vals,"Sum all 27 raw paths by collapsed label","Label probability")
    axes[1].tick_params(axis="x",rotation=45)
    save(fig,"ctc-path-sums",["ctc_enumeration"],"acoustic",
         "三幀、三個符號共有 27 條 raw path。把折疊後相同的標籤序列加總，最高分標籤會與逐幀 greedy 選出的空字串不同。")

    d=g["ctc_dynamic_program"];fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    labels=["_0","A1","_2","A3","_4"]
    for ax,key,title in zip(axes.flat,["alpha","beta","state_posterior","class_posterior"],
        ["Forward alpha","Backward beta","Alignment-state posterior","Class posterior: sum repeated states"]):
        a=np.asarray(d[key]);heat(ax,a,title,labels if a.shape[1]==5 else d["alphabet"],list(range(a.shape[0])))
        ax.set_ylabel("Frame")
    save(fig,"ctc-aa-alignment",["ctc_dynamic_program"],"acoustic",
         "AA 的完整 CTC 動態規劃。兩個 A 在對齊圖上是不同位置；右下圖再把屬於同一輸出類別的位置加總，形成訓練用的軟對齊目標。")

    d=g["ctc_gradient"];fig,axes=plt.subplots(1,3,figsize=(13,5),layout="constrained")
    heat(axes[0],d["probabilities"],"Network probabilities q",["_","A","B"],list(range(4)),limits=(0,1))
    im=heat(axes[1],d["ctc"]["class_posterior"],"Posterior alignment target",["_","A","B"],list(range(4)),limits=(0,1))
    fig.colorbar(im,ax=list(axes[:2]),label="Probability",shrink=.8)
    heat(axes[2],d["ctc"]["logit_gradient"],"Logit gradient: q - posterior",["_","A","B"],list(range(4)),True)
    fig.suptitle(f"CTC NLL: {d['loss']:.6f} -> {d['loss_after']:.6f} after one update")
    save(fig,"ctc-soft-target-gradient",["ctc_gradient"],"acoustic",
         "CTC 的 logit 梯度是 q 減去對齊後驗。這裡每一格都有實值，九個輸出層參數的梯度與一次更新也完整保存在算例中。")

    d=g["ctc_prefix"];fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax,(title,rows) in zip(axes.flat,[("No pruning",d["exact"][-1])]+
                             [(f"Beam {k}",d["beams"][str(k)][-1]) for k in [1,2,3]]):
        labs=[token_label(r["label"]) for r in rows];xs=np.arange(len(rows))
        pb=np.array([r["blank_probability"] for r in rows]);pn=[r["nonblank_probability"] for r in rows]
        ax.bar(xs,pb,color=BLUE,label="Ends in blank");ax.bar(xs,pn,bottom=pb,color=ORANGE,label="Ends in nonblank")
        ax.set_xticks(xs,labs,rotation=45);ax.set(title=title,ylabel="Retained probability");ax.set_ylim(0,.46)
    axes[0,0].legend()
    save(fig,"ctc-prefix-blank-nonblank",["ctc_prefix"],"acoustic",
         "Prefix beam 分開追蹤兩種結尾。每個前綴分成 blank 結尾與非 blank 結尾，重複字母的延伸規則由此決定；剪枝後保留的機率總量也隨之減少。")

    d=g["edit_distance"];fig,axes=plt.subplots(1,2,figsize=(13,6),layout="constrained")
    heat(axes[0],d["word_result"]["dynamic_program"],"Word edit distance = 3; denominator = 6",
         ["∅"]+d["hypothesis"],["∅"]+d["reference"])
    heat(axes[1],d["character_result"]["dynamic_program"],"Character edit distance = 1; denominator = 4",
         ["∅"]+list(d["character_hypothesis"]),["∅"]+list(d["character_reference"]))
    for ax in axes:ax.set_xlabel("Hypothesis prefix");ax.set_ylabel("Reference prefix")
    save(fig,"word-character-edit-distance",["edit_distance"],"acoustic",
         "WER 與字元錯誤率都先算編輯距離，再除以正解長度。完整回溯保存在表中；同分路徑使用固定的 match/substitution、deletion、insertion 順序。")

    d=g["whole_word"];fig,axes=plt.subplots(1,4,figsize=(12,6),layout="constrained")
    limits=(min(np.min(d[k]) for k in ["short_input","short_padded","long_input","long_cropped"]),max(np.max(d[k]) for k in ["short_input","short_padded","long_input","long_cropped"]))
    for ax,key,title in zip(axes,["short_input","short_padded","long_input","long_cropped"],
                            ["Short: 6 frames","Padded: 8 frames","Long: 12 frames","Center crop: 8 frames"]):
        a=np.asarray(d[key]);im=heat(ax,a,title,["f0","f1"],list(range(len(a))),limits=limits)
    fig.colorbar(im,ax=list(axes),label="Feature value",shrink=.8)
    save(fig,"whole-word-fixed-length",["whole_word"],"acoustic",
         "整詞輸入如何對齊固定長度。短詞兩端補零，長詞取中央八幀；字母 n-gram、語音與文字 embedding 的排名 loss 另用完整數值表接續。")

    d=g["historical_depth"];fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    axes[0].plot(d["layers"],d["word_error_rate"],"o-",color=BLUE)
    axes[0].set(xlabel="Hidden layers (width 2048)",ylabel="WER (%)",title="Seide et al. 2011: original table");axes[0].set_xticks(d["layers"])
    bars(axes[1],["1 x 4634","7 x 2048"],[d["single_4634_original_table"],d["deep7x2048"]],
         "Similar parameter budget","WER (%)")
    for i,v in enumerate([d["single_4634_original_table"],d["deep7x2048"]]):axes[1].text(i,v+.3,f"{v:.1f}",ha="center")
    save(fig,"historical-depth-wer",["historical_depth"],"adaptation",
         "Seide 2011 原表的深度與 WER。相近參數量比較採原論文 22.4% 與 17.1%；原課投影片的淺層數字印成 22.6%，講義保留原圖並就近標示差異。")

    d=g["word_lattice"];fig,axes=plt.subplots(1,3,figsize=(13,5),layout="constrained")
    heat(axes[0],d["probabilities"],"Shared frame probabilities",["_","A","B"],list(range(6)))
    labs=[token_label(z["target"]) for z in d["hypotheses"]]
    bars(axes[1],labs,d["hmm_normalized_scores"],"HMM complete paths + language prior","Normalized candidate score")
    bars(axes[2],labs,d["ctc_normalized_scores"],"CTC alignments + language prior","Normalized candidate score",ORANGE)
    for ax in axes[1:]:ax.set_ylim(0,1)
    save(fig,"word-lattice-complete-paths",["word_lattice"],"acoustic",
         "同一份逐幀機率送進四個候選詞圖。HMM 使用 q/prior 與轉移機率，CTC 加總合法對齊；兩邊都只接收抵達末兩個位置的完整路徑，再乘語言先驗。")

    d=g["tied_emission_gradient"];fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout="constrained")
    heat(axes[0],[d["logical_path"],d["emission_ids"]],"Different graph nodes may share emissions",list(range(4)),["logical state","emission set"])
    heat(axes[1],d["logical_state_gradient"],"Gradient at each logical state",["mean dim 0","mean dim 1"],["state 0","state 1","state 2"],True)
    heat(axes[2],d["shared_mean_gradient"],"Add gradients mapped to the same emission",["mean dim 0","mean dim 1"],["set 0","set 1"],True)
    save(fig,"tied-emission-gradients",["tied_emission_gradient"],"acoustic",
         "共享 emission 參數時，圖上的邏輯狀態仍然各自保留。狀態 0 與 2 對同一組均值貢獻梯度，最後相加更新。")

    d=g["representation_factors"];db=g["davies_bouldin"];fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    for row in d["combinations"]:
        x=row["observation"];axes[0].scatter(*x,c=COLORS[row["phone"]],marker=["o","^"][row["speaker"]],s=90)
        axes[0].annotate(f"p{row['phone']}/s{row['speaker']}",x,xytext=(4,4),textcoords="offset points")
    axes[0].set(xlabel="Feature 0",ylabel="Feature 1",title="Phone effect + speaker effect")
    bars(axes[1],["3D raw","2D content"],[db["raw"]["index"],db["content"]["index"]],
         "Davies–Bouldin index on the actual coordinates","DB index")
    save(fig,"speaker-phone-factors",["representation_factors","davies_bouldin"],"adaptation",
         "六種語音與講者組合可用三個語音向量加兩個講者向量表達。右圖的 DB index 由完整座標計算；這個另造的三維例子去掉講者方向後，類內散布明顯縮小。")

    d=g["kld_adaptation"];fig,axes=plt.subplots(2,2,figsize=(10,8),layout="constrained")
    for ax,key,title in zip(axes.flat,["original_probabilities","adapted_probabilities","mixed_targets","gradient"],
        ["Fixed teacher probabilities","Adapted model probabilities","(1-rho) one-hot + rho teacher","Gradient averaged over 3 examples"]):
        im=heat(ax,d[key],title,["class 0","class 1","class 2"],list(range(3)),key=="gradient",limits=None if key=="gradient" else (0,1))
        if key=="mixed_targets":probability_image=im
    fig.colorbar(probability_image,ax=[axes[0,0],axes[0,1],axes[1,0]],label="Probability",shrink=.8)
    save(fig,"kld-soft-targets",["kld_adaptation"],"adaptation",
         "KLD 適應把原模型的機率留作軟目標。方向是 KL(teacher‖adapted)，teacher 固定；softmax 機率減去混合目標，再除以樣本數得到 logit 梯度。")

    d=g["shared_input_transform"];fig,axes=plt.subplots(1,4,figsize=(13,4),layout="constrained")
    per=np.asarray(d["per_frame_weight_gradient"])
    bound=max(float(np.abs(per).max()),float(np.abs(per.sum(0)).max()),1e-12)
    for i in range(3):heat(axes[i],per[i],f"Frame {i} contribution",["output 0","output 1"],["input 0","input 1"],True,limits=(-bound,bound))
    im=heat(axes[3],per.sum(0),"Shared weight gradient: sum all frames",["output 0","output 1"],["input 0","input 1"],True,limits=(-bound,bound))
    fig.colorbar(im,ax=list(axes),label="Weight gradient",shrink=.8)
    save(fig,"shared-input-transform",["shared_input_transform"],"adaptation",
         "同一個輸入轉換先用在每一幀，再做上下文拼接。三幀共用一組權重，反傳時把三份權重梯度相加。")

    d=g["svd_adaptation"];fig,axes=plt.subplots(1,3,figsize=(11,4.5),layout="constrained")
    heat(axes[0],d["bottleneck"],"Frozen V produces a 2D bottleneck",["dim 0","dim 1"],["sample 0","sample 1"],True)
    heat(axes[1],d["Wa"],"Only this 2 x 2 adapter is trained",["input 0","input 1"],["output 0","output 1"],True)
    heat(axes[2],d["gradient"],"Adapter gradient",["input 0","input 1"],["output 0","output 1"],True)
    save(fig,"svd-small-adapter",["svd_adaptation"],"adaptation",
         "在固定的兩個分解因子之間放入小型 adapter。此例只更新四個參數，前後因子、bottleneck、輸出機率與完整梯度都能逐步追算。")

    d=g["speaker_concat"];fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    heat(axes[0],d["concatenated_input"],"Repeat one speaker vector at every frame",
         ["x0","x1","speaker0","speaker1"],list(range(3)),True)
    heat(axes[1],np.stack([d["bias"],np.asarray(d["speaker_vector"])@np.asarray(d["speaker_weights"]),d["conditional_bias"]]),
         "Speaker vector changes the first-layer bias",["unit 0","unit 1","unit 2"],["base bias","speaker term","conditional bias"],True)
    save(fig,"speaker-vector-bias",["speaker_concat"],"adaptation",
         "把講者向量接在每幀後面，等同為第一層加上講者相關的 bias。圖中把原 bias、講者項與兩者相加的結果分開列出。")

    d=g["multitask"];fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout="constrained")
    bound=max(float(np.max(np.abs(d[k]))) for k in ["hidden_gradient_A","hidden_gradient_B","hidden_gradient_total"])
    for ax,key,title in zip(axes,["hidden_gradient_A","hidden_gradient_B","hidden_gradient_total"],
                            ["Weighted head A contribution","Weighted head B contribution","Sum at shared hidden layer"]):
        im=heat(ax,d[key],title,["h0","h1","h2"],["sample 0","sample 1"],True,limits=(-bound,bound))
    fig.colorbar(im,ax=list(axes),label="Hidden gradient",shrink=.8)
    save(fig,"multitask-shared-gradient",["multitask"],"adaptation",
         "兩個任務的梯度在共享隱層相加。圖中的兩份貢獻已乘各自 loss 權重；只啟用 A 時，B 頭的所有梯度為零，另有完整表格。")

    d=g["multilingual_transfer"];fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    axes[0].plot(d["target_hours"],d["baseline_CER"],"o-",label="Baseline")
    axes[0].plot(d["target_hours"],d["transfer_CER"],"o-",label="Transfer")
    axes[0].set(xscale="log",xlabel="Mandarin labeled hours",ylabel="CER (%)",title="Huang et al. 2013, Table 4")
    axes[0].set_xticks(d["target_hours"],list(map(str,d["target_hours"])));axes[0].legend()
    xs=np.arange(3)
    for j,(key,label) in enumerate([("english_baseline","Baseline"),("english_head_only","Head only"),("english_all_layers","All layers")]):
        axes[1].bar(xs+(j-1)*.24,d[key],.24,label=label,color=COLORS[j])
    axes[1].set_xticks(xs,list(map(str,d["english_hours"])))
    axes[1].set(xlabel="English labeled hours",ylabel="WER (%)",title="English transfer, Table 3");axes[1].legend()
    save(fig,"multilingual-transfer-tables",["multilingual_transfer"],"adaptation",
         "跨語言轉移的原論文數字。左圖為中文 CER，右圖為英文 WER；中文 9 小時的更新範圍未在原文邊界敘述中明列，因此圖上不替它指定更新層數。")

    d=g["stft_mfcc"];fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    t=np.arange(len(d["signal"]))/d["sample_rate"]*1000
    axes[0,0].plot(t,d["signal"],color=BLUE);axes[0,0].set(xlabel="Time (ms)",ylabel="Amplitude",title="Constructed 500 Hz + 1500 Hz waveform")
    heat(axes[0,1],d["frames"],"Overlapping frames before windowing",list(range(d["nfft"])),list(range(len(d["frames"]))),True,False)
    axes[1,0].plot(d["window"],"o-",color=GREEN);axes[1,0].set(title="Hamming window",xlabel="Sample within frame",ylabel="Weight")
    im=heat(axes[1,1],np.asarray(d["power"]).T,"Power spectrum |FFT|^2 / N",list(range(len(d["frames"]))),[f"{v:g}" for v in d["frequencies"]],False,False)
    axes[1,1].set(xlabel="Frame",ylabel="Frequency (Hz)");fig.colorbar(im,ax=axes[1,1],label="Power")
    save(fig,"waveform-to-spectrum",["stft_mfcc"],"adaptation",
         "波形、重疊分幀、窗函數與功率譜逐步接起來。算例使用短小的合成訊號，FFT 的實部、虛部、功率與重疊相加重建值全部保留。")

    fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for row in d["mel_weights"]:axes[0,0].plot(d["frequencies"],row,"o-")
    axes[0,0].set(xlabel="Frequency (Hz)",ylabel="Filter weight",title="Three mel filters on the discrete FFT bins")
    heat(axes[0,1],d["log_mel"],"Log mel energies",["mel 0","mel 1","mel 2"],list(range(len(d["frames"]))),True)
    heat(axes[1,0],d["mfcc"],"All orthonormal DCT coefficients",["c0","c1","c2"],list(range(len(d["frames"]))),True)
    err=np.asarray(d["truncated_log_mel_reconstruction"])-np.asarray(d["log_mel"])
    heat(axes[1,1],err,"Error after retaining only c0 and c1",["mel 0","mel 1","mel 2"],list(range(len(d["frames"]))),True)
    save(fig,"mel-log-dct",["stft_mfcc"],"adaptation",
         "Mel 濾波、取 log 與 DCT 的每一步。保留全部 DCT 係數可以回到原 log-mel；只留兩個係數時，右下圖直接顯示丟掉的細節。")

    d=g["learned_filterbanks"];fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for ax,key,title in zip(axes.flat,["normalized_positive_power","positive_weights","log_features","log_weight_gradient"],
        ["Normalize log power, then exponentiate","Positive local filter weights","Log filter energies","Gradient of log-parameterized weights"]):
        a=np.asarray(d[key]);heat(ax,a,title,list(range(a.shape[1])),list(range(a.shape[0])),key=="log_weight_gradient")
    save(fig,"learned-positive-filterbank",["learned_filterbanks"],"adaptation",
         "可學習濾波器用 exp 參數化確保權重為正，再用局部 support 限定頻帶。圖中保留輸入正規化、濾波能量、log 特徵與梯度；support 外的梯度為零。")

    d=g["raw_filters"];fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for j,row in enumerate(d["weights"]):axes[0,0].plot(row,"o-",label=f"FIR {j}")
    axes[0,0].set(title="Signed waveform filters",xlabel="Filter sample",ylabel="Weight");axes[0,0].legend()
    for j,row in enumerate(d["frequency_response"]):axes[0,1].plot(np.linspace(0,.5,len(row)),row,label=f"FIR {j}")
    axes[0,1].set(title="Magnitude response (32-point FFT)",xlabel="Cycles per sample",ylabel="Magnitude");axes[0,1].legend()
    heat(axes[1,0],d["response"],"Sliding-filter outputs",["FIR 0","FIR 1"],d["patch_starts"],True)
    heat(axes[1,1],d["weight_gradient"],"Gradient for all 16 filter weights",list(range(8)),["FIR 0","FIR 1"],True)
    save(fig,"raw-waveform-filters",["raw_filters"],"adaptation",
         "直接吃波形的 FIR 濾波器可以有正負權重。上排看時域權重與頻率響應，下排追五個滑動位置的輸出和十六個權重梯度。")

    d=g["cnn_pool_maxout"];fig,axes=plt.subplots(2,2,figsize=(10,8),layout="constrained")
    heat(axes[0,0],d["response"],"Convolution: position x filter",["filter 0","filter 1"],list(range(4)),True)
    heat(axes[0,1],d["spatial_pool"],"Pool across position in each two-row block",["filter 0","filter 1"],["block 0","block 1"],True)
    heat(axes[1,0],np.asarray(d["maxout"])[:,None],"Maxout across filters at each position",["max"],list(range(4)),True)
    heat(axes[1,1],d["response_gradient"],"Joint max: only the winning cells receive gradient",["filter 0","filter 1"],list(range(4)),True)
    save(fig,"pooling-versus-maxout",["cnn_pool_maxout"],"adaptation",
         "Pooling 與 maxout 比的是不同軸。這張圖明列位置乘濾波器的回應矩陣，最後一格再顯示同時取兩軸最大值時，梯度落在哪些贏家。")

    d=g["hierarchical_network"];fig,axes=plt.subplots(2,3,figsize=(13,9),layout="constrained")
    heat(axes[0,0],d["patches"],"Three overlapping 3-frame inputs",list(range(6)),d["patch_starts"],True)
    heat(axes[0,1],d["hidden"],"Shared lower-network activations",["h0","h1"],d["local_centers"])
    heat(axes[0,2],d["input_gradient"],"Input gradients add at overlapping frames",["feature 0","feature 1"],list(range(len(d["X"]))),True)
    bound=max(float(np.max(np.abs(d["per_branch_weight_gradient"]))),1e-12)
    for j,ax in enumerate(axes[1]):
        im=heat(ax,d["per_branch_weight_gradient"][j],
             f"Weight-gradient contribution: center {d['local_centers'][j]}",
             ["hidden 0","hidden 1"],list(range(6)),True,limits=(-bound,bound))
        ax.set_ylabel("Flattened input coordinate")
    fig.colorbar(im,ax=list(axes[1]),label="Weight gradient",shrink=.8)
    save(fig,"shared-hierarchical-context",["hierarchical_network"],"adaptation",
         "階層網路把同一個底層網路用在三個時間位置。每個位置產生兩維特徵，接到上層；共享 W 的梯度由下排三個矩陣相加，重疊位置的輸入梯度也會累加。")

    d=g["context_latency"];fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    rows=d["cases"];half=np.array([r["window_ms"]/2 for r in rows]);future=np.array([r["hop_ms"]*r["right_frames"] for r in rows])
    ax.barh(range(3),half,label="Half of the analysis window",color=BLUE)
    ax.barh(range(3),future,left=half,label="Future-frame offsets",color=ORANGE)
    ax.set_yticks(range(3),["25 ms window, +/-4 frames","5 centers with 9-frame subnets","32 ms window, 11-frame splice"])
    ax.set(xlabel="Audio still needed after current frame center (ms)",title="Lookahead follows the timestamp convention")
    ax.legend(loc="lower right");ax.invert_yaxis()
    save(fig,"context-lookahead",["context_latency"],"adaptation",
         "延遲從當前分析窗的中心起算。右邊還要等的音訊等於半個窗長，加上未來幀的位移；雙向整句模型另以整句接收時間計算。")

    d=g["enhancement_phase"];fs=g["stft_mfcc"]["sample_rate"];fig,axes=plt.subplots(2,1,figsize=(11,7),layout="constrained",sharex=True)
    t=np.arange(len(d["clean"]))/fs*1000
    axes[0].plot(t,d["clean"],label="Clean",color=BLUE);axes[0].plot(t,d["noisy"],label="Noisy",color=ORANGE,alpha=.75)
    axes[0].set_title(f"Input SNR = {d['input_snr_db']:.3f} dB");axes[0].legend();axes[0].set_ylabel("Amplitude")
    axes[1].plot(t,d["clean"],label="Clean",color=BLUE)
    axes[1].plot(t,d["clean_magnitude_noisy_phase_waveform"],label="Clean magnitude + noisy phase",color=RED,alpha=.8)
    axes[1].set_title(f"Oracle-magnitude diagnostic: output SNR = {d['oracle_magnitude_output_snr_db']:.3f} dB")
    axes[1].set(xlabel="Time (ms)",ylabel="Amplitude");axes[1].legend()
    bound=max(float(np.max(np.abs(d[k]))) for k in ["clean","noisy","clean_magnitude_noisy_phase_waveform"])*1.05
    for ax in axes:ax.set_ylim(-bound,bound)
    save(fig,"enhancement-noisy-phase",["enhancement_phase"],"adaptation",
         "把乾淨幅度和含噪相位接回去，波形仍會留下誤差。這個算術實驗直接使用已知乾淨幅度，目的是看相位在重建中造成的影響。")

    d=g["voice_dtw"];fig,axes=plt.subplots(1,2,figsize=(11,6),layout="constrained")
    path=np.asarray(d["path"])
    for ax,key,title in zip(axes,["local_cost","accumulated_cost"],["Local squared distance","Accumulated cost and selected DTW path"]):
        heat(ax,d[key],title,list(range(len(d["target"]))),list(range(len(d["source"]))))
        ax.plot(path[:,1],path[:,0],"o-",color=RED,lw=2)
        for label in ax.texts:
            x,y=label.get_position();label.set_position((x,y-.22));label.set_color("#18313a")
            label.set_bbox(dict(facecolor="white",alpha=.85,edgecolor="none",pad=1))
        ax.set(xlabel="Target frame",ylabel="Source frame")
    save(fig,"voice-conversion-dtw",["voice_dtw"],"adaptation",
         "兩段平行錄音幀數不同，先用 DTW 找配對。左圖每格是平方距離，右圖累加路徑成本；紅線產生後續迴歸使用的來源與目標幀配對。")

    d=g["voice_trajectory"];fig,axes=plt.subplots(2,1,figsize=(11,7),layout="constrained")
    T=len(d["target_static"]);x=np.arange(T)
    for values,label,color in [(d["target_static"],"Target",BLUE),
        (d["predicted_static_delta_delta2"][:T],"Raw static predictions",ORANGE),
        (d["generated_trajectory"],"Generated consistent trajectory",GREEN)]:
        axes[0].plot(x,values,"o-",label=label,color=color)
    axes[0].set(xlabel="Frame",ylabel="Static feature",title="Static, delta and delta-delta predictions share one trajectory");axes[0].legend()
    xx=np.arange(3*T);axes[1].bar(xx-.18,d["frame_gradient"],.36,label="Frame loss gradient",color=BLUE)
    axes[1].bar(xx+.18,d["sequence_gradient"],.36,label="Trajectory loss gradient",color=ORANGE)
    axes[1].set_xticks(xx,[f"{part}{i}" for part in ["s","d","dd"] for i in range(T)],rotation=45)
    axes[1].set_ylabel("Gradient (loss normalizations differ)");axes[1].legend()
    save(fig,"voice-trajectory-consistency",["voice_trajectory"],"adaptation",
         "先把 static、delta、delta-delta 的預測投影成一致軌跡，再算整段誤差。下圖分別畫逐幀 loss 與序列 loss 的梯度；兩個 loss 的正規化定義保留在表中。")

    d=g["historical_feature_tables"];fig,axes=plt.subplots(2,2,figsize=(13,10),layout="constrained")
    x=np.arange(4)
    for j,(key,label) in enumerate([("eval_50h_sigmoid","50h sigmoid"),("eval_50h_relu","50h ReLU"),("eval_250h_sigmoid","250h sigmoid"),("eval_250h_relu","250h ReLU")]):
        axes[0,0].plot(x,d["tuske"][key],"o-",label=label)
    axes[0,0].set_xticks(x,d["tuske"]["features"]);axes[0,0].set(title="Tuske 2014: matched evaluation sets",ylabel="WER (%)");axes[0,0].legend(fontsize=8)
    td=d["toth"]
    axes[0,1].bar(x-.18,td["dev"],.36,label="Development",color=BLUE)
    axes[0,1].bar(x+.18,td["core"],.36,label="Core test",color=ORANGE)
    axes[0,1].set_xticks(x,["Hier. ReLU","Hier. maxout","ReLU + drop","Maxout + drop"],rotation=20)
    axes[0,1].set(title="Toth 2014: TIMIT",ylabel="Phone error rate (%)");axes[0,1].legend()
    xd=d["xu"]["matched_mean"];bars(axes[1,0],list(xd),list(xd.values()),"Xu 2014: matched-condition average","PESQ")
    axes[1,0].tick_params(axis="x",rotation=35)
    for j,key in enumerate(["beam11","beam15"]):
        z=d["bengio"][key];axes[1,1].plot(list(z),list(z.values()),"o-",label=key)
    axes[1,1].set(title="Bengio 2014: 1900h, lattice rescoring",ylabel="WER (%)");axes[1,1].legend()
    save(fig,"historical-feature-results",["historical_feature_tables"],"adaptation",
         "四篇原論文各在自己的資料與指標下比較。圖中分開標出 WER、TIMIT phone error 與 PESQ；額外的新 SNR、跨語言與聽測結果完整列在算例表。")
    (out/"figures.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return manifest

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--results",default=str(Path(__file__).with_name("results.json")))
    p.add_argument("--output",default=str(Path(__file__).with_name("figures")));a=p.parse_args()
    groups=json.loads(Path(a.results).read_text(encoding="utf8"))
    result=build(groups,a.output);print(json.dumps({"figures":len(result),"output":a.output}))
