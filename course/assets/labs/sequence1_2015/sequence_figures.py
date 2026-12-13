"""Figures for the fully worked Sequence (1), Spring 2015 examples."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import NullFormatter
from PIL import Image

BLUE="#245B88"; ORANGE="#C8662B"; TEAL="#147D78"; GRAY="#788590"; RED="#B43D4B"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
    "axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold",
    "axes.labelcolor":"#243442","text.color":"#243442","figure.facecolor":"white",
    "axes.facecolor":"white","savefig.facecolor":"white","axes.unicode_minus":True})

def arr(x): return np.asarray(x,dtype=float)
def path_label(p): return "".join(str(int(v)) for v in p)
def heat(ax,a,title,rows=None,cols=None,cmap="Blues",vmin=None,vmax=None,fmt=".2f"):
    a=arr(a);mask=np.ma.masked_invalid(a)
    finite=a[np.isfinite(a)]
    if vmin is None:vmin=float(finite.min()) if finite.size else 0.
    if vmax is None:vmax=float(finite.max()) if finite.size else 1.
    if vmax==vmin:vmax=vmin+1.
    cm=plt.get_cmap(cmap).copy();cm.set_bad("#E5E9ED")
    im=ax.imshow(mask,aspect="auto",cmap=cm,vmin=vmin,vmax=vmax)
    ax.set_title(title,pad=10)
    ax.set_xticks(range(a.shape[1]),cols if cols is not None else [str(i) for i in range(a.shape[1])])
    ax.set_yticks(range(a.shape[0]),rows if rows is not None else [str(i) for i in range(a.shape[0])])
    if a.size<=140:
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                v=a[i,j]
                if np.isfinite(v):
                    color=cm(Normalize(vmin,vmax)(v));lum=.2126*color[0]+.7152*color[1]+.0722*color[2]
                    text=format(v,fmt)
                    if text.startswith("-") and float(text)==0:text=text[1:]
                    fg="white" if lum<.46 else "#132A3B"
                else:text="−∞";fg="#46535E"
                ax.text(j,i,text,ha="center",va="center",fontsize=9,color=fg)
    return im

def numeric_label(v):
    return "≈0" if 0<abs(v)<1e-12 else f"{v:.4g}"

def value_limits(values,headroom=.20):
    vals=arr(values)
    span=max(float(np.ptp(vals)),float(np.max(np.abs(vals))),1e-12)
    if span<=1e-12:span=1.
    lower=0. if float(vals.min())>=-1e-12 else float(vals.min())-.13*span
    return lower,max(0,float(vals.max()))+headroom*span,span

def bars(ax,labels,values,title,ylabel="",color=BLUE):
    vals=arr(values);xx=np.arange(len(vals));ax.bar(xx,vals,color=color,width=.64)
    ax.set_xticks(xx,labels);ax.set_title(title,pad=10);ax.set_ylabel(ylabel)
    ax.axhline(0,color="#A6B1BA",lw=.8);ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    lo,hi,span=value_limits(vals);ax.set_ylim(lo,hi)
    for i,v in enumerate(vals):
        near=abs(v)<1e-12
        ax.text(i,(0. if near else v)+(.035*span if v>=0 or near else -.035*span),numeric_label(v),ha="center",va="bottom" if v>=0 or near else "top",fontsize=9)

def paired(ax,labels,left,right,title,names=("before","after"),ylabel=""):
    left=arr(left);right=arr(right);x=np.arange(len(labels));width=.36
    ax.bar(x-width/2,left,width,color=BLUE,label=names[0]);ax.bar(x+width/2,right,width,color=ORANGE,label=names[1])
    ax.set_xticks(x,labels);ax.set_title(title,pad=10);ax.set_ylabel(ylabel)
    lo,hi,span=value_limits(np.r_[left,right],.45);ax.set_ylim(lo,hi)
    ax.legend(frameon=False,loc="upper left")
    ax.axhline(0,color="#A6B1BA",lw=.8);ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    if len(labels)<=4:
        for offset,vals in [(-width/2,left),(width/2,right)]:
            for j,v in enumerate(vals):
                ax.text(j+offset,v+(.025*span if v>=0 else -.025*span),numeric_label(v),ha="center",va="bottom" if v>=0 else "top",fontsize=8)

def trellis(ax,result,title,vmin=None,vmax=None):
    d=arr(result["delta"]);heat(ax,d.T,title,rows=[f"label {i}" for i in range(d.shape[1])],cols=[f"t={i}" for i in range(d.shape[0])],cmap="YlGnBu",vmin=vmin,vmax=vmax)
    y=np.asarray(result["path"],int);ax.plot(np.arange(len(y)),y+.28,color=ORANGE,lw=2,marker="o",markersize=6,markerfacecolor="white",markeredgewidth=1.5)
    ax.set_xlabel("best path: "+path_label(y)+f"  |  complete score = {result['score']:.6g}")

def build_figures(groups,output_dir):
    gs={g["id"]:g for g in groups};out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);manifest=[]
    def save(number,slug,fig,ids,caption):
        fig.tight_layout(pad=1.5)
        p=out/f"{number:02d}-{slug}.png";fig.savefig(p,dpi=160,bbox_inches="tight");plt.close(fig)
        with Image.open(p) as im: width,height=im.size
        manifest.append(dict(number=number,id=slug,path=p.resolve().relative_to(Path(__file__).resolve().parents[3]).as_posix(),width=width,height=height,groups=ids,caption=caption))
    def io(key): g=gs[key];return g["inputs"],g["outputs"]
    i,o=io("original-feature-counts");fig,ax=plt.subplots(1,3,figsize=(12,4),gridspec_kw={"width_ratios":[1.4,1,1]})
    heat(ax[0],o["emission_counts"],"Word / tag counts",i["tag_order"],i["vocabulary_order"],fmt=".0f",vmin=0,vmax=2)
    heat(ax[1],o["transition_counts"],"Tag transitions",i["tag_order"],i["tag_order"],fmt=".0f",vmin=0,vmax=2)
    heat(ax[2],np.array([o["start_counts"],o["end_counts"]]),"Sequence boundaries",["START","END"],i["tag_order"],fmt=".0f",vmin=0,vmax=2)
    save(1,"feature-counts",fig,["original-feature-counts"],"The dog ate the homework 的 emission、transition、起點與終點次數，依圖中順序接成 27 維特徵；所有數值都來自同一句話。")

    i,o=io("original-hmm-counts");fig,ax=plt.subplots(1,3,figsize=(13,4))
    heat(ax[0],o["emission_probabilities"],"P(word | tag)",i["tag_order"],i["vocabulary"],vmin=0,vmax=1)
    heat(ax[1],o["transition_probabilities_including_end"],"P(next | tag)",i["tag_order"],i["transition_columns"],vmin=0,vmax=1)
    c=gs["original-hmm-counterexample"]["outputs"];m=gs["manual-discriminative-factor"]["outputs"]
    paired(ax[2],["N→V","N→D"],c["local_products"],m["unnormalized_branch_scores"],"Two candidate branches",("HMM factors","manual factors"),"product of two factors")
    save(2,"hmm-factors",fig,["original-hmm-counts","original-hmm-counterexample","manual-discriminative-factor"],"先用 9／9／1 筆資料估每個條件機率，再比較 N→V,a 與 N→D,a。右圖的第二組是原課手動指定的因子，兩組都畫未正規化的局部分數。")

    i,o=io("mooney-normalization");fig,ax=plt.subplots(1,2,figsize=(10,4))
    paired(ax[0],i["tag_order"],o["original_outgoing_sums"],o["normalized_outgoing_sums"],"Outgoing mass, including END",("original diagram","normalized model"),"sum")
    bars(ax[1],["original","normalized"],[o["original_path_prior"],o["normalized_path_prior"]],"Path factor products: PN→V→D→N","product of path factors")
    save(3,"mooney-normalization",fig,["mooney-normalization"],"原圖 Noun 的三條出邊合計 1.05，原路徑的因子乘積為 0.0076。把三項各除以 1.05 後，完整機率模型的路徑先驗約為 0.007238。")

    i,o=io("mooney-viterbi");fig,ax=plt.subplots(2,1,figsize=(9,7))
    trellis(ax[0],o["viterbi"],"John saw the saw: Viterbi log scores")
    heat(ax[1],o["forward_backward"]["node_marginals"],"Posterior tag probabilities",i["words"],["PN","V","D","N"],vmin=0,vmax=1)
    save(4,"mooney-viterbi",fig,["mooney-viterbi"],"上圖保留每個時間點與標籤的最佳前綴 log 分數，橘線為回溯路徑；下圖列出給定整句後的各位置標籤機率。")

    i,o=io("greedy-failure");fig,ax=plt.subplots(1,2,figsize=(10,4))
    en=o["enumeration"];bars(ax[0],[path_label(p) for p in en["paths"]],en["scores"],"All four complete paths","score")
    bars(ax[1],["greedy","Viterbi"],[o["greedy"]["score"],o["viterbi"]["score"]],"Greedy = "+path_label(o["greedy"]["path"])+"; Viterbi = "+path_label(o["viterbi"]["path"]),"complete score")
    save(5,"greedy-failure",fig,["greedy-failure","beam-undergenerating"],"第一步的局部 2 分會引向 −4 分的轉移。完整路徑比較顯示，先取 1 分、再接 3 分的路徑總分最高。beam=1 在這個例子保留了同樣的局部選擇。")

    i,o=io("shared-chain-paths");fig,ax=plt.subplots(2,1,figsize=(10,7));labels=[path_label(p) for p in o["paths"]]
    bars(ax[0],labels,o["scores"],"Eight complete path scores","score")
    bars(ax[1],labels,o["probabilities"],"One global normalizer","P(path | x)")
    save(6,"all-paths",fig,["shared-chain-paths"],"同一組 12 個權重替八條路徑打分，再用同一個 Z 正規化。上下圖使用相同路徑順序，可以直接追蹤分數如何變成機率。")

    i,o=io("forward-partition");b=gs["backward-marginals"]["outputs"];fig,ax=plt.subplots(1,2,figsize=(10,4))
    both=np.r_[arr(o["log_alpha"]).ravel(),arr(b["log_beta"]).ravel()];lo=float(both.min());hi=float(both.max())
    heat(ax[0],o["log_alpha"],"Forward log α",["t=0","t=1","t=2"],["0","1"],vmin=lo,vmax=hi)
    heat(ax[1],b["log_beta"],"Backward log β",["t=0","t=1","t=2"],["0","1"],vmin=lo,vmax=hi)
    fig.suptitle(f"log Z = {o['logZ']:.8f};  Z = {o['Z']:.8f}",y=1.04)
    save(7,"forward-backward",fig,["forward-partition","backward-marginals"],"Forward 收集左邊所有前綴，backward 收集右邊所有後綴。兩張 log 表共用色階；終點的加總與直接列舉八條路徑得到同一個 Z。")

    fig,ax=plt.subplots(1,3,figsize=(12,4))
    heat(ax[0],b["node_marginals"],"Node marginals",["t=0","t=1","t=2"],["0","1"],vmin=0,vmax=1)
    for q in range(2):heat(ax[q+1],b["edge_marginals"][q],f"Edge {q}→{q+1}",["prev 0","prev 1"],["next 0","next 1"],vmin=0,vmax=1,fmt=".4g")
    save(8,"marginals",fig,["backward-marginals"],"節點與邊的機率共用 0 到 1 色階。每張邊表加總為 1，按列或按欄相加，分別回到相鄰兩端的節點機率。")

    i,o=io("crf-gradient");fig,ax=plt.subplots(2,1,figsize=(11,7))
    paired(ax[0],[str(j) for j in range(12)],o["gold_phi"],o["expected_phi"],"Observed and expected feature counts",("gold","model expectation"),"count")
    bars(ax[1],[str(j) for j in range(12)],o["log_likelihood_gradient"],"Ascent direction: observed − expected","gradient")
    ax[1].set_xlabel("flattened feature coordinate")
    save(9,"crf-gradient",fig,["crf-gradient"],"每一維都先比較正解次數與模型期望。下圖為 log likelihood 的上升方向；若最小化 NLL，梯度符號反過來。")

    i,o=io("crf-hessian");fig,ax=plt.subplots(1,2,figsize=(12,5));h=arr(o["hessian"]);m=float(np.max(np.abs(h)))
    im=heat(ax[0],h,"Covariance of path features",cmap="RdBu_r",vmin=-m,vmax=m,fmt=".2f");fig.colorbar(im,ax=ax[0],shrink=.8)
    bars(ax[1],[str(j) for j in range(12)],o["eigenvalues"],"Hessian eigenvalues","eigenvalue")
    save(10,"crf-hessian",fig,["crf-hessian"],"log Z 的 Hessian 等於模型分布下的特徵共變異數。矩陣中的正負值表示特徵共同變動方向；全部特徵合起來的曲率由右圖特徵值判讀；絕對值小於 10⁻¹² 的浮點結果標成 ≈0。")

    i,o=io("batch-and-regularization");fig,ax=plt.subplots(1,2,figsize=(12,4))
    paired(ax[0],[str(j) for j in range(12)],o["sum_gradient"],o["mean_gradient"],"Two examples: sum versus mean",("sum","mean"),"NLL gradient")
    paired(ax[1],[str(j) for j in range(12)],o["mean_gradient"],o["mean_regularized_gradient"],"Add λw once",("mean gradient","+ regularizer"),"gradient")
    limits=value_limits(np.r_[o["sum_gradient"],o["mean_gradient"],o["mean_regularized_gradient"]],.45)
    for a0 in ax:a0.set_ylim(limits[0],limits[1])
    save(11,"batch-regularization",fig,["batch-and-regularization"],"兩筆資料的 sum gradient 是 mean gradient 的兩倍；採用平均 NLL 時，再加一次 λw。圖中的 λ=0.3。")

    i,o=io("crf-one-update");fig,ax=plt.subplots(1,2,figsize=(12,4))
    paired(ax[0],[path_label(p) for p in o["paths_before"]["paths"]],o["paths_before"]["probabilities"],o["paths_after"]["probabilities"],"One CRF step",("before","after"),"P(path | x)")
    bars(ax[1],["before","after"],[o["nll_before"],o["nll_after"]],"Gold negative log likelihood","NLL")
    save(12,"crf-update",fig,["crf-one-update"],"以 η=0.2 做一次 CRF 更新後，重新計算全部路徑分數、Z 與機率。右圖用正解 NLL 觀察這一步的效果。")

    i,o=io("global-normalization-question");fig,ax=plt.subplots(2,1,figsize=(11,6))
    labels=[path_label(p) for p in i["all_y"]]
    heat(ax[0],o["joint_probabilities"],"Joint P(x,y) over 16 configurations",["x=010","x=101"],labels,vmin=0,vmax=1)
    heat(ax[1],o["conditional_from_joint"],"Conditional P(y|x), normalize each row",["x=010","x=101"],labels,vmin=0,vmax=1)
    save(13,"global-normalization",fig,["global-normalization-question"],"上圖把兩種輸入、八種輸出一起正規化；下圖再固定輸入，各列除以自己的 P(x)。正因子 exp(w) 可以大於 1，最後的機率由完整分母決定。")

    i,o=io("overlapping-input-features");fig,ax=plt.subplots(1,2,figsize=(12,4),gridspec_kw={"width_ratios":[1.7,1]})
    heat(ax[0],i["X"],"Overlapping input features",i["words"],["bias","capital","-ing","prev cap.","next -ing"],vmin=0,vmax=1,fmt=".0f")
    u=arr(o["unary"]);m=max(1e-9,float(np.max(np.abs(u))))
    heat(ax[1],u,"Unary scores",i["words"],i["label_order"],cmap="RdBu_r",vmin=-m,vmax=m)
    save(14,"overlapping-features",fig,["overlapping-input-features"],"前一詞是否大寫、下一詞是否以 ing 結尾，都可以成為目前位置的輸入特徵。左圖是明列的特徵表，右圖是同一權重矩陣算出的 unary。")

    i,o=io("local-normalization-label-bias");fig,ax=plt.subplots(1,2,figsize=(10,4))
    heat(ax[0],i["branch_step_scores"],"Evidence along each legal branch",["mismatch","match"],["start","step 1","step 2"],cmap="RdBu_r",vmin=-2,vmax=2)
    paired(ax[1],["mismatch","match"],o["local_path_probabilities"],o["global_path_probabilities"],"Where does the evidence go?",("local norm.","global norm."),"path probability")
    save(15,"label-bias",fig,["local-normalization-label-bias"],"單一出口的局部 softmax 固定為 1，後兩步的好壞證據被消去。全域正規化則保留整條路徑的 −4 與 +4 分差。")

    i,o=io("score-scale-and-probability");fig,ax=plt.subplots(1,2,figsize=(12,4),gridspec_kw={"width_ratios":[1.8,1]})
    heat(ax[0],[r["probabilities"] for r in o],"Same scores, different scales",[f"scale={r['weight_scale']:g}" for r in o],[path_label(p) for p in i["paths"]],vmin=0,vmax=1,fmt=".3f")
    bars(ax[1],[str(r["weight_scale"]) for r in o],[r["entropy_nats"] for r in o],"Distribution entropy","nats")
    save(16,"score-scale",fig,["score-scale-and-probability"],"正倍數縮放保留最高分路徑，卻改變機率集中程度。scale=0 時所有路徑同分，程式依明列的 tie rule 選出一條。")

    i,o=io("perceptron-one-update");fig,ax=plt.subplots(2,1,figsize=(11,7))
    paired(ax[0],[str(j) for j in range(12)],o["update_direction"],o["crf_update_direction"],"One prediction versus a distribution",("Perceptron","CRF ascent"),"update direction")
    paired(ax[1],[str(j) for j in range(12)],i["w"],o["w_after"],"Perceptron weights",("before","after"),"weight")
    save(17,"perceptron-update",fig,["perceptron-one-update"],"Perceptron 扣掉一條目前預測的特徵，CRF 扣掉所有路徑的期望特徵。兩個更新方向使用相同輸入、正解與初始權重。")

    i,o=io("averaged-perceptron");fig,ax=plt.subplots(2,1,figsize=(12,7));weights=arr([r["w_after"] for r in o["trace"]]);m=float(np.max(np.abs(weights)))
    heat(ax[0],weights,"Weights after each presentation",[f"{j+1}: epoch {r['epoch']+1}, ex {r['example']+1}" for j,r in enumerate(o["trace"])],[str(j) for j in range(12)],cmap="RdBu_r",vmin=-m,vmax=m,fmt=".1f")
    paired(ax[1],[str(j) for j in range(12)],o["last_w"],o["averaged_w"],"Last weight and average of six weights",("last","averaged"),"weight")
    save(18,"averaged-perceptron",fig,["averaged-perceptron"],"平均包含六個處理完資料的時點，連沒有更新的時點也算入。上圖每一列是一份權重，下圖比較最後一列與六列平均。")

    i,o=io("original-dna-loss");fig,ax=plt.subplots(figsize=(11,3.5));ax.set_xlim(-.6,len(i["gold"])-.4);ax.set_ylim(-.7,2);ax.axis("off")
    for r,seq in enumerate([i["gold"],i["prediction"]]):
        for j,ch in enumerate(seq):ax.text(j,1-r,ch,ha="center",va="center",fontsize=23,color=RED if j in o["zero_based_mismatches"] else BLUE,bbox=dict(boxstyle="round,pad=.25",facecolor="#FCE8E7" if j in o["zero_based_mismatches"] else "#EEF3F7",edgecolor="none"))
    for j in range(len(i["gold"])):ax.text(j,1.65,str(j+1),ha="center",fontsize=10)
    ax.text(0,-.65,"Hamming count = 3    |    Hamming fraction = 0.3    |    sequence 0/1 loss = 1",fontsize=12)
    save(19,"dna-loss",fig,["original-dna-loss"],"原課兩條 DNA 在第 4、7、10 個位置不同；同一次預測用不同 loss 記錄，分別得到 3、0.3 與 1。")

    i,o=io("structured-hinge-upper-bound");fig,ax=plt.subplots(1,2,figsize=(13,4),gridspec_kw={"width_ratios":[1.7,1]})
    labs=[path_label(p) for p in i["paths"]];paired(ax[0],labs,i["scores"],o["all_augmented_values"],"Add the loss to every candidate",("ordinary score","score + loss"),"value")
    bars(ax[1],["actual\nloss","first\nbound","structured\nhinge"],[o["actual_loss"],o["first_bound"],o["hinge"]],"Two steps to an upper bound","value")
    save(20,"hinge-upper-bound",fig,["structured-hinge-upper-bound"],"先利用一般預測的分數不低於正解，得到第一個上界；再對所有輸出取最大值，得到 structured hinge。左圖讓每條候選的 loss 獎勵都看得見。")

    i,o=io("margin-and-scaling");fig,ax=plt.subplots(1,3,figsize=(13,4))
    heat(ax[0],[r["scores"] for r in o],"Candidate scores",[f"×{r['scale']:g}" for r in o],["gold","wrong 1","wrong 2"],cmap="RdBu_r",vmin=-1.6,vmax=1.6)
    bars(ax[1],[str(r["scale"]) for r in o],[r["hinge"] for r in o],"Margin shortfall","hinge")
    bars(ax[2],[str(r["scale"]) for r in o],[r["norm_squared"] for r in o],"Cost of larger weights","squared norm")
    save(21,"margin-scaling",fig,["margin-and-scaling"],"四種倍率都把正解排第一；提高倍率會擴大分差、縮小 margin shortfall，同時增加權重平方和。")

    i,o=io("regularizer-and-perturbation");fig,ax=plt.subplots(1,2,figsize=(10,4))
    vecs=[(arr(i["w"]),"w",BLUE),(arr(i["delta_phi"]),"delta phi",ORANGE),(arr(i["orthogonal_delta_phi"]),"orthogonal delta",TEAL)]
    for v,label,col in vecs:ax[0].arrow(0,0,*v,width=.004,head_width=.025,length_includes_head=True,color=col);ax[0].text(v[0]+.015,v[1]+.01,label,color=col,fontsize=10)
    ax[0].set(xlim=(-.08,.5),ylim=(-.5,.35),title="Direction matters");ax[0].set_aspect("equal");ax[0].axhline(0,color=GRAY,lw=.6);ax[0].axvline(0,color=GRAY,lw=.6)
    paired(ax[1],["w","2w"],[abs(o["dot_change"]),abs(o["twice_w_change"])],[o["cauchy_bound"],o["twice_w_bound"]],"Magnitude of score change",("actual |change|","Cauchy bound"),"magnitude")
    save(22,"perturbation",fig,["regularizer-and-perturbation"],"實際變化是內積 w·δφ，會同時受到長度與方向影響。右圖比較變化的絕對值及 Cauchy 上界；垂直於 w 的擾動在此例得到零分數變化。")

    i,o=io("svm-subgradient");p=gs["perceptron-one-update"]["outputs"];c=gs["crf-gradient"]["outputs"];fig,ax=plt.subplots(2,1,figsize=(12,7))
    paired(ax[0],[str(j) for j in range(12)],o["subgradient"],o["finite_difference"],"Structured SVM: analytic and finite-difference gradient",("analytic","five-point"),"gradient")
    heat(ax[1],[-arr(c["nll_gradient"]),arr(p["update_direction"]),-arr(o["subgradient"])],"Three update directions",["CRF (NLL)","Perceptron","SVM + L2"],[str(j) for j in range(12)],cmap="RdBu_r",vmin=-3,vmax=3)
    save(23,"svm-subgradient",fig,["svm-subgradient"],"SVM 使用 loss-augmented 對手的特徵差，並加入 λw。上圖在這個可微位置核對數值梯度；下圖 CRF 的方向為 −∇NLL，感知機為 gold−pred 特徵差，SVM 為含 λ=0.3 的完整目標之負梯度。")

    i,o=io("subgradient-at-a-corner");fig,ax=plt.subplots(figsize=(9,5));xs=np.linspace(-2,2,401);f=np.maximum.reduce([np.zeros_like(xs),1-xs,1+xs])
    ax.plot(xs,f,color=BLUE,lw=3,label="max(0, 1−w, 1+w)")
    for g,col in zip([-1,0,1],[ORANGE,GRAY,TEAL]):ax.plot(xs,1+g*xs,"--",color=col,lw=1.5,label=f"supporting slope {g:+d}")
    ax.scatter([0,-.2],[1,1.2],color=[BLUE,RED],s=70,zorder=4);ax.annotate("w = −0.2, f = 1.2",xy=(-.2,1.2),xytext=(-1.7,2.8),arrowprops=dict(arrowstyle="->",color=RED),color=RED)
    ax.set(xlabel="w",ylabel="loss",title="At the corner: choose g=1, take step −0.2",ylim=(-1.1,3.4));ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2)
    save(24,"subgradient-corner",fig,["subgradient-at-a-corner"],"折點 w=0 的合法次梯度是整段 [−1,1]。若選 g=1、固定走 η=0.2，下一點為 −0.2，loss 從 1 變成 1.2；虛線逐一畫出支持不等式。")

    i,o=io("full-structured-qp");fig,ax=plt.subplots(2,1,figsize=(12,7))
    bars(ax[0],[str(j) for j in range(12)],o["w"],"Full-QP weights","weight")
    labels=[f"{r['example']+1}:{path_label(r['path'])}" for r in i["constraints"]]
    bars(ax[1],labels,o["residuals"],"All 16 constraint residuals: A[w,ξ] − b","feasibility residual");ax[1].tick_params(axis="x",labelrotation=55)
    save(25,"full-qp",fig,["full-structured-qp"],"把兩筆資料各八條路徑的限制一次列齊，解出 12 個權重與兩個 slack。下圖為每個限制左邊減右邊；零附近的限制位於邊界；圖中 ≈0 表示絕對值小於 10⁻¹²，完整浮點數保存在數值表。")

    i,o=io("cutting-plane-trace");tr=o["trace"];step=[r["step"] for r in tr];fig,ax=plt.subplots(1,3,figsize=(14,4))
    ax[0].plot(step,[r["solution"]["objective"] for r in tr],"o-",color=BLUE);ax[0].set(title="Restricted QP objective",xlabel="cutting-plane step",ylabel="objective")
    ax[1].plot(step,[r["solution"]["xi"][0] for r in tr],"o-",color=BLUE,label="example 1");ax[1].plot(step,[r["solution"]["xi"][1] for r in tr],"s-",color=ORANGE,label="example 2");ax[1].set(title="Shared slack within each example",xlabel="step",ylabel="ξ");ax[1].legend(frameon=False)
    ax[2].bar([r["step"] for r in tr[1:]],[r["violation_before"] for r in tr[1:]],color=TEAL);ax[2].set(title="New constraint before it is added",xlabel="step",ylabel="violation")
    for a0 in ax:a0.grid(alpha=.18);a0.set_axisbelow(True)
    save(26,"cutting-plane",fig,["cutting-plane-trace"],"每加入一個違反限制，就重解目前的 QP。限制逐步增加，restricted objective 隨之上升；右圖記錄每一刀加入前的違反量。最後再搜尋所有候選確認停止條件。")

    i,o=io("one-slack-equivalence");fig,ax=plt.subplots(1,2,figsize=(12,4))
    paired(ax[0],[str(j) for j in range(12)],o["n_slack_solution"]["w"],o["solution"]["w"],"Equivalent weight solutions",("n-slack","1-slack"),"weight")
    ns=o["n_slack_solution"]["xi"];bars(ax[1],["ξ1","ξ2","mean ξi","shared ξ"],[ns[0],ns[1],o["average_n_slack"],o["one_slack"]],"The shared slack is the mean","slack")
    save(27,"one-slack",fig,["one-slack-equivalence"],"完整列出兩筆資料八乘八種聯合候選，以平均特徵差和平均 loss 建立 64 個限制。兩個最佳權重相同，共用 ξ 等於逐筆 slack 的平均。")

    i,o=io("margin-versus-slack-rescaling");fig,ax=plt.subplots(1,2,figsize=(10,4))
    paired(ax[0],["gold","wrong 1","wrong 2"],o["scores"],i["losses"],"Scores and task losses",("score","loss"),"value")
    paired(ax[1],["gold","wrong 1","wrong 2"],o["margin_values"],o["slack_values"],"Different separation oracles",("margin rescale","slack rescale"),"hinge candidate value")
    save(28,"rescaling",fig,["margin-versus-slack-rescaling"],"Margin rescaling 把 loss 加到分差；slack rescaling 用 loss 乘上 1 加分差。右圖完整列出三個候選值，最高的一項可以落在不同答案。")

    i,o=io("loss-augmented-viterbi");fig,ax=plt.subplots(2,1,figsize=(9,7))
    both=np.r_[arr(o["ordinary"]["delta"]).ravel(),arr(o["loss_augmented"]["delta"]).ravel()];lo=float(both.min());hi=float(both.max())
    trellis(ax[0],o["ordinary"],"Ordinary Viterbi: prefix scores",lo,hi);trellis(ax[1],o["loss_augmented"],"Loss-augmented Viterbi: prefix scores",lo,hi)
    save(29,"loss-augmented-viterbi",fig,["loss-augmented-viterbi"],"把每格選錯標籤的 Hamming cost 加入 unary，再跑相同的動態規劃。兩圖共用分數色階，下圖的完整分數已包含 loss；程式另外保存未加 loss 的原分數。")

    i,o=io("sequence-loss-oracle");fig,ax=plt.subplots(2,1,figsize=(11,7));labs=[path_label(p) for p in i["paths"]]
    paired(ax[0],labs,o["sequence_losses"],o["hamming_losses"],"Task losses",("sequence 0/1","Hamming count"),"loss")
    ham=arr(i["scores"])+arr(o["hamming_losses"]);paired(ax[1],labs,o["sequence_augmented_scores"],ham,"Loss-augmented candidate scores",("sequence 0/1","Hamming count"),"score + loss")
    save(30,"sequence-loss",fig,["sequence-loss-oracle"],"整句 0/1 loss 對所有錯句都加 1，Hamming 則按錯位數加分。保持模型分數不變，只換任務 loss，就可能換掉訓練時的主要對手。")

    i,o=io("unaugmented-zero-weight");fig,ax=plt.subplots(figsize=(9,4))
    bars(ax,["ordinary\nscore gap","ordinary\nprediction loss","loss-augmented\nhinge"],[o["unaugmented_score_gap"],o["prediction_hamming"],o["loss_augmented_hinge"]],"Start with every weight equal to zero","value")
    save(31,"zero-weight-oracle",fig,["unaugmented-zero-weight"],"w=0 時所有模型分數同為零，普通分差也為零。把任務 loss 加進搜尋後，最高違反量仍然可見，訓練便有下一步。")

    i,o=io("lp-overgenerating-bound");fig,ax=plt.subplots(1,2,figsize=(10,4));pos=np.array([[0,.9],[-.8,-.5],[.8,-.5]])
    labels=[0,1,0]
    for a0,b0 in i["edges"]:ax[0].plot(pos[[a0,b0],0],pos[[a0,b0],1],color=ORANGE if labels[a0]!=labels[b0] else GRAY,lw=4)
    for j,(x,y) in enumerate(pos):ax[0].scatter(x,y,s=650,c=BLUE,zorder=3);ax[0].text(x,y,str(labels[j]),color="white",ha="center",va="center",fontsize=20)
    ax[0].set(title="A best integer labeling: 2 disagreeing edges",xlim=(-1.3,1.3),ylim=(-.9,1.3));ax[0].axis("off")
    bars(ax[1],["integer\nmaximum","local-polytope\nrelaxation"],[o["integer_max"],o["relaxed_score"]],"Triangle relaxation","score")
    ax[1].text(.5,-.29,"node marginals: [0.5, 0.5]\neach edge: disagreement probability 1",transform=ax[1].transAxes,ha="center",va="top",fontsize=10)
    save(32,"lp-relaxation",fig,["lp-overgenerating-bound"],"三個二元標籤形成三角形，完整整數指派最多讓兩條邊不同。局部一致的 fractional 邊表可以每條都給不同標籤機率 1，因此放寬後上界為 3。")

    i,o=io("integer-global-constraints");fig,ax=plt.subplots(1,2,figsize=(11,4))
    paths=np.array([o["unconstrained"]["path"],o["milp_path"]]);heat(ax[0],paths,"Unconstrained and constrained paths",["ordinary","MILP"],[f"t={j}" for j in range(4)],vmin=0,vmax=1,fmt=".0f")
    bars(ax[1],[path_label(p) for p in o["valid_paths"]],o["valid_scores"],"All feasible paths","score")
    save(33,"global-constraints",fig,["integer-global-constraints"],"全域條件指定標籤 1 恰好出現一次，而且第一格等於最後一格。右圖列出所有符合條件的完整序列，MILP 的解與逐條比較的最優解一致。")

    i,o=io("semi-markov-segments");fig,ax=plt.subplots(2,1,figsize=(10,6),gridspec_kw={"height_ratios":[1.5,1]})
    heat(ax[0],i["frame_scores"],"Frame-level scores",[f"t={j}" for j in range(4)],["label 0","label 1"],vmin=0,vmax=1)
    for b0,e0,l0 in o["dynamic_program"]["segments"]:
        ax[1].barh(0,e0-b0,left=b0,height=.55,color=[BLUE,ORANGE][l0],edgecolor="white",linewidth=2)
        ax[1].text((b0+e0)/2,0,f"label {l0}\n[{b0}, {e0})",ha="center",va="center",color="white")
    ax[1].set(xlim=(0,4),ylim=(-.6,.6),xticks=range(5),yticks=[],title=f"Best segmentation; score = {o['dynamic_program']['score']:.4f}",xlabel="segment boundary")
    save(34,"semi-markov",fig,["semi-markov-segments"],"Semi-Markov 同時決定區段長度與標籤。每段分數包含格點分數總和及偏好長度 2 的懲罰，再加相鄰區段的轉移分數。")

    i,o=io("mixed-order-alpha");fig,ax=plt.subplots(2,3,figsize=(13,8))
    prows=[f"({a0},{b0})" for a0 in range(2) for b0 in range(2)];erows=[f"y={y}, prev x={x}" for y in range(2) for x in range(3)]
    pa=np.broadcast_to(arr(i["P1"])[None,:,:],(2,2,2)).reshape(4,2)
    ea=np.broadcast_to(arr(i["E1"])[:,None,:],(2,3,3)).reshape(6,3)
    for a0,v,t in zip(ax[0],[pa,arr(i["P2"]).reshape(4,2),arr(o["mixed_transition"]).reshape(4,2)],["First-order P1","Second-order P2","Mixed transition"]):heat(a0,v,t,prows,["next 0","next 1"],vmin=0,vmax=1,fmt=".4g")
    for a0,v,t in zip(ax[1],[ea,arr(i["E2"]).reshape(6,3),arr(o["mixed_emission"]).reshape(6,3)],["First-order E1","Input-dependent E2","Mixed emission"]):heat(a0,v,t,erows,["x=0","x=1","x=2"],vmin=0,vmax=1,fmt=".4g")
    fig.suptitle(f"lecture α = {i['alpha_lecture']:g};  Lafferty 2001 α = {o['alpha_lafferty2001']:g}",y=1.02)
    save(35,"mixed-order",fig,["mixed-order-alpha"],"原課 α 是一階成分的權重，Lafferty 原文 α 是二階成分的權重；兩者相加為 1。六張表共用 0 到 1 色階，右欄逐格計算 0.25×左欄＋0.75×中欄。")

    i,o=io("historical-tables");h=i["source_tables"];p=h["lafferty2001_ptb"];fig,ax=plt.subplots(1,2,figsize=(12,4))
    bars(ax[0],p["models"],p["error_percent"],"PTB: all-token error","error (%)")
    bars(ax[1],p["models"],p["oov_error_percent"],"PTB: out-of-vocabulary error","error (%)")
    for a0 in ax:a0.set_ylim(0,62)
    save(36,"historical-ptb",fig,["historical-tables"],"Lafferty 2001 的 PTB 原表：左圖計全部詞，右圖只計未知詞；兩圖共用百分比刻度。模型名稱的 + 表示加入重疊的詞特徵。")

    p=h["nguyen2007_pos"];fig,ax=plt.subplots(figsize=(11,6))
    colors=plt.get_cmap("tab10").colors
    for j,(name,ys) in enumerate(zip(p["models"],p["error_percent"])):ax.plot(p["train_sentences"],ys,marker=["o","s","^","D","v","P","X","*"][j],color=colors[j],lw=1.6,label=name)
    ax.set(xscale="log",xlabel="training sentences",ylabel="mean sentence token error (%)",title="Nguyen 2007: retain each original comparison condition",ylim=(0,26))
    ax.set_xticks(p["train_sentences"],[str(x) for x in p["train_sentences"]]);ax.xaxis.set_minor_formatter(NullFormatter());ax.grid(alpha=.18);ax.legend(frameon=False,ncol=2)
    save(37,"historical-pos",fig,["historical-tables"],"Nguyen 2007 對每句先算錯位比例，再讓每句等權平均。八個方法的五種訓練規模都保留；原實驗的特徵、驗證集與迭代設定另列於正文。")

    p=h["tsochantaridis2005_ner"];fig,ax=plt.subplots(figsize=(9,4))
    bars(ax,p["models"],p["reported_error_percent"],"Spanish NER: reported Error column","reported error (%)")
    save(38,"historical-ner",fig,["historical-tables"],"Tsochantaridis 2005 的四個原表數值完整保留，y 軸沿用原文 Error 欄。Perceptron 與 SVM 使用二次核，條件與前兩張詞性標註表各自列出。")

    i,o=io("metrics-and-objective-conventions");fig,ax=plt.subplots(1,2,figsize=(11,4))
    paired(ax[0],["sentence 1","sentence 2"],i["sentence_errors"],i["sentence_lengths"],"The same two predictions",("wrong tokens","all tokens"),"count")
    bars(ax[1],["mean sentence\ntoken error","pooled\ntoken error","whole-sentence\nerror"],[o["mean_sentence_token_error"],o["pooled_token_error"],o["whole_sentence_error"]],"Choose the denominator explicitly","fraction")
    save(39,"metrics",fig,["metrics-and-objective-conventions"],"兩句各錯 1／2 與 2／8：句均錯位率是 0.375，全部詞合併是 0.3，整句錯誤率是 1。分母不同，三個數字各回答一個明確的評分方式。")
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest

if __name__=="__main__":
    lab=Path(__file__).resolve().parent
    data=json.loads((lab/"results.json").read_text(encoding="utf-8"))
    manifest=build_figures(data["groups"],lab/"figures")
    print(json.dumps({"figures":len(manifest),"manifest":str(lab/"figures/manifest.json")}))
