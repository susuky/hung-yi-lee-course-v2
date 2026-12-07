"""Figures rebuilt from the current fixed results and current training directory."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
COL=["#2476a8","#db7545","#3a9c81","#8b65ad","#bf476f","#a88b31","#5e6770"]
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def numbers(a):return np.asarray(a,dtype=float)
def heat(ax,a,title,vmin=None,vmax=None,cmap="viridis",labels=None,fmt=".3g"):
    a=numbers(a);im=ax.imshow(a,aspect="auto",cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_title(title,pad=10)
    if labels:
        ax.set_xticks(range(a.shape[1]),labels[1]);ax.set_yticks(range(a.shape[0]),labels[0])
    if a.size<=300:
        lo=im.norm.vmin;hi=im.norm.vmax
        for (i,j),x in np.ndenumerate(a):
            if np.isfinite(x):
                fraction=.5 if hi==lo else (x-lo)/(hi-lo)
                ax.text(j,i,format(x,fmt),ha="center",va="center",fontsize=8 if a.size>80 else 10,color="white" if fraction<.52 else "#17212b")
    return im
def build(results,training_dir,output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);manifest=[]
    groups={int(g["id"]):g for g in results["groups"]}
    def g(n):return groups[n]["outputs"]
    def d(n):return groups[n]["inputs"]
    def save(fig,n,title,caption,section):
        name=f"hw3-{n:02d}.png"
        if not fig.get_constrained_layout():fig.tight_layout(pad=1.5)
        fig.savefig(out/name,dpi=130,bbox_inches="tight",facecolor="white");plt.close(fig)
        with Image.open(out/name) as im:w,h=im.size
        manifest.append(dict(number=n,filename=name,title=title,caption=caption,section=section,width=w,height=h))
    # 01
    a=g(1);names=["".join(d(1)["labels"][k] for k in y) for y in a["paths"]]
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    for axis,key,title in zip(ax,["joint_probability","probability"],["Joint probability P(y,o)","Conditional probability P(y|o)"]):
        vals=numbers(a[key]);axis.bar(names,vals,color=[COL[1] if i==a["best_index"] else COL[0] for i in range(len(names))]);axis.set_title(title);axis.tick_params(axis="x",rotation=35);axis.set_ylim(0,float(max(vals))*1.23)
        for i,v in enumerate(vals):axis.text(i,v,format(v,".5g"),ha="center",va="bottom",fontsize=8)
    save(fig,1,"八條路徑的聯合與條件機率","左欄是 P(y,o)，右欄除以同一個 P(o)。橘色為當次最佳完整路徑；兩張圖各自標出機率種類。","eight-weather-paths")
    # 02
    a=g(2);v=numbers(a["probability_delta"]);fig,ax=plt.subplots(figsize=(9,4.6))
    for t in range(1,len(v)):
        for k in range(v.shape[1]):
            prev=a["backpointer"][t][k];ax.plot([t-1,t],[prev,k],color="#c2c8ce",zorder=1)
    path=a["path"];ax.plot(range(len(path)),path,color=COL[1],linewidth=3,zorder=2,label="Chosen complete path")
    for t in range(v.shape[0]):
        for k in range(v.shape[1]):
            ax.scatter(t,k,s=3200,color="white",edgecolor=COL[0],zorder=3);ax.text(t,k,format(v[t,k],".6g"),ha="center",va="center",zorder=4)
    ax.set_xticks(range(len(v)),[f"t={t+1}" for t in range(len(v))]);ax.set_yticks(range(v.shape[1]),d(2)["labels"]);ax.set_xlim(-.4,len(v)-.6);ax.set_ylim(-.5,v.shape[1]-.5);ax.set_title("Viterbi: retained values and backtrace");ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12))
    save(fig,2,"Viterbi 保留值與回溯","圓內是各時間、各終點的最佳聯合機率。灰線是各終點保存的前驅，橘線是最後回溯的完整路徑。","viterbi-backtrace-and-animation")
    # 03
    a=g(3);aa=numbers(a["log_alpha"]);bb=numbers(a["log_beta"]);lo=min(aa.min(),bb.min());hi=max(aa.max(),bb.max())
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    im=heat(ax[0],aa,"log alpha",lo,hi,labels=([f"t={i+1}" for i in range(len(aa))],d(3)["labels"]))
    heat(ax[1],bb,"log beta (excludes current emission)",lo,hi,labels=([f"t={i+1}" for i in range(len(bb))],d(3)["labels"]))
    fig.colorbar(im,ax=list(ax),label="Shared log-value scale")
    save(fig,3,"前向與後向的完整數值","兩面板共用同一色階。β 不包含當前 emission，最後時間為 log β=0；α 最後一列的 log-sum-exp 是 log P(o)。","forward-backward-sum")
    # 04
    a=g(3);fig,ax=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    im=heat(ax[0],a["node_marginals"],"Node marginals",0,1,labels=([f"t={i+1}" for i in range(len(a["node_marginals"]))],d(3)["labels"]))
    for j in range(2):heat(ax[j+1],a["edge_marginals"][j],f"Edge t={j+1} to {j+2}",0,1,labels=(d(3)["labels"],d(3)["labels"]))
    fig.colorbar(im,ax=list(ax),label="Probability (0 to 1)")
    save(fig,4,"狀態與相鄰兩點的邊際","三面板的機率共用 0–1 色階。節點每列加總為 1；每張 edge 表全表加總為 1。","hmm-node-and-edge-marginals")
    # 05
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    labs=([f"t={i+1}" for i in range(len(g(5)["raw_posterior"]))],[f"phone {j}" for j in range(len(g(5)["raw_posterior"][0]))])
    im=heat(ax[0],g(5)["raw_posterior"],"Posterior q",0,1,labels=labs);fig.colorbar(im,ax=ax[0],label="Probability")
    a=numbers(g(5)["likelihood_proportional"]);im=heat(ax[1],a,"Likelihood proportional to q / prior",0,a.max(),labels=labs);fig.colorbar(im,ax=ax[1],label="Likelihood ratio")
    save(fig,5,"除以 prior 後的聲學量","左側是 softmax 後驗機率，右側是 q／prior 的 likelihood 比例，兩側標示不同量。當次原分數與校正分數的最佳路徑在表格中完整列出。","prior-correction-example")
    # 06
    a=g(6);fig,ax=plt.subplots(2,1,figsize=(11,6),layout="constrained")
    im=heat(ax[0],d(6)["unary"],"Unary scores",labels=([f"t={i+1}" for i in range(len(d(6)["unary"]))],["phone 0","phone 1"]));fig.colorbar(im,ax=ax[0],label="Score")
    for y,label,c,offset in [(a["unconstrained_path"],"Unconstrained",COL[0],-.04),(a["constrained_path"],f"Minimum duration {d(6)['minimum']}",COL[1],.04)]:
        ax[1].plot(np.arange(len(y))+1,numbers(y)+offset,"o-",color=c,label=label)
    ax[1].set_yticks([0,1]);ax[1].set_xlabel("Frame");ax[1].set_ylabel("Phone");ax[1].set_ylim(-.35,1.35);ax[1].legend(loc="upper center",bbox_to_anchor=(.5,1.22),ncol=2);ax[1].grid(alpha=.2)
    save(fig,6,"最短音素長度改變解碼結果","上圖是明列的單點分數，下圖比較未限制與最短長度限制的路徑；為看清重疊曲線，標記上下微移，音素仍取 0 或 1。","duration-seven-frame-counterexample")
    # 07
    cases=g(8)["cases"][:3];fig,ax=plt.subplots(len(cases),1,figsize=(14,6.8))
    for i,(axis,c) in enumerate(zip(ax,cases)):
        axis.axis("off");axis.set_title(f"Case {i+1}",loc="left")
        rows=[["48 phones"," ".join(c["input48"])],["39 phones"," ".join(c["mapped39"])],["Collapse"," ".join(c["collapsed39"])],["Trim / encode"," ".join(c["trimmed39"])+"  ->  "+c["submission"]]]
        tb=axis.table(cellText=rows,colWidths=[.15,.85],loc="center",cellLoc="left");tb.auto_set_font_size(False);tb.set_fontsize(10);tb.scale(1,1.45)
    save(fig,7,"音素後處理的順序","每列先映射 39 類，再壓重複、去兩端 sil、編碼字元。第三例的內部 sil 保留為 L。","map-collapse-trim")
    # 08
    pairs=g(10)["pairs"];fig,ax=plt.subplots(1,len(pairs),figsize=(14,5),layout="constrained")
    vmax=max(max(max(row) for row in p["matrix"]) for p in pairs)
    for axis,pair in zip(np.atleast_1d(ax),pairs):
        im=heat(axis,pair["matrix"],"".join(pair["reference"])+" -> "+"".join(pair["prediction"]),0,vmax,labels=(["empty"]+pair["reference"],["empty"]+pair["prediction"]),fmt=".0f")
        trail=[pair["alignment"][0]["to_cell"]]+[x["from_cell"] for x in pair["alignment"]]
        for i,j in trail:axis.add_patch(plt.Rectangle((j-.48,i-.48),.96,.96,fill=False,edgecolor="#f37a3a",linewidth=2))
    fig.colorbar(im,ax=list(np.atleast_1d(ax)),label="Edit distance")
    save(fig,8,"Levenshtein 完整 DP 與回溯","每格是兩個前綴的距離，橘框是保存的回溯。三個案例共用距離色階，大小寫依原字串比較。","edit-distance-backtrace")
    # 09
    fig,ax=plt.subplots(1,3,figsize=(12,4.3))
    for axis,key,title in zip(ax,["mean_distance","corpus_phone_error_rate","mean_per_utterance_phone_error_rate"],["Mean distance","Corpus PER","Mean per-utterance PER"]):
        vals=[g(11)[s][key] for s in ["system_a","system_b"]];axis.bar(["A","B"],vals,color=COL[:2]);axis.set_title(title);axis.set_ylim(0,max(vals)*1.2)
        for i,v in enumerate(vals):axis.text(i,v,format(v,".6g"),ha="center",va="bottom")
    save(fig,9,"同一組錯誤，三種分母","三個面板分別標示平均距離、整體 PER 與逐句平均 PER，各自顯示完整計算值。系統排序的差異來自分母。","metric-denominators-example")
    # 10
    a=numbers(g(12)["feature"]);b=numbers(g(13)["best_feature"]);fig,ax=plt.subplots(figsize=(12,4.5));x=np.arange(len(a))
    ax.bar(x-.2,a,.4,label="Gold feature",color=COL[0]);ax.bar(x+.2,b,.4,label="Ordinary decode feature",color=COL[1]);ax.set_xticks(x,np.arange(1,len(a)+1));ax.set_xlabel("1-based feature coordinate");ax.set_ylabel("Feature value");ax.legend(loc="upper left",bbox_to_anchor=(1,1));ax.axvline(5.5,color="#7b838c",linestyle="--")
    save(fig,10,"同一輸入、不同路徑的 joint feature","前六維是三個音素的二維特徵總和，後九維是 previous/current 轉移次數。兩條路徑的特徵在共同座標與 y 軸比較。","original-fifteen-feature-coordinates")
    # 11
    a=g(14);b=g(15);fig,ax=plt.subplots(1,2,figsize=(13,4.5))
    ax[0].plot(a["scores"],label="score",color=COL[0]);ax[0].plot(a["margin_objective"],label="score + loss",color=COL[1]);ax[0].set_title("Base weights: ordinary and margin");ax[0].set_xlabel("Lexicographic path index");ax[0].set_ylabel("Score");ax[0].legend(loc="upper left",bbox_to_anchor=(0,1.02))
    ax[1].plot(b["margin_objective"],label="margin objective",color=COL[0]);ax[1].plot(b["slack_rescaled_objective"],label="slack objective",color=COL[1]);ax[1].set_title(f"Scaled weights: factor {d(15)['weight_scale']:g}");ax[1].set_xlabel("Lexicographic path index");ax[1].legend(loc="upper left",bbox_to_anchor=(0,1.02))
    save(fig,11,"81 個候選的普通、margin 與 slack 目標","左圖使用當次原權重，右圖使用明列倍數縮放的權重。margin 與 slack 的公式不同，縱軸直接顯示各目標數值。","slack-rescaling-different-oracle")
    # 12
    a=g(14);fig,ax=plt.subplots(1,2,figsize=(13,4.5));x=np.arange(len(a["new_w"]))
    ax[0].bar(x-.2,a["subgradient"],.4,label="Hinge gradient",color=COL[0]);ax[0].bar(x+.2,a["l2_gradient"],.4,label="L2 gradient",color=COL[1]);ax[0].axhline(0,color="black",lw=.7);ax[0].set_title("Two gradient contributions")
    ax[1].plot(x,d(14)["w"],"o-",label="Before",color=COL[0]);ax[1].plot(x,a["new_w"],"o-",label="After",color=COL[1]);ax[1].set_title("Simultaneous parameter update")
    for axis in ax:axis.set_xlabel("0-based parameter coordinate");axis.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2)
    save(fig,12,"hinge 與 L2 的逐座標更新","左圖分開列兩種梯度貢獻，右圖在共同座標上比較更新前後的全部參數。梯度與權重各自有清楚的面板名稱。","hinge-full-gradient-update")
    # 13
    a=g(17)["trace"];fig,ax=plt.subplots(1,2,figsize=(12,4.4));it=[q["iteration"] for q in a]
    ax[0].plot(it,[q["qp"]["primal"] for q in a],"o-",color=COL[0],label="Restricted QP");ax[0].axhline(g(16)["solution"]["primal"],color=COL[1],linestyle="--",label="All constraints");ax[0].set_title("Primal objective");ax[0].set_ylim(bottom=0);ax[0].legend()
    ax[1].bar(it,[len(q["qp"]["selected"]) for q in a],color=COL[2]);ax[1].set_title("Retained working-set constraints");ax[1].set_ylim(bottom=0)
    for axis in ax:axis.set_xticks(it);axis.set_xlabel("QP solve index")
    save(fig,13,"cutting-plane 逐輪保留限制","左圖是當輪 working set 的 QP 目標，虛線為全部限制的最優值；右圖是每次求解使用的限制數。最後再做完整 oracle 檢查。","cutting-plane-keeps-constraints")
    # 14
    fig,ax=plt.subplots(1,2,figsize=(12,5.7),layout="constrained");a=numbers(g(20)["hessian"]);b=max(abs(a.min()),abs(a.max()))
    im=heat(ax[0],g(19)["forward_backward"]["node_marginals"],"CRF node marginals",0,1,labels=([f"t={i+1}" for i in range(4)],d(19)["labels"]));fig.colorbar(im,ax=ax[0],label="Probability")
    im=ax[1].imshow(a,vmin=-b,vmax=b,cmap="RdBu_r",aspect="equal");ax[1].set_title("Feature covariance = Hessian");ax[1].set_xlabel("Parameter");ax[1].set_ylabel("Parameter");fig.colorbar(im,ax=ax[1],label="Covariance")
    save(fig,14,"CRF 的邊際與曲率","左圖使用 0–1 機率色階；右圖為完整 Hessian，使用以 0 對稱的正負色階。逐格數字與全部特徵值保留在表格與 CSV。","crf-hessian-covariance")
    # 15
    a=g(21);fig,ax=plt.subplots(1,2,figsize=(13,4.5));x=np.arange(len(a["gradient"]))
    for j,c in enumerate(COL[:2]):ax[0].plot(x,a["examples"][j]["gradient"],"o-",color=c,label=f"Sequence {j+1}")
    ax[0].plot(x,a["data_gradient"],"k--",label="Mean of two");ax[0].set_title("Per-sequence gradients and mean")
    ax[1].plot(x,a["data_gradient"],"o-",color=COL[0],label="Data mean");ax[1].plot(x,a["gradient"],"o-",color=COL[1],label="Data mean + L2");ax[1].set_title("Add regularization once")
    for axis in ax:axis.axhline(0,color="#aaa",lw=.7);axis.set_xlabel("Parameter");axis.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=3 if axis is ax[0] else 2)
    save(fig,15,"兩句平均梯度再加一次 L2","兩個不同句長的 NLL 各佔一半。左圖列每句與平均梯度，右圖比較平均資料梯度及加 λw 後的梯度。","two-sequence-average-and-l2")
    # 16
    q=g(24)["late_score_example"];fig,ax=plt.subplots(figsize=(8.6,4.4));x=[a["hours"] for a in q];y=[a["score"] for a in q]
    ax.plot(x,y,"o-",color=COL[0]);ax.set_ylim(0,max(y)*1.15);ax.set_xlabel("Hours late");ax.set_ylabel("Teaching example score");ax.set_title("24-hour half-life")
    for xx,yy in zip(x,y):ax.annotate(format(yy,".6g"),(xx,yy),xytext=(0,8),textcoords="offset points",ha="center")
    save(fig,16,"原 half-life 規則的明列分數例","曲線使用當次設定的示例原分數與遲交小時。24 小時半衰的規則來自原投影片，起始分數是教學輸入。","grading-and-half-life")
    # Training plots use only the supplied run.
    td=Path(training_dir);tr=read(td/"results.json");crfs=[m for m in tr["models"] if m["kind"]=="crf"]
    fig,ax=plt.subplots(1,2,figsize=(12,4.5),sharey=True);maxy=0
    for i,m in enumerate(crfs):
        h=read(td/m["name"]/"history.json");steps=[a["step"] for a in h]
        for j,split in enumerate(["train","validation"]):
            vals=[a[split]["mean_sequence_nll"] for a in h];maxy=max(maxy,max(vals));ax[j].plot(steps,vals,color=COL[i%len(COL)],label=f"L2={m['l2']:g}")
    for axis,split in zip(ax,["Train","Validation"]):axis.set_title(split+" mean sequence NLL");axis.set_xlabel("Update");axis.set_ylim(0,maxy*1.08);axis.legend()
    save(fig,17,"三組 CRF 的全部 checkpoint","train 與 validation 共用 NLL y 軸，各曲線從當次訓練目錄讀取。顯示資料 NLL，沒有把 L2 penalty 加到圖中。","all-crf-checkpoints")
    fig,ax=plt.subplots(1,2,figsize=(13,4.8),sharey=True);names=[];vv=[];tt=[]
    for m in tr["models"]:
        stage={"hmm":"estimated","ssvm":"optimal","crf":"best"}[m["kind"]];names.append(m["name"]);vv.append(m["stages"][stage]["validation"]["mean_distance"]);tt.append(m["stages"][stage]["test"]["mean_distance"])
    ymax=max(max(vv),max(tt),.1)*1.25
    for axis,vals,title in zip(ax,[vv,tt],["Validation","Test"]):
        axis.bar(range(len(names)),vals,color=[COL[i%len(COL)] for i in range(len(names))]);axis.set_xticks(range(len(names)),names,rotation=45,ha="right");axis.set_ylim(0,ymax);axis.set_title(title+" mean edit distance")
        for i,v in enumerate(vals):axis.text(i,v+.015*ymax,format(v,".6g"),ha="center",fontsize=9)
    save(fig,18,"七個模型的 validation 與 test 距離","兩圖共用從 0 起算的 y 軸。CRF 採 validation 選中的 checkpoint，test 成績沒有參與選模。","selected-model-test-results")
    fig,ax=plt.subplots(1,2,figsize=(12,4.3));first=read(td/crfs[0]["name"]/"first-update.json");x=np.arange(len(first["gradient"]))
    ax[0].bar(x,first["gradient"],color=COL[0]);ax[0].set_title("First complete gradient");ax[1].bar(x,first["after"],color=COL[1]);ax[1].set_title("Parameters after first update")
    for axis in ax:axis.set_xlabel("0-based coordinate");axis.set_xticks([0,3,6,9,12,15,17]);axis.axhline(0,color="#aaa",lw=.7)
    save(fig,19,"實訓第一步的全部 18 個座標","梯度與更新後權重讀取當次第一個 CRF run。前九維是 unary，後九維是 transition；學習率與 λ 以當次 config 為準。","trained-crf-first-update")
    selected=tr["selected_models"];evals=[read(td/m["name"]/"evaluations"/(m["stage"]+"-test.json")) for m in selected]
    fig,ax=plt.subplots(1,3,figsize=(14,5.8),layout="constrained")
    for s,axis in enumerate(ax):
        e=evals[0]["utterances"][s];arr=[e["gold"]]+[v["utterances"][s]["prediction"] for v in evals];a=numbers(arr)
        im=axis.imshow(a,vmin=0,vmax=len(tr["config"]["classes"])-1,cmap=matplotlib.colors.ListedColormap(COL[:len(tr["config"]["classes"])]),aspect="auto")
        axis.set_title(e["id"]);axis.set_yticks(range(len(arr)),["gold"]+[m["kind"] for m in selected]);axis.set_xticks(range(a.shape[1]),range(1,a.shape[1]+1));axis.set_xlabel("Frame")
        for (i,j),v in np.ndenumerate(a):axis.text(j,i,tr["config"]["classes"][int(v)],ha="center",va="center",color="white" if int(v)==0 else "#14232a",fontsize=10)
    save(fig,20,"相同三句 test 的完整 frame 路徑","每張圖的第一列是 gold，後三列依序是選定的 HMM、SSVM 與 CRF。同一音素在全部面板使用相同顏色；實際字串與 edit DP 接在表格中。","same-test-utterances")
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest
