"""Figures drawn from the complete saved linear-chain training records."""
from pathlib import Path
import json,csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Rectangle

LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]
plt.rcParams.update({"font.size":10,"axes.titlesize":12,"axes.labelsize":10,"legend.fontsize":9})
COLORS=["#1874a8","#dc6b28","#26936b","#875ca8"]

def read_json(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def load_run(base):
    base=Path(base).resolve();r=read_json(base/"results.json")
    b={"base":base,"results":r,"data":{},"models":{}}
    for split in ["train","valid","test"]:b["data"][split]=read_json(base/"data"/(split+".json"))
    for m in r["models"]:
        folder=base/m["path"]
        with np.load(folder/"updates.npz") as z:u={k:z[k].copy() for k in z.files}
        with np.load(folder/"weights.npz") as z:w={k:z[k].copy() for k in z.files}
        pred={(stage,split):read_json(folder/"predictions"/(stage+"-"+split+".json")) for stage in ["initial","best","last"] for split in ["train","valid","test"]}
        b["models"][m["id"]]={"meta":m,"updates":u,"weights":w,"checkpoints":read_json(folder/"checkpoints.json"),"history":pd.DataFrame([{k:float(v) if v else np.nan for k,v in row.items()} for row in csv.DictReader((folder/"history.csv").open(encoding="utf-8",newline=""))]),"predictions":pred}
    return b
def heat(ax,a,xlabels,ylabels,title,diverging=False,fmt=".3g",annotate=True):
    a=np.asarray(a);kw={"cmap":"viridis","vmin":0,"vmax":1}
    if diverging:
        lim=max(float(np.max(np.abs(a))),1e-15);kw={"cmap":"RdBu_r","vmin":-lim,"vmax":lim}
    im=ax.imshow(a,aspect="auto",**kw);ax.set_xticks(range(a.shape[1]),xlabels,rotation=45 if len(xlabels)>6 else 0,ha="right" if len(xlabels)>6 else "center");ax.set_yticks(range(a.shape[0]),ylabels);ax.set_title(title)
    if annotate:
        for iy,ix in np.ndindex(a.shape):
            color="white" if (abs(a[iy,ix])>.65*lim if diverging else im.norm(a[iy,ix])<.3) else "black"
            ax.text(ix,iy,format(float(a[iy,ix]),fmt),ha="center",va="center",fontsize=8 if a.shape[1]<20 else 6.5,color=color)
    return im
def intx(ax):ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(alpha=.2)
def model_label(m):
    if m["family"]=="ssvm":return "SSVM C="+format(m["C_n"],"g")
    if m["family"]=="crf":return "CRF L2="+format(m["l2"],"g")
    return "Averaged perceptron" if m.get("average") else "Perceptron"

def make_figures(run,folder):
    b=load_run(run) if not isinstance(run,dict) else run
    r=b["results"];folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True)
    models=r["models"];names=r["parameter_names"];manifest={"run":b["base"].relative_to(ROOT).as_posix(),"figures":[]}
    def save(key,title,caption,fig):
        p=folder/(key+".png");fig.savefig(p,dpi=160,bbox_inches="tight");plt.close(fig)
        manifest["figures"].append({"key":key,"title":title,"caption":caption,"path":p.relative_to(ROOT).as_posix()})
    fig=plt.figure(figsize=(14,10),layout="constrained");gs=fig.add_gridspec(4,2,height_ratios=[2,1,2,1])
    for j,e in enumerate(b["data"]["train"][:4]):
        x=np.asarray(e["X"]);t=np.arange(len(x));top=fig.add_subplot(gs[2*(j//2),j%2]);bot=fig.add_subplot(gs[2*(j//2)+1,j%2])
        for f in range(x.shape[1]):top.plot(t,x[:,f],"-o",label="x"+str(f),color=COLORS[f])
        top.set_title("Train id "+str(e["id"])+" | sampled gold P="+format(e["teacher_gold_probability"],".4f"));top.set_xticks(t);top.set_ylabel("Input");top.legend();top.grid(alpha=.2)
        labels=b["models"][models[0]["id"]]["predictions"][("initial","train")]["details"][j]["labels"]
        values=np.array([e["gold"],labels[e["teacher_map_index"]]])
        heat(bot,values,t,["Sampled gold","Teacher MAP"],"","",fmt=".0f");bot.set_xlabel("Time index (0-based)")
    fig.suptitle("A fixed teacher distribution samples the target path",fontsize=16)
    save("01-data","資料如何產生","前四筆訓練資料的兩維輸入、抽樣標記與教師最高分路徑。標記依完整路徑機率抽樣；兩列不同時可直接看到資料中的隨機性。",fig)
    fig,axs=plt.subplots(1,3,figsize=(17,5),layout="constrained")
    for ax,family in zip(axs,["perceptron","ssvm","crf"]):
        for j,m in enumerate([q for q in models if q["family"]==family]):
            cp=b["models"][m["id"]]["checkpoints"];steps=[c["step"] for c in cp];vals=[c["valid"]["token_accuracy"] for c in cp]
            ax.plot(steps,vals,"-o",ms=3,label=model_label(m),color=COLORS[j])
            z=next(c for c in cp if c["step"]==m["best_step"]);ax.scatter([z["step"]],[z["valid"]["token_accuracy"]],s=100,facecolors="none",edgecolors="black",zorder=4)
        ax.set(xlabel="Sequence presentations" if family=="perceptron" else "Full-batch updates",ylabel="Validation token accuracy",ylim=(0,1),title=family.upper());intx(ax);ax.legend()
    fig.suptitle("Black rings mark the selected checkpoints",fontsize=16)
    save("02-validation","沿著訓練過程挑參數","分別畫出兩種 Perceptron、三個 SSVM C 與三個 CRF L2 的驗證正確率。黑圈標出依 token error、整句 error、較早步數選出的 checkpoint；橫軸明確區分單筆呈現與整批更新。",fig)
    fig,axs=plt.subplots(1,2,figsize=(15,5),layout="constrained")
    for ax,family in zip(axs,["ssvm","crf"]):
        for j,m in enumerate([q for q in models if q["family"]==family]):
            h=b["models"][m["id"]]["history"];init=b["models"][m["id"]]["checkpoints"][0]["objective"]
            ax.plot(np.r_[0,h["step"]],np.r_[init,h["objective_after"]],label=model_label(m),color=COLORS[j])
        ax.set(xlabel="Full-batch updates",ylabel="Training objective",title="0.5 ||theta||^2 + C sum hinge" if family=="ssvm" else "Mean NLL + 0.5 L2 ||theta||^2");intx(ax);ax.legend()
    fig.suptitle("AdaGrad follows two different training objectives",fontsize=16)
    save("03-objectives","訓練時究竟在壓低什麼","每條曲線使用該次實驗的實際目標值，含所有十二個參數的正則化。SSVM 使用 hinge 總和，CRF 使用平均 NLL；C 和 L2 的數字要連同這個定義一起讀。",fig)
    fig,axs=plt.subplots(1,2,figsize=(15,7),layout="constrained");y=np.arange(len(models));labels=[model_label(m) for m in models]
    for ax,key,title in zip(axs,["token_accuracy","sentence_accuracy"],["Token accuracy","Whole-sequence accuracy"]):
        for j,split in enumerate(["valid","test"]):ax.barh(y+(j-.5)*.32,[m["selected"]["best"][split][key] for m in models],height=.3,label=split,color=COLORS[j])
        baseline=r["majority_baseline"]["test"][key];ax.axvline(baseline,color="#555",ls="--",label="Train-majority test baseline")
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.set(xlim=(0,1),xlabel=title,title=title);ax.grid(axis="x",alpha=.2);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=1)
    fig.suptitle("Validation-selected checkpoints | selected model: "+r["selected_model"],fontsize=15)
    save("04-results","八個模型最後選到什麼","並列驗證與測試的 token、整句正確率。虛線把訓練集最多標記固定套用到測試集；模型與 checkpoint 的選擇規則完全由驗證集決定。",fig)
    fig,ax=plt.subplots(figsize=(17,7),layout="constrained");a=np.array([b["models"][m["id"]]["weights"]["best"] for m in models]);im=heat(ax,a,names,labels,"All 12 selected parameters",True);fig.colorbar(im,ax=ax,shrink=.8)
    save("05-parameters","十二個參數各自學到什麼","四個 emission、四個 transition、兩個 start 與兩個 end 參數全部列出。色階以零為中心，數字保留正負；每列使用該模型驗證集選出的參數。",fig)
    m=b["models"]["perceptron"];u=m["updates"];h=m["history"];fig,axs=plt.subplots(2,2,figsize=(16,9),layout="constrained")
    grouped=h.groupby("epoch")["mistake"].sum();axs[0,0].bar(grouped.index,grouped.values,color=COLORS[0]);axs[0,0].set(xlabel="Epoch",ylabel="Mistaken sequences",title="Online mistakes before each update");intx(axs[0,0])
    for ax,idx,title in zip([axs[0,1],axs[1,0],axs[1,1]],[range(4),range(4,8),range(8,12)],["Emission","Transition","Start / end"]):
        for j,k in enumerate(idx):ax.plot(np.r_[0,u["step"]],np.r_[0,u["theta_after"][:,k]],label=names[k],color=COLORS[j],lw=1)
        ax.set(xlabel="Sequence presentations",ylabel="Parameter value",title=title);intx(ax);ax.legend()
    fig.suptitle("Perceptron: a wrong path changes the shared parameter vector",fontsize=16)
    save("06-perceptron","Perceptron 每遇到一筆資料如何改變","每個 epoch 的錯誤次數與十二條完整參數軌跡。零參數時可能同分且預測錯誤，所以這裡直接畫出錯誤次數，讓每一次更新的原因可見。",fig)
    m=b["models"]["averaged-perceptron"];u=m["updates"];fig,axs=plt.subplots(2,2,figsize=(16,9),layout="constrained")
    for ax,idx,title in zip([axs[0,0],axs[0,1],axs[1,0]],[range(4),range(4,8),range(8,12)],["Emission","Transition","Start / end"]):
        for j,k in enumerate(idx):
            ax.plot(u["step"],u["theta_after"][:,k],color=COLORS[j],alpha=.22,lw=.8)
            ax.plot(u["step"],u["active_theta"][:,k],color=COLORS[j],label=names[k],lw=1.7)
        ax.set(xlabel="Sequence presentations",ylabel="Parameter value",title=title+" | faint: live; solid: average");intx(ax);ax.legend()
    axs[1,1].plot(u["step"],np.linalg.norm(u["theta_after"]-u["active_theta"],axis=1),color=COLORS[0]);axs[1,1].set(xlabel="Sequence presentations",ylabel="Euclidean distance",title="Distance between live and averaged parameters");intx(axs[1,1])
    fig.suptitle("Average AFTER every presentation, including those with no update",fontsize=16)
    save("07-averaging","平均參數到底平均了哪些時刻","淡線是每筆資料處理後的即時參數，實線是到該步為止的算術平均。預測正確、參數未改變的時刻也加入平均；右下角量出兩個向量的距離。",fig)
    ssvm=[m for m in models if m["family"]=="ssvm"][1];m=b["models"][ssvm["id"]];u=m["updates"];N=r["config"]["train_count"];fig=plt.figure(figsize=(17,12),layout="constrained");gs=fig.add_gridspec(2,2,height_ratios=[1,2]);ax=fig.add_subplot(gs[0,0]);ax.bar(np.arange(N),u["hinge_per_sequence"][0],color=COLORS[0]);ax.set(title="First batch: per-sequence hinge",xlabel="Training row",ylabel="Hinge");intx(ax)
    ax=fig.add_subplot(gs[0,1]);ax.bar(np.arange(12),u["gradient"][0],color=COLORS[1]);ax.set_xticks(range(12),names,rotation=55,ha="right");ax.set_title("Total objective subgradient");ax.axhline(0,color="#555",lw=.7)
    ax=fig.add_subplot(gs[1,:]);a=ssvm["C_n"]*u["hinge_gradient_per_sequence"][0];im=heat(ax,a,names,[str(e["id"]) for e in b["data"]["train"]],"Each row: C * (features(oracle) - features(gold))",True,annotate=N<=30);fig.colorbar(im,ax=ax,shrink=.8);ax.set_ylabel("Training id")
    fig.suptitle(model_label(ssvm)+" | at theta=0, regularization gradient is zero",fontsize=16)
    save("08-ssvm-update","SSVM 的第一步拆到每一筆資料","上方列每筆 hinge 與整批次梯度，下方逐列給出 C 乘上最違規路徑與正確路徑的特徵差。初始參數為零，因此第一步的正則梯度為零；後續每一步都另存完整 accumulator 與參數。",fig)
    crf=[m for m in models if m["family"]=="crf"][1];m=b["models"][crf["id"]];u=m["updates"];fig=plt.figure(figsize=(17,12),layout="constrained");gs=fig.add_gridspec(2,2,height_ratios=[1,2])
    ax=fig.add_subplot(gs[0,0]);x=np.arange(12);ax.bar(x-.18,u["expected_features"][0].mean(0),width=.35,label="Mean expected features",color=COLORS[0]);ax.bar(x+.18,u["gold_features"][0].mean(0),width=.35,label="Mean gold features",color=COLORS[1]);ax.set_xticks(x,names,rotation=55,ha="right");ax.set_title("What the model expects vs. what the data says");ax.legend();ax.axhline(0,color="#555",lw=.7)
    ax=fig.add_subplot(gs[0,1]);ax.bar(x,u["gradient"][0],color=COLORS[2]);ax.set_xticks(x,names,rotation=55,ha="right");ax.set_title("Total objective gradient");ax.axhline(0,color="#555",lw=.7)
    ax=fig.add_subplot(gs[1,:]);a=u["nll_gradient_per_sequence"][0]/N;im=heat(ax,a,names,[str(e["id"]) for e in b["data"]["train"]],"Each row: (expected features - gold features) / N",True,annotate=N<=30);fig.colorbar(im,ax=ax,shrink=.8);ax.set_ylabel("Training id")
    fig.suptitle(model_label(crf)+" | first batch at theta=0",fontsize=16)
    save("09-crf-update","CRF 讓模型期待的特徵接近資料","先比較整批平均的 expected features 與 gold features，再列出十二個總梯度，以及每筆資料除以 N 的梯度貢獻。所有路徑在零參數時等機率，期望值可由完整候選路徑表重算。",fig)
    details=m["predictions"][("best","test")]["details"]
    counts=[int(np.sum(np.argmax(e["node_marginals"],axis=1)!=np.asarray(e["prediction"]))) for e in details];probe=int(np.argmax(counts));d=details[probe];pathlabels=["".join(map(str,y)) for y in d["labels"]];M=len(pathlabels)
    manifest["probe"]={"model":crf["id"],"split":"test","index":probe,"id":d["id"],"marginal_viterbi_disagreements":counts[probe],"selection_rule":"First test example with the most local-marginal vs. Viterbi disagreements; first example if all counts are zero."}
    fig=plt.figure(figsize=(max(15,M*.42),10),layout="constrained");gs=fig.add_gridspec(2,1,height_ratios=[2,1]);ax=fig.add_subplot(gs[0,0]);a=np.array([b["models"][q["id"]]["predictions"][("best","test")]["details"][probe]["scores"] for q in models]);im=heat(ax,a,pathlabels,labels,"Raw path scores (same input; each model has its own parameter scale)",True);fig.colorbar(im,ax=ax,shrink=.8);ax.add_patch(Rectangle((d["gold_index"]-.5,-.5),1,len(models),fill=False,edgecolor="#148642",lw=2))
    ax=fig.add_subplot(gs[1,0]);p=np.asarray(d["probabilities"]);colors=["#1874a8"]*M;colors[d["gold_index"]]="#26936b";ax.bar(np.arange(M),p,color=colors);ax.scatter([d["predicted_index"]],[p[d["predicted_index"]]],marker="*",color="#dc6b28",s=150,zorder=5,label="Viterbi");ax.set_xticks(range(M),pathlabels,rotation=45 if M<=16 else 90,ha="right");ax.set(title=model_label(crf)+" | normalized path probabilities | green: gold",ylabel="Path probability",xlabel="Complete label path");ax.legend()
    fig.suptitle("Test id "+str(d["id"])+" | all "+str(M)+" possible paths",fontsize=16)
    save("10-paths","同一筆輸入的所有完整路徑","上方完整列出八個模型對每條路徑的分數；下方使用中間 L2 的 CRF，將分數轉成總和為一的路徑機率。綠色標示 gold，星號標示 Viterbi。",fig)
    fig,axs=plt.subplots(3,1,figsize=(14,10),height_ratios=[1,1,1],layout="constrained");T=len(d["gold"]);im=heat(axs[0],np.array([d["gold"],d["prediction"],np.argmax(d["node_marginals"],axis=1)]),list(range(T)),["Gold","Viterbi","Local marginal argmax"],"Three label sequences",False,fmt=".0f")
    im=heat(axs[1],np.asarray(d["node_marginals"]).T,list(range(T)),["State 0","State 1"],"Node marginals P(y_t = k | X)",False,fmt=".4g");fig.colorbar(im,ax=axs[1],shrink=.8)
    edge=np.asarray(d["edge_marginals"]).reshape(T-1,4).T;im=heat(axs[2],edge,[str(t)+" -> "+str(t+1) for t in range(T-1)],["0 -> 0","0 -> 1","1 -> 0","1 -> 1"],"Edge marginals P(y_t = i, y_(t+1) = j | X)",False,fmt=".4g");fig.colorbar(im,ax=axs[2],shrink=.8)
    fig.suptitle("Test id "+str(d["id"])+" | "+model_label(crf)+" | selected step "+str(crf["best_step"]),fontsize=16)
    save("11-marginals","整條路徑與每一格的機率","同一筆資料同時畫出 gold、Viterbi 與逐格邊際機率最大標記。節點表每個時間欄總和為一；邊表每個相鄰時間對的四種轉移機率總和為一。",fig)
    fig,axs=plt.subplots(2,2,figsize=(16,9),layout="constrained")
    for ax,key,title in zip([axs[0,0],axs[0,1],axs[1,0]],["dp","log_forward","log_backward"],["Max-product in log space: delta","Log forward: alpha","Log backward: beta (includes end scores)"]):
        im=heat(ax,np.asarray(d[key]).T,list(range(T)),["State 0","State 1"],title,True,fmt=".4g");ax.set_xlabel("Time index (0-based)");fig.colorbar(im,ax=ax,shrink=.75)
    ax=axs[1,1];delta=np.asarray(d["terminal_scores"]);alpha=np.asarray(d["log_forward"])[-1]+np.asarray(d["end"]);x=np.arange(2);ax.bar(x-.18,delta,.35,label="delta(T-1) + end",color=COLORS[0]);ax.bar(x+.18,alpha,.35,label="log alpha(T-1) + end",color=COLORS[1]);ax.axhline(d["logZ"],ls="--",color=COLORS[2],label="log Z = "+format(d["logZ"],".6f"));ax.set_xticks(x,["Final state 0","Final state 1"]);ax.set_title("Max terminal score = "+format(float(max(delta)),".6f"));ax.set_ylabel("Log score / log sum");ax.legend()
    fig.suptitle("Test id "+str(d["id"])+" | Viterbi and forward / backward tables",fontsize=16)
    save("12-messages","把 Viterbi、前向與後向表放在一起讀","三張表使用同一個 CRF 與同一筆輸入。Viterbi 保留最佳前綴分數，前向把所有前綴機率相加；後向末端先放 end 分數。右下角分別顯示最佳完整路徑分數與 log Z。",fig)
    (folder/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--run",default=str(LAB/"training"));p.add_argument("--output",default=str(LAB/"figures/training"));a=p.parse_args()
    result=make_figures(a.run,a.output);print(json.dumps({"figures":len(result["figures"]),"probe":result["probe"]},ensure_ascii=False))
