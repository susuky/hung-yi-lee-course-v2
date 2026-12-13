"""Figures for the fully listed 104-1 HW1 examples; all values come from this run."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hw1_core import jsonable
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
COLORS=["#2563eb","#ea580c","#16a34a","#9333ea","#0891b2"]
def heat(ax,a,title,*,prob=False,signed=False,vmin=None,vmax=None,xlabels=None,ylabels=None,fmt=".5g"):
    a=np.asarray(a,dtype=float)
    if a.ndim==1:a=a[None,:]
    if prob:vmin,vmax=0,1
    if signed:
        bound=max(abs(float(a.min())),abs(float(a.max())),1e-12) if vmax is None else vmax
        vmin,vmax=-bound,bound
    im=ax.imshow(a,aspect="auto",cmap="RdBu_r" if signed else "viridis",vmin=vmin,vmax=vmax)
    ax.set_title(title,pad=12);ax.set_xticks(range(a.shape[1]),xlabels if xlabels is not None else range(a.shape[1]))
    ax.set_yticks(range(a.shape[0]),ylabels if ylabels is not None else range(a.shape[0]))
    if a.size<=100:
        for i,j in np.ndindex(a.shape):
            rgba=im.cmap(im.norm(a[i,j]));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            ax.text(j,i,format(a[i,j],fmt),ha="center",va="center",color="white" if lum<.48 else "#111827",fontsize=9)
    ax.figure.colorbar(im,ax=ax,fraction=.046,pad=.04)
    return im
def flat(p):return np.concatenate([np.asarray(v).ravel() for v in p.values()])
def labels(p):
    return [k+"["+",".join(map(str,i))+"]" for k,a in p.items() for i in np.ndindex(np.asarray(a).shape)]
def build(run_dir,output_dir=None):
    run=Path(run_dir);out=Path(output_dir) if output_dir else run/"figures";out.mkdir(parents=True,exist_ok=True)
    d=json.loads((run/"fixed/data.json").read_text(encoding="utf-8"));g=json.loads((run/"fixed/results.json").read_text(encoding="utf-8"))["groups"]
    t=json.loads((run/"training/results.json").read_text(encoding="utf-8"));manifest=[]
    def save(n,title,caption,section,fig):
        filename=f"hw1-{n:02d}.png";fig.savefig(out/filename,dpi=145,bbox_inches="tight");plt.close(fig)
        from PIL import Image
        with Image.open(out/filename) as im:w,h=im.size
        manifest.append(dict(number=n,filename=filename,title=title,caption=caption,section_id=section,width=w,height=h))
    geo=d["geometry"];win=geo["window_ms"];shift=geo["shift_ms"];radius=geo["context_radius"]
    fig,ax=plt.subplots(figsize=(10,3.7),layout="constrained")
    for k in range(-radius,radius+1):
        ax.broken_barh([(k*shift,win)],(k+radius-.33,.66),facecolors=COLORS[0] if k else COLORS[1]);ax.text(k*shift+win/2,k+radius,f"{k:+d}",ha="center",va="center",color="white")
    ax.set_yticks(range(2*radius+1),[f"frame {k:+d}" for k in range(-radius,radius+1)]);ax.set_xlabel("Time relative to central-frame start (ms)");ax.set_title(f"{win:g} ms window / {shift:g} ms shift")
    save(1,"一個中心 frame 的時間範圍",f"每條是 {win:g} ms 分析窗，相鄰起點差 {shift:g} ms；本次 context radius={radius}，橘色是中心 frame。","sampling-window-shift",fig)
    co=g["06-context-boundaries"]["outputs"]
    arr=co["spliced"]
    fig,ax=plt.subplots(figsize=(10,4.1),layout="constrained");heat(ax,arr,"Context concatenation: rows keep input ID order",ylabels=d["context"]["ids"],fmt=".4g");ax.set_xlabel("Concatenated feature coordinate")
    save(2,"句子邊界的 context",f"每列為中心 frame，左右各取 {d['context']['radius']} 個鄰幀；超過同句端點時重複端點，保留所有原始數值。","context-within-utterance",fig)
    po=d["posterior"];phone_map=dict(g["03-phone-maps"]["inputs"]["map48_to39"]);agg={}
    for lab,val in zip(po["classes48"],po["probabilities"]):agg[phone_map[lab]]=agg.get(phone_map[lab],0)+val
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for ax,labs,vals,title in [(axs[0],po["classes48"],po["probabilities"],"48-phone posterior"),(axs[1],list(agg),list(agg.values()),"Summed 39-phone posterior")]:
        ax.bar(labs,vals,color=COLORS[0]);ax.set_ylim(0,1);ax.set_title(title);ax.set_ylabel("Probability")
        for i,v in enumerate(vals):ax.text(i,v+.025,f"{v:.6g}",ha="center")
    save(3,"先取 argmax 與先合併機率",f"左右都使用同一組機率；右圖先依原 map 合併同一個 phone39，再比較合併後機率。","map-versus-posterior-sum",fig)
    arch=g["07-baseline-parameter-counts"]["outputs"];fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    vals=[a["parameters"] for a in arch];ax.bar([a["name"] for a in arch],vals,color=COLORS[:len(vals)]);ax.set_yscale("log");ax.set_ylabel("Parameters (log scale)");ax.set_title("Weights + biases")
    for i,v in enumerate(vals):ax.text(i,v*1.15,f"{v:,}",ha="center")
    ax.set_ylim(1,max(vals)*3)
    save(4,"把兩張 baseline 表的參數算完","每層計 input×output+output；縱軸為 log scale，上方直接標完整參數數量。","every-weight-and-bias",fig)
    f=g["09-complete-forward"]["outputs"];fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    heat(axs[0],f["h"],"Hidden sigmoid",prob=True);heat(axs[1],f["logits"],"Output logits",signed=True,xlabels=d["network"]["classes"]);heat(axs[2],f["p"],"Softmax probabilities",prob=True,xlabels=d["network"]["classes"])
    save(5,"同一批輸入的 forward 全值","Hidden 與 probability 圖固定使用 0–1 色階；logits 以 0 為中心，表格保留更完整的小數。","all-forward-values",fig)
    a=g["10-cross-entropy-backward"]["outputs"];b=g["11-source-mse-backward"]["outputs"];gr=np.array([flat(a["gradients"]),flat(b["gradients"])]).T;fig,ax=plt.subplots(figsize=(7.8,8.2),layout="constrained");heat(ax,gr,"Same parameters / two objectives",signed=True,xlabels=["Softmax CE","Sigmoid half-MSE"],ylabels=labels(a["gradients"]))
    save(6,"兩種 loss 的全部 parameter gradients","兩欄共用對稱色階，每列對應同一參數。CE 使用 softmax，half-MSE 使用逐座標 sigmoid；兩者的 batch 都取 mean。","read-the-source-gradient",fig)
    mo=g["12-momentum-two-batches"]["outputs"]["steps"];delta=np.array([flat(q["velocity_after"]) for q in mo]).T;fig,ax=plt.subplots(figsize=(7.8,8.2),layout="constrained");heat(ax,delta,"Applied momentum updates",signed=True,xlabels=[f"batch {i+1}" for i in range(len(mo))],ylabels=labels(mo[0]["after"]))
    save(7,"Momentum 真的加到參數上的值","每格是該步 velocity，也就是 θ新−θ舊；完整 raw gradient、L2 gradient 與前一步 velocity 在相鄰數表。","momentum-two-complete-updates",fig)
    sc=g["13-per-batch-lr-decay"]["outputs"];maxstep=max(z["completed_updates"] for z in sc["schedule"]);x=np.arange(maxstep+1);y=d["schedule"]["eta0"]*d["schedule"]["decay"]**x;fig,ax=plt.subplots(figsize=(9,3.8),layout="constrained");ax.plot(x,y,color=COLORS[0]);ax.set_xlabel("Completed batch updates");ax.set_ylabel("Learning rate for next update");ax.set_title("The decay clock is one batch");ax.ticklabel_format(axis="y",style="sci",scilimits=(0,0))
    save(8,"每個 batch 都推進一次 learning-rate 時鐘",f"η₀={d['schedule']['eta0']:g}，每次更新乘 {d['schedule']['decay']:g}；縱軸顯示實際 learning rate。","batch-is-the-decay-clock",fig)
    st=g["14-stable-log-probability"]["outputs"];fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    heat(axs[0],st["logp"],"Stable log probabilities",fmt=".7g");axs[1].bar(range(len(st["per_example_loss"])),st["per_example_loss"],color=COLORS[0]);axs[1].set_xticks(range(len(st["per_example_loss"])));axs[1].set_xlabel("Sample");axs[1].set_ylabel("Cross-entropy");axs[1].set_title("Gold loss stays finite")
    for i,v in enumerate(st["per_example_loss"]):axs[1].annotate(f"{0.0 if v==0 else v:.7g}",(i,v),xytext=(0,5),textcoords="offset points",ha="center")
    axs[1].margins(y=.15)
    save(9,"極端 logits 的 log probability","先減每列最大值，再做 log-sum-exp；圖上直接標 gold loss，包含機率已下溢為 0 的列。","stable-log-softmax",fig)
    dr=g["15-dropout-all-masks"]["outputs"];fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    heat(axs[0],dr["selected_probabilities"],"One specified mask",prob=True);heat(axs[1],dr["expected_training_probabilities"],"Mean over every mask",prob=True);heat(axs[2],dr["inference_probabilities"],"Inference without mask",prob=True)
    save(10,"同一 hidden，三種讀取方式",f"本次明定 drop probability={d['dropout']['drop_probability']:g}。中圖把全部 mask 依機率加權；三張都固定 0–1 色階。","dropout-with-a-declared-convention",fig)
    paths=g["19-learning-rate-and-descent"]["outputs"]["paths"];fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for k,q in enumerate(paths):
        ss=q["states"];axs[0].plot([v["step"] for v in ss],[v["theta"] for v in ss],"o-",color=COLORS[k%len(COLORS)],label=f"eta={q['learning_rate']:g}");axs[1].plot([v["step"] for v in ss],[v["cost"] for v in ss],"o-",color=COLORS[k%len(COLORS)])
    for ax in axs:ax.set_xlabel("Update");ax.axhline(0,color="#9ca3af",lw=.7)
    axs[0].set_ylabel("theta");axs[1].set_ylabel("C(theta)");axs[0].set_title("theta <- (1-eta) theta");axs[1].set_title("Actual objective");fig.legend(*axs[0].get_legend_handles_labels(),loc="outside lower center",ncol=len(paths))
    save(11,"Learning rate 的五條軌跡","左右逐點顯示同一個二次函數的參數與 loss；包含收斂、震盪與發散的設定。","how-large-is-too-large",fig)
    hist=t["history"];fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    epochs=[q["epoch"] for q in hist]
    axs[0].plot(epochs,[q["train_ce"] for q in hist],label="Train CE",color=COLORS[0]);axs[0].plot(epochs,[q["valid_ce"] for q in hist],label="Validation CE",color=COLORS[1]);axs[0].axvline(t["selected_epoch"],color="#475569",ls="--",label="Selected epoch");axs[0].set_ylabel("Mean CE");axs[0].legend()
    nt=len(t["datasets"]["train"]["ids"]);nv=len(t["datasets"]["valid"]["ids"])
    for split,n,col in [("train",nt,COLORS[0]),("valid",nv,COLORS[1])]:axs[1].plot(epochs,[q[split+"_correct39"]/n for q in hist],label=split+" phone39",color=col,ls="-" if split=="train" else "--",lw=3 if split=="train" else 1.7)
    axs[1].set_ylim(-.02,1.05);axs[1].set_ylabel("Frame accuracy");axs[1].legend()
    for ax in axs:ax.set_xlabel("Epoch (0 = initialization)")
    save(12,"每一輪的 loss 與 phone39 正確率",f"本次保留全部 {len(hist)} 個 epoch 狀態；按未四捨五入 validation CE 選 epoch {t['selected_epoch']}，同分取較早。","all-epoch-results",fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout="constrained");cs=t["classes48"]
    for ax,split in zip(axs,["train","valid"]):
        z=t["datasets"][split];x=np.asarray(z["raw"]);ys=np.asarray(z["y"])
        for k,c in enumerate(cs):ax.scatter(x[ys==k,0],x[ys==k,1],s=65,color=COLORS[k%len(COLORS)],label=c,edgecolor="white")
        for i,(a,b) in enumerate(x):ax.annotate(str(i),(a,b),xytext=(4,4),textcoords="offset points",fontsize=8)
        ax.set_title(split+" raw features");ax.set_xlabel("Feature 0");ax.set_ylabel("Feature 1")
    xx=np.concatenate([np.asarray(t["datasets"][s]["raw"]) for s in ["train","valid"]]);pad=np.maximum(np.ptp(xx,axis=0)*.1,.1)
    for ax in axs:ax.set_xlim(xx[:,0].min()-pad[0],xx[:,0].max()+pad[0]);ax.set_ylim(xx[:,1].min()-pad[1],xx[:,1].max()+pad[1])
    fig.legend(*axs[0].get_legend_handles_labels(),loc="outside lower center",ncol=len(cs))
    save(13,"實際小訓練資料的兩個座標","顏色依原 phone48 類別；左右共用座標範圍，數字是各 split 的列序。這些是本講義明列的教學資料。","small-data-first",fig)
    first=t["updates"][0];names=labels(first["before"]);fig,axs=plt.subplots(1,2,figsize=(11,9),layout="constrained")
    yy=np.arange(len(names));gr=flat(first["regularized_gradients"]);vel=flat(first["velocity_after"])
    for ax,vals,title in [(axs[0],gr,"Gradient including L2"),(axs[1],vel,"Applied first velocity")]:
        ax.barh(yy,vals,color=[COLORS[0] if v>=0 else COLORS[1] for v in vals]);ax.set_yticks(yy,names,fontsize=8);ax.invert_yaxis();ax.axvline(0,color="#475569",lw=.8);ax.set_title(title)
    save(14,"第一次真實更新的全部座標",f"本次架構共有 {len(names)} 個參數；左圖含 L2，右圖是實際 velocity。第一步初始 velocity=0，learning rate={first['learning_rate']:g}。","first-training-backward",fig)
    e=t["selected_evaluations"]["test"];fig,ax=plt.subplots(figsize=(9,4.4),layout="constrained")
    labs=[f"{fid}\n{a} -> {b}" for fid,a,b in zip(t["datasets"]["test"]["ids"],e["predicted_phone48"],e["predicted_phone39"])]
    heat(ax,e["probabilities"],"Selected model: every test frame",prob=True,xlabels=cs,ylabels=labs,fmt=".7g")
    save(15,"Test 每一列的機率與提交標籤","列標籤依序寫 ID、phone48→phone39；本次 test 沒有 gold，圖中呈現預測機率。","four-row-submission",fig)
    gg=g["20-grading-examples"]["outputs"];fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    a=gg["accuracy_examples"];axs[0].bar(range(len(a)),[q["accuracy_component_points"] for q in a],color=COLORS[0]);axs[0].set_xticks(range(len(a)),[f"{100*q['accuracy']:.2f}%" for q in a]);axs[0].set_ylim(0,65);axs[0].set_ylabel("Accuracy-component points");axs[0].set_title("Original baseline rule")
    for i,q in enumerate(a):axs[0].text(i,q["accuracy_component_points"]+1,f"{q['accuracy_component_points']:g}",ha="center")
    late=gg["late_half_life_interpretation"];hours=np.arange(int(np.ceil(max(q["late_hours"] for q in late)))+1);axs[1].step(hours,2.0**(-hours/d["grading"]["half_life_hours"]),where="pre",color=COLORS[1]);axs[1].scatter([q["late_hours"] for q in late],[q["multiplier"] for q in late],color=COLORS[1],s=30,zorder=3);axs[1].set_ylim(0,1.05);axs[1].set_xlabel("Late hours");axs[1].set_ylabel("Multiplier");axs[1].set_title("Round hours up, then half-life")
    save(16,"把原題明列的分項規則代入數字","左圖只算 accuracy 部分；右圖依半衰期的指數解讀，逾時先向上取整小時，因此畫成每小時階梯；圓點是題面指定的輸入。完整原分項60/40/20並列在正文。","accuracy-credit-and-source-percentages",fig)
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest
