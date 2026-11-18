"""NAT 2020：可手算的 fertility、插入、CTC 與 Imputer 例子。

執行：python experiments/nat2020_generation.py
NumPy 實作供跟做；PyTorch 的 CTCLoss 僅獨立核對同一個梯度。
所有小資料與機率表都由本講義明定。文獻 BLEU 不在此重訓。
"""
from pathlib import Path
from itertools import product, groupby
from math import comb, ceil, log
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/nat2020-generation"
ASSETS = ROOT / "assets/experiments/nat2020-generation"


def softmax(z, axis=-1):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def serial(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.integer, np.floating)):
        return v.item()
    if isinstance(v, dict):
        return {str(k): serial(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [serial(x) for x in v]
    return v


def fertility_example():
    source = ["Hello", ",", "world", "!"]
    embeddings = np.array([[1., .2], [.1, .4], [-.2, 1.], [.5, -.3]])
    f = np.array([2, 1, 2, 1])
    logits = np.array([[-1., .3, 1.2, -.5], [-1., 1.5, .1, -.4],
                       [-.3, .2, 1.3, -.6], [-1., 1.1, .2, -.7]])
    p = softmax(logits)
    target = np.eye(4)[f]
    loss = -np.log(p[np.arange(4), f]).mean()
    gradient = (p - target) / 4
    eta = .8
    after_logits = logits - eta * gradient
    after = softmax(after_logits)
    return dict(source=source, embeddings=embeddings, fertility=f,
                expanded=np.repeat(embeddings, f, axis=0),
                expanded_source=np.repeat(source, f).tolist(),
                target_length=int(f.sum()), classes=[0, 1, 2, 3],
                logits=logits, probabilities=p, target_probability=p[np.arange(4), f].prod(),
                expected_length=float((p * np.arange(4)).sum()),
                loss_before=loss, gradient=gradient, eta=eta,
                logits_after=after_logits, probabilities_after=after,
                loss_after=-np.log(after[np.arange(4), f]).mean())


def npd_example():
    candidates = [
        ["你", "好", "，", "世", "界", "!", "EOS"],
        ["哈", "囉", "，", "世", "界", "!", "EOS"],
        ["你", "囉", "，", "世", "界", "!", "EOS"],
    ]
    scores = np.array([[.6, .8, .9, .7, .9, .8, .95],
                       [.4, .9, .9, .8, .9, .8, .95],
                       [.6, .1, .9, .7, .9, .8, .95]])
    log_scores = np.log(scores).sum(axis=1)
    return dict(candidates=candidates, teacher_conditional_probabilities=scores,
                probability=scores.prod(axis=1), log_probability=log_scores,
                winner=int(log_scores.argmax()), includes_eos=True)


def mask_predict_example():
    predictions = [
        ["你", "囉", "，", "，", "界", "!"],
        ["你", "好", "，", "世", "界", "!"],
        ["你", "好", "，", "世", "界", "!"],
    ]
    proposed_confidences = np.array([[.80, .35, .60, .30, .55, .95],
                                    [.99, .90, .96, .92, .82, .99],
                                    [.98, .99, .99, .99, .97, .99]])
    n, iterations = 6, 3
    tokens = ["MASK"] * n
    confidences = np.zeros(n)
    trace = []
    for t in range(iterations):
        count = n * (iterations - t) // iterations
        selected = np.argsort(confidences, kind="stable")[:count]
        selected = sorted(selected.tolist())
        before = tokens.copy()
        for i in selected:
            tokens[i] = predictions[t][i]
            confidences[i] = proposed_confidences[t, i]
        trace.append(dict(t=t, masked_count=count, selected_positions=[i+1 for i in selected],
                          input_tokens=["MASK" if i in selected else before[i] for i in range(n)],
                          output_tokens=tokens.copy(), stored_confidences=confidences.copy()))
    return dict(N=n, T=iterations, supplied_decoder_predictions=predictions,
                supplied_decoder_confidences=proposed_confidences, trace=trace,
                final_mean_log_score=np.log(confidences).mean())


def insertion_example():
    # Partial output X; target A B X D; two gaps, four symbols A/B/D/END.
    h = np.array([[1., 0.], [0., 1.], [-1., .5]])
    H = np.concatenate([h[:-1], h[1:]], axis=1)
    W = np.array([[.2, -.1, 0., .1], [0., .3, -.2, .1],
                  [-.1, .1, .2, 0.], [.1, 0., .3, -.2]])
    b = np.array([0., .1, -.1, 0.])
    q = np.array([[.25, .25, 0., 0.], [0., 0., .5, 0.]])
    logits = H @ W + b
    p = softmax(logits.ravel()).reshape(2, 4)
    loss = -np.sum(q * np.log(p))
    gz = p - q
    gW, gb = H.T @ gz, gz.sum(axis=0)
    eta = .7
    Wa, ba = W - eta*gW, b - eta*gb
    pa = softmax((H @ Wa + ba).ravel()).reshape(2, 4)
    history = []
    wt, bt = W.copy(), b.copy()
    for step in range(21):
        pt = softmax((H @ wt + bt).ravel()).reshape(2, 4)
        history.append(dict(step=step, loss=float(-np.sum(q*np.log(pt)))))
        if step < 20:
            g = pt-q
            wt -= eta * (H.T@g)
            bt -= eta * g.sum(axis=0)
    weights = softmax(-np.array([1., 0., 1.]))
    return dict(partial=["X"], target=["A", "B", "X", "D"],
                vocabulary=["A", "B", "D", "END"], hidden=h, H=H,
                W=W, b=b, parameter_count=W.size+b.size, logits=logits,
                probabilities=p, gap_probabilities=p.sum(axis=1),
                conditional_gap_probabilities=p/p.sum(axis=1, keepdims=True),
                q=q, gradient_logits=gz, gradient_W=gW, gradient_b=gb,
                eta=eta, W_after=Wa, b_after=ba, probabilities_after=pa,
                loss_before=loss, loss_after=-np.sum(q*np.log(pa)),
                training_history=history, balanced_three_weights=weights,
                two_valid_conditional_probabilities=[.6, .2],
                mean_negative_log=-.5*(log(.6)+log(.2)),
                negative_log_sum=-log(.6+.2),
                k_uniform=[.2]*5,
                k_independent_half=[comb(4,k)/16 for k in range(5)])


def balanced_insert(target):
    known = []
    rows = [dict(round=0, sequence=[], inserted=[], known_indices=[])]
    while len(known) < len(target):
        edges = [-1]+known+[len(target)]
        new = [(a+b)//2 for a,b in zip(edges[:-1], edges[1:]) if b-a>1]
        known = sorted(known+new)
        rows.append(dict(round=len(rows), sequence=[target[i] for i in known],
                         inserted=[target[i] for i in new], known_indices=known.copy()))
    return rows


def edit_distance(a, b, replace_cost=None):
    m,n = len(a),len(b)
    D=np.zeros((m+1,n+1),dtype=int)
    D[:,0]=np.arange(m+1);D[0,:]=np.arange(n+1)
    for i in range(1,m+1):
        for j in range(1,n+1):
            options=[D[i-1,j]+1,D[i,j-1]+1]
            if a[i-1]==b[j-1]:
                options.append(D[i-1,j-1])
            elif replace_cost is not None:
                options.append(D[i-1,j-1]+replace_cost)
            D[i,j]=min(options)
    i,j=m,n;ops=[]
    while i or j:
        if i and j and a[i-1]==b[j-1] and D[i,j]==D[i-1,j-1]:
            ops.append(dict(op="keep",source_index=i-1,target_index=j-1,token=a[i-1]));i-=1;j-=1
        elif i and j and replace_cost is not None and D[i,j]==D[i-1,j-1]+replace_cost:
            ops.append(dict(op="replace",source_index=i-1,target_index=j-1,
                            old=a[i-1],new=b[j-1]));i-=1;j-=1
        elif i and D[i,j]==D[i-1,j]+1:
            ops.append(dict(op="delete",source_index=i-1,target_index=j,token=a[i-1]));i-=1
        else:
            ops.append(dict(op="insert",source_index=i,target_index=j-1,token=b[j-1]));j-=1
    return dict(distance=int(D[m,n]),matrix=D,operations=list(reversed(ops)))


def levt_example():
    source,target="ABCEFGHJJ","ABCDEFGHI"
    ydel=["BOS","This","is","is","a","pen",".","EOS"]
    delete=np.array([0,0,1,0,0,0,0,0])
    return dict(source=source,target=target,
                standard=edit_distance(source,target,replace_cost=1),
                insert_delete_only=edit_distance(source,target),
                deletion_input=ydel,deletion_mask=delete,
                deletion_output=[v for v,d in zip(ydel,delete) if d==0],
                insertion_input=["BOS","This","pen",".","EOS"],
                placeholder_counts=[0,2,0,0],new_words=[[],["is","a"],[],[]])


def collapse(path, blank=0):
    return tuple(k for k,_ in groupby(path) if k != blank)


def enumerate_ctc(p, target):
    T,K=p.shape
    accepted=[]
    label_probabilities={}
    for path in product(range(K), repeat=T):
        probability=float(np.prod(p[np.arange(T),path]))
        label=collapse(path)
        label_probabilities[label]=label_probabilities.get(label,0.)+probability
        if label==tuple(target):
            accepted.append(dict(path=path,probability=probability))
    probability=sum(row["probability"] for row in accepted)
    gamma=np.zeros_like(p)
    for row in accepted:
        for t,k in enumerate(row["path"]):
            gamma[t,k]+=row["probability"]/probability
    return probability, accepted, gamma, label_probabilities


def ctc_forward(p, target, blank=0):
    extended=[blank]
    for token in target:
        extended.extend([token,blank])
    T,S=len(p),len(extended)
    alpha=np.zeros((T,S))
    alpha[0,0]=p[0,blank]
    if S>1:
        alpha[0,1]=p[0,extended[1]]
    for t in range(1,T):
        for s,token in enumerate(extended):
            previous=alpha[t-1,s]
            if s>=1:
                previous+=alpha[t-1,s-1]
            if s>=2 and token!=blank and token!=extended[s-2]:
                previous+=alpha[t-1,s-2]
            alpha[t,s]=previous*p[t,token]
    probability=alpha[-1,-1]
    if S>1:
        probability+=alpha[-1,-2]
    return float(probability),alpha,extended


def ctc_example():
    p=np.array([[.1,.6,.3],[.4,.5,.1],[.1,.2,.7]])
    target=(1,2)
    probability,paths,gamma,all_labels=enumerate_ctc(p,target)
    dp,alpha,extended=ctc_forward(p,target)
    gradient=p-gamma
    z=np.log(p);eta=.5
    za=z-eta*gradient
    pa=softmax(za)
    next_probability=ctc_forward(pa,target)[0]
    history=[]
    zt=z.copy()
    for step in range(21):
        pt=softmax(zt)
        prob,_,post,_=enumerate_ctc(pt,target)
        history.append(dict(step=step,loss=float(-np.log(prob)),probability=prob))
        if step<20:
            zt-=eta*(pt-post)
    import torch
    tz=torch.tensor(z,dtype=torch.float64,requires_grad=True)
    loss_t=torch.nn.functional.ctc_loss(tz.log_softmax(-1).unsqueeze(1),
             torch.tensor(target,dtype=torch.long),torch.tensor([3]),torch.tensor([2]),
             blank=0,reduction="sum")
    loss_t.backward()
    counter=np.array([[.6,.4],[.6,.4]])
    _,_,_,label_counter=enumerate_ctc(counter,(1,))
    return dict(vocabulary=["blank","A","B"],target=target,p=p,paths=paths,
                total_probability=probability,forward_probability=dp,
                extended_target=extended,alpha=alpha,gamma=gamma,
                loss_before=-np.log(probability),gradient_logits=gradient,
                logits=z,eta=eta,logits_after=za,p_after=pa,
                probability_after=next_probability,loss_after=-np.log(next_probability),
                torch_loss=loss_t.item(),torch_gradient=tz.grad.numpy(),
                torch_gradient_max_difference=np.max(np.abs(tz.grad.numpy()-gradient)),
                training_history=history,
                greedy_counterexample=dict(p=counter,
                    greedy_path=[0,0],greedy_label=[],greedy_path_probability=.36,
                    all_label_probabilities=[dict(label=k,probability=v) for k,v in label_counter.items()]),
                repeated_aa_probability=ctc_forward(p,(1,1))[0],
                repeated_aa_short_probability=ctc_forward(p[:2],(1,1))[0],
                collapse_examples=[dict(path=x,output=collapse(x)) for x in
                                   [(1,1,0,1),(1,1,1),(1,0,1)]])


def imputer_example():
    p=np.array([[.3,.6,.1],[0.,1.,0.],[.2,.3,.5],[0.,0.,1.]])
    prob,paths,gamma,_=enumerate_ctc(p,(1,2))
    positive=[r for r in paths if r["probability"]>0]
    expert=(0,1,0,2)
    expert_probability=float(np.prod(p[np.arange(4),expert]))
    scores=np.array([[.95,.60,.50,.93,.70,.65,.72,.70,.91,.75,.94,.60,.96],
                     [.99,.89,.80,.99,.86,.80,.93,.85,.99,.92,.99,.70,.99],
                     [.99,.99,.90,.99,.99,.91,.99,.92,.99,.99,.99,.93,.99]])
    final=np.array([0,0,0,1,1,0,2,2,0,3,3,0,0])
    traces={}
    for policy in ["block","global"]:
        current=np.full(13,-1,dtype=int);rows=[]
        for t in range(3):
            selected=[]
            if policy=="block":
                for start in range(0,13,3):
                    candidates=[i for i in range(start,min(start+3,13)) if current[i]==-1]
                    if candidates:
                        selected.append(max(candidates,key=lambda i:scores[t,i]))
            else:
                candidates=[i for i in range(13) if current[i]==-1]
                selected=sorted(candidates,key=lambda i:(-scores[t,i],i))[:5]
            current[selected]=final[selected]
            rows.append(dict(round=t+1,selected_positions=[i+1 for i in sorted(selected)],
                             alignment=current.copy(),filled=int((current!=-1).sum())))
        traces[policy]=rows
    return dict(target=[1,2],prior_alignment=["MASK","A","MASK","B"],conditional_p=p,
                compatible_paths=positive,total_probability=prob,
                forward_probability=ctc_forward(p,(1,2))[0],gamma=gamma,
                unknown_positions=[1,3],unknown_gradient=(p-gamma)[[0,2]],
                expert_path=expert,expert_probability=expert_probability,
                imitation_loss=-np.log(expert_probability),dp_loss=-np.log(prob),
                block_size=3,alignment_length=13,supplied_scores=scores,
                supplied_final_alignment=final,block_trace=traces["block"],global_trace=traces["global"],
                vocabulary=["blank","你","好","棒"],collapsed=collapse(final))


def distillation_example():
    real=np.array([.5,.3,.2])
    distributions={"real":real,"simpler":np.array([.8,.15,.05]),
                   "closer":np.array([.55,.30,.15])}
    return dict(real=real,rows=[dict(name=n,p=q,
        entropy=-np.sum(q*np.log(q)),kl_real_to_q=np.sum(real*np.log(real/q)))
        for n,q in distributions.items()],
        two_mode_distribution={"你好":.5,"哈囉":.5},
        independent_distribution={"你好":.25,"你囉":.25,"哈好":.25,"哈囉":.25},
        independent_valid_mass=.5)


def build_results():
    return dict(fertility=fertility_example(),npd=npd_example(),
                mask_predict=mask_predict_example(),insertion=insertion_example(),
                insertion_tree=balanced_insert(list("ABCDEFG")),
                levt=levt_example(),ctc=ctc_example(),imputer=imputer_example(),
                distillation=distillation_example())


def make_figures(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, FancyArrowPatch
    from PIL import Image
    plt.rcParams.update({"font.family":"Microsoft JhengHei","font.size":11,
                         "axes.unicode_minus":False,"figure.facecolor":"white",
                         "axes.spines.top":False,"axes.spines.right":False})
    OUT.mkdir(parents=True,exist_ok=True);ASSETS.mkdir(parents=True,exist_ok=True)
    figures=[]
    blue="#2563a6";purple="#7352b8";green="#267f62";orange="#b86519"
    def save(fig,name):
        png=OUT/(name+".png");webp=ASSETS/(name+".webp")
        fig.savefig(png,dpi=150,bbox_inches="tight",facecolor="white")
        with Image.open(png) as im:
            im.convert("RGB").save(webp,quality=93)
            figures.append(dict(name=name,path=webp.relative_to(ROOT).as_posix(),
                                width=im.width,height=im.height))
        plt.close(fig)
    def heat(ax,m,title,rows,cols,diverging=False):
        v=float(np.abs(m).max())
        ax.imshow(m,cmap="RdBu_r" if diverging else "Blues",
                  vmin=-v if diverging else 0,vmax=v,aspect="auto")
        ax.set_xticks(range(len(cols)),cols)
        ax.set_yticks(range(len(rows)),rows)
        ax.set_title(title,pad=12)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                color="white" if abs(m[i,j])>.6*v else "#17233c"
                ax.text(j,i,f"{m[i,j]:.3f}",ha="center",va="center",color=color,fontsize=11)

    f=r["fertility"]
    fig,ax=plt.subplots(figsize=(11,4.2))
    colors=[blue,orange,green,purple]
    upper=[.3,2.,3.7,5.4]
    lower=[.2+1.1*i for i in range(6)]
    source_of=[0,0,1,2,2,3]
    for i,(x,token) in enumerate(zip(upper,f["source"])):
        ax.add_patch(Rectangle((x,2.1),1.25,.6,facecolor=colors[i],alpha=.16,edgecolor=colors[i]))
        ax.text(x+.625,2.4,token,ha="center",va="center",weight="bold")
        ax.text(x+.625,1.88,f"f={f['fertility'][i]}",ha="center",color=colors[i])
    for j,(x,i) in enumerate(zip(lower,source_of)):
        ax.add_patch(FancyArrowPatch((upper[i]+.625,1.72),(x+.48,1.06),
                                    arrowstyle="-|>",mutation_scale=11,color=colors[i],lw=1.5))
        ax.add_patch(Rectangle((x,.5),.97,.55,facecolor=colors[i],alpha=.16,edgecolor=colors[i]))
        ax.text(x+.485,.78,f["source"][i],ha="center",va="center")
        ax.text(x+.485,.18,str(f["embeddings"][i].tolist()),ha="center",fontsize=10,color=colors[i])
    ax.text(.2,3.05,"4 個來源位置 → 按 [2, 1, 2, 1] 展開成 6 格",fontsize=17,weight="bold")
    ax.text(.2,-.25,"下方是複製後的來源 embedding；decoder 再利用整句資訊決定輸出詞。",fontsize=11)
    ax.set(xlim=(-.15,7),ylim=(-.5,3.4));ax.axis("off");save(fig,"fertility-copy")

    rows=r["mask_predict"]["trace"]
    fig,ax=plt.subplots(figsize=(11,4.4))
    for t,row in enumerate(rows):
        for j,(token,confidence) in enumerate(zip(row["output_tokens"],row["stored_confidences"])):
            new=(j+1) in row["selected_positions"]
            ax.add_patch(Rectangle((j,t),.97,.87,facecolor="#e8def6" if new else "#e8f0f8",
                                   edgecolor=purple if new else blue,lw=2 if new else 1))
            ax.text(j+.485,t+.30,token,ha="center",va="center",fontsize=19)
            ax.text(j+.485,t+.65,f"{confidence:.2f}",ha="center",va="center",fontsize=12)
        ax.text(-.18,t+.45,f"t={t}\n重猜 {row['masked_count']} 格",ha="right",va="center")
    for j in range(6):ax.text(j+.485,-.2,f"位置 {j+1}",ha="center")
    ax.set(xlim=(-1.1,6.1),ylim=(3.1,-.6));ax.axis("off")
    ax.set_title("N=6、T=3：紫框本輪重猜；藍框連同舊信心分數保留",pad=14)
    save(fig,"mask-predict-trace")

    ins=r["insertion"]
    fig,axs=plt.subplots(1,3,figsize=(14,3.6),constrained_layout=True)
    for ax,m,title in zip(axs,[ins["q"],ins["probabilities"],ins["probabilities_after"]],
                          ["訓練目標 q","更新前 p(c, gap)","更新一次後 p(c, gap)"]):
        heat(ax,m,title,["X 左側","X 右側"],ins["vocabulary"])
    fig.suptitle("同一個全域 softmax：2 個空隙 × 4 個符號，全部 8 格合計為 1",fontsize=15)
    save(fig,"insertion-head-update")

    tree=r["insertion_tree"]
    fig,ax=plt.subplots(figsize=(11,4.8))
    for row in tree:
        t=row["round"]
        for j,token in enumerate("ABCDEFG"):
            visible=j in row["known_indices"];new=token in row["inserted"]
            ax.add_patch(Rectangle((j,t),.92,.75,facecolor="#e8def6" if new else "#e8f0f8" if visible else "white",
                                   edgecolor=purple if new else "#a9b4c4",lw=1.5))
            if visible:ax.text(j+.46,t+.375,token,ha="center",va="center",fontsize=18)
        ax.text(-.2,t+.375,"開始" if t==0 else f"第 {t} 輪",ha="right",va="center")
    ax.set(xlim=(-1,7.1),ylim=(4.1,-.5));ax.axis("off")
    ax.set_title("7 個字：先 D，再 B/F，最後 A/C/E/G；下一次前向檢查全部空隙結束",pad=13)
    save(fig,"balanced-insertion")

    lev=r["levt"]
    fig,axs=plt.subplots(1,2,figsize=(13,5.5),constrained_layout=True)
    for ax,item,title in zip(axs,[lev["standard"],lev["insert_delete_only"]],
                             ["替換成本 1：距離 3","只允許插入／刪除：距離 4"]):
        D=item["matrix"]
        ax.imshow(D,cmap="Blues",vmin=0,vmax=D.max(),aspect="equal")
        ax.set_xticks(range(10),["空"]+list(lev["target"]),fontsize=10)
        ax.set_yticks(range(10),["空"]+list(lev["source"]),fontsize=10)
        ax.set_xlabel("目標前綴");ax.set_ylabel("目前句子的前綴");ax.set_title(title)
        for i in range(10):
            for j in range(10):
                ax.text(j,i,str(D[i,j]),ha="center",va="center",fontsize=9,
                        color="white" if D[i,j]>.6*D.max() else "#17233c")
        ax.add_patch(Rectangle((8.5,8.5),1,1,fill=False,edgecolor="#d44628",lw=3))
    save(fig,"edit-distance")

    c=r["ctc"]
    fig,axs=plt.subplots(1,2,figsize=(13,4.5),constrained_layout=True)
    labels=[" ".join(["□","A","B"][k] for k in row["path"]) for row in c["paths"]]
    values=[row["probability"] for row in c["paths"]]
    axs[0].barh(labels,values,color=blue)
    for i,v in enumerate(values):axs[0].text(v+.003,i,f"{v:.3f}",va="center")
    axs[0].set_xlim(0,.25);axs[0].invert_yaxis();axs[0].set_xlabel("路徑機率")
    axs[0].set_title(f"5 條路徑都縮成 AB；合計 {c['total_probability']:.3f}")
    heat(axs[1],c["alpha"],"前向動態規劃 α",["時間 1","時間 2","時間 3"],["□","A","□","B","□"])
    save(fig,"ctc-paths-forward")

    fig,axs=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for ax,m,title,div in zip(axs,[c["p"],c["gamma"],c["gradient_logits"]],
                             ["模型 p","合法路徑後驗 γ","logit 梯度 p - γ"],[False,False,True]):
        heat(ax,m,title,["時間 1","時間 2","時間 3"],["blank","A","B"],div)
    fig.suptitle("CTC：目標是 AB，但每個時間點的監督來自所有合法對齊",fontsize=15)
    save(fig,"ctc-posterior-gradient")

    im=r["imputer"]
    fig,ax=plt.subplots(figsize=(14,4.8))
    rows=[dict(round=0,selected_positions=[],alignment=np.full(13,-1),filled=0)]+im["block_trace"]
    for row in rows:
        t=row["round"]
        for j,k in enumerate(row["alignment"]):
            new=(j+1) in row["selected_positions"]
            token="M" if k==-1 else ["□","你","好","棒"][k]
            color="#e1f2e9" if new else "#eaf0f6" if k!=-1 else "#f7f7f7"
            ax.add_patch(Rectangle((j,t),.95,.8,facecolor=color,edgecolor=green if new else "#b5c0cc"))
            ax.text(j+.475,t+.4,token,ha="center",va="center",fontsize=15)
        ax.text(-.2,t+.4,f"第 {t} 輪\n已填 {row['filled']} 格",ha="right",va="center",fontsize=10)
    for x in [3,6,9,12]:ax.axvline(x-.025,color="#706153",lw=2.5)
    for j in range(13):ax.text(j+.475,-.18,str(j+1),ha="center",fontsize=10)
    ax.set(xlim=(-1.2,13.1),ylim=(4.05,-.55));ax.axis("off")
    ax.set_title("Imputer block=3：3+3+3+3+1 格，三輪填完；□ 也是已確定的輸出",pad=15)
    save(fig,"imputer-block-trace")

    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,history,title in zip(axs,[ins["training_history"],c["training_history"]],
                                ["20 參數插入輸出頭","9 個 CTC logits"]):
        ax.plot([x["step"] for x in history],[x["loss"] for x in history],color=blue,lw=2)
        ax.scatter([1],[history[1]["loss"]],color=orange,zorder=3)
        ax.set_xlabel("梯度更新次數");ax.set_ylabel("負對數 loss");ax.set_title(title)
        ax.grid(alpha=.2)
    qnz=ins["q"][ins["q"]>0]
    axs[0].axhline(float(-np.sum(qnz*np.log(qnz))),color=purple,ls="--",label="目標 q 的 entropy")
    axs[0].legend()
    save(fig,"training-loss")
    return figures


def main():
    results=build_results()
    results["figures"]=make_figures(results)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"results.json").write_text(json.dumps(serial(results),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    summary={
        "fertility_loss":[results["fertility"]["loss_before"],results["fertility"]["loss_after"]],
        "npd_probabilities":results["npd"]["probability"],
        "mask_selected":[r["selected_positions"] for r in results["mask_predict"]["trace"]],
        "insertion_loss":[results["insertion"]["loss_before"],results["insertion"]["loss_after"]],
        "edit_distances":[results["levt"]["standard"]["distance"],results["levt"]["insert_delete_only"]["distance"]],
        "ctc_probability":results["ctc"]["total_probability"],
        "ctc_loss":[results["ctc"]["loss_before"],results["ctc"]["loss_after"]],
        "ctc_torch_gradient_max_difference":results["ctc"]["torch_gradient_max_difference"],
        "imputer_probabilities":[results["imputer"]["expert_probability"],results["imputer"]["total_probability"]],
        "figures":results["figures"]
    }
    print(json.dumps(serial(summary),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
