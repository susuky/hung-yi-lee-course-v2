"""Word embedding mechanisms and tiny-corpus training for ML Lecture 14 (2016).
All labels used for neighborhood diagnostics are held outside the loss.
Run with Python + numpy + torch + matplotlib; training is CPU, float64, 2 threads.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
from pathlib import Path
import argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/word-embedding-2016"
FIG=ROOT/"assets/figures/word-embedding-2016"
GROUPS={
"動物":["貓","狗","兔子","倉鼠"],
"水果":["蘋果","香蕉","橘子","葡萄"],
"交通工具":["火車","公車","飛機","輪船"],
}
CORE=[w for group in GROUPS.values() for w in group]
KINDS=["cbow","skipgram","sgns","glove"]
SEEDS=[17,29,43]

def corpus():
    rows=[]
    for group,words in GROUPS.items():
        for w in words:
            shared=[["我","看見",w]]
            if group=="動物":
                more=[[w,"是","動物"],[w,"喜歡","活動"],["飼養",w,"需要","照顧"],["今天",w,"正在","吃","飼料"],["大家","觀察",w,"的","動作"]]
            elif group=="水果":
                more=[[w,"是","水果"],[w,"吃起來","很","甜"],["市場","販賣",w],["今天","買","新鮮",w],["大家","準備",w,"的","果汁"]]
            else:
                more=[[w,"是","交通工具"],[w,"載著","乘客"],["搭乘",w,"前往","遠方"],["今天",w,"準備","出發"],["大家","等待",w,"的","班次"]]
            rows.extend(shared+more)
    return rows

def make_data():
    sentences=corpus()
    vocab=sorted({w for s in sentences for w in s})
    wordid={w:i for i,w in enumerate(vocab)}
    v=len(vocab);counts=np.zeros(v)
    centers=[];contexts=[];masks=[];pairs=[];weighted=np.zeros((v,v))
    encoded=[]
    for sentence in sentences:
        ids=[wordid[w] for w in sentence];encoded.append(ids)
        for i,c in enumerate(ids):
            counts[c]+=1
            positions=[j for j in range(max(0,i-2),min(len(ids),i+3)) if j!=i]
            ctx=[ids[j] for j in positions]
            centers.append(c);contexts.append(ctx+[0]*(4-len(ctx)));masks.append([1]*len(ctx)+[0]*(4-len(ctx)))
            for j in positions:
                pairs.append([c,ids[j]]);weighted[c,ids[j]]+=1/abs(j-i)
    pairs=np.asarray(pairs,np.int64)
    raw=np.zeros((v,v))
    np.add.at(raw,(pairs[:,0],pairs[:,1]),1)
    return dict(sentences=sentences,vocab=vocab,wordid=wordid,encoded=encoded,counts=counts,
      centers=np.asarray(centers,np.int64),contexts=np.asarray(contexts,np.int64),masks=np.asarray(masks,float),
      pairs=pairs,weighted=weighted,raw=raw)

def cosine(a):
    norm=np.linalg.norm(a,axis=1,keepdims=True)
    return (a/norm)@(a/norm).T

def diagnostics(e,d):
    coreids=np.array([d["wordid"][w] for w in CORE])
    c=cosine(e);groups=np.repeat(np.arange(3),4)
    corec=c[np.ix_(coreids,coreids)].copy()
    np.fill_diagonal(corec,-np.inf)
    nearest3=np.argsort(-corec,axis=1)[:,:3]
    purity=float(np.mean(groups[nearest3]==groups[:,None]))
    full={}
    for word,i in zip(CORE,coreids):
        order=np.argsort(-c[i])
        full[word]=[{"word":d["vocab"][j],"cosine":float(c[i,j])} for j in order if j!=i][:5]
    return {"core_top3_same_group_fraction":purity,"full_vocabulary_neighbors":full}

def fit_model(kind,d,seed=17,steps=900,noise_power=.75,dim=8,lr=.035,negative_k=5):
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed+1000)
    v=len(d["vocab"])
    e=torch.nn.Parameter(torch.randn(v,dim)*.12)
    u=torch.nn.Parameter(torch.randn(v,dim)*.12)
    b=torch.nn.Parameter(torch.zeros(v));c=torch.nn.Parameter(torch.zeros(v))
    params=[e,u]+([b,c] if kind=="glove" else [])
    opt=torch.optim.Adam(params,lr=lr)
    centers=torch.tensor(d["centers"]);contexts=torch.tensor(d["contexts"])
    mask=torch.tensor(d["masks"]);pair=torch.tensor(d["pairs"])
    raw=torch.tensor(d["raw"]);weighted=torch.tensor(d["weighted"])
    ii,jj=torch.nonzero(weighted,as_tuple=True)
    xx=weighted[ii,jj]
    fw=torch.minimum((xx/100)**.75,torch.ones_like(xx))
    q=torch.tensor(d["counts"]**noise_power);q=q/q.sum()
    rowcounts=raw.sum(1)
    e0=e.detach().numpy().copy();u0=u.detach().numpy().copy()
    def exact_loss():
        if kind=="cbow":
            z=(e[contexts]*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
            return F.cross_entropy(z@u.T,centers)
        if kind=="skipgram":
            return F.cross_entropy(e[pair[:,0]]@u.T,pair[:,1])
        if kind=="sgns":
            scores=e@u.T
            return -(raw*F.logsigmoid(scores)).sum()/raw.sum()-negative_k*(rowcounts[:,None]*q[None,:]*F.logsigmoid(-scores)).sum()/raw.sum()
        residual=(e[ii]*u[jj]).sum(1)+b[ii]+c[jj]-torch.log(xx)
        return (fw*residual**2).mean()
    initial=diagnostics(e0+u0 if kind=="glove" else e0,d)
    curve=[]
    with torch.no_grad():curve.append([0,float(exact_loss())])
    for step in range(1,steps+1):
        opt.zero_grad(set_to_none=True)
        if kind=="sgns":
            batch=torch.randint(len(pair),(256,),generator=gen)
            pc=pair[batch,0];pt=pair[batch,1]
            negative=torch.multinomial(q,256*negative_k,replacement=True,generator=gen).reshape(256,negative_k)
            positive_score=(e[pc]*u[pt]).sum(1)
            negative_score=(e[pc,None,:]*u[negative]).sum(2)
            loss=(-F.logsigmoid(positive_score)-F.logsigmoid(-negative_score).sum(1)).mean()
        else:
            loss=exact_loss()
        loss.backward();opt.step()
        if step%50==0 or step==steps:
            with torch.no_grad():curve.append([step,float(exact_loss())])
    weights={name:t.detach().numpy().copy() for name,t in [("E",e),("U",u),("b",b),("c",c)]}
    weights.update(E0=e0,U0=u0,q=q.numpy())
    effective=weights["E"]+weights["U"] if kind=="glove" else weights["E"]
    final=diagnostics(effective,d)
    return dict(kind=kind,seed=seed,steps=steps,dim=dim,lr=lr,negative_k=negative_k,
      noise_power=noise_power,curve=curve,initial=initial,final=final,weights=weights)

def mechanisms(d,trained):
    e=np.array([[1.,0.],[0.,1.],[-1.,.5]])
    u=np.array([[.2,-.1],[-.4,.3],[.1,.2]])
    ids=np.array([0,1,0]);target=2;z=e[ids].mean(0)
    logits=u@z;p=np.exp(logits-logits.max());p/=p.sum()
    delta=p.copy();delta[target]-=1
    gu=delta[:,None]*z[None,:];gz=delta@u;ge=np.zeros_like(e)
    np.add.at(ge,ids,gz/len(ids))
    te=torch.tensor(e,requires_grad=True);tu=torch.tensor(u,requires_grad=True)
    loss=F.cross_entropy((te[ids].mean(0)@tu.T)[None,:],torch.tensor([target]));loss.backward()
    eps=1e-6;fd=np.zeros_like(e)
    def eloss(ee):
        l=u@ee[ids].mean(0);return float(np.log(np.exp(l-l.max()).sum())+l.max()-l[target])
    for i in range(e.shape[0]):
        for j in range(e.shape[1]):
            a=e.copy();a[i,j]+=eps
            b=e.copy();b[i,j]-=eps
            fd[i,j]=(eloss(a)-eloss(b))/(2*eps)
    # Two position-specific tables start equal; their gradients differ.
    a=torch.tensor(e,requires_grad=True);b=torch.tensor(e,requires_grad=True)
    untiedloss=F.cross_entropy(((a[0]+2*b[1])@torch.tensor(u).T)[None,:],torch.tensor([target]))
    untiedloss.backward()
    shared=torch.tensor(e,requires_grad=True)
    sharedloss=F.cross_entropy(((shared[0]+2*shared[1])@torch.tensor(u).T)[None,:],torch.tensor([target]))
    sharedloss.backward()
    g1=a.grad.numpy();g2=b.grad.numpy();gs=shared.grad.numpy()
    eta=.1
    weights=trained["skipgram-17"]["weights"];full_e=weights["E"];full_u=weights["U"]
    rng=np.random.default_rng(20261114)
    q,_=np.linalg.qr(rng.normal(size=(8,8)))
    scale=np.diag([2.,.5,1.5,.75,1.2,.8,1.8,.6])
    eq=full_e@q;uq=full_u@q
    ea=full_e@scale;ua=full_u@np.linalg.inv(scale).T
    # A controlled 2-D alignment illustration: random points, known rotation, and noise.
    source=rng.normal(size=(12,2))
    angle=1.15
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    target_points=source@rotation+.04*rng.normal(size=source.shape)
    anchors=np.array([0,2,4,6,8,10]);held=np.array([1,3,5,7,9,11])
    left,_,right=np.linalg.svd(source[anchors].T@target_points[anchors])
    mapping=left@right
    aligned=source@mapping
    def match(a):
        aa=a/np.linalg.norm(a,axis=1,keepdims=True);bb=target_points/np.linalg.norm(target_points,axis=1,keepdims=True)
        return np.argmax(aa@bb.T,axis=1)
    before=match(source);after=match(aligned)
    # Hand-set coordinates make the analogy arithmetic visible.
    names=["Rome","Italy","Berlin","Germany","France","Tokyo","Japan"]
    points=np.array([[2,3],[1,3],[2,1],[1,1],[1,2.5],[4,2],[3,2]],float)
    query=points[2]-points[0]+points[1]
    candidates=[3,4,5,6]
    analogy_scores=(points[candidates]@query)/(np.linalg.norm(points[candidates],axis=1)*np.linalg.norm(query))
    # Permuting tokens preserves the sum; concatenation retains slots.
    order_e=np.array([[1.,0.],[0.,.5],[-1.,0.]])
    order1=np.array([0,1,2]);order2=np.array([2,1,0])
    # SGNS one positive pair and two explicitly chosen negatives.
    ne=np.array([.4,-.2]);nu=np.array([[.3,.5],[-.1,.2],[.6,-.4]])
    score=nu@ne
    sigmoid=1/(1+np.exp(-score))
    labels=np.array([1.,0.,0.])
    nloss=float(np.logaddexp(0,-score[0])+np.logaddexp(0,score[1:]).sum())
    coeff=sigmoid-labels
    ng_e=coeff@nu;ng_u=coeff[:,None]*ne[None,:]
    return dict(
      one_step=dict(E=e,U=u,context_ids=ids,target=target,z=z,logits=logits,probabilities=p,loss=float(loss.detach()),
        grad_E=ge,grad_U=gu,grad_z=gz,updated_E=e-eta*ge,updated_U=u-eta*gu,learning_rate=eta,
        onehot_lookup_max_abs=float(np.max(abs(np.eye(3)[ids]@e-e[ids]))),
        autograd_E_max_abs=float(np.max(abs(ge-te.grad.numpy()))),
        autograd_U_max_abs=float(np.max(abs(gu-tu.grad.numpy()))),
        finite_difference_E_max_abs=float(np.max(abs(ge-fd)))),
      sharing=dict(initial=e,position1_gradient=g1,position2_gradient=g2,shared_gradient=gs,
        shared_sum_max_abs=float(np.max(abs(gs-g1-g2))),
        tied_after=e-eta*gs,untied1_after=e-eta*g1,untied2_after=e-eta*g2,
        untied_tables_distance=float(np.linalg.norm(eta*(g1-g2)))),
      negative_step=dict(center=ne,outputs=nu,scores=score,sigmoid=sigmoid,labels=labels,loss=nloss,
        grad_center=ng_e,grad_outputs=ng_u),
      coordinate_invariance=dict(orthogonal_Q=q,scale_A=scale,
        orthogonal_logits_max_abs=float(np.max(abs(full_e@full_u.T-eq@uq.T))),
        orthogonal_cosine_max_abs=float(np.max(abs(cosine(full_e)-cosine(eq)))),
        invertible_logits_max_abs=float(np.max(abs(full_e@full_u.T-ea@ua.T))),
        invertible_cosine_max_abs=float(np.max(abs(cosine(full_e)-cosine(ea)))),
        E_transformed=ea,U_transformed=ua),
      alignment=dict(source=source,target=target_points,rotation=rotation,anchors=anchors,held_out=held,mapping=mapping,
        aligned=aligned,before_predictions=before,after_predictions=after,
        heldout_before_accuracy=float(np.mean(before[held]==held)),
        heldout_after_accuracy=float(np.mean(after[held]==held)),
        anchor_mean_squared_distance=float(np.mean(np.sum((aligned[anchors]-target_points[anchors])**2,1))),
        heldout_mean_squared_distance=float(np.mean(np.sum((aligned[held]-target_points[held])**2,1)))),
      analogy=dict(names=names,points=points,query=query,candidates=candidates,cosines=analogy_scores,
        best=names[candidates[int(np.argmax(analogy_scores))]]),
      order=dict(words=["白血球","攻擊","病菌"],E=order_e,first=order1,second=order2,
        sum1=order_e[order1].sum(0),sum2=order_e[order2].sum(0),
        mean1=order_e[order1].mean(0),mean2=order_e[order2].mean(0),
        concat1=order_e[order1].reshape(-1),concat2=order_e[order2].reshape(-1),
        concat_distance=float(np.linalg.norm(order_e[order1].reshape(-1)-order_e[order2].reshape(-1))))
    )

def serial(o):
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,np.generic):return o.item()
    raise TypeError(type(o).__name__)

def plots(d,trained,m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font=Path("C:/Windows/Fonts/msjh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font));plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"font.size":11,"axes.unicode_minus":False,"figure.dpi":130,
      "axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})
    FIG.mkdir(parents=True,exist_ok=True)
    files=[]
    def save(name,fig):
        path=FIG/(name+".png");fig.savefig(path,bbox_inches="tight");plt.close(fig);files.append(str(path.relative_to(ROOT)).replace("\\","/"))
    coreids=np.array([d["wordid"][w] for w in CORE])
    labels={"cbow":"CBOW／完整 softmax","skipgram":"Skip-gram／完整 softmax","sgns":"Skip-gram／負採樣","glove":"GloVe／加權平方誤差"}
    contextwords=["動物","照顧","飼料","水果","甜","果汁","交通工具","乘客","班次","我","看見","大家"]
    contextids=[d["wordid"][w] for w in contextwords]
    fig,ax=plt.subplots(figsize=(10,6))
    val=d["weighted"][np.ix_(coreids,contextids)]
    im=ax.imshow(val,cmap="Blues");fig.colorbar(im,ax=ax,label="距離加權共現次數")
    ax.set_xticks(range(12),contextwords,rotation=40,ha="right");ax.set_yticks(range(12),CORE)
    for i in range(12):
        for j in range(12):
            if val[i,j]:ax.text(j,i,f"{val[i,j]:g}",ha="center",va="center",color="black",fontsize=9)
    ax.set_title("72 句教學語料：相同類別共享上下文")
    save("01-context-counts",fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,kind in zip(axes.flat,KINDS):
        for seed in SEEDS:
            a=np.array(trained[f"{kind}-{seed}"]["curve"]);ax.plot(a[:,0],a[:,1],label=f"seed {seed}")
        ax.set(title=labels[kind],xlabel="更新次數",ylabel="各自的訓練目標");ax.legend(fontsize=8)
    fig.tight_layout();save("02-training-curves",fig)
    fig,axes=plt.subplots(2,2,figsize=(12,10))
    for ax,kind in zip(axes.flat,KINDS):
        w=trained[f"{kind}-17"]["weights"];e=w["E"]+w["U"] if kind=="glove" else w["E"]
        im=ax.imshow(cosine(e)[np.ix_(coreids,coreids)],vmin=-1,vmax=1,cmap="coolwarm")
        ax.set_xticks(range(12),CORE,rotation=65,ha="right",fontsize=8);ax.set_yticks(range(12),CORE,fontsize=8);ax.set_title(labels[kind])
    fig.colorbar(im,ax=axes.ravel().tolist(),label="8 維向量 cosine",shrink=.75)
    save("03-cosine-matrices",fig)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,kind in zip(axes.flat,KINDS):
        w=trained[f"{kind}-17"]["weights"];e=(w["E"]+w["U"] if kind=="glove" else w["E"])[coreids]
        centered=e-e.mean(0);left,s,right=np.linalg.svd(centered,full_matrices=False);xy=centered@right[:2].T
        for g,color in enumerate(["#246f9e","#b55031","#6a8437"]):
            ax.scatter(xy[g*4:(g+1)*4,0],xy[g*4:(g+1)*4,1],color=color,label=list(GROUPS)[g])
        for g,color in enumerate(["#246f9e","#b55031","#6a8437"]):
            cluster=xy[g*4:(g+1)*4]
            center=cluster.mean(0)
            words=CORE[g*4:(g+1)*4]
            dx=24 if center[0]<xy[:,0].mean() else -24
            above=center[1]>xy[:,1].mean()
            for j,word in enumerate(words):
                dy=(-16-j*13) if above else (16+(3-j)*13)
                ax.annotate(word,cluster[j],xytext=center,textcoords=matplotlib.transforms.offset_copy(ax.transData,fig=fig,x=dx,y=dy,units="points"),
                            ha="left" if dx>0 else "right",va="center",
                            fontsize=9,color=color,bbox=dict(boxstyle="round,pad=.16",fc="white",ec="none",alpha=.97),
                            arrowprops=dict(arrowstyle="-",color=color,lw=.7))
        ax.margins(.18)
        ax.set_title(labels[kind]+f"\n前兩主成分解釋 {100*np.sum(s[:2]**2)/np.sum(s**2):.1f}%")
        ax.set(xlabel="PC1",ylabel="PC2");ax.legend(fontsize=8)
    fig.tight_layout();save("04-learned-projection",fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for i,kind in enumerate(KINDS):
        before=[trained[f"{kind}-{s}"]["initial"]["core_top3_same_group_fraction"] for s in SEEDS]
        after=[trained[f"{kind}-{s}"]["final"]["core_top3_same_group_fraction"] for s in SEEDS]
        for j,s in enumerate(SEEDS):
            x=i+(j-1)*.13;ax.plot([x,x],[before[j],after[j]],color="#9aa7ae")
            ax.scatter(x,before[j],color="#9aa7ae",marker="x");ax.scatter(x,after[j],color="#206b8f")
    ax.set_xticks(range(4),["CBOW","Skip-gram","SGNS","GloVe"]);ax.set_ylim(-.03,1.05)
    ax.set(ylabel="12 個主題詞中：最近 3 詞屬同類的比例",title="同一語料內的鄰居診斷：灰色起點、藍色訓練後\n每個點是一個 seed；類別標籤未參與訓練")
    save("05-neighbor-diagnostic",fig)
    a=m["one_step"]
    fig,axes=plt.subplots(1,3,figsize=(11,3.6))
    for ax,val,title in zip(axes,[a["E"],a["grad_E"],a["updated_E"]],["輸入詞表 E","平均 3 個 context 的梯度","E - 0.1 × 梯度"]):
        val=np.array(val);im=ax.imshow(val,cmap="coolwarm",vmin=-1,vmax=1)
        for i in range(3):
            for j in range(2):ax.text(j,i,f"{val[i,j]:.5f}",ha="center",va="center")
        ax.set_xticks([0,1],["維度 1","維度 2"]);ax.set_yticks([0,1,2],["詞 0 × 2 次","詞 1 × 1 次","詞 2 × 0 次"]);ax.set_title(title)
    fig.tight_layout();save("06-one-step-gradients",fig)
    a=m["sharing"];fig,axes=plt.subplots(1,3,figsize=(11,3.6))
    for ax,key,title in zip(axes,["position1_gradient","position2_gradient","shared_gradient"],["位置 1 的梯度","位置 2 的梯度","共享詞表收到兩者之和"]):
        val=np.array(a[key]);ax.imshow(val,cmap="RdBu",vmin=-1,vmax=1)
        for i in range(3):
            for j in range(2):ax.text(j,i,f"{val[i,j]:.5f}",ha="center",va="center")
        ax.set_xticks([0,1],["維度 1","維度 2"]);ax.set_yticks([0,1,2],["詞 0","詞 1","詞 2"]);ax.set_title(title)
    fig.tight_layout();save("07-sharing-gradients",fig)
    base=trained["skipgram-17"]["weights"]["E"];changed=np.array(m["coordinate_invariance"]["E_transformed"])
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    for ax,e,title in zip(axes,[base,changed],["原始 E 的 cosine","各軸縮放後的 E′ cosine"]):
        im=ax.imshow(cosine(e)[np.ix_(coreids,coreids)],cmap="coolwarm",vmin=-1,vmax=1)
        ax.set_xticks(range(12),CORE,rotation=60,ha="right",fontsize=8);ax.set_yticks(range(12),CORE,fontsize=8);ax.set_title(title)
    fig.suptitle("同步調整 U′ = U @ inv(A).T：全部 logits 保持原值，cosine 會改變")
    fig.subplots_adjust(left=.09,right=.86,bottom=.2,top=.82,wspace=.32)
    cax=fig.add_axes([.89,.22,.018,.55]);fig.colorbar(im,cax=cax,label="cosine",ticks=[-1,-.5,0,.5,1])
    save("08-coordinate-invariance",fig)
    f=d["counts"]/d["counts"].sum();q=f**.75;q=q/q.sum();order=np.argsort(-f)
    fig,ax=plt.subplots(figsize=(11,4))
    ax.plot(f[order],"o-",label="unigram q 正比於 f");ax.plot(q[order],"o-",label="q 正比於 f^0.75")
    ax.set_xticks(range(len(order)),[d["vocab"][i] for i in order],rotation=90,fontsize=8)
    ax.set(title="把頻率提高到 0.75 次方：高頻詞與低頻詞的抽樣差距縮小",ylabel="每次負採樣機率");ax.legend()
    save("09-noise-distribution",fig)
    a=m["alignment"];source=np.array(a["source"]);target=np.array(a["target"]);aligned=np.array(a["aligned"])
    anchors=np.array(a["anchors"]);held=np.array(a["held_out"])
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    for ax,p,title in zip(axes,[source,aligned],["對齊前","用 6 個已知對照詞估計旋轉後"]):
        ax.scatter(target[:,0],target[:,1],marker="x",s=60,color="#b34b3c",label="目標語言（合成）")
        ax.scatter(p[anchors,0],p[anchors,1],color="#206f9e",label="來源：對齊用 6 詞")
        ax.scatter(p[held,0],p[held,1],facecolors="none",edgecolors="#206f9e",s=60,label="來源：保留 6 詞")
        for i,w in enumerate(CORE):
            ax.plot([p[i,0],target[i,0]],[p[i,1],target[i,1]],color="#b7c2c8",lw=.7);ax.annotate(w,target[i],fontsize=8)
        ax.set_title(title);ax.set_aspect("equal",adjustable="datalim");ax.legend(fontsize=8)
    fig.tight_layout();save("10-bilingual-alignment",fig)
    a=m["analogy"];points=np.array(a["points"]);fig,ax=plt.subplots(figsize=(8,5))
    ax.scatter(points[:,0],points[:,1],s=50)
    for xy,name in zip(points,a["names"]):ax.annotate(name,xy,xytext=(5,5),textcoords="offset points")
    ax.annotate("",xy=points[1],xytext=points[0],arrowprops=dict(arrowstyle="->",color="#bb493a",lw=2))
    ax.annotate("",xy=points[3],xytext=points[2],arrowprops=dict(arrowstyle="->",color="#bb493a",lw=2))
    ax.set(xlim=(.3,4.6),ylim=(.5,3.6),title="手算座標：Berlin - Rome + Italy = Germany\n箭頭表示首都 → 國家的位移",xlabel="手設維度 1",ylabel="手設維度 2")
    save("11-analogy-arithmetic",fig)
    a=m["order"];fig,axes=plt.subplots(1,2,figsize=(11,3.5))
    arr=np.array([a["sum1"],a["sum2"]]);axes[0].imshow(arr,cmap="Blues",vmin=-1,vmax=1)
    arr2=np.array([a["concat1"],a["concat2"]]);axes[1].imshow(arr2,cmap="coolwarm",vmin=-1,vmax=1)
    for ax,arr,title in zip(axes,[arr,arr2],["加總後完全相同","接起來：三個詞仍各自佔一格"]):
        for i in range(2):
            for j in range(arr.shape[1]):ax.text(j,i,f"{arr[i,j]:g}",ha="center",va="center")
        ax.set_yticks([0,1],["白血球 攻擊 病菌","病菌 攻擊 白血球"]);ax.set_xticks(range(arr.shape[1]));ax.set_title(title)
    fig.tight_layout();save("12-order-collision",fig)
    w=trained["glove-17"]["weights"];x=d["weighted"];ii,jj=np.nonzero(x)
    target=np.log(x[ii,jj]);pred=(w["E"][ii]*w["U"][jj]).sum(1)+w["b"][ii]+w["c"][jj]
    fig,ax=plt.subplots(figsize=(7,5));ax.scatter(target,pred,alpha=.35,s=20)
    low=min(target.min(),pred.min());high=max(target.max(),pred.max());ax.plot([low,high],[low,high],color="#b84b3e")
    ax.set(xlabel="log 距離加權共現次數",ylabel="E·U + 輸入偏置 + 輸出偏置",title=f"GloVe 實際擬合：{len(ii)} 個有共現的詞對")
    save("13-glove-fit",fig)
    return files

def run(steps=900,make_plots=True):
    OUT.mkdir(parents=True,exist_ok=True);d=make_data()
    (OUT/"corpus.json").write_text(json.dumps(d["sentences"],ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(OUT/"data.npz",counts=d["counts"],centers=d["centers"],contexts=d["contexts"],masks=d["masks"],pairs=d["pairs"],weighted=d["weighted"],raw=d["raw"])
    trained={};started=time.perf_counter()
    for kind in KINDS:
        for seed in SEEDS:
            fit=fit_model(kind,d,seed=seed,steps=steps)
            np.savez_compressed(OUT/f"{kind}-{seed}.npz",**fit["weights"])
            trained[f"{kind}-{seed}"]=fit
            print(json.dumps({"model":kind,"seed":seed,"loss":fit["curve"][-1][1],"core_top3":fit["final"]["core_top3_same_group_fraction"]},ensure_ascii=False),flush=True)
    m=mechanisms(d,trained)
    figures=plots(d,trained,m) if make_plots else []
    result=dict(title="Word Embedding 2016 — executable teaching experiments",
      corpus=dict(sentences=len(d["sentences"]),unique_sentences=len({tuple(s) for s in d["sentences"]}),
        tokens=int(d["counts"].sum()),vocabulary=d["vocab"],vocabulary_size=len(d["vocab"]),
        cbow_examples=len(d["centers"]),skipgram_pairs=len(d["pairs"]),window_radius=2,
        weighted_nonzero_pairs=int(np.count_nonzero(d["weighted"])),class_labels_used_in_loss=False,
        core_words=CORE,groups=GROUPS,evaluation="within-training-corpus neighborhood diagnostic; no held-out natural-language benchmark"),
      setup=dict(seeds=SEEDS,steps_per_model=steps,model_count=len(trained),total_updates=steps*len(trained),
        dimension=8,optimizer="Adam",learning_rate=.035,precision="float64",device="CPU",threads=2,
        negative_k=5,negative_power=.75,negative_positive_collisions="allowed; draws independent with replacement",
        negative_curve="exact expectation over q, normalized per observed positive pair",
        softmax_curve="mean cross entropy over the complete teaching corpus",
        glove_curve="mean of f(X)*(E.U+b+c-log X)^2 over nonzero X; xmax=100, alpha=.75; X distance weighted by 1/d",
        embedding_for_neighbors={"cbow":"E","skipgram":"E","sgns":"E","glove":"E+U"},
        versions={"numpy":np.__version__,"torch":torch.__version__}),
      models={key:{k:v for k,v in fit.items() if k!="weights"} for key,fit in trained.items()},
      mechanisms=m,figures=figures,elapsed_seconds=time.perf_counter()-started)
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,default=serial),encoding="utf-8")
    print(json.dumps({"status":"completed","output":str(OUT),"figures":len(figures),"updates":steps*len(trained),"elapsed":result["elapsed_seconds"]},ensure_ascii=False),flush=True)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--steps",type=int,default=900);p.add_argument("--no-plots",action="store_true");a=p.parse_args()
    run(a.steps,not a.no_plots)
