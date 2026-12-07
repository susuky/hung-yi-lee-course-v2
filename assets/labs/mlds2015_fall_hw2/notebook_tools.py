"""Full-value tables and figures for the HW2 notebook; reads any run directory."""
from pathlib import Path
import json, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.ticker import MaxNLocator
from IPython.display import display, HTML, Image
from PIL import Image as PILImage

ORDER=("Wx","Wh","bh","Wo","bo")
COLORS=["#126782","#e07a35","#6e55a3","#28845c","#c35265","#787d84"]
plt.rcParams.update({"font.size":10,"axes.titlesize":12,"axes.labelsize":10,
                     "figure.facecolor":"white","savefig.facecolor":"white"})

def load(path):return json.loads(Path(path).read_text(encoding="utf8"))
def write(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")

def leaf_rows(value,path=""):
    if isinstance(value,np.ndarray):value=value.tolist()
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,dict):
        for k,v in value.items():yield from leaf_rows(v,(path+"."+str(k)).strip("."))
    elif isinstance(value,(list,tuple)):
        if not value:yield {"field":path,"value":"[]"}
        for i,v in enumerate(value):yield from leaf_rows(v,path+"["+str(i)+"]")
    else:
        # Store the full decimal representation as a string, including exact integers.
        yield {"field":path,"value":json.dumps(value,ensure_ascii=False) if value is not None else "null"}

def full_table(value,path,title=None):
    frame=value.copy() if isinstance(value,pd.DataFrame) else pd.DataFrame(list(leaf_rows(value)))
    for k in frame.columns:
        frame[k]=frame[k].map(lambda v:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v)
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(p,index=False,float_format="%.17g")
    html=frame.to_html(index=False,max_rows=None,max_cols=None,float_format=lambda x:format(x,".17g"),escape=True)
    p.with_suffix(".html").write_text(html,encoding="utf8")
    if title:display(HTML("<h4>"+title+"</h4>"))
    display(HTML(html))
    return frame

def show_group(result,number,out):
    g=result["groups"][number-1];root=Path(out)/"tables"
    for side,label in [("inputs","完整輸入"),("outputs","中間值與結果")]:
        full_table(g[side],root/("%02d-%s-%s.csv"%(number,g["id"],side)),label)

def flatp(p):return np.concatenate([np.asarray(p[k]).reshape(-1) for k in ORDER])
def coordinate_labels(shapes):
    return [k+"["+",".join(map(str,idx))+"]" for k in ORDER for idx in np.ndindex(tuple(shapes[k]))]

def heat(ax,A,title,rows=None,cols=None,limit=None,prob=False,annotate=True):
    A=np.asarray(A,float);A=A.reshape(1,-1) if A.ndim==1 else A
    if prob:lo,hi,cm=0,1,"Blues"
    else:
        v=limit if limit is not None else max(float(np.max(abs(A))),1e-12)
        lo,hi,cm=-v,v,"RdBu_r"
    im=ax.imshow(A,aspect="auto",cmap=cm,vmin=lo,vmax=hi,interpolation="nearest")
    ax.set_title(title,pad=10)
    ax.set_yticks(range(A.shape[0]),rows if rows is not None else range(A.shape[0]))
    if A.shape[1]<=22:ax.set_xticks(range(A.shape[1]),cols if cols is not None else range(A.shape[1]),rotation=45 if cols is not None else 0,ha="right" if cols is not None else "center")
    else:ax.set_xticks(np.arange(0,A.shape[1],max(1,A.shape[1]//12)))
    if annotate and A.size<=80:
        for (i,j),x in np.ndenumerate(A):
            ax.text(j,i,format(x,".3g"),ha="center",va="center",fontsize=9,
                    bbox={"facecolor":"white","edgecolor":"none","alpha":.78,"pad":.8})
    return im

def finish(fig,out,name,caption,groups,section,manifest):
    fig.set_constrained_layout(True)
    path=Path(out)/"figures"/(name+".png");path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150);plt.close(fig)
    with PILImage.open(path) as im:size=list(im.size)
    item=dict(filename=path.name,path=str(path.as_posix()),caption=caption,groups=groups,section=section,width=size[0],height=size[1])
    manifest.append(item);return item

def fixed_figures(result,out):
    g={x["number"]:x["outputs"] for x in result["groups"]};inp={x["number"]:x["inputs"] for x in result["groups"]}
    m=[]
    fig,axs=plt.subplots(1,2,figsize=(12,3.6))
    scaling_limit=max(float(np.max(np.abs(g[3][k]))) for k in ["train","validation"])
    heat(axs[0],g[3]["train"],"Training: fitted scaling",cols=["x0","x1","x2"],limit=scaling_limit)
    heat(axs[1],g[3]["validation"],"Validation: reuse training statistics",cols=["x0","x1","x2"],limit=scaling_limit)
    finish(fig,out,"01-training-scaling","均值與母體標準差都來自訓練資料；常數欄的scale設1。兩圖共用色階。",[3],"fit-scaling-on-training",m)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    heat(axs[0],np.array(g[5]["hidden"])[0],"Hidden states",rows=["t0","t1","t2"])
    heat(axs[1],np.array(g[5]["probabilities"])[0],"Output probabilities",rows=["t0","t1","t2"],cols=inp[5]["classes"],prob=True)
    finish(fig,out,"02-three-frame-forward","每個時刻更新hidden，再對該時刻輸出softmax機率；三格使用同一組參數。",[5],"all-forward-intermediates",m)
    fig,axs=plt.subplots(1,3,figsize=(13,3.5))
    for ax,key in zip(axs,["sum","frames","utterances"]):
        heat(ax,g[6][key]["weights"],key+"; CE="+format(g[6][key]["cross_entropy"],".6g"),prob=True)
        ax.set_xlabel("time");ax.set_ylabel("utterance")
    finish(fig,out,"03-loss-denominators","長短兩句共五個有效frame。sum、全frame平均、每句先平均使用不同權重；padding權重為0。",[6],"two-lengths-three-reductions",m)
    mats=[np.array(g[8][k])[0] for k in ["hidden_direct","hidden_future","hidden_total"]];lim=max(np.max(abs(x)) for x in mats)
    fig,axs=plt.subplots(1,3,figsize=(12,3.5))
    for ax,A,name in zip(axs,mats,["Current output","Future recurrence","Their sum"]):heat(ax,A,name,limit=lim)
    finish(fig,out,"04-current-and-future","hidden先加上當刻輸出與未來時刻的兩路梯度，再乘activation導數；三圖共用色階。",[7,8],"hidden-direct-and-future",m)
    fig,ax=plt.subplots(figsize=(12,4));x=np.arange(len(flatp(g[8]["full_gradients"])))
    for dx,vals,label,color in [(-.25,flatp(g[8]["full_gradients"]),"Full",COLORS[0]),(0,flatp(g[9]["truncated_gradients"]),"Chunk 2",COLORS[1]),(.25,flatp(g[8]["local_only_gradients"]),"Only current",COLORS[2])]:
        ax.bar(x+dx,vals,.24,label=label,color=color)
    ax.axhline(0,color="#333",lw=.7);ax.set_xticks(x,coordinate_labels({k:np.shape(v) for k,v in inp[5]["parameters"].items()}),rotation=65,ha="right");ax.legend();ax.set_ylabel("Gradient")
    finish(fig,out,"05-bptt-all-parameters","完整、每兩步截斷、只留當刻的梯度並列。三者前傳相同，Wh與較早時刻的梯度會改變。",[8,9],"truncated-bptt-boundary",m)
    fig,axs=plt.subplots(1,3,figsize=(12,3.4))
    for ax,key,title in zip(axs,["second_reset","second_carry","second_probability_difference"],["New utterance: h0=0","Carry previous hidden","Carry minus reset"]):
        A=np.array(g[10][key]["probabilities"])[0] if isinstance(g[10][key],dict) else np.array(g[10][key])[0]
        heat(ax,A,title,prob=key!="second_probability_difference")
    finish(fig,out,"06-utterance-reset","第二句使用自己的初態；若帶入第一句尾端hidden，第二句機率會改變。",[10],"reset-hidden-at-boundary",m)
    fig,axs=plt.subplots(1,3,figsize=(13,3.6))
    heat(axs[0],inp[11]["mask"],"Valid-frame mask",prob=True)
    h=np.array(g[11]["hidden"]);dx=np.array(g[11]["input_gradient"])
    labels=["b%d / t%d"%(b,t) for b in range(h.shape[0]) for t in range(h.shape[1])]
    heat(axs[1],h.reshape(-1,h.shape[-1]),"Hidden: utterance then time",rows=labels)
    heat(axs[2],dx.reshape(-1,dx.shape[-1]),"Input gradients: padding is zero",rows=labels)
    finish(fig,out,"07-padding-mask","遮罩同時控制hidden更新和loss。補值99不進入有效輸出，padding的輸入梯度為0。",[11],"padding-backward-identity",m)
    fig,axs=plt.subplots(1,3,figsize=(13,3.6))
    f=np.array(g[12]["forward"]["hidden"])[0];b=np.array(g[12]["backward_aligned"])[0]
    hidden_limit=max(float(np.max(abs(f))),float(np.max(abs(b))))
    heat(axs[0],f,"Forward hidden",limit=hidden_limit);heat(axs[1],b,"Backward hidden aligned to original time",limit=hidden_limit)
    heat(axs[2],np.array(g[12]["probabilities"])[0],"Bidirectional probabilities",prob=True)
    finish(fig,out,"08-bidirectional-alignment","反向支路先處理倒序輸入，再翻回原時刻；同一frame的正反向hidden一起送入輸出層。兩個hidden圖共用色階。",[12],"align-backward-states",m)
    fig,ax=plt.subplots(figsize=(11,4))
    for k,label,color in [("original_flat","Original",COLORS[0]),("global_flat","Global norm",COLORS[1]),("elementwise_flat","Elementwise",COLORS[2])]:
        ax.plot(g[14][k],marker="o",ms=3,label=label,color=color)
    ax.set_xlabel("Parameter coordinate");ax.set_ylabel("Gradient");ax.legend();ax.axhline(0,color="#444",lw=.6)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    finish(fig,out,"09-clipping","global clipping整個向量乘同一比例；逐格clipping只截過門檻的座標。",[14],"global-and-elementwise-clipping",m)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for step in g[15]["steps"]:
        axs[0].plot(flatp(step["accumulator_after"]),marker=".",label="Step "+str(step["step"]))
        axs[1].plot(flatp(step["displacement"]),marker=".",label="Step "+str(step["step"]))
    axs[0].set_title("RMSProp squared-gradient state");axs[1].set_title("Amount subtracted from parameters")
    for ax in axs:
        ax.set_xlabel("Parameter coordinate");ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axs[0].legend()
    finish(fig,out,"10-rmsprop-state","第二次更新沿用第一次平方梯度累積；實際扣除量取決於當步梯度與保存狀態。",[15,16],"rmsprop-state-and-denominator",m)
    fig,ax=plt.subplots(figsize=(10,3.6))
    for c in g[17]["cases"]:ax.plot(np.array(c["hidden_gradient"]).reshape(-1),marker="o",label="Wh="+str(c["recurrent_weight"]))
    ax.set_xlabel("Time");ax.set_ylabel("Hidden gradient");ax.legend()
    finish(fig,out,"11-gradient-chain","沿時間往前傳時，每一步再乘Wh與activation導數；這個零hidden例可直接看Wh的連乘。",[17],"eight-step-gradient-chain",m)
    fig,axs=plt.subplots(1,2,figsize=(10,3.6))
    heat(axs[0],g[18]["probabilities"],"Stable probabilities",prob=True);heat(axs[1],g[18]["sum_loss_gradient"],"Softmax CE gradients")
    finish(fig,out,"12-stable-softmax","先減去每列最大logit，再取指數。完全同分時，argmax取第一個類別。",[18],"stable-softmax-and-first-tie",m)
    fig,ax=plt.subplots(figsize=(7,5));A=np.array(g[20]["table"])
    im=ax.imshow(A,cmap="Blues",aspect="equal")
    for (i,j),v in np.ndenumerate(A):ax.text(j,i,str(v),ha="center",va="center",bbox=dict(facecolor="white",alpha=.7,edgecolor="none",pad=.7))
    ax.set_xticks(range(A.shape[1]),["∅"]+list(inp[20]["hypothesis"]));ax.set_yticks(range(A.shape[0]),["∅"]+list(inp[20]["reference"]))
    ax.set_xlabel("Hypothesis prefix");ax.set_ylabel("Reference prefix");ax.set_title("Levenshtein dynamic program")
    finish(fig,out,"13-edit-distance","每格比較替換、刪除、插入三條來源，右下角得到完整字串的最少編輯次數。",[20,21],"edit-distance-dynamic-program",m)
    fig,axs=plt.subplots(2,1,figsize=(12,5.4))
    labels=sorted({v for c in g[22]["cases"] for k in ["phones","smoothed_phones"] for v in c[k]})
    lookup={v:i for i,v in enumerate(labels)}
    for ax,c in zip(axs,g[22]["cases"]):
        a=np.array([[lookup[v] for v in c[k]] for k in ["phones","smoothed_phones"]])
        ax.imshow(a,cmap="Pastel1",vmin=0,vmax=max(1,len(labels)-1),aspect="auto")
        for (i,j),v in np.ndenumerate(a):ax.text(j,i,labels[v],ha="center",va="center")
        ax.set_yticks([0,1],["Before","After"]);ax.set_xticks(range(a.shape[1]));ax.set_title("Gold: "+" ".join(c["gold"])+" | edit distance "+str(c["distance_before"])+" → "+str(c["distance_after"]))
    finish(fig,out,"14-smoothing-tradeoff","同樣的多數決會修掉一個短暫雜訊，也會刪掉真實短音素；效果要用完整音素序列距離評估。",[19,22],"smoothing-success-and-failure",m)
    rows=inp[23]["candidates"];fig,axs=plt.subplots(1,2,figsize=(11,3.8))
    for ax,key in zip(axs,["mean_edit_distance","frame_cross_entropy"]):
        ax.plot([v["epoch"] for v in rows],[v[key] for v in rows],marker="o",color=COLORS[0])
        best=g[23]["selected"];ax.scatter([best["epoch"]],[best[key]],s=120,facecolors="none",edgecolors=COLORS[1],linewidths=2,label="Selected by edit distance")
        ax.set_title(key);ax.set_xlabel("Epoch");ax.legend(fontsize=8)
    finish(fig,out,"15-validation-selection","先以validation平均編輯距離選checkpoint，同分再比frame CE與較早epoch。兩種指標各自最低點可不同。",[23],"validation-selects-edit-distance",m)
    write(Path(out)/"fixed-figure-manifest.json",{"figures":m})
    return m

def show_images(manifest,names=None):
    selected=manifest if names is None else [m for m in manifest if m["filename"] in names]
    for item in selected:
        display(Image(filename=item["path"]))
        display(HTML("<p>"+item["caption"]+"</p>"))

def training_tables(training_dir,out):
    td=Path(training_dir);r=load(td/"results.json");root=Path(out)/"tables"
    rows=[]
    for model in r["models"]:
        for stage,splits in model["stages"].items():
            for split,v in splits.items():rows.append(dict(model=model["model"],family=model["family"],learning_rate=model["learning_rate"],best_epoch=model["best_epoch"],stage=stage,split=split,**v))
    metrics=pd.DataFrame(rows);full_table(metrics,root/"training-all-stage-metrics.csv","全部模型／階段／split")
    history=[]
    for model in r["models"]:
        for v in load(td/model["model"]/"history.json"):
            history.append(dict(model=model["model"],epoch=v["epoch"],updates=v["updates"],best_epoch_so_far=v["best_epoch_so_far"],
                **{"train_"+k:x for k,x in v["train"].items()},**{"validation_"+k:x for k,x in v["validation"].items()}))
    full_table(pd.DataFrame(history),root/"training-all-checkpoints.csv","每個checkpoint的train與validation")
    full_table(r["selected_models"],root/"training-selected-models.csv","各family依validation選出的模型")
    full_table(r["postprocessing"],root/"training-postprocessing.csv","平滑版本的validation比較與完整結果")
    return r

def trace_tables(training_dir,out,model_name,parameter="Wx",coordinate=0,step=0):
    td=Path(training_dir);r=load(td/model_name/"results.json");labels=coordinate_labels(r["parameter_shapes"])
    offset=sum(np.prod(r["parameter_shapes"][k]) for k in ORDER[:ORDER.index(parameter)])+coordinate
    with np.load(td/model_name/"trace.npz") as z:
        n=len(z["step"]);step=min(step,n-1)
        a=pd.DataFrame({"coordinate":labels,**{k:z[k][step] for k in ["before","raw_gradients","clipped_gradients","rms_before","rms_after","after"]}})
        b=pd.DataFrame({"step":z["step"],"epoch":z["epoch"],**{k:z[k][:,offset] for k in ["before","raw_gradients","clipped_gradients","rms_before","rms_after","after"]},"gradient_norm":z["gradient_norm"],"clip_scale":z["clip_scale"],"objective":z["objective"]})
        batches=pd.DataFrame({"step":z["step"],"epoch":z["epoch"],"utterance_indices":[list(map(int,v)) for v in z["batch_indices"]]})
    root=Path(out)/"tables"
    full_table(a,root/"training-selected-update-all-coordinates.csv","指定更新的全部參數、梯度和RMSProp狀態")
    full_table(b,root/"training-selected-coordinate-all-updates.csv",labels[offset]+"的全部保存更新")
    full_table(batches,root/"training-all-batches.csv","每次更新使用的utterance索引")
    return a,b

def probe_tables(training_dir,out,model_name,split="noisy",index=1):
    td=Path(training_dir);path=td/model_name/"probes"/("%s-%d.npz"%(split,index))
    with np.load(path) as z:data={k:z[k] for k in z.files}
    full_table(data,Path(out)/"tables"/"training-selected-probe.csv","指定句子的前傳、BPTT與全部參數梯度")
    return data

def prediction_tables(training_dir,out):
    td=Path(training_dir);r=load(td/"results.json");rows=[]
    for model in r["selected_models"]:
        family=model["family"]
        for split in ["test","long","noisy"]:
            p=td/(family+"-"+split+"-predictions.json")
            if p.exists():
                rows.extend(dict(family=family,split=split,**v) for v in load(p))
    full_table(pd.DataFrame(rows),Path(out)/"tables"/"training-every-selected-prediction.csv","各family所有test／long／noisy逐句預測")
    return rows

def phone_strip(ax,ids,title,classes):
    ids=np.asarray(ids,int).reshape(1,-1)
    colors=plt.get_cmap("hsv")(np.linspace(0,1,len(classes),endpoint=False))
    active_colors={"aa":"#1f77b4","ae":"#ff7f0e","b":"#2ca02c","d":"#9467bd","sil":"#bdbdbd"}
    for name,color in active_colors.items():
        if name in classes:colors[classes.index(name)]=to_rgba(color)
    cmap=ListedColormap(colors)
    ax.imshow(ids,aspect="auto",cmap=cmap,vmin=0,vmax=len(classes)-1)
    for j,k in enumerate(ids[0]):
        ax.text(j,0,classes[k],ha="center",va="center",fontsize=8,
                bbox=dict(facecolor="white",alpha=.8,edgecolor="none",pad=.5))
    ax.set_yticks([]);ax.set_title(title,loc="left",fontsize=10)
    ax.set_xticks(np.arange(0,ids.shape[1],max(1,ids.shape[1]//12)));ax.set_xlabel("Frame index")

def training_figures(training_dir,out,probe_index=1):
    td=Path(training_dir);r=load(td/"results.json");m=[]
    selected=r["selected_models"];models=r["models"]
    classes=[v["phone"] for v in load(Path(__file__).parent/"data.json")["phone_map"]]
    names={v["family"]:v["model"] for v in selected};families=list(names)
    fig,axs=plt.subplots(len(models),2,figsize=(12,3*len(models)),squeeze=False)
    ce_max=max(h[s]["frame_cross_entropy"] for mo in models for h in load(td/mo["model"]/"history.json") for s in ["train","validation"])
    ed_max=max(h["validation"]["mean_edit_distance"] for mo in models for h in load(td/mo["model"]/"history.json"))
    for i,mo in enumerate(models):
        hs=load(td/mo["model"]/"history.json");epochs=[h["epoch"] for h in hs];b=next(h for h in hs if h["epoch"]==mo["best_epoch"])
        for s,col in [("train",COLORS[0]),("validation",COLORS[1])]:axs[i,0].plot(epochs,[h[s]["frame_cross_entropy"] for h in hs],label=s,color=col)
        axs[i,0].scatter([b["epoch"]],[b["validation"]["frame_cross_entropy"]],s=65,facecolors="none",edgecolors="#171717",zorder=5,clip_on=False)
        axs[i,1].plot(epochs,[h["validation"]["mean_edit_distance"] for h in hs],color=COLORS[2])
        axs[i,1].scatter([b["epoch"]],[b["validation"]["mean_edit_distance"]],s=65,facecolors="none",edgecolors="#171717",zorder=5,clip_on=False)
        axs[i,0].set_ylim(0,ce_max*1.05);axs[i,1].set_ylim(0,ed_max*1.05)
        axs[i,0].set_title(mo["model"]+" | frame CE");axs[i,1].set_title("Validation mean edit distance")
        axs[i,0].legend();axs[i,0].set_xlabel("Epoch");axs[i,1].set_xlabel("Epoch")
    finish(fig,out,"101-training-curves","各候選使用相同epoch順序，空心圓標validation平均編輯距離、frame CE與epoch依序比較所選的狀態；兩欄分別共用y軸。",[],"all-training-checkpoints",m)
    splits=["train","validation","test","long","noisy"];fig,axs=plt.subplots(1,2,figsize=(13,4.4));x=np.arange(len(splits))
    width=.8/len(selected)
    for i,mo in enumerate(selected):
        xx=x+(i-(len(selected)-1)/2)*width
        vals=[mo["evaluation"][s]["mean_edit_distance"] for s in splits];acc=[mo["evaluation"][s]["frame_accuracy"] for s in splits]
        axs[0].bar(xx,vals,width,label=mo["family"],color=COLORS[i]);axs[1].bar(xx,acc,width,label=mo["family"],color=COLORS[i])
    axs[0].set_ylabel("Edits per utterance");axs[1].set_ylabel("Frame accuracy");axs[1].set_ylim(0,1.05)
    for ax in axs:
        ax.set_xticks(x,splits);ax.legend(fontsize=8,ncol=len(selected),loc="lower center",bbox_to_anchor=(.5,1.01))
    finish(fig,out,"102-five-split-results","各family先用validation選學習率與checkpoint，再讀五個split；左圖每句編輯數、右圖逐frame正確率。",[],"selected-model-test-results",m)
    # A paired source utterance, with every class label written inside its frame.
    with np.load(td/"data/test.npz") as z:X=z["X"][0,:int(z["lengths"][0])];gold=z["y"][0,:len(X)]
    fig,axs=plt.subplots(len(selected)+2,1,figsize=(15,2.2*(len(selected)+2)))
    active=[0,1,7,10,37];other=[j for j in range(48) if j not in active]
    inp=np.vstack([X[:,active].T,X[:,other].sum(1)])
    heat(axs[0],inp,"Test utterance 0: input posteriorgram",rows=[classes[k] for k in active]+["other 43"],prob=True,annotate=False)
    phone_strip(axs[1],gold,"Gold",classes)
    for ax,mo in zip(axs[2:],selected):
        with np.load(td/mo["model"]/"stages/best-test.npz") as z:pred=z["predictions"][0,:len(X)]
        phone_strip(ax,pred,mo["family"]+" | epoch "+str(mo["best_epoch"]),classes)
    finish(fig,out,"103-same-test-utterance","同一個test 0輸入與各模型逐frame結果。上排把其餘43類的輸入機率加總為一列，完整48欄保留於資料表。",[],"first-utterance-every-frame",m)
    fig,axs=plt.subplots(len(selected)+2,2,figsize=(16,2.3*(len(selected)+2)),squeeze=False)
    for col,split in enumerate(["test","noisy"]):
        with np.load(td/("data/"+split+".npz")) as z:
            i=min(probe_index,len(z["lengths"])-1);n=int(z["lengths"][i]);X=z["X"][i,:n];gold=z["y"][i,:n]
        inp=np.vstack([X[:,active].T,X[:,other].sum(1)])
        heat(axs[0,col],inp,split+" utterance "+str(i),rows=[classes[k] for k in active]+["other 43"],prob=True,annotate=False)
        phone_strip(axs[1,col],gold,"Gold",classes)
        for row,mo in enumerate(selected,2):
            with np.load(td/mo["model"]/("stages/best-"+split+".npz")) as z:pred=z["predictions"][i,:n]
            phone_strip(axs[row,col],pred,mo["family"],classes)
    finish(fig,out,"104-paired-noisy-utterance","相同音素與分段長度的clean／noisy配對逐frame比較；noisy只改線索強度及觀測雜訊。",[],"paired-noisy-failure",m)
    main=names.get("rnn_full",selected[0]["model"]);items=[]
    for split in ["test","noisy"]:
        with np.load(td/main/"probes"/("%s-%d.npz"%(split,probe_index))) as z:
            items.append([z[k][0] for k in ["hidden_direct","hidden_future","hidden_delta"]])
    limit=max(float(np.max(abs(a))) for row in items for a in row)
    fig,axs=plt.subplots(2,3,figsize=(15,7))
    for row,split in enumerate(["test","noisy"]):
        for col,title in enumerate(["Current-output gradient","Future gradient","Preactivation gradient"]):
            im=heat(axs[row,col],items[row][col],split+" | "+title,limit=limit,annotate=False)
            axs[row,col].set_ylabel("Frame");axs[row,col].set_xlabel("Hidden unit")
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.8)
    finish(fig,out,"105-paired-hidden-gradients","同一組權重下，clean與noisy兩句的當刻、未來及preactivation梯度共用色階；所有值來自保存探針。",[],"trained-hidden-gradient-probe",m)
    with np.load(td/main/"trace.npz") as z:
        steps=z["step"];before=z["before"][:,0];after=z["after"][:,0];grad=z["raw_gradients"][:,0];cg=z["clipped_gradients"][:,0];rms=z["rms_after"][:,0]
        first_grad=z["raw_gradients"][0];first_move=z["after"][0]-z["before"][0]
    fig,axs=plt.subplots(3,1,figsize=(11,8))
    axs[0].plot(steps,before,label="Before",color=COLORS[0]);axs[0].plot(steps,after,label="After",color=COLORS[1]);axs[0].legend();axs[0].set_ylabel("Wx[0,0]")
    axs[1].plot(steps,grad,label="Raw",color=COLORS[0]);axs[1].plot(steps,cg,label="Clipped",color=COLORS[1]);axs[1].legend();axs[1].set_ylabel("Gradient")
    axs[2].plot(steps,rms,color=COLORS[2]);axs[2].set_ylabel("RMSProp v");axs[2].set_xlabel("Saved update")
    finish(fig,out,"106-all-updates-one-coordinate","選中完整RNN的Wx[0,0]每一次更新，並列參數、梯度與RMSProp累積值；表格可改參數座標。",[],"saved-training-layout",m)
    fig,axs=plt.subplots(2,1,figsize=(13,6))
    axs[0].plot(first_grad,lw=.9,color=COLORS[0]);axs[0].set_ylabel("Raw gradient")
    axs[1].plot(first_move,lw=.9,color=COLORS[1]);axs[1].set_ylabel("After minus before");axs[1].set_xlabel("Parameter coordinate: Wx / Wh / bh / Wo / bo")
    fig.suptitle(main+" | first update: all "+str(len(first_grad))+" coordinates")
    finish(fig,out,"107-first-update-all-parameters","第一次實際mini-batch的所有參數梯度與位移，順序為Wx、Wh、bh、Wo、bo；完整逐格數值列於表格。",[],"first-training-update-all-parameters",m)
    fig,ax=plt.subplots(figsize=(10,4));width=.8/len(selected)
    for i,mo in enumerate(selected):
        v=load(td/(mo["family"]+"-postprocessing.json"))
        ax.bar(np.arange(3)+(i-(len(selected)-1)/2)*width,[s["mean_edit_distance"] for s in v["validation_scores"]],width,label=mo["family"],color=COLORS[i])
    ax.set_xticks(range(3),["Raw","3-frame / >=2 votes","5-frame / >=3 votes"])
    ax.set_ylabel("Validation edits per utterance");ax.legend(loc="lower center",bbox_to_anchor=(.5,1.02),ncol=3)
    finish(fig,out,"108-validation-postprocessing","平滑設定只比較validation平均距離；同分依raw、3frame、5frame的列出順序選擇。",[],"choose-postprocessing",m)
    fig,axs=plt.subplots(1,3,figsize=(14,4.4),squeeze=False,sharey=True)
    for ax,split in zip(axs[0],["test","long","noisy"]):
        xs=np.arange(len(selected));bottom=np.zeros(len(selected))
        for key,color in zip(["substitutions","deletions","insertions"],[COLORS[2],COLORS[1],COLORS[0]]):
            vals=[sum(v[key] for v in load(td/(mo["family"]+"-"+split+"-predictions.json"))) for mo in selected]
            ax.bar(xs,vals,bottom=bottom,label=key,color=color);bottom+=vals
        ax.set_xticks(xs,[mo["family"] for mo in selected],rotation=20,ha="right");ax.set_title(split);ax.set_ylabel("Total phone edits")
    common_top=1.08*max(1,max(sum(v["substitutions"]+v["deletions"]+v["insertions"] for v in load(td/(mo["family"]+"-"+split+"-predictions.json"))) for split in ["test","long","noisy"] for mo in selected))
    for ax in axs[0]:ax.set_ylim(0,common_top)
    axs[0,0].legend(fontsize=8,loc="lower center",bbox_to_anchor=(.5,1.10),ncol=3)
    finish(fig,out,"109-substitution-deletion-insertion","把完整句子的錯誤分成替換、刪除與插入；柱高是該split全部句子的編輯次數，三圖共用y軸。",[],"selected-model-test-results",m)
    write(Path(out)/"training-figure-manifest.json",{"figures":m})
    return m
