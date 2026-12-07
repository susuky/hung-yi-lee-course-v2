"""Figures drawn directly from the saved Sequence (1) training run."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from PIL import Image
from sequence_figures import heat,BLUE,ORANGE,TEAL,GRAY,RED
from notebook_examples import saved_probe,parameter_names
ROOT=Path(__file__).resolve().parents[3]
LAB=Path(__file__).resolve().parent
COLORS=[BLUE,ORANGE,TEAL,"#8870AD",RED]
SHORT={"pos-ewt-hmm":"HMM","pos-ewt-word-crf":"word CRF","pos-ewt-rich-crf":"rich CRF","pos-ewt-rich-perceptron":"avg. perceptron","pos-ewt-rich-ssvm":"rich SVM"}
def build_training_figures(training_dir=None,output_dir=None):
    base=Path(training_dir or LAB/"training");out=Path(output_dir or LAB/"training-figures");out.mkdir(parents=True,exist_ok=True)
    summary=json.loads((base/"results.json").read_text(encoding="utf-8"));models=summary["models"];manifest=[];tables={}
    pos=[m for m in models if m["dataset"]=="pos-ewt"]
    meta=json.loads((base/"dataset-pos-ewt.json").read_text(encoding="utf-8"));tags=meta["label_names"]
    def save(number,slug,fig,caption):
        fig.tight_layout(pad=1.5);p=out/f"{number:02d}-{slug}.png";fig.savefig(p,dpi=160,bbox_inches="tight");plt.close(fig)
        with Image.open(p) as im:w,h=im.size
        manifest.append(dict(number=number,id=slug,path=p.resolve().relative_to(ROOT).as_posix(),width=w,height=h,caption=caption,source=(base/"results.json").resolve().relative_to(ROOT).as_posix()))
    def table(name,rows):
        tables[name]=rows
        with (out/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else []);wr.writeheader();wr.writerows(rows)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5));rows=[]; ymax=0.
    for ax,dataset,alpha in zip(axes,["synthetic-a100","synthetic-a050","synthetic-a000"],[1,.5,0]):
        selected=[m for m in models if m["dataset"]==dataset];xx=np.arange(len(selected));metrics=[m["metrics"]["best"]["test"] for m in selected]
        vals=[v["pooled_token_error"]*100 for v in metrics];ymax=max(ymax,max(vals))
        ax.bar(xx,vals,color=COLORS[:4],width=.65);ax.set_xticks(xx,["HMM","CRF","avg.\nperceptron","SVM"]);ax.set_title(f"Lecture α = {alpha:g}");ax.set_ylabel("test token error (%)");ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
        for j,(m,v,y) in enumerate(zip(selected,metrics,vals)):
            ax.text(j,y+.3,f"{y:.2f}%\n{v['token_errors']}/{v['token_count']}",ha="center",va="bottom",fontsize=8)
            rows.append(dict(alpha_lecture=alpha,model=m["name"],**v))
    for ax in axes:ax.set_ylim(0,ymax*1.3)
    table("synthetic-test-metrics",rows)
    save(1,"synthetic-errors",fig,"三組合成資料共用生成參數與亂數，只改一階成分的 α。每組 test 有 192 句、2,880 個位置；各模型依 validation 選出保存版本，再計 test 錯誤。")
    fig,axes=plt.subplots(1,3,figsize=(15,4.8));rows=[]
    for ax,kind,denom,title in zip(axes,["token","known","unknown"],["token_count","known_count","unknown_count"],["All 1,592 tokens","997 in-vocabulary tokens","595 out-of-vocabulary tokens"]):
        vals=[]
        for j,m in enumerate(pos):
            v=m["metrics"]["best"]["test"];error=v[kind+"_errors"];n=v[denom];y=100*error/n;vals.append(y)
            ax.bar(j,y,width=.65,color=COLORS[j]);ax.text(j,y+.7,f"{y:.2f}%\n{error}/{n}",ha="center",va="bottom",fontsize=8)
            rows.append(dict(group=kind,model=m["name"],errors=error,count=n,error_percent=y))
        ax.set(title=title,ylabel="test token error (%)",ylim=(0,65));ax.set_xticks(range(5),["HMM","word\nCRF","rich\nCRF","avg.\npercep.","rich\nSVM"]);ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    table("pos-test-metrics",rows)
    save(2,"pos-known-unknown",fig,"全部詞、詞表內與詞表外分開計分，三圖共用百分比刻度。595 個詞表外位置都使用 UNK 字詞特徵；rich 模型另讀字尾、字首與其他輸入特徵。")
    def sample_table(ax,index,title):
        sample=meta["splits"]["test"]["sequences"][index];tokens=sample["tokens"];gold=sample["tags"];n=len(tokens);pred=[]
        with np.load(base/"dataset-pos-ewt.npz") as z:unknown=z["test__unknown"][index,:n].astype(bool)
        for m in pos:
            with np.load(base/m["directory"]/"stages.npz") as z:pred.append([tags[int(v)] for v in z["best__test__paths"][index,:n]])
        rows=[dict(index=j+1,token=tokens[j],out_of_vocabulary=bool(unknown[j]),gold=gold[j],**{SHORT[m["name"]]:pred[k][j] for k,m in enumerate(pos)}) for j in range(n)]
        table(f"pos-sentence-{index}",rows)
        headers=["token","gold"]+[SHORT[m["name"]]+f"\nerrors: {sum(a!=b for a,b in zip(pred[k],gold))}" for k,m in enumerate(pos)]
        cells=[[tokens[j]+("*" if unknown[j] else ""),gold[j]]+[p[j] for p in pred] for j in range(n)]
        col=[["#FFF2DB" if unknown[j] else "#F7F9FA","#E8EEF3"]+["#FCE4E5" if p[j]!=gold[j] else "#EDF5F3" for p in pred] for j in range(n)]
        ax.axis("off");ax.set_title(title,pad=16)
        tbl=ax.table(cellText=cells,colLabels=headers,cellColours=col,colColours=["#DDE6ED"]*7,colWidths=[.16,.12,.12,.13,.13,.18,.14],cellLoc="center",loc="center")
        tbl.auto_set_font_size(False);tbl.set_fontsize(9.5);tbl.scale(1,1.7)
        for cell in tbl.get_celld().values():cell.set_edgecolor("white")
        for j in range(7):tbl[0,j].set_height(tbl[0,j].get_height()*1.6)
    fig,ax=plt.subplots(figsize=(13,7.5));sample_table(ax,0,"Test sentence 0: I 've looked and looked, but can not find one anywhere!")
    save(3,"pos-sentence-zero",fig,"同一句的 gold 與五個保存模型並排；粉紅格為錯誤，* 為詞表外。兩個 looked 在 rich 模型中都改判 VERB；anywhere 的 gold 是 ADV，五者都判成 NOUN。")
    fig,axes=plt.subplots(2,1,figsize=(13,11),gridspec_kw={"height_ratios":[1,2.2]})
    sample_table(axes[0],1,"Test sentence 1: Room was amazing.")
    sample_table(axes[1],6,"Test sentence 6: Wendi has worked for them have a look at her blog.")
    save(4,"pos-two-more-sentences",fig,"test 1 中 SVM 把 Room 改判為 NOUN，但五者都把 amazing 判為 VERB。test 6 的 rich CRF 全句正確，SVM 則把 has 判為 VERB；完整原句與標籤保留在表中。")
    learned=[m for m in pos if m["kind"]!="hmm"]
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True);rows=[]
    for ax,m in zip(axes.ravel(),learned):
        records=json.loads((base/m["directory"]/"checkpoint-metrics.json").read_text(encoding="utf-8"))
        for split,col in [("train",BLUE),("valid",ORANGE)]:
            ax.plot([r["step"] for r in records],[100*r[split]["pooled_token_error"] for r in records],"o-",label=split,color=col,markersize=4)
            rows.extend(dict(model=m["name"],step=r["step"],split=split,**r[split]) for r in records)
        ax.axvline(m["best_step"],ls="--",color=GRAY,lw=1.2,label=f"selected step {m['best_step']}")
        ax.set(title=SHORT[m["name"]],xlabel="optimizer step",ylabel="pooled token error (%)",ylim=(0,100));ax.legend(frameon=False,fontsize=9);ax.grid(alpha=.18)
    table("pos-learning-curves",rows)
    save(5,"pos-learning-curves",fig,"四個模型都用保存的每十步 checkpoint 畫 train／validation。虛線標出 validation 選中的步數：word CRF 120、rich CRF 70、平均 perceptron 120、SVM 80。")
    rich=[m for m in pos if m["feature_key"]=="X_rich"]
    fig,axes=plt.subplots(3,3,figsize=(15,11));rows=[];traces={}
    for row,m in enumerate(rich):
        with np.load(base/m["directory"]/"trace.npz") as z:
            tr={k:z[k].copy() for k in ["w_before","gradient","w_after","objective","data_loss"]}
        traces[m["name"]]=tr;step=np.arange(1,len(tr["objective"])+1)
        norms=np.linalg.norm(tr["gradient"],axis=1);wnorm=np.linalg.norm(tr["w_after"],axis=1)
        for ax,values,title in zip(axes[row],[tr["objective"],norms,wnorm],["mini-batch objective","gradient norm","raw weight norm"]):
            ax.plot(step,values,color=COLORS[row+2],lw=1.2);ax.set(xlabel="optimizer step",title=SHORT[m["name"]]+": "+title);ax.grid(alpha=.18)
        axes[row,0].set_ylabel({"crf":"mean NLL + L2","perceptron":"mean score gap","ssvm":"mean hinge + L2"}[m["kind"]])
        if m["kind"]=="perceptron":
            with np.load(base/m["directory"]/"checkpoints.npz") as z:
                axes[row,2].plot(z["step"],np.linalg.norm(z["w"],axis=1),"--",color=GRAY,label="averaged weight norm")
            axes[row,2].legend(frameon=False,fontsize=8)
        rows.extend(dict(model=m["name"],step=int(s),objective=float(tr["objective"][j]),data_loss=float(tr["data_loss"][j]),gradient_norm=float(norms[j]),raw_weight_norm=float(wnorm[j])) for j,s in enumerate(step))
    table("pos-every-update",rows)
    save(6,"pos-update-trajectories",fig,"每一點對應一個實際 mini-batch 更新。左欄依各模型的目標定義畫 loss，中欄是梯度長度，右欄是更新後原始權重；perceptron 另加 checkpoint 的平均權重長度。")
    probes=[saved_probe(base,"pos-ewt-rich-crf",0,stage) for stage in ["initial","best"]]
    fig,axes=plt.subplots(1,2,figsize=(16,7),sharey=True);rows=[]
    for ax,p in zip(axes,probes):
        values=p["forward_backward"]["node_marginals"].T
        im=heat(ax,values,f"rich CRF: {p['stage']}; gold NLL = {p['nll']:.4f}",tags,p["tokens"],vmin=0,vmax=1)
        ax.tick_params(axis="x",labelrotation=50)
        ax.tick_params(axis="y",labelleft=True)
        fig.colorbar(im,ax=ax,shrink=.8)
        for t,token in enumerate(p["tokens"]):
            rows.extend(dict(stage=p["stage"],position=t+1,token=token,label=label,probability=float(values[k,t])) for k,label in enumerate(tags))
    table("pos-crf-sentence-zero-marginals",rows)
    save(7,"pos-crf-marginals",fig,"同一句 test 0 的 CRF 節點機率，左邊是全零初始權重，右邊是 validation 選出的第 70 步。每個位置都列出 17 個標籤，兩圖共用 0 到 1 色階。")
    p=probes[1];t=2;x=np.asarray(p["input_features"])[t];active=np.flatnonzero(x);k=len(tags);f=len(x)
    emission=np.asarray(p["w"])[:k*f].reshape(k,f)
    contribution=(emission[:,active]*x[active]).T;feat=[p["feature_names"][int(j)] for j in active]
    fig,axes=plt.subplots(2,1,figsize=(15,8),gridspec_kw={"height_ratios":[1.2,1]})
    bound=float(np.max(np.abs(contribution)))
    heat(axes[0],contribution,"First looked: contribution of each active input feature",feat,tags,cmap="RdBu_r",vmin=-bound,vmax=bound,fmt=".3f")
    u=np.asarray(p["unary"])[t];axes[1].bar(range(k),u,color=[TEAL if name=="VERB" else BLUE for name in tags])
    axes[1].set_xticks(range(k),tags);axes[1].set(title="Add the three contributions to obtain each unary score",ylabel="unary score");axes[1].axhline(0,color=GRAY,lw=.8);axes[1].grid(axis="y",alpha=.18);axes[1].set_axisbelow(True)
    for j,value in enumerate(u):axes[1].text(j,value+(.1 if value>=0 else -.1),f"{value:.2f}",ha="center",va="bottom" if value>=0 else "top",fontsize=8)
    span=float(np.ptp(u));axes[1].set_ylim(float(u.min())-.2*span,float(u.max())+.2*span)
    rows=[dict(feature=feat[a],label=label,feature_value=float(x[active[a]]),weight=float(emission[b,active[a]]),contribution=float(contribution[a,b]),unary=float(u[b])) for a in range(len(active)) for b,label in enumerate(tags)]
    table("pos-looked-feature-contributions",rows)
    save(8,"pos-looked-features",fig,"test 0 第一個 looked 啟用三個輸入特徵：word=<UNK>、suffix2=ed 與 bias。逐欄加總上圖就得到下圖 unary；完整 Viterbi 另加標籤轉移、起點與終點分數。")
    names=parameter_names(tags,meta["rich_features"]);chosen=set()
    for m in rich:
        g=traces[m["name"]]["gradient"][0]
        chosen.update(int(j) for j in np.argsort(-np.abs(g),kind="stable")[:4])
    chosen=sorted(chosen);grad=np.array([traces[m["name"]]["gradient"][0,chosen] for m in rich])
    change=np.array([(traces[m["name"]]["w_after"][0]-traces[m["name"]]["w_before"][0])[chosen] for m in rich])
    fig,axes=plt.subplots(2,1,figsize=(15,8));labels=[names[j] for j in chosen]
    for ax,values,title in zip(axes,[grad,change],["First update: gradient coordinates","First update: actual parameter changes"]):
        bound=float(np.max(np.abs(values)));heat(ax,values,title,[SHORT[m["name"]] for m in rich],labels,cmap="RdBu_r",vmin=-bound,vmax=bound,fmt=".4f")
        plt.setp(ax.get_xticklabels(),rotation=35,ha="right")
    rows=[dict(model=m["name"],coordinate=j,parameter=names[j],before=float(traces[m["name"]]["w_before"][0,j]),gradient=float(traces[m["name"]]["gradient"][0,j]),after=float(traces[m["name"]]["w_after"][0,j]),change=float(traces[m["name"]]["w_after"][0,j]-traces[m["name"]]["w_before"][0,j])) for m in rich for j in chosen]
    table("pos-first-update-coordinates",rows)
    save(9,"pos-first-update",fig,"三模型使用同一批 32 句與全零初始權重。取各模型絕對梯度最大的四個座標後合併，對照梯度與真正的第一步更新；CRF／SVM 使用 Adam，perceptron 使用 SGD。")
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"tables.json").write_text(json.dumps(tables,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest
if __name__=="__main__":
    result=build_training_figures()
    print(json.dumps({"figures":len(result),"manifest":"assets/labs/sequence1_2015/training-figures/manifest.json"}))
