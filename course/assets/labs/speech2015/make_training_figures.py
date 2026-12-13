"""Figures for a saved Speech 2015 experiment.

    from make_training_figures import build
    figures = build(training_dir, output_dir)

All plotted observations, checkpoints, predictions and probes come from
training_dir. This module does not train models or import speech_train.
"""
from __future__ import annotations
from pathlib import Path
import argparse,json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator
from PIL import Image

MODEL_LABELS={
 "frame_si":"Source SI","frame_speaker":"Source + speaker","ctc_birnn":"Source CTC BiRNN",
 "adapt_full":"Full adaptation","adapt_kld":"KLD adaptation","adapt_transform":"Input transform"}
COLORS={"frame_si":"#2563a6","frame_speaker":"#09877b","ctc_birnn":"#9446a5",
        "adapt_full":"#c85b2a","adapt_kld":"#488d38","adapt_transform":"#b38313"}
CLASS_COLORS=["#d6dce2","#2579b2","#e47727","#469860"]
CLASS_MAP=ListedColormap(CLASS_COLORS)
SYMBOLS=["blank","A","B","C"]
SPLIT_LABELS={"test":"Source test","test_noisy":"Source noisy","test_slow":"Source slow",
 "unseen_speaker":"Unseen S7","target_test":"Target test","target_noisy":"Target noisy","target_slow":"Target slow"}

def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))
def _read_npz(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}
def _word(tokens):
    return "".join(SYMBOLS[int(x)] if int(x) else "_" for x in tokens) or "(empty)"
def _heat(ax,array,title,xlabel="Frame",ylabel="Channel",vmin=None,vmax=None,cmap="viridis"):
    im=ax.imshow(np.asarray(array),aspect="auto",origin="upper",interpolation="nearest",
                 vmin=vmin,vmax=vmax,cmap=cmap)
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
    ax.grid(False)
    ax.xaxis.set_major_locator(MaxNLocator(7,integer=True))
    return im
def _style():
    return {
      "font.family":"DejaVu Sans","font.size":11,"axes.titlesize":12,
      "axes.labelsize":11,"xtick.labelsize":9.5,"ytick.labelsize":9.5,
      "figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white",
      "axes.spines.top":False,"axes.spines.right":False,"axes.grid":False,
      "figure.titlesize":16,"lines.linewidth":1.8,"legend.frameon":False,
      "axes.titlepad":9,"figure.constrained_layout.use":True}
class _Charts:
    def __init__(self,training_dir,output_dir):
        self.root=Path(training_dir).resolve();self.out=Path(output_dir).resolve()
        self.out.mkdir(parents=True,exist_ok=True)
        self.result=_read_json(self.root/"results.json")
        self.cfg=self.result["config"];self.models=self.result["models"]
        self.meta=_read_json(self.root/"data_generation.json")
        self.meta.update(_read_npz(self.root/"data_generation.npz"))
        self.data={}
        for key,value in _read_npz(self.root/"data.npz").items():
            split,name=key.split("__",1);self.data.setdefault(split,{})[name]=value
        self.cache={};self.entries=[]
    def evaluation(self,name,split,stage="best"):
        key=(name,split,stage)
        if key not in self.cache:
            entry=self.models[name]["evaluations"][stage][split]
            self.cache[key]=(_read_npz(self.root/entry["npz"]),_read_json(self.root/entry["json"]))
        return self.cache[key]
    def probe(self,name,split):
        choices=[self.root/p for p in self.models[name]["probes"] if Path(p).stem.startswith(split+"-")]
        path=sorted(choices)[0]
        return _read_npz(path),int(path.stem.rsplit("-",1)[1])
    def save(self,fig,filename,title,lesson,caption,source_paths):
        path=self.out/filename
        fig.savefig(path,dpi=140,bbox_inches="tight")
        plt.close(fig)
        with Image.open(path) as image:width,height=image.size
        entry=dict(filename=filename,title=title,lesson=lesson,caption=caption,
                   width=width,height=height,source_paths=source_paths)
        self.entries.append(entry)
        return entry
    def acoustic_data(self):
        splits=["test","test_noisy","test_slow"];sample=0
        frames=[int(self.data[s]["lengths"][sample]) for s in splits]
        vals=[self.data[s]["X"][sample,:n] for s,n in zip(splits,frames)]
        limit=max(float(np.max(np.abs(v))) for v in vals)
        fig=plt.figure(figsize=(12,9.8));gs=fig.add_gridspec(6,1,height_ratios=[3,.5]*3)
        axes=[]
        for row,(sp,n,x) in enumerate(zip(splits,frames,vals)):
            d=self.data[sp];target=d["targets"][sample,:d["target_lengths"][sample]]
            ax=fig.add_subplot(gs[2*row]);axes.append(ax)
            im=_heat(ax,x.T,f"{SPLIT_LABELS[sp]}  |  sample {sample}, {n} frames, reference {_word(target)}",
                     xlabel="",ylabel="Acoustic channel",vmin=-limit,vmax=limit,cmap="RdBu_r")
            ax.set_yticks(range(6),[f"x{k+1}" for k in range(6)]);ax.set_xlim(-.5,max(frames)-.5)
            strip=fig.add_subplot(gs[2*row+1],sharex=ax)
            strip.imshow(d["frame_targets"][sample,:n][None,:],aspect="auto",cmap=CLASS_MAP,vmin=-.5,vmax=3.5,interpolation="nearest")
            strip.set_yticks([]);strip.set_ylabel("Target",rotation=0,labelpad=28);strip.set_xlabel("Frame")
            strip.xaxis.set_major_locator(MaxNLocator(8,integer=True))
        fig.suptitle("The same synthetic word: normal, noisy and slower speech")
        fig.colorbar(im,ax=axes,label="Acoustic value",shrink=.85,pad=.015)
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=c,label=s) for c,s in zip(CLASS_COLORS,SYMBOLS)],loc="outside lower center",ncol=4)
        return self.save(fig,"training-01-acoustic-sequences.png","同一個詞的正常、加噪與慢速聲學序列","acoustic",
            "三個切分沿用同一個樣本編號、詞序列與說話者。下方色帶是每一格的類別；所有聲學色圖共用色階與時間刻度。",
            ["data.npz","data_generation.json"])
    def calibration(self):
        m=self.meta;sp=m["speakers"];vectors=m["speaker_vectors"];basis=m["speaker_basis"]
        offsets=sp@basis.T;calibration_error=m["calibration"].mean(axis=1)-offsets
        fig,axs=plt.subplots(1,3,figsize=(15,5.3),gridspec_kw={"width_ratios":[1.3,1,1]})
        ax=axs[0]
        for i,(truth,estimate) in enumerate(zip(offsets[:,:2],vectors)):
            group="source" if i<6 else "target" if i==6 else "unseen"
            color={"source":"#2563a6","target":"#c85b2a","unseen":"#9446a5"}[group]
            ax.plot([truth[0],estimate[0]],[truth[1],estimate[1]],color=color,alpha=.65)
            ax.scatter(*truth,marker="x",s=55,color="#222222",label="True shift" if i==0 else None)
            ax.scatter(*estimate,s=50,color=color,label=group.capitalize() if i in [0,6,7] else None)
            dx=8 if i==1 or estimate[0]>=truth[0] else -8
            dy=8 if estimate[1]>=truth[1] else -8
            ax.annotate(f"S{i}",estimate,xytext=(dx,dy),textcoords="offset points",fontsize=10,
                        ha="left" if dx>0 else "right",va="bottom" if dy>0 else "top",
                        bbox=dict(facecolor="white",edgecolor="none",alpha=.92,pad=.15))
        ax.set(title=f"Separate calibration: {m['calibration'].shape[1]} frames / speaker",
               xlabel="Mean of channel 1",ylabel="Mean of channel 2")
        ax.legend(fontsize=9,loc="best");ax.axhline(0,color=".85",linewidth=.8);ax.axvline(0,color=".85",linewidth=.8)
        lim=float(np.max(np.abs(offsets)))
        im=_heat(axs[1],offsets,"Additive speaker shift",xlabel="Acoustic channel",ylabel="Speaker",vmin=-lim,vmax=lim,cmap="RdBu_r")
        axs[1].set_xticks(range(6),range(1,7));axs[1].set_yticks(range(len(sp)),[f"S{i}" for i in range(len(sp))])
        fig.colorbar(im,ax=axs[1],shrink=.8)
        delta=max(float(np.max(np.abs(calibration_error))),1e-12)
        im=_heat(axs[2],calibration_error,"Calibration mean minus true shift",xlabel="Acoustic channel",ylabel="Speaker",vmin=-delta,vmax=delta,cmap="RdBu_r")
        axs[2].set_xticks(range(6),range(1,7));axs[2].set_yticks(range(len(sp)),[f"S{i}" for i in range(len(sp))])
        fig.colorbar(im,ax=axs[2],shrink=.8)
        fig.suptitle("Speaker vectors come from an independent, balanced recording")
        return self.save(fig,"training-02-speaker-calibration.png","說話者向量從獨立校正錄音取得","both",
            "左圖連接真正的前兩維位移與校正錄音估計值；中圖列出生成資料的六維位移，右圖顯示校正錄音平均值與真正位移的差。Source + speaker 在來源訓練階段自行學習。",
            ["data_generation.npz","config.json"])
    def curves(self,names,number,adaptation=False):
        fig,axs=plt.subplots(len(names),2,figsize=(13,3.2*len(names)),squeeze=False)
        for row,name in enumerate(names):
            model=self.models[name];history=model["history"];steps=np.array([h["step"] for h in history])
            best=model["best_step"];idx=list(steps).index(best)
            for col,metric in enumerate(["loss","lexical_sequence_error"]):
                ax=axs[row,col];factor=100 if col else 1
                for split,color in [("train","#2563a6"),("valid","#c85b2a")]:
                    y=np.array([h[f"{split}_{metric}"] for h in history])*factor
                    ax.plot(steps,y,"o-",markersize=3.5,color=color,label="Train" if split=="train" else "Validation")
                chosen=history[idx]["valid_"+metric]*factor
                ax.axvline(best,color="#555555",linestyle="--",linewidth=1)
                ax.scatter([best],[chosen],s=65,facecolor="white",edgecolor="#222222",zorder=6)
                ax.set_title(f"{MODEL_LABELS[name]}  |  selected step {best}")
                ax.set_xlabel("Update");ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
                ax.set_ylabel("Lexical sequence error (%)" if col else "CTC NLL / utterance" if name=="ctc_birnn" else "Frame cross-entropy")
                ax.grid(axis="y",alpha=.18);ax.legend(fontsize=9)
        if adaptation:
            fig.suptitle("Three adaptation runs start from the same selected Source SI")
            title="三種適應方法的訓練與驗證曲線";lesson="adaptation"
            caption="圈選處先依驗證集詞序列錯誤率選擇，再以驗證 loss 打破平手。左欄各曲線都是評估用 frame CE；KLD 的訓練目標另外含 teacher KL 項。"
            filename=f"training-{number:02d}-adaptation-curves.png"
        else:
            fig.suptitle("Source training and validation-selected checkpoints")
            title="來源模型如何從驗證曲線選出權重";lesson="acoustic"
            caption="三個來源模型各自訓練與選模。Frame 模型左欄是每格平均 CE，CTC 左欄是每句平均 CTC NLL；右欄統一看詞序列判錯比例。"
            filename=f"training-{number:02d}-source-curves.png"
        return self.save(fig,filename,title,lesson,caption,["results.json","history.csv"])
    def error_matrix(self):
        names=list(self.models);splits=list(SPLIT_LABELS)
        fig,axs=plt.subplots(2,1,figsize=(13,9.5))
        for ax,metric,title in zip(axs,["lexical_sequence_error","greedy_symbol_error_rate"],
                                    ["Lexical sequence errors / utterances (%)","Greedy edits / reference symbols (%)"]):
            matrix=np.full((len(names),len(splits)),np.nan);labels={}
            for i,name in enumerate(names):
                for j,sp in enumerate(splits):
                    if sp not in self.models[name]["evaluations"]["best"]:continue
                    m=self.models[name]["evaluations"]["best"][sp]["metrics"]
                    matrix[i,j]=100*m[metric]
                    labels[i,j]=f"{matrix[i,j]:.1f}%"
            cmap=plt.colormaps["YlOrRd"].copy();cmap.set_bad("#eeeeee")
            maximum=max(1,float(np.nanmax(matrix)))
            im=ax.imshow(matrix,aspect="auto",cmap=cmap,vmin=0,vmax=maximum)
            ax.set_xticks(range(len(splits)),[SPLIT_LABELS[s].replace(" ","\n") for s in splits])
            ax.set_yticks(range(len(names)),[MODEL_LABELS[n] for n in names])
            for i in range(len(names)):
                for j in range(len(splits)):
                    value=matrix[i,j];ax.text(j,i,labels.get((i,j),"—"),ha="center",va="center",
                                             color="white" if np.isfinite(value) and value>.58*maximum else "#222222",fontsize=10)
            ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.85)
        fig.suptitle("Selected models across acoustic conditions")
        fig.supxlabel("—  Split not evaluated for this model.",x=.015,ha="left",fontsize=10)
        return self.save(fig,"training-04-cross-split-errors.png","選定模型在各種聲學條件下的錯誤率","both",
            "上圖每句計一次詞序列錯誤，下圖將插入、刪除與替換除以參考字元總數。兩張圖各自標明分母；灰格對應保存實驗未評估的組合。",
            ["results.json","models/*/evaluations/best-*.json"])
    def updates(self):
        fig,axs=plt.subplots(2,2,figsize=(13,8.7));positive=[[],[],[]]
        for name in self.models:
            z=_read_npz(self.root/"models"/name/"first_twenty_updates.npz")
            s=z["step"];label=MODEL_LABELS[name];color=COLORS[name]
            vals=[z["gradient_norm"],z["clip_factor"],np.linalg.norm(z["first_moment"],axis=1),np.linalg.norm(z["after"]-z["before"],axis=1)]
            for ax,y in zip(axs.flat,vals):ax.plot(s,y,"o-",markersize=3,color=color,label=label)
        axs[0,0].axhline(self.cfg["clip_norm"],color="#444444",linestyle="--",label="Clip threshold",linewidth=1.1)
        titles=["Raw gradient norm","Global norm clip factor","First moment norm","Parameter update norm"]
        for index,(ax,title) in enumerate(zip(axs.flat,titles)):
            ax.set(title=title,xlabel="Update");ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
            ax.grid(axis="y",alpha=.18)
            if index in [0,2,3]:
                values=np.concatenate([line.get_ydata() for line in ax.lines])
                if np.all(values>0):ax.set_yscale("log")
        axs[0,1].set_ylim(0,1.05)
        handles,labels=axs[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",ncol=4,fontsize=9.5)
        fig.suptitle("Saved optimizer steps: gradients, clipping and Adam")
        return self.save(fig,"training-05-first-updates.png","前幾次更新的梯度、裁切與 Adam","both",
            "每條線讀取該模型保存的全部前期更新。各模型採自己的訓練目標；圖中的參數更新量已包含 Adam 動量與偏差修正。",
            ["models/*/first_twenty_updates.npz","config.json"])
    def alignments(self):
        pairs=[("frame_si","HMM"),("ctc_birnn","CTC")]
        fig,axs=plt.subplots(2,2,figsize=(13.5,8.3))
        for col,(name,method) in enumerate(pairs):
            z,i=self.probe(name,"test");n=len(z["input"])
            im=_heat(axs[0,col],z["probabilities"].T,
                     f"{MODEL_LABELS[name]}  |  sample {i}, reference {_word(z['target'])}",
                     ylabel="Output class",vmin=0,vmax=1)
            axs[0,col].set_yticks(range(4),SYMBOLS)
            posterior=z["alignment_gamma"] if name=="frame_si" else z["alignment_state_posterior"]
            expanded=z["alignment_expanded"]
            _heat(axs[1,col],posterior.T,f"{method}: complete-path state posterior",
                  ylabel="Expanded state",vmin=0,vmax=1)
            axs[1,col].set_yticks(range(len(expanded)),[f"{j}: {SYMBOLS[int(k)]}" for j,k in enumerate(expanded)])
            for ax in axs[:,col]:
                ax.set_xlim(-.5,n-.5);ax.xaxis.set_major_locator(MaxNLocator(7,integer=True))
        fig.colorbar(im,ax=list(axs.flat),label="Probability",shrink=.9)
        fig.suptitle("Frame probabilities and complete-word alignments")
        return self.save(fig,"training-06-hmm-ctc-alignments.png","逐格機率與完整詞序列的對齊","acoustic",
            "上排是四個輸出類別的機率，下排固定參考詞後，累加所有完整路徑得到狀態後驗。HMM 路徑使用 q／prior 與轉移機率；CTC 累加可折疊成目標的路徑。",
            ["models/frame_si/probes/test-*.npz","models/ctc_birnn/probes/test-*.npz"])
    def slow_sample(self):
        _,j=self.evaluation("ctc_birnn","test_slow")
        return max(range(len(j["decoded"])),key=lambda i:(j["decoded"][i]["greedy_counts"]["I"],j["decoded"][i]["greedy_edits"],-i))
    def lexical_candidates(self):
        sp="test_slow";sample=self.slow_sample();vocab=self.meta["vocabulary"]
        names=self.result["source_models"];fig,axs=plt.subplots(1,len(names),figsize=(15,8),sharey=True,squeeze=False)
        true=int(self.data[sp]["word_indices"][sample])
        for ax,name in zip(axs[0],names):
            z,j=self.evaluation(name,sp);score=z["lexical_log_scores_with_language"][sample]
            centered=score-score.max();winner=int(score.argmax());colors=["#b8c4cf"]*len(vocab)
            colors[true]="#09877b"
            ax.barh(np.arange(len(vocab)),centered,color=colors,edgecolor="none",height=.65)
            ax.scatter([centered[winner]],[winner],marker="D",s=60,color="#c85b2a",zorder=5)
            for k,val in enumerate(centered):
                ax.text(val-.04*max(1,float(np.ptp(centered))),k,f"{val:.2f}",ha="right",va="center",fontsize=8.8)
            ax.set_xlim(float(centered.min())-.25*max(1,float(np.ptp(centered))),.08*max(1,float(np.ptp(centered))))
            ax.set_yticks(range(len(vocab)),[_word(w) for w in vocab]);ax.axhspan(true-.4,true+.4,color="#09877b",alpha=.10,zorder=0)
            ax.set_xlabel("Log score minus this model's maximum")
            rec=j["decoded"][sample]
            ax.set_title(f"{MODEL_LABELS[name]}\nGreedy: {_word(rec['greedy'])}  |  lexical: {_word(rec['lexical'])}",fontsize=11)
            ax.axvline(0,color=".6",linewidth=.8);ax.grid(axis="x",alpha=.15)
        axs[0,0].invert_yaxis()
        fig.suptitle(f"All candidate words after the language prior  |  slow sample {sample}, reference {_word(vocab[true])}")
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        fig.legend(handles=[Patch(color="#09877b",label="Reference word"),Line2D([0],[0],marker="D",color="none",markerfacecolor="#c85b2a",label="Lexical winner")],
                   loc="outside lower center",ncol=2)
        return self.save(fig,"training-07-lexical-candidates.png","十六個候選詞如何從完整路徑分數排出名次","acoustic",
            f"選用慢速測試樣本 {sample}，依 CTC 插入數最多、總編輯數最多、樣本編號最小的順序選取。各欄先加上相同詞先驗，再減去該模型自己的最高分；綠色是參考詞，菱形是判定結果。",
            ["models/*/evaluations/best-test_slow.npz","models/*/evaluations/best-test_slow.json","data_generation.npz"])
    def slow_ctc(self):
        sample=self.slow_sample();fig,axs=plt.subplots(3,1,figsize=(13,10.5),gridspec_kw={"height_ratios":[1.25,1.25,1]})
        for ax,sp in zip(axs[:2],["test","test_slow"]):
            z,j=self.evaluation("ctc_birnn",sp);d=self.data[sp];n=int(d["lengths"][sample]);rec=j["decoded"][sample]
            q=z["probabilities"][sample,:n]
            for k,(symbol,color) in enumerate(zip(SYMBOLS,CLASS_COLORS)):
                ax.plot(np.arange(n),q[:,k],color="#65717c" if k==0 else color,label=symbol,linewidth=1.8)
            ax.set_ylim(-.025,1.08);ax.set_xlim(-.5,n-.5);ax.set_ylabel("CTC output probability")
            ax.set_title(f"{SPLIT_LABELS[sp]}  |  reference {_word(rec['target'])}  |  greedy {_word(rec['greedy'])}  |  lexical {_word(rec['lexical'])}",
                         fontsize=12)
            ax.set_xlabel("Frame");ax.xaxis.set_major_locator(MaxNLocator(7,integer=True));ax.legend(ncol=4,fontsize=9,loc="upper right");ax.grid(axis="y",alpha=.16)
        splits=["test","test_noisy","test_slow"];x=np.arange(len(splits));bottom=np.zeros(len(splits));ax=axs[2];counts_by_operation={}
        for operation,color in [("S","#9446a5"),("D","#2579b2"),("I","#e47727")]:
            counts=[]
            for sp in splits:
                _,j=self.evaluation("ctc_birnn",sp);counts.append(sum(r["greedy_counts"][operation] for r in j["decoded"]))
            ax.bar(x,counts,bottom=bottom,color=color,label={"S":"Substitutions","D":"Deletions","I":"Insertions"}[operation])
            counts_by_operation[operation]=counts
            bottom+=counts
        for i,sp in enumerate(splits):
            m=self.models["ctc_birnn"]["evaluations"]["best"][sp]["metrics"]
            ax.text(i,bottom[i]+max(1,float(bottom.max()))*.06,f"{m['greedy_symbol_error_rate']*100:.2f}% SER\nS={counts_by_operation['S'][i]}, D={counts_by_operation['D'][i]}, I={counts_by_operation['I'][i]}",ha="center",fontsize=10)
        ax.set_xticks(x,[SPLIT_LABELS[s] for s in splits]);ax.set_ylabel("Edits across the entire split")
        ax.set_ylim(0,max(1,float(bottom.max()))*1.40);ax.legend(ncol=3,fontsize=9,loc="upper left")
        ax.set_title("Every utterance in each split contributes to these edit counts")
        fig.suptitle(f"CTC probabilities and decoding at normal and slower rates  |  paired sample {sample}")
        return self.save(fig,"training-08-slow-ctc.png","正常與慢速的 CTC 機率與編輯錯誤","acoustic",
            "上兩排對照同一個樣本的正常與慢速輸出，直接列出 greedy 與詞彙解碼結果。最下排統計整個切分的替換、刪除與插入；SER 的分母是參考字元總數。",
            ["models/ctc_birnn/evaluations/best-test*.npz","models/ctc_birnn/evaluations/best-test*.json","data.npz"])
    def adaptation_tradeoff(self):
        names=["frame_si","adapt_full","adapt_kld","adapt_transform"]
        fig,(ax,tab)=plt.subplots(1,2,figsize=(13,6.5),gridspec_kw={"width_ratios":[1.25,1]})
        xy=[];rows=[]
        offsets=[(-10,12),(10,14),(10,-24),(-12,-24)]
        for name in names:
            a=self.models[name]["evaluations"]["best"]["test"]["metrics"]
            b=self.models[name]["evaluations"]["best"]["target_test"]["metrics"]
            xy.append((100*a["lexical_sequence_error"],100*b["lexical_sequence_error"]))
            rows.append([MODEL_LABELS[name],f"{round(a['lexical_sequence_error']*a['utterances'])}/{a['utterances']}",
                         f"{round(b['lexical_sequence_error']*b['utterances'])}/{b['utterances']}",str(self.models[name]["best_step"])])
        for i,(name,(x,y),offset) in enumerate(zip(names,xy,offsets)):
            if i:ax.annotate("",xy=(x,y),xytext=xy[0],arrowprops=dict(arrowstyle="->",color=COLORS[name],alpha=.65,linewidth=1.4))
            ax.scatter([x],[y],s=95,c=COLORS[name],marker=["o","s","D","^"][i],label=MODEL_LABELS[name],zorder=4)
            short=["SI","Full","KLD","Transform"][i]
            ax.annotate(short,(x,y),xytext=offset,textcoords="offset points",ha="right" if offset[0]<0 else "left",fontsize=10)
        xmax=max(x for x,y in xy);ymax=max(y for x,y in xy)
        ax.set_xlim(-max(1,xmax*.1),max(5,xmax*1.35));ax.set_ylim(-max(1,ymax*.1),max(5,ymax*1.25))
        ax.set(xlabel="Source test: lexical sequence error (%)",ylabel="Target speaker: lexical sequence error (%)",
               title="Arrows start at the shared SI model")
        ax.grid(alpha=.17)
        tab.axis("off");table=tab.table(cellText=rows,colLabels=["Condition","Source test","Target test","Step"],loc="center",cellLoc="center",colWidths=[.44,.22,.22,.14])
        table.auto_set_font_size(False);table.set_fontsize(10.2);table.scale(1,2.1)
        for (r,c),cell in table.get_celld().items():
            cell.set_edgecolor("#dddddd")
            if r==0:cell.set_facecolor("#eaf0f5");cell.set_text_props(weight="bold")
            elif c==0:cell.set_text_props(color=COLORS[names[r-1]])
        tab.set_title("Wrong utterances / evaluated utterances\nEach method uses its validation-selected step",fontsize=11)
        fig.suptitle("Source and target performance after speaker adaptation")
        return self.save(fig,"training-10-adaptation-tradeoff.png","適應新說話者後，目標與來源表現一起看","adaptation",
            "箭頭由同一個 SI 最佳模型出發，表格保留完整的判錯句數與分母。三個適應模型分別依目標驗證集選模，再評估來源與目標測試集。",
            ["results.json","models/*/evaluations/best-test.json","models/*/evaluations/best-target_test.json"])
    def kld_targets(self):
        sample=0;d=self.data["target_adapt"];n=int(d["lengths"][sample]);target=d["targets"][sample,:d["target_lengths"][sample]]
        teacher=_read_npz(self.root/"teacher_targets.npz")["target_adapt"][sample,:n]
        hard=np.eye(teacher.shape[-1])[d["frame_targets"][sample,:n]];rho=self.cfg["kld_rho"]
        mixed=(1-rho)*hard+rho*teacher
        kld,_=self.evaluation("adapt_kld","target_adapt");full,_=self.evaluation("adapt_full","target_adapt")
        items=[("One-hot frame labels",hard),("Fixed SI teacher",teacher),
               (f"Training target: (1 - rho) label + rho teacher, rho = {rho:g}",mixed),
               ("Selected KLD model",kld["probabilities"][sample,:n]),("Selected full-adaptation model",full["probabilities"][sample,:n])]
        fig,axs=plt.subplots(len(items),1,figsize=(12,11.8),sharex=True)
        for ax,(title,value) in zip(axs,items):
            im=_heat(ax,value.T,title,xlabel="",ylabel="Class",vmin=0,vmax=1)
            ax.set_yticks(range(4),SYMBOLS);ax.set_xlim(-.5,n-.5)
        axs[-1].set_xlabel("Frame")
        fig.colorbar(im,ax=list(axs),label="Probability",shrink=.9)
        fig.suptitle(f"KLD adaptation: labels, teacher and mixed target  |  training sample {sample}, {_word(target)}")
        return self.save(fig,"training-11-kld-target-distributions.png","KLD 怎麼把硬標籤與 teacher 機率混在一起","adaptation",
            "前三排依序是逐格標籤、固定 teacher 與混合目標；最後兩排讀取選定模型在同一訓練樣本的實際輸出。五排共用 0 到 1 色階。",
            ["teacher_targets.npz","data.npz","config.json","models/adapt_kld/evaluations/best-target_adapt.npz","models/adapt_full/evaluations/best-target_adapt.npz"])
    def affine_transform(self):
        w=_read_npz(self.root/"models/adapt_transform/best.npz");A=w["A"];bias=w["a"]
        z,i=self.probe("adapt_transform","target_test");before=z["input"];after=z["transformed_input"]
        fig,axs=plt.subplots(2,2,figsize=(13,9))
        delta=A-np.eye(len(A));limit=max(float(np.max(np.abs(delta))),1e-12)
        im=_heat(axs[0,0],delta,"Learned A - I  |  x' = x A + a",xlabel="Output channel",ylabel="Input channel",vmin=-limit,vmax=limit,cmap="RdBu_r")
        axs[0,0].set_xticks(range(len(A)),range(1,len(A)+1));axs[0,0].set_yticks(range(len(A)),range(1,len(A)+1))
        for r in range(len(A)):
            for c in range(len(A)):axs[0,0].text(c,r,f"{delta[r,c]:.3f}",ha="center",va="center",fontsize=8.8,color="white" if abs(delta[r,c])>.6*limit else "#222222")
        fig.colorbar(im,ax=axs[0,0],shrink=.8)
        axs[0,1].bar(np.arange(len(bias))+1,bias,color="#b38313");axs[0,1].axhline(0,color=".4",linewidth=.8)
        axs[0,1].set(title="Learned additive vector a",xlabel="Output channel",ylabel="Offset")
        axs[0,1].set_xticks(np.arange(len(bias))+1)
        span=max(float(np.ptp(bias)),float(np.max(np.abs(bias))),1e-6)
        axs[0,1].set_ylim(min(0,float(bias.min()))-.20*span,max(0,float(bias.max()))+.20*span)
        for j,v in enumerate(bias):axs[0,1].annotate(f"{v:.3f}",(j+1,v),xytext=(0,5 if v>=0 else -12),textcoords="offset points",ha="center",fontsize=9)
        acoustic_limit=max(float(np.max(np.abs(before))),float(np.max(np.abs(after))),1e-12)
        lo,hi=-acoustic_limit,acoustic_limit
        for ax,value,title in [(axs[1,0],before,"Original acoustic input"),(axs[1,1],after,"Input after x A + a")]:
            im=_heat(ax,value.T,title,vmin=lo,vmax=hi,cmap="RdBu_r")
            ax.set_yticks(range(value.shape[1]),range(1,value.shape[1]+1))
        fig.colorbar(im,ax=list(axs[1]),label="Acoustic value",shrink=.8)
        fig.suptitle(f"Input-transform adaptation  |  target sample {i}, reference {_word(z['target'])}")
        return self.save(fig,"training-12-input-transform.png","輸入轉換實際改了哪些通道","adaptation",
            "左上顯示 A 相對單位矩陣的改動，矩陣列是輸入、欄是輸出。下排用共同色階比較同一句在轉換前後的六維聲學輸入。",
            ["models/adapt_transform/best.npz","models/adapt_transform/probes/target_test-*.npz"])
    def birnn_activations(self):
        z,i=self.probe("ctc_birnn","test");names=["first","forward","backward","merged","top"]
        labels=["First clipped layer","Forward recurrence","Backward recurrence","Forward + backward","Top clipped layer"]
        fig=plt.figure(figsize=(15.6,9));gs=fig.add_gridspec(2,4,width_ratios=[1,1,1,.045])
        axs=np.array([[fig.add_subplot(gs[r,c]) for c in range(3)] for r in range(2)])
        activation_cax=fig.add_subplot(gs[0,3]);gradient_cax=fig.add_subplot(gs[1,3])
        limit=max(float(np.max(z[k])) for k in names);limit=max(limit,1e-12)
        for ax,key,title in zip(list(axs.flat)[:5],names,labels):
            im=_heat(ax,z[key].T,title,ylabel="Hidden unit",vmin=0,vmax=limit)
            ax.yaxis.set_major_locator(MaxNLocator(6,integer=True))
        fig.colorbar(im,cax=activation_cax,label="Activation (shared scale)")
        grad=z["input_gradient"];lim=max(float(np.max(np.abs(grad))),1e-12)
        im=_heat(axs[1,2],grad.T,"Input gradient of utterance CTC NLL",ylabel="Acoustic channel",vmin=-lim,vmax=lim,cmap="RdBu_r")
        axs[1,2].set_yticks(range(grad.shape[1]),range(1,grad.shape[1]+1))
        fig.colorbar(im,cax=gradient_cax,label="d NLL / d input")
        fig.suptitle(f"Inside the selected CTC BiRNN  |  sample {i}, reference {_word(z['target'])}")
        return self.save(fig,"training-13-birnn-activations.png","BiRNN 前後向狀態與輸入梯度","acoustic",
            "五張隱藏層色圖使用共同色階，完整保留 hidden 維度與時間軸。右下圖另用對稱色階顯示這一句 CTC NLL 對六維輸入的梯度。",
            ["models/ctc_birnn/probes/test-*.npz"])
    def adaptation_gradients(self):
        names=["frame_si","adapt_full","adapt_kld","adapt_transform"]
        probes=[self.probe(name,"target_test") for name in names]
        limit=max(float(np.max(np.abs(z["input_gradient"]))) for z,i in probes);limit=max(limit,1e-12)
        fig,axs=plt.subplots(2,2,figsize=(13,8.2),sharex=True,sharey=True)
        for ax,name,(z,i) in zip(axs.flat,names,probes):
            im=_heat(ax,z["input_gradient"].T,MODEL_LABELS[name],ylabel="Acoustic channel",vmin=-limit,vmax=limit,cmap="RdBu_r")
            ax.set_yticks(range(z["input_gradient"].shape[1]),range(1,z["input_gradient"].shape[1]+1))
        fig.colorbar(im,ax=list(axs.flat),label="d mean frame CE / d input",shrink=.85)
        fig.suptitle(f"Input sensitivity on the same target utterance  |  sample {probes[0][1]}")
        return self.save(fig,"training-14-adaptation-input-gradients.png","同一句目標語音在適應前後的輸入梯度","adaptation",
            "四張圖都對同一句的平均 frame CE 微分，並共用對稱色階。KLD 模型在這張圖也使用 CE 評估目標，方便逐格比較敏感度。",
            ["models/frame_si/probes/target_test-*.npz","models/adapt_*/probes/target_test-*.npz"])

def build(training_dir,output_dir):
    """Read a saved run and return its rendered figure records."""
    with plt.rc_context(_style()):
        charts=_Charts(training_dir,output_dir)
        charts.acoustic_data()
        charts.calibration()
        charts.curves(charts.result["source_models"],3)
        charts.error_matrix()
        charts.updates()
        charts.alignments()
        charts.lexical_candidates()
        charts.slow_ctc()
        charts.curves(charts.result["adaptation_models"],9,adaptation=True)
        charts.adaptation_tradeoff()
        charts.kld_targets()
        charts.affine_transform()
        charts.birnn_activations()
        charts.adaptation_gradients()
        manifest=dict(config={k:charts.cfg[k] for k in ["seed","hidden","context","source_steps","adapt_steps","train_sequences","valid_sequences","test_sequences","adaptation_sequences","kld_rho"]},figures=charts.entries)
        (charts.out/"training-figures.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
        return charts.entries

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir",default=str(Path(__file__).resolve().parent/"training"))
    parser.add_argument("--output-dir",default=str(Path(__file__).resolve().parent/"training-figures"))
    args=parser.parse_args()
    figures=build(args.training_dir,args.output_dir)
    print(json.dumps({"figures":len(figures),"output_dir":str(Path(args.output_dir).resolve()),"files":[x["filename"] for x in figures]},ensure_ascii=False))
