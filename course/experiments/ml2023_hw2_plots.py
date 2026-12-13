"""Plots generated from the current 2023 HW2 run."""
from pathlib import Path
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import ml2023_hw2_mechanics as m

font = Path("C:/Windows/Fonts/msjh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({"axes.unicode_minus":False,"font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.facecolor":"white"})
BLUE="#2563a6"; ORANGE="#c66a22"; GREEN="#2f7b61"; RED="#b54445"; GRAY="#a6acb5"

def save(fig, directory, name):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    p=directory/(name+".png")
    fig.savefig(p,dpi=145,bbox_inches="tight")
    plt.close(fig)
    return p.as_posix()

def split_figure(mech, directory):
    audit=mech["split"]
    fig,axs=plt.subplots(1,2,figsize=(13,5.3),gridspec_kw={"width_ratios":[1,1.15]})
    labels=["只在訓練","只在驗證","兩邊都有","兩邊都沒用"]
    keys=["train_only","valid_only","intersection","unused"]
    colors=[BLUE,ORANGE,RED,GRAY]
    for row,field in enumerate(["archived","fixed"]):
        left=0
        for key,color in zip(keys,colors):
            n=audit[field][key]
            axs[0].barh(row,n,left=left,color=color,height=.55)
            if n:axs[0].text(left+n/2,row,str(n),ha="center",va="center",color="white",fontsize=10)
            left+=n
    axs[0].set_yticks([0,1],["連續兩次 shuffle","只切一次"])
    axs[0].invert_yaxis()
    axs[0].set_xlabel("句子 ID 數")
    axs[0].set_title(f'{audit["total"]:,} 句；seed={audit["seed"]}，ratio={audit["ratio"]}')
    axs[0].legend([Rectangle((0,0),1,1,color=c) for c in colors],labels,loc="upper center",
                  bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
    toy=audit["toy"]; ids=toy["ids"]
    fixed_train,fixed_valid=m.fixed_split(ids,audit["seed"],audit["ratio"])
    rows=[toy["train"],toy["valid"],fixed_train,fixed_valid]
    matrix=np.array([[int(k in row) for k in ids] for row in rows])
    axs[1].imshow(matrix,cmap=matplotlib.colors.ListedColormap(["#f2f4f7","#436f9b"]),vmin=0,vmax=1,aspect="auto")
    for r in range(4):
        for c in range(len(ids)):
            axs[1].text(c,r,"有" if matrix[r,c] else "—",ha="center",va="center",
                        color="white" if matrix[r,c] else "#68717c",fontsize=10)
    axs[1].set_xticks(range(len(ids)),ids)
    axs[1].set_yticks(range(4),["第一次前段","第二次後段","固定前段","固定後段"])
    axs[1].set_title("用 8 句看同一個程式流程")
    fig.tight_layout(w_pad=2.5)
    return save(fig,directory,"01-split-membership")

def feature_figure(result,directory):
    ids=result["subset"]["selected"]["train"]["ids"]
    x=m.load_utterances(ids[:1],"train")[0]
    _,_,_,labels=m.labels_and_ids(result["config"])
    y=labels[ids[0]]
    n=min(150,len(x))
    fig,axs=plt.subplots(2,1,figsize=(12,5.4),sharex=True,gridspec_kw={"height_ratios":[3,1]},layout="constrained")
    im=axs[0].imshow(x[:n].numpy().T,origin="lower",aspect="auto",cmap="coolwarm")
    axs[0].set_ylabel("MFCC 維度");fig.colorbar(im,ax=axs,label="實際特徵值",pad=.015)
    axs[0].set_title(f'{ids[0]}：原始 {len(x)}×39，這裡讀前 {n} 格')
    axs[1].step(range(n),y[:n].numpy(),where="mid",color=BLUE)
    axs[1].set_ylabel("音素索引");axs[1].set_xlabel("句內音框索引")
    axs[1].set_ylim(-1,41);axs[1].set_yticks([0,10,20,30,40])
    return save(fig,directory,"02-real-mfcc")

def context_figure(mech,directory):
    fig,axs=plt.subplots(1,2,figsize=(12.5,5.5))
    for ax,rec in zip(axs,mech["contexts"][1:]):
        a=np.array(rec["indices"])
        ax.imshow(a,cmap="Blues",vmin=0,vmax=7,aspect="auto")
        for row in range(a.shape[0]):
            for col in range(a.shape[1]):
                ax.text(col,row,str(a[row,col]),ha="center",va="center",
                        color="white" if a[row,col]>=4 else "#1a314b",fontsize=10)
            ax.add_patch(Rectangle((rec["left"]-.5,row-.5),1,1,fill=False,edgecolor=ORANGE,lw=2))
        ax.set_xticks(range(a.shape[1]),range(-rec["left"],rec["right"]+1))
        ax.set_yticks(range(8));ax.set_xlabel("相對中央格的位移");ax.set_ylabel("要預測的中央格")
        ax.set_title(f'前 {rec["left"]}／後 {rec["right"]}：{rec["feature_dim"]} 維\n右側 {rec["future_frames"]} 格，相隔 {rec["extra_future_ms"]} ms')
    fig.suptitle("每列仍只預測橘框的中央標籤；兩端重複最近的實際音框",y=1.03)
    fig.tight_layout()
    return save(fig,directory,"03-context-directions")

def parameter_figure(mech,directory):
    fig,ax=plt.subplots(figsize=(10,5))
    for name,color in [("deep",BLUE),("wide",ORANGE)]:
        rows=[r for r in mech["report_parameter_table"] if r["label"]==name]
        r=rows[0]
        ax.plot([a["frames"] for a in rows],[a["actual"]/1e6 for a in rows],"-o",color=color,
                label=f'{r["hidden_blocks"]} 個隱藏區塊 × {r["width"]}')
        for a in rows:ax.annotate(f'{a["actual"]/1e6:.4f}',(a["frames"],a["actual"]/1e6),
                                  xytext=(0,10 if name=="deep" else -17),textcoords="offset points",
                                  ha="center",fontsize=10,color=color)
    ax.set_xticks(sorted({r["frames"] for r in mech["report_parameter_table"]}))
    ax.set_xlabel("串接音框數 n（輸入維度 39n）");ax.set_ylabel("含 bias 的參數數量（百萬）")
    ax.set_title("2023 報告的兩個模型：輸入寬度也會改變參數差")
    ax.legend(frameon=False);ax.grid(alpha=.18)
    low,high=ax.get_ylim();ax.set_ylim(low-.04,high+.02)
    fig.tight_layout()
    return save(fig,directory,"04-report-parameters")

def context_learning_figure(result,directory):
    cases=[c for c in result["cases"] if c["name"].startswith("context_")]
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for c,color in zip(cases,[BLUE,ORANGE,GREEN]):
        h=c["history"];label=f'前{c["context"][0]}／後{c["context"][1]}（{c["parameters"]:,} 參數）'
        axs[0].plot([v["step"] for v in h],[100*v["valid"]["accuracy"] for v in h],"-o",color=color,label=label)
        axs[1].plot([v["step"] for v in h],[v["train"]["mean_cross_entropy"] for v in h],"-o",color=color,label=label)
    axs[0].set_ylabel("固定驗證集 accuracy (%)");axs[1].set_ylabel("完整小型訓練集平均 CE")
    for ax in axs:ax.set_xlabel("optimizer 更新次數");ax.grid(alpha=.18)
    axs[0].set_title("上下文位置改變，答案仍對準中央格");axs[1].set_title("各模型以 eval 模式重算")
    axs[0].legend(loc="best",frameon=False,fontsize=9)
    fig.tight_layout()
    return save(fig,directory,"05-context-learning")

def depth_figure(result,directory):
    cases=[next(c for c in result["cases"] if c["name"]==n) for n in ["depth_deep","depth_wide"]]
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for c,color in zip(cases,[BLUE,ORANGE]):
        label=f'{c["hidden_blocks"]}×{c["width"]}，{c["parameters"]:,} 參數'
        h=c["history"]
        axs[0].plot([v["step"] for v in h],[v["train"]["mean_cross_entropy"] for v in h],"-o",color=color,label=label)
    axs[0].set_xlabel("optimizer 更新次數");axs[0].set_ylabel("訓練集平均 CE");axs[0].legend(frameon=False,fontsize=9)
    axs[0].set_title("相近參數量，學習進度可以不同");axs[0].grid(alpha=.18)
    x=np.arange(2);width=.32
    for offset,field,color,label in [(-.5,"best_train",BLUE,"訓練"),(.5,"best_valid",ORANGE,"驗證")]:
        values=[100*c[field]["accuracy"] for c in cases]
        bars=axs[1].bar(x+offset*width,values,width,color=color,label=label)
        axs[1].bar_label(bars,labels=[f"{v:.2f}%" for v in values],padding=3)
    axs[1].set_xticks(x,[f'{c["hidden_blocks"]} 層 × {c["width"]}\nstep {c["best_step"]}' for c in cases])
    axs[1].set_ylim(0,max(100*c[f]["accuracy"] for c in cases for f in ["best_train","best_valid"])*1.2)
    axs[1].set_ylabel("accuracy (%)");axs[1].set_title("各自最佳驗證 checkpoint");axs[1].legend(frameon=False)
    fig.tight_layout()
    return save(fig,directory,"06-depth-width")

def dropout_figure(result,directory):
    cases=[next(c for c in result["cases"] if c["name"]=="depth_wide")]
    cases += [c for c in result["cases"] if c["name"].startswith("dropout_")]
    fig,ax=plt.subplots(figsize=(11,5))
    x=np.arange(len(cases));width=.32
    for offset,field,color,label in [(-.5,"best_train",BLUE,"訓練"),(.5,"best_valid",ORANGE,"驗證")]:
        values=[100*c[field]["accuracy"] for c in cases]
        bars=ax.bar(x+offset*width,values,width,color=color,label=label)
        ax.bar_label(bars,labels=[f"{v:.2f}%" for v in values],padding=3,fontsize=10)
    ax.set_xticks(x,[f'p={c["dropout"]}\nstep {c["best_step"]}' for c in cases])
    ax.set_ylim(0,max(100*c[f]["accuracy"] for c in cases for f in ["best_train","best_valid"])*1.2)
    ax.set_ylabel("accuracy (%)");ax.set_title(
        f'Dropout：同一個 {cases[0]["hidden_blocks"]}×{cases[0]["width"]} 模型，{result["config"]["steps"]} 次更新')
    ax.legend(frameon=False)
    fig.tight_layout()
    return save(fig,directory,"07-dropout")

def disagreement_figure(result,output,directory):
    names=["context_balanced","context_asymmetric"]
    audits=[m.read_json(Path(output)/n/"prediction-audit.json") for n in names]
    target=np.array(audits[0]["valid_target"])
    a=np.array(audits[0]["valid_best"])==target
    b=np.array(audits[1]["valid_best"])==target
    values=[int((a&b).sum()),int((a&~b).sum()),int((~a&b).sum()),int((~a&~b).sum())]
    contexts=[next(c["context"] for c in result["cases"] if c["name"]==n) for n in names]
    labels=["兩者都答對",f"只有前{contexts[0][0]}/後{contexts[0][1]}答對",
            f"只有前{contexts[1][0]}/後{contexts[1][1]}答對","兩者都答錯"]
    fig,ax=plt.subplots(figsize=(11,5))
    bars=ax.barh(labels,values,color=[GREEN,BLUE,ORANGE,GRAY])
    ax.bar_label(bars,labels=[f"{v:,} 格 ({100*v/len(target):.2f}%)" for v in values],padding=5)
    ax.set_xlim(0,max(values)*1.38);ax.invert_yaxis()
    ax.set_xlabel("相同驗證音框數")
    ax.set_title(f'在同一批 {len(target):,} 格上逐格比較：淨差 {values[2]-values[1]:+d} 格')
    fig.tight_layout()
    return save(fig,directory,"08-context-disagreements")

def generate(output,directory):
    output=Path(output);r=m.read_json(output/"results.json");mec=m.read_json(output/"mechanics.json")
    paths=[split_figure(mec,directory),feature_figure(r,directory),context_figure(mec,directory),
           parameter_figure(mec,directory),context_learning_figure(r,directory),
           depth_figure(r,directory),dropout_figure(r,directory),
           disagreement_figure(r,output,directory)]
    m.write_json(output/"figures.json",paths)
    return paths

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--output",default="experiments/output/ml2023-hw2/default")
    p.add_argument("--figures",default="assets/experiments/ml2023-hw2")
    a=p.parse_args();print("\n".join(generate(a.output,a.figures)))
