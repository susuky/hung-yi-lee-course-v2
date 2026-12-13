"""Figures generated from fresh 2023 HW14 training and small executed examples."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family":"Microsoft JhengHei", "font.size":12,
    "axes.unicode_minus":False, "axes.spines.top":False, "axes.spines.right":False,
    "figure.facecolor":"white", "axes.facecolor":"white"})
COLORS={"baseline":"#687384","empty_mas":"#c86e28","ewc":"#5267b1",
        "mas":"#137f7a","si":"#a44055","rwalk":"#86733b","scp":"#784da6","mas_last":"#c86e28"}
LABELS={"baseline":"Baseline","empty_mas":"空白 MAS","ewc":"EWC","mas":"MAS",
        "si":"SI","rwalk":"RWalk","scp":"SCP","mas_last":"MAS：只接最新累計值"}

def make_plots(input_dir, output_dir):
    source=Path(input_dir); output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    r=json.loads((source/"results.json").read_text(encoding="utf-8"))
    m=json.loads((source/"mechanics.json").read_text(encoding="utf-8"))
    d=np.load(source/"data.npz"); pred=np.load(source/"predictions.npz")
    methods=r["methods"];config=r["config"];angles=config["angles"];epochs=config["epochs"]
    x=np.arange(1,epochs*5+1); files=[]
    def save(fig,name):
        fig.tight_layout(pad=1.3);p=output/name;fig.savefig(p,dpi=140,bbox_inches="tight");plt.close(fig);files.append(str(p))
    def phase(ax):
        for i in range(1,5):ax.axvline(i*epochs+.5,color="#aeb8c4",lw=.8,ls="--")
        for i,a in enumerate(angles):ax.text(i*epochs+epochs/2+.5,1.025,f"{a:g}°",ha="center",transform=ax.get_xaxis_transform(),fontsize=10)
        ax.set(xlim=(.5,epochs*5+.5),ylim=(0,100),xlabel="累計 epoch",ylabel="已見任務平均準確率（%）")
        ax.grid(axis="y",alpha=.18)
    def curve(ax,names):
        for name in names:ax.plot(x,methods[name]["mean_accuracy"],label=LABELS[name],
            color=COLORS[name],lw=2.4 if name=="mas" else 1.5,
            ls="--" if name=="empty_mas" else "-")
        phase(ax)

    fig,axs=plt.subplots(5,10,figsize=(14,7))
    for i in range(5):
        for digit in range(10):
            ax=axs[i,digit];ax.imshow(d["digit_rotations"][i,digit,0],cmap="gray",vmin=0,vmax=1)
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(str(digit))
            if digit==0:ax.set_ylabel(f"{angles[i]:g}°",rotation=0,labelpad=20)
    fig.suptitle("同十張數字，依序換成五個角度",fontsize=18,y=1.02)
    save(fig,"01-rotated-digits.png")

    names=["baseline","ewc","mas","si","rwalk","scp"]
    fig,axs=plt.subplots(1,2,figsize=(14,5.6),gridspec_kw={"width_ratios":[2.5,1]})
    curve(axs[0],names);axs[0].set_title("六種方法：每學完一輪，重測所有已見角度",pad=28)
    axs[0].legend(ncol=3,loc="lower left",fontsize=10)
    values=[methods[n]["mean_accuracy"][-1] for n in names]
    axs[1].barh(range(6),values,color=[COLORS[n] for n in names])
    axs[1].set(yticks=range(6),yticklabels=[LABELS[n] for n in names],xlim=(0,100),xlabel="最後平均（%）",title=f"第 {epochs*5} 個 epoch")
    axs[1].invert_yaxis()
    for i,v in enumerate(values):axs[1].text(v+1,i,f"{v:.1f}",va="center",fontsize=11)
    save(fig,"02-six-learning-curves.png")

    fig,axs=plt.subplots(1,2,figsize=(12.5,5.6),layout="constrained")
    cmap=plt.get_cmap("YlGnBu").copy();cmap.set_bad("#f3f5f8")
    for ax,name in zip(axs,["baseline","mas"]):
        a=np.array(methods[name]["task_accuracy_after_phase"]); shown=a.copy();shown[np.triu_indices(5,1)]=np.nan
        im=ax.imshow(shown,vmin=0,vmax=100,cmap=cmap)
        for i in range(5):
            for j in range(i+1):ax.text(j,i,f"{a[i,j]:.1f}",ha="center",va="center",color="white" if a[i,j]>55 else "#172b42")
            ax.add_patch(Rectangle((i-.5,i-.5),1,1,fill=False,edgecolor="#c86e28",lw=2))
        ax.set(xticks=range(5),xticklabels=[f"{a:g}°" for a in angles],
               yticks=range(5),yticklabels=[f"學完 {a:g}°" for a in angles],
               xlabel="這次測哪個角度",title=LABELS[name])
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.78,pad=.04,label="準確率（%）")
    p=output/"03-task-accuracy-matrices.png";fig.savefig(p,dpi=140,bbox_inches="tight");plt.close(fig);files.append(str(p))

    fig,axs=plt.subplots(2,1,figsize=(11,8.5),sharex=True)
    colors=plt.get_cmap("viridis")(np.linspace(.1,.85,5))
    for ax,name in zip(axs,["baseline","mas"]):
        a=np.array([[np.nan if v is None else v for v in row] for row in methods[name]["task_accuracy_per_epoch"]])
        for task,angle in enumerate(angles):ax.plot(x,a[:,task],label=f"{angle:g}°",color=colors[task],lw=2)
        phase(ax);ax.set_ylabel("該角度準確率（%）");ax.set_title(LABELS[name],loc="left",pad=27)
    axs[0].legend(ncol=5,loc="lower left")
    save(fig,"04-each-angle-through-time.png")

    fig,ax=plt.subplots(figsize=(11,5.5))
    ax.plot(x,methods["baseline"]["mean_accuracy"],color=COLORS["baseline"],lw=5,alpha=.5,label="Baseline")
    ax.plot(x,methods["empty_mas"]["mean_accuracy"],color=COLORS["empty_mas"],lw=1.8,ls="--",label="MAS TODO 留白")
    ax.plot(x,methods["mas"]["mean_accuracy"],color=COLORS["mas"],lw=2.3,label="填入四行 MAS TODO")
    phase(ax);ax.legend(loc="lower left");ax.set_title("TODO 留白時，兩條曲線逐點重合",pad=28)
    save(fig,"05-empty-todo.png")

    fig,axs=plt.subplots(1,2,figsize=(12,5.5))
    for ax,key,title in zip(axs,["original_guard_recurrence","last_guard_only_recurrence"],
                             ["原範例：每次加總整串歷史","變體：只接上一次累計值"]):
        a=np.rint(m[key]).astype(int);shown=a.astype(float);shown[np.triu_indices(5,1)]=np.nan
        ax.imshow(shown,cmap=cmap,vmin=0,vmax=8)
        for i in range(5):
            for j in range(i+1):ax.text(j,i,str(a[i,j]),ha="center",va="center",color="white" if a[i,j]>=4 else "#172b42",fontsize=15)
        ax.set(xticks=range(5),xticklabels=[f"F{i+1}" for i in range(5)],
               yticks=range(5),yticklabels=[f"學完任務 {i+1}" for i in range(5)],
               xlabel="該任務新算出的重要性，被加了幾次",title=title)
    save(fig,"06-guard-recurrence.png")

    fig,axs=plt.subplots(1,2,figsize=(12.5,5.5))
    g=m["mas_gradient_reduction"]
    axs[0].bar([0,1,2,3],g["individual_parameter_gradients"]+[g["mean_absolute_per_sample"],g["absolute_mean_batch_gradient"]],
               color=["#aab5c3","#aab5c3","#137f7a","#c86e28"])
    axs[0].axhline(0,color="#687384",lw=.8);axs[0].set(xticks=range(4),xticklabels=["樣本 1","樣本 2","各自取絕對值\n再平均","先平均梯度\n再取絕對值"],ylim=(-.8,1.9),title="MAS：兩筆樣本的權重梯度")
    for i,v in enumerate(g["individual_parameter_gradients"]+[1.,.5]):axs[0].text(i,v+.08 if v>=0 else v-.12,f"{v:g}",ha="center",va="bottom" if v>=0 else "top")
    sc=m["scp_opposite_projections"];z=np.arange(2)
    axs[1].bar(z-.18,sc["original_square_after_mean"][0],width=.36,color="#c86e28",label="原碼：平均後平方")
    axs[1].bar(z+.18,sc["comparison_mean_of_squares"][0],width=.36,color="#137f7a",label="逐方向平方後平均")
    axs[1].set(xticks=z,xticklabels=["權重 1","權重 2"],ylim=(0,4.8),title="SCP：兩個相反的投影方向")
    axs[1].legend(fontsize=10);axs[1].scatter(z-.18,[0,0],color="#c86e28",s=30,zorder=4)
    for i,v in enumerate(sc["comparison_mean_of_squares"][0]):axs[1].text(i+.18,v+.08,f"{v:g}",ha="center")
    save(fig,"07-reduction-order.png")

    trace=m["si_three_step_trace"]
    recorded=[v["recorded_W_before_update"][0] for v in trace]
    full=np.cumsum([v["contribution_of_this_update"][0] for v in trace])
    fig,ax=plt.subplots(figsize=(10,5.3))
    ax.plot([1,2,3],full,"o-",color="#137f7a",lw=2,label="把這一步也算進去")
    ax.plot([1,2,3],recorded,"s--",color="#c86e28",lw=2,label="原呼叫順序記下的 W")
    for step,a,b in zip([1,2,3],full,recorded):
        ax.annotate(f"{a:.6f}",(step,a),xytext=(0,9),textcoords="offset points",ha="center",fontsize=10)
        ax.annotate(f"{b:.6f}",(step,b),xytext=(0,-17),textcoords="offset points",ha="center",fontsize=10)
    ax.set(xticks=[1,2,3],xlim=(.7,3.3),ylim=(-.012,.11),xlabel="完成第幾次參數更新",ylabel="第一個權重的累計貢獻 W",title="SI 的 update 放在 backward 前面，紀錄落後一步")
    ax.legend(loc="upper left",fontsize=10);ax.grid(alpha=.15)
    save(fig,"08-si-update-order.png")

    fig,axs=plt.subplots(1,2,figsize=(14,5.7))
    curve(axs[0],["baseline","mas","mas_last"]);axs[0].legend(loc="lower left",fontsize=10);axs[0].set_title("只改累加方式，重新跑五個任務",pad=28)
    for i,name in enumerate(["baseline","mas","mas_last"]):
        vals=methods[name]["task_accuracy_after_phase"][-1]
        axs[1].plot(angles,vals,"o-",color=COLORS[name],label=LABELS[name],lw=2)
    axs[1].set(xticks=angles,xlabel="最後重測的角度",ylabel="準確率（%）",ylim=(0,100),title="最後的五個角度分開看")
    axs[1].grid(alpha=.15)
    save(fig,"09-accumulation-variant.png")

    fig,axs=plt.subplots(1,2,figsize=(12,5.3),sharex=True)
    for ax,name in zip(axs,["baseline","mas"]):
        first=np.array(methods[name]["first_learned_accuracy"][:-1])
        final=np.array(methods[name]["task_accuracy_after_phase"][-1][:-1])
        for i,(a,b) in enumerate(zip(first,final)):
            ax.plot([a,b],[i,i],color="#b5c0cc",lw=5,zorder=1)
            ax.text(min(a,b)-2,i+.22,f"下降 {a-b:g} 點",fontsize=10)
        ax.scatter(first,range(4),color="#5267b1",s=70,label="剛學完時",zorder=3)
        ax.scatter(final,range(4),color="#137f7a",s=70,label="五任務都學完",zorder=3)
        ax.set(yticks=range(4),yticklabels=[f"{a:g}°" for a in angles[:-1]],xlim=(0,100),ylim=(3.6,-.6),xlabel="該角度準確率（%）",title=LABELS[name]);ax.grid(axis="x",alpha=.15)
    axs[0].legend(loc="lower left",fontsize=10)
    save(fig,"10-forgetting-by-angle.png")

    labels=d["test_labels"]
    recovered=np.flatnonzero((pred["baseline"][0,0]==labels)&(pred["baseline"][-1,0]!=labels)&(pred["mas"][-1,0]==labels))[:6]
    if len(recovered):
        fig,axs=plt.subplots(2,len(recovered),figsize=(max(8,len(recovered)*2),5))
        axs=np.asarray(axs).reshape(2,len(recovered))
        for col,k in enumerate(recovered):
            axs[0,col].imshow(d["test_rotations"][0,k,0],cmap="gray",vmin=0,vmax=1)
            axs[1,col].imshow(d["test_rotations"][-1,k,0],cmap="gray",vmin=0,vmax=1)
            axs[0,col].set_title(f"真值 {labels[k]} · ID {d['test_indices'][k]}",fontsize=11)
            axs[1,col].set_xlabel(f"原角度最後預測\nBaseline {pred['baseline'][-1,0,k]} / MAS {pred['mas'][-1,0,k]}",fontsize=10)
            for row in range(2):axs[row,col].set_xticks([]);axs[row,col].set_yticks([])
        axs[0,0].set_ylabel(f"{angles[0]:g}°",rotation=0,labelpad=20)
        axs[1,0].set_ylabel(f"{angles[-1]:g}°",rotation=0,labelpad=20)
        fig.suptitle("原角度：初學時答對，最後只有 MAS 保住的例子",fontsize=16,y=1.02)
    else:
        baseline_correct=int((pred["baseline"][-1,0]==labels).sum())
        mas_correct=int((pred["mas"][-1,0]==labels).sum())
        fig,ax=plt.subplots(figsize=(10,4))
        ax.axis("off")
        ax.set_title("原角度：初學時答對，最後只有 MAS 保住的例子",fontsize=16,pad=22)
        ax.text(.5,.65,"這次沒有新增保住的樣本",ha="center",va="center",fontsize=22,transform=ax.transAxes)
        ax.text(.5,.35,f"{angles[0]:g}° 最後答對張數\nBaseline {baseline_correct} / {len(labels)}    MAS {mas_correct} / {len(labels)}",
                ha="center",va="center",fontsize=17,linespacing=1.8,transform=ax.transAxes)
    save(fig,"11-retained-examples.png")
    (output/"figure-data.json").write_text(json.dumps({"config":config,"retained_test_positions":recovered.tolist(),"retained_original_test_ids":d["test_indices"][recovered].tolist(),"figures":files},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(files),"output":str(output),"retained_examples":recovered.tolist()},ensure_ascii=False))
    return files

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",default="experiments/output/root-ml2023-hw14/default");p.add_argument("--output",default="experiments/output/root-ml2023-hw14/default/figures");a=p.parse_args()
    make_plots(ROOT/a.input,ROOT/a.output)
