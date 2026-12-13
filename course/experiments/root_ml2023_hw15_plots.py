"""Figures generated from the current HW15 run."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import root_ml2023_hw15 as m
plt.rcParams["font.family"]=["Microsoft JhengHei","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False
COLORS=["#167da1","#d58535","#4c8055"]

def save(fig,directory,name):
    p=Path(directory);p.mkdir(parents=True,exist_ok=True)
    dest=p/(name+".png");fig.savefig(dest,dpi=130);plt.close(fig);return dest.as_posix()

def budget(data,directory):
    rows=data["rows"];x=np.arange(len(rows))
    fig,ax=plt.subplots(figsize=(10,4.8),constrained_layout=True)
    bars=ax.bar(x,[r["outer_updates_30_epochs"] for r in rows],
                color=["#ad554d" if not r["validation_can_form_5way_task"] else COLORS[0] for r in rows])
    ax.bar_label(bars,padding=3)
    ax.set_xticks(x,[str(r["total_class_folders"]) for r in rows])
    ax.set(xlabel="切分前的字元資料夾數",ylabel="30個epoch的outer更新次數",ylim=(0,138),
           title="照原程式計算：相同30個epoch，實際訓練量跟著資料量改變")
    ax.text(.01,.93,"20類的valid只剩4類，drop_last後組不成5-way任務",transform=ax.transAxes,color="#ad554d")
    ax.grid(axis="y",alpha=.2)
    return save(fig,directory,"01-source-update-budget")

def episode(plan,directory):
    fig,ax=plt.subplots(2,5,figsize=(11,4.8),constrained_layout=True)
    for r,side in enumerate(["support","query"]):
        for j,row in enumerate(plan[side]):
            ax[r,j].imshow(m.read_image(row["path"]).squeeze(),cmap="gray",vmin=0,vmax=1)
            ax[r,j].set_title(f"{side} / local {row['label']}",fontsize=11);ax[r,j].axis("off")
    fig.suptitle("本次真實episode：同一欄是同字元的兩種筆跡")
    return save(fig,directory,"02-real-episode")

def pool_results(arms,directory):
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    for color,name in zip(COLORS,["pool20","pool80","pool320"]):
        r=arms[name];vals=r["validations"];label=f"{r['pool']}類"
        ax[0].plot([v["update"] for v in vals],[v["loss"] for v in vals],"o-",color=color,label=label)
        ax[1].plot([v["update"] for v in vals],[100*v["accuracy"] for v in vals],"o-",color=color,label=label)
        b=r["best"];ax[0].plot(b["update"],b["loss"],"*",color=color,markersize=14)
    ax[0].set(ylabel="固定valid query CE",title="星號：按最低CE選中的checkpoint")
    ax[1].set(ylabel="固定valid正確率（%）",title=f"每點都用相同{len(arms['pool80']['best']['records'])}個task、{arms['pool80']['best']['query_images']}張query",ylim=(0,100))
    for a in ax:a.set_xlabel("outer更新次數");a.grid(alpha=.2);a.legend()
    fig.suptitle(f"只改可抽的字元池：FOMAML、同初始化、同{arms['pool80']['training_episodes']}個episode預算")
    return save(fig,directory,"03-pool-validation")

def task_distribution(arms,directory):
    fig,ax=plt.subplots(figsize=(10,4.8),constrained_layout=True)
    x=np.arange(6);width=.24
    for i,(color,name) in enumerate(zip(COLORS,["pool20","pool80","pool320"])):
        r=arms[name];correct=[sum(a==b for a,b in zip(v["labels"],v["predictions"])) for v in r["heldout"]["records"]]
        counts=np.bincount(correct,minlength=6)
        bars=ax.bar(x+(i-1)*width,counts,width,color=color,label=f"{r['pool']}類；總計{r['heldout']['correct']}/{r['heldout']['query_images']}")
        ax.bar_label(bars,fontsize=9,padding=2)
    ax.set_xticks(x);ax.set(xlabel="一個task的5張query答對幾張",ylabel="heldout task數",
                           title=f"選好checkpoint後，{len(arms['pool80']['heldout']['records'])}個新字元任務的逐任務結果")
    ax.set_ylim(0,max(b.get_height() for b in ax.patches)+6);ax.legend();ax.grid(axis="y",alpha=.2)
    return save(fig,directory,"04-heldout-task-distribution")

def scalar(data,directory):
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    for a,h in zip(ax,[1.,8.]):
        for color,obj,label in [(COLORS[0],"last","只用最後一步query loss"),(COLORS[1],"mean","各步query loss等權平均")]:
            rows=[r for r in data["rows"] if r["curvature"]==h and r["objective"]==obj]
            a.semilogy([r["steps"] for r in rows],[abs(r["outer_gradient"]) for r in rows],"o-",color=color,label=label)
        a.set(title=f"support曲率h={h:g}；每步導數1−αh={1-.4*h:g}",xlabel="support更新步數",ylabel="外層梯度絕對值")
        a.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:.0e}"));a.grid(alpha=.2);a.legend(fontsize=9)
    fig.suptitle("一個參數的精確例子：θ₀=0、support目標1、query目標2、α=.4")
    return save(fig,directory,"05-scalar-gradient-chain")

def step_weights(arm,directory):
    rows=arm["history"];n=len(rows[0]["step_weights"])
    fig,ax=plt.subplots(figsize=(10,4.8),constrained_layout=True)
    for i in range(n):
        ax.plot([r["update"] for r in rows],[r["step_weights"][i] for r in rows],
                label=f"第{i+1}步query loss",linestyle=["-","--",":"][i%3],linewidth=2)
    ax.set(xlabel="正在執行的outer update",ylabel="loss權重",ylim=(-.03,1.07),
           title="這次的MSL排程：前半段由等權，逐漸轉到最後一步")
    ax.legend();ax.grid(alpha=.2)
    return save(fig,directory,"06-multistep-loss-weights")

def multistep_results(arms,directory):
    names=["maml-last","maml-msl"];labels=["只用最後一步","MSL逐漸轉到最後一步"]
    fig,ax=plt.subplots(1,3,figsize=(15,4.8),constrained_layout=True)
    for color,name,label in zip(COLORS,names,labels):
        r=arms[name];v=r["validations"];h=r["history"]
        ax[0].plot([z["update"] for z in v],[z["loss"] for z in v],"o-",color=color,label=label)
        ax[1].semilogy([z["update"] for z in h],[z["gradient_norm"] for z in h],color=color,label=label)
    for a in ax[:2]:a.set_xlabel("outer更新次數");a.grid(alpha=.2);a.legend(fontsize=8)
    ax[0].set(ylabel="固定valid CE",title="固定同一批驗證任務")
    ax[1].set(ylabel="outer梯度L2 norm",title="每次實際訓練更新的梯度")
    ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:.1g}"))
    support=[arms[n]["training_support_forwards"] for n in names];query=[arms[n]["training_query_forwards"] for n in names]
    ax[2].bar(labels,support,label="support forward",color=COLORS[0])
    ax[2].bar(labels,query,bottom=support,label="query forward",color=COLORS[1])
    for i,(s,q) in enumerate(zip(support,query)):ax[2].text(i,s+q+10,f"{s+q}",ha="center")
    ax[2].set(ylabel="訓練時逐task forward次數",title="相同更新與episode預算；額外query有成本")
    ax[2].set_ylim(0,max(s+q for s,q in zip(support,query))*1.16);ax[2].legend(fontsize=8)
    ax[2].tick_params(axis="x",labelsize=9)
    fig.suptitle(f"80類池、完整MAML、每個task做{arms['maml-last']['train_inner_steps']}次support更新")
    return save(fig,directory,"07-multistep-training")

def gradients(rows,directory):
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    for color,method,label in [(COLORS[0],"maml","完整MAML"),(COLORS[1],"fomaml","FOMAML")]:
        ax[0].semilogy([r["steps"] for r in rows],[r[method]["gradient_norm"] for r in rows],"o-",color=color,label=label)
    ax[0].set(ylabel="起始112,261個參數的梯度L2 norm",title="同一個真實episode、同一份未訓練起點");ax[0].legend()
    ax[1].plot([r["steps"] for r in rows],[r["gradient_cosine"] for r in rows],"o-",color=COLORS[2])
    ax[1].axhline(0,color="#999",linewidth=1);ax[1].set(ylabel="兩份梯度的cosine",ylim=(-1.05,1.05),title="方向差異也隨inner步數改變")
    for a in ax:a.set_xlabel("support更新步數");a.set_xticks([1,2,3,5]);a.grid(alpha=.2)
    return save(fig,directory,"08-real-gradient-directions")

def official(test,directory):
    task=test["preview"][0];task_id=task["task_id"]
    fig,ax=plt.subplots(2,5,figsize=(11,5),constrained_layout=True)
    for r,side in enumerate(["support","query"]):
        for j in range(5):
            path=f"Omniglot-test/{side}/{task_id:04d}/image_{j}.png"
            ax[r,j].imshow(m.read_image(path).squeeze(),cmap="gray",vmin=0,vmax=1);ax[r,j].axis("off")
            title=f"support label {j}" if r==0 else f"id={5*task_id+j}；預測{task['predictions'][j]}"
            ax[r,j].set_title(title,fontsize=11)
    fig.suptitle(f"官方task {task_id:04d}：以support適應{test['support_steps']}步後，預測五張query")
    return save(fig,directory,"09-official-task-predictions")
