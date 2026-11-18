"""Figures recomputed from the executed role-question experiment."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"]=[font_manager.FontProperties(fname=str(FONT)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"figure.facecolor":"#fbfaf7","axes.facecolor":"#fbfaf7","savefig.facecolor":"#fbfaf7"})
BLUE="#286b92";ORANGE="#b85b36";GREEN="#27735b";GRAY="#707478"
LABELS={"AB":"先 A，後 B","BA":"先 B，後 A","interleaved":"A / B 交錯","freeze_A":"學完 A 後停止更新"}
QT=["A：誰送出","B：誰收到"]

def save(fig,folder,name):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    p=folder/name;fig.savefig(p,dpi=130,bbox_inches="tight");plt.close(fig);return p

def role_features(study,math,folder):
    n=study["config"]["people"];names=study["data"]["names"]
    rows=math["collision"]["example_rows"];full=[];collapsed=[];labels=[]
    for r in rows:
        x=np.zeros(2*n+6);x[r["giver"]]=1;x[n+r["receiver"]]=1;x[2*n+r["object"]]=1;x[2*n+4+r["task"]]=1
        full.append(x);collapsed.append(np.r_[x[:n]+x[n:2*n],x[2*n:]])
        labels.append(f'{names[r["giver"]]} → {names[r["receiver"]]}\n答案 {r["answer"]}')
    fig,axes=plt.subplots(2,1,figsize=(12,5.5),layout="constrained")
    ft=[f"送:{x}" for x in names]+[f"收:{x}" for x in names]+study["data"]["objects"]+["問送者","問收者"]
    ct=names+study["data"]["objects"]+["問送者","問收者"]
    for ax,data,cols,title in zip(axes,[full,collapsed],[ft,ct],["分開存放送者、收者：兩筆輸入不同","把兩個角色欄位相加：兩筆輸入相同"]):
        ax.imshow(data,cmap="Blues",vmin=0,vmax=1,aspect="auto")
        ax.set_xticks(range(len(cols)),cols,rotation=48,ha="right",fontsize=9);ax.set_yticks([0,1],labels,fontsize=11);ax.set_title(title,loc="left")
        for i,row in enumerate(data):
            for j,v in enumerate(row):ax.text(j,i,str(int(v)),ha="center",va="center",color="white" if v else "#555",fontsize=9)
    fig.suptitle(f'角色欄位遺失後，{math["collision"]["feature_groups"]} 組輸入各有兩個相反答案')
    return save(fig,folder,"01-role-fields.png")

def history(study,math,folder):
    fig,axes=plt.subplots(2,2,figsize=(12,7.4),layout="constrained")
    for ax,arm in zip(axes.flat,["AB","BA","interleaved","freeze_A"]):
        h=study["arms"][arm]["history"]
        for q,c in enumerate([BLUE,ORANGE]):ax.plot([r["step"] for r in h],[100*r["tasks"][q]["accuracy"] for r in h],color=c,label=QT[q],linewidth=2)
        if arm in ["AB","BA"]:ax.axvline(study["config"]["steps_per_task"],color=GRAY,linestyle=":",linewidth=1)
        ax.set(xlabel="已完成的梯度更新次數",ylabel="固定測試集正確率 (%)",ylim=(-4,104),title=LABELS[arm])
        ax.grid(alpha=.18)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False,fontsize=11)
    return save(fig,folder,"02-training-history.png")

def matrices(study,math,folder):
    fig,axes=plt.subplots(2,2,figsize=(10,7.5),layout="constrained")
    rownames={"AB":["初始化","學完 A","學完 B"],"BA":["初始化","學完 B","學完 A"],"interleaved":["初始化","交錯半程","交錯結束"],"freeze_A":["初始化","學完 A","停止更新後"]}
    for ax,arm in zip(axes.flat,rownames):
        data=100*np.array(study["arms"][arm]["matrix"])
        im=ax.imshow(data,cmap="Blues",vmin=0,vmax=100,aspect="auto")
        ax.set_xticks([0,1],QT);ax.set_yticks(range(3),rownames[arm]);ax.set_title(LABELS[arm])
        for i in range(3):
            for j in range(2):ax.text(j,i,f"{data[i,j]:.1f}%",ha="center",va="center",color="white" if data[i,j]>55 else "#222",fontsize=15)
    fig.suptitle("每個檢查點都重測兩種題型；四張表的欄位順序固定")
    return save(fig,folder,"03-checkpoint-matrices.png")

def probabilities(study,math,folder):
    chosen=[study["arms"]["AB"]["stages"][i] for i in range(3)]+[study["arms"]["interleaved"]["stages"][-1]]
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout="constrained")
    for q,ax in enumerate(axes):
        data=np.array([s["tasks"][q]["probe_probabilities"] for s in chosen])
        im=ax.imshow(data,cmap="YlGnBu",vmin=0,vmax=1,aspect="auto")
        ax.set_xticks(range(study["config"]["people"]),study["data"]["names"])
        ax.set_yticks(range(4),["初始化","A→B：學完 A","A→B：學完 B","交錯：訓練結束"])
        correct=chosen[0]["tasks"][q]["probe_row"]["answer"]
        ax.set_title(f"{QT[q]}；正確答案 {correct}",loc="left")
        for i,row in enumerate(data):
            for j,v in enumerate(row):ax.text(j,i,f"{100*v:.1f}%",ha="center",va="center",color="white" if v>.5 else "#222",fontsize=11)
    fig.suptitle(chosen[0]["tasks"][0]["probe_row"]["story"])
    return save(fig,folder,"04-answer-probabilities.png")

def gradient_step(study,math,folder):
    g=study["gradient"];fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,key,title,color in zip(axes,["old","new"],["A：舊題訓練損失","B：新題訓練損失"],[BLUE,ORANGE]):
        v=[g[key+"_first_order_loss_change"],g[key+"_actual_loss_change"]]
        ax.bar(["一階近似","真的更新一步"],v,color=[GRAY,color],width=.55)
        lo=min(0,*v);hi=max(0,*v);pad=max((hi-lo)*.28,1e-5)
        ax.set_ylim(lo-pad,hi+pad);ax.axhline(0,color=GRAY,linewidth=.8)
        for i,x in enumerate(v):ax.text(i,x,f"{x:+.6f}",ha="center",va="bottom" if x>=0 else "top",fontsize=12)
        ax.set_title(title);ax.set_ylabel("交叉熵變化（更新後 - 更新前）")
    fig.suptitle(f'固定 A 檢查點，使用全部 B 訓練資料更新一次；梯度內積 {g["dot"]:.5f}')
    return save(fig,folder,"05-one-new-step.png")

def cost(study,math,folder):
    c=math["cost"];rows=c["by_task"];x=np.array([r["task"] for r in rows])
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for key,label,color in [("all_data_cumulative","每輪重讀所有資料",ORANGE),("new_only_cumulative","每輪只讀新資料",BLUE),("buffer_cumulative","新資料＋固定舊資料容量",GREEN)]:
        axes[0].plot(x,[r[key] for r in rows],label=label,color=color,linewidth=2)
    axes[0].set(xscale="log",yscale="log",xlabel="已到來的任務數（對數）",ylabel="累計讀取的樣本次數（對數）",title="每輪都重新訓練：把各輪成本加起來")
    for key,label,color in [("all_data_bytes","累積全部資料",ORANGE),("buffer_old_bytes","固定舊資料容量",GREEN),("independent_model_bytes","每任務存一個模型",BLUE),("shared_model_bytes","共用一個模型",GRAY)]:
        y=np.array([r[key] for r in rows])/2**20;valid=y>0
        axes[1].plot(x[valid],y[valid],label=label,color=color,linewidth=2)
    axes[1].set(xscale="log",yscale="log",xlabel="已到來的任務數（對數）",ylabel="MiB（對數；1 MiB = 2^20 bytes）",title="資料與參數各自占用多少空間")
    for ax in axes:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}"));ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}"))
        ax.grid(alpha=.18);ax.legend(fontsize=9)
    return save(fig,folder,"06-online-cost.png")

def weighting(study,math,folder):
    x=np.linspace(0,1,101);fig,ax=plt.subplots(figsize=(10,5.5))
    fig.subplots_adjust(left=.09,right=.98,bottom=.29,top=.88)
    share=math["weighted_report"][0]["giver_share"]
    for arm,color in [("AB",ORANGE),("BA",BLUE),("interleaved",GREEN)]:
        a,b=study["arms"][arm]["matrix"][-1];y=100*(x*a+(1-x)*b);current=100*(share*a+(1-share)*b)
        ax.plot(x*100,y,color=color,linewidth=2,label=f"{LABELS[arm]}：目前加權 {current:.1f}%")
        ax.scatter([share*100],[current],color=color,zorder=5,s=45)
    ax.axvline(share*100,color=GRAY,linestyle=":",label=f"目前 A 題占 {share:.0%}")
    ax.axvline(50,color="#999",linestyle="--",linewidth=.8,label="兩題型等權重")
    ax.set(xlabel="報表中 A（送者題）的權重 (%)",ylabel="加權正確率 (%)",ylim=(-3,104),xlim=(0,100),title="同一個檢查點，換一組題型權重就得到另一個總分")
    ax.grid(alpha=.18);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2,fontsize=10)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    p=folder/"07-report-weights.png";fig.savefig(p,dpi=130);plt.close(fig);return p

def exposure(study,math,folder):
    arms=list(study["arms"]);a=np.array([study["arms"][k]["examples_seen"][0] for k in arms]);b=np.array([study["arms"][k]["examples_seen"][1] for k in arms])
    fig,ax=plt.subplots(figsize=(10,4.8),layout="constrained");x=np.arange(len(arms))
    ax.bar(x,a,color=BLUE,label=QT[0]);ax.bar(x,b,bottom=a,color=ORANGE,label=QT[1])
    cap=max(a+b)*1.24;ax.set_ylim(0,cap)
    for i,k in enumerate(arms):
        ax.text(i,a[i]+b[i]+cap*.025,f'{study["arms"][k]["updates"]} 次更新\n{a[i]+b[i]:,} 次樣本出現',ha="center",va="bottom",fontsize=11)
        if a[i]:ax.text(i,a[i]/2,f"{a[i]:,}",ha="center",va="center",color="white")
        if b[i]:ax.text(i,a[i]+b[i]/2,f"{b[i]:,}",ha="center",va="center",color="white")
    ax.set_xticks(x,[LABELS[k] for k in arms]);ax.set_ylabel("樣本出現次數（抽樣允許重複）")
    ax.set_title("三種訓練順序共用每題型的批次；凍結組在 A 結束後停止");ax.legend(loc="upper right",fontsize=10)
    return save(fig,folder,"08-exposure-budget.png")

PLOTS=[role_features,history,matrices,probabilities,gradient_step,cost,weighting,exposure]
def render_all(study,math,folder):
    return [f(study,math,folder) for f in PLOTS]

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("study");p.add_argument("--output",required=True);a=p.parse_args()
    path=Path(a.study);study=json.loads(path.read_text(encoding="utf-8"));math=json.loads((path.parent/"mechanics.json").read_text(encoding="utf-8"))
    print(json.dumps([str(x) for x in render_all(study,math,a.output)],ensure_ascii=False))
