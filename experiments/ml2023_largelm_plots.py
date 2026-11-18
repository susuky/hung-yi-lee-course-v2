"""Figures for the currently computed 2023 scaling/data examples."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.font_manager import fontManager
FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists(): fontManager.addfont(str(FONT))
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":11,
                     "axes.unicode_minus":False,"figure.facecolor":"white"})
BLUE,ORANGE,GREEN,GRAY="#2766a2","#c26a24","#187f66","#66717f"

def readable_log_axes(fig):
    for ax in fig.axes:
        if ax.get_xscale()=="log": ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos: f"{v:g}"))
        if ax.get_yscale()=="log": ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos: f"{v:g}"))

def save(fig,folder,name):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name+".png");readable_log_axes(fig)
    fig.savefig(path,dpi=145,bbox_inches="tight",facecolor="white")
    plt.close(fig);return path

def powerlaws(r,folder):
    a=r["powerlaws"];fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,x,y,title in [(axes[0],a["parameter_counts"],a["parameter_limited_nats"],"增加參數 N；資料與計算充足"),
                         (axes[1],a["token_counts"],a["data_limited_nats"],"增加訓練 tokens D；模型容量充足")]:
        ax.loglog(x,y,color=BLUE,lw=2);ax.set_xlabel("參數數量" if ax==axes[0] else "訓練 token 數")
        ax.set_ylabel("下一詞交叉熵（nats）");ax.set_title(title);ax.grid(alpha=.2,which="both")
    fig.suptitle("兩條各有條件的 power law",fontsize=16);readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.93))
    return save(fig,folder,"01-conditional-powerlaws")

def threshold(r,folder):
    a=r["scoring"];x=a["synthetic_scale"];fig,axes=plt.subplots(1,2,figsize=(11.5,4.8))
    axes[0].plot(x,a["gold_probability"],color=BLUE,label="正解機率")
    axes[0].step(x,a["greedy_exact_match"],where="post",color=ORANGE,label="選項答對：0 或 1")
    axes[0].axhline(.5,color=GRAY,ls=":",label="二選一的切換點")
    axes[1].plot(x,a["gold_probability"],label="單一 token 正確率",color=BLUE)
    axes[1].plot(x,a["independent_10_token_success"],label="10 個都對：q 的 10 次方",color=ORANGE)
    for ax in axes:ax.set_xlabel("手設的連續尺度");ax.set_ylabel("機率／得分");ax.set_ylim(-.04,1.04);ax.legend(fontsize=9);ax.grid(alpha=.2)
    axes[0].set_title("同一條平滑機率，經過硬門檻");axes[1].set_title("每一步獨立、同正確率的十步例子")
    fig.suptitle("評分方式會改變曲線看起來有多突然",fontsize=16);readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.93))
    return save(fig,folder,"02-score-threshold")

def accuracy_ppl(r,folder):
    a=r["scoring"]["models"];fig,axes=plt.subplots(1,2,figsize=(10.8,4.8));x=np.arange(4)
    for name,offset,color in [("A",-.18,BLUE),("B",.18,ORANGE)]:
        axes[0].bar(x+offset,a[name]["gold_probabilities"],width=.36,label=name,color=color)
    axes[0].axhline(.5,color=GRAY,ls=":");axes[0].set_xticks(x,["第1題","第2題","第3題","第4題"])
    axes[0].set_ylabel("正解機率");axes[0].set_ylim(0,1.05);axes[0].legend();axes[0].set_title("A 的第4題把正解壓到 0.01")
    for i,name in enumerate(["A","B"]):
        v=a[name];axes[1].bar(i,v["perplexity"],color=[BLUE,ORANGE][i])
        axes[1].text(i,v["perplexity"]+.08,f"PPL {v['perplexity']:.3f}\n答對 {v['correct']}/{v['count']}",ha="center",va="bottom")
    axes[1].set_xticks([0,1],["A","B"]);axes[1].set_ylim(0,max(z["perplexity"] for z in a.values())*1.35)
    axes[1].set_ylabel("Perplexity，較低較好");axes[1].set_title("四個位置的 −log p 先平均，再取 exp")
    fig.suptitle("3/4 題答對，PPL 仍可比 2/4 題差",fontsize=16);readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.93))
    return save(fig,folder,"03-accuracy-and-perplexity")

def calibration(r,folder):
    a=r["calibration"];fig,axes=plt.subplots(2,2,figsize=(10.7,9))
    for row,(key,label) in enumerate([("raw","原始 logits"),("temperature","溫度縮放")]):
        v=a["variants"][key]
        for col,(measure,title) in enumerate([("top_prediction","每題取最高分選項"),("all_options","每題的兩個選項都放入")]):
            m=v[measure];ax=axes[row,col];ax.plot([0,1],[0,1],ls=":",color=GRAY)
            ax.plot([b["confidence"] for b in m["bins"]],[b["frequency"] for b in m["bins"]],"o-",color=BLUE if col==0 else ORANGE)
            ax.set(xlim=(0,1),ylim=(-.04,1.04),xlabel="桶內平均機率",ylabel="桶內正例比例")
            ax.set_title(f"{label} T={v['temperature']:g}｜{title}\nn={m['count']}，10 個等人數桶；加權 gap={m['ece']:.4f}",fontsize=10)
            ax.grid(alpha=.15)
    fig.suptitle("同一批 20 題，分母與分桶對象會改變校準讀數",fontsize=16)
    readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.95));return save(fig,folder,"04-calibration-denominators")

def hindsight(r,folder):
    a=r["hindsight"];fig,axes=plt.subplots(1,2,figsize=(10.8,4.8))
    for ax,prefix,title in [(axes[0],"demo","提示裡的示例"),(axes[1],"query","要作答的正式題")]:
        total=a[prefix+"_count"];counts=[a[prefix+"_ev_correct"],a[prefix+"_realized_correct"]]
        ax.bar([0,1],[v/total for v in counts],color=[BLUE,ORANGE])
        for i,v in enumerate(counts):ax.text(i,v/total+.03,f"{v:,}/{total:,}",ha="center")
        ax.set_xticks([0,1],["算期望值","只看最後輸贏"]);ax.set_ylim(0,1.16);ax.set_ylabel("依原資料標籤答對的比例");ax.set_title(title)
    fig.suptitle(f"同一個結果捷徑：示例全對，正式 {a['rows']} 題全錯",fontsize=16)
    readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.92));return save(fig,folder,"05-hindsight-rules")

def allocation(r,folder):
    a=r["allocation"];n=np.array(a["parameters"])/1e9;d=np.array(a["tokens"])/1e12;o=a["optimum"]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.8))
    axes[0].semilogx(n,a["loss"],color=BLUE);axes[0].scatter(o["parameters"]/1e9,o["predicted_nats"],color=ORANGE,zorder=5)
    axes[0].annotate(f"{o['parameters']/1e9:.2f}B\n{o['predicted_nats']:.4f} nats",(o["parameters"]/1e9,o["predicted_nats"]),xytext=(18,25),textcoords="offset points",arrowprops={"arrowstyle":"->","color":GRAY})
    axes[0].set(xlabel="模型參數（B）",ylabel="公開係數算出的 loss",title="模型太大，剩下可讀資料會變少")
    axes[1].loglog(n,d,color=GREEN);axes[1].scatter(o["parameters"]/1e9,o["training_tokens"]/1e12,color=ORANGE)
    axes[1].set(xlabel="模型參數（B）",ylabel="可讀訓練 tokens（T）",title="同一預算：D = C / (6N)")
    for ax in axes:ax.grid(alpha=.2,which="both")
    fig.suptitle(f"代入 Chinchilla Eq.10 的刊印係數｜C={a['flops_budget']:.3g} FLOPs",fontsize=15)
    readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.92));return save(fig,folder,"06-compute-allocation")

def repetition(r,folder):
    a=r["data"];names=list(a["training_counts"]);fig,axes=plt.subplots(1,2,figsize=(10.5,4.5))
    counts=[a["training_counts"][k] for k in names];weights=[a["training_weights"][k] for k in names]
    axes[0].bar(names,counts,color=[ORANGE,BLUE,GREEN])
    for i,v in enumerate(counts):axes[0].text(i,v+.5,str(v),ha="center")
    axes[0].set(title=f"A 重複 {a['repeat_count']} 次；B、C 各一次",ylabel="訓練串中的 token 次數",ylim=(0,max(counts)*1.2))
    axes[1].bar(names,weights,color=[ORANGE,BLUE,GREEN]);axes[1].axhline(1/len(names),ls=":",color=GRAY,label="各文件只出現一次")
    for i,v in enumerate(weights):axes[1].text(i,v+.02,f"{v:.1%}",ha="center")
    axes[1].set(title="按 token 抽樣時的文件權重",ylabel="抽到該文件的比例",ylim=(0,1.03));axes[1].legend()
    fig.suptitle(f"{a['training_total_tokens']} 個訓練 token 次數，來自 {a['unique_token_total']} 個文件內 token",fontsize=15)
    readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.92));return save(fig,folder,"07-repeat-weights")

def coverage(r,folder):
    a=r["data"];fig,axes=plt.subplots(2,1,figsize=(12,5.2))
    for ax,row in zip(axes,a["generated"]):
        covered=np.array(row["covered"]);n=len(covered)
        ax.imshow(covered[None,:],cmap="Blues",vmin=0,vmax=1,aspect="auto",extent=(-.5,n-.5,-.5,.5))
        ax.set_xticks(range(n),row["tokens"],rotation=25,ha="right");ax.set_yticks([])
        for j,v in enumerate(covered):ax.text(j,0,"已見" if v else "新",ha="center",color="white" if v else "#263b50",fontsize=9)
        ax.set_title(f"{row['matched_windows']} 個重疊視窗，聯集涵蓋 {row['covered_tokens']}/{row['total_tokens']} 個詞")
    fig.suptitle(f"{a['window']} 詞精確匹配：token 覆蓋率 {a['covered_fraction']:.2%}，句子含匹配率 {a['sequence_fraction']:.0%}",fontsize=15)
    readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.92),h_pad=2);return save(fig,folder,"08-overlap-denominator")

def routing(r,folder):
    a=r["switch"];p=np.array(a["router_probabilities"]);fig,axes=plt.subplots(1,2,figsize=(10.8,4.8))
    axes[0].imshow(p,cmap="Blues",vmin=0,vmax=1)
    for i in range(4):
        for j in range(4):
            axes[0].text(j,i,f"{p[i,j]:.3f}"+(" ←" if a["selected_experts"][i]==j else ""),ha="center",va="center",color="white" if p[i,j]>.5 else "#16324b")
    axes[0].set_xticks(range(4),[f"expert {j+1}" for j in range(4)]);axes[0].set_yticks(range(4),[f"token {i+1}" for i in range(4)])
    axes[0].set_title("每個 token 選 gate 最大的一位")
    x=np.arange(4);axes[1].bar(x-.18,a["requested_load"],.36,label="想送入的 tokens",color=ORANGE)
    axes[1].bar(x+.18,a["processed_load"],.36,label="容量內實際處理",color=BLUE)
    axes[1].axhline(a["capacity"],color=GRAY,ls=":",label=f"每位容量 {a['capacity']}")
    axes[1].set_xticks(x,[str(j+1) for j in x]);axes[1].set_xlabel("Expert 編號");axes[1].set_ylabel("Token 數")
    axes[1].set_ylim(0,max(a["requested_load"])+1);axes[1].legend(fontsize=9)
    axes[1].set_title(f"capacity factor={a['capacity_factor']:g}，溢出 {a['overflow_tokens']} 個")
    fig.suptitle("稀疏路由同時影響計算量與批次分配",fontsize=16);readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.92))
    return save(fig,folder,"09-switch-routing")

def router_gradient(r,folder):
    a=r["switch"];fig,axes=plt.subplots(1,2,figsize=(10.8,4.7));x=np.arange(4)
    for ax,key,title,color in [(axes[0],"first_token_expert_gradients","對四位 expert 輸出的導數",BLUE),
                              (axes[1],"first_token_router_gradient","對四個 router logits 的導數",ORANGE)]:
        vals=a[key];ax.bar(x,vals,color=color);ax.axhline(0,color=GRAY,lw=.8)
        for i,v in enumerate(vals):ax.text(i,v+(.025 if v>=0 else -.025),f"{v:.4f}",ha="center",va="bottom" if v>=0 else "top")
        ax.set_xticks(x,[str(j+1) for j in x]);ax.set_title(title);ax.margins(y=.25)
    chosen=a["selected_experts"][0]+1
    fig.suptitle(f"第一個 token 選 expert {chosen}：gate 仍連著 softmax 的梯度",fontsize=15)
    readable_log_axes(fig);fig.tight_layout(rect=(0,0,1,.92));return save(fig,folder,"10-switch-gradients")

PLOTS=[powerlaws,threshold,accuracy_ppl,calibration,hindsight,allocation,repetition,coverage,routing,router_gradient]
def all_plots(result,folder): return [f(result,folder) for f in PLOTS]
