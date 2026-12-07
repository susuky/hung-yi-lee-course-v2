"""Render all ten figures directly from saved numerical results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE=Path(__file__).resolve().parent
FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"]=[font_manager.FontProperties(fname=str(FONT)).get_name(), "DejaVu Sans"]
plt.rcParams.update({
    "font.size":11,"axes.titlesize":13,"axes.labelsize":11,
    "axes.spines.top":False,"axes.spines.right":False,
    "axes.unicode_minus":False,"figure.facecolor":"white",
    "axes.facecolor":"white","savefig.facecolor":"white",
    "legend.frameon":False})
BLUE="#2867a2";ORANGE="#d27630";GREEN="#248270";PURPLE="#8064ad";GRAY="#68737b"
MANIFEST=[]

def arr(x): return np.asarray(x,dtype=float)

def save(fig,name,title,alt,caption,groups):
    fig.savefig(HERE/name,dpi=160,bbox_inches="tight")
    plt.close(fig)
    MANIFEST.append(dict(file=name,title=title,alt=alt,caption=caption,groups=groups))

def make_figures():
    e=json.loads((HERE/"results.json").read_text(encoding="utf-8"))["examples"]

    x=e["mc_td"];t=np.arange(3);w=.34
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.2),layout="constrained")
    for a,key1,key2,title in [
        (ax[0],"mc_returns","td_targets","先比較這一步要追的目標"),
        (ax[1],"mc_updated","td_updated","再用 α = 0.1 更新")]:
        a.bar(t-w/2,x[key1],w,color=BLUE,label="Monte Carlo")
        a.bar(t+w/2,x[key2],w,color=ORANGE,label="TD(0)")
        for j,k in enumerate([key1,key2]):
            for i,v in enumerate(x[k]):
                a.text(i+(-w/2 if j==0 else w/2),v+.06,f"{v:.3f}".rstrip("0").rstrip("."),
                       ha="center",va="bottom",fontsize=10)
        a.set(xticks=t,xticklabels=["s₀","s₁","s₂"],title=title,ylabel="值")
        a.set_ylim(0,max(x[key1]+x[key2])*1.18);a.legend()
    save(fig,"01-mc-td.png","MC 與 TD 的目標",
         "三個狀態的 MC 目標為 5.23、4.7、3；TD 目標為 3.7、5.6、3，右圖列出更新值。",
         "同一條獎勵序列，MC 等到後面的獎勵都到齊；TD 在下一個狀態先接上目前的估值。最後一筆已到終點，兩種目標都是 3。",
         ["mc_td"])

    x=e["double"]
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.6),layout="constrained")
    a=np.arange(2)
    ax[0].bar(a-.18,x["online_next_q"],.36,color=BLUE,label="online：選動作")
    ax[0].bar(a+.18,x["target_next_q"],.36,color=ORANGE,label="target：估分")
    ax[0].set(xticks=a,xticklabels=["動作 1","動作 2"],ylabel="下一狀態的 Q",
              title="Double 選第 2 個，再讀 target 的 3",ylim=(0,6.3))
    ax[0].text(.03,.96,"r = 1，γ = 0.9\nDQN 目標 = 4.6\nDouble 目標 = 3.7",
               transform=ax[0].transAxes,va="top",fontsize=10)
    ax[0].legend(loc="upper right")
    bias=x["exact_bias_demo"]
    ax[1].bar([0,1],[bias["expected_max"],bias["expected_independent_evaluation"]],
              color=[ORANGE,GREEN],width=.6)
    ax[1].axhline(0,color=GRAY,lw=1)
    ax[1].set(xticks=[0,1],xticklabels=["同一估計選與評","獨立估計選、評"],
              title="16 個等機率案例的精確平均",ylabel="估計值的期望",ylim=(-.08,.7))
    ax[1].text(0,.52,"0.5",ha="center");ax[1].text(1,.025,"0",ha="center")
    ax[1].text(.5,.91,"兩個真 Q 都是 0；誤差各為 ±1",
               transform=ax[1].transAxes,ha="center",fontsize=10)
    save(fig,"02-dqn-double.png","選動作與評分分開",
         "左圖 online Q 為 2、5，target Q 為 4、3；右圖枚舉獨立誤差後，同估計最大值平均 0.5，獨立評分平均 0。",
         "左邊直接算 Double target；右邊把兩組獨立的正負誤差全部列舉，讓最大值偏差從數字裡出現。",
         ["double"])

    x=e["per"];m=x["main"];ids=np.arange(4)
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.6),layout="constrained")
    ax[0].bar(ids,m["probabilities"],color=BLUE)
    ax[0].axhline(.25,color=GRAY,linestyle="--",label="均勻抽樣 0.25")
    ax[0].set(xticks=ids,xticklabels=["1","2","3","4"],xlabel="buffer 中的樣本",
              ylabel="抽中機率",title="priority = (1, 2, 4, 1)",ylim=(0,.6))
    ax[0].legend()
    for i,v in enumerate(m["probabilities"]):ax[0].text(i,v+.02,f"{v:g}",ha="center")
    ax[1].bar(ids,m["normalized_is_weights"],color=ORANGE)
    ax[1].set(xticks=ids,xticklabels=["1","2","3","4"],xlabel="buffer 中的樣本",
              ylabel="正規化 IS 權重",title="常抽中的樣本，每次權重較小",ylim=(0,1.28))
    for i,v in enumerate(m["normalized_is_weights"]):ax[1].text(i,v+.04,f"{v:g}",ha="center")
    fig.suptitle("α = β = 1；原始 IS 權重 (2, 1, 0.5, 2)，再一起除以 2",fontsize=13)
    save(fig,"03-per.png","PER 抽樣與修正權重",
         "四筆樣本抽中機率為 0.125、0.25、0.5、0.125，正規化 IS 權重為 1、0.5、0.25、1。",
         "priority 越大的樣本越常出現。β = 1 時，原始 IS 權重把期望更新拉回均勻抽樣；全 buffer 的共同正規化會再縮放整體步長。",
         ["per"])

    x=e["dueling"];ids=np.arange(3)
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.3),layout="constrained")
    ax[0].bar(ids-.18,x["raw_advantages"],.36,color=BLUE,label="raw A")
    ax[0].bar(ids+.18,x["centered_advantages"],.36,color=ORANGE,label="A − mean(A)")
    ax[0].axhline(0,color=GRAY,lw=1)
    ax[0].set(xticks=ids,xticklabels=["動作 1","動作 2","動作 3"],
              title="先減去共同平均 3",ylabel="advantage 分支輸出")
    ax[0].legend()
    ax[1].bar(ids-.18,x["q"],.36,color=BLUE,label="更新前 Q")
    ax[1].bar(ids+.18,x["updated_q"],.36,color=GREEN,label="更新後 Q")
    ax[1].set(xticks=ids,xticklabels=["動作 1","動作 2","動作 3"],
              title="第 2 個動作的 target = 4",ylabel="Q",ylim=(0,7.5))
    ax[1].legend()
    for i,v in enumerate(x["updated_q"]):ax[1].text(i+.18,v+.1,f"{v:.3f}",ha="center",fontsize=10)
    save(fig,"04-dueling.png","Dueling 的中心化與梯度",
         "raw advantage 1、2、6 減平均後為 −2、−1、3；只更新第 2 個動作的 loss，三個 Q 更新後約為 1.133、2.333、6.133。",
         "mean-centering 讓 V 等於三個 Q 的平均。選中一個動作時，平均項也把梯度送回另外兩個 raw advantage。",
         ["dueling"])

    x=e["policy_gradient"]
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.3),layout="constrained")
    bs=["no_baseline","value_baseline","variance_minimizing_baseline"]
    vals=[x[k]["coordinate_variance"][0] for k in bs]
    ax[0].bar(range(3),vals,color=[BLUE,ORANGE,GREEN])
    ax[0].set(xticks=range(3),xticklabels=["b = 0","b = V = 2.5","b* = 1.5"],
              ylabel="第一個 logit 梯度的變異數",title="平均梯度相同，單次更新的起伏不同",ylim=(0,.54))
    for i,v in enumerate(vals):ax[0].text(i,v+.015,f"{v:g}",ha="center",fontsize=10)
    xx=np.arange(2);w=.26
    ax[1].bar(xx-w,x["expected_reward_gradient"],w,color=BLUE,label="回報梯度")
    ax[1].bar(xx,arr(x["entropy_gradient"])*x["entropy_coefficient"],w,color=ORANGE,label="0.1 × entropy 梯度")
    ax[1].bar(xx+w,x["entropy_regularized_expected_gradient"],w,color=GREEN,label="兩者相加")
    ax[1].axhline(0,color=GRAY,lw=1)
    ax[1].set(xticks=xx,xticklabels=["logit 1","logit 2"],ylabel="最大化目標的梯度",
              title="entropy 把過度集中的機率拉回一些")
    ax[1].legend(fontsize=9,loc="upper left")
    save(fig,"05-policy-gradient.png","Baseline 與 entropy 分別改變什麼",
         "baseline 為 0、2.5、1.5 時，第一個 logit 梯度變異數為 0.421875、0.1875、0；entropy 梯度提高較少被選中的動作。",
         "這個兩動作例子的平均回報是 2.5。baseline 保持期望梯度 (−0.375, 0.375)，entropy 則直接改變要最大化的目標。",
         ["policy_gradient"])

    x=e["a3c"];ids=np.arange(3)
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.3),layout="constrained")
    ax[0].bar(ids-.18,x["n_step_returns"],.36,color=BLUE,label="接上 V(s₃)=4")
    ax[0].bar(ids+.18,x["terminal_returns"],.36,color=ORANGE,label="s₃ 是真正終點")
    ax[0].set(xticks=ids,xticklabels=["s₀","s₁","s₂"],ylabel="n-step target",
              title="從 rollout 尾端往回加",ylim=(0,7))
    for i,v in enumerate(x["n_step_returns"]):ax[0].text(i-.18,v+.1,f"{v:g}",ha="center",fontsize=10)
    ax[0].legend(fontsize=10)
    z=x["asynchronous_scalar_demo"]
    ax[1].plot([0,1,2],[0,z["global_after_a"],z["global_after_stale_b"]],
               "o-",color=BLUE,label="B 用舊 snapshot 的梯度 2")
    ax[1].plot([0,1,2],[0,z["global_after_a"],z["global_after_fresh_b"]],
               "s--",color=ORANGE,label="B 重新算梯度 1.8")
    ax[1].set(xticks=[0,1,2],xticklabels=["開始","A 到達","B 到達"],ylabel="共享參數 θ",
              title="兩個 worker 的梯度抵達順序")
    ax[1].legend(fontsize=9,loc="upper left")
    ax[1].text(2,.41,"0.4",ha="right",color=BLUE)
    ax[1].text(2,.35,"0.38",ha="right",color=ORANGE)
    save(fig,"06-a3c.png","n-step 與異步更新",
         "接上 bootstrap 4 時，三個 target 為 5.086、4.54、5.6；右圖展示舊梯度把共享參數推到 0.4，重新計算則到 0.38。",
         "左邊是 rollout 回推的完整算例；右邊用一個二次目標計算兩筆梯度先後抵達的效果。",
         ["a3c"])

    x=e["dpg"];s=arr(x["states"])
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.3),layout="constrained")
    ax[0].plot(s,x["actions"],"o-",color=BLUE,label="μ 更新前")
    ax[0].plot(s,x["updated_actions"],"o-",color=GREEN,label="μ 更新後")
    ax[0].plot(s,.5*s,"--",color=GRAY,label="此 Q 的最佳動作 a = 0.5s")
    ax[0].set(xlabel="state s",ylabel="action a",title="沿 critic 的動作斜率移動")
    ax[0].legend(fontsize=10)
    each=arr(x["per_state_actor_gradients"])
    ids=np.arange(3)
    ax[1].bar(ids-.18,each[:,0],.36,color=BLUE,label="對 θ₀ 的梯度")
    ax[1].bar(ids+.18,each[:,1],.36,color=ORANGE,label="對 θ₁ 的梯度")
    ax[1].axhline(0,color=GRAY,lw=1)
    ax[1].set(xticks=ids,xticklabels=["s = −1","s = 0.5","s = 2"],
              ylabel="每個狀態的貢獻",title="平均後 ∇θJ = (0.95, 0.1)")
    ax[1].legend(fontsize=10)
    save(fig,"07-dpg.png","DPG 的兩段鏈式梯度",
         "線性 actor 的動作朝 0.5s 移動；三個狀態對兩個參數的梯度平均為 0.95、0.1。",
         "先算 ∂Q/∂a，再乘上 ∂μ/∂θ。這裡用固定三個狀態取平均，一步更新把 mean Q 從 −0.0375 提高到 0.03690625。",
         ["dpg"])

    x=e["ddpg"]
    fig,ax=plt.subplots(2,2,figsize=(11.4,8.2),layout="constrained")
    ids=np.arange(2)
    ax[0,0].bar(ids-.18,x["q_on_replay_actions"],.36,color=BLUE,label="Q(s, replay a)")
    ax[0,0].bar(ids+.18,x["stopped_targets"],.36,color=ORANGE,label="固定 TD target")
    ax[0,0].axhline(0,color=GRAY,lw=1)
    ax[0,0].set(xticks=ids,xticklabels=["繼續互動","真正終點"],
                title="critic 先追這兩個數字",ylabel="Q / target",ylim=(-.45,1.25))
    ax[0,0].legend(fontsize=10)
    ax[0,1].axis("off")
    rows=[
        ["actor θ₀",f"{x['actor_before'][0]:.2f}",f"{x['actor_after'][0]:.8f}"],
        ["actor θ₁",f"{x['actor_before'][1]:.2f}",f"{x['actor_after'][1]:.8f}"],
        ["critic wₛ",f"{x['critic_before'][0]:.2f}",f"{x['critic_after'][0]:.6f}"],
        ["critic wₐ",f"{x['critic_before'][1]:.2f}",f"{x['critic_after'][1]:.6f}"],
        ["critic b",f"{x['critic_before'][2]:.2f}",f"{x['critic_after'][2]:.6f}"]]
    table=ax[0,1].table(cellText=rows,colLabels=["online 參數","更新前","更新後"],
                        loc="center",cellLoc="center",colWidths=[.34,.2,.4])
    table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,1.8)
    ax[0,1].set_title("critic → actor → 兩個 target",pad=12)
    q=x["repeated_soft_update"]
    ax[1,0].plot(q["k"],q["target_value"],"o-",color=GREEN,markersize=4,label="target")
    ax[1,0].axhline(1,color=GRAY,linestyle="--",label="固定 online = 1")
    ax[1,0].set(xlabel="soft update 次數",ylabel="參數值",title="τ = 0.1，每次補上差距的 10%")
    ax[1,0].legend()
    ou=x["ou"]
    ax[1,1].plot(np.arange(5),ou["noise_sequence"],"o-",color=PURPLE)
    ax[1,1].axhline(0,color=GRAY,lw=1)
    ax[1,1].set(xticks=np.arange(5),xlabel="OU 更新次數",ylabel="noise",
                title="θOU = 0.15，σ = 0.2，dt = 1")
    for i,v in enumerate(ou["noise_sequence"]):
        ax[1,1].annotate(f"{v:.5f}".rstrip("0").rstrip("."),(i,v),
                         xytext=(0,9 if v>=0 else -16),textcoords="offset points",
                         ha="center",fontsize=9)
    ax[1,1].margins(y=.25)
    save(fig,"08-ddpg.png","DDPG 四網路、soft update 與 OU",
         "兩筆 critic target 為 0.8078、−0.2，表格列出 online 網路更新；下方顯示 target 緩慢追上參數與 OU 噪聲序列。",
         "critic 用 replay 中真正做過的動作；actor 改用目前策略輸出的動作。兩個 target 接著向更新後的 online 參數移動。",
         ["ddpg"])

    x=e["model_error"]
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.3),layout="constrained")
    ax[0].plot(x["t"],x["true_states"],"o-",color=BLUE,label="真實 x′ = 0.9x")
    ax[0].plot(x["t"],x["imagined_states"],"s-",color=ORANGE,label="模型 x′ = 0.95x")
    ax[0].set(xlabel="rollout 步數",ylabel="state x",title="每一步都把自己的預測往後送")
    ax[0].legend()
    ax[1].plot(x["t"],x["state_errors"],"o-",color=ORANGE,label="實際狀態誤差")
    ax[1].plot(x["t"],x["accumulated_error_bound"],"--",color=GRAY,label="0.05 × 幾何級數上界")
    ax[1].set(xlabel="rollout 步數",ylabel="絕對誤差",title="10 步後：0.25006")
    ax[1].legend()
    save(fig,"09-model-error.png","模型誤差沿 rollout 累積",
         "從 x=1 出發，真實衰減係數 0.9，模型用 0.95；10 步後狀態差距 0.25006，幾何級數上界約 0.40126。",
         "這裡固定 action = 0。第一步只差 0.05，後面的模型狀態持續接在先前的預測上，差距逐步累積。",
         ["model_error"])

    training=json.loads((HERE/"training-results.json").read_text(encoding="utf-8"))
    runs=training["runs"];base=training["baselines"]
    colors=[BLUE,ORANGE,GREEN]
    fig,ax=plt.subplots(2,2,figsize=(12,8.8),layout="constrained")
    for color,run in zip(colors,runs):
        history=run["eval_history"]
        ax[0,0].plot([h["environment_step"] for h in history],
                     [h["mean_discounted_return"] for h in history],
                     "o-",markersize=3,color=color,label=f"seed {run['seed']}")
    for key,label,style in [("zero_action","固定 a=0",":"),("feedback","回授 a=clip(−2x)","--")]:
        ax[0,0].axhline(base[key]["mean_discounted_return"],color=GRAY,linestyle=style,label=label)
    ax[0,0].set(xlabel="互動步數",ylabel="40 步折扣回報平均（越高越好）",
                title="實際訓練：每 500 步關閉噪聲評估")
    ax[0,0].legend(fontsize=9,loc="lower right",frameon=True,facecolor="white",framealpha=1,edgecolor="none")
    grid=arr(runs[0]["final_policy"]["states"])
    for color,run in zip(colors,runs):
        ax[0,1].plot(grid,run["final_policy"]["actions"],color=color,label=f"seed {run['seed']}")
    ax[0,1].plot(grid,np.clip(-2*grid,-1,1),"--",color=GRAY,label="手寫回授參考")
    ax[0,1].axhline(0,color=GRAY,lw=.6);ax[0,1].axvline(0,color=GRAY,lw=.6)
    ax[0,1].set(xlabel="state x",ylabel="action a",title="第 6000 步的 actor")
    ax[0,1].legend(fontsize=9)
    for color,run in zip(colors,runs):
        xx=arr(run["final_evaluation"]["states"])[:,-1]
        ax[1,0].plot(np.arange(len(xx)),xx,color=color,label=f"seed {run['seed']}")
    for key,label,style in [("zero_action","固定 a=0",":"),("feedback","手寫回授","--")]:
        xx=arr(base[key]["states"])[:,-1]
        ax[1,0].plot(np.arange(len(xx)),xx,color=GRAY,linestyle=style,label=label)
    ax[1,0].axhline(0,color=GRAY,lw=.6)
    ax[1,0].set(xlabel="評估步數",ylabel="state x",title="從 x₀ = 1.5 出發的實際軌跡")
    ax[1,0].legend(fontsize=9)
    ids=np.arange(len(runs))
    before=[r["eval_history"][0]["mean_discounted_return"] for r in runs]
    after=[r["final_evaluation"]["mean_discounted_return"] for r in runs]
    ax[1,1].bar(ids-.18,before,.36,color="#b3c8dc",label="初始 actor")
    ax[1,1].bar(ids+.18,after,.36,color=BLUE,label="第 6000 步")
    ax[1,1].set(xticks=ids,xticklabels=[str(r["seed"]) for r in runs],
                xlabel="seed",ylabel="40 步折扣回報平均",title="保留每個 seed 的最後結果")
    ax[1,1].legend(fontsize=9,loc="lower right")
    for i,v in enumerate(after):ax[1,1].text(i+.18,v+.08,f"{v:.3f}",ha="center",fontsize=10)
    fig.suptitle("一維連續控制：x′ = 0.85x + 0.35a，r = −x² − 0.05a²",fontsize=14)
    save(fig,"10-ddpg-training.png","DDPG 小型連續控制實驗",
         "三個 seed 的實際學習曲線、6000 步策略、從 x=1.5 出發的軌跡，以及初始與最後的回報比較。",
         "每個 seed 都收集 6000 筆互動。曲線使用相同九個初始狀態、關閉探索噪聲；每次評估加總前 40 步的折扣獎勵。",
         ["training-results.json"])
    (HERE/"figure-manifest.json").write_text(
        json.dumps(MANIFEST,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps([dict(file=x["file"],bytes=(HERE/x["file"]).stat().st_size) for x in MANIFEST],indent=2))
    return MANIFEST

if __name__=="__main__":
    make_figures()
