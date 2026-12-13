"""Figures generated from the actual Q-learning and imitation runs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from q_learning2018 import forward
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"experiments/output/q-learning-2018"
OUT=ROOT/"assets/experiments/q-learning-2018"
OUT.mkdir(parents=True,exist_ok=True)
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"mathtext.fontset":"dejavusans","font.size":14,"axes.titlesize":18,"axes.labelsize":14,"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"figure.facecolor":"#f8fafc","axes.facecolor":"#f8fafc","savefig.facecolor":"#f8fafc"})
COL=["#137d83","#d46838","#6b58a4","#c99a22"]
m=json.loads((DATA/"mechanisms.json").read_text(encoding="utf-8"))
im=json.loads((DATA/"imitation-mechanisms.json").read_text(encoding="utf-8"))
results=json.loads((DATA/"results.json").read_text(encoding="utf-8"));seeds=results["seeds"]
runs={(r,s):np.load(DATA/f"{r}-seed-{s}.npz") for r in ["tabular","dqn"] for s in seeds}
manifest=[]
def save(fig,name,title,alt):
    fig.tight_layout(pad=1.6)
    path=OUT/(name+".png");fig.savefig(path,dpi=130,bbox_inches="tight")
    image=Image.open(path).convert("RGB");wp=OUT/(name+".webp");image.save(wp,quality=93,method=6)
    manifest.append({"name":name,"title":title,"path":wp.relative_to(ROOT).as_posix(),"png":path.relative_to(ROOT).as_posix(),"width":image.width,"height":image.height,"alt":alt,"kind":"computed","data":"experiments/output/q-learning-2018"})
    plt.close(fig)
def heat(ax,arr,xlabels,ylabels,title,vmin=None,vmax=None):
    a=np.asarray(arr);img=ax.imshow(a,cmap="YlGnBu",aspect="auto",vmin=vmin,vmax=vmax)
    ax.set_xticks(range(a.shape[1]),xlabels);ax.set_yticks(range(a.shape[0]),ylabels);ax.set_title(title)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):ax.text(j,i,f"{a[i,j]:.3f}",ha="center",va="center",color="white" if (a[i,j]-(a.min() if vmin is None else vmin))> .6*((a.max() if vmax is None else vmax)-(a.min() if vmin is None else vmin)) else "#152536",fontsize=12)
    return img
# 01
fig,ax=plt.subplots(figsize=(12,5.8));ax.set_xlim(-.8,6.8);ax.set_ylim(-1.7,1.8);ax.axis("off")
for s in range(7):
    color="#b5dcd5" if s<6 else "#f5d795"
    ax.add_patch(FancyBboxPatch((s-.35,-.3),.7,.6,boxstyle="round,pad=.06",facecolor=color,edgecolor="#345"))
    ax.text(s,0,str(s) if s<6 else "終點",ha="center",va="center",fontsize=18)
    if s<6:
        ax.add_patch(FancyArrowPatch((s+.32,.4),(s+.7,.4),arrowstyle="-|>",mutation_scale=16,color=COL[0],lw=2))
        ax.text(s+.5,.7,"0.8",ha="center",fontsize=12)
        if s>0:
            ax.add_patch(FancyArrowPatch((s-.32,-.6),(s-.7,-.6),arrowstyle="-|>",mutation_scale=16,color=COL[1],lw=2))
            ax.text(s-.5,-.95,"0.2",ha="center",fontsize=12)
ax.text(0,-.95,"滑退留在 0",ha="center",fontsize=12)
ax.text(3,1.45,"繼續走：多數往前，偶爾滑退",ha="center",fontsize=21)
ax.text(3,-1.45,"每個位置都可選擇離場拿 0.8；到終點拿 5，其餘繼續步扣 0.05",ha="center",fontsize=14)
save(fig,"01-environment","六格前進與滑退","狀態 0 到 5 可離場拿 0.8，繼續有 0.8 機率前進和 0.2 機率滑退，到終點拿 5，其餘繼續步扣 0.05")
#02
it=m["policy_iteration"]
fig,axs=plt.subplots(1,2,figsize=(13,6),gridspec_kw={"width_ratios":[1,1.35]})
pol=np.array([x["policy"] for x in it]);axs[0].imshow(pol,cmap=matplotlib.colors.ListedColormap(["#f3d1b4","#abd9d1"]),vmin=0,vmax=1,aspect="auto")
axs[0].set_xticks(range(6),range(6));axs[0].set_yticks(range(len(it)),[f"策略 {k}" for k in range(len(it))]);axs[0].set_title("一次改善一圈")
for i,row in enumerate(pol):
 for j,x in enumerate(row):axs[0].text(j,i,"走" if x else "領",ha="center",va="center",fontsize=13)
for s in range(6):axs[1].plot(range(len(it)),[x["value"][s] for x in it],marker="o",label=f"狀態 {s}")
axs[1].set(xlabel="完成的策略改善次數",ylabel="精確 V",title="每一個位置的價值都不下降");axs[1].legend(ncol=2,fontsize=11)
save(fig,"02-policy-iteration","策略改善逐步向前傳","初始全部離場，六次策略改善依序讓終點附近到起點選擇繼續，各狀態精確價值不下降")
#03
fig,axs=plt.subplots(1,2,figsize=(11,6))
heat(axs[0],it[0]["q"],["領 0.8","繼續"],range(6),"先評目前的離場策略",0,5)
heat(axs[1],m["oracle"]["q"],["領 0.8","繼續"],range(6),"後面都照最佳策略走",0,5)
save(fig,"03-q-policy-versus-optimal","同一動作，後續策略改了，Q 就變了","初始離場策略和最佳策略的六乘二 Q 表；前者中繼續的價值只在狀態 5 顯著超過離場，後者所有狀態都較高")
#04
fig,axs=plt.subplots(1,2,figsize=(12,5))
gam=[x["gamma"] for x in m["discounts"]];val=[x["value"][0] for x in m["discounts"]]
axs[0].plot(gam,val,"o-",color=COL[0],lw=2);axs[0].axhline(.8,color=COL[1],ls="--",label="立即離場 0.8");axs[0].set(xlabel="折扣 gamma",ylabel="起點最佳價值",title="遠方 5 分的份量");axs[0].legend()
p=np.array([x["policy"] for x in m["discounts"]]);axs[1].imshow(p,aspect="auto",cmap=matplotlib.colors.ListedColormap(["#f3d1b4","#abd9d1"]),vmin=0,vmax=1);axs[1].set_xticks(range(6),range(6));axs[1].set_yticks(range(len(gam)),gam);axs[1].set(xlabel="狀態",ylabel="gamma",title="橘色離場，綠色繼續")
save(fig,"04-discount","折扣改變選路","折扣增大使起點最佳價值上升，策略熱圖顯示繼續的區域逐漸向起點擴展")
#05
fig,axs=plt.subplots(1,2,figsize=(12,5));axs[0].axis("off")
lines=["第 1 局：A → B → 結束，獎勵 0、0","第 2–7 局：B → 結束，各拿 1","第 8 局：B → 結束，拿 0","A 只出現 1 次；B 出現 8 次","這一例 gamma = 1"]
for y,l in zip([.85,.68,.51,.28,.1],lines):axs[0].text(.01,y,l,transform=axs[0].transAxes,fontsize=15)
x=np.arange(2);axs[1].bar(x-.17,[0,.75],.34,label="MC",color=COL[1]);axs[1].bar(x+.17,[.75,.75],.34,label="反覆掃同批資料的 TD",color=COL[0]);axs[1].set_xticks(x,["A","B"]);axs[1].set(ylim=(0,1),ylabel="估計價值",title="同一批八局，如何使用共同的 B？");axs[1].legend(fontsize=11)
save(fig,"05-mc-td","八局資料中的 MC 與 TD","A 只有一次零回報；B 八次中六次得 1。MC 的 A 為 0，批次 TD 的 A 為 0.75，兩者 B 都為 0.75")
#06
fig,ax=plt.subplots(figsize=(11,5));names=["SARSA\n下一步實際選領獎","Q-learning\n下一步取最大 Q","已結束\n保留當下獎勵","漏終止遮罩\n錯接下一步"]
vals=[.71,1.85,.8,2.7];bars=ax.bar(names,vals,color=[COL[1],COL[0],COL[0],"#bd6471"]);ax.bar_label(bars,fmt="%.2f",padding=5);ax.set(ylim=(0,3.1),ylabel="更新目標",title="下一狀態 Q = [0.8, 2]，gamma = 0.95")
save(fig,"06-update-targets","更新目標算給你看","非終止獎勵負 0.05 時 SARSA 目標 0.71、Q-learning 目標 1.85；終止獎勵 0.8 時目標 0.8，漏遮罩會誤算成 2.7")
#07 08
for no,route,title in [(7,"tabular","表格 Q-learning"),(8,"dqn","神經 Q-learning")]:
 fig,axs=plt.subplots(1,2,figsize=(12,5))
 for i,s in enumerate(seeds):
  z=runs[route,s]["metrics"];axs[0].plot(z[:,0],z[:,1],color=COL[i],label=str(s));axs[1].plot(z[:,0],z[:,2],color=COL[i],label=str(s))
 axs[0].axhline(m["oracle"]["v"][0],color="#444",ls="--",label="最佳策略")
 axs[0].set(xlabel="環境步",ylabel="從狀態 0 出發的精確期望回報",title=title+"：策略");axs[0].legend(fontsize=10)
 axs[1].set(xlabel="環境步",ylabel="12 個 Q 值的 RMSE",title=title+"：數值");axs[1].set_yscale("log");axs[1].yaxis.set_major_formatter(FuncFormatter(lambda y,p:f"{y:g}"));axs[1].yaxis.set_minor_formatter(NullFormatter())
 save(fig,f"{no:02}-"+route+"-learning",title+"實訓曲線",f"{title}三個種子各訓練 6000 步，左圖為策略期望回報，右圖為估計 Q 與精確最佳 Q 的誤差")
#09
fig,axs=plt.subplots(1,2,figsize=(12,5))
t=np.arange(6000);eps=.8-.65*np.minimum(t,3000)/3000;axs[0].plot(t,eps,color=COL[0]);axs[0].set(xlabel="環境步",ylabel="epsilon",ylim=(0,1),title="先多試，之後保留探索")
for i,r in enumerate(["tabular","dqn"]):
 c=np.array([runs[r,s]["visits"] for s in seeds]).mean(0)
 axs[1].plot(range(6),c[:,1],marker="o",label=r+"：繼續",color=COL[i]);axs[1].plot(range(6),c[:,0],marker="s",ls="--",label=r+"：離場",color=COL[i])
axs[1].set(xlabel="狀態",ylabel="每次訓練平均訪問次數",title="資料實際到過哪些地方");axs[1].legend(fontsize=10)
save(fig,"09-exploration","探索與訪問次數","epsilon 由 0.8 線性降到 0.15；訪問統計顯示三種子平均的每個狀態與動作樣本數")
#10
fig,ax=plt.subplots(figsize=(11,5))
for i,s in enumerate(seeds):
 y=runs["dqn",s]["loss"];avg=np.convolve(y,np.ones(50)/50,mode="valid");ax.plot(np.arange(49,len(y)),avg,color=COL[i],label=str(s))
ax.set(xlabel="神經網路更新次數",ylabel="50 次移動平均 MSE",title="隨機滑退讓 loss 持續有起伏");ax.legend()
save(fig,"10-dqn-loss","DQN 的實際 batch loss","三個種子的 replay batch 平方誤差取 50 次移動平均，學習後仍有環境隨機性造成的波動")
#11
z=runs["dqn",seeds[0]];ix=np.arange(min(700,len(z["loss"])))
online=np.array([forward(z["parameters"][k],np.array([0]))[0][0,1] for k in ix])
target=np.array([forward(z["parameters"][z["target_parameter_indices"][k]],np.array([0]))[0][0,1] for k in ix])
fig,ax=plt.subplots(figsize=(11,5));ax.plot(ix,online,label="目前網路",color=COL[0]);ax.step(ix,target,where="post",label="目標網路",color=COL[1]);ax.set(xlabel="更新前的序號",ylabel="狀態 0、繼續動作的 Q",title="目標網路每 100 次更新才複製");ax.legend()
save(fig,"11-target-network","目標網路保持一段時間","目前網路每次更新改變，目標網路的同一 Q 值在每 100 次更新之間維持固定")
#12
fig,axs=plt.subplots(1,2,figsize=(12,5))
for a in [0,1]:
 axs[a].plot(range(6),np.array(m["oracle"]["q"])[:,a],"k--",lw=2,label="精確最佳 Q")
 for i,s in enumerate(seeds):axs[a].plot(range(6),forward(runs["dqn",s]["parameters"][-1],np.arange(6))[0][:,a],"o-",color=COL[i],label=str(s))
 axs[a].set(xlabel="狀態",ylabel="Q",title=["離場動作","繼續動作"][a]);axs[a].legend(fontsize=10)
save(fig,"12-final-q","最佳動作一致，數值還有差距","DQN 最後三組 Q 值對照精確最佳 Q，離場約 0.8，各狀態繼續的值較高但仍有估計差異")
#13
fig,ax=plt.subplots(figsize=(11,5));z=np.load(DATA/"max-bias-samples.npz");sel=z["selection"];ev=z["evaluation"];a=sel.argmax(1)
ax.hist(sel.max(1),bins=80,density=True,alpha=.55,color=COL[1],label="同一組估計選與評")
ax.hist(ev[np.arange(len(a)),a],bins=80,density=True,alpha=.45,color=COL[0],label="獨立第二組評分")
ax.axvline(0,color="#222",ls="--");ax.set(xlabel="估計值（兩個真值都為 0）",ylabel="密度",title="選最大會偏好正好估高的動作");ax.legend()
save(fig,"13-max-bias","最大值偏差","十萬次獨立高斯估計中，同一組估計的最大值分布右移，獨立第二組評分的平均接近零")
#14
fig,axs=plt.subplots(1,2,figsize=(12,5));h=m["continuous_actor"]["history"];actions=np.array([x["actions"] for x in h])
for i,s in enumerate([-1,0,1]):axs[0].plot(range(51),actions[:,i],color=COL[i],label=f"s = {s}");axs[0].axhline(m["continuous_actor"]["optimal_actions"][i],color=COL[i],ls="--",alpha=.6)
axs[0].set(xlabel="actor 更新次數",ylabel="連續動作",title="沿 critic 的斜坡調動作");axs[0].legend()
axs[1].plot(range(51),[x["mean_q"] for x in h],color=COL[0]);axs[1].axhline(2,color="#444",ls="--");axs[1].set(xlabel="actor 更新次數",ylabel="三個狀態的平均 Q",title="固定解析 critic，50 次梯度上升")
save(fig,"14-continuous-actor","連續動作的鏈式法則實驗","線性 actor 的三種狀態動作逐漸接近負 0.4、0.2、0.8，平均解析 Q 由較低值趨近最大值 2")
#15
fig,ax=plt.subplots(figsize=(11,5));scores=np.array(im["ambiguity"]["scores"]);x=np.arange(3)
for j in range(3):ax.bar(x+(j-1)*.23,scores[:,j],.23,label=["路徑 A","路徑 B","路徑 C"][j],color=COL[j])
ax.set_xticks(x,["權重 (2, 0)","權重 (3, 1)","權重 (1, -3)"]);ax.axhline(0,color="#aaa");ax.set(ylabel="路徑總獎勵",title="三套獎勵都讓 A 排第一");ax.legend()
save(fig,"15-reward-ambiguity","示範對應多套獎勵","三套不同特徵權重給出的路徑分數不同，但路徑 A 在三套獎勵中都最高")
#16
fig,axs=plt.subplots(1,2,figsize=(12,5));h=im["maxent"]["history"];prob=np.array([x["probabilities"] for x in h])
for i,p in enumerate(im["maxent"]["expert"]):axs[0].plot(range(len(h)),prob[:,i],color=COL[i],label=f"路徑 {'ABC'[i]}");axs[0].axhline(p,color=COL[i],ls="--")
axs[0].set(xlabel="獎勵更新次數",ylabel="路徑機率",title="把示範的出現比例學回來");axs[0].legend()
axs[1].plot(range(len(h)),[x["feature_error"] for x in h],color=COL[0]);axs[1].set(xlabel="獎勵更新次數",ylabel="期望特徵誤差",title="最大熵的精確小實驗");axs[1].set_yscale("log");axs[1].yaxis.set_major_formatter(FuncFormatter(lambda y,p:f"{y:g}"));axs[1].yaxis.set_minor_formatter(NullFormatter())
save(fig,"16-maxent","最大熵獎勵學習","三條可列舉路徑的機率由各三分之一收斂到 0.7、0.2、0.1，期望特徵誤差逐步降低")
#17
fig,axs=plt.subplots(1,2,figsize=(12,5));h=im["adversarial"]["history"];q=np.array([x["learner"] for x in h]);d=np.array([x["D_expert"] for x in h])
for i,p in enumerate(im["adversarial"]["expert"]):
 axs[0].plot(range(len(h)),q[:,i],color=COL[i],label=f"動作 {'ABC'[i]}");axs[0].axhline(p,color=COL[i],ls="--")
 axs[1].plot(range(len(h)),d[:,i],color=COL[i],label=f"動作 {'ABC'[i]}")
axs[0].set(xlabel="actor 更新次數",ylabel="動作機率",title="學習者靠近示範分布");axs[0].legend()
axs[1].axhline(.5,color="#444",ls="--");axs[1].set(xlabel="actor 更新次數",ylabel="D：來自專家的機率",title="分布一致時，分類器回到 0.5")
save(fig,"17-adversarial-imitation","對抗式模仿的小實驗","單一狀態的三種動作機率接近專家 0.6、0.3、0.1，最佳分類器判為專家的機率趨近 0.5")
#18
fig,axs=plt.subplots(1,2,figsize=(12,5))
axs[0].plot(range(len(h)),[x["js"] for x in h],color=COL[0]);axs[0].set_yscale("log");axs[0].yaxis.set_major_formatter(FuncFormatter(lambda y,p:f"{y:g}"));axs[0].yaxis.set_minor_formatter(NullFormatter());axs[0].set(xlabel="actor 更新次數",ylabel="Jensen–Shannon divergence",title="整個分布的距離")
axs[1].bar(["原始獎勵","每條加 8"],[im["maxent"]["history"][-1]["probabilities"][0],im["maxent"]["shifted_reward_probabilities"][0]],color=COL[:2]);axs[1].set(ylim=(0,1),ylabel="路徑 A 機率",title="共同平移獎勵，softmax 機率相同")
save(fig,"18-imitation-objectives","分布與獎勵平移","對抗模仿的 JS 距離下降；最大熵路徑獎勵共同加 8 後，路徑 A 機率仍約 0.7")
#19
fig,ax=plt.subplots(figsize=(11,5));t=np.arange(1,101);ax.plot(t,1-.98**t,color=COL[1],lw=2)
for t in [10,30,50,100]:ax.scatter(t,1-.98**t,color=COL[1]);ax.annotate(f"{1-.98**t:.1%}",(t,1-.98**t),xytext=(-15,12),textcoords="offset points")
ax.set(xlabel="連續決策步數",ylabel="至少錯一次的機率",ylim=(0,1),title="每步獨立錯 2%：連續 100 步約有 86.7% 至少錯一次")
save(fig,"19-bc-errors","小錯誤在長序列中累積","在每步錯誤獨立且機率為 2% 的假設下，至少出錯一次的機率隨步數上升")
#20
fig,axs=plt.subplots(1,2,figsize=(12,5));q=np.array([1,2,3]);a=q-2
axs[0].bar(["A","B","C"],q,color=COL[:3]);axs[0].axhline(2,color="#444",ls="--",label="平均 Q = V head = 2");axs[0].set(ylabel="Q",title="dueling 用零平均 advantage 固定分解");axs[0].legend(fontsize=10)
axs[1].bar(["動作平均","策略加權平均"],[2,1.4],color=COL[:2]);axs[1].set(ylim=(0,2.5),ylabel="數值",title="策略 (0.7, 0.2, 0.1) 下的 V = 1.4")
save(fig,"20-dueling","Dueling head 的平均與策略價值","Q 為 1、2、3，零平均 advantage 讓 V head 為 2；以策略 0.7、0.2、0.1 加權則得到 1.4")
#21
fig,ax=plt.subplots(figsize=(11,5));x=np.arange(2);ax.bar(x-.18,[-.66,0],.36,color=COL[0],label="固定 target 的半梯度");ax.bar(x+.18,[-.66,.594],.36,color=COL[1],label="完整 residual gradient");ax.set_xticks(x,["目前 V 的梯度","下一個 V 的梯度"]);ax.axhline(0,color="#444");ax.set(ylabel="平方誤差對 V 的偏導",title="V = 0.5，下一個 V = 0.7，r = 0.2，gamma = 0.9");ax.legend()
save(fig,"21-stop-gradient","TD 更新停在哪裡","固定 bootstrap target 時只更新目前 V，完整殘差梯度還會對下一個 V 產生正 0.594 的梯度")
#22
fig,ax=plt.subplots(figsize=(11,5));p=np.linspace(0,1,101);ax.plot(p,2*p-1,color=COL[0],label="贏 +1、輸 -1：V = 2p - 1");ax.plot(p,p,color=COL[1],ls="--",label="贏 1、輸 0：V = p");ax.scatter([.8],[.6],color=COL[0]);ax.set(xlabel="勝率 p",ylabel="期望終局獎勵",title="先看 reward 的編碼，再把 V 換成勝率");ax.legend()
save(fig,"22-win-probability","價值與勝率的換算","勝負獎勵為正負 1 時，勝率 0.8 對應價值 0.6；獎勵為 1 和 0 時，價值才直接等於勝率")
(OUT/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"figures":len(manifest),"paths":[x["path"] for x in manifest]},ensure_ascii=False))
