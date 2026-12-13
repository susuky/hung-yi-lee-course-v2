from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
ROOT = Path(__file__).resolve().parents[1]
fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":"Microsoft JhengHei","font.size":12,"axes.unicode_minus":False})
r = json.loads((ROOT / "experiments/output/morning-coursetools2026/runtime-results.json").read_text(encoding="utf-8"))
h = r["training"]["history"]
steps = [v["step"] for v in h]
losses = [v["mse"] for v in h]
out = ROOT / "assets/experiments/morning-coursetools2026"
out.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(1,2,figsize=(13.8,5.4),layout="constrained")
ax[0].semilogy(steps,losses,"o-",color="#246b8e",ms=4,label="實跑 MSE")
ax[0].plot(steps,5*.75**(2*np.array(steps))+.8**(2*np.array(steps)),
           color="#df8a31",ls="--",lw=1.6,label="手算公式")
ax[0].annotate("起點 6",xy=(0,6),xytext=(3,3),arrowprops={"arrowstyle":"->"},fontsize=11)
ax[0].annotate("第 20 步 0.0001832",xy=(20,losses[-1]),xytext=(7,.00038),
               arrowprops={"arrowstyle":"->"},fontsize=11)
ax[0].set(title="四筆資料的 20 次更新",xlabel="更新次數",ylabel="平均平方誤差（對數刻度）")
ax[0].set_ylim(.0001,12)
ax[0].set_yticks([.0001,.001,.01,.1,1,10],["0.0001","0.001","0.01","0.1","1","10"])
ax[0].set_xticks([0,5,10,15,20]);ax[0].grid(alpha=.2);ax[0].legend(loc="upper right")
x=np.array(r["training"]["test_x"])
p=np.array(r["training"]["predictions"])
p2=np.array(r["fresh_process"]["predictions"])
xx=np.linspace(-1.2,2.2,100)
ax[1].plot(xx,2*xx+1,"--",color="#555555",label="資料規則 y = 2x + 1")
ax[1].scatter(x,p,s=100,facecolors="none",edgecolors="#246b8e",linewidths=2,label="原程序的預測")
ax[1].scatter(x,p2,s=55,marker="x",color="#cf682e",linewidths=2,label="新程序載入 model.pt")
ax[1].set(title="重新載入後，四個預測完全重合",xlabel="輸入 x",ylabel="預測值")
ax[1].set_xticks(x);ax[1].grid(alpha=.2);ax[1].legend(loc="upper left")
ax[1].text(.99,.03,"兩次預測最大絕對差 = 0",transform=ax[1].transAxes,ha="right",fontsize=11,
           bbox={"facecolor":"white","edgecolor":"#dddddd","pad":5})
fig.suptitle("CPU / float64 · 初始 w = b = 0 · 完整批次 SGD，學習率 0.1",fontsize=14)
fig.savefig(out / "training-and-reload.png",dpi=135)
plt.close(fig)
print(json.dumps({"figure":str((out/"training-and-reload.png").relative_to(ROOT)),
                  "training_steps":len(h)-1,"prediction_difference":float(np.max(abs(p-p2)))},ensure_ascii=False))
