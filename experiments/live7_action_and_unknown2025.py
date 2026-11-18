"""直播 7 的兩個小算例：動作與環境結果、已知類別與其他。
執行：python experiments/live7_action_and_unknown2025.py
所有數值都是講義設計的教學設定。
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/live7_action_and_unknown2025"
FIG=ROOT/"assets/experiments/live7-action-and-unknown2025"
OUT.mkdir(parents=True,exist_ok=True)
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":12,
                     "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})
BLUE,ORANGE,GREEN,PALE="#16607b","#c95c22","#34745c","#e6eef1"

def simulate(actions):
    cooldown=0
    enemy_distance=5
    trace=[]
    for t,action in enumerate(actions):
        before=cooldown
        before_distance=enemy_distance
        fired=int(action=="FIRE" and cooldown==0)
        cooldown=1 if fired else max(cooldown-1,0)
        enemy_distance-=1
        trace.append({"step":t,"action":action,"cooldown_before":before,
                      "fired":fired,"cooldown_after":cooldown,
                      "enemy_distance_before":before_distance,"enemy_distance_after":enemy_distance})
    n_fire=sum(row["action"]=="FIRE" for row in trace)
    shots=sum(row["fired"] for row in trace)
    return {"trace":trace,"fire_commands":n_fire,"shots":shots,
            "return_per_shot":shots,"return_with_command_cost_0_1":shots-.1*n_fire}

always=simulate(["FIRE"]*4)
alternating=simulate(["FIRE","NOOP","FIRE","NOOP"])
fig,axes=plt.subplots(2,1,figsize=(9,7.2))
for ax,data,title in zip(axes,[always,alternating],["連按開火：4 次 FIRE，實際發射 2 次","交替等待：2 次 FIRE，實際發射 2 次"]):
    ax.set_xlim(-.5,3.5)
    ax.set_ylim(3.5,-.5)
    ax.set_xticks(range(4),[f"第 {i} 步" for i in range(4)])
    ax.xaxis.tick_top()
    ax.set_yticks(range(4),["送出的指令","實際發射","冷卻先→後","敵人距離先→後"])
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(length=0,pad=9)
    for j,row in enumerate(data["trace"]):
        values=[row["action"],"有" if row["fired"] else "無",
                f'{row["cooldown_before"]} → {row["cooldown_after"]}',
                f'{row["enemy_distance_before"]} → {row["enemy_distance_after"]}']
        for i,value in enumerate(values):
            color=BLUE if i==0 and row["action"]=="FIRE" else GREEN if i==1 and row["fired"] else PALE
            ax.add_patch(plt.Rectangle((j-.46,i-.46),.92,.92,facecolor=color,edgecolor="white"))
            ax.text(j,i,value,ha="center",va="center",color="white" if color in [BLUE,GREEN] else "#23343f",fontsize=13)
    ax.set_title(title,pad=35)
fig.suptitle("教學遊戲：冷卻中收到 FIRE，時間仍向前走",y=1.01,fontsize=15)
fig.tight_layout(h_pad=3)
fig.savefig(FIG/"action_effect.png",dpi=145,bbox_inches="tight",facecolor="white")
plt.close(fig)

def softmax(z):
    z=np.asarray(z,dtype=np.float64)
    e=np.exp(z-z.max())
    return e/e.sum()

known_logits=np.array([8.0]+[0.0]*9)
known_p=softmax(known_logits)
extended_logits=np.append(known_logits,9.0)
extended_p=softmax(extended_logits)
fig,ax=plt.subplots(figsize=(9,4.5))
x=np.arange(11)
width=.38
ax.bar(x-width/2,np.append(known_p,0),width,label="10 個已知角色",color=BLUE)
ax.bar(x+width/2,extended_p,width,label="另有「其他」輸出",color=ORANGE)
ax.set_xticks(x,[str(i) for i in range(10)]+["其他"])
ax.set_ylim(0,1.15)
ax.set_ylabel("softmax 機率")
ax.set_xlabel("輸出欄位")
ax.set_title("手設 logits：角色 0 為 8，其餘角色為 0；新欄位設為 9")
ax.text(-width/2,known_p[0]+.035,f"{known_p[0]:.4f}",ha="center",color=BLUE)
ax.text(width/2,extended_p[0]+.035,f"{extended_p[0]:.4f}",ha="center",color=ORANGE)
ax.text(10+width/2,extended_p[-1]+.035,f"{extended_p[-1]:.4f}",ha="center",color=ORANGE)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(FIG/"closed_set_softmax.png",dpi=145,bbox_inches="tight",facecolor="white")
plt.close(fig)
result={
    "provenance":"講義設計的教學環境及手設 logits；未訓練 MyGO 新分類器。",
    "cooldown_rule":"ready=0; successful FIRE sets cooldown to 1; next step decrements to 0; every step advances enemy distance",
    "always_fire":always,"alternate_fire_noop":alternating,
    "closed_set":{"known_logits":known_logits.tolist(),"known_probabilities":known_p.tolist(),
                  "threshold":.9,"accept_known_under_threshold_rule":bool(known_p.max()>=.9),
                  "extended_logits":extended_logits.tolist(),"extended_probabilities":extended_p.tolist(),
                  "extended_argmax":int(extended_p.argmax()),"other_index":10,
                  "softmax_sum":float(known_p.sum()),"extended_softmax_sum":float(extended_p.sum())}
}
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result,ensure_ascii=False))
