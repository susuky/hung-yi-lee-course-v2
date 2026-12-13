"""Render the saved authored examples for the lesson."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data=json.loads(Path("experiments/output/morning-metaapps2026/results.json").read_text(encoding="utf-8"))
out=Path("assets/diagrams/morning-metaapps2026")
out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False})

fig,ax=plt.subplots(figsize=(9,5.2),layout="constrained")
x=np.linspace(0,2.5,251)
ax.plot(x,.5*(x-1)**2,label="Teacher's own loss",color="#64748b",linestyle="--")
ax.plot(x,.5*(.5*x-1)**2,label="Student quiz loss after one step",color="#0f766e",linewidth=2.6)
for row in data["teacher"]["candidates"]:
    if row["teacher"] in [1.0,1.25,2.0]:
        ax.scatter(row["teacher"],row["student_quiz_loss"],color="#0f766e",zorder=4)
ax.annotate("Teacher: 1 to 1.25\nQuiz: 0.125 to 0.0703125",
            xy=(1.25,.0703125),xytext=(1.35,.4),
            arrowprops={"arrowstyle":"->","color":"#0f766e"},fontsize=11)
ax.set(xlabel="Teacher output",ylabel="Squared loss",ylim=(-.04,1.18),
       title="Authored scalar example: student starts at 0, learning rate 0.5")
ax.legend(loc="upper left",frameon=False,fontsize=10)
fig.savefig(out/"teacher-loss.png",dpi=160)
plt.close(fig)

rows=data["update_rule"]["trace"]
fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
steps=[r["outer_step"] for r in rows]
for j,color in [(0,"#b45309"),(1,"#1d4ed8")]:
    axes[0].plot(steps,[r["rates"][j] for r in rows],marker="o",markersize=3,
                 color=color,label=f"Coordinate {j+1} learning rate")
axes[0].set(xlabel="Outer update",ylabel="Learning rate",ylim=(0,.57))
axes[0].legend(frameon=False,fontsize=10)
for key,label,color in [("new_query_loss","New task","#2563eb"),
                        ("old_query_loss","Old task","#b45309"),
                        ("outer_loss","New + old","#166534")]:
    axes[1].plot(steps,[r[key] for r in rows],color=color,label=label,linewidth=2)
axes[1].set(xlabel="Outer update",ylabel="Loss",ylim=(0,1.8))
axes[1].legend(frameon=False,fontsize=10)
fig.suptitle("Authored update rule: learning how far each coordinate may move",fontsize=14)
fig.savefig(out/"learned-update.png",dpi=160)
plt.close(fig)

rows=data["meta_forgetting"]["trace"]
fig,ax=plt.subplots(figsize=(9,5.2),layout="constrained")
steps=[r["outer_step_on_B"] for r in rows]
ax.plot(steps,[r["A_loss_after_adaptation"] for r in rows],marker="o",
        color="#b45309",label="Old task group A: targets -3, -1")
ax.plot(steps,[r["B_loss_after_adaptation"] for r in rows],marker="o",
        color="#1d4ed8",label="New task group B: targets 1, 3")
ax.set(xlabel="Outer updates using group B",ylabel="Average task loss after one inner update",
       title="Authored task groups: the shared initialization forgets A")
ax.legend(frameon=False,loc="center right",fontsize=11)
fig.savefig(out/"meta-forgetting.png",dpi=160)
plt.close(fig)
print(json.dumps({"images":[(out/n).as_posix() for n in [
    "teacher-loss.png","learned-update.png","meta-forgetting.png"]]}))
