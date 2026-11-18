from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"assets/experiments/morning-editing2026";OUT.mkdir(parents=True,exist_ok=True)
d=json.loads((ROOT/"experiments/output/morning-editing2026/results.json").read_text(encoding="utf-8"))
font=Path(r"C:\Windows\Fonts\msjh.ttc")
if font.exists():
 font_manager.fontManager.addfont(str(font));plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({"font.size":13,"axes.titlesize":16,"axes.labelsize":13,"axes.unicode_minus":False,"figure.facecolor":"white"})
from PIL import Image
def save(fig,name):
 p=OUT/(name+".png");fig.savefig(p,dpi=150,bbox_inches="tight")
 with Image.open(p) as im:im.convert("RGB").save(OUT/(name+".webp"),quality=92)
 plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(12.8,5.3),gridspec_kw={"width_ratios":[1,1.6]})
matrix=np.array(d["rank_one"]["stored_update"])
ax=axes[0];ax.imshow(matrix,cmap="RdBu_r",vmin=-1,vmax=1)
for (i,j),v in np.ndenumerate(matrix):ax.text(j,i,f"{v:.4f}",ha="center",va="center",color="white" if abs(v)>.7 else "#111111",fontsize=15)
ax.set_xticks([0,1],["輸出 1","輸出 2"]);ax.set_yticks([0,1,2],["輸入 1","輸入 2","輸入 3"])
ax.set_title("GPT-2 儲存方向：ΔW 是 3 × 2")
ax=axes[1]
colors={"edited":"#147d92","nearby":"#df7d2b","unaffected":"#5b6870"}
names={"edited":"指定輸入","nearby":"相近輸入","unaffected":"正交輸入"}
for name,q in d["rank_one"]["queries"].items():
 before=np.array(q["before"]);after=np.array(q["after"]);color=colors[name]
 ax.scatter(*before,s=90,facecolors="white",edgecolors=color,linewidths=2,zorder=3)
 ax.scatter(*after,s=50,c=color,zorder=4)
 if np.linalg.norm(after-before)>1e-10:
  ax.annotate("",xy=after,xytext=before,arrowprops={"arrowstyle":"->","color":color,"lw":2})
 ax.annotate(names[name]+f"\n({after[0]:.3f}, {after[1]:.3f})",after,xytext=(8,10),textcoords="offset points",color=color)
ax.set_xlim(.4,9.8);ax.set_ylim(-1.6,2.7);ax.set_xlabel("輸出第 1 維");ax.set_ylabel("輸出第 2 維")
ax.set_title("空心是編輯前，實心是編輯後");ax.grid(alpha=.2)
fig.suptitle("輸入方向決定誰會跟著改",fontsize=20,y=1.03);fig.tight_layout()
save(fig,"rank-one-direction")

fig,axes=plt.subplots(1,2,figsize=(13.5,5.5),gridspec_kw={"width_ratios":[1.3,1]})
j=d["interference"]["joint"]
conditions=[d["interference"]["forward"]["outputs"],d["interference"]["reverse"]["outputs"],j[1]["outputs"],j[3]["outputs"]]
values=np.array(conditions);x=np.arange(4);width=.34
axes[0].bar(x-width/2,values[:,0],width,color="#147d92",label="k1：目標 1")
axes[0].bar(x+width/2,values[:,1],width,color="#df7d2b",label="k2：目標 0")
for i in range(4):
 for k in [0,1]:axes[0].text(x[i]+(k-.5)*width,values[i,k]+.025,f"{values[i,k]:.3f}",ha="center",fontsize=11)
axes[0].axhline(1,color="#147d92",ls="--",alpha=.6)
axes[0].set_xticks(x,["先 1 再 2","先 2 再 1","同時解\nλ = 0.01","同時解\nλ = 1"])
axes[0].set_ylim(0,1.22);axes[0].set_ylabel("編輯後輸出");axes[0].legend(loc="upper left",ncol=2,fontsize=11)
axes[0].set_title("相同兩筆要求，解法與順序改變結果")
ax=axes[1]
for row in j:
 xx=row["old_output_change"];yy=row["edit_squared_error"]
 ax.scatter(xx,yy,c="#654b8e",s=65)
 offset={0.0:(-3,22),0.01:(-55,52)}.get(row["lambda"],(6,6))
 ax.annotate("λ = "+str(row["lambda"]),(xx,yy),xytext=offset,textcoords="offset points",fontsize=11,arrowprops={"arrowstyle":"-","color":"#654b8e","lw":.8} if row["lambda"]<.02 else None)
ax.set_xlim(-.08,2.3);ax.set_ylim(-.04,1.0);ax.set_xlabel("舊映射改動平方和");ax.set_ylabel("兩筆新要求的誤差平方和")
ax.set_title("λ 越大，越重視保留原映射");ax.grid(alpha=.2)
fig.suptitle("先改好一筆，下一筆可能把它推開",fontsize=20,y=1.03);fig.tight_layout()
save(fig,"sequential-and-joint")
print(json.dumps({"plots":[str(x.relative_to(ROOT)) for x in OUT.glob("*.webp")]},ensure_ascii=False))
