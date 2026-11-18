from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root=Path(__file__).resolve().parents[1]
out=root/"assets/experiments/morning-speech-evolution"
out.mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(figsize=(16,7.6),dpi=100)
fig.subplots_adjust(left=.17,right=.97,top=.87,bottom=.13)
ax.set_xlim(-1,121); ax.set_ylim(0,3.25)
colors={3:"#cae3ec",7:"#e9d8a6",2:"#d8e5cf"}
for i,unit in enumerate([3,3,7,7,7,2]):
    ax.add_patch(Rectangle((i*20,2.34),20,.56,facecolor=colors[unit],edgecolor="white",linewidth=3))
    ax.text(i*20+10,2.62,str(unit),ha="center",va="center",fontsize=25,color="#172c35")
for a,b,unit,run in [(0,40,3,2),(40,100,7,3),(100,120,2,1)]:
    ax.add_patch(Rectangle((a,1.30),b-a,.68,facecolor=colors[unit],edgecolor="white",linewidth=3))
    ax.text((a+b)/2,1.73,str(unit),ha="center",va="center",fontsize=25,color="#172c35")
    ax.text((a+b)/2,1.43,f"{run} frame"+("s" if run>1 else ""),ha="center",va="center",fontsize=16,color="#364951")
ax.add_patch(Rectangle((40,.30),60,.47,facecolor="#237564"))
ax.text(70,.535,"Selected answer: [40, 100) ms",ha="center",va="center",fontsize=20,color="white")
for x in [40,100]:
    ax.plot([x,x],[.20,2.98],color="#52646b",lw=1.4,linestyle=":",zorder=0)
ax.set_yticks([2.62,1.64,.535],["Original units","After merging","Answer span"],fontsize=18)
ax.tick_params(axis="y",length=0,pad=16)
ax.set_xticks(range(0,121,20))
ax.tick_params(axis="x",labelsize=17)
ax.set_xlabel("Time in the original audio (ms)",fontsize=19,labelpad=14)
for edge in ["left","top","right"]:ax.spines[edge].set_visible(False)
ax.spines["bottom"].set_color("#7b8c92")
fig.suptitle("Run lengths preserve the time of each spoken unit",fontsize=25,y=.965,color="#172c35")
ax.text(60,3.12,"One original frame = 20 ms",ha="center",va="center",fontsize=17,color="#52646b")
fig.savefig(out/"dual-time-mapping.png",dpi=100,facecolor="white")
plt.close(fig)
print("assets/experiments/morning-speech-evolution/dual-time-mapping.png 1600x760")
