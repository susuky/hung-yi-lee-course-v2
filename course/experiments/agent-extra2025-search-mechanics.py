"""A concrete best-first search trace with fixed scores, plus search-size arithmetic."""
from pathlib import Path
import heapq,itertools,json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1]
graph={"root":["A","B","C"],"A":["A1","A2"],"B":["B1"],"C":["C1"],"A1":[],"A2":[],"B1":[],"C1":[]}
values={"root":.2,"A":.7,"B":.6,"C":.4,"A1":.2,"A2":.1,"B1":1.0,"C1":.3}
serial=itertools.count();frontier=[(0,next(serial),"root",["root"])]
trace=[];best=("root",-1,["root"]);budget=6;threshold=1;depth=2
while frontier and len(trace)<budget:
    negpriority,_,node,path=heapq.heappop(frontier)
    value=values[node]
    if value>best[1]:best=(node,value,path)
    entry={"evaluation":len(trace)+1,"node":node,"queue_priority":-negpriority,"value":value,"path":path}
    trace.append(entry)
    if value>=threshold:break
    if len(path)-1<depth:
        for child in graph[node]:
            heapq.heappush(frontier,(-value,next(serial),child,path+[child]))
    entry["frontier_after"]=[{"node":n,"priority":-v} for v,_,n,_ in sorted(frontier)]
votes=[1.0]*8+[.5]*10+[0.0]*2
result={"method":"Authored finite-graph example of delayed value evaluation with parent-score queue priorities; fixed scores, no LLM/browser calls.",
        "graph":graph,"values":values,"budget":budget,"depth":depth,"threshold":threshold,"trace":trace,
        "evaluated_nodes":len(trace),"best_node":best[0],"best_path":best[2],
        "value_votes":{"complete":8,"on_track":10,"failure":2,"average":sum(votes)/len(votes)},
        "full_tree_edges":[{"branching":b,"depth":d,"edges":sum(b**k for k in range(1,d+1))} for b in [3,5] for d in range(1,6)],
        "research_fraction_recalculations":{"tree_relative_gain":(26.4-18.9)/18.9,
             "tree_percentage_point_gain":26.4-18.9,
             "webdreamer_relative_gain":(23.6-17.7)/17.7,
             "o1_preview_bw":587/600*100,"o1_preview_mystery":317/600*100,
             "o1_preview_randomized_mystery":224/600*100,
             "overthinking_low_vs_high_relative":(2.774-2.426)/2.426}}
out=ROOT/"sources/notes/agent-extra2025-search-mechanics-results.json"
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
font=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams["axes.unicode_minus"]=False
fig,ax=plt.subplots(figsize=(11.4,6.2),dpi=160)
pos={"root":(0,2.4),"A":(-2.4,1.25),"B":(.2,1.25),"C":(2.5,1.25),"A1":(-3.2,0),"A2":(-1.6,0),"B1":(.2,0),"C1":(2.5,0)}
evaluated={t["node"]:t["evaluation"] for t in trace}
selected={("root","B"),("B","B1")}
for parent,children in graph.items():
    for child in children:
        p,q=pos[parent],pos[child]
        ax.annotate("",xy=q,xytext=p,arrowprops={"arrowstyle":"->","lw":3 if (parent,child) in selected else 1.4,
              "color":"#397a56" if (parent,child) in selected else "#aab3bc","shrinkA":32,"shrinkB":38},zorder=1)
for node,(x,y) in pos.items():
    seen=node in evaluated
    color="#dcece2" if node=="B1" else "#e7eef5" if seen else "#f2f2f2"
    score=f"v={values[node]:g}" if seen else "尚未評估"
    order=f"{evaluated[node]}｜" if seen else ""
    name="起點" if node=="root" else node
    ax.text(x,y,f"{order}{name}\n{score}",ha="center",va="center",fontproperties=font,fontsize=13,
       bbox={"boxstyle":"round,pad=.5","facecolor":color,"edgecolor":"#7f8b95" if seen else "#c9cdd1"},zorder=3)
ax.set_xlim(-4.1,3.5);ax.set_ylim(-.8,3);ax.axis("off")
fig.suptitle("A 的分數先到 0.7，搜尋仍繼續：第 6 次評估才走到目標",fontproperties=font,fontsize=17,y=.96)
fig.text(.08,.095,"評估順序：起點 → A → A1 → A2 → B → B1",fontproperties=font,fontsize=13)
fig.text(.08,.045,"新分支先用父節點分數排隊；輪到它時，再取得自己的分數。綠線是最後選出的路徑。",fontproperties=font,fontsize=11)
fig.subplots_adjust(left=.03,right=.99,top=.85,bottom=.15)
fig.savefig(ROOT/"assets/figures/agent-extra2025/search-order.png");plt.close(fig)
print(json.dumps({"evaluated":[t["node"] for t in trace],"best_path":best[2],"votes":sum(votes)/20,"full_tree_b3d3":sum(3**k for k in range(1,4))},ensure_ascii=False))
