from pathlib import Path
from collections import deque
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"sources/notes/agent-extra2025-blocksworld-results.json"
FIG=ROOT/"assets/figures/agent-extra2025/blocksworld-four-steps.png"
blocks=("blue","orange","red","yellow")
def fact(*args): return " ".join(args)
actions=[]
for x in blocks:
 actions += [
 {"name":f"pick-up {x}","pre":{fact("clear",x),fact("ontable",x),"handempty"},"add":{fact("holding",x)},"delete":{fact("clear",x),fact("ontable",x),"handempty"}},
 {"name":f"put-down {x}","pre":{fact("holding",x)},"add":{fact("clear",x),fact("ontable",x),"handempty"},"delete":{fact("holding",x)}}]
 for y in blocks:
  if x==y:continue
  actions += [
  {"name":f"stack {x} {y}","pre":{fact("holding",x),fact("clear",y)},"add":{fact("on",x,y),fact("clear",x),"handempty"},"delete":{fact("holding",x),fact("clear",y)}},
  {"name":f"unstack {x} {y}","pre":{fact("on",x,y),fact("clear",x),"handempty"},"add":{fact("holding",x),fact("clear",y)},"delete":{fact("on",x,y),fact("clear",x),"handempty"}}]
initial=frozenset({"on blue orange","ontable orange","ontable red","ontable yellow","clear blue","clear red","clear yellow","handempty"})
goal=frozenset({"on orange blue"})
def search(start,goal,ops):
 q=deque([start]); paths={start:[]}; edges=0; answer=None
 while q:
  s=q.popleft()
  if goal<=s and answer is None:answer=paths[s]
  for a in ops:
   if a["pre"]<=s:
    nxt=frozenset((s-a["delete"])|a["add"]);edges+=1
    if nxt not in paths:paths[nxt]=paths[s]+[a["name"]];q.append(nxt)
 return answer,paths,edges
plan,states,edges=search(initial,goal,actions)
byname={a["name"]:a for a in actions}
trace=[{"step":0,"action":None,"state":sorted(initial)}]
s=initial
for i,name in enumerate(plan,1):
 a=byname[name];before=s;s=frozenset((s-a["delete"])|a["add"])
 trace.append({"step":i,"action":name,"preconditions":sorted(a["pre"]),"removed":sorted(before-s),"added":sorted(s-before),"state":sorted(s)})
mapping={"pick-up":"attack","put-down":"succumb","stack":"overcome","unstack":"feast","clear":"province","ontable":"planet","handempty":"harmony","holding":"pain","on":"craves","red":"a","blue":"b","orange":"c","yellow":"d"}
def rename(s):return " ".join(mapping.get(t,t) for t in s.split())
renamed_ops=[{"name":rename(a["name"]),**{k:{rename(x) for x in a[k]} for k in ("pre","add","delete")}} for a in actions]
rplan,rstates,redges=search(frozenset(map(rename,initial)),frozenset(map(rename,goal)),renamed_ops)
bad=byname["pick-up orange"]
result={"method":"Breadth-first search over all reachable states; unit action cost; four-operator STRIPS rules from planning-critical v2 PDF p28-32.",
"initial":sorted(initial),"goal":sorted(goal),"grounded_actions":len(actions),"reachable_states":len(states),"reachable_handempty_states":sum("handempty" in x for x in states),"reachable_holding_states":sum(any(f.startswith("holding ") for f in x) for x in states),"directed_transitions":edges,"shortest_steps":len(plan),"one_shortest_plan":plan,"trace":trace,
"invalid_first_action":{"action":bad["name"],"missing_preconditions":sorted(bad["pre"]-initial)},
"renaming":mapping,"renamed_shortest_plan":rplan,"renamed_reachable_states":len(rstates),"renamed_directed_transitions":redges,
"renamed_state_sets_equal":{frozenset(map(rename,s)) for s in states}==set(rstates),"renamed_plan_matches":list(map(rename,plan))==rplan,
"benchmark_fraction_recalculation":{"normal_one_shot":206/600*100,"normal_zero_shot":210/600*100,"normal_cot":214/600*100,"mystery_one_shot":26/600*100,"mystery_zero_shot":1/600*100,"mystery_cot":54/600*100},
"speech_copilot_average_from_rounded_aspect_scores":sum(n*v for n,v in zip([7,11,19,7,6,5],[73.4,90.7,64.3,56.6,70.7,86.1]))/55}
OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
font=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":font.get_name(),"axes.unicode_minus":False})
fig,axs=plt.subplots(2,3,figsize=(15,8),dpi=160)
colors={"blue":"#8bbce8","orange":"#f5a66f","red":"#de888d","yellow":"#efcf69"}
names={"blue":"藍","orange":"橘","red":"紅","yellow":"黃"}
titles=["起始：藍在橘上","1｜取下藍色","2｜放下藍色","3｜拿起橘色","4｜橘疊在藍上"]
for ax,item,title in zip(axs.flat,trace,titles):
 st=set(item["state"]); roots=[x for x in blocks if f"ontable {x}" in st]; xs={x:i+0.7 for i,x in enumerate(roots)}
 ax.plot([.1,4.5],[.35,.35],color="#6c7885",lw=2)
 for root in roots:
  x=xs[root];obj=root;level=0
  while obj:
   ax.add_patch(Rectangle((x,.36+level*.65),.75,.6,facecolor=colors[obj],edgecolor="#303841",lw=1.4));ax.text(x+.375,.66+level*.65,names[obj],ha="center",va="center",fontsize=14)
   obj=next((b for b in blocks if f"on {b} {obj}" in st),None);level+=1
 held=next((x for x in blocks if f"holding {x}" in st),None)
 ax.text(.2,2.75,"手空著" if held is None else "手中："+names[held],fontsize=12,color="#303841")
 if held:
  ax.add_patch(Rectangle((3.55,2.3),.75,.6,facecolor=colors[held],edgecolor="#303841",lw=1.4));ax.text(3.925,2.6,names[held],ha="center",va="center",fontsize=14)
 ax.set_title(title,loc="left",fontsize=16,pad=12);ax.set_xlim(0,4.6);ax.set_ylim(0,3.1);ax.axis("off")
ax=axs.flat[5];ax.axis("off")
ax.text(.02,.94,"每步都先查動作前提",fontsize=18,fontweight="bold",va="top")
ax.text(.02,.79,"起始拿橘色會失敗：\nclear(orange) 尚未成立。\n\n取下藍色後，橘色上方空了，\n但手還拿著藍色。\n先放下，才輪得到橘色。",fontsize=13,linespacing=1.4,va="top")
ax.text(.02,.16,f"BFS 搜尋：最短 {len(plan)} 步；\n四個積木共有 {len(states)} 個可達狀態。",fontsize=13,linespacing=1.5,va="top")
fig.suptitle("從「藍在橘上」走到「橘在藍上」",fontsize=23,x=.03,ha="left")
fig.tight_layout(rect=(0,0,1,.94));FIG.parent.mkdir(parents=True,exist_ok=True);fig.savefig(FIG);plt.close(fig)
print(json.dumps({k:result[k] for k in ("shortest_steps","one_shortest_plan","reachable_states","directed_transitions","renamed_shortest_plan","invalid_first_action")},ensure_ascii=False))
