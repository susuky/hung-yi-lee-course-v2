"""Enumerate a small travel-planning example used in the Agent lesson."""
from pathlib import Path
from itertools import product
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import ListedColormap
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FONT=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.size":12,"axes.unicode_minus":False})
OUT=ROOT/"assets/figures/agent-extra2025"
OUT.mkdir(parents=True,exist_ok=True)
flights=[{"id":"early","name":"早班","price":1000,"arrival_hour":10},
         {"id":"late","name":"晚班","price":700,"arrival_hour":17}]
hotels=[{"id":"view","name":"景觀套房","nightly":1000,"private":True,"minimum_nights":1},
        {"id":"long","name":"長住優惠","nightly":400,"private":True,"minimum_nights":7},
        {"id":"city","name":"市中心單間","nightly":650,"private":True,"minimum_nights":1},
        {"id":"shared","name":"共用宿舍","nightly":300,"private":False,"minimum_nights":1}]
meals=[180,240,300]
requirements={"budget":3000,"nights":2,"private_room":True,"arrival_no_later_than_hour":12,"local_transport":200}
rows=[]
for flight,hotel,meal in product(flights,hotels,meals):
    total=flight["price"]+requirements["nights"]*hotel["nightly"]+requirements["local_transport"]+meal
    checks={"budget":total<=requirements["budget"],
            "arrival":flight["arrival_hour"]<=requirements["arrival_no_later_than_hour"],
            "room":(not requirements["private_room"] or hotel["private"]),"minimum_nights":hotel["minimum_nights"]<=requirements["nights"]}
    rows.append({"flight":flight["id"],"hotel":hotel["id"],"meals":meal,"total":total,
                 "checks":checks,"feasible":all(checks.values())})
valid=[r for r in rows if r["feasible"]]
valid_without_budget=[r for r in rows if all(v for k,v in r["checks"].items() if k!="budget")]
minimum=min(r["total"] for r in valid_without_budget)
hotel_by_id={h["id"]:h for h in hotels}
revisions=[]
for name,hotel_id,meal in [
    ("原安排","view",meals[2]),
    (f"只減餐費 {meals[2]-meals[1]:g}","view",meals[1]),
    (f"餐費再減 {meals[1]-meals[0]:g}","view",meals[0]),
    ("改訂市中心單間","city",meals[0])]:
    revisions.append({"name":name,"flight":flights[0]["price"],
                      "hotel":requirements["nights"]*hotel_by_id[hotel_id]["nightly"],
                      "local":requirements["local_transport"],"meals":meal})
for r in revisions:r["total"]=sum(r[k] for k in ["flight","hotel","local","meals"])
metrics_input=[[True,True,True,False],[True,True,True,True]]
result={"example_type":"Authored finite-choice example; amounts are teaching units, not live travel prices.",
        "requirements":requirements,"flights":flights,"hotels":hotels,"meal_options":meals,
        "combinations":rows,"combination_count":len(rows),"feasible":valid,"feasible_count":len(valid),
        "minimum_cost_satisfying_nonbudget_constraints":minimum,
        "budget_2600":{"feasible_count":sum(r["total"]<=2600 for r in valid_without_budget),
                       "shortfall_to_minimum":minimum-2600},
        "revisions":revisions,
        "metrics_example":{"constraint_results":metrics_input,"delivery_rate":1.0,
                           "micro_pass":sum(map(sum,metrics_input))/sum(map(len,metrics_input)),
                           "macro_pass":sum(map(all,metrics_input))/len(metrics_input)}}
(ROOT/"sources/notes/agent-extra2025-travel-constraints-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

fig,ax=plt.subplots(figsize=(11,5.1),dpi=160)
colors={"flight":"#8eb6d8","hotel":"#eccb75","local":"#a4b8ae","meals":"#d99999"}
labels={"flight":"機票","hotel":f"住宿（{requirements['nights']} 夜）","local":"市內交通","meals":"餐費合計"}
left=np.zeros(4)
for k in ["flight","hotel","local","meals"]:
    vals=[r[k] for r in revisions]
    ax.barh(range(4),vals,left=left,color=colors[k],edgecolor="white",height=.6,label=labels[k])
    for i,v in enumerate(vals):
        if v>=200:ax.text(left[i]+v/2,i,str(v),ha="center",va="center",fontsize=11)
    left+=vals
for i,r in enumerate(revisions):
    ax.text(r["total"]+45,i,str(r["total"]),va="center",fontweight="bold",fontsize=12)
ax.axvline(requirements["budget"],color="#ad514a",ls="--",lw=1.7)
ax.text(requirements["budget"]+20,-.64,f"預算 {requirements['budget']:g}",fontproperties=FONT,color="#ad514a",fontsize=12)
ax.set_yticks(range(4),[r["name"] for r in revisions],fontproperties=FONT)
ax.invert_yaxis();ax.set_xlim(0,max(max(r["total"] for r in revisions),requirements["budget"])*1.1);ax.set_ylim(3.7,-.9)
ax.set_xlabel("教學用金額",fontproperties=FONT)
meal_saving=revisions[0]["meals"]-revisions[2]["meals"]
meal_gap=revisions[2]["total"]-requirements["budget"]
gap_text=f"總額還超出 {meal_gap:g}" if meal_gap>0 else f"總額已符合預算（餘 {-meal_gap:g}）"
ax.set_title(f"餐費已省 {meal_saving:g}，{gap_text}：換住宿後降到 {revisions[3]['total']:g}",fontproperties=FONT,fontsize=16,pad=22)
for s in ["top","right","left"]:ax.spines[s].set_visible(False)
ax.tick_params(axis="y",length=0)
ax.legend(prop=FONT,ncol=4,loc="lower left",bbox_to_anchor=(0,-.30),frameon=False)
fig.subplots_adjust(left=.20,right=.97,top=.83,bottom=.25)
fig.savefig(OUT/"travel-budget-revisions.png");plt.close(fig)

fig,ax=plt.subplots(figsize=(11.4,7.4),dpi=160)
matrix=np.array([[int(rows[i*3+j]["feasible"]) for j in range(3)] for i in range(8)])
ax.imshow(matrix,cmap=ListedColormap(["#f6eae8","#dcece2"]),vmin=0,vmax=1,aspect="auto")
fail_labels={"budget":"超預算","arrival":"抵達太晚","room":"共用房","minimum_nights":"須住 7 夜"}
for i in range(8):
    for j in range(3):
        r=rows[i*3+j];bad=[(f"須住 {hotel_by_id[r['hotel']]['minimum_nights']} 夜" if k=="minimum_nights" else fail_labels[k]) for k,v in r["checks"].items() if not v]
        note="全部符合" if not bad else "、".join(bad)
        ax.text(j,i-.12,str(r["total"]),ha="center",va="center",fontsize=14,fontweight="bold")
        ax.text(j,i+.20,note,ha="center",va="center",fontproperties=FONT,fontsize=10)
ax.set_xticks(range(3),[f"餐費 {m}" for m in meals],fontproperties=FONT)
ax.xaxis.tick_top()
ax.set_yticks(range(8),[f"{f['name']}｜{h['name']}" for f,h in product(flights,hotels)],fontproperties=FONT)
ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,8,1),minor=True)
ax.grid(which="minor",color="white",linewidth=3)
ax.tick_params(which="both",length=0)
for s in ax.spines.values():s.set_visible(False)
fig.suptitle(f"{len(rows)} 種組合一起查：{len(valid)} 種同時符合四個條件",fontproperties=FONT,fontsize=17,y=.97)
room_text="獨立房間" if requirements["private_room"] else "房型不限"
fig.text(.24,.04,f"預算不超過 {requirements['budget']:g}；最晚 {requirements['arrival_no_later_than_hour']:02}:00 抵達；{room_text}；住宿 {requirements['nights']} 夜。每格已加市內交通 {requirements['local_transport']:g}。",fontproperties=FONT,fontsize=11)
fig.subplots_adjust(left=.24,right=.98,top=.88,bottom=.10)
fig.savefig(OUT/"travel-all-combinations.png");plt.close(fig)
print(json.dumps({"combinations":len(rows),"feasible_count":len(valid),"minimum_cost":minimum,"revisions":[r["total"] for r in revisions],"metrics":result["metrics_example"]},ensure_ascii=False))
