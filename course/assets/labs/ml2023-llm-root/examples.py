import math, colorsys, sqlite3, json
import numpy as np
import matplotlib.pyplot as plt
results = {}


roots = {c: [x for x in range(3) if (x*x+c)%3 == 0] for c in range(4)}
print("roots =", roots)
def multiply(u, v):
    a,b=u; c,d=v
    return ((a*c+2*b*d)%3, (a*d+b*c)%3)
elements=[(a,b) for a in range(3) for b in range(3)]
inverses={str(u):next(v for v in elements if multiply(u,v)==(1,0)) for u in elements if u!=(0,0)}
print("Nonzero element inverses:", inverses)
print("(x+1)(x+2) =", multiply((1,1),(2,1)))
results["field"]={"roots":roots,"inverses":inverses}


mu0=4*math.pi*1e-7
m1=4*math.pi*1e-4
m2=4*math.pi*1.5e-4
r=0.1
force_wb=m1*m2/(4*math.pi*mu0*r*r)
q1,q2=m1/mu0,m2/mu0
force_am=mu0*q1*q2/(4*math.pi*r*r)
print("Wb convention:",force_wb,"N")
print("A m convention:",force_am,"N")
results["magnetic_force"]={"wb_N":force_wb,"am_N":force_am,"q1_Am":q1,"q2_Am":q2}


hsl=[(0,100,50),(120,100,50),(240,100,50),(0,0,50)]
rgb=[tuple(round(255*c) for c in colorsys.hls_to_rgb(h/360,l/100,s/100)) for h,s,l in hsl]
print(list(zip(hsl,rgb)))
fig,ax=plt.subplots(figsize=(8,2.3))
for i,(spec,color) in enumerate(zip(hsl,rgb)):
    ax.add_patch(plt.Rectangle((i,0),1,1,color=np.array(color)/255))
    ax.text(i+0.5,-0.12,str(spec),ha="center",va="top",fontsize=10)
    ax.text(i+0.5,-0.37,str(color),ha="center",va="top",fontsize=10)
ax.set_xlim(0,4);ax.set_ylim(-0.7,1);ax.axis("off")
ax.set_title("HSL to RGB: teaching examples")
results["hsl_examples"]=[{"hsl":list(h),"rgb":list(c)} for h,c in zip(hsl,rgb)]


joint=np.array([[120,9],[17,104]])
n=int(joint.sum())
correct_given_factual=joint[0,0]/joint[0].sum()
correct_given_nonfactual=joint[1,0]/joint[1].sum()
summary={"counts":joint.tolist(),"accuracy":float(joint[:,0].sum()/n),
         "factuality":float(joint[0].sum()/n),
         "joint_correct_factual":float(joint[0,0]/n),
         "correct_given_factual":float(correct_given_factual),
         "correct_given_nonfactual":float(correct_given_nonfactual),
         "acc_equals_fac":float((joint[0,0]+joint[1,1])/n),
         "correct_given_consistent":134/238}
print(json.dumps(summary,indent=2))
fig,axes=plt.subplots(1,2,figsize=(9,3.8))
axes[0].imshow(joint,cmap="Blues",vmin=0,vmax=130)
for (i,j),value in np.ndenumerate(joint):
    axes[0].text(j,i,f"{value}\n{100*value/n:.1f}% of all",ha="center",va="center",color="white" if value>60 else "#142e42")
axes[0].set_xticks([0,1],["Correct","Incorrect"]);axes[0].set_yticks([0,1],["Factual","Nonfactual"])
axes[0].set_title("Joint counts (250 questions)")
axes[1].bar(["Factual","Nonfactual"],[100*correct_given_factual,100*correct_given_nonfactual],color=["#287c8e","#bd6b46"])
axes[1].set_ylim(0,105);axes[1].set_ylabel("Correct within each group (%)")
for i,v in enumerate([correct_given_factual,correct_given_nonfactual]):axes[1].text(i,100*v+2,f"{100*v:.2f}%",ha="center")
fig.tight_layout();results["cot_joint"]=summary


facts={"Jason helps Christopher","Kevin helps Stephanie","James punches Jonathan",
       "Daniel is a typist","Jonathan is a tailor","Christopher is a typist",
       "Richard punches Daniel","Stephanie is a tailor"}
candidates=[{"answer":"James","claims":["Jonathan is a typist","James punches Jonathan"]},
            {"answer":"Richard","claims":["Daniel is a typist","Richard punches Daniel"]}]
trace=[];selected=None
for candidate in candidates:
    support=[claim in facts for claim in candidate["claims"]]
    trace.append({**candidate,"supported":support,"accepted":all(support)})
    if all(support):
        selected=candidate["answer"]
        break
print(json.dumps({"trace":trace,"selected":selected},indent=2))
results["candidate_check"]={"trace":trace,"selected":selected}


overlap=np.array([[0.9,0.2,0.1],[0.1,0.4,0.3]])
best_per_sentence=overlap.max(axis=1)
v=float(best_per_sentence.min())
print("Best support per sentence:",best_per_sentence)
print("Whole explanation score:",v)
results["overlap_example"]={"matrix":overlap.tolist(),"best":best_per_sentence.tolist(),"score":v}


con=sqlite3.connect(":memory:")
con.execute("CREATE TABLE scores(name TEXT, score INTEGER)")
con.executemany("INSERT INTO scores VALUES (?,?)",[("Amy",90),("Ben",60),("Chen",80)])
queries=["SELECT COUNT(*) FROM scores WHERE score > 80",
         "SELECT COUNT(*) FROM scores WHERE score >= 80",
         "SELECT COUNT(*) FROM scores WHERE score => 80"]
sql_trace=[]
for query in queries:
    try:
        value=con.execute(query).fetchone()[0]
        row={"query":query,"result":value,"matches_target":value==2}
    except sqlite3.OperationalError as exc:
        row={"query":query,"error":str(exc)}
    sql_trace.append(row)
reflection="At least 80 includes score 80. Replace > with >=."
print(json.dumps({"trials":sql_trace,"reflection":reflection},indent=2))
con.close();results["sql_execution"]={"trials":sql_trace,"reflection":reflection}


queries_day=10_000_000
queries_month=queries_day*30
words_query=412.8
words_page=250
chat_train=552*1_000_000/queries_month
chat_inference=3.82*1_000_000/queries_day
bloom_train=30*1_000_000/queries_month
bloom_inference=340_000/230_768
conversion=words_page/words_query
chat_page=(chat_train+chat_inference)*conversion
bloom_page=(bloom_train+bloom_inference)*conversion
writing_hours=words_page/300
human_us=15*1_000_000/(365*24)*writing_hours
human_india=1.9*1_000_000/(365*24)*writing_hours
laptop=32.4*writing_hours
desktop=86.5*writing_hours
carbon={"g_per_query":{"ChatGPT_training":chat_train,"ChatGPT_inference":chat_inference,
                       "BLOOM_training":bloom_train,"BLOOM_inference":bloom_inference},
        "page_per_query":words_query/words_page,"query_per_page":conversion,
        "g_per_page":{"BLOOM":bloom_page,"ChatGPT":chat_page,"Laptop":laptop,
                      "Desktop":desktop,"Human India":human_india,"Human US":human_us},
        "ratios":{"US_ChatGPT":human_us/chat_page,"India_ChatGPT":human_india/chat_page,
                  "US_BLOOM":human_us/bloom_page,"India_BLOOM":human_india/bloom_page}}
print(json.dumps(carbon,indent=2))
names=list(carbon["g_per_page"]);values=list(carbon["g_per_page"].values())
fig,ax=plt.subplots(figsize=(9,4.5))
bars=ax.barh(names,values,color=["#287c8e","#287c8e","#8b9ca9","#8b9ca9","#bd6b46","#bd6b46"])
ax.set_xscale("log");ax.set_xlim(0.5,4000);ax.set_xlabel("g CO2e per 250-word page (original assumptions)")
for b,vv in zip(bars,values):ax.text(vv*1.10,b.get_y()+b.get_height()/2,f"{vv:.3f}",va="center",fontsize=10)
ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True);fig.tight_layout();results["carbon"]=carbon


sensitivity=[]
for daily in [1_000_000,10_000_000,100_000_000]:
    training=552*1_000_000/(30*daily)
    per_page=(training+chat_inference)*conversion
    sensitivity.append({"queries_per_day":daily,"training_g_per_query":training,"g_per_page":per_page})
print(json.dumps(sensitivity,indent=2));results["carbon_usage_sensitivity"]=sensitivity
