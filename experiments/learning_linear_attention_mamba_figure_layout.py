"""Redraw two Mamba teaching figures from the fixed saved numeric results."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/"experiments/output/linear-attention-mamba/learning-examples.json"
before=hashlib.sha256(src.read_bytes()).hexdigest()
assert before=="3f809a760d736c2e98209ae69c7b6292adc573882e1b35fec06f9b0480703139"
g=json.loads(src.read_text(encoding="utf-8"))["groups"]
out=ROOT/"assets/diagrams/linear-attention-mamba"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
records=[]
def save(name,fig,reason):
    fig.tight_layout()
    rec={"id":name,"reason":reason}
    for ext in ("png","svg"):
        p=out/(name+"."+ext)
        fig.savefig(p,dpi=140,bbox_inches="tight")
        rec[ext]={"path":p.relative_to(ROOT).as_posix(),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size}
    records.append(rec);plt.close(fig)
fig,ax=plt.subplots(figsize=(9.4,4.8))
x=np.arange(3)
for i,(values,color,label) in enumerate([
    ([1,1,1],"#8799A7","Additive"),
    (g["gates"]["constant_coefficients_at_t3"],"#287BAD","Constant gamma = 0.5"),
    (g["gates"]["selected_coefficients_at_t3"],"#E57D38","Input gates = [0.9, 0.2, 0.8]")]):
    bars=ax.bar(x+(i-1)*.23,values,.23,color=color,label=label)
    for b,v in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,v+.025,f"{v:.2f}",ha="center",va="bottom")
ax.set(xticks=x,xticklabels=["Write 1","Write 2","Write 3"],ylim=(0,1.16),ylabel="Coefficient remaining in H3",title="How much of each old write remains?")
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.14),ncol=3,frameon=False,fontsize=10)
save("forgetting-coefficients-clear",fig,"Move legend below the chart to expose every coefficient label.")
fig,ax=plt.subplots(figsize=(9.4,4.8))
m=g["mamba_zoh"];x=np.arange(len(m["inputs"]))
ax.plot(x,m["fixed_gate_0_5_state_path"],"o-",color="#8799A7",label="Fixed gate 0.5")
ax.plot(x,m["selective_state_path"],"o-",color="#287BAD",label="Input-dependent gates")
ax.axhline(-3,color="#E57D38",ls="--",label="Final relevant value = -3")
ax.set(xticks=x,xticklabels=["4","100\nnoise","-100\nnoise","-3","100\nnoise"],xlabel="Incoming value",ylabel="Stored scalar h",title="Small input gates keep noise from dominating",xlim=(-.15,4.15))
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.28),ncol=2,frameon=False,fontsize=10)
save("selective-scalar-memory-clear",fig,"Move legend below the chart to expose all trajectory values.")
assert hashlib.sha256(src.read_bytes()).hexdigest()==before
manifest={"source_result":src.relative_to(ROOT).as_posix(),"source_result_sha256":before,"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"numeric_results_unchanged":True,"figures":records}
p=ROOT/"experiments/output/linear-attention-mamba/learning-figure-layout-manifest.json"
p.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"manifest":p.relative_to(ROOT).as_posix(),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"figures":len(records)}))
