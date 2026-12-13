"""Read saved HW7 fits; make Q1 and per-block comparisons without training."""
from pathlib import Path
import json
import numpy as np
import hw7_compression2020_figures as f
import hw7_compression2020_followup as q
def run():
    fig,axs=f.plt.subplots(2,2,figsize=(11,7),layout="constrained")
    models=[("Pruned width .1",f.h.StudentNet(width_mult=.1))]+[(kind,q.Q4Net(kind)) for kind in ["ordinary","depthwise","group"]]
    ledger={}
    for ax,(name,model) in zip(axs.flat,models):
        c=f.h.cost(model);prefix="cnn" if name.startswith("Pruned") else "features";count=8 if prefix=="cnn" else 4
        vals=[sum(r["mac"] for r in c["layers"] if r["name"].startswith(f"{prefix}.{i}."))/1e6 for i in range(count)]
        ax.barh(range(count),vals,color=f.C[0]);ax.invert_yaxis();ax.set(yticks=range(count),yticklabels=[f"Block {i}" for i in range(count)],xlabel="MAC (millions)",title=f'{name}: {c["parameters"]:,} parameters',xlim=(0,42))
        for i,v in enumerate(vals):ax.text(v+.3,i,f"{v:.2f}",va="center",fontsize=9)
        ledger[name]={"blocks_mac_millions":vals,"total_mac":c["mac"],"parameters":c["parameters"]}
    f.save(fig,"19-matched-layer-cost")
    (f.OUT/"matched-layer-cost.json").write_text(json.dumps(ledger,indent=2),encoding="utf-8")
    pruning=[];follow=[]
    for seed in [17,29,43]:
        pruning.extend(f.read(f"pruning-results-seed{seed}.json")["runs"])
        follow.extend(f.read(f"followup-results-seed{seed}.json")["runs"])
    fresh=f.read("q1-fresh-kd-results.json")["runs"]
    groups={route:[r for r in follow if r["route"]==route] for route in ["compact-ce","compact-kd","q4-ordinary","q4-depthwise","q4-group"]}
    groups["fresh-kd"]=fresh
    stats={}
    for key,rows in groups.items():
        acc=np.array([r["selected_heldout"]["accuracy"] for r in rows]);ce=np.array([r["selected_heldout"]["ce"] for r in rows])
        stats[key]={"parameters":rows[0]["cost"]["parameters"],"mac":rows[0]["cost"]["mac"],"correct":[round(x*550) for x in acc],"accuracy_mean":float(acc.mean()),"accuracy_sample_sd":float(acc.std(ddof=1)),"ce_values":ce.tolist(),"ce_mean":float(ce.mean()),"dev_correct":[round(max(h["accuracy"] for h in r["history"])*220) for r in rows],"selected_epochs":[r["selected_epoch"] for r in rows]}
    fig,axs=f.plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    keys=["compact-ce","compact-kd","fresh-kd"];names=["Transferred + CE","Transferred + KD","Fresh + KD"]
    for i,key in enumerate(keys):
        ss=stats[key];values=np.array(ss["correct"])/550*100
        axs[0].bar(i,values.mean(),color=f.C[i],alpha=.5);axs[0].scatter(i+np.array([-.1,0,.1]),values,color=f.C[i],zorder=3)
        axs[1].bar(i,ss["ce_mean"],color=f.C[i],alpha=.5);axs[1].scatter(i+np.array([-.1,0,.1]),ss["ce_values"],color=f.C[i],zorder=3)
    for ax in axs:ax.set_xticks(range(3),names,rotation=10)
    axs[0].set(ylabel="Held-out accuracy (%)",title="Same 17,412-parameter architecture")
    axs[1].set(ylabel="Held-out hard-label CE",title="72 updates from each starting point")
    f.save(fig,"20-q1-starting-weights")
    prune_stats=[]
    for rate in [.95,.9]:
        for stage in range(1,6):
            rr=[r for r in pruning if r["rate"]==rate and r["stage"]==stage]
            a=np.array([r["selected_heldout"]["accuracy"] for r in rr])
            prune_stats.append({"rate":rate,"stage":stage,"parameters":rr[0]["cost"]["parameters"],"correct":[round(x*550) for x in a],"accuracy_mean":float(a.mean()),"accuracy_sample_sd":float(a.std(ddof=1)),"selected_epochs":[r["selected_epoch"] for r in rr],"dev_start":[r["history"][0]["accuracy"] for r in rr],"dev_selected":[max(hh["accuracy"] for hh in r["history"]) for r in rr]})
    summary={"fits":len(pruning+follow+fresh),"training_updates":sum(r["updates"] for r in pruning+follow+fresh),"checkpoints":sum(len(r["history"]) for r in pruning+follow+fresh),"groups":stats,"pruning":prune_stats,"mechanism_rebound_updates":4}
    (f.OUT/"analysis.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    f.write_manifest()
    print(json.dumps(summary),flush=True)
if __name__=="__main__":run()
