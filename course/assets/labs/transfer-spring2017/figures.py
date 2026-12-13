from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transfer_supplement import evaluate
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
OUT=Path(__file__).resolve().parent
def make_figures(result=None):
    r=evaluate() if result is None else result
    p=r["pathnet"];s=p["step"]
    fig,axes=plt.subplots(1,2,figsize=(12,5),gridspec_kw={"width_ratios":[1.15,1]})
    ax=axes[0];before=np.array(p["after_reset"]);after=np.array(s["weights_after"])
    path=p["new_path"];frozen=np.array(p["frozen"])
    for ell in range(2):
        for j in range(3):
            active=j in path[ell];fixed=frozen[ell,j]
            color="#2563eb" if fixed else ("#dc7c16" if active else "#94a3b8")
            y=2-j
            face="#eff6ff" if fixed else "#fff7ed" if active else "#f1f5f9"
            ax.text(ell+1,y,f"L{ell+1} M{j+1}\n{before[ell,j]:.3g} → {after[ell,j]:.3g}",
                    ha="center",va="center",fontsize=10,zorder=3,
                    bbox={"boxstyle":"round,pad=.55","facecolor":face,"edgecolor":color,"linewidth":2.2})
    for left in path[0]:
        for right in path[1]:
            ax.annotate("",xy=(1.83,2-right),xytext=(1.17,2-left),
                        arrowprops={"arrowstyle":"->","color":"#dc7c16","lw":1.5})
    ax.text(1.5,2.7,"B route: sum active modules at each layer",ha="center",fontsize=11)
    ax.text(1.5,-.65,"Blue: frozen A modules\nOrange: active, trainable B modules\nGray: unused by B",ha="center",va="top",fontsize=10)
    ax.set_xlim(.55,2.45);ax.set_ylim(-1.25,3);ax.axis("off")
    ax.set_title("One gradient update in the fixed module pool",pad=18)
    ax=axes[1]
    labels=[f"L{i+1} M{j+1}" for i in range(2) for j in range(3)]
    raw=np.array(s["raw_weight_gradient"]).ravel();applied=np.array(s["applied_weight_gradient"]).ravel()
    y=np.arange(6);ax.barh(y+.16,raw,.3,label="Raw derivative",color="#93c5fd")
    ax.barh(y-.16,applied,.3,label="Applied after freezing",color="#dc7c16")
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.axvline(0,color="#475569",lw=.8)
    ax.set_xlabel("Derivative with respect to module weight")
    ax.legend(loc="lower left",fontsize=9,framealpha=1)
    ax.set_title(f"B output: {s['before']:.4g} → {s['after']:.6f}\nA output: {p['old_prediction_before']:.4g} → {p['old_prediction_after']:.6g}")
    fig.tight_layout()
    path=OUT/"01-pathnet-update.png";fig.savefig(path,dpi=140);plt.close(fig)

    h=r["hinge"];k=h["margin"];gaps=np.linspace(-.2,max(.8,k+.2),300)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot(gaps,k-gaps,"--",color="#64748b",label="Unhinged: margin − gap")
    axes[0].plot(gaps,np.maximum(0,k-gaps),color="#dc7c16",lw=2.5,label="Hinge: max(0, margin − gap)")
    axes[0].axhline(0,color="#64748b",lw=.7);axes[0].axvline(k,color="#2563eb",lw=1)
    axes[0].set(xlabel="Positive score − strongest negative score",ylabel="Loss",title=f"Stop pushing after a margin of {k:g}")
    axes[0].legend(fontsize=9)
    tr=h["trace"]
    axes[1].plot([z["f"][0] for z in tr],[z["f"][1] for z in tr],"-o",color="#2563eb",lw=2)
    final_i=next(i for i,z in enumerate(tr) if z["f"]==tr[-1]["f"])
    for i in sorted({0,final_i}):
        z=tr[i]
        axes[1].annotate(f"step {i}: loss={z['loss']:.3g}",z["f"],xytext=(7,8 if i==0 else -18),textcoords="offset points",fontsize=10)
    xs=np.linspace(min(z["f"][0] for z in tr)-.1,max(z["f"][0] for z in tr)+.15,100)
    axes[1].plot(xs,xs-k,"--",color="#94a3b8",label="gap = margin")
    axes[1].set(xlabel="f₁ = positive score",ylabel="f₂ = negative score",title=f"Gradient update with η = {h['eta']:g}")
    axes[1].margins(y=.18)
    axes[1].legend(fontsize=9,loc="lower left")
    fig.tight_layout();fig.savefig(OUT/"02-hinge-margin.png",dpi=140);plt.close(fig)

    rows=r["dann"]["rows"];labels=[z["task"] for z in rows];y=np.arange(len(rows))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,key,title,color in [(axes[0],"gain_percentage_points","Absolute accuracy gain (percentage points)","#dc7c16"),
                              (axes[1],"gap_recovery_percent_from_displayed_values","Recovered reference gap (%)","#2563eb")]:
        vals=[z[key] for z in rows];ax.barh(y,vals,color=color)
        ax.set_yticks(y,labels);ax.set_title(title,fontsize=12);ax.set_xlim(0,max(vals)*1.25)
        for i,v in enumerate(vals):ax.text(v+max(vals)*.02,i,f"{v:.2f}",va="center")
    axes[0].invert_yaxis()
    axes[1].text(.02,-.18,"Calculated from the current source / adapted / target reference values.",transform=axes[1].transAxes,fontsize=9)
    fig.tight_layout();fig.savefig(OUT/"03-dann-gap.png",dpi=140);plt.close(fig)
    return [OUT/f"{i:02d}-{name}.png" for i,name in [(1,"pathnet-update"),(2,"hinge-margin"),(3,"dann-gap")]]
if __name__=="__main__":
    for p in make_figures():print(p)
