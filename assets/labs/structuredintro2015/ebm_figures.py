"""Plots for the current EBM notebook result."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from make_figures import new,save,BLUE,ORANGE,GREEN,RED,GRAY

def figures(result,out):
    g=result["groups"];c=result["config"];paths=[]
    r=g["ebm_loss_comparison"];gap=np.linspace(-3,3,401)
    fig,ax=new(2,width=11.5,height=4.8)
    ax[0].plot(gap,np.maximum(0,c["margin"]+gap),color=BLUE,label="Hinge")
    ax[0].plot(gap,np.logaddexp(0,gap),color=ORANGE,label="Log loss")
    ax[0].plot(gap,1/(1+np.exp(-gap)),color=GREEN,label="MCE")
    ax[0].axvline(r["gap"],color=GRAY,ls="--",label="Current gap")
    ax[0].set_xlabel("Energy gap: correct - incorrect")
    ax[0].set_ylabel("Loss");ax[0].set_title("Three choices for a competing answer");ax[0].legend(fontsize=9)
    before=[r["correct_energy"],r["incorrect_energy"]];after=r["square_square_after"]
    xx=np.arange(2)
    ax[1].bar(xx-.17,before,.34,color=BLUE,label="Before")
    ax[1].bar(xx+.17,after,.34,color=ORANGE,label="After one update")
    ax[1].set_xticks(xx,["Correct","Incorrect"]);ax[1].set_ylabel("Energy")
    ax[1].set_title(f"Square-square loss: {r['square_square']:.6f} → {r['square_square_after_loss']:.6f}")
    ax[1].axhline(c["margin"],color=GRAY,ls="--",label="m")
    ax[1].legend(loc="upper left",fontsize=9)
    for cont in ax[1].containers:ax[1].bar_label(cont,fmt="%.4f",padding=3)
    ax[1].margins(y=.22)
    paths.append(save(fig,out,"19-ebm-loss-and-update.png"))
    q=g["ebm_latent_decisions"];a=np.asarray(q["energies"]);fig,ax=new(2,width=11,height=4.7)
    im=ax[0].imshow(a,aspect="auto",cmap="YlOrRd",vmin=float(a.min()),vmax=float(a.max()))
    for (i,j),v in np.ndenumerate(a):
        ax[0].text(j,i,f"{v:.4g}",ha="center",va="center",color="white" if v>(a.min()+a.max())/2 else "black")
    ax[0].set_xticks(range(a.shape[1]),[f"z={i}" for i in range(a.shape[1])])
    ax[0].set_yticks(range(a.shape[0]),[f"y={i}" for i in range(a.shape[0])])
    ax[0].set_title("Energy for every (y, z)");fig.colorbar(im,ax=ax[0],label="Energy",shrink=.8)
    xx=np.arange(a.shape[0]);ax[1].bar(xx-.18,q["per_label_min"],.36,color=BLUE,label="Minimum over z")
    ax[1].bar(xx+.18,q["per_label_free_energy"],.36,color=ORANGE,label="Free energy over z")
    ax[1].set_xticks(xx,[f"y={i}" for i in xx]);ax[1].set_ylabel("Aggregated energy")
    ax[1].set_title(f"Joint min: y={q['joint_min_label']} · Marginal: y={q['marginal_label']}")
    ax[1].axhline(0,color=GRAY,lw=.8);ax[1].legend(fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.13))
    for cont in ax[1].containers:ax[1].bar_label(cont,fmt="%.4f",padding=4)
    ax[1].margins(y=.22)
    paths.append(save(fig,out,"20-ebm-latent-min-and-marginal.png"))
    paths.append(trellis_figure(g["ebm_trellis"],out))
    return paths

def display4(value):
    return f"{0.0 if round(float(value),4)==0 else value:.4f}"

def trellis_figure(q,out):
    fig,ax=new(2,width=13,height=5.2)
    xx=np.arange(len(q["rows"]));vals=[r["energy"] for r in q["rows"]]
    ax[0].bar(xx,vals,color=[GREEN if v==min(vals) else BLUE for v in vals])
    ax[0].set_xticks(xx,[f"{r['z1']}{r['z2']}{r['y1']}{r['y2']}" for r in q["rows"]],rotation=90,fontsize=8)
    ax[0].set_xlabel("Path (z1, z2, y1, y2)");ax[0].set_ylabel("Sum of four factors")
    ax[0].set_title(f"24 complete paths · minimum = {q['minimum']:.3f}")
    ax[0].axhline(0,color=GRAY,lw=.7)
    stages=q["stages"];tab=[]
    for s in stages:
        tab.append([s["variable"],", ".join(display4(x) for x in s["minimum"]),
            ", ".join(display4(x) for x in s["free_energy"])])
    ax[1].axis("off");t=ax[1].table(cellText=tab,colLabels=["Stage","Minimum","Free energy"],
        cellLoc="center",colWidths=[.12,.42,.46],loc="center")
    t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,2.1)
    ax[1].set_title(f"Reuse 16 factor values · beta = {q['beta']:g}",pad=28)
    ax[1].text(.5,.14,f"Final minimum = {q['minimum_from_dp']:.6f}\nFinal free energy = {q['free_energy_from_dp']:.6f}",
        transform=ax[1].transAxes,ha="center",va="center",fontsize=11)
    return save(fig,out,"21-ebm-trellis-enumeration.png")

if __name__=="__main__":
    import json
    from ebm_examples import run
    out=Path(__file__).parent/"figures"
    print(json.dumps(figures(run(),out),ensure_ascii=False))
