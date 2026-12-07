"""Render plots from the saved, executable imitation-learning experiments."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS=["#2463a5","#dc6c29","#278d71","#8756a6"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
 "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":120,
 "savefig.dpi":150,"axes.titleweight":"bold"})
def render(results_dir,figures_dir):
    results_dir,figures_dir=Path(results_dir),Path(figures_dir)
    figures_dir.mkdir(parents=True,exist_ok=True)
    d=json.loads((results_dir/"results.json").read_text(encoding="utf-8"))
    manifest=[]
    def save(fig,name,note):
        fig.tight_layout()
        path=figures_dir/(name+".png")
        fig.savefig(path,bbox_inches="tight")
        plt.close(fig)
        manifest.append(dict(file=path.name,note=note))
    b=d["bc_dagger"]
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    names=["bc","dagger"]
    rates=[b["test"][x]["rate"] for x in names]
    bars=ax[0].bar(["Expert-only BC","DAgger"],rates,color=COLORS[:2],width=.55)
    for bar,name in zip(bars,names):
        r=b["test"][name]
        ax[0].text(bar.get_x()+bar.get_width()/2,bar.get_height()+.025,
                   f'{r["success"]:,} / {r["total"]:,}',ha="center")
    ax[0].set(ylim=(0,1.1),ylabel="60-step completion rate",title="Same stochastic policy mechanism")
    h=b["histories"]
    ax[1].plot([x["iteration"] for x in h],
               [x["validation_success"]/x["validation_n"] for x in h],"-o",color=COLORS[1],label="Validation, 300 episodes")
    ax[1].plot([x["iteration"] for x in h],[x["exact_success"] for x in h],"--",color=COLORS[0],label="Exact transition recursion")
    ax[1].set(ylim=(0,1.05),xlabel="DAgger iteration",ylabel="Completion probability",title="Student states change the labels")
    ax[1].legend(loc="lower right")
    save(fig,"bc-dagger","2000 test episodes per method, seed2019; validation selects earliest best iteration.")
    c=d["compounding"]
    fig,ax=plt.subplots(figsize=(8,4.5))
    for key,label,style,color in [
      ("absorbing_expected_bad_steps","Mistake persists","-",COLORS[0]),
      ("one_step_recovery_expected_bad_steps","Recover after one bad step","-",COLORS[2]),
      ("small_error_approximation","Small-epsilon*T approximation","--",COLORS[1])]:
        ax.plot(c["horizons"],c[key],style,label=label,color=color)
    ax.set(xlabel="Horizon T",ylabel="Expected costly steps",title="One-step error probability = 0.01")
    ax.legend();ax.text(.02,.96,"Dashed curve is accurate when epsilon*T is small.",
                       transform=ax.transAxes,va="top")
    save(fig,"compounding","Absorbing-error exact expectation versus one-step recovery; dashed is first-order approximation.")
    irl=d["irl"]
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ph=irl["perceptron"];scores=np.array([r["scores"] for r in ph])
    for j,label in enumerate(["Candidate 0","Candidate 1","Expert"]):
        ax[0].plot(range(len(ph)),scores[:,j],"-o",label=label,color=COLORS[j])
    ax[0].set(xlabel="Perceptron iteration",ylabel="w dot feature",title="Refit reward, then solve for a policy")
    ax[0].legend()
    mh=irl["mmp"]["history"]
    ax[1].plot([r["step"] for r in mh],[r["objective"] for r in mh],color=COLORS[0],label="Hinge + L2")
    ax[1].plot([r["step"] for r in mh],[r["hinge"] for r in mh],color=COLORS[1],label="Structured hinge")
    ax[1].set(xlabel="Subgradient step",ylabel="Loss",title="Loss-augmented candidate search")
    ax[1].legend()
    save(fig,"feature-irl","Three enumerated policies; score direction and structured hinge are computed exactly.")
    dc=d["delayed_credit"]
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for name,label,color in [("return_to_go","Future return",COLORS[0]),("immediate_only","Immediate score only",COLORS[1])]:
        hh=dc["histories"][name]
        ax[0].plot([r["step"] for r in hh],[r["right_probability"] for r in hh],label=label,color=color)
        ax[1].plot([r["step"] for r in hh],[r["actual_undiscounted_return"] for r in hh],label=label,color=color)
    ax[0].set(xlabel="Policy update",ylabel="P(right)",ylim=(0,1),title="Right: low first score, better total")
    ax[1].set(xlabel="Policy update",ylabel="Actual five-step total",title="Training signal changes the outcome")
    ax[0].legend();ax[1].legend()
    save(fig,"delayed-credit","Left total1.1 versus right3.9; first scores0.7 versus0.3.")
    g=d["gail"];hh=g["history"]
    fig,ax=plt.subplots(1,3,figsize=(13,4))
    ax[0].semilogy([r["step"] for r in hh],[r["js"] for r in hh],color=COLORS[0])
    ax[0].set(xlabel="Actor update",ylabel="JS divergence (nats)",title="Occupancy matching")
    x=np.arange(3)
    ax[1].bar(x-.17,np.array(g["expert_policy"])[:,0],width=.34,label="Expert",color=COLORS[0])
    ax[1].bar(x+.17,np.array(g["final_policy"])[:,0],width=.34,label="Learned",color=COLORS[1])
    ax[1].set(xticks=x,xticklabels=["s0","s1","s2"],ylim=(0,1),ylabel="P(action 0)",title="Recovered stochastic policy")
    ax[1].legend()
    image=ax[2].imshow(np.array(g["final_occupancy"]),vmin=0,vmax=.65,cmap="Blues")
    for s in range(3):
        for a in range(2):
            ax[2].text(a,s,f'{g["final_occupancy"][s][a]:.4f}',ha="center",va="center",
                       color="white" if g["final_occupancy"][s][a]>.35 else "black")
    ax[2].set(xticks=[0,1],xticklabels=["a0","a1"],yticks=[0,1,2],yticklabels=["s0","s1","s2"],title="Normalized occupancy")
    fig.colorbar(image,ax=ax[2],shrink=.8)
    save(fig,"gail-occupancy","Exact finite MDP, gamma0.95,800 actor steps,5 discriminator steps each.")
    im=d["importance_sampling"]
    fig,ax=plt.subplots(figsize=(9,4))
    x=np.arange(3)
    for j,(key,label) in enumerate([("exact_distribution","Exact Boltzmann"),("importance_distribution","Correct /q"),("without_proposal_correction","Omit /q")]):
        ax.bar(x+(j-1)*.23,im[key],width=.23,label=label,color=COLORS[j])
    ax.set(xticks=x,xticklabels=["Trajectory 0","Trajectory 1","Trajectory 2"],
           ylabel="Normalized trajectory weight",title="Sampling frequency must be accounted for")
    ax.legend()
    save(fig,"importance-weights","100/300/600 samples from q=[.1,.3,.6], costs[.2,1,2].")
    gr=d["grl"]
    fig,ax=plt.subplots(figsize=(9,4))
    x=np.arange(4)
    for j,(key,label) in enumerate([("feature_gradient_task","Task gradient"),("feature_gradient_domain","Domain gradient"),("actual_feature_gradient","Task - 0.3 domain")]):
        ax.bar(x+(j-1)*.24,np.array(gr[key]).ravel(),width=.24,label=label,color=COLORS[j])
    ax.axhline(0,color="#777",linewidth=.7)
    ax.set(xticks=x,xticklabels=["W00","W01","W10","W11"],ylabel="Gradient",title="Reverse only the feature path")
    ax.legend()
    save(fig,"gradient-reversal","Heads minimize their own CE; lambda applied once. Four feature parameters compared.")
    o=d["one_shot"];raw=np.load(results_dir/"one-shot-tests.npz")
    k=10
    good_index=raw["k10_attention"].argmax(1)==raw["k10_goal"]
    indices=np.flatnonzero(good_index & (raw["k10_final_distance"]>.05))
    case=int(indices[0])
    relative=raw["k10_demo_relative"][case]
    query=raw["k10_query_landmarks"][case]
    agent=raw["k10_query_agent"][case]
    goal=int(raw["k10_goal"][case]);weights=raw["k10_attention"][case]
    predicted=agent+raw["k10_predicted_action"][case]
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    ax[0,0].scatter(relative[:,0],relative[:,1],c=weights,cmap="viridis",s=80,vmin=0,vmax=1)
    for j,p in enumerate(relative):ax[0,0].annotate(str(j),p,xytext=(5,5),textcoords="offset points")
    ax[0,0].scatter([0],[0],marker="x",color="red",s=90,label="Demo endpoint")
    ax[0,0].set(title="A new demonstration identifies the target",xlabel="Relative x",ylabel="Relative y")
    ax[0,0].legend()
    ax[0,1].scatter(query[:,0],query[:,1],c=weights,cmap="viridis",s=80,vmin=0,vmax=1)
    for j,p in enumerate(query):ax[0,1].annotate(str(j),p,xytext=(5,5),textcoords="offset points")
    path=[agent.copy()];position=agent.copy()
    for _ in range(8):
        position+=.5*(predicted-position);path.append(position.copy())
    path=np.array(path);ax[0,1].plot(path[:,0],path[:,1],"-o",ms=3,color=COLORS[1],label="Executed path")
    ax[0,1].scatter(*query[goal],marker="*",s=220,facecolors="none",edgecolors="red",label="Intended target")
    ax[0,1].scatter(*predicted,marker="+",s=100,color="black",label="Soft-attention target")
    ax[0,1].set(title=f"Correct argmax; final distance = {raw['k10_final_distance'][case]:.3f}",xlabel="Query x",ylabel="Query y")
    ax[0,1].legend(fontsize=8)
    ax[1,0].bar(np.arange(k),weights,color=COLORS[0])
    ax[1,0].set(xticks=np.arange(k),xlabel="Landmark index",ylabel="Attention",title=f"Illustrative test case {case}, target {goal}")
    ks=["2","4","10"];x=np.arange(3)
    ax[1,1].bar(x-.18,[o["tests"][z]["target_selection_correct"]/2000 for z in ks],width=.36,label="Correct argmax",color=COLORS[0])
    ax[1,1].bar(x+.18,[o["tests"][z]["reached_rate"] for z in ks],width=.36,label="Reached within 0.05",color=COLORS[1])
    ax[1,1].set(xticks=x,xticklabels=ks,xlabel="Number of landmarks",ylabel="Fraction of 2000 new scenes",ylim=(.85,1.02),title="Target choice and execution distance")
    ax[1,1].legend(fontsize=9)
    save(fig,"one-shot-attention",f"First k10 test case with correct argmax and distance>0.05: index {case}; all denominators2000.")
    manifest[-1].update(test_case=case,target=goal,distance=float(raw["k10_final_distance"][case]))
    inf=d["information"]
    fig,ax=plt.subplots(1,3,figsize=(12,4))
    for j,name in enumerate(["no_information","with_information"]):
        matrix=np.array(inf["finals"][name]["policy"])
        ax[j].imshow(matrix,cmap="Blues",vmin=0,vmax=1)
        for c in range(2):
            for a in range(2):
                ax[j].text(a,c,f"{matrix[c,a]:.4f}",ha="center",va="center",color="white" if matrix[c,a]>.65 else "black")
        ax[j].set(xticks=[0,1],yticks=[0,1],xlabel="Action",ylabel="Code",
                  title=["Without code objective","With code objective"][j])
    for name,label,color in [("no_information","No MI term",COLORS[0]),("with_information","MI term",COLORS[1])]:
        hh=inf["histories"][name]
        ax[2].plot([x["step"] for x in hh],[x["mutual_information"] for x in hh],label=label,color=color)
    ax[2].axhline(np.log(2),ls="--",color="#777",label="log(2)")
    ax[2].set(xlabel="Update",ylabel="I(code; action), nats",title="Same marginal, different control")
    ax[2].legend(fontsize=9)
    save(fig,"skill-information","Both action marginals remain0.5/0.5. Predictor Q and policy are both optimized.")
    (results_dir/"plots.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("plots",len(manifest))
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",default=str(Path(__file__).parent/"results"))
    p.add_argument("--figures",default=str(Path(__file__).parent/"figures"))
    a=p.parse_args();render(a.results,a.figures)
