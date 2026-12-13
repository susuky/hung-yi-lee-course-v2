"""Figures and exact small calculations for the advanced RL TA lesson."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"experiments/output/rl2020-advanced-ta"
FIG=ROOT/"assets/figures/rl2020-advanced-ta"
FIG.mkdir(parents=True,exist_ok=True)
SEEDS=[17,29,43]
COL={"broad":"#147d92","narrow":"#c74b35","history":"#147d92","feedback_removed":"#be6430",
     "latest":"#c74b35","archive":"#9467bd","archive_specialist":"#147d92"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titlesize":13,
 "axes.labelsize":11,"figure.dpi":110,"savefig.dpi":130,"axes.spines.top":False,
 "axes.spines.right":False,"axes.grid":True,"grid.alpha":.18,"legend.frameon":False})

def js(name):
    return json.loads((DATA/name).read_text(encoding="utf-8-sig"))
def arr(name):
    return np.load(DATA/name)
def done(fig,name):
    fig.savefig(FIG/(name+".png"),bbox_inches="tight",facecolor="white")
    return fig
def pred(w,x,a):
    u=np.stack([np.asarray(x),np.asarray(a)],axis=-1)
    return (np.tanh(u@w["hidden__weight"].T+w["hidden__bias"])@w["out__weight"].T+w["out__bias"])[...,0]
def truth(x,a):
    return np.clip(.9*np.asarray(x)+.35*np.asarray(a)-.12*np.sin(2*np.asarray(x)),-2,2)
def seed_band(ax,ys,x,color,label):
    ys=np.asarray(ys)
    for y in ys: ax.plot(x,y,color=color,alpha=.25,lw=.8)
    ax.plot(x,ys.mean(0),color=color,lw=2,label=label)
    ax.fill_between(x,ys.min(0),ys.max(0),color=color,alpha=.10)

def dynamics_fit():
    fig,axs=plt.subplots(1,3,figsize=(11.6,3.7),sharex=True,sharey=True)
    x=np.linspace(-2,2,241)
    for ax,a in zip(axs,[-1,0,1]):
        ax.axvspan(-.45,.45,color="#eedcbb",alpha=.55,label="narrow training range")
        ax.plot(x,truth(x,np.full_like(x,a)),"k",lw=2,label="true next state")
        for domain in ["broad","narrow"]:
            w=arr(f"dynamics-{domain}-seed-17.npz")
            ax.plot(x,pred(w,x,np.full_like(x,a)),color=COL[domain],ls="--",label=domain)
        ax.set(title=f"Action {a:+d}",xlabel="Current state x")
    axs[0].set_ylabel("Next state")
    axs[-1].legend(fontsize=9)
    fig.suptitle("Same 65-parameter model; different coverage (seed 17)")
    fig.tight_layout()
    return done(fig,"dynamics-fit")

def dynamics_loss():
    fig,axs=plt.subplots(1,2,figsize=(10.6,4))
    for domain in ["broad","narrow"]:
        ys=[]
        for seed in SEEDS:
            z=arr(f"dynamics-{domain}-seed-{seed}.npz")["trace"]
            ys.append(z[:,1])
        seed_band(axs[0],ys,z[:,0],COL[domain],domain)
    axs[0].set(xlabel="Adam updates",ylabel="Training MSE",yscale="log")
    axs[0].legend()
    models=js("model-results.json")["models"]
    for i,domain in enumerate(["broad","narrow"]):
        for j,metric in enumerate(["training_mse","full_grid_mse"]):
            y=[r[metric] for r in models if r["domain"]==domain]
            xpos=i*3+j
            axs[1].scatter(np.full(3,xpos)+np.array([-.08,0,.08]),y,c=COL[domain],s=45)
            axs[1].plot([xpos-.18,xpos+.18],[np.mean(y)]*2,color="black",lw=2)
    axs[1].set(xticks=[0,1,3,4],xticklabels=["Broad\ntrain","Broad\nfull grid","Narrow\ntrain","Narrow\nfull grid"],
               ylabel="MSE (three seeds; black = mean)",yscale="log")
    fig.suptitle("A lower training loss can accompany much worse extrapolation")
    fig.tight_layout()
    return done(fig,"dynamics-loss")

def rollout_error():
    fig,ax=plt.subplots(figsize=(8.5,4.3))
    for domain in ["broad","narrow"]:
        ys=[arr(f"rollout-error-{domain}-seed-{s}.npz")["mse_by_step"][1:] for s in SEEDS]
        seed_band(ax,ys,np.arange(1,21),COL[domain],domain)
    ax.set(xlabel="Open-loop rollout step",ylabel="State prediction MSE",yscale="log",xticks=[1,5,10,15,20])
    ax.legend()
    ax.set_title("300 random-action trajectories per seed")
    fig.tight_layout()
    return done(fig,"rollout-error")

def control_returns():
    rows=js("model-results.json")["control"]
    fig,ax=plt.subplots(figsize=(8.5,4.5))
    for domain in ["broad","narrow"]:
        ys=[[next(r["mean_return"] for r in rows if r["seed"]==s and r["method"]==f"{domain}_h{h}") for h in [1,3,8]] for s in SEEDS]
        seed_band(ax,ys,[1,3,8],COL[domain],domain)
        ax.scatter([1,3,8],np.mean(ys,0),color=COL[domain],s=40)
    oracle=np.mean([r["mean_return"] for r in rows if r["method"]=="oracle_h8"])
    ax.axhline(oracle,color="black",ls=":",label=f"True model, H=8: {oracle:.2f}")
    ax.set(xlabel="Planning horizon H (192 candidate plans)",ylabel="Mean return over 48 episodes (higher is better)",xticks=[1,3,8])
    ax.legend()
    ax.set_title("Replanning every step does not remove model exploitation")
    fig.tight_layout()
    return done(fig,"control-returns")

def control_optimism():
    rows=js("model-results.json")["control"]
    fig,ax=plt.subplots(figsize=(8.5,4.2))
    for domain in ["broad","narrow"]:
        ys=[[next(r["mean_plan_optimism"] for r in rows if r["seed"]==s and r["method"]==f"{domain}_h{h}") for h in [1,3,8]] for s in SEEDS]
        seed_band(ax,ys,[1,3,8],COL[domain],domain)
        ax.scatter([1,3,8],np.mean(ys,0),color=COL[domain])
    ax.axhline(0,color="black",lw=.8)
    ax.set(xlabel="Planning horizon H",ylabel="True cost - predicted cost of selected plan",xticks=[1,3,8])
    ax.legend()
    ax.set_title("The chosen long plans look cheap only inside the narrow model")
    fig.tight_layout()
    return done(fig,"control-optimism")

def control_trajectories():
    fig,axs=plt.subplots(2,2,figsize=(10.6,6.5),sharex=True,sharey=True)
    for ax,method in zip(axs.flat,["broad_h3","narrow_h8","oracle_h8","random"]):
        z=arr(f"control-{method}-seed-17.npz");ep=0
        ax.plot(np.arange(25),z["states"][ep],marker=".",color="#147d92")
        ax.axhline(z["goals"][ep],color="#c74b35",ls="--",label="goal")
        ret=z["rewards"][ep].sum()
        ax.set(title=f"{method}: return {ret:.3f}",xlabel="Real environment step",ylabel="State x",ylim=(-2.1,2.1))
        ax.legend(fontsize=9)
    fig.suptitle("The same first test episode, seed 17")
    fig.tight_layout()
    return done(fig,"control-trajectories")

def selected_plan():
    fig,axs=plt.subplots(1,2,figsize=(10.6,4),sharey=True)
    rec=[]
    for ax,domain in zip(axs,["broad","narrow"]):
        z=arr(f"control-{domain}_h8-seed-17.npz")
        w=arr(f"dynamics-{domain}-seed-17.npz")
        aa=z["selected_action_sequences"][0,0]
        px=[float(z["initial"][0])];tx=px.copy()
        for a in aa:
            px.append(float(pred(w,np.array(px[-1]),np.array(a))))
            tx.append(float(truth(tx[-1],a)))
        ax.plot(range(9),px,"o--",color=COL[domain],label="model prediction")
        ax.plot(range(9),tx,".-",color="black",label="same plan in true dynamics")
        ax.axhline(z["goals"][0],color="#777777",ls=":",label="goal")
        ax.set(title=domain,xlabel="Imagined plan step",ylabel="State x")
        ax.legend(fontsize=8.5)
        rec.append({"domain":domain,"actions":aa.tolist(),"predicted_states":px,"true_states":tx,
                    "predicted_cost":float(z["predicted_plan_cost"][0,0]),
                    "true_cost":float(z["true_same_plan_cost"][0,0])})
    (DATA/"selected-plan-example.json").write_text(json.dumps(rec,indent=2),encoding="utf-8")
    fig.suptitle("Chosen H=8 plan at the first decision (seed 17, episode 0)")
    fig.tight_layout()
    return done(fig,"selected-plan")

def metarl_training():
    fig,ax=plt.subplots(figsize=(9,4.5))
    for route in ["history","feedback_removed"]:
        ys=[]
        for seed in SEEDS:
            z=arr(f"metarl-{route}-seed-{seed}-training.npz")["trace"]
            ys.append(np.convolve(z[:,1],np.ones(50)/50,mode="valid"))
        seed_band(ax,ys,np.arange(50,1001),COL[route],route.replace("_"," "))
    ax.axhline(6,color="#777777",ls=":",label="random expected return")
    ax.set(xlabel="Adam updates",ylabel="Training reward per 12-pull trial (50-update mean)",ylim=(4.8,10))
    ax.legend()
    ax.set_title("The recurrent learner needs the action/reward feedback")
    fig.tight_layout()
    return done(fig,"metarl-training")

def metarl_pulls():
    runs=js("metarl-results.json")["runs"]
    fig,ax=plt.subplots(figsize=(9,4.5))
    for route in ["history","feedback_removed"]:
        ys=[r["evaluations"]["matched"]["reward_by_pull"] for r in runs if r["route"]==route]
        seed_band(ax,ys,np.arange(1,13),COL[route],route.replace("_"," "))
    for key,col in [("bayes_greedy","#777777"),("oracle","#ab8c16")]:
        yy=[r["evaluations"][key]["reward_by_pull"] for r in runs if r["route"]=="history"]
        ax.plot(np.arange(1,13),np.mean(yy,0),color=col,ls="--",label=key.replace("_"," "))
    ax.set(xlabel="Pull within a fresh trial",ylabel="Mean reward (2048 trials per seed)",ylim=(.4,.86),xticks=np.arange(1,13))
    ax.legend(ncol=2,fontsize=9)
    ax.set_title("Test weights stay fixed while the recurrent state changes")
    fig.tight_layout()
    return done(fig,"metarl-pulls")

def metarl_transfer():
    runs=js("metarl-results.json")["runs"]
    fig,ax=plt.subplots(figsize=(9.3,4.6))
    for j,route in enumerate(["history","feedback_removed"]):
        for k,key in enumerate(["matched","closer_arms","switch_after_six"]):
            yy=[r["evaluations"][key]["mean_total_reward"] for r in runs if r["route"]==route]
            x=k+(j-.5)*.28
            ax.scatter(x+np.array([-.04,0,.04]),yy,color=COL[route],s=50,label=route.replace("_"," ") if k==0 else None)
            ax.plot([x-.11,x+.11],[np.mean(yy)]*2,color=COL[route],lw=3)
    ax.axhline(6,color="black",ls=":",label="random expected return")
    ax.set(xticks=[0,1,2],xticklabels=["Matched\n(.8, .2)","Closer arms\n(.65, .35)","Swap arms\nafter pull 6"],
           ylabel="Reward per 12-pull trial",ylim=(4.7,10))
    ax.legend(fontsize=9)
    ax.set_title("Three test distributions; each dot is one training seed")
    fig.tight_layout()
    return done(fig,"metarl-transfer")

def metarl_switch():
    runs=js("metarl-results.json")["runs"]
    fig,ax=plt.subplots(figsize=(9,4.4))
    for key,col,label in [("matched","#147d92","history: fixed arms"),("switch_after_six","#c74b35","history: arms swapped")]:
        ys=[r["evaluations"][key]["reward_by_pull"] for r in runs if r["route"]=="history"]
        seed_band(ax,ys,np.arange(1,13),col,label)
    ys=[r["evaluations"]["switch_after_six"]["reward_by_pull"] for r in runs if r["route"]=="feedback_removed"]
    ax.plot(np.arange(1,13),np.mean(ys,0),color="#777777",ls="--",label="feedback removed: swapped")
    ax.axvline(6.5,color="black",ls=":")
    ax.set(xlabel="Pull",ylabel="Mean reward",ylim=(.15,.86),xticks=np.arange(1,13))
    ax.legend(fontsize=9)
    ax.set_title("A prior that the task stays fixed becomes inertia after a switch")
    fig.tight_layout()
    return done(fig,"metarl-switch")

def memory_probe_values():
    w=arr("metarl-history-seed-17-evaluation.npz")
    def sigmoid(x): return 1/(1+np.exp(-x))
    results=[]
    for name,rewards in [("three wins",[1,1,1,0,0,1]),("three losses",[0,0,0,1,1,0])]:
        h=np.zeros(12);x=np.array([0.,0.,0.,1.]);probs=[];hs=[]
        for t in range(7):
            gi=x@w["memory__weight_ih"].T+w["memory__bias_ih"]
            gh=h@w["memory__weight_hh"].T+w["memory__bias_hh"]
            ir,iz,inn=np.split(gi,3);hr,hz,hn=np.split(gh,3)
            r=sigmoid(ir+hr);z=sigmoid(iz+hz);n=np.tanh(inn+r*hn)
            h=(1-z)*n+z*h
            logits=h@w["head__weight"].T+w["head__bias"]
            pp=np.exp(logits-logits.max());pp/=pp.sum();probs.append(float(pp[0]));hs.append(h.tolist())
            if t<6:x=np.array([1.,0.,float(rewards[t]),0.])
        results.append({"name":name,"forced_action":0,"observed_rewards":rewards,"p_action0":probs,"hidden":hs})
    (DATA/"metarl-memory-probe.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    return results

def metarl_memory():
    results=memory_probe_values()
    fig,ax=plt.subplots(figsize=(8.5,4.2))
    for r,col in zip(results,["#147d92","#c74b35"]):
        ax.plot(range(7),r["p_action0"],"o-",color=col,label=r["name"]+"; then "+str(r["observed_rewards"][3:]))
    ax.axhline(.5,color="#777777",ls=":")
    ax.set(xlabel="Number of supplied past action/reward pairs",ylabel="Policy probability of action 0",ylim=(0,1),xticks=range(7))
    ax.legend(fontsize=9)
    ax.set_title("Same trained weights, two controlled feedback histories (seed 17)")
    fig.tight_layout()
    return done(fig,"metarl-memory")

def league_simplex():
    fig,axs=plt.subplots(1,3,figsize=(11.5,3.9))
    verts=np.array([[0,0],[1,0],[.5,np.sqrt(3)/2]])
    for ax,route in zip(axs,["latest","archive","archive_specialist"]):
        z=arr(f"league-{route}-seed-17.npz");xy=z["policy_p"]@verts
        tri=np.vstack([verts,verts[0]]);ax.plot(*tri.T,color="#777777",lw=1)
        ax.plot(*xy.T,color=COL[route],alpha=.8,lw=1)
        ax.scatter(*xy[0],color="black",marker="x",s=40,label="start")
        ax.scatter(*xy[-1],color=COL[route],s=55,label="final")
        center=verts.mean(0);ax.scatter(*center,color="black",marker="+",s=60,label="uniform")
        for v,txt in zip(verts,["Rock","Paper","Scissors"]):
            ax.annotate(txt,v,xytext=(0,-16 if txt!="Scissors" else 6),textcoords="offset points",ha="center",fontsize=10)
        ax.set_title(route.replace("_","\n"))
        ax.set_aspect("equal");ax.axis("off")
    axs[-1].legend(loc="lower right",fontsize=8)
    fig.suptitle("Player p's probability trajectory, all 2000 updates (seed 17)")
    fig.tight_layout()
    return done(fig,"league-simplex")

def league_nashconv():
    fig,axs=plt.subplots(1,2,figsize=(11.2,4.2),sharey=True)
    for route in ["latest","archive","archive_specialist"]:
        zz=[arr(f"league-{route}-seed-{s}.npz") for s in SEEDS]
        for ax,key in zip(axs,["metrics","average_metrics"]):
            seed_band(ax,[z[key][:,1] for z in zz],np.arange(2001),COL[route],route.replace("_"," "))
    for ax,title in zip(axs,["Current policies","Time-averaged policies"]):
        ax.set(title=title,xlabel="Gradient updates",ylabel="NashConv (lower is better)",yscale="log",ylim=(.0006,3))
    axs[1].legend(fontsize=8)
    fig.suptitle("A uniform archive and one gradient step can still collapse")
    fig.tight_layout()
    return done(fig,"league-nashconv")

def league_final():
    rows=js("league-results.json")["runs"]
    fig,axs=plt.subplots(1,2,figsize=(10.8,4.2),sharey=True)
    routes=["latest","archive","archive_specialist"]
    for ax,key,title in zip(axs,["current_nashconv","average_nashconv"],["Current","Time average"]):
        for k,route in enumerate(routes):
            ys=[r[key] for r in rows if r["route"]==route]
            ax.scatter(np.array([k-.06,k,k+.06]),ys,color=COL[route],s=50)
            ax.plot([k-.15,k+.15],[np.mean(ys)]*2,color="black",lw=2)
        ax.set(xticks=range(3),xticklabels=["latest","archive","archive +\nspecialist"],ylabel="Final NashConv",yscale="log",ylim=(.0007,3),title=title)
    fig.suptitle("All three seeds; specialist = 50% exact current best response")
    fig.tight_layout()
    return done(fig,"league-final")

def kl_prior():
    m=js("mechanisms.json")["kl"]
    fig,ax=plt.subplots(figsize=(8.5,4))
    vals=[m["uniform"],m["learned_prior"],m["mismatched_prior"]]
    bars=ax.bar(["Uniform (.5, .5)","Aligned (.75, .25)","Mismatched (.1, .9)"],vals,color=["#777777","#147d92","#c74b35"],width=.6)
    for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.025,f"{v:.6f}",ha="center")
    ax.set(ylabel="KL(policy || prior), nats",ylim=(0,1.55),title="The same policy (.8, .2), three different priors")
    fig.tight_layout()
    return done(fig,"kl-prior")

def influence():
    m=js("mechanisms.json")["influence"]
    fig,axs=plt.subplots(1,2,figsize=(10.7,4))
    mat=np.array(m["conditional"]);im=axs[0].imshow(mat,cmap="Blues",vmin=0,vmax=1)
    for i in range(2):
        for j in range(2):axs[0].text(j,i,f"{mat[i,j]:.1f}",ha="center",va="center",color="white" if mat[i,j]>.5 else "black",fontsize=18)
    axs[0].set(xticks=[0,1],xticklabels=["Other: 0","Other: 1"],yticks=[0,1],yticklabels=["Own: 0","Own: 1"],title="Conditional response P(other | own)")
    axs[0].grid(False)
    for j,(vals,col,label) in enumerate([(m["conditional_kl"]+[m["mutual_information"]],"#147d92","own prior (.5, .5)"),(m["skew_conditional_kl"]+[m["skew_mutual_information"]],"#c74b35","own prior (.9, .1)")]):
        xpos=np.arange(3)+(j-.5)*.32
        axs[1].bar(xpos,vals,width=.3,color=col,label=label)
        for x,y in zip(xpos,vals):axs[1].text(x,y+.012,f"{y:.3f}",ha="center",fontsize=9)
    axs[1].set(xticks=range(3),xticklabels=["KL if own=0","KL if own=1","Mean = MI"],ylabel="Nats",ylim=(0,.78),title="Changing the counterfactual marginal")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    return done(fig,"influence")

def lambda_values(lam):
    r=np.array([1.,0.,2.]);v=np.array([.4,.7,0.]);out=np.zeros(3);nxt=0.
    for t in [2,1,0]:
        out[t]=r[t]+.9*((1-lam)*v[t]+lam*nxt);nxt=out[t]
    return out
def lambda_return():
    xs=np.linspace(0,1,101);ys=np.array([lambda_values(x) for x in xs])
    fig,ax=plt.subplots(figsize=(8.5,4))
    for t,col in enumerate(["#147d92","#c74b35","#777777"]):ax.plot(xs,ys[:,t],color=col,label=f"G_lambda at t={t}")
    y=lambda_values(.6)
    ax.scatter([.6]*3,y,c=["#147d92","#c74b35","#777777"],s=40)
    ax.annotate("G0 = 1.86328",(.6,y[0]),xytext=(.25,2.35),arrowprops={"arrowstyle":"->"},fontsize=11)
    ax.set(xlabel="Lambda",ylabel="Bootstrapped return",title="Rewards [1, 0, 2], next values [.4, .7, 0], gamma=.9",ylim=(-.05,2.8))
    ax.legend()
    fig.tight_layout()
    return done(fig,"lambda-return")

def maml():
    fig,axs=plt.subplots(1,2,figsize=(10.5,4),sharex=True,sharey=True)
    theta=.2;alpha=.1;xs=np.linspace(-1.6,2.6,180)
    for ax,y,col in zip(axs,[-1,2],["#147d92","#c74b35"]):
        adapted=theta-alpha*2*(theta-y)
        ax.plot(xs,(xs-y)**2,color=col)
        ax.scatter([theta,adapted],[(theta-y)**2,(adapted-y)**2],c=["black",col],s=45)
        ax.annotate("",(adapted,(adapted-y)**2),(theta,(theta-y)**2),arrowprops={"arrowstyle":"->","color":col,"lw":2})
        ax.set(title=f"Task target {y}: theta' = {adapted:.2f}",xlabel="Parameter theta",ylabel="Loss (theta - target)^2",ylim=(0,8))
    fig.suptitle("MAML: outer loss measures the parameter after the inner update")
    fig.tight_layout()
    return done(fig,"maml")

def centralized_critic():
    fig,axs=plt.subplots(1,2,figsize=(10.5,4))
    table=np.eye(2);axs[0].imshow(table,cmap="Blues",vmin=0,vmax=1)
    for i in range(2):
        for j in range(2):axs[0].text(j,i,str(int(table[i,j])),ha="center",va="center",fontsize=22,color="white" if i==j else "black")
    axs[0].set(xticks=[0,1],xticklabels=["Other: 0","Other: 1"],yticks=[0,1],yticklabels=["Own: 0","Own: 1"],title="Fixed joint-action reward")
    axs[0].grid(False)
    p=np.linspace(0,1,101)
    axs[1].plot(p,p,color="#147d92",label="Q(own action 0)")
    axs[1].plot(p,1-p,color="#c74b35",label="Q(own action 1)")
    for x in [.2,.8]:axs[1].axvline(x,color="#777777",ls=":",lw=1)
    axs[1].set(xlabel="Other agent P(action 0)",ylabel="Expected reward",title="Own-action values change with the other policy",ylim=(0,1))
    axs[1].legend(fontsize=9)
    fig.tight_layout()
    return done(fig,"centralized-critic")

PLOTS=[dynamics_fit,dynamics_loss,rollout_error,control_returns,control_optimism,control_trajectories,
 selected_plan,metarl_training,metarl_pulls,metarl_transfer,metarl_switch,metarl_memory,
 league_simplex,league_nashconv,league_final,kl_prior,influence,lambda_return,maml,centralized_critic]

if __name__=="__main__":
    for plot in PLOTS:
        fig=plot()
        plt.close(fig)
        print(plot.__name__,flush=True)
