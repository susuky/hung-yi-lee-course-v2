# %%
from pathlib import Path
import json, math, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
ROOT=Path.cwd()
if not (ROOT/"content").exists() and (ROOT.parent/"content").exists():
    ROOT=ROOT.parent
OUT=ROOT/"experiments/output/imitation-perspectives-2018"
FIG=ROOT/"assets/figures/imitation-perspectives-2018"
OUT.mkdir(parents=True,exist_ok=True)
FIG.mkdir(parents=True,exist_ok=True)
PARK_STEPS=1600
DOMAIN_STEPS=2000
DOMAIN_LAMBDA=1.0
ACTOR_UPDATES=120
ACTOR_BATCH=64
ACTOR_LR=0.5
SEED=2018
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
    "axes.spines.top":False,"axes.spines.right":False,
    "figure.facecolor":"#faf8f4","axes.facecolor":"#faf8f4",
    "savefig.facecolor":"#faf8f4"})
results={"source_video":"rl_ozvqQUU8","environment":{"python":sys.version.split()[0],
    "numpy":np.__version__,"torch":torch.__version__,"device":"cpu","dtype":"float64"},
    "settings":{"parking_steps":PARK_STEPS,"domain_steps":DOMAIN_STEPS,
    "domain_lambda":DOMAIN_LAMBDA,"actor_updates":ACTOR_UPDATES,
    "actor_batch":ACTOR_BATCH,"actor_lr":ACTOR_LR,"seed":SEED}}
def show(value):
    print(json.dumps(value,ensure_ascii=False,indent=2))
def save_plot(fig,name):
    fig.savefig(FIG/name,dpi=130)
    plt.close(fig)
show(results["environment"])

# %%
POSITIONS={"A":(0,0),"B":(0,2),"C":(0,4),"D":(2,4),"E":(4,4),
           "F":(4,2),"G":(4,0),"H":(2,0),"P":(2,2)}
RING=list("ABCDEFGH")
EDGES={s:[] for s in POSITIONS}
for i,a in enumerate(RING):
    b=RING[(i+1)%8]
    EDGES[a].append((b,"F",0))
    EDGES[b].append((a,"R",0))
for a,off in [("H",0),("B",1),("F",1)]:
    EDGES[a].append(("P","F",off))
FEATURE_NAMES=["forward","reverse","switches","offroad","bends"]
def route_features(nodes,moves):
    phi=np.zeros(5)
    old="F"
    directions=[]
    for (a,b),(gear,offroad) in zip(zip(nodes,nodes[1:]),moves):
        vector=np.array(POSITIONS[b])-np.array(POSITIONS[a])
        length=np.linalg.norm(vector)
        directions.append(vector/length)
        phi[0 if gear=="F" else 1]+=length
        phi[2]+=gear!=old
        phi[3]+=offroad*length
        old=gear
    phi[4]=sum(not np.allclose(a,b) for a,b in zip(directions,directions[1:]))
    return phi
def enumerate_routes(start):
    answer=[]
    def visit(nodes,moves):
        if nodes[-1]=="P":
            answer.append({"nodes":nodes,"moves":moves,
                           "phi":route_features(nodes,moves).tolist()})
            return
        for next_node,gear,offroad in EDGES[nodes[-1]]:
            if next_node not in nodes:
                visit(nodes+[next_node],moves+[(gear,offroad)])
    visit([start],[])
    return answer
ROUTES={s:enumerate_routes(s) for s in RING}
PHI={s:np.array([r["phi"] for r in rows]) for s,rows in ROUTES.items()}
TEACHER_WEIGHTS={"lane":np.array([1.,8.,2.,10.,.25]),
                "shortcut":np.array([1.,8.,2.,0.,.25]),
                "reverse":np.array([1.,1.,.1,10.,.25])}
def choose(start,weights):
    return int(np.argmin(PHI[start]@weights))
canonical_indices=[0,2,5]
manual=[{"route":ROUTES["A"][i]["nodes"],"phi":ROUTES["A"][i]["phi"],
         "costs":{name:float(PHI["A"][i]@w) for name,w in TEACHER_WEIGHTS.items()}}
        for i in canonical_indices]
results["parking_graph"]={"positions":POSITIONS,"edges":EDGES,"feature_names":FEATURE_NAMES,
    "initial_gear":"F","candidate_counts":{s:len(r) for s,r in ROUTES.items()},
    "routes":ROUTES,"teacher_weights":{k:w.tolist() for k,w in TEACHER_WEIGHTS.items()},
    "manual_three_routes":manual}
show(manual)

# %%
def draw_parking(ax,path=None,title=""):
    for i,a in enumerate(RING):
        b=RING[(i+1)%8]
        pa,pb=np.array(POSITIONS[a]),np.array(POSITIONS[b])
        ax.plot([pa[0],pb[0]],[pa[1],pb[1]],lw=13,color="#ddd8cf",zorder=0)
    for a,off in [("H",0),("B",1),("F",1)]:
        pa,pb=np.array(POSITIONS[a]),np.array(POSITIONS["P"])
        ax.plot([pa[0],pb[0]],[pa[1],pb[1]],ls="--" if off else "-",
                lw=2 if off else 9,color="#bca98f" if off else "#ddd8cf",zorder=0)
    for key,(x,y) in POSITIONS.items():
        ax.scatter(x,y,s=24,color="#46525d",zorder=2)
        ax.text(x+.13,y+.13,key,fontsize=12,weight="bold")
    if path:
        for a,b in zip(path,path[1:]):
            pa,pb=np.array(POSITIONS[a],float),np.array(POSITIONS[b],float)
            ax.annotate("",xy=pa+.83*(pb-pa),xytext=pa+.12*(pb-pa),
                arrowprops={"arrowstyle":"->","lw":2.6,"color":"#197388"})
    ax.set(xlim=(-.5,4.8),ylim=(-.5,4.8),aspect="equal",title=title)
    ax.set_xticks([]);ax.set_yticks([])
fig,axs=plt.subplots(1,3,figsize=(11.2,4.2),layout="constrained")
for ax,name in zip(axs,TEACHER_WEIGHTS):
    idx=choose("A",TEACHER_WEIGHTS[name])
    route=ROUTES["A"][idx]
    draw_parking(ax,route["nodes"],
        name.title()+" preference\n"+" → ".join(route["nodes"]))
save_plot(fig,"01-parking-routes.png")

# %%
TRAIN_STARTS=list("BCDG")
HOLDOUT_START="A"
def make_demonstrations(weights,starts):
    return {s:choose(s,weights) for s in starts}
def parking_loss_gradient(weights,demos):
    gradient=np.zeros(5)
    loss=0.
    active={}
    for start,expert_index in demos.items():
        phi=PHI[start]
        expert=phi[expert_index]
        margin=np.any(phi!=expert,axis=1).astype(float)
        violations=expert@weights-phi@weights+margin
        violations[expert_index]=0.
        worst=int(np.argmax(violations))
        loss+=float(violations[worst])/len(demos)
        gradient+=(expert-phi[worst])/len(demos)
        active[start]=worst
    return loss,gradient,active
def fit_parking(demos,steps=PARK_STEPS,initial=None):
    parameters=np.array([1.,0.,0.]) if initial is None else np.array(initial,float)
    history=[]
    for step in range(steps):
        weights=np.array([1.,parameters[0],parameters[2],parameters[1],.25])
        loss,gradient,active=parking_loss_gradient(weights,demos)
        if step%20==0:
            history.append({"step":step,"loss":loss,"weights":weights.tolist()})
        lr=.05/np.sqrt(1+step/200)
        parameters-=lr*gradient[[1,3,2]]
        parameters=np.maximum(parameters,[1.,0.,0.])
    weights=np.array([1.,parameters[0],parameters[2],parameters[1],.25])
    loss,gradient,active=parking_loss_gradient(weights,demos)
    history.append({"step":steps,"loss":loss,"weights":weights.tolist()})
    return {"weights":weights.tolist(),"parameters":parameters.tolist(),"history":history,
            "loss":loss,"demos":demos,"fit_count":sum(
                np.array_equal(PHI[s][choose(s,weights)],PHI[s][idx])
                for s,idx in demos.items()),
            "chosen_indices":{s:choose(s,weights) for s in RING}}
parking={}
initial_weights=np.array([1.,1.,0.,0.,.25])
for style,teacher in TEACHER_WEIGHTS.items():
    demos=make_demonstrations(teacher,TRAIN_STARTS)
    fit=fit_parking(demos)
    fit["teacher_weights"]=teacher.tolist()
    fit["expert_holdout"]=choose(HOLDOUT_START,teacher)
    fit["learned_holdout"]=fit["chosen_indices"][HOLDOUT_START]
    fit["initial_loss"],g,fit["initial_active"]=parking_loss_gradient(initial_weights,demos)
    fit["initial_gradient"]=g.tolist()
    parking[style]=fit
results["parking_four_demos"]=parking
show({k:{"weights":v["weights"],"train_fit":v["fit_count"],
         "holdout_path":ROUTES["A"][v["learned_holdout"]]["nodes"],
         "expert_holdout_path":ROUTES["A"][v["expert_holdout"]]["nodes"]}
      for k,v in parking.items()})

# %%
lane4=parking["lane"]
lane5_demos={**lane4["demos"],"A":choose("A",TEACHER_WEIGHTS["lane"])}
lane5=fit_parking(lane5_demos,initial=lane4["parameters"])
results["parking_fifth_demo"]=lane5
constraints={}
for phase,fit in [("four",lane4),("five",lane5)]:
    w=np.array(fit["weights"])
    constraints[phase]={"reverse_plus_switch":float(w[1]+w[2]),
        "twice_reverse_plus_switch":float(2*w[1]+w[2]),
        "A_costs":(PHI["A"]@w).tolist(),
        "selected_route":ROUTES["A"][fit["chosen_indices"]["A"]]["nodes"]}
results["parking_constraints"]=constraints
show(constraints)
fig,axs=plt.subplots(1,2,figsize=(10.8,4.8),layout="constrained")
for name,fit in parking.items():
    axs[0].plot([x["step"] for x in fit["history"]],
                [x["loss"] for x in fit["history"]],label=name)
axs[0].set(xlabel="Full-batch update",ylabel="Mean structured hinge",
           title="Four demonstrations per driving style")
axs[0].legend();axs[0].grid(alpha=.2)
r=np.linspace(1,8.5,250)
axs[1].plot(r,6.25-2*r,label="B: 2 reverse + switch = 6.25",color="#d06b3c")
axs[1].plot(r,7.375-r,label="A: reverse + switch = 7.375",color="#197388")
axs[1].fill_between(r,np.maximum(0,7.375-r),7,color="#197388",alpha=.09)
for label,fit,color in [("4 demos",lane4,"#d06b3c"),("+ A demo",lane5,"#197388")]:
    w=fit["weights"]
    axs[1].scatter(w[1],w[2],s=65,color=color,zorder=3)
    axs[1].annotate(label,(w[1],w[2]),xytext=(8,7),textcoords="offset points")
axs[1].set(xlim=(1,8.5),ylim=(0,7),xlabel="Cost per reverse unit",
           ylabel="Cost per gear switch",title="The new start adds a different inequality")
axs[1].legend(fontsize=8,loc="upper right");axs[1].grid(alpha=.2)
save_plot(fig,"02-parking-learning.png")

# %%
temporal={"current_distance":2.,"approach_next":1.2,"retreat_next":2.8,
          "approach_delta":.8,"retreat_delta":-.8,
          "single_frame_balanced_best_accuracy":.5,
          "single_frame_min_cross_entropy":math.log(2)}
results["temporal"]=temporal
fig,axs=plt.subplots(2,2,figsize=(9.4,6),layout="constrained")
for row,(label,next_distance,color) in enumerate([
    ("Approach",1.2,"#197388"),("Retreat",2.8,"#d06b3c")]):
    for col,(name,distance) in enumerate([("Current frame",2.),("Next frame",next_distance)]):
        ax=axs[row,col]
        ax.set_facecolor("#e1e8ed" if row==0 else "#e1e8ed")
        ax.axhline(0,color="#aaa399",lw=2)
        ax.scatter([0],[0],s=180,marker="*",color="#d49b32",label="goal")
        ax.scatter([distance],[0],s=180,color="#197388")
        ax.annotate("",(distance,-.12),(0,-.12),
                    arrowprops={"arrowstyle":"<->","color":"#666"})
        ax.text(distance/2,-.27,f"distance = {distance:g}",ha="center")
        ax.set(xlim=(-.3,3.2),ylim=(-.5,.5),
               title=("Current frame" if col==0 else f"After {label.lower()}"))
        ax.set_xticks([]);ax.set_yticks([])
save_plot(fig,"03-two-frames.png")

# %%
class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,strength):
        ctx.strength=strength
        return x.view_as(x)
    @staticmethod
    def backward(ctx,gradient):
        return -ctx.strength*gradient,None
x=torch.tensor([1.,2.])
w=torch.tensor([1.,1.],requires_grad=True)
task=torch.tensor([.5,-1.5],requires_grad=True)
domain=torch.tensor([1.,-3.],requires_grad=True)
z=x@w
task_logit=task[0]*z+task[1]
domain_logit=domain[0]*GradientReverse.apply(z,1.)+domain[1]
lt=torch.nn.functional.binary_cross_entropy_with_logits(task_logit,torch.tensor(1.))
ld=torch.nn.functional.binary_cross_entropy_with_logits(domain_logit,torch.tensor(1.))
(lt+ld).backward()
hand={"x":x.tolist(),"z":z.item(),"task_probability":torch.sigmoid(task_logit).item(),
    "domain_probability":torch.sigmoid(domain_logit).item(),"task_loss":lt.item(),
    "domain_loss":ld.item(),"feature_grad":w.grad.tolist(),
    "task_head_grad":task.grad.tolist(),"domain_head_grad":domain.grad.tolist(),
    "feature_after_eta_point1":(w-.1*w.grad).tolist(),
    "task_head_after_eta_point1":(task-.1*task.grad).tolist(),
    "domain_head_after_eta_point1":(domain-.1*domain.grad).tolist(),
    "feature_grad_without_reversal":[-.75,-1.5],
    "analytic_feature_grad":[.25,.5],
    "maximum_hand_difference":float(torch.max(torch.abs(w.grad-torch.tensor([.25,.5]))))}
results["gradient_hand"]=hand
show(hand)
fig,ax=plt.subplots(figsize=(8.8,4.3),layout="constrained")
centres=np.arange(2)
for offset,values,label,color in [
    (-.24,[-.25,-.5],"Task contribution","#197388"),
    (0,[.5,1.],"Reversed domain contribution","#b38b2d"),
    (.24,[.25,.5],"Combined feature gradient","#cc633e")]:
    ax.bar(centres+offset,values,width=.22,label=label,color=color)
ax.axhline(0,color="#777",lw=.8)
ax.set_xticks(centres,["w1 (progress)","w2 (background)"])
ax.set(ylabel="Gradient",title="One example: the domain head learns, the features resist")
ax.legend(fontsize=9);ax.grid(axis="y",alpha=.2)
save_plot(fig,"04-gradient-reversal.png")

# %%
def train_domain(strength,steps=DOMAIN_STEPS):
    magnitude=torch.linspace(.5,1.5,32)
    progress=torch.cat([-magnitude,magnitude])
    inputs=torch.stack([torch.cat([progress,progress]),
        torch.cat([-torch.ones(64),torch.ones(64)])],dim=1)
    domain_labels=torch.cat([torch.zeros(64),torch.ones(64)])
    source_labels=(progress>0).double()
    feature=torch.nn.Parameter(torch.tensor([1.,3.]))
    task=torch.nn.Parameter(torch.tensor([1.,3.]))
    domain=torch.nn.Parameter(torch.tensor([1.,0.]))
    optimizer=torch.optim.SGD([feature,task,domain],lr=.025)
    history=[]
    def evaluate(step):
        with torch.no_grad():
            # A different grid from the training observations.
            mag=torch.linspace(.505,1.495,32)
            p=torch.cat([-mag,mag])
            src=torch.stack([p,-torch.ones(64)],dim=1)
            tgt=torch.stack([p,torch.ones(64)],dim=1)
            truth=p>0
            ps=torch.sigmoid(task[0]*(src@feature)+task[1])
            pt=torch.sigmoid(task[0]*(tgt@feature)+task[1])
            z=inputs@feature
            dl=torch.nn.functional.binary_cross_entropy_with_logits(
                domain[0]*z+domain[1],domain_labels)
            cl=torch.nn.functional.binary_cross_entropy_with_logits(
                task[0]*z[:64]+task[1],source_labels)
            return {"step":step,"task_loss":cl.item(),"domain_loss":dl.item(),
                "source_accuracy":((ps>.5)==truth).double().mean().item(),
                "target_accuracy":((pt>.5)==truth).double().mean().item(),
                "background_feature_gap":abs(2*feature[1].item()),
                "domain_accuracy":((torch.sigmoid(domain[0]*z+domain[1])>.5)
                                   ==domain_labels.bool()).double().mean().item(),
                "feature":feature.tolist(),"task_head":task.tolist(),
                "domain_head":domain.tolist()}
    history.append(evaluate(0))
    for step in range(steps):
        z=inputs@feature
        class_loss=torch.nn.functional.binary_cross_entropy_with_logits(
            task[0]*z[:64]+task[1],source_labels)
        domain_loss=torch.nn.functional.binary_cross_entropy_with_logits(
            domain[0]*GradientReverse.apply(z,strength)+domain[1],domain_labels)
        optimizer.zero_grad()
        (class_loss+domain_loss).backward()
        optimizer.step()
        if (step+1)%20==0:
            history.append(evaluate(step+1))
    final=evaluate(steps)
    return {"lambda":strength,"steps":steps,"parameter_count":6,
        "train_source":64,"train_target_unlabeled":64,
        "evaluation_source":64,"evaluation_target":64,
        "evaluation_magnitudes":{"min":.505,"max":1.495,"count":32},
        "initial_feature":[1.,3.],"initial_task_head":[1.,3.],
        "initial_domain_head":[1.,0.],"learning_rate":.025,
        "history":history,"final":final}
domain_runs={"source_only":train_domain(0.),
             "domain_adversarial":train_domain(DOMAIN_LAMBDA)}
results["domain_runs"]=domain_runs
show({name:run["final"] for name,run in domain_runs.items()})

# %%
fig,axs=plt.subplots(2,2,figsize=(10.5,7),layout="constrained")
for label,run,color in [
    ("lambda = 0",domain_runs["source_only"],"#d06b3c"),
    (f"lambda = {DOMAIN_LAMBDA:g}",domain_runs["domain_adversarial"],"#197388")]:
    hist=run["history"];xs=[h["step"] for h in hist]
    for ax,key in zip(axs.flat,["task_loss","target_accuracy",
                               "background_feature_gap","domain_loss"]):
        ax.plot(xs,[h[key] for h in hist],label=label,color=color)
for ax,title,ylabel in zip(axs.flat,
    ["Source task loss","Task accuracy on new target observations",
     "Same progress, two backgrounds","Domain classifier loss"],
    ["Binary cross entropy","Accuracy","Absolute feature difference","Binary cross entropy"]):
    ax.set(xlabel="SGD update",ylabel=ylabel,title=title)
    ax.grid(alpha=.2);ax.legend(fontsize=9)
axs[0,1].set_ylim(.45,1.05)
axs[1,1].axhline(math.log(2),color="#777",lw=.8,ls="--")
save_plot(fig,"05-domain-training.png")

# %%
def task_probability(fit,progress,background=1.):
    progress=np.asarray(progress,float)
    w=np.array(fit["final"]["feature"])
    a,b=fit["final"]["task_head"]
    logit=a*(w[0]*progress+w[1]*background)+b
    return 1/(1+np.exp(-logit))
probe_progress=np.array([-.8,.8])
probes={name:{"progress":probe_progress.tolist(),
    "source":task_probability(run,probe_progress,-1.).tolist(),
    "target":task_probability(run,probe_progress,1.).tolist()}
    for name,run in domain_runs.items()}
results["domain_probes"]=probes
results["constant_feature"]={"feature":0.,"domain_accuracy":.5,
    "task_accuracy":.5,"balanced_cross_entropy":math.log(2)}
show(probes)
fig,axs=plt.subplots(1,2,figsize=(10.6,4.5),layout="constrained")
grid=np.linspace(-1.5,1.5,200)
for ax,(name,run) in zip(axs,domain_runs.items()):
    ax.plot(grid,task_probability(run,grid,-1),label="source background",color="#197388")
    ax.plot(grid,task_probability(run,grid,1),label="target background",color="#d06b3c")
    ax.axhline(.5,color="#999",lw=.8,ls="--");ax.axvline(0,color="#999",lw=.8)
    ax.set(xlabel="Progress = distance now - distance next",
           ylabel="Predicted approach probability",
           title=f"{name.replace('_',' ')}\nbackground feature gap = {run['final']['background_feature_gap']:.3f}")
    ax.legend(fontsize=9);ax.grid(alpha=.2)
save_plot(fig,"06-domain-scores.png")

# %%
def fit_actor(reward_pair,updates=ACTOR_UPDATES):
    rng=np.random.default_rng(SEED)
    theta=0.
    history=[]
    for step in range(updates+1):
        p=1/(1+math.exp(-theta))
        r_bad,r_good=map(float,reward_pair)
        expected_reward=(1-p)*r_bad+p*r_good
        expected_gradient=p*(1-p)*(r_good-r_bad)
        history.append({"step":step,"theta":theta,"approach_probability":p,
            "expected_learned_reward":expected_reward,
            "expected_true_progress":.8*(2*p-1),
            "expected_gradient":expected_gradient})
        if step==updates:
            break
        actions=(rng.random(ACTOR_BATCH)<p).astype(float)
        rewards=np.where(actions==1,r_good,r_bad)
        gradient=float(np.mean((rewards-.5)*(actions-p)))
        theta+=ACTOR_LR*gradient
        history[-1]["sample_gradient"]=gradient
        history[-1]["approach_count"]=int(actions.sum())
    return {"reward_pair_backward_forward":list(map(float,reward_pair)),
        "reward_gap":float(reward_pair[1]-reward_pair[0]),
        "baseline":.5,"updates":updates,"batch_size":ACTOR_BATCH,
        "environment_steps":updates*ACTOR_BATCH,"seed":SEED,
        "history":history,"final":history[-1]}
actors={name:fit_actor(probes[name]["target"]) for name in domain_runs}
results["actors"]=actors
show({name:{"reward_gap":run["reward_gap"],"final":run["final"]}
      for name,run in actors.items()})
fig,axs=plt.subplots(1,2,figsize=(10.5,4.6),layout="constrained")
for name,run,color in [(k,v,c) for (k,v),c in zip(actors.items(),["#d06b3c","#197388"])]:
    hist=run["history"];xs=[h["step"] for h in hist]
    axs[0].plot(xs,[h["approach_probability"] for h in hist],color=color,
                label=name.replace("_"," "))
    axs[1].plot(xs,[h["expected_true_progress"] for h in hist],color=color,
                label=name.replace("_"," "))
axs[0].set(xlabel="Policy update",ylabel="P(approach)",ylim=(0,1.03),
           title="REINFORCE with the learned score")
axs[1].set(xlabel="Policy update",ylabel="Expected distance reduction",
           title="The environment's movement")
for ax in axs:ax.legend(fontsize=9);ax.grid(alpha=.2)
save_plot(fig,"07-actor-learning.png")

# %%
token_rows=[
    {"state":"question, <BOS>","action":"I","probability":.8},
    {"state":"question, I","action":"am","probability":.75},
    {"state":"question, I am","action":"fine","probability":.6},
    {"state":"question, I am fine","action":"<EOS>","probability":.9}]
probabilities=np.array([x["probability"] for x in token_rows])
logits=torch.log(torch.tensor([.75,.15,.10])).requires_grad_()
loss=torch.nn.functional.cross_entropy(logits.unsqueeze(0),torch.tensor([0]))
loss.backward()
sentence={"rows":token_rows,"full_sequence_probability":float(probabilities.prod()),
          "nll_sum":float(-np.log(probabilities).sum()),
          "nll_mean":float(-np.log(probabilities).mean()),
          "second_step_options":["am","are","is"],
          "second_step_loss":loss.item(),"second_step_logit_gradient":logits.grad.tolist()}
results["sentence"]=sentence
show(sentence)

# %%
results["figures"]=["assets/figures/imitation-perspectives-2018/"+name for name in [
    "01-parking-routes.png","02-parking-learning.png","03-two-frames.png",
    "04-gradient-reversal.png","05-domain-training.png","06-domain-scores.png",
    "07-actor-learning.png"]]
weights={name:{key:run["final"][key] for key in ["feature","task_head","domain_head"]}
         for name,run in domain_runs.items()}
(OUT/"domain-models.json").write_text(json.dumps(weights,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved:",(OUT/"results.json").relative_to(ROOT).as_posix())
print("Figures:",len(results["figures"]))
