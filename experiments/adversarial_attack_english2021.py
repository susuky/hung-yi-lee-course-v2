"""李弘毅 2021 英語對抗攻擊：可重算的 CPU 伴讀例子。

來源數字由 lecture_tables() 保留；其餘是本講義新增、明列參數的算例。
執行：python experiments/adversarial_attack_english2021.py
依賴：numpy、torch；重建圖片另需 matplotlib。
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DTYPE = torch.float64


def plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z)))


def project_box(proposed, original, epsilon):
    original = np.asarray(original, dtype=float)
    return np.clip(proposed, np.maximum(0.0, original-epsilon),
                   np.minimum(1.0, original+epsilon))


def binary_state(x, weight=(1.0, -1.0), bias=-0.15, label=1):
    x, w = np.asarray(x, dtype=float), np.asarray(weight, dtype=float)
    z = float(x @ w + bias)
    p = float(sigmoid(z))
    return {"x":x.tolist(), "logit":z, "probability_1":p,
            "prediction":int(z >= 0), "ce":float(np.logaddexp(0,z)-label*z),
            "gradient":((p-label)*w).tolist()}


def norms_projection(epsilon=0.05, proposed=(0.68, 0.42)):
    a, b = np.array([.1,.1,.1,.1]), np.array([.2,0,0,0])
    original = np.array([.6,.4])
    projected = project_box(proposed, original, epsilon)
    corners = original + epsilon*np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    corner = corners[np.argmin(np.linalg.norm(corners-np.asarray(proposed),axis=1))]
    return plain({"a":a,"b":b,"a_l2":np.linalg.norm(a),"b_l2":np.linalg.norm(b),
                  "a_squared_l2":a@a,"b_squared_l2":b@b,
                  "a_linf":abs(a).max(),"b_linf":abs(b).max(),
                  "original":original,"epsilon":epsilon,"proposed":proposed,
                  "projected":projected,"nearest_corner":corner,
                  "projection_distance":np.linalg.norm(projected-proposed),
                  "corner_distance":np.linalg.norm(corner-proposed),
                  "raw_epsilon":8/255,"normalized_epsilon_std_half":16/255})


def binary_steps(epsilon=.05, alpha=.02, steps=4, bias=-.15):
    original = np.array([.6,.4])
    clean = binary_state(original,bias=bias)
    fgsm = project_box(original+epsilon*np.sign(clean["gradient"]),original,epsilon)
    history = [dict(step=0, **clean)]
    current = original.copy()
    for i in range(steps):
        state = binary_state(current,bias=bias)
        proposed = current+alpha*np.sign(state["gradient"])
        current = project_box(proposed,original,epsilon)
        history.append(dict(step=i+1,proposed=proposed.tolist(),
                            **binary_state(current,bias=bias)))
    edge_x = np.array([.98,.03])
    edge_raw = edge_x+.05*np.array([1,-1])
    return {"epsilon":epsilon,"alpha":alpha,"steps":steps,"bias":bias,
            "clean":clean,"fgsm":binary_state(fgsm,bias=bias),"pgd":history,
            "pixel_boundary":{"original":edge_x.tolist(),"proposed":edge_raw.tolist(),
                              "clipped":project_box(edge_raw,edge_x,.05).tolist()}}


def three_class_objectives(epsilon=.3, target=2):
    x = np.array([.6,.4])
    weights = np.array([[2.,0.],[0.,2.],[-1.,-1.]])
    bias = np.array([0.,0.,1.5])
    true = 0
    def state(v):
        logits=weights@v+bias
        p=np.exp(logits-logits.max());p/=p.sum()
        return {"x":v.tolist(),"logits":logits.tolist(),"probabilities":p.tolist(),
                "prediction":int(p.argmax()),"ce_true":float(-np.log(p[true])),
                "ce_target":float(-np.log(p[target]))}
    clean=state(x);p=np.array(clean["probabilities"])
    grad_true=weights.T@p-weights[true]
    grad_target=weights.T@p-weights[target]
    grad_combined=-grad_true+grad_target
    specifications=[("untargeted_ce_ascent",grad_true,1),
                    ("target_ce_descent",grad_target,-1),
                    ("lecture_combined_descent",grad_combined,-1)]
    attacks={}
    for name,g,direction in specifications:
        proposed=x+direction*epsilon*np.sign(g)
        attacks[name]={"gradient":g.tolist(),"direction":direction,
                       **state(project_box(proposed,x,epsilon))}
    return plain({"classes":["cat","fish","keyboard"],"weights":weights,"bias":bias,
                  "true":true,"target":target,"epsilon":epsilon,"clean":clean,
                  "combined_loss":clean["ce_target"]-clean["ce_true"],
                  "combined_logit_difference":clean["logits"][true]-clean["logits"][target],
                  "attacks":attacks})


def linear_alignment(dim=1000, weight_magnitude=.01, epsilon=.02,
                     trials=1000, seed=7):
    rng=np.random.default_rng(seed)
    w=np.full(dim,weight_magnitude)
    random_delta=epsilon*rng.choice([-1.,1.],size=(trials,dim))
    random_scores=random_delta@w
    return plain({"dimension":dim,"weight_magnitude":weight_magnitude,
                  "epsilon":epsilon,"trials":trials,"seed":seed,
                  "aligned_change":epsilon*np.abs(w).sum(),
                  "random_mean":random_scores.mean(),
                  "random_std":random_scores.std(),
                  "theoretical_random_std":epsilon*weight_magnitude*np.sqrt(dim),
                  "random_changes":random_scores})


def lecture_tables():
    single=np.array([[0,13,18,19,11],[19,0,21,21,12],
                     [23,20,0,21,18],[22,17,17,0,5],[39,38,34,19,0]])
    ensemble=np.diag([0,1,2,6,5])
    return plain({"names":["ResNet-152","ResNet-101","ResNet-50","VGG-16","GoogLeNet"],
                  "initially_correct_images":100,
                  "single_accuracy_percent":single,
                  "single_rmsd_0_255":[22.83,23.81,22.86,22.51,22.58],
                  "ensemble_accuracy_percent":ensemble,
                  "ensemble_rmsd_0_255":[17.17,17.25,17.25,17.80,17.41],
                  "heldout_ensemble_success_percent":100-np.diag(ensemble),
                  "stationary_configurations":15,
                  "physical_target_success_counts":[15,11,10,15,12],
                  "physical_target_success_percent":100*np.array([15,11,10,15,12])/15,
                  "right_turn_untargeted_success_count":15,
                  "source":"Liu et al. ICLR2017 Tables 1A/4; Eykholt et al. CVPR2018 Tables 1–5"})


def ensemble_objective(target=2, alpha=.5, epsilon=.3):
    x=np.array([.6,.4])
    weights=np.array([[[2.,0.],[0.,2.],[-1.,-1.]],
                      [[1.5,.1],[.2,2.2],[-.8,-1.2]]])
    bias=np.array([[0.,0.,1.5],[0.,0.,1.6]])
    mixture=np.array([alpha,1-alpha])
    def probabilities(v):
        z=np.einsum("kcd,d->kc",weights,v)+bias
        p=np.exp(z-z.max(axis=1,keepdims=True))
        return p/p.sum(axis=1,keepdims=True)
    p=probabilities(x)
    target_probability=mixture@p[:,target]
    ce_grad=np.einsum("kcd,kc->kd",weights,p)-weights[:,target,:]
    responsibility=mixture*p[:,target]/target_probability
    mixture_gradient=responsibility@ce_grad
    mean_ce_gradient=mixture@ce_grad
    adversarial=project_box(x-epsilon*np.sign(mixture_gradient),x,epsilon)
    return plain({"x":x,"target":target,"alpha":mixture,"probabilities":p,
                  "mixture_probability":target_probability,
                  "ce_of_mixture":-np.log(target_probability),
                  "mean_ce":mixture@(-np.log(p[:,target])),
                  "responsibility":responsibility,
                  "per_model_ce_gradient":ce_grad,
                  "mixture_gradient":mixture_gradient,"mean_ce_gradient":mean_ce_gradient,
                  "adversarial":adversarial,"after_probabilities":probabilities(adversarial),
                  "contrast_probabilities":[.9,.1],
                  "contrast_ce_of_mean":-np.log(.5),
                  "contrast_mean_ce":(-np.log(.9)-np.log(.1))/2})


def sparse_and_universal(epsilon=.25):
    weights=np.array([.3,-.2,1.5,.1]);bias=-.5
    x=np.array([.6,.4,.55,.3])
    candidates=[]
    for coordinate in range(len(x)):
        trial=x.copy();trial[coordinate]=0. if weights[coordinate]>0 else 1.
        state=binary_state(trial,weights,bias)
        candidates.append(dict(coordinate=coordinate,
                               changed_coordinates=int(np.count_nonzero(trial-x)),
                               linf=float(abs(trial-x).max()),**state))
    chosen=min(candidates,key=lambda row:row["logit"])
    fit=np.array([[.6,.4,.55,.3],[.3,.5,.5,.4],[.8,.2,.65,.1]])
    heldout=np.array([[.5,.4,.55,.3],[.7,.3,.7,.5],[.4,.5,.52,.2]])
    shared=-epsilon*np.sign(weights)
    def evaluate(data):
        before=data@weights+bias
        after=np.clip(data+shared,0,1)@weights+bias
        return plain({"inputs":data,"before_logits":before,"after_logits":after,
                      "changed":(before>=0)!=(after>=0),
                      "fooling_rate":np.mean((before>=0)!=(after>=0))})
    return plain({"weights":weights,"bias":bias,"clean":binary_state(x,weights,bias),
                  "one_coordinate_candidates":candidates,"one_coordinate_choice":chosen,
                  "shared_delta":shared,"epsilon":epsilon,
                  "fit":evaluate(fit),"heldout":evaluate(heldout)})


def smoothing_example(epsilon=.15):
    x=np.array([.65,.55,.65,.55])
    w=np.array([3.,-1.,3.,-1.]);b=-2.
    transform=np.array([[.5,.5,0,0],[.5,.5,0,0],
                        [0,0,.5,.5],[0,0,.5,.5]])
    raw_gradient=(sigmoid(w@x+b)-1)*w
    defended_gradient=(sigmoid(w@transform@x+b)-1)*(transform.T@w)
    raw_attack=project_box(x+epsilon*np.sign(raw_gradient),x,epsilon)
    adaptive_attack=project_box(x+epsilon*np.sign(defended_gradient),x,epsilon)
    def row(v):
        raw=w@v+b; defended=w@transform@v+b
        return plain({"x":v,"after_smoothing":transform@v,
                      "raw_logit":raw,"defended_logit":defended,
                      "raw_probability_1":sigmoid(raw),
                      "defended_probability_1":sigmoid(defended),
                      "raw_prediction":int(raw>=0),"defended_prediction":int(defended>=0)})
    return plain({"epsilon":epsilon,"weights":w,"bias":b,"transform":transform,
                  "raw_gradient":raw_gradient,"adaptive_gradient":defended_gradient,
                  "effective_defended_weight":transform.T@w,
                  "clean":row(x),"attack_raw_model":row(raw_attack),
                  "attack_full_pipeline":row(adaptive_attack)})


def quantized_example(epsilon=.25, alpha=.05, steps=6, quantum=.25):
    original=torch.tensor([.6],dtype=DTYPE)
    def run(use_bpda):
        current=original.clone()
        history=[]
        for step in range(steps+1):
            current=current.detach().requires_grad_(True)
            quantized=torch.round(current/quantum)*quantum
            # Forward is the actual quantizer; backward is the identity surrogate.
            transformed=quantized.detach()+current-current.detach() if use_bpda else quantized
            logit=10*(transformed-.45)
            loss=F.binary_cross_entropy_with_logits(logit,torch.ones_like(logit))
            gradient,=torch.autograd.grad(loss,current)
            history.append({"step":step,"x":current.item(),"quantized":quantized.item(),
                            "logit":logit.item(),"ce":loss.item(),
                            "gradient":gradient.item(),"prediction":int(logit.item()>=0)})
            if step<steps:
                proposed=current.detach()+alpha*gradient.sign()
                current=proposed.clamp(min=max(0.,.6-epsilon),max=min(1.,.6+epsilon))
        return history
    return {"epsilon":epsilon,"alpha":alpha,"steps":steps,"quantum":quantum,
            "ordinary_autograd":run(False),"bpda":run(True)}


def eot_two_views(probability_identity=.5,epsilon=.15):
    original=torch.tensor([.6,.6,.6,.6],dtype=DTYPE)
    w=torch.tensor([3.,-1.,3.,-1.],dtype=DTYPE)
    transforms=torch.stack([torch.eye(4,dtype=DTYPE),
                            torch.tensor([[0,1,0,0],[1,0,0,0],
                                          [0,0,0,1],[0,0,1,0]],dtype=DTYPE)])
    probabilities=torch.tensor([probability_identity,1-probability_identity],dtype=DTYPE)
    def state(x):
        logits=torch.einsum("d,kde,e->k",w,transforms,x)-2.
        losses=F.binary_cross_entropy_with_logits(logits,torch.ones_like(logits),reduction="none")
        return logits,losses
    def attack(use_expectation):
        x=original.clone().requires_grad_(True)
        logits,losses=state(x)
        objective=probabilities@losses if use_expectation else losses[0]
        gradient,=torch.autograd.grad(objective,x)
        result=(x.detach()+epsilon*gradient.sign()).clamp(0,1)
        logits,losses=state(result)
        return plain({"gradient":gradient,"x":result,"per_view_logits":logits,
                      "per_view_ce":losses,"expected_ce":probabilities@losses,
                      "probability_correct":probabilities@(logits>=0).to(DTYPE)})
    return {"probabilities":plain(probabilities),"epsilon":epsilon,
            "transforms":plain(transforms),"clean_logits":plain(state(original)[0]),
            "one_view":attack(False),"eot":attack(True)}


class CenteredLinear(nn.Module):
    def __init__(self,dimension):
        super().__init__()
        self.linear=nn.Linear(dimension,1,dtype=DTYPE)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self,x):
        return self.linear(x-.5).squeeze(-1)


def make_signal_data(n=128,weak_features=30,seed=21):
    rng=np.random.default_rng(seed)
    label=np.arange(n)%2
    sign=2*label-1
    strong=.5+.35*sign+.04*rng.normal(size=n)
    weak=.5+.08*sign[:,None]+.01*rng.normal(size=(n,weak_features))
    inputs=np.clip(np.column_stack([strong,weak]),0,1)
    return torch.tensor(inputs,dtype=DTYPE),torch.tensor(label,dtype=DTYPE)


def pgd_binary(model,original,labels,epsilon=.12,alpha=.04,steps=5,
               random_start=False,seed=0):
    lower=(original-epsilon).clamp(0,1)
    upper=(original+epsilon).clamp(0,1)
    current=original.detach().clone()
    if random_start:
        generator=torch.Generator().manual_seed(seed)
        current=torch.minimum(torch.maximum(
            current+(torch.rand(current.shape,generator=generator,dtype=DTYPE)*2-1)*epsilon,
            lower),upper)
    with torch.no_grad():
        best=original.detach().clone()
        best_loss=F.binary_cross_entropy_with_logits(model(best),labels,reduction="none")
    for step in range(steps+1):
        current=current.detach().requires_grad_(True)
        losses=F.binary_cross_entropy_with_logits(model(current),labels,reduction="none")
        better=losses.detach()>best_loss
        best[better]=current.detach()[better]
        best_loss=torch.maximum(best_loss,losses.detach())
        if step<steps:
            gradient,=torch.autograd.grad(losses.sum(),current)
            current=torch.minimum(torch.maximum(
                current.detach()+alpha*gradient.sign(),lower),upper)
    return best.detach()


def adversarial_training(epochs=40,epsilon=.12,alpha=.04,attack_steps=5,
                         lr=.5,weak_features=30,batch_size=32,seed=21):
    torch.set_num_threads(1)
    train_x,train_y=make_signal_data(128,weak_features,seed)
    test_x,test_y=make_signal_data(256,weak_features,seed+1)
    results={}
    for name,use_adversarial in [("standard",False),("adversarial",True)]:
        model=CenteredLinear(1+weak_features)
        optimizer=torch.optim.SGD(model.parameters(),lr=lr)
        generator=torch.Generator().manual_seed(seed+2)
        history=[]
        for epoch in range(1,epochs+1):
            model.train()
            order=torch.randperm(len(train_x),generator=generator)
            total_loss=0.
            for batch in order.split(batch_size):
                inputs,labels=train_x[batch],train_y[batch]
                # The inner search keeps model parameters at their current values.
                if use_adversarial:
                    attacked=pgd_binary(model,inputs,labels,epsilon,alpha,attack_steps)
                optimizer.zero_grad()
                clean_loss=F.binary_cross_entropy_with_logits(model(inputs),labels)
                if use_adversarial:
                    attacked_loss=F.binary_cross_entropy_with_logits(model(attacked.detach()),labels)
                    loss=.5*(clean_loss+attacked_loss)
                else:
                    loss=clean_loss
                loss.backward()
                optimizer.step()
                total_loss+=loss.item()*len(batch)
            weights=model.linear.weight.detach().flatten()
            history.append({"epoch":epoch,"training_objective":total_loss/len(train_x),
                            "strong_weight":weights[0].item(),
                            "weak_weight_sum":weights[1:].sum().item(),
                            "weak_weight_mean":weights[1:].mean().item()})
        model.eval()
        candidates=[test_x,pgd_binary(model,test_x,test_y,epsilon,alpha,20)]
        for restart in range(2):
            candidates.append(pgd_binary(model,test_x,test_y,epsilon,alpha,20,
                                         random_start=True,seed=seed+10+restart))
        with torch.no_grad():
            losses=torch.stack([F.binary_cross_entropy_with_logits(
                model(v),test_y,reduction="none") for v in candidates])
            choice=losses.argmax(dim=0)
            all_candidates=torch.stack(candidates)
            worst=all_candidates[choice,torch.arange(len(test_x))]
            weights=model.linear.weight.detach().flatten()
            signed_label=2*test_y-1
            exact=(test_x-epsilon*signed_label[:,None]*weights.sign()).clamp(0,1)
            clean_logits=model(test_x);adversarial_logits=model(worst);exact_logits=model(exact)
            clean_correct=(clean_logits>=0)==test_y.bool()
            adv_correct=(adversarial_logits>=0)==test_y.bool()
            fooled=clean_correct & ~adv_correct
            results[name]=plain({
                "history":history,"weights":weights,"bias":model.linear.bias.item(),
                "clean_accuracy":clean_correct.to(DTYPE).mean(),
                "robust_accuracy":(clean_correct & adv_correct).to(DTYPE).mean(),
                "clean_correct":clean_correct.sum(),"fooled_clean_correct":fooled.sum(),
                "attack_success_rate":fooled.sum()/clean_correct.sum(),
                "exact_linear_robust_accuracy":((exact_logits>=0)==test_y.bool()).to(DTYPE).mean(),
                "pgd_vs_exact_max_loss_difference":(
                    F.binary_cross_entropy_with_logits(adversarial_logits,test_y,reduction="none")-
                    F.binary_cross_entropy_with_logits(exact_logits,test_y,reduction="none")).abs().max(),
                "actual_max_linf":(worst-test_x).abs().max(),
                "first_test_clean_input":test_x[0],"first_test_attacked_input":worst[0],
                "first_test_label":test_y[0],"first_test_clean_logit":clean_logits[0],
                "first_test_attacked_logit":adversarial_logits[0]})
    return {"epochs":epochs,"epsilon":epsilon,"alpha":alpha,"attack_steps":attack_steps,
            "lr":lr,"weak_features":weak_features,"batch_size":batch_size,"seed":seed,
            "train_count":128,"test_count":256,"evaluation_steps":20,
            "random_restarts":2,"models":results}


def evaluation_counts(total=100,clean_correct=90,attack_a=40,attack_b=45,overlap=25):
    union=attack_a+attack_b-overlap
    return {"total":total,"clean_correct":clean_correct,"a":attack_a,"b":attack_b,
            "overlap":overlap,"union":union,"clean_accuracy":clean_correct/total,
            "conditional_attack_success":union/clean_correct,
            "robust_accuracy":(clean_correct-union)/total}


def calculations():
    return {"norms":norms_projection(),"binary":binary_steps(),
            "objectives":three_class_objectives(),"alignment":linear_alignment(),
            "lecture_tables":lecture_tables(),"ensemble":ensemble_objective(),
            "sparse_universal":sparse_and_universal(),"smoothing":smoothing_example(),
            "bpda":quantized_example(),"eot":eot_two_views(),
            "training":adversarial_training(),"metrics":evaluation_counts()}


def configure_figures():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":12,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "figure.dpi":130,"savefig.dpi":160})
    return plt


def plot_norms(r):
    plt=configure_figures()
    from matplotlib.patches import Rectangle
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.8),layout="constrained")
    positions=np.arange(4)
    ax[0].bar(positions-.18,r["a"],.36,label="A：分散在四個座標",color="#2563eb")
    ax[0].bar(positions+.18,r["b"],.36,label="B：集中在一個座標",color="#ea580c")
    ax[0].set(xticks=positions,xticklabels=["0","1","2","3"],xlabel="座標 index",
              ylabel="改動量",ylim=(0,.26),
              title=f'L2 都是 {r["a_l2"]:.2f}；L∞ 是 {r["a_linf"]:.2f} / {r["b_linf"]:.2f}')
    ax[0].legend(fontsize=10)
    origin=np.array(r["original"]);eps=r["epsilon"]
    ax[1].add_patch(Rectangle(origin-eps,2*eps,2*eps,fc="#dbeafe",ec="#2563eb",lw=2))
    for key,label,color,marker in [("original","原始 x₀","#334155","o"),
                                   ("proposed","更新提案","#dc2626","x"),
                                   ("projected","逐座標 clip","#2563eb","o"),
                                   ("nearest_corner","最近的角","#ea580c","s")]:
        p=np.array(r[key]);ax[1].scatter(*p,s=75,c=color,marker=marker,zorder=3,label=label)
        offset={"projected":(-6,10),"original":(5,-18)}.get(key,(5,6))
        align="right" if key=="projected" else "left"
        ax[1].annotate(f"({p[0]:.2f}, {p[1]:.2f})",p,xytext=offset,textcoords="offset points",fontsize=10,ha=align)
    p=np.array(r["proposed"])
    for key,color in [("projected","#2563eb"),("nearest_corner","#ea580c")]:
        q=np.array(r[key]);ax[1].plot([p[0],q[0]],[p[1],q[1]],"--",c=color)
    extent=np.vstack([origin-eps,origin+eps,p])
    ax[1].set(xlim=(extent[:,0].min()-.025,extent[:,0].max()+.055),
              ylim=(extent[:,1].min()-.03,extent[:,1].max()+.035),
              xlabel="x₁",ylabel="x₂",title="投影可以落在邊上")
    ax[1].legend(fontsize=9,loc="lower right")
    return fig


def plot_objectives(r):
    plt=configure_figures()
    fig,ax=plt.subplots(1,2,figsize=(12,5.1),layout="constrained")
    items=[("原圖",r["clean"]),("非目標",r["attacks"]["untargeted_ce_ascent"]),
           ("目標 CE",r["attacks"]["target_ce_descent"]),
           ("課堂組合",r["attacks"]["lecture_combined_descent"])]
    position=np.arange(4)
    for j,(name,color) in enumerate(zip(r["classes"],["#2563eb","#0d9488","#ea580c"])):
        ax[0].bar(position+(j-1)*.24,[item[1]["probabilities"][j] for item in items],
                  .24,label=name,color=color)
    ax[0].set(xticks=position,xticklabels=[v[0] for v in items],ylim=(0,.75),
              ylabel="softmax 機率",title=f'指定目標：{r["classes"][r["target"]]}')
    ax[0].legend(fontsize=10)
    xx,yy=np.meshgrid(np.linspace(0,1,201),np.linspace(0,1,201))
    grid=np.stack([xx,yy],axis=-1)
    pred=(grid@np.array(r["weights"]).T+np.array(r["bias"])).argmax(-1)
    from matplotlib.colors import ListedColormap
    ax[1].contourf(xx,yy,pred,levels=[-.5,.5,1.5,2.5],
                   cmap=ListedColormap(["#dbeafe","#ccfbf1","#ffedd5"]),alpha=.9)
    start=np.array(r["clean"]["x"])
    ax[1].scatter(*start,c="#111827",s=65,zorder=4)
    ax[1].annotate("原圖",start,xytext=(5,8),textcoords="offset points")
    for key,label,color in [("untargeted_ce_ascent","非目標：魚","#0d9488"),
                            ("target_ce_descent","目標 CE","#ea580c")]:
        end=np.array(r["attacks"][key]["x"])
        ax[1].annotate("",xy=end,xytext=start,arrowprops={"arrowstyle":"->","color":color,"lw":2})
        ax[1].scatter(*end,c=color,s=65,zorder=4)
        prediction=r["classes"][r["attacks"][key]["prediction"]]
        label=("非目標" if key.startswith("untargeted") else "指定目標")+f" → {prediction}"
        offset=(5,8) if key.startswith("untargeted") else (-10,-24)
        ax[1].annotate(label,end,xytext=offset,textcoords="offset points",fontsize=10)
    ax[1].set(xlabel="x₁",ylabel="x₂",xlim=(0,1),ylim=(0,1),
              title=f'相同 L∞ 預算 ε={r["epsilon"]}')
    return fig


def plot_alignment(r):
    plt=configure_figures()
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.7),layout="constrained")
    samples=np.array(r["random_changes"])
    ax[0].hist(samples,bins=31,color="#64748b",edgecolor="white")
    ax[0].axvline(0,c="#111827",lw=1)
    ax[0].set(xlabel="隨機 ±ε 的輸出改變",ylabel="次數",title=f'{len(samples)} 次隨機方向')
    numbers=[float(np.abs(samples).mean()),r["aligned_change"]]
    bars=ax[1].bar(["隨機：平均絕對值","沿權重同方向"],numbers,color=["#64748b","#ea580c"])
    ax[1].bar_label(bars,labels=[f"{v:.6f}" for v in numbers],padding=5)
    ax[1].set(ylabel="輸出改變的大小",ylim=(0,max(numbers)*1.2),
              title=f'{r["dimension"]} 維的小改動可以累積')
    return fig


def plot_sparse_shared(r):
    plt=configure_figures()
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    values=[r["clean"]["logit"]]+[v["logit"] for v in r["one_coordinate_candidates"]]
    bars=ax[0].bar(["原始","改 index 0","改 index 1","改 index 2","改 index 3"],
                   values,color=["#64748b"]+["#ea580c" if v<0 else "#2563eb" for v in values[1:]])
    ax[0].bar_label(bars,fmt="%.3f",padding=4)
    ax[0].axhline(0,c="#111827",lw=1);ax[0].tick_params(axis="x",labelsize=10)
    ax[0].set(ylabel="二分類 logit",ylim=(min(values)-.16,max(values)+.12),title="只改一個座標：逐個列出候選")
    before=r["fit"]["before_logits"]+r["heldout"]["before_logits"]
    after=r["fit"]["after_logits"]+r["heldout"]["after_logits"]
    x=np.arange(6)
    ax[1].bar(x-.18,before,.36,color="#2563eb",label="改動前")
    ax[1].bar(x+.18,after,.36,color="#ea580c",label="加相同 δ 後")
    ax[1].axhline(0,c="#111827",lw=1);ax[1].axvline(2.5,c="#94a3b8",ls="--")
    ax[1].set(xticks=x,xticklabels=["建1","建2","建3","新1","新2","新3"],ylabel="二分類 logit",
              title=f'共用 δ；建構組 / 留出組各 {100*r["fit"]["fooling_rate"]:.1f}% / {100*r["heldout"]["fooling_rate"]:.1f}%')
    ax[1].legend()
    return fig


def plot_smoothing(r):
    plt=configure_figures()
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.8),layout="constrained")
    keys=["clean","attack_raw_model","attack_full_pipeline"]
    labels=["原始","攻擊原模型","攻擊完整流程"];colors=["#64748b","#2563eb","#ea580c"]
    for key,label,color in zip(keys,labels,colors):
        ax[0].plot(np.arange(4),r[key]["x"],"o-",label=label,c=color)
    ax[0].set(xticks=np.arange(4),xlabel="輸入座標 index",ylabel="輸入值",title="兩種梯度產生不同改動")
    ax[0].legend(fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3)
    p=np.arange(3)
    for shift,field,label,color in [(-.18,"raw_logit","原分類器","#2563eb"),
                                   (.18,"defended_logit","成對平均 → 分類器","#ea580c")]:
        values=[r[k][field] for k in keys]
        bars=ax[1].bar(p+shift,values,.36,label=label,color=color)
        ax[1].bar_label(bars,fmt="%.2f",padding=4)
    ax[1].axhline(0,c="#111827",lw=1)
    vals=[r[k][field] for k in keys for field in ["raw_logit","defended_logit"]]
    ax[1].set(xticks=p,xticklabels=labels,ylim=(min(vals)-.18,max(vals)+.15),ylabel="二分類 logit",title="真標籤 1：logit < 0 時答錯")
    ax[1].legend(fontsize=10)
    return fig


def plot_bpda(r):
    plt=configure_figures()
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.8),layout="constrained")
    grid=np.linspace(0,1,1001);q=r["quantum"]
    ax[0].plot(grid,np.round(grid/q)*q,c="#2563eb",lw=2,label="真正的前向量化")
    hist=r["bpda"];x=np.array([h["x"] for h in hist]);transformed=np.array([h["quantized"] for h in hist])
    ax[0].scatter(x,transformed,c=np.arange(len(hist)),cmap="Oranges",s=60,zorder=3)
    ax[0].set(xlabel="量化前 x",ylabel="量化後 q(x)",title=f'每 {q:g} 一階；前向保持階梯')
    ax[0].legend(fontsize=10)
    ax[1].plot([v["step"] for v in r["ordinary_autograd"]],[v["x"] for v in r["ordinary_autograd"]],
               "s--",c="#64748b",label="真正導數：x")
    ax[1].plot([v["step"] for v in hist],x,"o-",c="#ea580c",label="BPDA：x")
    ax[1].plot([v["step"] for v in hist],transformed,"^-",c="#2563eb",label="BPDA：前向 q(x)")
    ax[1].axhline(.45,c="#111827",ls=":",label="分類器閾值 q(x)=0.45")
    ax[1].set(xlabel="攻擊更新次數",ylabel="數值",xticks=np.arange(r["steps"]+1),
              title="反向採 identity，逐步走到下一階")
    ax[1].legend(fontsize=10)
    return fig


def plot_eot(r):
    plt=configure_figures()
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.8),layout="constrained")
    p=np.arange(4)
    ax[0].plot(p,r["one_view"]["gradient"],"o-",c="#2563eb",label="只看 identity")
    ax[0].plot(p,r["eot"]["gradient"],"s-",c="#ea580c",label="兩種轉換的期望")
    ax[0].axhline(0,c="#111827",lw=1)
    ax[0].set(xticks=p,xlabel="輸入座標 index",ylabel="對 x 的梯度",
              title=f'轉換機率：{r["probabilities"][0]:.2f} / {r["probabilities"][1]:.2f}')
    ax[0].legend()
    x=np.arange(3)
    states=[r["clean_logits"],r["one_view"]["per_view_logits"],r["eot"]["per_view_logits"]]
    for j,(label,color) in enumerate([("identity","#2563eb"),("相鄰交換","#ea580c")]):
        bars=ax[1].bar(x+(j-.5)*.36,[v[j] for v in states],.36,label=label,color=color)
        ax[1].bar_label(bars,fmt="%.2f",padding=4)
    ax[1].axhline(0,c="#111827",lw=1)
    vals=np.array(states).ravel()
    ax[1].set(xticks=x,xticklabels=["原始","單一轉換攻擊","EOT 攻擊"],ylim=(vals.min()-.25,vals.max()+.25),ylabel="二分類 logit",
              title="同一輸入經兩種轉換後的結果")
    ax[1].legend(fontsize=10)
    return fig


def plot_training(r):
    plt=configure_figures()
    fig,ax=plt.subplots(2,2,figsize=(11.5,8.8),layout="constrained")
    model_names=["standard","adversarial"];labels=["一般訓練","對抗訓練"];colors=["#2563eb","#ea580c"]
    for key,label,color in zip(model_names,labels,colors):
        hist=r["models"][key]["history"]
        ax[0,0].plot([v["epoch"] for v in hist],[v["training_objective"] for v in hist],label=label,c=color)
        ax[0,1].plot([v["epoch"] for v in hist],[v["strong_weight"] for v in hist],label=label,c=color)
        ax[1,0].plot([v["epoch"] for v in hist],[v["weak_weight_mean"] for v in hist],label=label,c=color)
    ax[0,0].set(xlabel="epoch",ylabel="各自的訓練目標",title="一般：乾淨 CE；對抗：乾淨 / 攻擊 CE 各半")
    ax[0,1].set(xlabel="epoch",ylabel="權重",title="一個強訊號的權重")
    ax[1,0].set(xlabel="epoch",ylabel="每個弱訊號的平均權重",title=f'{r["weak_features"]} 個弱訊號')
    for a in [ax[0,0],ax[0,1],ax[1,0]]:a.legend(fontsize=10)
    x=np.arange(2)
    for shift,metric,label,color in [(-.18,"clean_accuracy","乾淨正確率","#0d9488"),
                                   (.18,"robust_accuracy","攻擊後正確率","#dc2626")]:
        vals=[100*r["models"][key][metric] for key in model_names]
        bars=ax[1,1].bar(x+shift,vals,.36,label=label,color=color)
        ax[1,1].bar_label(bars,labels=[f"{v:.2f}%" for v in vals],padding=4)
    ax[1,1].set(xticks=x,xticklabels=labels,ylim=(0,118),ylabel="正確率 (%)",
                title=f'{r["test_count"]} 筆留出資料；L∞ ε={r["epsilon"]}')
    ax[1,1].legend(fontsize=10,loc="lower right")
    return fig


FIGURE_SPECS=[
    ("projection-and-budgets","norms",plot_norms),
    ("targeted-objectives","objectives",plot_objectives),
    ("direction-accumulation","alignment",plot_alignment),
    ("sparse-and-shared","sparse_universal",plot_sparse_shared),
    ("smoothing-adaptive","smoothing",plot_smoothing),
    ("bpda-rounding","bpda",plot_bpda),
    ("eot-two-views","eot",plot_eot),
    ("training-robustness","training",plot_training)]


def make_figures(results,output_dir=Path("assets/figures/adversarial-attack-english2021")):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    paths=[]
    plt=configure_figures()
    for name,key,plotter in FIGURE_SPECS:
        fig=plotter(results[key]);path=output_dir/(name+".png")
        fig.savefig(path);plt.close(fig);paths.append(path.as_posix())
    return paths


def make_notebook(path=Path("notebooks/adversarial-attack-english2021.ipynb")):
    def source(*objects):
        return "\n\n".join(inspect.getsource(obj).rstrip() for obj in objects)+"\n"
    cells=[]
    def md(text):
        cells.append({"cell_type":"markdown","metadata":{},"source":text.splitlines(True)})
    def code(text):
        cells.append({"cell_type":"code","metadata":{},"source":text.splitlines(True),
                      "execution_count":None,"outputs":[]})
    md("# 對抗攻擊：改輸入、穿過前處理，再把模型重新訓練\n\n"
       "這份 Notebook 接李弘毅 2021 英語 Lecture 23、24。課堂原表由第 5 節保留；其他數字來自這裡列出的 CPU 小模型。"
       "每個主題直接附上函式，改呼叫處的參數後重跑，輸出和圖都跟著更新。\n\n"
       "依序執行需要 NumPy、PyTorch、Matplotlib。所有張量使用 float64；原圖像素以 [0,1] 表示。")
    code("import json\nimport numpy as np\nimport torch\nfrom torch import nn\n"
         "from torch.nn import functional as F\nimport matplotlib.pyplot as plt\n"
         "DTYPE = torch.float64\n\n"+source(plain,sigmoid,project_box,binary_state,configure_figures)+
         "def show(value):\n    print(json.dumps(plain(value),ensure_ascii=False,indent=2))\n\n"
         "configure_figures()\nprint('PyTorch:',torch.__version__,'device: CPU')\n")
    md("## 1. 改多少，以及更新超出範圍時放回哪裡\n\n"
       "A=(.1,.1,.1,.1)、B=(.2,0,0,0) 的 L2 都是 .2，L∞ 分別 .1、.2。"
       "將提案 (.68,.42) 投影到 (.6,.4) 周圍的 ε=.05 方框，最近點是 (.65,.42)。"
       "右圖會同時畫出最近的角，方便直接比較距離。")
    code(source(norms_projection,plot_norms)+"norms = norms_projection(epsilon=.05, proposed=(.68,.42))\nshow(norms)\nplot_norms(norms)\nplt.show()\n")
    md("## 2. FGSM 一步與逐步投影\n\n"
       "分類器 z=x₁−x₂−.15，真標籤為 1。對輸入增加 CE，對模型參數的訓練則降低 CE。"
       "將 epsilon 或 alpha 改小，查看在哪一步越過 z=0；每次 clip 都以原始輸入為中心。")
    code(source(binary_steps)+"binary = binary_steps(epsilon=.05,alpha=.02,steps=4,bias=-.15)\nshow(binary)\n")
    md("## 3. 讓它答錯，和指定它答鍵盤\n\n"
       "三類線性 logits 經 softmax 後，原圖預測為 cat。非目標攻擊上升 CE(true)；"
       "指定目標攻擊下降 CE(target)。課堂組合 −CE(true)+CE(target) 可化成 z_true−z_target。"
       "把 target=2 改成 1，觀察新的梯度、機率和箭頭。")
    code(source(three_class_objectives,plot_objectives)+"objectives = three_class_objectives(epsilon=.3,target=2)\nshow(objectives)\nplot_objectives(objectives)\nplt.show()\n")
    md("## 4. 一千個小改動怎麼累積\n\n"
       "每一維的權重為 .01，擾動幅度 .02。全部沿權重同方向，輸出增加 .2；"
       "隨機正負方向的標準差是 .02×.01×√1000。改 dim 後，圖會同時更新。")
    code(source(linear_alignment,plot_alignment)+"alignment = linear_alignment(dim=1000,weight_magnitude=.01,epsilon=.02,trials=1000,seed=7)\nshow({k:v for k,v in alignment.items() if k!='random_changes'})\nplot_alignment(alignment)\nplt.show()\n")
    md("## 5. 把課堂兩張 transfer 表和實體攻擊分母讀完整\n\n"
       "Liu 等人的表採 100 張五個模型原先都答對的影像，格子記錄攻擊後 top-1 正確率。"
       "單一代理的對角線是白箱；ensemble 表的對角線是被留出的模型。"
       "RMSD 採 0–255 像素尺度。Eykholt 等人的五組實體結果各用 15 個距離／角度設定。")
    code(source(lecture_tables)+"lecture = lecture_tables()\nshow(lecture)\n")
    md("## 6. 先平均機率，才取負對數\n\n"
       "原 ensemble targeted 目標採 −log Σαᵢpᵢ(target)，其梯度權重為 "
       "ρᵢ=αᵢpᵢ/Σαⱼpⱼ。下方同時計算平均 CE。把 alpha 改成 .8，就能看到兩個代理的影響如何變化。")
    code(source(ensemble_objective)+"ensemble = ensemble_objective(target=2,alpha=.5,epsilon=.3)\nshow(ensemble)\n")
    md("## 7. 只改一個座標，以及所有輸入共用一個 δ\n\n"
       "這裡用四維向量看稀疏限制：逐一改動每個座標，選出最能降低 logit 的候選。"
       "另一個算例固定 δ=−ε sign(w)，用相同 δ 處理三筆建構資料和三筆留出資料。"
       "留出組完全沿用同一個 δ，翻轉率由當次結果計算。")
    code(source(sparse_and_universal,plot_sparse_shared)+"sparse = sparse_and_universal(epsilon=.25)\nshow(sparse)\nplot_sparse_shared(sparse)\nplt.show()\n")
    md("## 8. 把成對平均放進計算圖\n\n"
       "T 將相鄰兩個數字平均。攻擊原分類器時，正負擾動在 T 裡抵消；"
       "攻擊 f(T(x)) 時，梯度改成 Tᵀ∇f，使四個座標一起向下。"
       "左圖畫輸入，右圖比較經過完整流程後的 logit。")
    code(source(smoothing_example,plot_smoothing)+"smoothing = smoothing_example(epsilon=.15)\nshow(smoothing)\nplot_smoothing(smoothing)\nplt.show()\n")
    md("## 9. BPDA：前向真的量化，反向用 identity\n\n"
       "q(x)=.25 round(x/.25)，分類器 z=10(q(x)−.45)。"
       "真正 round 導數為 0，輸入會停在 .6；BPDA 的反向近似讓 x 每次走 .05，"
       "第五步跨到下一個量化階。程式保留 q(x) 的真實前向值。")
    code(source(quantized_example,plot_bpda)+"bpda = quantized_example(epsilon=.25,alpha=.05,steps=6,quantum=.25)\nshow(bpda)\nplot_bpda(bpda)\nplt.show()\n")
    md("## 10. EOT：兩種隨機轉換一起算\n\n"
       "identity 和相鄰交換各抽中一半。單看 identity 的梯度會讓另一種轉換更容易答對；"
       "期望 CE 的梯度會綜合兩種情況。這裡直接枚舉兩個轉換，期望可以精確計算。")
    code(source(eot_two_views,plot_eot)+"eot = eot_two_views(probability_identity=.5,epsilon=.15)\nshow(eot)\nplot_eot(eot)\nplt.show()\n")
    md("## 11. 完整對抗訓練：內層改 x，外層改 θ\n\n"
       "訓練 128 筆，留出 256 筆。每筆有一個強訊號和 30 個弱訊號；標籤相同，"
       "兩個模型從同樣的零權重出發。一般訓練只用乾淨 CE，對抗訓練將乾淨與攻擊 CE 各取一半。"
       "每個 batch 都依當下模型重新做 5 步 PGD。\n\n"
       "最後用 20 步 PGD、乾淨起點與兩次隨機重啟，逐筆留下 CE 最大的候選。"
       "線性模型另有閉式最壞改動可直接計算，結果一起列出。"
       "把 epsilon=.12 改成 .08，重跑這格即可重新訓練、評估和畫圖。")
    code(source(CenteredLinear,make_signal_data,pgd_binary,adversarial_training,plot_training)+
         "training = adversarial_training(epochs=40,epsilon=.12,alpha=.04,attack_steps=5,\n"
         "                                lr=.5,weak_features=30,batch_size=32,seed=21)\n"
         "show({k:v for k,v in training.items() if k!='models'})\n"
         "for name,row in training['models'].items():\n"
         "    print(name)\n"
         "    show({k:v for k,v in row.items() if k not in ['history','weights','first_test_clean_input','first_test_attacked_input']})\n"
         "    show({'first_weight':row['weights'][0],'weak_mean':float(np.mean(row['weights'][1:])),'final_training_objective':row['history'][-1]['training_objective']})\n"
         "plot_training(training)\nplt.show()\n")
    md("## 12. 成功率的分母與多種攻擊的聯集\n\n"
       "100 筆中乾淨答對 90 筆；A 攻破 40 筆、B 攻破 45 筆，其中 25 筆重複。"
       "合計攻破 60 筆，條件攻擊成功率 60/90，整體 robust accuracy 為 30/100。")
    code(source(evaluation_counts)+"metrics = evaluation_counts(total=100,clean_correct=90,attack_a=40,attack_b=45,overlap=25)\nshow(metrics)\n")
    md("## 13. 改一個參數，連圖一起重算\n\n"
       "現在只把 identity 的機率從 .5 改成 .8。EOT 的目標是期望 CE，"
       "兩個轉換的權重因此改變。比較梯度的符號、兩個 logit、以及隨機抽轉換時答對的機率。")
    code("changed_eot = eot_two_views(probability_identity=.8,epsilon=.15)\nshow(changed_eot)\nplot_eot(changed_eot)\nplt.show()\n")
    md("## 對回原片與來源\n\n"
       "- Lecture 23：https://www.youtube.com/watch?v=xw6K4naFWFg\n"
       "- Lecture 24：https://www.youtube.com/watch?v=kRmBiV2X810\n"
       "- 官方投影片：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/attack_v3.pdf\n"
       "- FGSM、輸入線性方向：Goodfellow et al., https://arxiv.org/abs/1412.6572\n"
       "- PGD 與 min-max：Madry et al., https://arxiv.org/abs/1706.06083\n"
       "- Ensemble 原表與目標：Liu et al., https://arxiv.org/abs/1611.02770\n"
       "- 實體攻擊原表：Eykholt et al., https://arxiv.org/abs/1707.08945\n"
       "- BPDA / EOT：Athalye et al., https://arxiv.org/abs/1802.00420\n\n"
       "完整講義另外接回語音、NLP、對抗眼鏡、reprogramming、Poison Frogs 與各種防禦的原圖。")
    notebook={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
               "language_info":{"name":"python","version":"3"},"source_lecture":["xw6K4naFWFg","kRmBiV2X810"]},
              "nbformat":4,"nbformat_minor":5}
    # Run the exact code stored in each cell and retain stdout plus current plots.
    import base64
    import contextlib
    import io
    import matplotlib.pyplot as plt
    namespace={"__name__":"__main__"}
    count=0
    previous_show=plt.show
    try:
        for cell in cells:
            if cell["cell_type"]!="code":
                continue
            count+=1;outputs=[];stream=io.StringIO()
            def capture_show(*args,**kwargs):
                for number in list(plt.get_fignums()):
                    fig=plt.figure(number);buffer=io.BytesIO()
                    fig.savefig(buffer,format="png")
                    outputs.append({"output_type":"display_data","data":{
                        "image/png":base64.b64encode(buffer.getvalue()).decode("ascii"),
                        "text/plain":["<Figure generated from this cell's current parameters>"]},"metadata":{}})
                    plt.close(fig)
            plt.show=capture_show
            with contextlib.redirect_stdout(stream):
                exec(compile("".join(cell["source"]),f"<notebook cell {count}>","exec"),namespace)
            text=stream.getvalue()
            if text:
                outputs.insert(0,{"output_type":"stream","name":"stdout","text":text.splitlines(True)})
            cell["execution_count"]=count;cell["outputs"]=outputs
    finally:
        plt.show=previous_show
        plt.close("all")
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding="utf-8")
    return {"path":path.as_posix(),"cells":len(cells),"code_cells":count,
            "inline_figures":sum(sum(o["output_type"]=="display_data" for o in c.get("outputs",[])) for c in cells)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("experiments/output/adversarial-attack-english2021"))
    parser.add_argument("--figures",action="store_true",help="重建講義採用的八張圖片")
    parser.add_argument("--notebook",action="store_true",help="重建並實際逐格執行伴讀 Notebook")
    args=parser.parse_args()
    results=calculations()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    path=args.output_dir/"results.json"
    path.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    report={"results":path.as_posix(),"training":{
        name:{key:row[key] for key in ["clean_accuracy","robust_accuracy","fooled_clean_correct"]}
        for name,row in results["training"]["models"].items()}}
    if args.figures:report["figures"]=make_figures(results)
    if args.notebook:report["notebook"]=make_notebook()
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
