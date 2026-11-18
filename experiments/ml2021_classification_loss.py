"""O2VkP8dJ5FE: softmax, the loss plane, and exact optimizer updates."""
from pathlib import Path
import argparse
import json
import math
import torch
import numpy as np
from torch.nn import functional as F

DEFAULT=dict(logits=[3.0,1.0,-3.0],target=0,initial=[-10.0,10.0,-1000.0],
             steps=200,learning_rate=0.1,adam_eps=[1e-8,1e-4],shift=1000.0,
             floor_class_counts=[2,3,41],grid_min=-10.0,grid_max=10.0,grid_points=101)

def write_json(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")

def point(z,target):
    p=z.softmax(-1);y=F.one_hot(torch.tensor(target),len(z)).to(z)
    ce=F.cross_entropy(z[None],torch.tensor([target]))
    sse=(p-y).square().sum()
    return p,ce,sse

def trajectory(initial,target,steps,lr,kind,eps=None):
    z=torch.nn.Parameter(torch.tensor(initial,dtype=torch.float64))
    opt=torch.optim.SGD([z],lr=lr) if kind.startswith("sgd") else torch.optim.Adam([z],lr=lr,eps=eps)
    use_ce=kind=="sgd_ce"
    if use_ce:
        name="cross_entropy_sgd"
    elif kind=="sgd":
        name="squared_probability_sgd"
    else:
        name="squared_probability_adam_eps_"+str(eps)
    rows=[]
    for step in range(steps+1):
        opt.zero_grad(set_to_none=True)
        p,ce,sse=point(z,target)
        loss=ce if use_ce else sse
        loss.backward()
        rows.append(dict(step=step,logits=z.detach().tolist(),probability=p.detach().tolist(),
                         correct_probability=float(p[target].detach()),
                         cross_entropy=float(ce.detach()),squared_error_sum=float(sse.detach()),
                         objective_gradient=z.grad.detach().tolist(),
                         logit_gap=float((z[target]-z[1-target]).detach())))
        if step<steps:opt.step()
    return dict(name=name,optimizer="SGD" if kind.startswith("sgd") else "Adam",
                objective="cross entropy" if use_ce else "sum of squared probability errors",
                eps=eps,learning_rate=lr,history=rows)

def calculate(config=None):
    cfg={**DEFAULT,**(config or {})}
    z=torch.tensor(cfg["logits"],dtype=torch.float64,requires_grad=True)
    p,ce,sse=point(z,cfg["target"])
    gce=torch.autograd.grad(ce,z,retain_graph=True)[0]
    gsse=torch.autograd.grad(sse,z,retain_graph=True)[0]
    double_ce=F.cross_entropy(p[None],torch.tensor([cfg["target"]]))
    gdouble=torch.autograd.grad(double_ce,z)[0]
    shifted=(z.detach()+cfg["shift"]).softmax(-1)
    exp=torch.exp(z.detach()+cfg["shift"])
    naive=exp/exp.sum()
    initial=torch.tensor(cfg["initial"],dtype=torch.float64,requires_grad=True)
    ip,ic,isq=point(initial,cfg["target"])
    igc=torch.autograd.grad(ic,initial,retain_graph=True)[0]
    igs=torch.autograd.grad(isq,initial)[0]
    histories=[
        trajectory(cfg["initial"],cfg["target"],cfg["steps"],cfg["learning_rate"],"sgd_ce"),
        trajectory(cfg["initial"],cfg["target"],cfg["steps"],cfg["learning_rate"],"sgd"),
        *[trajectory(cfg["initial"],cfg["target"],cfg["steps"],cfg["learning_rate"],"adam",eps)
          for eps in cfg["adam_eps"]]]
    floors=[]
    for c in cfg["floor_class_counts"]:
        onehot=torch.zeros((1,c),dtype=torch.float64);onehot[0,0]=1.
        floors.append(dict(classes=c,loss_floor=math.log(math.e+c-1)-1,
                           pytorch=float(F.cross_entropy(onehot,torch.tensor([0]))),
                           second_softmax_correct_probability=math.e/(math.e+c-1)))
    gap=float(z[0].detach()-z[1].detach())
    binary=torch.tensor([float(z[0].detach()),float(z[1].detach())],dtype=torch.float64).softmax(0)[0]
    return dict(config=cfg,example=dict(logits=z.detach().tolist(),probabilities=p.detach().tolist(),
                    cross_entropy=float(ce.detach()),squared_error_sum=float(sse.detach()),
                    cross_entropy_gradient=gce.tolist(),squared_error_gradient=gsse.tolist(),
                    shifted_probabilities=shifted.tolist(),
                    shifted_probability_max_abs_difference=float((p.detach()-shifted).abs().max()),
                    naive_shifted_all_finite=bool(torch.isfinite(naive).all()),
                    binary_gap=gap,binary_softmax_probability=float(binary),
                    sigmoid_gap_probability=float(torch.sigmoid(torch.tensor(gap,dtype=torch.float64))),
                    second_softmax_probabilities=p.detach().softmax(-1).tolist(),
                    double_softmax_cross_entropy=float(double_ce.detach()),
                    double_softmax_gradient=gdouble.tolist()),
                initial=dict(logits=initial.detach().tolist(),probabilities=ip.detach().tolist(),
                    cross_entropy=float(ic.detach()),squared_error_sum=float(isq.detach()),
                    cross_entropy_gradient=igc.tolist(),squared_error_gradient=igs.tolist()),
                loss_definition="source slide 8: sum over class squared differences; no 1/2 or 1/C",
                floors=floors,trajectories=histories,torch_version=torch.__version__)

def figures(result,directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font=Path("C:/Windows/Fonts/msjh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"]=["DejaVu Sans",font_manager.FontProperties(fname=str(font)).get_name()]
    plt.rcParams.update({"font.size":11,"axes.unicode_minus":False,"figure.facecolor":"white",
                         "axes.spines.top":False,"axes.spines.right":False})
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    paths=[]
    def save(fig,name):
        p=directory/(name+".png");fig.savefig(p,dpi=145,bbox_inches="tight")
        plt.close(fig);paths.append(p.as_posix())
    cfg=result["config"];ex=result["example"]
    fig,axs=plt.subplots(1,2,figsize=(12,4.8))
    ds=np.linspace(-8,8,401)
    axs[0].plot(ds,1/(1+np.exp(-ds)),color="#2563a6")
    axs[0].scatter([ex["binary_gap"]],[ex["binary_softmax_probability"]],color="#c66a22",zorder=3)
    axs[0].set_xlabel("兩個 logits 的差 z₁−z₂");axs[0].set_ylabel("第 1 類機率")
    axs[0].set_title(f'二元分類：差 {ex["binary_gap"]:g} → {ex["binary_softmax_probability"]:.6f}')
    x=np.arange(len(ex["probabilities"]))
    for off,values,label,color in [(-.18,ex["probabilities"],"原 logits","#2563a6"),
                                   (.18,ex["shifted_probabilities"],f'全部加 {cfg["shift"]:g}',"#c66a22")]:
        bars=axs[1].bar(x+off,values,.36,label=label,color=color)
        axs[1].bar_label(bars,labels=[f"{v:.4f}" for v in values],padding=3,fontsize=9)
    axs[1].set_xticks(x,[f"類別 {i+1}" for i in x]);axs[1].set_ylim(0,1.08)
    axs[1].set_ylabel("softmax 機率");axs[1].set_title("共同平移後，穩定 softmax 保留分布")
    axs[1].legend(frameon=False);fig.tight_layout()
    save(fig,"01-gap-and-shift")
    axis=np.linspace(cfg["grid_min"],cfg["grid_max"],cfg["grid_points"])
    xx,yy=np.meshgrid(axis,axis)
    zs=torch.tensor(np.stack([xx,yy,np.full_like(xx,cfg["initial"][2])],axis=-1),dtype=torch.float64)
    pp=zs.softmax(-1)
    target=F.one_hot(torch.tensor(cfg["target"]),3).to(pp)
    squared=(pp-target).square().sum(-1).numpy()
    ce=(-zs[...,cfg["target"]]+torch.logsumexp(zs,-1)).numpy()
    fig,axs=plt.subplots(1,2,figsize=(12.5,5.2))
    for ax,values,title in zip(axs,[squared,ce],["平方差加總","Cross entropy"]):
        im=ax.contourf(xx,yy,values,35,cmap="viridis")
        fig.colorbar(im,ax=ax,label="loss")
        ax.scatter([cfg["initial"][0]],[cfg["initial"][1]],color="#ff914d",edgecolor="black",zorder=4,clip_on=False)
        ax.set_xlabel("logit z₁");ax.set_ylabel("logit z₂");ax.set_title(title)
    fig.suptitle(f'正解第 {cfg["target"]+1} 類；第三個 logit 固定為 {cfg["initial"][2]:g}',y=1.02)
    fig.tight_layout();save(fig,"02-loss-planes")
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    colors=["#2563a6","#c66a22","#2f7b61","#9a4a94","#71645c"]
    for case,color in zip(result["trajectories"],colors):
        h=case["history"]
        label=("CE + SGD" if case["name"]=="cross_entropy_sgd" else
               "平方差 + SGD" if case["optimizer"]=="SGD" else f'平方差 + Adam，ε={case["eps"]:g}')
        axs[0].plot([r["step"] for r in h],[r["correct_probability"] for r in h],color=color,label=label)
        axs[1].plot([r["step"] for r in h],[r["logit_gap"] for r in h],color=color,label=label)
    axs[0].set_yscale("log");axs[0].set_ylabel("正確類別機率（log 刻度）")
    axs[1].set_ylabel("正確類別與另一活躍類別的 logit 差")
    for ax in axs:ax.set_xlabel("optimizer 更新次數");ax.grid(alpha=.16)
    axs[0].set_title(f'同一個起點、learning rate={cfg["learning_rate"]}')
    axs[1].set_title("小梯度與 Adam 的 ε 一起決定步長")
    axs[1].legend(frameon=False,fontsize=9);fig.tight_layout()
    save(fig,"03-actual-updates")
    fig,axs=plt.subplots(1,2,figsize=(12.5,5))
    for off,vals,label,color in [(-.18,ex["probabilities"],"直接 softmax(logits)","#2563a6"),
                               (.18,ex["second_softmax_probabilities"],"再做一次 softmax","#c66a22")]:
        bars=axs[0].bar(x+off,vals,.36,label=label,color=color)
        axs[0].bar_label(bars,labels=[f"{v:.4f}" for v in vals],padding=3,fontsize=9)
    axs[0].set_xticks(x,[f"類別 {i+1}" for i in x]);axs[0].set_ylim(0,1.08);axs[0].set_ylabel("機率")
    axs[0].set_title(f'CE：{ex["cross_entropy"]:.6f} → {ex["double_softmax_cross_entropy"]:.6f}')
    axs[0].legend(frameon=False,fontsize=9)
    cls=np.arange(2,max(cfg["floor_class_counts"])+1)
    axs[1].plot(cls,np.log(np.e+cls-1)-1,color="#9a4a94")
    for f in result["floors"]:
        axs[1].scatter([f["classes"]],[f["loss_floor"]],color="#9a4a94")
        axs[1].annotate(f'{f["classes"]} 類：{f["loss_floor"]:.4f}',(f["classes"],f["loss_floor"]),
                         xytext=(14,0 if f["classes"]==2 else 10),textcoords="offset points",fontsize=9)
    axs[1].set_xlim(1,max(cls)*1.2);axs[1].set_xlabel("類別數 C")
    axs[1].set_ylabel("把機率再送入 CE 的 loss 下界")
    axs[1].set_title("第一層分布趨近 one-hot 時的極限")
    fig.tight_layout();save(fig,"04-double-softmax")
    return paths

def run(config=None,output="experiments/output/ml2021-classification-loss/default",
        figdir="assets/experiments/ml2021-classification-loss"):
    result=calculate(config);paths=figures(result,figdir)
    write_json(Path(output)/"results.json",result);write_json(Path(output)/"figures.json",paths)
    return result,paths

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",default="experiments/output/ml2021-classification-loss/default")
    p.add_argument("--figures",default="assets/experiments/ml2021-classification-loss")
    p.add_argument("--config");a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text(encoding="utf-8")) if a.config else {}
    r,paths=run(cfg,a.output,a.figures)
    print(json.dumps({"initial":r["initial"],"floors":r["floors"],
                      "finals":[dict(name=c["name"],**c["history"][-1]) for c in r["trajectories"]]},
                     ensure_ascii=False))
