"""Numerical examples linked to the A4 conditional-GAN explanation."""
from pathlib import Path
import collections,json,math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT=Path(__file__).resolve().parent

def calculations():
    # One sample per term, so the displayed means equal these scalar values.
    s=torch.tensor([.8,.3,.7],dtype=torch.float64,requires_grad=True)
    ld=.5*(s[0]-1).square()+.25*s[1].square()+.25*s[2].square()
    ld.backward()
    fg=torch.tensor(.3,dtype=torch.float64,requires_grad=True)
    lg=.5*(fg-1).square();lg.backward()
    theta_g=torch.tensor(2.,dtype=torch.float64,requires_grad=True)
    theta_d=torch.tensor(.3,dtype=torch.float64,requires_grad=False)
    z=torch.tensor(.5,dtype=torch.float64)
    x=theta_g*z;score=theta_d*x;loss=.5*(score-1).square();loss.backward()
    logit=torch.tensor(math.log(.01/.99),dtype=torch.float64,requires_grad=True)
    prob=torch.sigmoid(logit)
    nonsaturating=-torch.log(prob)
    minimax=torch.log1p(-prob)
    ng=torch.autograd.grad(nonsaturating,logit,retain_graph=True)[0]
    mg=torch.autograd.grad(minimax,logit)[0]
    rows=json.loads((ROOT/"data/manifest-full.json").read_text(encoding="utf-8"))
    c=collections.Counter((r["hair"],r["eyes"]) for r in rows)
    collision=sum((n/len(rows))**2 for n in c.values())
    result={
        "least_squares_one_sample":{"scores":s.detach().tolist(),"D_loss":ld.item(),"D_score_gradients":s.grad.tolist(),"G_score":fg.item(),"G_loss":lg.item(),"G_score_gradient":fg.grad.item()},
        "frozen_discriminator_example":{"theta_G":theta_g.item(),"theta_D":theta_d.item(),"noise":z.item(),"image":x.item(),"D_score":score.item(),"loss":loss.item(),"theta_G_gradient":theta_g.grad.item(),"theta_D_gradient":theta_d.grad},
        "logistic_generator_example":{"probability":prob.item(),"logit":logit.item(),"non_saturating_loss":nonsaturating.item(),"non_saturating_logit_gradient":ng.item(),"minimax_logit_gradient":mg.item()},
        "negative_sampling":{"selected_images":len(rows),"observed_pairs":len(c),"possible_pairs":132,"uniform_label_collision":1/132,"independent_empirical_pair_collision":collision,"batch64_permutation_same_pair_expectation":1/64+63/64*collision,"red_hair_green_eyes_count":c[("red","green")]},
        "score_weighting_ideal":{"assumption":"generated and real matching-pair distributions coincide; wrong pairs have disjoint support and score0","matched_optimum_score":.5,"mismatch_optimum_score":2/3,"matched_D_loss":.25,"mismatch_D_loss":1/6}
    }
    return result

def plot():
    x=np.linspace(-.1,1.1,241)
    fig,axs=plt.subplots(1,2,figsize=(10.5,3.8))
    a=.5*(x-1)**2+.5*x*x;b=.5*(x-1)**2+.25*x*x
    axs[0].plot(x,a,label="matched: real .5, fake .5",color="#335da5")
    axs[0].plot(x,b,label="mismatch: real .5, fake .25",color="#ba561b")
    axs[0].scatter([.5,2/3],[.25,1/6],color=["#335da5","#ba561b"],zorder=3)
    axs[0].annotate("minimum at 1/2",(.5,.25),(.1,.38),arrowprops={"arrowstyle":"->"},fontsize=9)
    axs[0].annotate("minimum at 2/3",(2/3,1/6),(.70,.36),arrowprops={"arrowstyle":"->"},fontsize=9)
    axs[0].set(xlabel="Discriminator scalar score",ylabel="Expected matching-pair loss")
    axs[0].legend(fontsize=8)
    axs[1].plot(x,2*x-1,color="#335da5",label="derivative: 2s - 1")
    axs[1].plot(x,1.5*x-1,color="#ba561b",label="derivative: 1.5s - 1")
    axs[1].axhline(0,color="gray",lw=.8)
    axs[1].scatter([.5,2/3],[0,0],color=["#335da5","#ba561b"],zorder=3)
    axs[1].set(xlabel="Discriminator scalar score",ylabel="Derivative with respect to score")
    axs[1].legend(fontsize=8)
    for ax in axs:ax.grid(alpha=.2)
    fig.suptitle("Equal real/generated matching distributions; wrong-pair score fixed at zero",fontsize=11)
    fig.tight_layout()
    p=ROOT/"figures/theory-01-negative-weighting.png";p.parent.mkdir(exist_ok=True)
    fig.savefig(p,dpi=160);plt.close(fig)
    return p

if __name__=="__main__":
    r=calculations();p=ROOT/"reference_outputs/conditional-math.json";p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(r,ensure_ascii=False,indent=2))
    print(plot())
