"""Small numerical companions for the complete April 21, 2017 GAN lecture."""
from pathlib import Path
import argparse,json,math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def kl(p,q):
    p,q=np.asarray(p,dtype=float),np.asarray(q,dtype=float)
    mask=p>0
    return float(np.sum(p[mask]*np.log(p[mask]/q[mask])))

def vae():
    mu=np.array([1.,-.5]);s=np.log([.25,4.]);epsilon=np.array([.5,-1.])
    sd=np.exp(s/2);z=mu+sd*epsilon
    parts=.5*(mu**2+np.exp(s)-1-s)
    return {"mu":mu.tolist(),"log_variance":s.tolist(),"standard_deviation":sd.tolist(),"epsilon":epsilon.tolist(),
            "z":z.tolist(),"kl_per_coordinate":parts.tolist(),"kl_total":float(parts.sum()),"standard_normal_kl":0.}

def discriminator():
    p=np.array([.5,.3,.2]);qs=[np.array([.45,.35,.2]),np.array([.9,.09,.01])]
    rows=[]
    for q in qs:
        d=p/(p+q);m=(p+q)/2
        value=float(p@np.log(d)+q@np.log(1-d))
        js=.5*(kl(p,m)+kl(q,m))
        rows.append({"p":p.tolist(),"q":q.tolist(),"mean_log_likelihood":float(p@np.log(q)),
            "data_entropy":float(-p@np.log(p)),"forward_kl":kl(p,q),"optimal_d":d.tolist(),"v_star":value,
            "js":js,"minus_log4_plus_2js":-math.log(4)+2*js,
            "two_group_d_loss":-value,"one_combined_batch_bce":-value/2})
    return {"examples":rows,"matched":{"d":.5,"js":0.,"v_star":-math.log(4)},
            "disjoint":{"d_on_real":1.,"d_on_fake":0.,"js":math.log(2),"v_star":0.}}

def loss_gradients(out):
    a=torch.tensor([-10.,-5.,0.,5.],dtype=torch.float64,requires_grad=True)
    d=a.sigmoid();lm=-torch.nn.functional.softplus(a);ln=torch.nn.functional.softplus(-a)
    gm=torch.autograd.grad(lm.sum(),a,retain_graph=True)[0]
    gn=torch.autograd.grad(ln.sum(),a)[0]
    rows=[{"logit":float(x),"d_probability":float(y),"minimax_loss":float(m),"non_saturating_loss":float(n),
           "minimax_dloss_dlogit":float(u),"non_saturating_dloss_dlogit":float(v)}
          for x,y,m,n,u,v in zip(a.detach(),d.detach(),lm.detach(),ln.detach(),gm,gn)]
    x=np.linspace(-10,10,500);prob=1/(1+np.exp(-x))
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(x,-prob,label="minimax: -sigmoid(a)")
    ax.plot(x,prob-1,label="non-saturating: sigmoid(a)-1")
    ax.axhline(0,color="gray",lw=.8);ax.set(xlabel="D logit a",ylabel="d generator loss / da",title="Same direction, different strength near D=0")
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/"logit-gradients.png",dpi=160);plt.close(fig)
    return rows

def non_saturating_functional_gradient():
    theta=torch.tensor(.4,dtype=torch.float64,requires_grad=True)
    p=torch.tensor([.8,.2],dtype=torch.float64)
    q=torch.stack([theta.sigmoid(),1-theta.sigmoid()])
    d0=(p/(p+q)).detach()
    frozen_d_loss=-(q*d0.log()).sum()
    grad_fixed=torch.autograd.grad(frozen_d_loss,theta,retain_graph=True)[0]
    m=(p+q)/2
    reverse_kl=(q*(q/p).log()).sum()
    twice_js=(p*(p/m).log()).sum()+(q*(q/m).log()).sum()
    combination=reverse_kl-twice_js
    grad_combo=torch.autograd.grad(combination,theta)[0]
    return {"theta":float(theta.detach()),"p":p.tolist(),"q":q.detach().tolist(),"fixed_d":d0.tolist(),
            "frozen_discriminator_ns_loss":float(frozen_d_loss.detach()),"reverse_kl_minus_2js_value":float(combination.detach()),
            "fixed_d_loss_gradient":float(grad_fixed),"reverse_kl_minus_2js_gradient":float(grad_combo),
            "value_difference":float((frozen_d_loss-combination).detach())}

def envelope(out):
    x0=.5;grad=2*(x0+1)
    cases=[]
    for lr in [.1,.8]:
        x1=x0-lr*grad
        cases.append({"learning_rate":lr,"new_x":x1,"old_active_branch_after_step":(x1+1)**2,
                      "new_maximum_after_step":max((x1-1)**2,(x1+1)**2)})
    x=np.linspace(-2.2,1.2,500);f1=(x-1)**2;f2=(x+1)**2
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(x,f1,"--",label="branch 1");ax.plot(x,f2,"--",label="branch 2")
    ax.plot(x,np.maximum(f1,f2),color="black",label="max of both")
    for row in [{"new_x":x0,"new_maximum_after_step":2.25},*cases]:
        ax.scatter(row["new_x"],row["new_maximum_after_step"],s=40)
    ax.set(xlabel="Generator parameter in this toy example",ylabel="Objective",title="A large step can change the maximizing branch")
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/"upper-envelope.png",dpi=160);plt.close(fig)
    return {"initial_x":x0,"initial_maximum":2.25,"active_gradient":grad,"updates":cases}

def gaussian(x,mu,sd):
    return np.exp(-.5*((x-mu)/sd)**2)/(sd*np.sqrt(2*np.pi))

def noise_geometry(out):
    x=np.linspace(-12,12,24001);distance=np.linspace(0,3,61);sigmas=[.1,.3,1.]
    curves=[];rows=[]
    for sd in sigmas:
        p=gaussian(x,0,sd);vals=[]
        for delta in distance:
            q=gaussian(x,delta,sd)
            logp=-.5*(x/sd)**2-np.log(sd*np.sqrt(2*np.pi))
            logq=-.5*((x-delta)/sd)**2-np.log(sd*np.sqrt(2*np.pi))
            logm=np.logaddexp(logp,logq)-np.log(2)
            f=p*(logp-logm);g=q*(logq-logm)
            vals.append(float(.5*np.trapezoid(f+g,x)))
        curves.append((sd,vals))
        for delta in [.2,1.,3.]:
            i=int(round(delta/.05));rows.append({"noise_sd":sd,"distance":delta,"js_after_input_noise":vals[i]})
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for sd,vals in curves:axes[0].plot(distance,vals,label=f"input noise sd={sd}")
    axes[0].plot(distance,np.where(distance==0,0,np.log(2)),":",color="black",label="separate point masses")
    axes[0].set(xlabel="Distance between point masses",ylabel="Jensen-Shannon divergence")
    for mu in [0,1.]:axes[1].plot(x,gaussian(x,mu,.3),label=f"mean {mu}")
    axes[1].set(xlim=(-1.5,2.5),xlabel="Input after adding Gaussian noise",ylabel="Density")
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/"input-noise-js.png",dpi=160);plt.close(fig)
    return {"rows":rows,"symmetric_label_flip_probability":.1,
            "optimal_d_real_region_with_label_flips":.9,"optimal_d_fake_region_with_label_flips":.1}

def mode_fitting(out):
    x=np.linspace(-12,12,4001)
    p=.5*gaussian(x,-2,.5)+.5*gaussian(x,2,.5);logp=np.log(p)
    forward_mu=0.;forward_sd=np.sqrt(4.25)
    qf=gaussian(x,forward_mu,forward_sd)
    forward_kl=float(np.trapezoid(p*(logp-np.log(qf)),x))
    best=(float("inf"),None,None)
    for mu in np.linspace(-3,3,121):
        for sd in np.linspace(.3,3,55):
            q=gaussian(x,mu,sd);mask=q>0
            f=np.zeros_like(q);f[mask]=q[mask]*(np.log(q[mask])-logp[mask])
            loss=float(np.trapezoid(f,x))
            if loss<best[0]:best=(loss,float(mu),float(sd))
    value,mu,sd=best;qr=gaussian(x,mu,sd)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,q,label in [(axes[0],qf,"forward KL optimum"),(axes[1],qr,"reverse KL grid minimum")]:
        ax.plot(x,p,label="two-mode target");ax.plot(x,q,label=label)
        ax.set(xlim=(-5,5),xlabel="x",ylabel="Density");ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/"forward-reverse-kl.png",dpi=160);plt.close(fig)
    return {"target":{"means":[-2.,2.],"standard_deviations":[.5,.5],"weights":[.5,.5]},
            "forward":{"mean":forward_mu,"sd":forward_sd,"kl":forward_kl},
            "reverse_grid_minimum":{"mean":mu,"sd":sd,"kl":value},
            "grid":{"mean_range":[-3,3],"mean_points":121,"sd_range":[.3,3],"sd_points":55},
            "reverse_symmetric_solution_mean":-mu}

def freeze_derivative():
    g=torch.tensor(2.,dtype=torch.float64,requires_grad=True)
    d=torch.tensor(-.5,dtype=torch.float64,requires_grad=False)
    z=torch.tensor(3.,dtype=torch.float64)
    x=g*z;a=d*x;loss=torch.nn.functional.softplus(-a)
    loss.backward()
    return {"g_before":float(g.detach()),"d_frozen":float(d),"z":float(z),"fake":float(x.detach()),
            "logit":float(a.detach()),"d_probability":float(a.sigmoid().detach()),"loss":float(loss.detach()),
            "g_gradient":float(g.grad),"d_gradient_is_none":d.grad is None,
            "g_after_sgd_lr_point1":float(g.detach()-.1*g.grad)}

def conditional_mean(out):
    a=np.zeros((9,9));b=np.zeros((9,9));a[1:8,2]=1;b[1:8,6]=1
    mean=(a+b)/2
    mean_risk=float(.5*np.square(mean-a).sum()+.5*np.square(mean-b).sum())
    choose_a_risk=float(.5*np.square(a-a).sum()+.5*np.square(a-b).sum())
    fig,axes=plt.subplots(1,3,figsize=(8,3))
    for ax,img,title in zip(axes,[a,b,mean],["Valid outcome A","Valid outcome B","MSE-optimal mean"]):
        ax.imshow(img,cmap="gray",vmin=0,vmax=1,interpolation="nearest");ax.set_title(title);ax.axis("off")
    fig.tight_layout();fig.savefig(out/"conditional-mean.png",dpi=160);plt.close(fig)
    return {"squared_error_sum_risk_at_mean":mean_risk,"squared_error_sum_risk_at_a":choose_a_risk,
            "probability_of_each_valid_outcome":.5}

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    results={"vae":vae(),"optimal_discriminator":discriminator(),"logit_gradients":loss_gradients(out),
        "ns_gradient_identity":non_saturating_functional_gradient(),"max_envelope":envelope(out),
        "input_noise":noise_geometry(out),"mode_fit":mode_fitting(out),"frozen_d":freeze_derivative(),
        "conditional_mean":conditional_mean(out)}
    (out/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="experiments/mlds2017-gan-foundations-results")
    a=p.parse_args();r=run(a.out)
    print(json.dumps(r,ensure_ascii=False,indent=2))
