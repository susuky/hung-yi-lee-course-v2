"""Small, reproducible calculations for the Improved GAN lesson."""
from pathlib import Path
import itertools,json,math
import numpy as np
from scipy.optimize import minimize,linprog
from scipy.special import logsumexp,expit,softmax
from scipy.integrate import trapezoid
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs";OUT.mkdir(exist_ok=True)
def divergences():
    p=np.array([.6,.3,.1]);q=np.array([.2,.3,.5]);u=p/q;m=(p+q)/2
    vals={"kl":float(p@np.log(u)),"reverse_kl":float(q@np.log(1/u)),"pearson":float(np.sum((p-q)**2/q)),"neyman":float(np.sum((p-q)**2/p)),"hellinger_squared":float(np.sum((np.sqrt(p)-np.sqrt(q))**2)),"js":float(.5*(p@np.log(p/m)+q@np.log(q/m))),"affine_f":float(q@(u-1))}
    f=np.array([u*np.log(u),-np.log(u),(u-1)**2,(np.sqrt(u)-1)**2,u*np.log(u)-(u+1)*np.log((u+1)/2),u*np.log(u)-(u+1)*np.log(u+1)])
    tstars=np.array([1+np.log(u),-1/u,2*(u-1),1-1/np.sqrt(u),np.log(2*u/(1+u)),np.log(u/(1+u))])
    fs=[lambda t:np.exp(t-1),lambda t:-1-np.log(-t),lambda t:t*t/4+t,lambda t:t/(1-t),lambda t:-np.log(2-np.exp(t)),lambda t:-np.log1p(-np.exp(t))]
    names=["KL","reverse KL","Pearson","squared Hellinger","2JS","GAN"]
    rows=[]
    for name,fi,ti,conjugate in zip(names,f,tstars,fs):
        d=float(q@fi);bound=float(p@ti-q@conjugate(ti))
        t0=ti*.75 if name not in ["squared Hellinger","2JS"] else np.minimum(ti*.75,0)
        lower=float(p@t0-q@conjugate(t0))
        rows.append({"name":name,"divergence":d,"T_star":ti.tolist(),"tight_bound":bound,"nonoptimal_T":t0.tolist(),"nonoptimal_bound":lower,"gap":d-lower})
    return {"p":p.tolist(),"q":q.tolist(),"ratios":u.tolist(),"values":vals,"fenchel":rows,"gan_identity":2*vals["js"]-math.log(4)}
def conjugate_geometry():
    t=np.linspace(-3,4,501);us=np.array([.1,.3,1.,3.,10.])
    lines=np.array([u*t-u*np.log(u) for u in us]);exact=np.exp(t-1)
    fig,ax=plt.subplots(figsize=(8,4.8))
    for u,line in zip(us,lines):ax.plot(t,line,label=f"u={u:g}",alpha=.65)
    ax.plot(t,exact,"k",lw=2.4,label="sup over every u > 0")
    ax.set(xlabel="t",ylabel="u t - u log(u)",ylim=(-3,22),title="Conjugate of u log(u)")
    ax.legend(ncol=2);fig.tight_layout();fig.savefig(OUT/"fenchel-envelope.png",dpi=150);plt.close(fig)
    chosen=np.array([-1.,0.,1.,2.])
    return {"t":chosen.tolist(),"maximizing_u":np.exp(chosen-1).tolist(),"f_star":np.exp(chosen-1).tolist(),"pearson_positive_domain":{"t":[-4.,-2.,0.,2.],"conjugate":[-1.,-1.,0.,3.]},"nonstrict_affine_example":{"f":"u-1","p":[.6,.3,.1],"q":[.2,.3,.5],"divergence":0}}
def gaussian_fits():
    x=np.linspace(-20,24,22001)
    def normal_log(x,mu,sd):return -.5*((x-mu)/sd)**2-np.log(sd)-.5*np.log(2*np.pi)
    lp=logsumexp(np.array([np.log(.33)+normal_log(x,-1,.25),np.log(.67)+normal_log(x,2,np.sqrt(2))]),axis=0)
    p=np.exp(lp)
    def objective(theta,name):
        mu,ls=theta;lq=normal_log(x,mu,np.exp(ls));q=np.exp(lq)
        if name=="KL":v=p*(lp-lq)
        elif name=="reverse KL":v=q*(lq-lp)
        elif name=="2JS":
            lm=np.logaddexp(lp,lq)-np.log(2);v=p*(lp-lm)+q*(lq-lm)
        elif name=="Jeffrey":v=(p-q)*(lp-lq)
        elif name=="Pearson":v=np.exp(2*lp-lq)-2*p+q
        return float(trapezoid(v,x))
    fits={}
    for name in ["KL","reverse KL","2JS","Jeffrey","Pearson"]:
        lower=np.log(1.001) if name=="Pearson" else np.log(.15)
        choices=[]
        for mu,sd in [(0,1.8),(1.5,1.5),(-1,max(.3,np.exp(lower))),(2,1.4)]:
            res=minimize(lambda a:objective(a,name),[mu,np.log(sd)],method="L-BFGS-B",bounds=[(-2,3),(lower,np.log(4))],options={"ftol":1e-13,"gtol":1e-9,"maxiter":300})
            if res.success:choices.append(res)
        best=min(choices,key=lambda a:a.fun)
        fits[name]={"mu":float(best.x[0]),"sigma":float(np.exp(best.x[1])),"divergence":float(best.fun),"optimizer_success":bool(best.success)}
    mu=.33*(-1)+.67*2;var=.33*(.25**2+(-1-mu)**2)+.67*(2+(2-mu)**2)
    fig,axs=plt.subplots(2,3,figsize=(13,7.5),constrained_layout=True)
    for ax,(name,r) in zip(axs.flat,fits.items()):
        ax.plot(x,p,c="#222",lw=2,label="P: two Gaussians")
        q=np.exp(normal_log(x,r["mu"],r["sigma"]))
        ax.plot(x,q,c="#b96529",label=f"Q: mu={r['mu']:.3f}, sd={r['sigma']:.3f}")
        ax.set(xlim=(-3,6),ylim=(0,.65),title=name)
        ax.legend(fontsize=8)
    axs.flat[-1].axis("off")
    axs.flat[-1].text(.05,.8,"Same generator family:\nQ = Normal(mu, sigma^2)\n\nOnly the divergence changes.\n\nForward KL moment matching:\nmu = %.6f\nsigma = %.6f"%(mu,np.sqrt(var)),va="top",fontsize=12)
    fig.savefig(OUT/"gaussian-divergence-fits.png",dpi=150);plt.close(fig)
    return {"target":{"weights":[.33,.67],"means":[-1,2],"variances":[.0625,2]},"grid":{"start":-20,"stop":24,"count":22001},"fits":fits,"analytic_forward_kl":{"mu":mu,"variance":var,"sigma":math.sqrt(var)}}
def saddle_updates():
    eta=.1;xy=np.array([1.,.5])
    def run(strong=False,sequential=False):
        state=xy.copy();trace=[state.copy()]
        for _ in range(100):
            g,d=state
            d_next=d+eta*(g-(d if strong else 0))
            g_next=g-eta*((g+d if strong else d_next) if sequential else (g+d if strong else d))
            state=np.array([g_next,d_next]);trace.append(state.copy())
        return np.array(trace)
    traces={"bilinear_simultaneous":run(),"bilinear_sequential":run(sequential=True),"strong_convex_concave":run(strong=True)}
    fig,ax=plt.subplots(figsize=(7,5))
    for name,t in traces.items():ax.plot(t[:,0],t[:,1],label=name.replace("_"," "))
    ax.scatter(*xy,c="k",s=35);ax.set(xlabel="generator coordinate g (minimize)",ylabel="critic coordinate d (maximize)")
    ax.legend(fontsize=8);ax.set_aspect("equal","box");fig.tight_layout();fig.savefig(OUT/"saddle-updates.png",dpi=150);plt.close(fig)
    return {"eta":eta,"initial":xy.tolist(),"bilinear_one_step":{"simultaneous":traces["bilinear_simultaneous"][1].tolist(),"sequential":traces["bilinear_sequential"][1].tolist()},"traces":{k:v.tolist() for k,v in traces.items()},"bilinear_squared_norm_factor":1+eta**2,"strong_squared_norm_factor":(1-eta)**2+eta**2}
def transport():
    x=np.array([0.,1.,3.]);p=np.array([.4,.3,.3]);q=np.array([.1,.5,.4]);cost=np.abs(x[:,None]-x)
    ae=[];be=[]
    for i in range(3):
        a=np.zeros((3,3));a[i,:]=1;ae.append(a.ravel());be.append(p[i])
    for j in range(3):
        a=np.zeros((3,3));a[:,j]=1;ae.append(a.ravel());be.append(q[j])
    result=linprog(cost.ravel(),A_eq=ae,b_eq=be,bounds=(0,None),method="highs")
    gamma=result.x.reshape(3,3)
    independent=np.outer(p,q)
    dual=np.array([3.,2.,0.])
    shifts=np.array([2.,1.,.5,.1,.01,0.])
    fig,axs=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,title,array in [(axs[0],"Optimal transport plan",gamma),(axs[1],"Independent plan",independent)]:
        ax.imshow(array,cmap="YlGnBu",vmin=0,vmax=.5)
        ax.set(xticks=range(3),xticklabels=x,yticks=range(3),yticklabels=x,xlabel="Target location",ylabel="Source location",title=title)
        for i in range(3):
            for j in range(3):ax.text(j,i,f"{array[i,j]:.2f}",ha="center",va="center")
    th=np.linspace(-1,1,401);js=np.full_like(th,np.log(2));js[len(js)//2]=0
    axs[2].plot(th,np.abs(th),label="W1 = |theta|");axs[2].plot(th,np.full_like(th,np.log(2)),label="JS (parallel supports)")
    axs[2].scatter([0],[np.log(2)],facecolors="white",edgecolors="#ff7f0e",zorder=4)
    axs[2].scatter([0],[0],c="#ff7f0e",zorder=4)
    axs[2].set(xlabel="theta",title="Moving disjoint supports");axs[2].legend()
    fig.savefig(OUT/"transport-and-support.png",dpi=150);plt.close(fig)
    return {"locations":x.tolist(),"p":p.tolist(),"q":q.tolist(),"cost":cost.tolist(),"optimal_plan":gamma.tolist(),"row_sums":gamma.sum(1).tolist(),"column_sums":gamma.sum(0).tolist(),"W1":float(result.fun),"independent_plan_cost":float((independent*cost).sum()),"one_dimensional_cdf_cost":float(np.sum(np.abs(np.cumsum(p-q)[:-1])*np.diff(x))),"dual_f":dual.tolist(),"dual_gap":float((p-q)@dual),"shift_examples":[{"theta":float(t),"W1":float(t),"JS":float(np.log(2) if t else 0)}for t in shifts]}
def clipping_and_penalty():
    widths=[1,10,100,200];c=.1
    w=torch.tensor(2.,dtype=torch.float64,requires_grad=True)
    x=torch.tensor([[.25],[.5],[1.]],dtype=torch.float64,requires_grad=True)
    scores=w*x[:,0]**2
    grad=torch.autograd.grad(scores.sum(),x,create_graph=True)[0]
    norms=grad.norm(dim=1);gp=((norms-1)**2).mean()
    dw=torch.autograd.grad(gp,w)[0]
    ns=np.array([0,.25,.5,1,1.5,2.])
    return {"clipped_relu_network":{"definition":"D(x)=sum_j c ReLU(c*x), x>0","c":c,"widths":widths,"slopes":[n*c*c for n in widths]},"input_gradient":{"D":"w*x^2","w":2.,"x":x.detach().flatten().tolist(),"dD_dx":grad.detach().flatten().tolist(),"norms":norms.detach().tolist(),"gp":float(gp.detach()),"dGP_dw":float(dw),"hand_dGP_dw":float(np.mean(2*(4*np.array([.25,.5,1.])-1)*2*np.array([.25,.5,1.])))},"penalties":{"norm":ns.tolist(),"one_sided_linear":np.maximum(0,ns-1).tolist(),"two_sided_square":((ns-1)**2).tolist()}}
def discrete_softmax():
    e=np.array([1.,0.,0.]);rows=[]
    for a in [0,1,2,4,8]:
        logits=np.array([float(a),0.,0.]);q=softmax(logits)
        rows.append({"logit_a":a,"softmax":q.tolist(),"argmax":int(q.argmax()),"W1_between_point_masses":float(np.linalg.norm(e-q)),"JS_between_point_masses":float(np.log(2)),"derivative_q0_wrt_a":float(q[0]*(1-q[0]))})
    return {"real_one_hot":e.tolist(),"sequence_length":32,"rows":rows}
def conditional_losses():
    # Correct labels: c=0 -> x=0, c=1 -> x=1; swapped generator has identical image marginal.
    real=np.array([[.5,0],[0,.5]]);fake=np.array([[0,.5],[.5,0]])
    y=np.array([0.,0.,1.]);mean=y.mean();median=np.median(y)
    xs=np.linspace(-.2,1.2,501);l1=np.abs(xs[:,None]-y).mean(1);l2=((xs[:,None]-y)**2).mean(1)
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    for ax,mat,title in [(axs[0],real,"Real joint P(c, x)"),(axs[1],fake,"Swapped generated joint")]:
        ax.imshow(mat,vmin=0,vmax=.5,cmap="YlGnBu");ax.set(xticks=[0,1],yticks=[0,1],xlabel="Image x",ylabel="Condition c",title=title)
        for i in range(2):
            for j in range(2):ax.text(j,i,str(mat[i,j]),ha="center",va="center",color="white" if mat[i,j]>.25 else "black")
    axs[2].plot(xs,l2,label="L2: minimum at mean 1/3");axs[2].plot(xs,l1,label="L1: minimum at median 0")
    axs[2].set(xlabel="Predicted pixel",ylabel="Expected loss",title="Targets [0, 0, 1]");axs[2].legend(fontsize=8)
    fig.savefig(OUT/"conditioning-and-pixel-loss.png",dpi=150);plt.close(fig)
    return {"real_joint":real.tolist(),"swapped_joint":fake.tolist(),"real_image_marginal":real.sum(0).tolist(),"swapped_image_marginal":fake.sum(0).tolist(),"matched_pair_accuracy_with_condition":1.,"image_only_best_accuracy":.5,"pixel_targets":y.tolist(),"mean":float(mean),"median":float(median),"mse_at_mean":float(np.mean((y-mean)**2)),"mse_at_median":float(np.mean((y-median)**2)),"mae_at_mean":float(np.mean(np.abs(y-mean))),"mae_at_median":float(np.mean(np.abs(y-median)))}
def cycle_and_patch():
    perms=[]
    for perm in itertools.permutations(range(3)):
        g=np.array(perm);f=np.argsort(g)
        perms.append({"G":g.tolist(),"F":f.tolist(),"forward_cycle_error":int(np.sum(np.abs(f[g]-np.arange(3)))),"backward_cycle_error":int(np.sum(np.abs(g[f]-np.arange(3)))),"identity_anchors_satisfied":int(np.sum(g==np.arange(3)))})
    receptive=1;jump=1;rows=[]
    for layer,stride in enumerate([2,2,2,1,1],1):
        receptive+=3*jump;jump*=stride
        rows.append({"layer":layer,"kernel":4,"stride":stride,"receptive_field":receptive,"jump":jump})
    return {"uniform_three_point_bijections":perms,"number_with_both_cycles_and_correct_marginal":len(perms),"number_preserving_all_three_semantic_anchors":sum(x["identity_anchors_satisfied"]==3 for x in perms),"patchgan":rows,"unet_concat_example":{"decoder_channels":512,"encoder_channels":512,"concatenated_channels":1024}}
def run_all():
    return {"divergences":divergences(),"conjugate":conjugate_geometry(),"gaussian_fits":gaussian_fits(),"saddle":saddle_updates(),"transport":transport(),"gradients":clipping_and_penalty(),"discrete":discrete_softmax(),"conditional":conditional_losses(),"cycle_and_patch":cycle_and_patch()}
if __name__=="__main__":
    results=run_all()
    (OUT/"mechanics-results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in results.items() if k!="saddle"},ensure_ascii=False,indent=2))
