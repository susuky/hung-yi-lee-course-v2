"""Reproducible finite GAN / Wasserstein examples for the 2021 illustrated lessons.
Run: .qa/torch-env/Scripts/python.exe experiments/math_gan_examples.py
All distributions, small models and plots in this file are constructed teaching examples.
"""
from pathlib import Path
import json, math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
torch.manual_seed(20261110)
OUT=Path("experiments/output/gan"); OUT.mkdir(parents=True,exist_ok=True)
FIG=Path("assets/diagrams/gan"); FIG.mkdir(parents=True,exist_ok=True)
groups={}; checks=[]
def scalar(x): return float(x.detach()) if torch.is_tensor(x) else float(x)
def array(x): return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
def check(name,actual,expected,tol=1e-10):
    a,b=np.asarray(actual,dtype=float),np.asarray(expected,dtype=float)
    err=float(np.max(np.abs(a-b))) if a.size else 0.
    ok=bool(np.allclose(a,b,rtol=tol,atol=tol))
    checks.append({"name":name,"passed":ok,"max_abs_error":err})
    if not ok: raise AssertionError((name,a,b,err))
def js(p,q):
    p,q=np.asarray(p,float),np.asarray(q,float); m=(p+q)/2
    return float(.5*np.sum(p[p>0]*np.log(p[p>0]/m[p>0]))+.5*np.sum(q[q>0]*np.log(q[q>0]/m[q>0])))
def fd(fun,x,h=1e-6):
    return (fun(x+h)-fun(x-h))/(2*h)
def savefig(fig,name):
    fig.savefig(FIG/(name+".svg"),bbox_inches="tight")
    fig.savefig(FIG/(name+".png"),dpi=140,bbox_inches="tight")
    plt.close(fig)
def finite_examples():
    # 1: independent noise does not change the squared-error conditional mean.
    y=np.array([[1.,0.],[0.,1.]])
    mse_mean=float(np.mean(np.sum((y-.5)**2,axis=1)))
    random_pair=float(np.mean(np.sum((y[:,None,:]-y[None,:,:])**2,axis=-1)))
    groups["conditional_mean"]={"targets":y.tolist(),"mean":[.5,.5],"expected_squared_norm_mean":mse_mean,"independent_balanced_random_output":random_pair,"per_coordinate_MSE_mean":mse_mean/2}
    check("conditional mean squared norm",mse_mean,.5);check("independent random target SSE",random_pair,1)
    z0=np.array([1.,0.]);z1=np.array([0.,1.])
    G=lambda z:np.array([z[0],z[1],z[0]*z[1]])
    groups["latent_interpolation"]={"z0":z0.tolist(),"z1":z1.tolist(),"G_midpoint":G((z0+z1)/2).tolist(),"pixel_midpoint":((G(z0)+G(z1))/2).tolist(),"iid_normal_midpoint_variance":.5,"rgb_64_values":64*64*3}
    check("nonlinear latent midpoint",G((z0+z1)/2),[.5,.5,.25]);check("RGB64 size",64*64*3,12288)
    # 3: one real and one fake; sum of the two means, not mean over 2m.
    a=torch.tensor(1.,requires_grad=True);b=torch.tensor(0.,requires_grad=True);theta=torch.tensor(0.,requires_grad=True)
    pr=torch.sigmoid(a*2+b);pf=torch.sigmoid(a*theta.detach()+b)
    ld=F.softplus(-(a*2+b))+F.softplus(a*theta.detach()+b)
    da,db=torch.autograd.grad(ld,(a,b))
    an=(a-.1*da).detach();bn=(b-.1*db).detach()
    lg=F.softplus(-(an*theta+bn));dt=torch.autograd.grad(lg,theta)[0]
    groups["one_alternating_step"]={"initial":{"a":1,"b":0,"theta":0,"real":2},"D_real":scalar(pr),"D_fake":scalar(pf),"L_D":scalar(ld),"dL_da":scalar(da),"dL_db":scalar(db),"lr_D":.1,"updated_a":scalar(an),"updated_b":scalar(bn),"G_loss_after_D":scalar(lg),"dL_dtheta":scalar(dt),"lr_G":.1,"updated_theta":scalar(theta-.1*dt)}
    check("D slope derivative",scalar(da),2*(1/(1+math.exp(-2))-1))
    check("D bias derivative",scalar(db),1/(1+math.exp(-2))-.5)
    check("G finite difference",scalar(dt),fd(lambda t:np.logaddexp(0,-(scalar(an)*t+scalar(bn))),0),1e-8)
    # 4: logit derivatives remain separate from the rest of G's chain rule.
    rows=[]
    for p in [.001,.01,.1,.5,.9,.99]:
        s=torch.tensor(math.log(p/(1-p)),requires_grad=True)
        sat=-F.softplus(s);non=F.softplus(-s)
        ds=torch.autograd.grad(sat,s,retain_graph=True)[0]
        dn=torch.autograd.grad(non,s)[0]
        check(f"minimax derivative p={p}",scalar(ds),-p)
        check(f"non-saturating derivative p={p}",scalar(dn),p-1)
        rows.append({"p":p,"logit":scalar(s),"minimax_loss":scalar(sat),"non_saturating_loss":scalar(non),"d_minimax_ds":scalar(ds),"d_non_saturating_ds":scalar(dn)})
    groups["logit_gradients"]=rows
    # 5: inspect parameter gradient ownership using actual autograd.
    g=torch.tensor(.2,requires_grad=True);w=torch.tensor(.7,requires_grad=True);bias=torch.tensor(-.1,requires_grad=True)
    dloss=F.softplus(-(w*1+bias))+F.softplus(w*g.detach()+bias)
    dg,dw,db=torch.autograd.grad(dloss,(g,w,bias),allow_unused=True)
    wf=w.detach();bf=bias.detach()
    gloss=F.softplus(-(wf*g+bf));gg=torch.autograd.grad(gloss,g)[0]
    groups["gradient_ownership"]={"D_step_G_grad":None if dg is None else scalar(dg),"D_step_D_grads":[scalar(dw),scalar(db)],"G_step_frozen_D_G_grad":scalar(gg),"full_no_grad_output_requires_grad":bool((wf*g.detach()+bf).requires_grad)}
    check("D step detach G",0 if dg is None else scalar(dg),0)
    check("G input gradient through frozen D",scalar(gg),.7*(1/(1+math.exp(-.04))-1))
    # 6: exact finite-distribution optimal D, with explicit class prior.
    p=np.array([.2,.5,.3]);q=np.array([.6,.1,.3]);d=p/(p+q)
    prior=.8;dprior=prior*p/(prior*p+(1-prior)*q)
    v=float(np.dot(p,np.log(d))+np.dot(q,np.log1p(-d)))
    div=js(p,q)
    legacy=np.array([.5,.5])/(np.array([.5,.5])+np.array([.9,.1]))
    groups["optimal_discriminator"]={"real_p":p.tolist(),"fake_q":q.tolist(),"D_star":d.tolist(),"real_prior":prior,"D_star_unequal_prior":dprior.tolist(),"equal_distribution_D_with_prior":prior,"legacy_AB_D":legacy.tolist(),"V_star":v,"JS":div,"minus_log4_plus_2JS":-math.log(4)+2*div}
    check("D* finite",[.25,5/6,.5],d)
    check("V* and JS",v,-math.log(4)+2*div)
    check("legacy AB",[5/14,5/6],legacy)
    # 7: exact optimum/envelope gradient; compare a frozen D with weak D.
    logits=torch.tensor(np.log(q),requires_grad=True);qt=logits.softmax(0);pt=torch.tensor(p)
    opt=pt/(pt+qt)
    vf=(pt*opt.log()+qt*torch.log1p(-opt)).sum()
    full=torch.autograd.grad(vf,logits,retain_graph=True)[0]
    vd=(pt*opt.detach().log()+qt*torch.log1p(-opt.detach())).sum()
    frozen=torch.autograd.grad(vd,logits,retain_graph=True)[0]
    nonsat=-(qt*opt.detach().log()).sum()
    gn=torch.autograd.grad(nonsat,logits)[0]
    weak=math.log(.2)+math.log(.8)
    groups["envelope_and_estimation"]={"logit_gradient_optimized_V":full.tolist(),"logit_gradient_frozen_optimal_D":frozen.tolist(),"non_saturating_mass_gradient":gn.tolist(),"constant_D_point2_V":weak,"constant_D_implied_JS_lower_bound":(weak+math.log(4))/2,"true_JS":div}
    check("envelope derivative at D optimum",full.detach(),frozen.detach())
    check("non-sat softmax mass gradient",gn.detach(),q*(-np.log(d)-np.dot(q,-np.log(d))))
    check("suboptimal D lower than optimal",float(weak<=v),1)
    groups["mode_coverage"]={"real":[.5,.5],"collapsed":[1,0],"JS":js([.5,.5],[1,0]),"matched_JS":js([.5,.5],[.5,.5])}
    check("collapse JS",groups["mode_coverage"]["JS"],.75*math.log(4/3))
def exact_mass_training():
    p=torch.tensor([.2,.5,.3]);l=torch.tensor(np.log([.6,.1,.3]),requires_grad=True);s=torch.zeros(3,requires_grad=True)
    log=[];marks={0,1,2,5,10,20,50,100,200,500,1000,2000,3000}
    for step in range(3001):
        if step in marks:
            q=l.softmax(0).detach();d=s.sigmoid().detach()
            log.append({"step":step,"q":q.tolist(),"D":d.tolist(),"JS":js(p,q),"L_D":scalar((p*F.softplus(-s)+q*F.softplus(s)).sum()),"L_G":scalar(-(q*F.logsigmoid(s)).sum())})
        if step==3000:break
        for _ in range(3):
            q=l.softmax(0).detach()
            ld=(p*F.softplus(-s)+q*F.softplus(s)).sum()
            ds=torch.autograd.grad(ld,s)[0]
            with torch.no_grad():s-=.2*ds
        lg=-(l.softmax(0)*F.logsigmoid(s.detach())).sum()
        dl=torch.autograd.grad(lg,l)[0]
        with torch.no_grad():l-=.2*dl
    groups["exact_mass_training"]={"real_p":p.tolist(),"initial_q":[.6,.1,.3],"steps":3000,"D_steps_per_G":3,"lr_D":.2,"lr_G":.2,"uses_exact_expectation":True,"checkpoints":log,"final_max_mass_error":scalar(torch.max(torch.abs(l.softmax(0)-p)))}
    check("finite GAN final masses",l.softmax(0).detach(),p.detach(),2e-5)
    check("finite GAN final JS",log[-1]["JS"],0,1e-8)
def shift_training():
    z=torch.linspace(-1,1,65);real=2+z
    theta=torch.tensor(-2.,requires_grad=True);a=torch.tensor(0.,requires_grad=True);b=torch.tensor(0.,requires_grad=True)
    log=[];marks={0,1,2,5,10,20,50,100,200,500,1000,2000,3000}
    for step in range(3001):
        if step in marks:
            fake=theta+z
            log.append({"step":step,"theta":scalar(theta),"a":scalar(a),"b":scalar(b),"L_D":scalar(F.softplus(-(a*real+b)).mean()+F.softplus(a*fake+b).mean()),"L_G":scalar(F.softplus(-(a*fake+b)).mean()),"empirical_W1":scalar((real-fake).abs().mean())})
        if step==3000:break
        for _ in range(3):
            fake=(theta+z).detach()
            loss=F.softplus(-(a*real+b)).mean()+F.softplus(a*fake+b).mean()
            da,db=torch.autograd.grad(loss,(a,b))
            with torch.no_grad():a-=.05*da;b-=.05*db
        fake=theta+z
        loss=F.softplus(-(a.detach()*fake+b.detach())).mean()
        dt=torch.autograd.grad(loss,theta)[0]
        with torch.no_grad():theta-=.03*dt
    groups["shift_generator_training"]={"noise":"65 fixed uniformly spaced points in [-1,1]","target":"2+z","G":"theta+z","D":"sigmoid(a*x+b)","steps":3000,"D_steps_per_G":3,"lr_D":.05,"lr_G":.03,"checkpoints":log,"final_theta_error":abs(scalar(theta)-2),"fixed_noise_preview":{"z":z[::8].tolist(),"initial_G":(-2+z[::8]).tolist(),"final_G":(theta.detach()+z[::8]).tolist(),"real":real[::8].tolist()}}
    check("shift training mean",scalar(theta),2,2e-3)
def game_and_transport():
    eta=.1;theta,w=1.,1.
    simultaneous=np.array([theta-eta*w,w+eta*theta])
    alternating=np.array([theta-eta*w,w+eta*(theta-eta*w)])
    extra=np.array([(1-eta**2)*theta-eta*w,(1-eta**2)*w+eta*theta])
    groups["bilinear_game"]={"objective":"min_theta max_w theta*w","eta":eta,"initial":[theta,w],"simultaneous":simultaneous.tolist(),"alternating":alternating.tolist(),"extragradient":extra.tolist(),"simultaneous_norm2_ratio":np.dot(simultaneous,simultaneous)/2,"extragradient_norm2_ratio":np.dot(extra,extra)/2}
    check("bilinear outward norm",np.dot(simultaneous,simultaneous)/2,1+eta**2)
    check("extragradient norm",np.dot(extra,extra)/2,1-eta**2+eta**4)
    rows=[{"theta":v,"JS":math.log(2) if v else 0.,"W1":abs(v)} for v in [-2,-1,-.1,0,.1,1,2]]
    groups["disjoint_point_masses"]=rows
    check("JS disjoint constant",[r["JS"] for r in rows if r["theta"]],[math.log(2)]*6)
    x=np.array([0.,2.]);y=np.array([1.,3.]);cost=np.abs(x[:,None]-y[None,:])
    plans=[]
    for t in [0,.125,.25,.375,.5]:
        plan=np.array([[t,.5-t],[.5-t,t]])
        plans.append({"a":t,"plan":plan.tolist(),"cost":float((plan*cost).sum())})
        check(f"transport marginals a={t}",np.r_[plan.sum(0),plan.sum(1)],[.5]*4)
        check(f"transport cost a={t}",(plan*cost).sum(),2-2*t)
    dual=(-x).mean()-(-y).mean()
    groups["transport_plan"]={"P_positions":x.tolist(),"Q_positions":y.tolist(),"weights":[.5,.5],"distance_matrix":cost.tolist(),"plans":plans,"optimal_cost":1,"dual_f":"-x","dual_gap":float(dual),"CDF_intervals":[{"range":[0,1],"abs_difference":.5},{"range":[1,2],"abs_difference":0},{"range":[2,3],"abs_difference":.5}]}
    check("W1 matching dual",dual,1)
    # A second 2x2 example with unequal column mass and changing optimal slope.
    x=np.array([0.,4.]);y=np.array([1.,2.]);p=np.array([.5,.5]);q=np.array([.25,.75])
    plan=np.array([[.25,.25],[0,.5]]);c=np.abs(x[:,None]-y[None,:]);fP=np.array([0.,0.]);fQ=np.array([-1.,-2.])
    primal=float((plan*c).sum());dual=float(p@fP-q@fQ)
    groups["unequal_mass_transport"]={"P_positions":x.tolist(),"Q_positions":y.tolist(),"P_mass":p.tolist(),"Q_mass":q.tolist(),"plan":plan.tolist(),"cost":primal,"dual_P":fP.tolist(),"dual_Q":fQ.tolist(),"dual_gap":dual,"CDF_abs_area":.5*1+.25*1+.5*2}
    check("unequal transport rows",plan.sum(1),p);check("unequal transport cols",plan.sum(0),q)
    check("unequal primal dual",primal,dual);check("unequal CDF",primal,1.75)
    groups["critic_offset_and_scale"]={"real":0,"fake":2,"critics":[{"slope":-c,"offset":b,"gap":2*c} for c,b in [(1,0),(1,100),(3,0),(10,0)]],"one_Lipschitz_best_slope":-1,"one_Lipschitz_gap":2}
    check("offset cancels",100-(-2+100),2)
def regularizers_and_discrete():
    W=np.full((20,20),.1);op=float(np.linalg.norm(W,2));two=float(np.linalg.norm(W@W,2))
    groups["weight_clipping"]={"entry_bound":.1,"shape":[20,20],"matrix_operator_norm":op,"two_layer_operator_norm":two,"single_scalar_clip":[max(-1,min(1,v)) for v in [-3,-.4,.7,2]]}
    check("clipped matrix norm",op,2);check("two clipped layer norm",two,4)
    lam=10.;theta=2.;opt=-1-theta/(2*lam);gap=-opt*theta;pen=lam*(abs(opt)-1)**2
    groups["gradient_penalty_optimum"]={"real":0,"fake":theta,"critic":"w*x","lambda":lam,"negative_branch_optimum_w":opt,"gradient_norm":abs(opt),"raw_critic_gap":gap,"penalty":pen,"regularized_max":gap-pen,"true_W1":2,"G_gradient_with_fixed_critic":-opt,"G_theta_after_lr_point1":theta+.1*opt,"positive_branch_stationary_w":1-theta/(2*lam)}
    check("GP optimum derivative",theta+2*lam*(opt+1),0)
    check("GP raw gap",gap,2.2);check("GP penalized objective",gap-pen,2.1)
    # Differentiating an input gradient requires create_graph for parameter training.
    w=torch.tensor(-.3,requires_grad=True);x=torch.tensor([.4,1.6],requires_grad=True)
    gradient=torch.autograd.grad((w*x).sum(),x,create_graph=True)[0]
    gp=lam*((gradient.abs()-1)**2).mean()
    gpgrad=torch.autograd.grad(gp,w)[0]
    no_graph=torch.autograd.grad((w*x).sum(),x,create_graph=False)[0]
    groups["gradient_penalty_autograd"]={"w":-.3,"sampled_x":x.detach().tolist(),"input_gradients":gradient.detach().tolist(),"penalty":scalar(gp),"d_penalty_dw":scalar(gpgrad),"input_grad_requires_grad_without_create_graph":no_graph.requires_grad,"data_term_derivative":2,"total_derivative_correct":2+scalar(gpgrad),"total_derivative_detached_penalty":2}
    check("GP chain rule derivative",scalar(gpgrad),14);check("GP value",scalar(gp),4.9)
    W=np.diag([3.,4.]);norm=np.linalg.norm(W,2);sn=W/norm;res=np.eye(2)+sn
    groups["spectral_norm"]={"W":W.tolist(),"sigma_max":float(norm),"normalized_W":sn.tolist(),"normalized_opnorm":float(np.linalg.norm(sn,2)),"two_layer_opnorm":float(np.linalg.norm(sn@sn,2)),"residual_I_plus_W_opnorm":float(np.linalg.norm(res,2)),"composition_condition":"each complete linear operator has norm <=1; each activation 1-Lipschitz; ordinary sequential composition"}
    check("SN matrix norm",np.linalg.norm(sn,2),1);check("residual Lipschitz",np.linalg.norm(res,2),2)
    theta=math.log(1/3);p=1/(1+math.exp(-theta));r=np.array([0.,2.])
    score=np.array([-p,1-p]);probs=np.array([1-p,p])
    analytic=2*p*(1-p);estimate=float(np.dot(probs,r*score))
    groups["discrete_output"]={"logit":theta,"P_action1":p,"rewards":r.tolist(),"expected_reward":float(probs@r),"score_function_gradient":estimate,"analytic_gradient":analytic,"finite_difference":fd(lambda t:2/(1+math.exp(-t)),theta),"hard_argmax_reward":0,"hard_argmax_local_derivative":0,"score_for_actions":score.tolist()}
    check("discrete score-function",estimate,analytic)
    check("discrete finite difference",groups["discrete_output"]["finite_difference"],analytic,1e-8)
def make_plots():
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    p=np.linspace(.001,.999,300)
    fig,ax=plt.subplots(figsize=(7.6,4.2))
    ax.plot(p,-p,label="Minimax: -p",color="#b45309",lw=2.3)
    ax.plot(p,p-1,label="Non-saturating: p - 1",color="#0369a1",lw=2.3)
    ax.scatter([.01,.01],[-.01,-.99],color=["#b45309","#0369a1"],zorder=3)
    ax.set(xlabel="Discriminator probability p",ylabel="d L_G / d logit",ylim=(-1.04,.04),title="A weak fake sample receives different logit gradients")
    ax.legend(loc="center right");ax.grid(alpha=.2);fig.tight_layout();savefig(fig,"logit-gradients")
    log=groups["shift_generator_training"]["checkpoints"]
    fig,axs=plt.subplots(1,2,figsize=(10,4.3))
    axs[0].plot([r["step"] for r in log],[r["theta"] for r in log],marker="o",color="#0369a1",label="Generated mean")
    axs[0].axhline(2,color="#15803d",ls="--",label="Target mean = 2")
    axs[0].set(xlabel="G updates",ylabel="Mean",title="One learned parameter: theta",xscale="symlog",xlim=(0,3000));axs[0].legend()
    fixed=groups["shift_generator_training"]["fixed_noise_preview"]
    axs[1].scatter(fixed["initial_G"],np.zeros(9),label="Initial G",color="#b45309",marker="x")
    axs[1].scatter(fixed["final_G"],np.ones(9),label="Final G",color="#0369a1")
    axs[1].scatter(fixed["real"],np.ones(9)*2,label="Target",color="#15803d",marker="|",s=120)
    axs[1].set(yticks=[0,1,2],yticklabels=["Initial","Final","Target"],xlabel="Output x",title="The same nine noise values")
    for ax in axs:ax.grid(alpha=.2)
    fig.tight_layout();savefig(fig,"shift-training")
    th=np.linspace(-2,2,401)
    fig,axs=plt.subplots(1,2,figsize=(10,4.3))
    axs[0].plot(th,np.abs(th),color="#0369a1",label="W1 = |theta|",lw=2.3)
    axs[0].plot([-2,-.01],[math.log(2)]*2,color="#b45309",label="JS = log 2 (theta != 0)",lw=2.3)
    axs[0].plot([.01,2],[math.log(2)]*2,color="#b45309",lw=2.3)
    axs[0].scatter([0],[0],color="#b45309",zorder=4);axs[0].set(xlabel="Fake point theta; real point = 0",ylabel="Distribution discrepancy",title="Disjoint point masses");axs[0].legend(fontsize=9)
    slope=np.linspace(0,1.5,301);value=2*slope-10*(slope-1)**2
    axs[1].plot(slope,value,color="#7e22ce",lw=2.3);axs[1].scatter([1.1],[2.1],color="#7e22ce")
    axs[1].axvline(1,color="#64748b",ls="--");axs[1].annotate("a = 1.1, objective = 2.1",(1.1,2.1),xytext=(.25,3.0),arrowprops={"arrowstyle":"->"})
    axs[1].set(xlabel="Slope magnitude a; critic f(x) = -a*x",ylabel="2a - 10(a - 1)^2",title="Finite gradient penalty",ylim=(-4,4))
    for ax in axs:ax.grid(alpha=.2)
    fig.tight_layout();savefig(fig,"distance-and-penalty")
    fig,axs=plt.subplots(1,2,figsize=(10,4.0))
    for ax,cross in zip(axs,[False,True]):
        ax.scatter([0,2],[1,1],s=180,color="#0369a1")
        ax.scatter([1,3],[0,0],s=180,color="#b45309")
        for source,target in [(0,3 if cross else 1),(2,1 if cross else 3)]:
            ax.annotate("",(target,.08),(source,.92),arrowprops={"arrowstyle":"->","lw":2,"color":"#475569"})
        ax.set(xlim=(-.4,3.4),ylim=(-.3,1.3),xticks=[0,1,2,3],yticks=[0,1],yticklabels=["Q (0.5 each)","P (0.5 each)"],title="Crossed: cost 2" if cross else "Shortest: cost 1",xlabel="Position")
        ax.grid(axis="x",alpha=.2)
    fig.tight_layout();savefig(fig,"transport-plans")
def main():
    finite_examples();exact_mass_training();shift_training();game_and_transport();regularizers_and_discrete();make_plots()
    result={"dtype":"float64","torch_version":torch.__version__,"seed":20261110,"groups":groups,"checks":checks,"summary":{"groups":len(groups),"checks":len(checks),"passed":sum(x["passed"] for x in checks)}}
    target=OUT/"results.json";target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"path":target.as_posix(),"groups":len(groups),"checks":len(checks),"passed":sum(x["passed"] for x in checks)},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
