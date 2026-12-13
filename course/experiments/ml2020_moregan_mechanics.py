"""2020 More about GAN：可手算、可執行的機制例子。

Run: python experiments/ml2020_moregan_mechanics.py
每個函式都回傳實際運算結果；圖中使用本檔建立的小矩陣。
"""
from pathlib import Path
import json
import math
import platform
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "experiments" else HERE
OUT = ROOT / "experiments/output/ml2020-moregan-mechanics"
FIG = ROOT / "assets/experiments/ml2020-moregan-mechanics"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def annotated(ax, x, title, fmt=".3f", cmap="Blues"):
    a = np.asarray(x)
    im = ax.imshow(a, cmap=cmap, aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(a.shape[1]))
    ax.set_yticks(range(a.shape[0]))
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            ax.text(j, i, format(float(a[i,j]), fmt), ha="center", va="center",
                    color="#10253b" if np.dot(im.cmap(im.norm(a[i,j]))[:3],[.2126,.7152,.0722])>.5 else "white")
    return im

def attention():
    x = torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
    wq = nn.Parameter(torch.eye(2))
    q, k = x @ wq, x
    v = torch.tensor([[1.,-1.],[3.,2.],[5.,4.]])
    scores = q @ k.T
    a = torch.softmax(scores, dim=-1)
    o = a @ v
    gamma = nn.Parameter(torch.tensor(0.))
    y = x + gamma * o
    (y.square().sum()).backward()
    assert torch.allclose(a.sum(-1), torch.ones(3))
    assert torch.allclose(y, x)
    assert wq.grad.abs().sum().item() == 0 and gamma.grad.item() != 0
    fig, axs = plt.subplots(1, 3, figsize=(11,3.4), layout="constrained")
    annotated(axs[0], scores.detach(), "Q K^T")
    annotated(axs[1], a.detach(), "Row softmax: each row sums to 1")
    annotated(axs[2], o.detach(), "A V")
    axs[1].set_xlabel("Source / key position")
    axs[1].set_ylabel("Destination / query position")
    save(fig, "attention.png")
    return {"x":x.tolist(),"v":v.tolist(),"scores":scores.detach().tolist(),
            "weights":a.detach().tolist(),"output":o.detach().tolist(),
            "gamma_zero_output":y.detach().tolist(),"gamma_gradient":gamma.grad.item(),
            "query_weight_gradient_at_gamma_zero":wq.grad.tolist(),
            "gamma_half_output":(x+.5*o.detach()).tolist(),
            "figure":"attention.png"}

def spectral_and_ttur():
    w = torch.tensor([[1.,2.],[3.,4.]])
    exact = torch.linalg.svdvals(w)[0]
    estimates = {}
    for count in [1,5,20]:
        v = torch.ones(2); v = v/v.norm()
        for _ in range(count):
            u = w @ v; u = u/u.norm()
            v = w.T @ u; v = v/v.norm()
        estimates[str(count)] = float(u @ w @ v)
    torch.manual_seed(2020)
    layer = spectral_norm(nn.Linear(2,2,bias=False), n_power_iterations=15)
    with torch.no_grad():
        layer.parametrizations.weight.original.copy_(w)
    for _ in range(3):
        layer(torch.ones(1,2))
    layer.eval()
    actual = layer.weight.detach()
    actual_sigma = float(torch.linalg.svdvals(actual)[0])
    assert abs(actual_sigma-1) < 1e-10
    g = nn.Parameter(torch.tensor(1.)); d = nn.Parameter(torch.tensor(1.))
    og = torch.optim.SGD([g], lr=.0001); od = torch.optim.SGD([d], lr=.0004)
    (2*g).backward(); (2*d).backward(); og.step(); od.step()
    return {"weight":w.tolist(),"exact_sigma":float(exact),"power_estimates":estimates,
            "normalized_weight":actual.tolist(),"normalized_sigma":actual_sigma,
            "sgd_same_gradient":2.,"g_after":g.item(),"d_after":d.item(),
            "sagan_paper":{"g_lr":.0001,"d_lr":.0004,"d_updates_per_g":1},
            "biggan_paper":{"g_lr":.00005,"d_lr":.0002,"d_updates_per_g":2}}

def scores():
    examples = {
        "confident_balanced": np.array([[.99,.01],[.01,.99]]),
        "confident_one_class": np.array([[.99,.01],[.99,.01]]),
        "uncertain_balanced": np.full((2,2),.5),
        "one_hot_balanced": np.array([[1.,0.],[0.,1.]])
    }
    values = {}
    for name,p in examples.items():
        py = p.mean(axis=0)
        term = np.zeros_like(p)
        nz = p>0
        term[nz] = (p*(np.log(np.maximum(p,1e-300))-np.log(py)))[nz]
        values[name] = float(np.exp(term.sum(axis=1).mean()))
    fid = (0.-1.)**2 + (math.sqrt(1.)-math.sqrt(4.))**2
    assert values["one_hot_balanced"] == 2 and fid == 2
    return {"classifier_probabilities":{k:v.tolist() for k,v in examples.items()},
            "inception_score":values,"fid_1d":{"real_mean":0,"real_variance":1,
            "generated_mean":1,"generated_variance":4,"value":fid}}

def truncation():
    rng = np.random.default_rng(2020)
    result, all_samples = {}, {}
    n = 20000
    for tau in [2.,1.,.5,.04]:
        samples = np.empty(n); remaining = np.arange(n); draws = 0
        while len(remaining):
            z = rng.standard_normal(len(remaining)); draws += len(z)
            ok = np.abs(z)<=tau
            samples[remaining[ok]] = z[ok]
            remaining = remaining[~ok]
        accept = math.erf(tau/math.sqrt(2))
        phi = math.exp(-tau*tau/2)/math.sqrt(2*math.pi)
        theory = 1 - 2*tau*phi/accept
        clipped = np.clip(rng.standard_normal(n), -tau, tau)
        result[str(tau)] = {"n":n,"normal_draws":draws,
            "acceptance_observed":n/draws,"acceptance_theory":accept,
            "variance_observed":float(samples.var()),"variance_theory":theory,
            "rejection_endpoint_fraction":float((np.abs(samples)==tau).mean()),
            "clamp_endpoint_fraction":float((np.abs(clipped)==tau).mean()),
            "clamp_endpoint_fraction_theory":1-accept}
        all_samples[tau] = samples
        assert np.abs(samples).max()<=tau
    fig, axs = plt.subplots(2,2,figsize=(10,6.5),layout="constrained")
    for ax,tau in zip(axs.flat, [2.,1.,.5,.04]):
        ax.hist(all_samples[tau], bins=40, density=True, color="#2d86b6", alpha=.8)
        grid=np.linspace(-tau,tau,300)
        density=np.exp(-grid**2/2)/math.sqrt(2*math.pi)/result[str(tau)]["acceptance_theory"]
        ax.plot(grid,density,color="#b14937",lw=2)
        ax.set_title(f"Reject-and-resample: tau = {tau:g}")
        ax.set_xlabel("Latent coordinate z"); ax.set_ylabel("Density")
    save(fig,"truncation.png")
    return {"thresholds":result,"figure":"truncation.png",
            "operation":"Each out-of-range coordinate is redrawn; the generator parameters stay fixed."}

def orthogonal_and_shared():
    a = torch.diag(torch.tensor([2.,3.]))
    b = torch.tensor([[1.,1.],[0.,1.]])
    out={}
    for name,w in [("orthogonal_nonunit",a),("correlated",b)]:
        gram=w.T@w
        off=gram*(1-torch.eye(2))
        out[name]={"w":w.tolist(),"gram":gram.tolist(),
                   "off_diagonal_penalty":float(off.square().sum()),
                   "full_orthonormal_penalty":float((gram-torch.eye(2)).square().sum())}
    assert out["orthogonal_nonunit"]["off_diagonal_penalty"]==0
    assert out["orthogonal_nonunit"]["full_orthonormal_penalty"]==73
    out["shared_embedding_example"]={"classes":1000,"width":128,"blocks":6,
        "separate_embedding_parameters":1000*128*6,
        "shared_embedding_parameters":1000*128,
        "scope":"Embedding tables only. Each block keeps its own affine projection."}
    return out

def singan():
    windows=[150,100,50,20]
    patch_counts={str(k):(200-k+1)**2 for k in windows}
    rf=[1+2*i for i in range(6)]
    coarse=nn.Parameter(torch.tensor(.5)); fine=nn.Parameter(torch.tensor(.2))
    optim=torch.optim.SGD([fine],lr=.1)
    noise=torch.tensor([[.2,-.1],[.3,0.]])
    base=(coarse*1.2).detach().expand(2,2)
    generated=base+fine*(base+noise)
    target=torch.full((2,2),.9)
    loss=(generated-target).square().mean()
    before={"coarse":coarse.item(),"fine":fine.item()}
    loss.backward()
    grad=fine.grad.item()
    optim.step()
    assert coarse.grad is None and coarse.item()==before["coarse"]
    widths=[200/(4/3)**i for i in range(8)]
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    axs[0].bar([str(k) for k in windows],list(patch_counts.values()),color="#2d86b6")
    axs[0].set_xlabel("Patch side, in a 200 x 200 image")
    axs[0].set_ylabel("Stride-1 patch positions")
    axs[1].plot(range(8),[11/w for w in widths],"o-",color="#b14937")
    axs[1].set_xlabel("Scale n: larger n is coarser")
    axs[1].set_ylabel("11-pixel field / image width")
    save(fig,"singan_scales.png")
    return {"patch_counts":patch_counts,"receptive_field_after_layers":rf,
            "coarse_to_fine_example":{"before":before,"base":base.tolist(),
             "noise":noise.tolist(),"generated":generated.detach().tolist(),
             "target":target.tolist(),"mse":loss.item(),"fine_gradient":grad,
             "coarse_gradient":None,"after":{"coarse":coarse.item(),"fine":fine.item()}},
            "scale_widths_ideal":widths,"field_fractions":[11/w for w in widths],
            "figure":"singan_scales.png"}

def normalization():
    x=torch.arange(32.).reshape(2,4,2,2)
    def norm(v,dims):
        return (v-v.mean(dims,keepdim=True))/torch.sqrt(v.var(dims,unbiased=False,keepdim=True)+1e-5)
    bn=norm(x,(0,2,3)); ln=norm(x,(1,2,3)); ins=norm(x,(2,3))
    gn=norm(x.reshape(2,2,2,2,2),(2,3,4)).reshape_as(x)
    constant=torch.tensor([3.,9.]).reshape(2,1,1,1).expand(2,1,2,2)
    plain=norm(constant,(2,3))
    spatial_beta=torch.tensor([2.,-1.]).reshape(2,1,1,1).expand_as(constant)
    recovered=2*plain+spatial_beta
    assert plain.abs().max()==0 and not torch.equal(recovered[0],recovered[1])
    return {"input":x.tolist(),"bn":bn.tolist(),"ln":ln.tolist(),"in":ins.tolist(),"gn_two_groups":gn.tolist(),
            "axes":{"bn":[0,2,3],"ln":[1,2,3],"in":[2,3],"gn":"N,G,C/G,H,W then reduce C/G,H,W"},
            "constant_input_values":[3,9],"constant_after_in":plain.tolist(),
            "conditional_beta":[2,-1],"conditional_output":recovered.tolist()}

def spade():
    h=np.array([[1.,2.],[3.,4.]])
    mask=np.array([[0,0],[1,1]])
    mean=float(h.mean()); var=float(h.var())
    normalized=(h-mean)/math.sqrt(var)  # positive variance; exact hand calculation
    gamma=np.where(mask==0,1.,2.); beta=np.where(mask==0,0.,10.)
    output=gamma*normalized+beta
    arrays=[h,normalized,mask,gamma,beta,output]
    titles=["Activation h","(h - 2.5) / sqrt(1.25)","Semantic mask","Scale gamma(mask)","Bias beta(mask)","SPADE output"]
    fig,axs=plt.subplots(2,3,figsize=(10,6),layout="constrained")
    for ax,a,title in zip(axs.flat,arrays,titles):
        annotated(ax,a,title,cmap="cividis")
    save(fig,"spade.png")
    return {"h":h.tolist(),"mask":mask.tolist(),"mean":mean,"variance":var,
            "normalized":normalized.tolist(),"gamma":gamma.tolist(),"beta":beta.tolist(),
            "output":output.tolist(),"figure":"spade.png",
            "epsilon_note":"Hand example has variance1.25; production code adds epsilon under sqrt."}

def vae():
    mu=torch.tensor([1.,-.5]); variance=torch.tensor([.25,4.]); eps=torch.tensor([.2,-1.])
    z=mu+variance.sqrt()*eps
    kl=.5*(mu.square()+variance-variance.log()-1).sum()
    assert abs(kl.item()-1.75)<1e-12
    return {"mu":mu.tolist(),"variance":variance.tolist(),"epsilon":eps.tolist(),"z":z.tolist(),
            "kl":kl.item(),"weighted_kl_at_005":.05*kl.item(),
            "generator_spatial_sizes_in_slide60":[4*2**k for k in range(8)],
            "encoder_256_input_after_6_stride2":[256//(2**k) for k in range(7)],
            "encoder_flatten_features":512*4*4}

def ganilla():
    a=np.array([1.,2.]); b=np.array([-1.,3.])
    top=np.array([[1.,2.],[3.,4.]])
    up=top.repeat(2,axis=0).repeat(2,axis=1)
    lateral=np.array([[0,10,10,0],[0,10,10,0],[0,10,10,0],[0,10,10,0.]])
    merged=up+lateral
    fig,axs=plt.subplots(2,2,figsize=(8,6),layout="constrained")
    for ax,x,title in zip(axs.flat,[top,up,lateral,merged],["Coarse feature","Nearest upsample","Projected lateral feature","FPN addition"]):
        annotated(ax,x,title,fmt=".0f",cmap="viridis")
    save(fig,"ganilla_fpn.png")
    return {"branch_a":a.tolist(),"branch_b":b.tolist(),
            "addition":(a+b).tolist(),"concatenation":np.concatenate([a,b]).tolist(),
            "coarse":top.tolist(),"upsampled":up.tolist(),"lateral":lateral.tolist(),"merged":merged.tolist(),
            "paper_model_table":{"CartoonGAN":{"parameters_m":11.1,"seconds_per_epoch":1400},
                "CycleGAN":{"parameters_m":11.4,"seconds_per_epoch":1347},
                "DualGAN":{"parameters_m":54.1,"seconds_per_epoch":710},
                "GANILLA":{"parameters_m":7.2,"seconds_per_epoch":887}},
            "content_score":20.,"style_score":84.5,"arithmetic_mean":(20+84.5)/2,
            "paper_reported_mean":52.2,"figure":"ganilla_fpn.png"}

def nice():
    initial={"ex":.8,"ey":1.1,"cx":.7,"cy":.6,"gxy":.9,"gyx":1.2}
    p={k:nn.Parameter(torch.tensor(v)) for k,v in initial.items()}
    x=torch.tensor([-1.,.5,1.5]); y=torch.tensor([-.7,.2,1.2])
    dnames=["ex","ey","cx","cy"]; gnames=["gxy","gyx"]
    od=torch.optim.SGD([p[k] for k in dnames],lr=.01)
    og=torch.optim.SGD([p[k] for k in gnames],lr=.01)
    def snap(): return {k:v.item() for k,v in p.items()}
    def mse(a,b): return (a-b).square().mean()
    fake_y=(p["gxy"]*p["ex"]*x).detach()
    fake_x=(p["gyx"]*p["ey"]*y).detach()
    ld=mse(p["cx"]*p["ex"]*x,1)+mse(p["cx"]*p["ex"]*fake_x,0)
    ld=ld+mse(p["cy"]*p["ey"]*y,1)+mse(p["cy"]*p["ey"]*fake_y,0)
    od.zero_grad(); ld.backward(); od.step()
    after_d=snap()
    assert all(after_d[k]==initial[k] for k in gnames)
    assert all(after_d[k]!=initial[k] for k in dnames)
    od.zero_grad(set_to_none=True)
    for k in dnames: p[k].requires_grad_(False)
    fx=p["gyx"]*p["ey"]*y; fy=p["gxy"]*p["ex"]*x
    adv=mse(p["cx"]*p["ex"]*fx,1)+mse(p["cy"]*p["ey"]*fy,1)
    cycle=(p["gyx"]*p["ey"]*fy-x).abs().mean()+(p["gxy"]*p["ex"]*fx-y).abs().mean()
    recon=(p["gyx"]*p["ex"]*x-x).abs().mean()+(p["gxy"]*p["ey"]*y-y).abs().mean()
    lg=adv+10*cycle+10*recon
    og.zero_grad(); lg.backward()
    grads={k:p[k].grad.item() for k in gnames}
    og.step(); after_g=snap()
    assert all(after_g[k]==after_d[k] for k in dnames)
    assert all(after_g[k]!=after_d[k] for k in gnames)
    def cycle_grad(cut):
        g1=nn.Parameter(torch.tensor(.9)); g2=nn.Parameter(torch.tensor(1.2))
        h=.8*g1
        if cut:
            with torch.no_grad(): encoded=1.1*h
        else: encoded=1.1*h
        loss=(g2*encoded-1).square()
        loss.backward()
        return {"loss":loss.item(),"first_generator_gradient":None if g1.grad is None else g1.grad.item(),
                "second_generator_gradient":g2.grad.item()}
    full=cycle_grad(False); cut=cycle_grad(True)
    assert full["first_generator_gradient"]!=0 and cut["first_generator_gradient"] is None
    names=list(initial); delta_d=[after_d[k]-initial[k] for k in names]
    delta_g=[after_g[k]-after_d[k] for k in names]
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,delta,title in zip(axs,[delta_d,delta_g],["D step: update E and classifier","G step: update two generators"]):
        ax.bar(names,delta,color=["#2d86b6"]*4+["#b14937"]*2)
        ax.axhline(0,color="black",lw=.7); ax.set_title(title); ax.set_ylabel("Parameter change")
    save(fig,"nice_updates.png")
    return {"initial":initial,"after_d":after_d,"after_g":after_g,"d_loss":ld.item(),
            "g_losses":{"adversarial":adv.item(),"cycle":cycle.item(),"reconstruction":recon.item(),"total":lg.item()},
            "g_gradients":grads,"cycle_with_frozen_encoder":full,"cycle_with_no_grad_encoder":cut,
            "figure":"nice_updates.png","model":"Six scalar parameters; values show optimizer ownership and gradient paths."}

EXPERIMENTS = [
    ("attention",attention),("spectral_and_ttur",spectral_and_ttur),("scores",scores),
    ("truncation",truncation),("orthogonal_and_shared",orthogonal_and_shared),
    ("singan",singan),("normalization",normalization),("spade",spade),
    ("vae",vae),("ganilla",ganilla),("nice",nice)
]

def run_all():
    report={"runtime":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
                       "threads":torch.get_num_threads(),"device":"cpu"},
            "scope":"Small numerical mechanisms accompanying the six original GAN papers.",
            "experiments":{}}
    for name,fn in EXPERIMENTS:
        report["experiments"][name]=fn()
    (OUT/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return report

if __name__=="__main__":
    report=run_all()
    print(json.dumps({"experiments":list(report["experiments"]),"figures":sorted(p.name for p in FIG.glob("*.png")),
                      "results":str(OUT/"results.json"),"runtime":report["runtime"]},ensure_ascii=False))
