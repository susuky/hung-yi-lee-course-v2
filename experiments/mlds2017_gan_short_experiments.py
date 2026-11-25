"""MLDS 2017: executable mechanisms for anime translation and GAN evaluation."""
from pathlib import Path
import json, math, time, platform
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

OUT=Path(__file__).resolve().parent/"mlds2017-gan-short-results"
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
plt.rcParams.update({"font.size":10,"figure.dpi":130})
COLORS=["#164c65","#e58c35","#6c9585","#b65364"]

def save_fig(fig,name):
    fig.tight_layout();fig.savefig(OUT/name,dpi=160,bbox_inches="tight");plt.close(fig)
    return name

def anime_inverse_and_adapt():
    torch.manual_seed(2017)
    w=torch.tensor([[1.,0.],[0.,1.],[.7,.2],[-.3,.8]])
    generator=nn.Linear(2,4,bias=False)
    with torch.no_grad():generator.weight.copy_(w)
    generator.requires_grad_(False)
    inverse=nn.Sequential(nn.Linear(4,24),nn.Tanh(),nn.Linear(24,2))
    opt=torch.optim.Adam(inverse.parameters(),lr=.015)
    fixed_z=torch.rand(512,2)*2-1
    history=[]
    for step in range(500):
        z=torch.rand(128,2)*2-1
        with torch.no_grad():features=generator(z)
        loss=(inverse(features)-z).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if step%10==0:
            with torch.no_grad():history.append([step,float((inverse(generator(fixed_z))-fixed_z).square().mean())])
    with torch.no_grad():
        final_mse=float((inverse(generator(fixed_z))-fixed_z).square().mean())
    # An independently fixed classifier reads two semantic attributes from G's feature space.
    classifier=nn.Linear(4,2,bias=False)
    with torch.no_grad():classifier.weight.copy_(4*torch.linalg.pinv(w))
    classifier.requires_grad_(False)
    generator.eval();classifier.eval()
    # The photo-domain encoding reverses attribute 1. Labels still refer to the original attributes.
    labels=(fixed_z>0).float()
    source_z=fixed_z.clone();source_z[:,0]*=-1
    with torch.no_grad():source=generator(source_z)
    train_z=torch.rand(512,2)*2-1
    train_labels=(train_z>0).float()
    train_source_z=train_z.clone();train_source_z[:,0]*=-1
    with torch.no_grad():train_source=generator(train_source_z)
    before_params=[p.detach().clone() for p in generator.parameters()]+[p.detach().clone() for p in classifier.parameters()]
    def accuracy():
        with torch.no_grad():
            scores=classifier(generator(inverse(source)))
            return float(((scores>0)==labels.bool()).float().mean()),float(((scores[:,0]>0)==labels[:,0].bool()).float().mean())
    before=accuracy()
    opt=torch.optim.Adam(inverse.parameters(),lr=.004)
    first_gradient=None;adapt=[]
    for step in range(400):
        logits=classifier(generator(inverse(train_source)))
        loss=nn.functional.binary_cross_entropy_with_logits(logits,train_labels)
        opt.zero_grad();loss.backward()
        if step==0:first_gradient=float(torch.sqrt(sum(p.grad.square().sum() for p in inverse.parameters())))
        opt.step()
        if step%10==0:adapt.append([step,float(loss.detach()),*accuracy()])
    after=accuracy()
    after_params=list(generator.parameters())+list(classifier.parameters())
    max_change=max(float((a-b).abs().max()) for a,b in zip(before_params,after_params))
    fig,axes=plt.subplots(1,2,figsize=(9,3.4))
    axes[0].semilogy(np.array(history)[:,0],np.array(history)[:,1],color=COLORS[0])
    axes[0].set(xlabel="Vectorizer updates",ylabel="Held-out latent MSE",title="Fixed G: learn V(G(z)) = z")
    axes[1].plot(np.array(adapt)[:,0],np.array(adapt)[:,3],color=COLORS[1])
    axes[1].axhline(before[1],color="gray",ls="--")
    axes[1].set(xlabel="Attribute updates to V",ylabel="Attribute 1 accuracy",ylim=(-.03,1.03),title="Fixed G and C: adapt the shifted input")
    plot=save_fig(fig,"anime-inverse-adaptation.png")
    return {"definition":"Two latent coordinates and four image features form a small, fixed linear generator. G is supplied; this experiment trains V, not a DCGAN.","latent_dim":2,"feature_dim":4,"adapt_train_count":512,"adapt_test_count":512,"heldout_latent_mse":final_mse,"attributes_accuracy_before":before[0],"attribute1_accuracy_before":before[1],"attributes_accuracy_after":after[0],"attribute1_accuracy_after":after[1],"first_vectorizer_grad_norm":first_gradient,"fixed_G_C_max_parameter_change":max_change,"inverse_history":history,"adapt_history":adapt,"plot":plot}

def anime_ambiguity():
    y=torch.tensor([-1.,1.])
    target=(y>0).float()
    faithful_logits=4*y
    swapped_images=-y
    cooperating_logits=-4*swapped_images
    fixed_classifier_logits=4*swapped_images
    ce=lambda a:float(nn.functional.binary_cross_entropy_with_logits(a,target))
    # Identity can be transmitted through an arbitrary wide representation.
    z=torch.tensor([[.2,-.7],[-.5,.4]])
    g_art=torch.tensor([[1.,0.],[0.,1.],[.7,.2],[-.3,.8]])
    g_wire=torch.tensor([[1.,0.],[0.,1.],[0.,0.],[0.,0.]])
    v_wire=torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.]])
    recon=z@g_wire.T@v_wire.T
    # Reproduce only the gradient-clearing order relevant to the original V update.
    v=nn.Parameter(torch.tensor(1.));g=nn.Parameter(torch.tensor(2.));c=nn.Parameter(torch.tensor(3.))
    attr=.5*(c*g*v).square();attr.backward()
    attr_grad=float(v.grad);v.grad=None
    latent=.5*(v*g.detach()-1).square();latent.backward()
    used_grad=float(v.grad)
    return {"faithful_attribute_bce":ce(faithful_logits),"swapped_and_cooperating_bce":ce(cooperating_logits),"swapped_with_fixed_classifier_bce":ce(fixed_classifier_logits),"swapped_semantics_accuracy":float(((swapped_images>0)==target.bool()).float().mean()),"wire_reconstruction_mse":float((recon-z).square().mean()),"wire_difference_from_pretrained_generator_mse":float((z@g_wire.T-z@g_art.T).square().mean()),"gradient_order":{"attribute_gradient_v":attr_grad,"gradient_after_zero_then_latent_backward":used_grad,"v_after_SGD_lr_point1":1-.1*used_grad}}

def lse(a,axis=-1):
    m=a.max(axis=axis,keepdims=True)
    return (m+np.log(np.exp(a-m).sum(axis=axis,keepdims=True))).squeeze(axis)

def log_normal(x,mean=0.):
    return -.5*((x-mean)**2).sum(axis=1)-.5*x.shape[1]*math.log(2*math.pi)

def mixture_experiment():
    rng=np.random.default_rng(2017)
    x=rng.normal(size=(2000,64))
    lp=log_normal(x);lr=log_normal(x,8.)
    rows=[]
    for alpha in [1.,.5,.1,.01,.001]:
        lm=lp if alpha==1 else np.logaddexp(math.log(alpha)+lp,math.log1p(-alpha)+lr)
        rows.append({"good_sample_fraction":alpha,"bad_sample_fraction":1-alpha,"mean_loglik":float(lm.mean()),"loglik_drop":float((lp-lm).mean()),"drop_bound":-math.log(alpha),"drop_per_coordinate":float((lp-lm).mean()/64)})
    fig,ax=plt.subplots(figsize=(6.5,3.6))
    al=np.array([r["good_sample_fraction"] for r in rows])
    ax.plot(1-al,[r["loglik_drop"] for r in rows],"o-",color=COLORS[0],label="Total loss in log-likelihood")
    ax.plot(1-al,[r["drop_per_coordinate"] for r in rows],"s-",color=COLORS[1],label="Loss per coordinate (64D)")
    ax.set(xlabel="Fraction of samples from the bad component",ylabel="Nats",title="A 99% bad sampler can lose just log(100) nats")
    ax.legend(fontsize=8)
    return {"good_distribution":"N(0,I64)","bad_distribution":"N(8*ones,I64)","heldout_samples":2000,"rows":rows,"plot":save_fig(fig,"mixture-loglik.png")}

def kde_logpdf(query,samples,h):
    dist=(query*query).sum(1)[:,None]+(samples*samples).sum(1)[None,:]-2*query@samples.T
    dist=np.maximum(dist,0.)
    kernels=-dist/(2*h*h)-query.shape[1]*math.log(h*math.sqrt(2*math.pi))
    return lse(kernels)-math.log(len(samples))

def kde_experiment():
    rng=np.random.default_rng(20260505)
    rows=[]
    for d in [1,16,64]:
        samples=rng.normal(size=(5000,d))
        validation=rng.normal(size=(200,d));test=rng.normal(size=(300,d))
        truth=float(log_normal(test).mean())
        for n in [20,100,1000,5000]:
            scores=[(float(kde_logpdf(validation,samples[:n],h).mean()),h) for h in [.15,.25,.4,.6,.9,1.3,1.8]]
            _,h=max(scores)
            estimate=float(kde_logpdf(test,samples[:n],h).mean())
            rows.append({"dimension":d,"sample_count":n,"bandwidth_selected_on_validation":h,"true_test_loglik":truth,"kde_test_loglik":estimate,"gap_per_dimension":(truth-estimate)/d})
    fig,ax=plt.subplots(figsize=(6.5,3.5))
    for i,d in enumerate([1,16,64]):
        subset=[r for r in rows if r["dimension"]==d]
        ax.semilogx([r["sample_count"] for r in subset],[r["gap_per_dimension"] for r in subset],"o-",label=f"{d} dimension" if d==1 else f"{d} dimensions",color=COLORS[i])
    ax.axhline(0,color="gray",lw=1);ax.set(xlabel="Samples used by KDE",ylabel="True minus KDE log-likelihood / dimension",title="Sampling density gets harder as dimension rises")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.28),ncol=3)
    return {"generator":"Standard Gaussian with known exact density","validation_count":200,"heldout_count":300,"rows":rows,"plot":save_fig(fig,"kde-dimension.png")}

def entropy(p,axis=-1):
    term=np.zeros_like(p,dtype=float)
    np.log(p,out=term,where=p>0)
    return -(p*term).sum(axis=axis)

def inception_experiment():
    predictions={
        "confident_balanced":np.eye(3),
        "confident_one_class":np.tile([1.,0.,0.],(3,1)),
        "uncertain_uniform":np.ones((3,3))/3,
        "soft_balanced":np.array([[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]]),
        "confident_imbalanced":np.array([[1.,0.,0.]]*3+[[0.,1.,0.]])
    }
    rows={}
    for name,p in predictions.items():
        marginal=p.mean(0);hc=float(entropy(p).mean());hm=float(entropy(marginal))
        log_score=hm-hc
        rows[name]={"probabilities":p.tolist(),"marginal":marginal.tolist(),"mean_conditional_entropy":hc,"marginal_entropy":hm,"log_IS":log_score,"IS":math.exp(log_score)}
    # Repeating the same three images preserves all class probabilities and hence the score.
    p=np.tile(np.eye(3),(100,1))
    repeated=math.exp(float(entropy(p.mean(0))-entropy(p).mean()))
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    names=list(rows)
    axes[0].bar(np.arange(len(names))-.18,[rows[n]["marginal_entropy"] for n in names],.36,label="Marginal entropy",color=COLORS[0])
    axes[0].bar(np.arange(len(names))+.18,[rows[n]["mean_conditional_entropy"] for n in names],.36,label="Mean conditional entropy",color=COLORS[1])
    labels=["clear\nbalanced","one\nclass","uniform\nuncertain","soft\nbalanced","clear\nimbalanced"]
    axes[0].set_xticks(range(len(names)),labels);axes[0].set_ylabel("Nats");axes[0].legend(fontsize=8,loc="upper center",bbox_to_anchor=(.5,1.24),ncol=2)
    axes[1].bar(range(len(names)),[rows[n]["IS"] for n in names],color=COLORS[2])
    axes[1].set_xticks(range(len(names)),labels);axes[1].set_ylabel("Inception Score");axes[1].set_ylim(0,3.3)
    return {"classes":3,"cases":rows,"repeated_three_images_count":300,"repeated_three_images_IS":repeated,"plot":save_fig(fig,"inception-entropy.png")}

def shift_image(x,amount):
    out=np.zeros_like(x)
    if amount==0:return x.copy()
    out[amount:,amount:]=x[:-amount,:-amount]
    return out

def nearest_neighbor_experiment():
    digits=load_digits()
    images=np.pad(digits.images/16.,((0,0),(4,4),(4,4)))
    flat=images.reshape(len(images),-1)
    chosen=None
    for index in range(len(images)):
        queries=[shift_image(images[index],s) for s in [0,1,2]]
        distances=[np.linalg.norm(flat-q.ravel(),axis=1) for q in queries]
        nearest=[int(d.argmin()) for d in distances]
        if nearest[0]==index and nearest[1]!=index and digits.target[nearest[2]]!=digits.target[index]:
            chosen=index;break
    fig,axes=plt.subplots(3,3,figsize=(6.7,6.5))
    rows=[]
    for s in [0,1,2]:
        q=shift_image(images[chosen],s)
        d=np.linalg.norm(flat-q.ravel(),axis=1);nn_idx=int(d.argmin())
        for col,(a,title) in enumerate([(images[chosen],f"Stored original: {digits.target[chosen]}"),(q,f"Shift down/right by {s}"),(images[nn_idx],f"Pixel nearest: {digits.target[nn_idx]}")]):
            axes[s,col].imshow(a,cmap="gray",vmin=0,vmax=1);axes[s,col].set_title(title,fontsize=9);axes[s,col].axis("off")
        rows.append({"shift":s,"nearest_index":nn_idx,"nearest_label":int(digits.target[nn_idx]),"distance_to_original":float(d[chosen]),"nearest_distance":float(d[nn_idx])})
    return {"dataset":"sklearn bundled 8x8 handwritten digits padded by 4 pixels on every side to 16x16, retaining the full digit after shifts; separate from the lecture CIFAR10 example","dataset_count":len(images),"original_index":chosen,"original_label":int(digits.target[chosen]),"rows":rows,"plot":save_fig(fig,"nearest-shift.png")}

def missing_mode_experiment():
    p=np.array([.45,.45,.10]);q=np.array([.50,.50,0.])
    d=p/(p+q)
    fig,axes=plt.subplots(1,2,figsize=(8,3.3))
    idx=np.arange(3)
    axes[0].bar(idx-.18,p,.36,label="Real",color=COLORS[0]);axes[0].bar(idx+.18,q,.36,label="Generated",color=COLORS[1]);axes[0].set_xticks(idx,["A","B","Hat"]);axes[0].set_ylabel("Probability mass");axes[0].legend(loc="upper center",bbox_to_anchor=(.5,1.22),ncol=2)
    axes[1].bar(idx,d,color=COLORS[2]);axes[1].set_xticks(idx,["A","B","Hat"]);axes[1].set(ylabel="P(real | category), equal class priors",ylim=(0,1.08))
    return {"real_probability":p.tolist(),"generated_probability":q.tolist(),"optimal_real_discriminator":d.tolist(),"missing_real_mass":.1,"zero_hat_in_20_real_samples":.9**20,"zero_hat_in_100_real_samples":.9**100,"plot":save_fig(fig,"missing-mode.png")}

def main():
    started=time.perf_counter()
    results={"environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__},"anime_inverse":anime_inverse_and_adapt(),"anime_ambiguity":anime_ambiguity(),"mixture":mixture_experiment(),"kde":kde_experiment(),"inception":inception_experiment(),"nearest_neighbor":nearest_neighbor_experiment(),"missing_mode":missing_mode_experiment()}
    results["elapsed_seconds"]=time.perf_counter()-started
    (OUT/"results.json").write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in results.items() if k not in ["kde","inception"]},ensure_ascii=False,indent=2))
    print("Saved",OUT/"results.json")
    return results

if __name__=="__main__":main()
