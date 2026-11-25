"""2019 Explainable ML: reproducible CPU teaching experiments.
Run: python experiments/explainable_ml_2019.py
Source lecture: https://www.youtube.com/watch?v=lnjrn3bF9lA
The small datasets and experiments here were created for the companion notes.
"""
from pathlib import Path
import json, platform, random
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/explainable-ml-2019"
FIG = ROOT / "assets/experiments/explainable-ml-2019"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
SEED = 2026
torch.set_num_threads(2)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def savefig(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def shapes(n, mode, seed):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    rng.shuffle(y)
    images, foreground = [], []
    for label in y:
        bg = .15 if label == 0 else .75
        if mode == "swapped": bg = .9 - bg
        elif mode == "neutral": bg = .45
        elif mode == "balanced": bg = rng.choice([.15, .75])
        image = np.full((16, 16), bg, dtype=np.float32)
        mask = np.zeros((16, 16), dtype=bool)
        cy, cx = rng.integers(6, 10, size=2)
        if label == 0: mask[cy-4:cy+5, cx-1:cx+2] = True
        else: mask[cy-1:cy+2, cx-4:cx+5] = True
        image[mask] = 1.
        image += rng.normal(0, .015, image.shape).astype(np.float32)
        images.append(np.clip(image, 0, 1))
        foreground.append(mask)
    return torch.tensor(np.stack(images)).flatten(1), torch.tensor(y), np.stack(foreground)

class ShapeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256,32), nn.ReLU(), nn.Linear(32,2))
    def forward(self,x): return self.net(x)

def fit_classifier(model, x, y, steps, lr, seed):
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        index = torch.randint(len(x), (128,), generator=rng)
        loss = F.cross_entropy(model(x[index]), y[index])
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return float(loss.detach())

def integrated_gradients(model, x, baseline, target, steps=1024):
    alpha = (torch.arange(steps,dtype=x.dtype)+.5)/steps
    path = baseline[None] + alpha[:,None] * (x-baseline)[None]
    path.requires_grad_(True)
    scores = model(path)[:, target]
    grad = torch.autograd.grad(scores.sum(), path)[0]
    attribution = (x-baseline)*grad.mean(0)
    with torch.no_grad():
        difference = model(x[None])[0,target]-model(baseline[None])[0,target]
    return attribution.detach().numpy(), float(difference), float(attribution.sum()-difference)

def weighted_ridge(z, y, weight, alpha=.01):
    design = np.column_stack([np.ones(len(z)),z])
    penalty = np.eye(design.shape[1])*alpha
    penalty[0,0] = 0
    beta = np.linalg.solve(design.T@(weight[:,None]*design)+penalty, design.T@(weight*y))
    return beta

def weighted_metrics(actual, estimate, weight):
    mse = np.average((actual-estimate)**2,weights=weight)
    var = np.average((actual-np.average(actual,weights=weight))**2,weights=weight)
    return {"weighted_rmse":float(np.sqrt(mse)), "weighted_r2":float(1-mse/var)}

def shortcut_lab():
    seed_all()
    models, metrics = {}, {}
    tests = {m:shapes(512,m,SEED+11) for m in ["same","neutral","swapped"]}
    train_sets = {}
    for mode in ["same","balanced"]:
        seed_all()
        x,y,_ = shapes(1024,mode,SEED)
        train_sets[mode] = (x,y)
        model = ShapeNet()
        final_loss = fit_classifier(model,x,y,180,.003,SEED)
        row = {"final_train_minibatch_loss":final_loss}
        with torch.no_grad():
            row["train_accuracy"] = float((model(x).argmax(1)==y).float().mean())
            for m,(tx,ty,_) in tests.items():
                row[m+"_accuracy"] = float((model(tx).argmax(1)==ty).float().mean())
        models[mode] = model; metrics[mode] = row
        torch.save(model.state_dict(),OUT/("shape-"+mode+".pt"))
    x,y,masks = tests["same"]
    selected = int((y==0).nonzero()[0])
    image = x[selected]
    foreground = masks[selected].reshape(-1)
    fig,axs = plt.subplots(2,5,figsize=(13,5))
    attributions = {}
    for row,mode in enumerate(["same","balanced"]):
        model = models[mode]
        inp = image.clone().requires_grad_(True)
        logit = model(inp[None])[0,0]
        grad = torch.autograd.grad(logit,inp)[0].detach().numpy()
        inp2 = image.clone().requires_grad_(True)
        prob = model(inp2[None]).softmax(1)[0,0]
        pgrad = torch.autograd.grad(prob,inp2)[0].detach().numpy()
        ig,diff,residual = integrated_gradients(model,image,torch.full_like(image,.5),0)
        with torch.no_grad(): original_prob = float(model(image[None]).softmax(1)[0,0])
        occlusion = np.zeros((7,7))
        for iy,yy in enumerate(range(0,13,2)):
            for ix,xx in enumerate(range(0,13,2)):
                masked = image.reshape(16,16).clone()
                masked[yy:yy+4,xx:xx+4] = .5
                with torch.no_grad(): masked_prob = float(model(masked.reshape(1,-1)).softmax(1)[0,0])
                occlusion[iy,ix] = original_prob-masked_prob
        axs[row,0].imshow(image.reshape(16,16),cmap="gray",vmin=0,vmax=1)
        axs[row,0].set_title(("Biased training" if mode=="same" else "Balanced training")+"\np(vertical)="+f"{original_prob:.4f}")
        axs[row,1].imshow(np.abs(grad).reshape(16,16),cmap="magma")
        axs[row,1].set_title("|gradient of logit|")
        vmax=max(np.max(np.abs(ig)),1e-8)
        axs[row,2].imshow(ig.reshape(16,16),cmap="coolwarm",vmin=-vmax,vmax=vmax)
        axs[row,2].set_title("IG of logit\nbaseline = 0.5")
        im=axs[row,3].imshow(occlusion,cmap="coolwarm",vmin=-max(abs(occlusion.min()),abs(occlusion.max()),1e-8),vmax=max(abs(occlusion.min()),abs(occlusion.max()),1e-8))
        axs[row,3].set_title("Occlusion: probability drop\n4 x 4 patch; stride 2")
        fig.colorbar(im,ax=axs[row,3],fraction=.045)
        vals=[metrics[mode][m+"_accuracy"] for m in ["same","neutral","swapped"]]
        axs[row,4].bar(["same","neutral","swapped"],vals,color=["#146e92","#5f8d4e","#a66c40"])
        axs[row,4].set_ylim(0,1.15);axs[row,4].set_title("Accuracy (512 images)");axs[row,4].tick_params(axis="x",labelsize=8,rotation=20)
        for k,v in enumerate(vals):axs[row,4].text(k,v+.02,f"{v:.1%}",ha="center",fontsize=9)
        for j in range(4):axs[row,j].set_xticks([]);axs[row,j].set_yticks([])
        attributions[mode]={"p_vertical":original_prob,"max_abs_probability_gradient":float(np.abs(pgrad).max()),
            "ig_sum":float(ig.sum()),"logit_difference":diff,"ig_residual":residual,
            "ig_foreground_sum":float(ig[foreground].sum()),"ig_background_sum":float(ig[~foreground].sum()),
            "max_probability_drop":float(occlusion.max()),"min_probability_drop":float(occlusion.min())}
    fig.tight_layout();savefig(fig,"background-and-attributions.png")
    return models,image,{"train_n":1024,"test_n":512,"steps":180,"metrics":metrics,"selected_test_index":selected,"attributions":attributions}

def lime_lab(model,image):
    rng=np.random.default_rng(SEED+22)
    # A fixed 4 x 4 grid gives 16 named regions. Each region covers 4 x 4 pixels.
    segment = np.repeat(np.repeat(np.arange(16).reshape(4,4),4,axis=0),4,axis=1)
    masks=rng.integers(0,2,(2560,16)).astype(float)
    masks[0]=1
    pixel_masks=masks[:,segment.reshape(-1)]
    perturbed=.5+pixel_masks*(image.numpy()[None]-.5)
    with torch.no_grad(): probs=model(torch.tensor(perturbed,dtype=torch.float32)).softmax(1)[:,0].numpy()
    distance=np.sqrt(np.mean((1-masks)**2,axis=1))
    weights=np.exp(-distance**2/.75**2)
    beta=weighted_ridge(masks[:2048],probs[:2048],weights[:2048])
    estimates=np.column_stack([np.ones(512),masks[2048:]])@beta
    eval_metrics=weighted_metrics(probs[2048:],estimates,weights[2048:])
    with torch.no_grad(): full_probability=float(model(image[None]).softmax(1)[0,0])
    fig,axs=plt.subplots(1,4,figsize=(13,3.3))
    axs[0].imshow(image.reshape(16,16),cmap="gray",vmin=0,vmax=1)
    for i in range(16):axs[0].text((i%4)*4+1.5,(i//4)*4+1.5,str(i),ha="center",va="center",color="#dc3b17",fontsize=9)
    axs[0].set_title("16 fixed regions")
    maxw=max(abs(beta[1:]).max(),1e-6)
    im=axs[1].imshow(beta[1:].reshape(4,4),cmap="coolwarm",vmin=-maxw,vmax=maxw)
    axs[1].set_title("LIME-style coefficients\npositive = supports vertical")
    fig.colorbar(im,ax=axs[1],fraction=.045)
    for k,index in enumerate([1,2]):
        axs[k+2].imshow(perturbed[index].reshape(16,16),cmap="gray",vmin=0,vmax=1)
        axs[k+2].set_title(f"Mask {index}: p(vertical)={probs[index]:.3f}")
    for ax in axs:ax.set_xticks([]);ax.set_yticks([])
    fig.tight_layout();savefig(fig,"lime-image.png")
    # Neighborhood width changes the weighted regression being fitted.
    xs=np.linspace(-4,6,2001);ys=np.sin(2*xs)+.2*xs;center=1.3
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(xs,ys,c="black",label="black box: sin(2x)+0.2x",lw=2)
    line=[]
    for sigma,color in zip([.15,.65,1.8],["#a44200","#18799a","#8d4085"]):
        weight=np.exp(-.5*((xs-center)/sigma)**2)
        b=weighted_ridge(xs[:,None],ys,weight,alpha=1e-10)
        extent=np.linspace(center-1.4*sigma,center+1.4*sigma,100)
        ax.plot(extent,b[0]+b[1]*extent,c=color,lw=2,label=f"width {sigma}; slope {b[1]:.3f}")
        line.append({"sigma":sigma,"intercept":float(b[0]),"slope":float(b[1])})
    ax.scatter([center],[np.sin(2*center)+.2*center],c="red",zorder=5)
    ax.set_xlim(-2,4);ax.set_ylim(-1.5,2);ax.set_xlabel("x");ax.set_ylabel("score");ax.legend()
    fig.tight_layout();savefig(fig,"lime-neighborhood.png")
    near_masks=(rng.random((2560,16)) < .9).astype(float)
    near_masks[0]=1
    near_pixels=near_masks[:,segment.reshape(-1)]
    near_images=.5+near_pixels*(image.numpy()[None]-.5)
    with torch.no_grad():
        near_probs=model(torch.tensor(near_images,dtype=torch.float32)).softmax(1)[:,0].numpy()
    near_distance=np.sqrt(np.mean((1-near_masks)**2,axis=1))
    near_weights=np.exp(-near_distance**2/.75**2)
    near_beta=weighted_ridge(near_masks[:2048],near_probs[:2048],near_weights[:2048])
    near_estimate=np.column_stack([np.ones(512),near_masks[2048:]])@near_beta
    near_result={"mask_retention_probability":.9,"surrogate_at_original":float(near_beta.sum()),
        "intercept":float(near_beta[0]),"coefficients":near_beta[1:].tolist(),
        "heldout":weighted_metrics(near_probs[2048:],near_estimate,near_weights[2048:])}
    return {"nearby_image":near_result,"image":{"mask_retention_probability":.5,"fit_n":2048,"evaluation_n":512,"fill":.5,"kernel_sigma":.75,"ridge_alpha":.01,
        "intercept":float(beta[0]),"coefficients":beta[1:].tolist(),"original_probability":full_probability,
        "surrogate_at_original":float(beta.sum()),"heldout":eval_metrics,
        "mask_examples":[{"mask":masks[i].astype(int).tolist(),"probability":float(probs[i])} for i in [1,2]]},
        "line":{"point":center,"derivative":float(2*np.cos(2*center)+.2),"fits":line}}

def saturation_lab():
    alpha=np.linspace(0,1,2001)
    f=sigmoid(12*alpha-6)
    gradient=12*f*(1-f)
    integral=float(np.trapezoid(gradient,alpha))
    return {"input":1.,"baseline":0.,"f_input":float(f[-1]),"f_baseline":float(f[0]),
            "gradient_at_input":float(gradient[-1]),"ig":integral,"score_difference":float(f[-1]-f[0]),
            "completeness_residual":float(integral-(f[-1]-f[0]))}

class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,10))
    def forward(self,x):return self.net(x)

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,12))
        self.decoder=nn.Sequential(nn.Linear(12,32),nn.ReLU(),nn.Linear(32,64),nn.Sigmoid())
    def forward(self,x):return self.decoder(self.encoder(x))

def activation_lab():
    seed_all()
    ds=load_digits()
    xtrain,xtest,ytrain,ytest=train_test_split(ds.data/16.,ds.target,test_size=.25,random_state=SEED,stratify=ds.target)
    xtrain=torch.tensor(xtrain,dtype=torch.float32);xtest=torch.tensor(xtest,dtype=torch.float32)
    ytrain=torch.tensor(ytrain);ytest=torch.tensor(ytest)
    classifier=DigitNet()
    fit_classifier(classifier,xtrain,ytrain,500,.003,SEED)
    ae=Autoencoder();opt=torch.optim.Adam(ae.parameters(),lr=.003)
    rng=torch.Generator().manual_seed(SEED+1)
    for _ in range(700):
        index=torch.randint(len(xtrain),(128,),generator=rng)
        loss=F.mse_loss(ae(xtrain[index]),xtrain[index])
        opt.zero_grad();loss.backward();opt.step()
    ae.eval()
    with torch.no_grad():
        accuracy=float((classifier(xtest).argmax(1)==ytest).float().mean())
        mse=float(F.mse_loss(ae(xtest),xtest))
        latents=ae.encoder(xtrain);mean=latents.mean(0);std=latents.std(0).clamp_min(.1)
    for parameter in list(classifier.parameters())+list(ae.parameters()):parameter.requires_grad_(False)
    labels=torch.arange(10)
    start=torch.rand((10,64),generator=torch.Generator().manual_seed(SEED+2))
    outputs,details=[],{}
    for mode in ["pixels","regularized","latent"]:
        variable=(torch.zeros((10,12)) if mode=="latent" else start.clone()).requires_grad_(True)
        opt=torch.optim.Adam([variable],lr=.05)
        for _ in range(300):
            images=ae.decoder(mean+std*variable) if mode=="latent" else variable
            probabilities=classifier(images).softmax(1)[torch.arange(10),labels]
            objective=classifier(images).log_softmax(1)[torch.arange(10),labels].mean()
            if mode=="regularized":
                grid=images.reshape(10,8,8)
                tv=(grid[:,1:]-grid[:,:-1]).abs().mean()+(grid[:,:,1:]-grid[:,:,:-1]).abs().mean()
                objective=objective-.12*images.abs().mean()-.08*tv
            elif mode=="latent":objective=objective-.01*variable.square().mean()
            opt.zero_grad();(-objective).backward();opt.step()
            if mode!="latent":
                with torch.no_grad():variable.clamp_(0,1)
        with torch.no_grad():
            images=ae.decoder(mean+std*variable) if mode=="latent" else variable
            prediction=classifier(images).softmax(1)
            chosen=prediction[torch.arange(10),labels]
            outputs.append(images.detach().numpy().reshape(10,8,8))
            details[mode]={"target_probabilities":chosen.tolist(),"predicted_classes":prediction.argmax(1).tolist()}
    fig,axs=plt.subplots(3,10,figsize=(14,4.6))
    names=["Pixel ascent","L1 + smoothness","Frozen AE decoder"]
    for row in range(3):
        for col in range(10):
            axs[row,col].imshow(outputs[row][col],cmap="gray",vmin=0,vmax=1)
            axs[row,col].set_xticks([]);axs[row,col].set_yticks([])
            axs[row,col].set_title(f"{col}: {details[['pixels','regularized','latent'][row]]['target_probabilities'][col]:.2f}",fontsize=9)
        axs[row,0].set_ylabel(names[row],fontsize=10)
    fig.suptitle("Optimize the input or latent code; both networks stay fixed",fontsize=12)
    fig.tight_layout();savefig(fig,"activation-maximization.png")
    torch.save({"classifier":classifier.state_dict(),"autoencoder":ae.state_dict(),"latent_mean":mean,"latent_std":std},OUT/"digits.pt")
    return {"dataset":"sklearn load_digits; 8 x 8; pixel / 16","train_n":len(xtrain),"test_n":len(xtest),
            "classifier_steps":500,"autoencoder_steps":700,"optimization_steps":300,"objective":"mean target log probability","pixel_l1_weight":.12,"pixel_tv_weight":.08,"latent_l2_weight":.01,"classifier_test_accuracy":accuracy,
            "autoencoder_test_mse":mse,"generation":details}

class CurveNet(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(2,12),nn.Tanh(),nn.Linear(12,1))
    def forward(self,x):return self.net(x).squeeze(1)

def tree_lab():
    seed_all()
    rng=np.random.default_rng(SEED+33)
    x=rng.random((1400,2)).astype(np.float32)
    true=(x[:,1] > 5*(x[:,0]-.5)**2+.4).astype(np.float32)
    trainx=torch.tensor(x[:1000]);trainy=torch.tensor(true[:1000])
    model=CurveNet();opt=torch.optim.Adam(model.parameters(),lr=.02)
    snapshots=[]
    for step in range(700):
        loss=F.binary_cross_entropy_with_logits(model(trainx),trainy)
        opt.zero_grad();loss.backward();opt.step()
        if step>=100 and step%10==0:snapshots.append(torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy().copy())
    with torch.no_grad(): black=(model(torch.tensor(x))>0).numpy().astype(int)
    rows=[];trees=[]
    for depth in [1,2,3,4,6,None]:
        tree=DecisionTreeClassifier(max_depth=depth,random_state=SEED)
        tree.fit(x[:1000],black[:1000])
        trainpred=tree.predict(x[:1000]);testpred=tree.predict(x[1000:])
        apl=float(np.asarray(tree.decision_path(x[:1000]).sum(1)).mean()-1)
        rows.append({"max_depth":depth,"actual_depth":int(tree.get_depth()),"leaves":int(tree.get_n_leaves()),"mean_decisions_train":apl,
            "train_fidelity":float((trainpred==black[:1000]).mean()),"test_fidelity":float((testpred==black[1000:]).mean()),
            "test_accuracy":float((testpred==true[1000:]).mean())})
        trees.append(tree)
    fig,axs=plt.subplots(1,3,figsize=(12,3.7))
    axis=np.linspace(0,1,150);gx,gy=np.meshgrid(axis,axis);grid=np.c_[gx.ravel(),gy.ravel()].astype(np.float32)
    with torch.no_grad():zz=model(torch.tensor(grid)).sigmoid().numpy().reshape(gx.shape)
    axs[0].contourf(gx,gy,zz,levels=[0,.5,1],colors=["#eed5a4","#8abaca"],alpha=.7)
    axs[0].plot(axis,5*(axis-.5)**2+.4,c="black",lw=1.5)
    axs[0].set_title("Neural classifier\nblack curve = data rule")
    for ax,tree,title in [(axs[1],trees[1],"Tree depth 2"),(axs[2],trees[3],"Tree depth 4")]:
        z=tree.predict(grid).reshape(gx.shape)
        ax.contourf(gx,gy,z,levels=[-.5,.5,1.5],colors=["#eed5a4","#8abaca"],alpha=.7)
        ax.set_title(title)
    for ax in axs:ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_xlabel("x1");ax.set_ylabel("x2")
    fig.tight_layout();savefig(fig,"tree-boundaries.png")
    # Train the differentiable complexity predictor used by tree regularization.
    # A fixed tree-fitting rule makes each target average path length reproducible.
    original=torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()
    vectors=snapshots.copy()
    for scale in [.01,.05,.15,.4]:
        for _ in range(30):vectors.append(original.numpy()+rng.normal(0,scale,len(original)))
    vectors=np.asarray(vectors,dtype=np.float32)
    complexity=[]
    for vector in vectors:
        torch.nn.utils.vector_to_parameters(torch.tensor(vector),model.parameters())
        with torch.no_grad():pred=(model(trainx)>0).numpy().astype(int)
        tree=DecisionTreeClassifier(min_samples_leaf=5,ccp_alpha=.001,random_state=SEED).fit(x[:1000],pred)
        complexity.append(float(np.asarray(tree.decision_path(x[:1000]).sum(1)).mean()-1))
    torch.nn.utils.vector_to_parameters(original.clone(),model.parameters())
    order=rng.permutation(len(vectors));nfit=int(.75*len(vectors));fit,hold=order[:nfit],order[nfit:]
    v=torch.tensor(vectors);target=torch.tensor(complexity,dtype=torch.float32)
    mu=v[fit].mean(0);sd=v[fit].std(0).clamp_min(.01)
    surrogate=nn.Sequential(nn.Linear(len(original),32),nn.Tanh(),nn.Linear(32,1),nn.Softplus())
    opt=torch.optim.Adam(surrogate.parameters(),lr=.01)
    for _ in range(500):
        estimate=surrogate((v[fit]-mu)/sd).squeeze(1)
        loss=F.mse_loss(estimate,target[fit])
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        heldpred=surrogate((v[hold]-mu)/sd).squeeze(1)
        mae=float((heldpred-target[hold]).abs().mean())
    # One theta-gradient computation: phi is frozen; the gradient reaches theta.
    for parameter in surrogate.parameters():parameter.requires_grad_(False)
    theta=torch.nn.utils.parameters_to_vector(model.parameters())
    estimated_apl=surrogate((theta-mu)/sd).squeeze()
    train_loss=F.binary_cross_entropy_with_logits(model(trainx),trainy)
    loss=train_loss+.01*estimated_apl
    grads=torch.autograd.grad(loss,tuple(model.parameters()))
    update_norm=float(torch.sqrt(sum((g*g).sum() for g in grads)))
    return {"train_n":1000,"test_n":400,"blackbox_test_accuracy":float((black[1000:]==true[1000:]).mean()),
            "trees":rows,"complexity_surrogate":{"theta_dimensions":len(original),"examples":len(vectors),"fit_n":nfit,"holdout_n":len(hold),
            "reference_n":1000,"tree_min_samples_leaf":5,"ccp_alpha":.001,"holdout_mae_decisions":mae,
            "true_target_range":[float(min(complexity)),float(max(complexity))],"estimated_apl_at_current_theta":float(estimated_apl.detach()),
            "lambda":.01,"combined_loss_gradient_norm":update_norm},
            "note":"Small teaching experiment: fit a complexity surrogate and compute the theta gradient with phi fixed."}

def run_all():
    models,image,shortcut=shortcut_lab()
    result={"seed":SEED,"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
            "sklearn":sklearn.__version__,"shortcut":shortcut,"lime":lime_lab(models["same"],image),
            "saturation":saturation_lab(),"activation":activation_lab(),"tree":tree_lab()}
    (OUT/"results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return result

if __name__=="__main__":
    run_all()
