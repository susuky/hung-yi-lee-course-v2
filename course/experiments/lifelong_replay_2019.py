"""Lifelong Learning (4/7), 2019: generated replay and growing output heads.

The replay experiment uses a tiny Gaussian-decoder VAE and an MLP.
The DGR paper uses WGAN-GP; both follow the same frozen old G/S data flow.
All examples are synthetic and are generated again from the displayed settings.
"""
from pathlib import Path
from copy import deepcopy
import json
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DTYPE = torch.float64


def memory_example(n_images=1_000_000, side=224, channels=3,
                   generator_parameters=50_000_000, solver_parameters=5_000_000):
    image_bytes = n_images * side * side * channels
    generator_bytes = generator_parameters * 4
    solver_bytes = solver_parameters * 4
    return {
        "assumptions": {"images": n_images, "side": side, "channels": channels,
                        "image_dtype": "uint8", "weights_dtype": "float32"},
        "raw_image_bytes": image_bytes,
        "raw_image_GB": image_bytes / 1e9,
        "generator_weight_bytes": generator_bytes,
        "solver_weight_bytes": solver_bytes,
        "one_pair_weight_bytes": generator_bytes + solver_bytes,
        "old_and_new_pairs_weight_bytes": 2 * (generator_bytes + solver_bytes),
    }


def task_weights(tasks=3, new_fraction=None):
    rows = []
    weights = []
    for t in range(1, tasks + 1):
        r = 1.0 if t == 1 else (1 / t if new_fraction is None else new_fraction)
        weights = [(1-r)*x for x in weights] + [r]
        rows.append({"stage": t, "r": r, "weights": weights.copy()})
    return rows


def scalar_replay_step(r=0.5, lr=0.1, old_mu=-1.0, old_sigma=0.5,
                       noise=0.0, old_w=1.0, old_b=2.0,
                       new_x=2.0, new_y=3.0, w=0.5, b=0.2,
                       generator_mu=-1.0, generator_sigma=1.0):
    """Two independent updates, using one generated old x and one current x."""
    old_x = old_mu + old_sigma * noise
    old_target = old_w * old_x + old_b
    theta = torch.tensor([w, b], dtype=DTYPE, requires_grad=True)
    xn = torch.tensor(new_x, dtype=DTYPE)
    xo = torch.tensor(old_x, dtype=DTYPE)
    target = torch.tensor(old_target, dtype=DTYPE)  # frozen previous solver
    new_error = theta[0] * xn + theta[1] - new_y
    old_error = theta[0] * xo + theta[1] - target
    new_loss = 0.5 * new_error.square()
    old_loss = 0.5 * old_error.square()
    loss = r * new_loss + (1-r) * old_loss
    gradient = torch.autograd.grad(loss, theta)[0]
    closed = np.array([
        r * float(new_error.detach()) * new_x + (1-r) * float(old_error.detach()) * old_x,
        r * float(new_error.detach()) + (1-r) * float(old_error.detach()),
    ])
    updated = theta.detach() - lr * gradient
    after = 0.5 * (
        r * (updated[0] * new_x + updated[1] - new_y)**2
        + (1-r) * (updated[0] * old_x + updated[1] - old_target)**2
    )
    mu = torch.tensor(generator_mu, dtype=DTYPE, requires_grad=True)
    # Gaussian negative log likelihood, with its constant omitted.
    generator_loss = (
        r * 0.5 * (xn-mu).square()
        + (1-r) * 0.5 * (xo-mu).square()
    ) / generator_sigma**2
    generator_gradient = torch.autograd.grad(generator_loss, mu)[0]
    return {
        "r": r, "lr": lr, "old_x": old_x, "old_target_from_old_solver": old_target,
        "new_pair": [new_x, new_y], "solver_before": [w, b],
        "new_prediction_before": float((theta[0]*xn+theta[1]).detach()),
        "old_prediction_before": float((theta[0]*xo+theta[1]).detach()),
        "new_loss": float(new_loss.detach()), "old_loss": float(old_loss.detach()),
        "weighted_loss_before": float(loss.detach()),
        "gradient": gradient.tolist(), "closed_gradient": closed.tolist(),
        "gradient_difference": float(np.max(np.abs(closed-gradient.numpy()))),
        "solver_after": updated.tolist(), "weighted_loss_after": float(after),
        "generator": {
            "mean_before": generator_mu, "sigma_fixed": generator_sigma,
            "loss_before_without_constant": float(generator_loss.detach()),
            "gradient": float(generator_gradient),
            "mean_after": float(mu.detach()-lr*generator_gradient),
            "optimal_mean_for_this_mixture": r*new_x+(1-r)*old_x,
        },
    }


class Solver(nn.Module):
    def __init__(self, classes=2, width=24):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(2, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh()
        )
        self.head = nn.Linear(width, classes)
        self.double()

    def forward(self, x):
        return self.head(self.features(x))


class GeneratorVAE(nn.Module):
    def __init__(self, width=24, latent=2):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2, width), nn.Tanh())
        self.mean = nn.Linear(width, latent)
        self.logvar = nn.Linear(width, latent)
        self.decoder = nn.Sequential(
            nn.Linear(latent, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 2)
        )
        self.latent = latent
        self.double()

    def objective(self, x, rng, beta):
        h = self.encoder(x)
        mean, logvar = self.mean(h), self.logvar(h)
        eps = torch.randn(mean.shape, generator=rng, dtype=DTYPE)
        z = mean + (0.5 * logvar).exp() * eps
        reconstructed = self.decoder(z)
        reconstruction = (reconstructed-x).square().sum(1).mean()
        kl = 0.5 * (mean.square()+logvar.exp()-1-logvar).sum(1).mean()
        return reconstruction + beta*kl, reconstruction, kl

    def sample(self, n, rng, beta):
        z = torch.randn((n, self.latent), generator=rng, dtype=DTYPE)
        mean = self.decoder(z)
        # MSE + beta*KL equals a scaled Gaussian-decoder negative ELBO
        # when the observation variance is beta/2.
        noise = torch.randn(mean.shape, generator=rng, dtype=DTYPE)
        return mean + math.sqrt(beta/2)*noise


def parameter_count(module):
    return sum(p.numel() for p in module.parameters())


def freeze(module):
    result = deepcopy(module)
    result.eval()
    result.requires_grad_(False)
    return result


def expand_solver(old, classes, seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        new = Solver(classes, old.head.in_features)
    new.features.load_state_dict(old.features.state_dict())
    old_classes = old.head.out_features
    with torch.no_grad():
        new.head.weight[:old_classes].copy_(old.head.weight)
        new.head.bias[:old_classes].copy_(old.head.bias)
    return new


def make_tasks(seed=20190411, n_train=64, n_test=200, sigma=0.18):
    rng = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[-2.,-1.],[-2.,1.],[0.,-1.],[0.,1.],[2.,-1.],[2.,1.]],
                           dtype=DTYPE)
    train, test = [], []
    for t in range(3):
        pair = torch.tensor([2*t, 2*t+1], dtype=torch.long)
        def examples(n):
            ys = pair.repeat_interleave(n)
            xs = centers[ys] + sigma*torch.randn((2*n,2), generator=rng, dtype=DTYPE)
            return xs, ys
        train.append(examples(n_train))
        test.append(examples(n_test))
    return {"train": train, "test": test, "centers": centers, "sigma": sigma}


def take_batch(data, count, rng):
    x, y = data
    ids = torch.randint(len(x), (count,), generator=rng)
    return x[ids], y[ids]


def accuracy_by_task(solver, test, seen):
    with torch.no_grad():
        return [float((solver(x).argmax(1)==y).double().mean())
                for x,y in test[:seen]]


def train_solver(solver, current, old_solver, old_generator, old_real,
                 r, steps, lr, seed, beta=0.08, batch=64):
    """Old data are supplied only to the explicitly named joint reference."""
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(solver.parameters(), lr=lr)
    solver.train()
    traces = []
    use_old = old_solver is not None
    for step in range(steps):
        count_new = batch//2 if use_old else batch
        x,y = take_batch(current, count_new, rng)
        current_loss = F.cross_entropy(solver(x), y)
        replay_loss = torch.zeros((), dtype=DTYPE)
        example = None
        if use_old:
            if old_real is not None:
                xo,yo = take_batch(old_real, batch-count_new, rng)
                replay_loss = F.cross_entropy(solver(xo), yo)
            else:
                with torch.no_grad():
                    xo = old_generator.sample(batch-count_new, rng, beta)
                    old_probabilities = old_solver(xo).softmax(1)
                    targets = F.pad(old_probabilities,
                                    (0, solver.head.out_features-old_probabilities.shape[1]))
                replay_loss = -(targets*solver(xo).log_softmax(1)).sum(1).mean()
                if step == 0:
                    example = {
                        "generated_x": xo[0].tolist(),
                        "old_solver_target": old_probabilities[0].tolist(),
                        "expanded_target": targets[0].tolist(),
                        "target_requires_grad": targets.requires_grad,
                    }
            loss = r*current_loss+(1-r)*replay_loss
        else:
            loss = current_loss
        opt.zero_grad()
        loss.backward()
        norm = math.sqrt(sum(float(p.grad.square().sum()) for p in solver.parameters()))
        opt.step()
        if step in [0,steps-1]:
            traces.append({"step":step+1, "new_loss":float(current_loss.detach()),
                           "old_loss":float(replay_loss.detach()), "total_loss":float(loss.detach()),
                           "gradient_norm":norm, "replay_example":example})
    solver.eval()
    return traces


def train_generator(generator, current_x, old_generator, r,
                    steps, lr, seed, beta=0.08, batch=64):
    """G sees input coordinates only; no class labels or solver outputs enter."""
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(generator.parameters(), lr=lr)
    generator.train()
    traces = []
    for step in range(steps):
        count_new = batch//2 if old_generator is not None else batch
        ids = torch.randint(len(current_x),(count_new,),generator=rng)
        x = current_x[ids]
        new_loss,new_reconstruction,new_kl = generator.objective(x,rng,beta)
        old_loss = torch.zeros((),dtype=DTYPE)
        if old_generator is not None:
            with torch.no_grad():
                xo = old_generator.sample(batch-count_new,rng,beta)
            old_loss,_,_ = generator.objective(xo,rng,beta)
            loss = r*new_loss+(1-r)*old_loss
        else:
            loss = new_loss
        opt.zero_grad()
        loss.backward()
        norm = math.sqrt(sum(float(p.grad.square().sum()) for p in generator.parameters()))
        opt.step()
        if step in [0,steps-1]:
            traces.append({"step":step+1,"new_loss":float(new_loss.detach()),
                           "old_loss":float(old_loss.detach()),"total_loss":float(loss.detach()),
                           "new_reconstruction":float(new_reconstruction.detach()),
                           "new_kl":float(new_kl.detach()),"gradient_norm":norm})
    generator.eval()
    return traces


def run_replay_study(seed=20190411, generator_steps=400, solver_steps=300,
                     new_fraction=None, beta=0.08, sigma=0.18):
    torch.set_num_threads(1)
    data = make_tasks(seed=seed,sigma=sigma)
    with torch.random.fork_rng():
        torch.manual_seed(seed+1)
        first_s = Solver()
        first_g = GeneratorVAE()
    first_s_trace = train_solver(first_s,data["train"][0],None,None,None,1,
                                 solver_steps,.01,seed+2,beta)
    first_g_trace = train_generator(first_g,data["train"][0][0],None,1,
                                    generator_steps,.005,seed+3,beta)
    first_accuracy = accuracy_by_task(first_s,data["test"],1)
    arms = {}
    model_objects = {}
    for method in ["new_only","joint","replay","generator_new_only"]:
        solver,generator = deepcopy(first_s),deepcopy(first_g)
        matrix = [first_accuracy.copy()]
        stages = [{"stage":1,"solver_trace":first_s_trace,"generator_trace":first_g_trace}]
        generated=[]
        with torch.no_grad():
            generated.append(generator.sample(500,torch.Generator().manual_seed(seed+91),beta).tolist())
        for t in [1,2]:
            r = 1/(t+1) if new_fraction is None else new_fraction
            old_s,old_g = freeze(solver),freeze(generator)
            old_s_values=[p.detach().clone() for p in old_s.parameters()]
            old_g_values=[p.detach().clone() for p in old_g.parameters()]
            solver=expand_solver(solver,2*(t+1),seed+70+t)
            generator=deepcopy(generator)
            generator.requires_grad_(True)
            old_real=None
            if method=="joint":
                old_real=(torch.cat([a[0] for a in data["train"][:t]]),
                          torch.cat([a[1] for a in data["train"][:t]]))
            s_trace=train_solver(
                solver,data["train"][t],
                None if method=="new_only" else old_s,
                old_g,old_real,r,solver_steps,.01,seed+20+t,beta
            )
            if method in ["replay","generator_new_only"]:
                g_trace=train_generator(
                    generator,data["train"][t][0],
                    old_g if method=="replay" else None,
                    r,generator_steps,.005,seed+40+t,beta
                )
            else:
                g_trace=[]
            with torch.no_grad():
                samples=generator.sample(
                    500,torch.Generator().manual_seed(seed+91+t),beta
                )
            generated.append(samples.tolist())
            matrix.append(accuracy_by_task(solver,data["test"],t+1))
            old_change=max(
                max(float((p-q).abs().max()) for p,q in zip(old_s.parameters(),old_s_values)),
                max(float((p-q).abs().max()) for p,q in zip(old_g.parameters(),old_g_values))
            )
            stages.append({"stage":t+1,"new_fraction":r,"solver_trace":s_trace,
                           "generator_trace":g_trace,
                           "frozen_old_pair_max_change":old_change,
                           "old_pair_has_gradient":any(p.grad is not None for p in list(old_s.parameters())+list(old_g.parameters())),
                           "solver_parameters":parameter_count(solver)})
        arm={"accuracy_matrix":matrix,"stages":stages}
        if method in ["replay","generator_new_only"]:
            arm["generated_samples"]=generated
            cover=[]
            for t,samples in enumerate(generated):
                x=torch.tensor(samples,dtype=DTYPE)
                distances=torch.cdist(x,data["centers"][:2*(t+1)])
                nearest=distances.argmin(1)
                cover.append({
                    "nearest_center_class_counts":torch.bincount(nearest,minlength=2*(t+1)).tolist(),
                    "fraction_within_three_data_sigmas":float((distances.min(1).values<=3*sigma).double().mean()),
                })
            arm["generator_coverage"]=cover
        arms[method]=arm
        model_objects[method]=(solver,generator)
    return {
        "settings":{"seed":seed,"generator_steps":generator_steps,"solver_steps":solver_steps,
                    "new_fraction":new_fraction,"beta":beta,"data_sigma":sigma,
                    "train_per_class":64,"test_per_class":200,
                    "solver_width":24,"generator_width":24,"latent_dimensions":2,
                    "batch_size":64,"solver_lr":.01,"generator_lr":.005},
        "initial_solver_parameters":parameter_count(first_s),
        "generator_parameters":parameter_count(first_g),
        "class_centers":data["centers"].tolist(),
        "train_points":[{"x":x.tolist(),"y":y.tolist()} for x,y in data["train"]],
        "arms":arms,
    }


def output_head_example(features=4, old_classes=10, new_classes=20, seed=19):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        old = nn.Linear(features, old_classes).double()
        expanded = nn.Linear(features, old_classes+new_classes).double()
    with torch.no_grad():
        expanded.weight[:old_classes].copy_(old.weight)
        expanded.bias[:old_classes].copy_(old.bias)
    x = torch.arange(1,features+1,dtype=DTYPE)/features
    with torch.no_grad():
        a, b = old(x), expanded(x)
    return {
        "features":features,"old_classes":old_classes,"new_classes":new_classes,
        "total_classes":old_classes+new_classes,
        "old_parameter_count":parameter_count(old),
        "expanded_parameter_count":parameter_count(expanded),
        "added_parameter_count":parameter_count(expanded)-parameter_count(old),
        "old_logit_max_difference":float((a-b[:old_classes]).abs().max()),
        "old_task_softmax":a.softmax(0).tolist(),
        "expanded_global_softmax":b.softmax(0).tolist(),
        "global_probability_mass_on_old_classes":float(b.softmax(0)[:old_classes].sum()),
        "per_old_head_softmax_max_difference":float((a.softmax(0)-b[:old_classes].softmax(0)).abs().max()),
    }


def lwf_temperature_example(temperature=2.0):
    old = torch.tensor([.8,.2],dtype=DTYPE)
    current_logits = torch.log(torch.tensor([.6,.4],dtype=DTYPE)).requires_grad_()
    target=(old.log()/temperature).softmax(0)
    current=(current_logits/temperature).softmax(0)
    loss=-(target*current.log()).sum()
    gradient=torch.autograd.grad(loss,current_logits)[0]
    return {"temperature":temperature,"old_probability":old.tolist(),
            "current_probability":current_logits.detach().softmax(0).tolist(),
            "softened_target":target.tolist(),"softened_current":current.tolist(),
            "old_cross_entropy_without_T_squared":float(loss.detach()),
            "logit_gradient":gradient.tolist()}


def lwf_training_step(temperature=2.0, old_weight=1.0, lr=.1,
                      warmup_steps=3, joint_steps=2):
    x=torch.tensor([[.5,1.],[-.5,1.]],dtype=DTYPE)
    y=torch.tensor([0,1])
    shared=nn.Parameter(torch.tensor([[1.,.2],[-.1,.8]],dtype=DTYPE))
    old=nn.Parameter(torch.tensor([[1.,0.],[-1.,0.]],dtype=DTYPE))
    new=nn.Parameter(torch.tensor([[.2,.5],[-.3,.1]],dtype=DTYPE))
    before=[p.detach().clone() for p in [shared,old,new]]
    with torch.no_grad():
        old_target=((x@shared.T@old.T)/temperature).softmax(1)
    warm=[]
    for _ in range(warmup_steps):
        features=(x@shared.detach().T)
        loss=F.cross_entropy(features@new.T,y)
        g=torch.autograd.grad(loss,new)[0]
        with torch.no_grad():new-=lr*g
        warm.append(float(loss.detach()))
    after_warm=[p.detach().clone() for p in [shared,old,new]]
    steps=[]
    for i in range(joint_steps):
        features=x@shared.T
        new_loss=F.cross_entropy(features@new.T,y)
        current_log=(features@old.T/temperature).log_softmax(1)
        old_loss=-(old_target*current_log).sum(1).mean()
        # Matches LwF's printed objective: no extra T^2 multiplier.
        loss=new_loss+old_weight*old_loss
        gradients=torch.autograd.grad(loss,[shared,old,new])
        steps.append({"step":i+1,"new_loss":float(new_loss.detach()),
                      "old_distillation_CE":float(old_loss.detach()),
                      "total":float(loss.detach()),
                      "gradient_norms":[float(g.norm()) for g in gradients]})
        with torch.no_grad():
            for p,g in zip([shared,old,new],gradients):p-=lr*g
    with torch.no_grad():
        probabilities=(x@shared.T@old.T/temperature).softmax(1)
    return {
        "new_inputs":x.tolist(),"new_labels":y.tolist(),
        "temperature":temperature,"old_weight":old_weight,"lr":lr,
        "warmup_new_losses":warm,
        "warmup_parameter_changes":[float((a-b).abs().max()) for a,b in zip(after_warm,before)],
        "joint_steps":steps,
        "joint_parameter_changes":[float((p.detach()-q).abs().max()) for p,q in zip([shared,old,new],after_warm)],
        "fixed_old_target":old_target.tolist(),
        "old_output_after_joint_training":probabilities.tolist(),
        "old_target_requires_grad":old_target.requires_grad,
    }


def icarl_target_step(lr=.1):
    x=torch.tensor([[1.,.1],[.1,1.],[-1.,.2],[.2,-1.]],dtype=DTYPE)
    labels=torch.tensor([0,1,2,3])
    shared=nn.Parameter(torch.eye(2,dtype=DTYPE))
    weights=nn.Parameter(torch.tensor([[1.,-.5],[-.5,1.],[.3,-.2],[-.4,-.7]],dtype=DTYPE))
    with torch.no_grad():
        features=F.normalize(x@shared.T,dim=1)
        old_target=(features@weights[:2].T).sigmoid()
        new_target=(labels[:,None]==torch.tensor([2,3])[None,:]).to(DTYPE)
        target=torch.cat([old_target,new_target],dim=1)
    def objective():
        features=F.normalize(x@shared.T,dim=1)
        logits=features@weights.T
        loss=F.binary_cross_entropy_with_logits(logits,target,reduction="none").sum(1).mean()
        return loss,logits.sigmoid()
    before,prediction=objective()
    gs,gw=torch.autograd.grad(before,[shared,weights])
    with torch.no_grad():
        shared-=lr*gs
        weights-=lr*gw
    after,_=objective()
    return {"inputs":x.tolist(),"labels":labels.tolist(),
            "old_class_target":old_target.tolist(),"all_targets":target.tolist(),
            "target_requires_grad":target.requires_grad,
            "probabilities_before":prediction.detach().tolist(),
            "BCE_reduction":"sum classes, mean four examples",
            "loss_before":float(before.detach()),"loss_after":float(after.detach()),
            "shared_gradient":gs.tolist(),"head_gradient":gw.tolist(),
            "shared_after":shared.detach().tolist(),"head_after":weights.detach().tolist(),
            "lr":lr}


def normalized_rows(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)


def herd_indices(features,m):
    """Unique exemplars; normalize the class mean and each candidate mean."""
    features=normalized_rows(np.asarray(features,dtype=float))
    target=features.mean(0)
    target=target/np.linalg.norm(target)
    selected=[]
    for k in range(m):
        candidates=[i for i in range(len(features)) if i not in selected]
        summed=features[selected].sum(0) if selected else np.zeros(features.shape[1])
        averages=np.array([(summed+features[i])/(k+1) for i in candidates])
        means=normalized_rows(averages)
        distances=np.linalg.norm(means-target,axis=1)
        selected.append(candidates[int(np.argmin(distances))])
    return selected


def icarl_exemplars(budget=6, y_scale=.5):
    angles=[[-20,0,10,40],[90,120,140,165],[210,235,260,290]]
    raw=[np.c_[np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))] for a in angles]
    old_m=min(budget//2,4)
    old_orders=[herd_indices(p,old_m) for p in raw[:2]]
    transform=np.diag([1.,y_scale])
    features=[normalized_rows(p@transform.T) for p in raw]
    m=min(budget//3,4)
    orders=[old_orders[0][:m],old_orders[1][:m],herd_indices(features[2],m)]
    old_prototypes=[]
    prototypes=[]
    for c in range(3):
        mean=features[c][orders[c]].mean(0)
        prototypes.append(mean/np.linalg.norm(mean))
        if c<2:
            mean_old=raw[c][orders[c]].mean(0)
            old_prototypes.append(mean_old/np.linalg.norm(mean_old))
    query_raw=np.array([[np.cos(np.deg2rad(28)),np.sin(np.deg2rad(28))]])
    query=normalized_rows(query_raw@transform.T)[0]
    distances=np.linalg.norm(np.asarray(prototypes)-query,axis=1)
    return {"budget":budget,"old_classes":2,"new_total_classes":3,
            "old_exemplars_per_class":old_m,"new_exemplars_per_class":m,
            "stored_total":3*m,"old_selection_orders":old_orders,
            "current_selection_orders":orders,"raw_points":[p.tolist() for p in raw],
            "feature_transform":transform.tolist(),
            "current_features":[p.tolist() for p in features],
            "old_feature_prototypes_for_kept_samples":[p.tolist() for p in old_prototypes],
            "current_normalized_prototypes":[p.tolist() for p in prototypes],
            "query_feature":query.tolist(),"query_distances":distances.tolist(),
            "prediction":int(np.argmin(distances))}


def plot_task_weights(equal,fixed):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    colors=["#26788e","#ed8e3b","#7357a8"]
    for ax,rows,title in zip(axes,[equal,fixed],["new weight = 1 / stage",f"new weight = {fixed[-1]['r']:g}"]):
        bottom=np.zeros(len(rows))
        for t in range(len(rows)):
            heights=np.array([row["weights"][t] if len(row["weights"])>t else 0 for row in rows])
            ax.bar(np.arange(1,len(rows)+1),heights,bottom=bottom,color=colors[t%3],label=f"Task {t+1}")
            bottom+=heights
        ax.set(title=title,xlabel="After training stage",ylabel="Desired task weight",ylim=(0,1.03))
        ax.set_xticks(np.arange(1,len(rows)+1))
    axes[1].legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=3)
    fig.tight_layout()
    return fig


def plot_generated_samples(study):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12.6,7.5),sharex=True,sharey=True)
    methods=["replay","generator_new_only"]
    colors=["#26788e","#ed8e3b","#7357a8"]
    centers=np.asarray(study["class_centers"])
    for row,method in enumerate(methods):
        arm=study["arms"][method]
        for t,ax in enumerate(axes[row]):
            samples=np.asarray(arm["generated_samples"][t])
            ax.scatter(samples[:,0],samples[:,1],s=7,c="#8ca6ae",alpha=.45,label="Generated")
            for k in range(t+1):
                pts=np.asarray(study["train_points"][k]["x"])
                ax.scatter(pts[:,0],pts[:,1],s=12,facecolors="none",edgecolors=colors[k],linewidths=.6,label=f"Task {k+1} real")
            ax.scatter(centers[:2*(t+1),0],centers[:2*(t+1),1],marker="+",s=70,c="black")
            coverage=arm["generator_coverage"][t]["nearest_center_class_counts"]
            ax.set(title=f"G{t+1}: counts {coverage}",xlim=(-3.2,3.2),ylim=(-2,2))
            if t==0:ax.set_ylabel("G learns old + new" if row==0 else "G learns current only")
            if row==1:ax.set_xlabel("input x1")
    handles,labels=axes[0,2].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,bbox_to_anchor=(.5,-.01))
    fig.suptitle(
        f"500 fresh samples per stage | G steps={study['settings']['generator_steps']}, "
        f"beta={study['settings']['beta']}"
    )
    fig.tight_layout(rect=(0,.04,1,.95))
    return fig


def plot_accuracy_matrices(study):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,4,figsize=(13.2,3.9))
    labels={"new_only":"Current data only","joint":"All real data","replay":"Replay for G and S","generator_new_only":"Replay for S only"}
    for ax,(method,arm) in zip(axes,study["arms"].items()):
        matrix=np.full((3,3),np.nan)
        for t,row in enumerate(arm["accuracy_matrix"]):matrix[t,:len(row)]=row
        ax.imshow(matrix,vmin=0,vmax=1,cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j,i,"—" if np.isnan(matrix[i,j]) else f"{100*matrix[i,j]:.1f}%",
                        ha="center",va="center",color="white" if matrix[i,j]>.65 else "black")
        ax.set(title=labels[method],xlabel="Test task",xticks=[0,1,2],yticks=[0,1,2])
        ax.set_xticklabels([1,2,3]);ax.set_yticklabels([1,2,3])
    axes[0].set_ylabel("After training stage")
    fig.suptitle(f"200 test examples / class | S steps={study['settings']['solver_steps']}")
    fig.tight_layout(rect=(0,0,1,.94))
    return fig


def plot_solver_curves(study):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),sharey=True)
    labels={"new_only":"Current only","joint":"All real","replay":"Replay G+S","generator_new_only":"Replay S only"}
    styles=["o-","s--","^-.", "x:"]
    for task,ax in enumerate(axes):
        for (method,arm),style in zip(study["arms"].items(),styles):
            x=np.arange(task+1,4)
            y=[100*arm["accuracy_matrix"][stage-1][task] for stage in x]
            ax.plot(x,y,style,label=labels[method],linewidth=1.7,markersize=6)
        ax.set(title=f"Task {task+1}",xlabel="After training stage",ylim=(-5,105))
        ax.set_xticks([1,2,3]);ax.grid(alpha=.2)
    axes[0].set_ylabel("Accuracy (%)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,bbox_to_anchor=(.5,-.06))
    fig.tight_layout()
    return fig


def plot_exemplars(result):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.6))
    colors=["#26788e","#ed8e3b","#7357a8"]
    for c,color in enumerate(colors):
        raw=np.asarray(result["raw_points"][c])
        transformed=np.asarray(result["current_features"][c])
        chosen=result["current_selection_orders"][c]
        for ax,points in zip(axes,[raw,transformed]):
            ax.scatter(points[:,0],points[:,1],s=70,facecolors="none",edgecolors=color,label=f"Class {c}")
            ax.scatter(points[chosen,0],points[chosen,1],s=45,c=color)
            for i,(x,y) in enumerate(points):ax.annotate(str(i),(x,y),xytext=(5,5),textcoords="offset points",fontsize=8)
    prototypes=np.asarray(result["current_normalized_prototypes"])
    axes[1].scatter(prototypes[:,0],prototypes[:,1],marker="*",s=180,c=colors,label="Current prototypes")
    query=np.asarray(result["query_feature"])
    axes[1].scatter(*query,marker="X",s=90,c="black",label="Query")
    for ax in axes:
        ax.axhline(0,c="#dddddd",lw=.7);ax.axvline(0,c="#dddddd",lw=.7)
        ax.set_aspect("equal");ax.set(xlim=(-1.3,1.3),ylim=(-1.3,1.3))
    axes[0].set_title("Stored inputs; filled = kept exemplar")
    axes[1].set_title(f"Recomputed features; y scale={result['feature_transform'][1][1]}")
    axes[1].legend(loc="upper left",bbox_to_anchor=(1,1),fontsize=8)
    fig.tight_layout()
    return fig


def make_notebook():
    import inspect
    import nbformat as nbf
    def definitions(*objects):
        return "\n\n".join(inspect.getsource(o) for o in objects)
    cells=[]
    md=lambda s:cells.append(nbf.v4.new_markdown_cell(s))
    code=lambda s:cells.append(nbf.v4.new_code_cell(s))
    md("""# 生成式回播：舊題誰出、答案誰給

對照李宏毅 2019 **Life Long Learning (4/7)** 的四個動畫狀態，從一個可手算更新走到三個任務。
原片：[0:00–4:38](https://www.youtube.com/watch?v=UgLx4rjcCO8)。

本頁先把舊生成器 G 與舊分類器 S 固定，再更新新的 S 與 G。小實驗使用 2D 座標、VAE 與 MLP；
原 DGR 論文使用 WGAN-GP。最後接上原片的 LwF、iCaRL 與新增類別輸出。

先改下一格，再從頭執行。每張圖都從這次執行的樣本與參數產生。""")
    code("""%matplotlib inline
from pathlib import Path
from copy import deepcopy
import json, math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/lifelong-replay-2019/notebook"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DTYPE = torch.float64
torch.set_num_threads(1)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

SEED = 20190411
GENERATOR_STEPS = 400
SOLVER_STEPS = 300
NEW_FRACTION = None       # None: 第 t 階段的新任務權重為 1/t；改 .5 看固定各半
BETA = .08                # VAE 的 KL 係數；decoder variance 同時取 BETA/2
DATA_SIGMA = .18
SCALAR_R = .5
SCALAR_LR = .1
LWF_T = 2.
LWF_WEIGHT = 1.
LWF_LR = .1
ICARL_LR = .1
EXEMPLAR_BUDGET = 6
FEATURE_Y_SCALE = .5

figure_paths = []
def save_show(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    display(fig)
    plt.close(fig)
    figure_paths.append(path.relative_to(ROOT).as_posix())

print({"torch": torch.__version__, "device": "cpu", "output": OUT.as_posix()})""")
    md("""## 一百萬張圖和模型權重，各占多少空間

這裡指定每張為 224×224 RGB uint8、生成器 5,000 萬個 FP32 參數、solver 500 萬個參數。
先算保存內容；訓練時使用的 activation、gradient、optimizer state 依實作另外計算。""")
    code(definitions(memory_example)+"""
memory = memory_example()
print(json.dumps(memory, ensure_ascii=False, indent=2))""")
    md("""## 混合比例決定每份舊任務還占多少

DGR 公式的 r 是**新任務**權重。第 t 次都取 r=1/t，前提是上一步已平均表示舊任務，就會得到每任務 1/t。
每次固定一半給新任務，第三步則是 [1/4, 1/4, 1/2]。""")
    code(definitions(task_weights,plot_task_weights)+"""
equal_weights = task_weights(3)
fixed_weights = task_weights(3, .5)
print({"equal": equal_weights, "fixed_half": fixed_weights})
save_show(plot_task_weights(equal_weights, fixed_weights), "task-weights.png")""")
    md("""## 同一筆回播，分別更新 solver 與 generator

生成器先抽出 x_old=-1；舊 solver 是 x+2，所以提供答案 1。
新資料為 (2,3)。新 solver 起點 .5x+.2，loss 使用半平方誤差。

生成器這一小格採固定 sigma=1 的 Gaussian，直接對 mean 做一次 NLL 梯度更新。
下面的 VAE 實驗則更新完整神經網路。""")
    code(definitions(scalar_replay_step)+"""
scalar = scalar_replay_step(r=SCALAR_R, lr=SCALAR_LR)
print(json.dumps(scalar, ensure_ascii=False, indent=2))""")
    md("""## 三個任務、六類：先定義模型與資料

任務 1 的中心在 x1=-2，任務 2 在 0，任務 3 在 2；每個任務有上、下兩個新類別。
每類 64 筆訓練、200 筆測試。新任務到來時，把 solver 的輸出由 2 擴為 4，再擴為 6。

VAE 的 reconstruction 是每筆兩座標平方誤差相加後取 batch mean；KL 也是 batch mean。
MSE + beta·KL 對應 observation variance=beta/2 的 Gaussian decoder，乘上一個正的常數。
抽樣時會重抽 z，再加入這個 decoder 的 Gaussian noise。""")
    code(definitions(Solver,GeneratorVAE,parameter_count,freeze,expand_solver,make_tasks,take_batch,accuracy_by_task))
    md("""## 每一步真正送進去的是什麼

有回播時，每批 32 新 + 32 舊，再以 r 和 1-r 乘各自平均 loss。
solver 的舊 target 來自固定的舊 solver；新類別部分補 0。
generator 只接座標，從新、舊兩份輸入的重建與 KL loss 更新。

joint 參考組接收舊真實資料與真實標籤。new-only 組每批都是 64 筆新資料。
四組共用已訓練好的第一階段模型；solver 每階段都使用 SOLVER_STEPS。完整回播與只有 solver 回播這兩組，另各更新 generator 共 GENERATOR_STEPS 步。""")
    code(definitions(train_solver,train_generator,run_replay_study))
    md("""## 執行三階段

replay 同時讓新的 S、G 複習；generator_new_only 讓 S 複習，但 G 只學當前資料。
輸出含每階段第一步與最後一步的 loss、gradient norm，以及一筆實際產生的 x 與舊 solver target。""")
    code("""study = run_replay_study(
    seed=SEED, generator_steps=GENERATOR_STEPS, solver_steps=SOLVER_STEPS,
    new_fraction=NEW_FRACTION, beta=BETA, sigma=DATA_SIGMA
)
print("settings", study["settings"])
print("parameters", {"solver_at_task1": study["initial_solver_parameters"],
                     "generator": study["generator_parameters"]})
for method, arm in study["arms"].items():
    print(method, arm["accuracy_matrix"])
print("task2_first_solver_step", study["arms"]["replay"]["stages"][1]["solver_trace"][0])
print("task2_generator_steps", study["arms"]["replay"]["stages"][1]["generator_trace"])
print("frozen_old_pair", [
    (s["frozen_old_pair_max_change"], s["old_pair_has_gradient"])
    for s in study["arms"]["replay"]["stages"][1:]
])""")
    md("""## 直接看 G1、G2、G3 生出的座標

每格重新抽 500 筆。彩色空心點是這個階段曾出現的真實分布，灰點是生成樣本。
標題 counts 依最近的真實中心分類，只作抽樣覆蓋量測；solver 訓練使用的答案仍由舊 solver 提供。

可以改 GENERATOR_STEPS、BETA 或 NEW_FRACTION，再從頭執行這張圖。""")
    code(definitions(plot_generated_samples)+"""
save_show(plot_generated_samples(study), "generated-samples.png")
for method in ["replay", "generator_new_only"]:
    print(method, study["arms"][method]["generator_coverage"])""")
    md("""## 生成器的覆蓋與分類器的成績，分開看同一次執行

表格中的每一列，都在學完該階段後重考所有已學任務；破折號是尚未學到的任務。
下方用相同數字畫成逐任務曲線。""")
    code(definitions(plot_accuracy_matrices,plot_solver_curves)+"""
save_show(plot_accuracy_matrices(study), "accuracy-matrices.png")
save_show(plot_solver_curves(study), "task-accuracy-curves.png")""")
    md("""## 舊 10 類 + 不同的新 20 類

把最後的 feature dimension 設成 4，含 bias 的 Linear(4,10) 有 50 個參數。
擴成 Linear(4,30) 時，複製舊 10 列，初始化新 20 列，合計 150 個參數。
讀一下舊 logits、舊 head 內 softmax，以及全 30 類 softmax 的變化。""")
    code(definitions(output_head_example)+"""
head = output_head_example()
print(json.dumps(head, ensure_ascii=False, indent=2))""")
    md("""## LwF：同一張新任務輸入，同時接兩種 target

新 head 接真實標籤；舊 head 接更新前網路在**這張新輸入**上的分布。
原論文第 4–5 頁先 warm-up 新 head，再聯合更新 shared/old/new 三組參數。

這格沿原文的 old CE 公式，T=2，沒有另乘 T²。先用 [.8,.2] 和 [.6,.4] 手算，
再實跑 3 步 warm-up + 2 步 joint update；共同特徵和舊 head 在 warm-up 時保持固定。""")
    code(definitions(lwf_temperature_example,lwf_training_step)+"""
lwf_temperature = lwf_temperature_example(LWF_T)
lwf = lwf_training_step(temperature=LWF_T, old_weight=LWF_WEIGHT, lr=LWF_LR)
print(json.dumps({"temperature_example": lwf_temperature, "training": lwf},
                 ensure_ascii=False, indent=2))""")
    md("""## iCaRL：舊類保留 sigmoid 分數，新類使用類別指示值

四筆樣本的 label 分別為 0、1、2、3，0/1 是舊類，2/3 是新類。
所有四筆都先記下舊類 sigmoid 分數；新類 target 使用 0/1。
loss 對類別相加、對四筆樣本平均，做一次 representation/head 更新。
最終辨識由下一格的 nearest mean of exemplars 完成。""")
    code(definitions(icarl_target_step)+"""
icarl_step = icarl_target_step(ICARL_LR)
print(json.dumps(icarl_step, ensure_ascii=False, indent=2))""")
    md("""## iCaRL：保留原始樣本，更新 feature 後重算 prototype

小例子總共只能保存 6 筆。兩類時各 3 筆，第三類加入後改為每類 2 筆；
舊類留下原排序的前兩筆，新類用當下 feature 做 herding。
每筆 feature、類別平均及候選平均都重新 L2 normalize，沿原文第 2 頁的約定。

圖中編號從 0 開始。把 y 方向縮成 .5 後，仍從相同的原始樣本重算新的 prototype。""")
    code(definitions(normalized_rows,herd_indices,icarl_exemplars,plot_exemplars)+"""
exemplars = icarl_exemplars(budget=EXEMPLAR_BUDGET, y_scale=FEATURE_Y_SCALE)
print(json.dumps(exemplars, ensure_ascii=False, indent=2))
save_show(plot_exemplars(exemplars), "icarl-exemplars.png")""")
    md("""## 保存這次參數與輸出

所有結果寫到前面設定的 OUT；圖也在同一輪的 figures 目錄。
比較另一個設定時，先改 OUT，再重跑整本。

來源：
- [2019 原片](https://www.youtube.com/watch?v=UgLx4rjcCO8)，官方投影片第 19–20 頁。
- [DGR](https://arxiv.org/abs/1705.08690)，第 3–5 頁，尤其 Eq. 1 與 Figure 1。
- [FearNet](https://arxiv.org/abs/1711.10563)，第 4–6 頁，近期記憶與 feature-space pseudorehearsal。
- [LwF](https://arxiv.org/abs/1606.09282)，第 4–6 頁。
- [iCaRL](https://arxiv.org/abs/1611.07725)，第 2–4 頁。""")
    code("""results = {
    "memory": memory, "task_weights_equal": equal_weights, "task_weights_fixed_half": fixed_weights,
    "scalar": scalar, "study": study, "output_head": head,
    "lwf_temperature": lwf_temperature, "lwf_training": lwf,
    "icarl_target_step": icarl_step, "icarl_exemplars": exemplars,
    "figures": figure_paths,
    "runtime": {"torch": torch.__version__, "device": "cpu", "dtype": "float64"},
    "source_map": {
        "video": {"id": "UgLx4rjcCO8", "seconds": [0, 278.709116]},
        "official_slides": [19, 20],
        "DGR": "PDF3–5; generator/solver independent updates, Eq1 mixing ratio",
        "LwF": "PDF4–6; new-input old targets, warm-up, original unscaled temperature CE",
        "iCaRL": "PDF2–4; sigmoid BCE, exemplars, normalized means and herding",
        "FearNet": "PDF4–6; referenced architecture, separate from this VAE implementation"
    }
}
(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
print({"saved": (OUT / "results.json").as_posix(), "figures": figure_paths})""")
    nb=nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec={"display_name":"Python 3","language":"python","name":"python3"}
    nb.metadata.language_info={"name":"python","version":"3.12"}
    return nb


def main():
    import sys
    import shutil
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    nb=make_notebook()
    km=KernelManager(kernel_name="python3")
    km.kernel_spec.argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"]
    client=NotebookClient(nb,km=km,timeout=600,resources={"metadata":{"path":str(ROOT)}})
    client.execute()
    path=ROOT/"notebooks/lifelong-replay-2019.ipynb"
    nbformat.write(nb,path)
    out=ROOT/"experiments/output/lifelong-replay-2019"
    result=json.loads((out/"notebook/results.json").read_text(encoding="utf-8"))
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    destination=ROOT/"assets/figures/lifelong-replay-2019"
    destination.mkdir(parents=True,exist_ok=True)
    for p in (out/"notebook/figures").glob("*.png"):
        shutil.copyfile(p,destination/p.name)
    print(json.dumps({
        "notebook":path.relative_to(ROOT).as_posix(),"cells":len(nb.cells),
        "code_cells":sum(c.cell_type=="code" for c in nb.cells),
        "execution_counts":[c.execution_count for c in nb.cells if c.cell_type=="code"],
        "error_outputs":sum(o.output_type=="error" for c in nb.cells for o in c.get("outputs",[])),
        "inline_pngs":sum("image/png" in o.get("data",{}) for c in nb.cells for o in c.get("outputs",[])),
        "accuracy_matrices":{k:v["accuracy_matrix"] for k,v in result["study"]["arms"].items()},
        "figures":[p.name for p in destination.glob("*.png")],
    },ensure_ascii=False))


if __name__=="__main__":
    main()
