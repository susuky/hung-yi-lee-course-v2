"""Gaussian classification: eight points, then the original Pokemon CSV."""
from pathlib import Path
import csv
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/classification-2016"
FIG = ROOT / "assets/experiments/classification-2016"
DATA = ROOT / "sources/data/pokemon-classification-2016/Pokemon.csv"

def fit_gaussian(X, y, shared=False, diagonal=False):
    groups = [X[y == k] for k in range(2)]
    counts = np.array([len(g) for g in groups])
    means = np.array([g.mean(axis=0) for g in groups])
    covs = np.array([(g - m).T @ (g - m) / len(g)
                     for g, m in zip(groups, means)])
    if shared:
        pooled = np.einsum("k,kij->ij", counts, covs) / len(X)
        covs = np.repeat(pooled[None, :, :], 2, axis=0)
    if diagonal:
        covs = np.array([np.diag(np.diag(c)) for c in covs])
    return dict(counts=counts, priors=counts / counts.sum(),
                means=means, covs=covs)

def log_density(X, mean, cov):
    X = np.atleast_2d(X)
    delta = X - mean
    logdet = np.linalg.slogdet(cov)[1]
    mahal = np.einsum("ni,in->n", delta, np.linalg.solve(cov, delta.T))
    return -0.5 * (X.shape[1] * np.log(2 * np.pi) + logdet + mahal)

def log_scores(model, X):
    return np.column_stack([
        log_density(X, mean, cov) + np.log(prior)
        for mean, cov, prior in zip(model["means"], model["covs"], model["priors"])
    ])

def posterior(model, X):
    score = log_scores(model, X)
    return np.exp(score - np.logaddexp(score[:, :1], score[:, 1:2]))

def linear_parameters(model):
    m1, m2 = model["means"]
    cov = model["covs"][0]
    w = np.linalg.solve(cov, m1 - m2)
    b = (-0.5 * m1 @ np.linalg.solve(cov, m1)
         + 0.5 * m2 @ np.linalg.solve(cov, m2)
         + np.log(model["priors"][0] / model["priors"][1]))
    return w, b

def joint_log_likelihood(model, X, y):
    return log_scores(model, X)[np.arange(len(y)), y].sum()

def model_results(model, X, y, Xtest, ytest):
    p_train = posterior(model, X)
    p_test = posterior(model, Xtest)
    pred_train = np.where(p_train[:, 0] > 0.5, 0, 1)
    pred_test = np.where(p_test[:, 0] > 0.5, 0, 1)
    cm = [[int(np.sum((ytest == a) & (pred_test == b))) for b in range(2)]
          for a in range(2)]
    return dict(**model, train_correct=int(np.sum(pred_train == y)),
                train_total=len(y), train_accuracy=float(np.mean(pred_train == y)),
                test_correct=int(np.sum(pred_test == ytest)), test_total=len(ytest),
                test_accuracy=float(np.mean(pred_test == ytest)),
                test_confusion_rows_actual_columns_predicted=cm,
                test_posterior=p_test,
                test_predicted=pred_test,
                train_joint_log_likelihood=joint_log_likelihood(model, X, y))

def jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x

def toy_example():
    X = np.array([[-3., -2.], [-3., 2.], [-1., -2.], [-1., 2.],
                  [4., 1.], [2., 1.], [0., -1.], [2., -1.]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    separate = fit_gaussian(X, y)
    shared = fit_gaussian(X, y, shared=True)
    diagonal = fit_gaussian(X, y, diagonal=True)
    probe = np.array([[-0.1, 0.]])
    w, b = linear_parameters(shared)
    logq = log_scores(separate, probe)[0]
    logl = log_scores(shared, probe)[0]
    precision = np.array([np.linalg.solve(c, np.eye(2)) for c in separate["covs"]])
    A = 0.5 * (precision[1] - precision[0])
    v = precision[0] @ separate["means"][0] - precision[1] @ separate["means"][1]
    constant = -np.log(2.)
    scale_ll = []
    for factor in [0.5, 1., 4 / 3, 2.]:
        m = dict(separate, covs=separate["covs"] * factor)
        scale_ll.append(dict(scale=factor,
                             joint_log_likelihood=joint_log_likelihood(m, X, y)))
    prior_cases = []
    for pi in [1/3, 1/2, 2/3]:
        m = dict(shared, priors=np.array([pi, 1-pi]))
        wp, bp = linear_parameters(m)
        prior_cases.append(dict(prior_class1=pi, w=wp, b=bp,
            boundary_x1_at_x2_zero=-bp/wp[0],
            boundary_x2_intercept=-bp/wp[1], probe_posterior=posterior(m, probe)[0]))
    total_cov = (X-X.mean(axis=0)).T @ (X-X.mean(axis=0))/len(X)
    candidate_ll = []
    for name, m, c in [
        ("class1_fitted", separate["means"][0], separate["covs"][0]),
        ("class1_shifted_mean", np.array([0., 0.]), separate["covs"][0]),
        ("class1_double_covariance", separate["means"][0], 2*separate["covs"][0])
    ]:
        candidate_ll.append(dict(name=name, mean=m, covariance=c,
            class1_log_likelihood=log_density(X[:4], m, c).sum()))
    return dict(X=X, y=y, class_names=["C1", "C2"], separate=separate,
                shared=shared, diagonal=diagonal,
                class2_centered=X[4:]-separate["means"][1],
                class2_outer_product_sum=(X[4:]-separate["means"][1]).T @
                                        (X[4:]-separate["means"][1]),
                total_covariance=total_cov,
                between_class_covariance=total_cov-shared["covs"][0],
                probe=probe[0], probe_separate_log_scores=logq,
                probe_separate_log_odds=logq[0]-logq[1],
                probe_separate_posterior=posterior(separate, probe)[0],
                probe_shared_log_scores=logl, probe_shared_log_odds=logl[0]-logl[1],
                probe_shared_posterior=posterior(shared, probe)[0],
                probe_diagonal_posterior=posterior(diagonal, probe)[0],
                separate_mahalanobis=[float((probe[0]-mu) @ np.linalg.solve(cov, probe[0]-mu))
                                       for mu,cov in zip(separate["means"],separate["covs"])],
                separate_densities=np.exp([log_density(probe,mu,cov)[0]
                                          for mu,cov in zip(separate["means"],separate["covs"])]),
                w=w,b=b,quadratic_A=A,quadratic_v=v,quadratic_constant=constant,
                prior_cases=prior_cases,scale_likelihood=scale_ll,
                likelihood_candidates=candidate_ll,
                train_separate_posterior=posterior(separate,X),
                train_shared_posterior=posterior(shared,X),
                parameter_counts={"D2_separate":11,"D2_shared":8,
                                  "D6_separate":55,"D6_shared":34,
                                  "D6_diagonal":25,"D7_separate":71,"D7_shared":43})

def pokemon_example():
    with DATA.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    names = ["Water","Normal"]
    base = ["HP","Attack","Defense","Sp. Atk","Sp. Def","Speed"]
    two = ["Defense","Sp. Def"]
    chosen = [r for r in rows if r["Type 1"] in names]
    train = [r for r in chosen if int(r["#"]) < 400]
    test = [r for r in chosen if int(r["#"]) >= 400]
    def matrix(rr, features):
        return np.array([[float(r[f]) for f in features] for r in rr])
    y = np.array([names.index(r["Type 1"]) for r in train])
    yt = np.array([names.index(r["Type 1"]) for r in test])
    models = {}
    for label, features, shared, diagonal in [
        ("2d_separate",two,False,False),("2d_shared",two,True,False),
        ("6d_separate",base,False,False),("6d_shared",base,True,False),
        ("6d_diagonal",base,False,True)]:
        X, Xt = matrix(train,features), matrix(test,features)
        model = fit_gaussian(X,y,shared=shared,diagonal=diagonal)
        result = model_results(model,X,y,Xt,yt)
        result["features"] = features
        if shared:
            result["w"],result["b"] = linear_parameters(model)
        models[label] = result
    seven = ["Total"]+base
    X7=matrix(train,seven)
    rel=np.array([1.,-1.,-1.,-1.,-1.,-1.,-1.])
    singular=[]
    for k in range(2):
        g=X7[y==k]; centered=g-g.mean(axis=0)
        cov=centered.T@centered/len(g)
        cov6=models["6d_separate"]["covs"][k]
        singular.append(dict(class_name=names[k], rank7=int(np.linalg.matrix_rank(cov)),
            eigenvalues7=np.linalg.eigvalsh(cov), covariance_times_relation=cov@rel,
            rank6=int(np.linalg.matrix_rank(cov6)), eigenvalues6=np.linalg.eigvalsh(cov6)))
    # The slide's new input is Tirtouga, #564: Defense 103, Sp. Def 45.
    tirtouga=[r for r in chosen if r["Name"]=="Tirtouga"][0]
    probes=[]
    for label in ["2d_separate","2d_shared","6d_separate","6d_shared","6d_diagonal"]:
        m=models[label]; xp=matrix([tirtouga],m["features"])
        probes.append(dict(model=label, x=xp[0], posterior=posterior(m,xp)[0]))
    return dict(all_rows=len(rows),selected_rows=len(chosen), class_names=names,
        train_count=len(train),test_count=len(test),
        train_class_counts=[int(np.sum(y==k)) for k in range(2)],
        test_class_counts=[int(np.sum(yt==k)) for k in range(2)],
        split="Type 1 in {Water, Normal}; train # < 400; test # >= 400; keep forms as rows",
        all_rows_total_equals_sum_of_six=all(int(r["Total"])==sum(int(r[f]) for f in base) for r in rows),
        linear_relation_coefficients=rel, train_relation_max_absolute=float(abs(X7@rel).max()),
        singularity=singular, models=models, tirtouga=tirtouga,tirtouga_predictions=probes,
        train_rows=[{"id":int(r["#"]),"name":r["Name"],"class":r["Type 1"]} for r in train],
        test_rows=[{"id":int(r["#"]),"name":r["Name"],"class":r["Type 1"]} for r in test],
        X2=matrix(train,two), X2test=matrix(test,two), y=y,ytest=yt,
        id400=[r for r in chosen if int(r["#"])==400])

def save_fig(fig, name):
    from PIL import Image
    FIG.mkdir(parents=True,exist_ok=True)
    png=FIG/(name+".png")
    fig.savefig(png,dpi=150,bbox_inches="tight",facecolor="white")
    with Image.open(png) as im:
        im.save(FIG/(name+".webp"),quality=92)
    plt.close(fig)

def make_figures(toy, pokemon):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False})
    colors=["#1769aa","#c75b12"]; markers=["o","^"]
    X,y=toy["X"],toy["y"]
    fig,ax=plt.subplots(figsize=(8.5,5.5))
    gx,gy=np.meshgrid(np.linspace(-5,5,280),np.linspace(-5,5,280)); grid=np.c_[gx.ravel(),gy.ravel()]
    for k in range(2):
        ax.scatter(X[y==k,0],X[y==k,1],c=colors[k],marker=markers[k],s=75,label=f"C{k+1}: 4 points")
        mu,cov=toy["separate"]["means"][k],toy["separate"]["covs"][k]
        dd=grid-mu; mahal=np.einsum("ni,in->n",dd,np.linalg.solve(cov,dd.T)).reshape(gx.shape)
        cs=ax.contour(gx,gy,mahal,levels=[1,4],colors=[colors[k]],linestyles=["solid","dashed"])
        ax.clabel(cs,fmt={1:r"$r^2=1$",4:r"$r^2=4$"},fontsize=9)
        ax.scatter(*mu,c=colors[k],marker="x",s=130,linewidths=3)
        ax.annotate(f"mean ({mu[0]:g}, {mu[1]:g})",mu,xytext=(8,8),textcoords="offset points",color=colors[k])
    ax.set(xlim=(-5,5),ylim=(-4.5,4.5),xlabel=r"$x_1$",ylabel=r"$x_2$",
           title="Eight points give two different covariance shapes")
    ax.set_aspect("equal");ax.legend(loc="lower right");fig.tight_layout()
    save_fig(fig,"eight-points")

    fig,axs=plt.subplots(1,2,figsize=(11,5.2),layout="constrained")
    for ax,name,label in zip(axs,["separate","shared"],["Separate covariance (QDA)","Shared covariance (LDA)"]):
        p=posterior(toy[name],grid)[:,0].reshape(gx.shape)
        im=ax.contourf(gx,gy,p,levels=np.linspace(0,1,21),cmap="RdBu",vmin=0,vmax=1)
        ax.contour(gx,gy,p,levels=[.5],colors="black",linewidths=2)
        for k in range(2):
            ax.scatter(X[y==k,0],X[y==k,1],c=colors[k],marker=markers[k],s=48,edgecolor="white",linewidth=.7)
        ax.scatter(*toy["probe"],marker="*",c="#000000",s=140,zorder=5)
        pp=posterior(toy[name],np.array([toy["probe"]]))[0,0]
        ax.text(.03,.97,f"P(C1 | (-0.1,0)) = {pp:.4f}",transform=ax.transAxes,va="top",
                bbox={"facecolor":"white","alpha":.9,"edgecolor":"none"})
        ax.set(xlim=(-4.5,4.5),ylim=(-4,4),xlabel=r"$x_1$",ylabel=r"$x_2$",title=label)
        ax.set_aspect("equal")
    fig.colorbar(im,ax=axs,label="P(C1 | x)",shrink=.75)
    save_fig(fig,"posterior-boundaries")

    fig,ax=plt.subplots(figsize=(8.5,5))
    xx=np.linspace(-1.8,1.8,300)
    pp_grid=np.c_[xx,np.zeros_like(xx)]
    styles=["dashed","solid","dotted"]
    for case,style in zip(toy["prior_cases"],styles):
        pi=case["prior_class1"]; model=dict(toy["shared"],priors=np.array([pi,1-pi]))
        ax.plot(xx,posterior(model,pp_grid)[:,0],linestyle=style,lw=2.5,
                label=f"prior C1 = {pi:.3f}; b = {case['b']:.3f}")
        ax.scatter(case["boundary_x1_at_x2_zero"],.5,s=65,zorder=5)
    ax.axhline(.5,c="gray",lw=1);ax.axvline(0,c="gray",lw=1,alpha=.4)
    ax.set(xlabel=r"$x_1$ (hold $x_2=0$)",ylabel="P(C1 | x)",ylim=(-.02,1.02),
           title="Changing the prior shifts the decision point")
    ax.legend();ax.grid(alpha=.15);fig.tight_layout()
    save_fig(fig,"prior-shift")

    scales=np.linspace(.35,2.2,220)
    ll=[]
    for alpha in scales:
        model=dict(toy["separate"],covs=alpha*toy["separate"]["covs"])
        ll.append(joint_log_likelihood(model,X,y))
    fig,ax=plt.subplots(figsize=(8.5,4.8))
    ax.plot(scales,ll,c=colors[0],lw=2.5)
    for a in toy["scale_likelihood"]:
        ax.scatter(a["scale"],a["joint_log_likelihood"],c=colors[1],zorder=5)
        ax.annotate(f"{a['scale']:.3f}: {a['joint_log_likelihood']:.3f}",
                    (a["scale"],a["joint_log_likelihood"]),xytext=(6,-16),textcoords="offset points",fontsize=10)
    ax.axvline(1,c="gray",ls="--",lw=1)
    ax.set(xlabel=r"Covariance scale $\alpha$",ylabel="Joint log likelihood (8 labeled points)",
           title=r"MLE uses $N_k$: the maximum is at $\alpha=1$")
    ax.grid(alpha=.15);fig.tight_layout()
    save_fig(fig,"likelihood-scale")

    gx,gy=np.meshgrid(np.linspace(0,200,260),np.linspace(0,180,260)); grid=np.c_[gx.ravel(),gy.ravel()]
    fig,axs=plt.subplots(1,2,figsize=(11,5.2),layout="constrained")
    Xt,yt=pokemon["X2test"],pokemon["ytest"]
    for ax,key,title in zip(axs,["2d_separate","2d_shared"],["Separate covariance","Shared covariance"]):
        model=pokemon["models"][key]
        p=posterior(model,grid)[:,0].reshape(gx.shape)
        ax.contourf(gx,gy,p,levels=[0,.5,1],colors=["#f5dfc8","#d4e8f7"],alpha=.9)
        ax.contour(gx,gy,p,levels=[.5],colors="black",linewidths=1.8)
        for k in range(2):
            ax.scatter(Xt[yt==k,0],Xt[yt==k,1],c=colors[k],marker=markers[k],s=42,
                       label=pokemon["class_names"][k],edgecolor="white",linewidth=.5)
        ax.set(xlim=(0,200),ylim=(0,180),xlabel="Defense",ylabel="Sp. Def",
               title=f"{title}\nHeld out: {model['test_correct']}/{model['test_total']} correct")
        ax.legend(loc="upper right")
    save_fig(fig,"pokemon-test-boundaries")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    toy=toy_example();pokemon=pokemon_example()
    boxes={"prior":[2/3,1/3],"blue_given_box":[4/5,2/5],
           "joint_blue":[8/15,2/15],"blue_total":2/3,
           "box1_given_blue":4/5,"green_total":1/3,"box1_given_green":2/5}
    density={"sigma":.1,"density_at_mean":1/(math.sqrt(2*math.pi)*.1),
             "interval":[-.05,.05],"interval_probability":math.erf(.05/(.1*math.sqrt(2)))}
    result={"toy":toy,"pokemon":pokemon,"boxes":boxes,"density":density}
    (OUT/"results.json").write_text(json.dumps(jsonable(result),ensure_ascii=False,indent=2),encoding="utf-8")
    make_figures(toy,pokemon)
    print(json.dumps(jsonable({"toy_probe":{k:v for k,v in toy.items() if k.startswith("probe") or k in ["w","b","total_covariance","scale_likelihood","likelihood_candidates","prior_cases"]},
         "pokemon_counts":[pokemon["train_class_counts"],pokemon["test_class_counts"]],
         "pokemon_results":{k:{x:m[x] for x in ["train_correct","train_total","test_correct","test_total","test_confusion_rows_actual_columns_predicted"]} for k,m in pokemon["models"].items()},
         "pokemon_shared_2d":{k:pokemon["models"]["2d_shared"][k] for k in ["means","covs","w","b"]},
         "ranks":[[r["rank7"],r["rank6"]] for r in pokemon["singularity"]],
         "tirtouga":pokemon["tirtouga_predictions"],"density":density}),ensure_ascii=False,indent=2))
if __name__=="__main__":
    main()
