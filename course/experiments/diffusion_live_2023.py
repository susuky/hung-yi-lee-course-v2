"""Small numeric examples for the 2023-04-07 diffusion live questions.

Run from the project root:
  .qa/torch-env/Scripts/python.exe experiments/diffusion_live_2023.py

The examples use Gaussian algebra and 5,000 pairs for a scatter plot.
No model is trained.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/diffusion-live-2023"
ASSETS = ROOT / "assets/diagrams/diffusion-live-2023"
COLORS = ["#176b87", "#b85c2c", "#7655a5"]


def joint_examples(n=5000, seed=20230407):
    x0, beta1, beta2 = 0.8, 0.1, 0.2
    a1, a2 = 1-beta1, 1-beta2
    ab1, ab2 = a1, a1*a2
    means = np.sqrt([ab1, ab2])*x0
    variances = 1-np.array([ab1, ab2])
    rng = np.random.default_rng(seed)
    z1, z2 = rng.normal(size=(2,n))
    x1 = means[0]+np.sqrt(variances[0])*z1
    x2_markov = np.sqrt(a2)*x1+np.sqrt(beta2)*z2
    x2_independent = means[1]+np.sqrt(variances[1])*z2
    x2_shared = means[1]+np.sqrt(variances[1])*z1
    covariances = [
        np.sqrt(ab2/ab1)*(1-ab1),
        0.0,
        np.sqrt((1-ab1)*(1-ab2)),
    ]
    obs = float(means[1]-0.4*np.sqrt(variances[1]))
    names = ["markov", "independent", "shared"]
    pairs = [np.column_stack([x1,x2]) for x2 in
             [x2_markov,x2_independent,x2_shared]]
    rows=[]
    for name,cov,xy in zip(names,covariances,pairs):
        posterior_mean = float(means[0]+cov/variances[1]*(obs-means[1]))
        # The shared-noise case is deterministic after x2 and x0 are given.
        posterior_var = 0.0 if name=="shared" else float(variances[0]-cov*cov/variances[1])
        rows.append(dict(name=name,
            covariance=float(cov),
            correlation=float(cov/np.sqrt(np.prod(variances))),
            sample_mean=xy.mean(axis=0).tolist(),
            sample_variance=xy.var(axis=0).tolist(),
            sample_covariance=float(np.cov(xy.T,ddof=0)[0,1]),
            sample_correlation=float(np.corrcoef(xy.T)[0,1]),
            conditional_mean=posterior_mean,
            conditional_variance=posterior_var))
    z1_one,z2_one=0.5,-1.0
    epsilon2=(np.sqrt(a2*beta1)*z1_one+np.sqrt(beta2)*z2_one)/np.sqrt(1-ab2)
    x1_one=np.sqrt(a1)*x0+np.sqrt(beta1)*z1_one
    sequential=np.sqrt(a2)*x1_one+np.sqrt(beta2)*z2_one
    direct=np.sqrt(ab2)*x0+np.sqrt(1-ab2)*epsilon2
    result=dict(x0=x0,beta1=beta1,beta2=beta2,abar=[ab1,ab2],
        marginal_mean=means.tolist(),marginal_variance=variances.tolist(),
        conditional_x2=obs,sample_count=n,seed=seed,cases=rows,
        aggregate_noise=dict(z1=z1_one,z2=z2_one,epsilon2=float(epsilon2),
            correlation_with_z1=float(np.sqrt(a2*beta1/(1-ab2))),
            correlation_with_z2=float(np.sqrt(beta2/(1-ab2))),
            sequential_x2=float(sequential),direct_x2=float(direct)))
    return result,pairs


def schedule_examples():
    beta=np.linspace(1e-4,0.02,1000)
    abar=np.r_[1.0,np.cumprod(1-beta)]
    selected=np.arange(0,1001,50)
    thin_beta=beta[selected[1:]-1]
    thin_abar=np.r_[1.0,np.cumprod(1-thin_beta)]
    jump_beta=1-abar[selected[1:]]/abar[selected[:-1]]
    recomposed_abar=np.r_[1.0,np.cumprod(1-jump_beta)]
    rows=[]
    for s,t in [(50,100),(450,500),(950,1000)]:
        rows.append(dict(s=s,t=t,abar_s=float(abar[s]),abar_t=float(abar[t]),
            beta_t=float(beta[t-1]),effective_beta=float(1-abar[t]/abar[s])))
    s,t=450,500
    clean,eps=0.8,-0.4
    xt=np.sqrt(abar[t])*clean+np.sqrt(1-abar[t])*eps
    predicted_x0=(xt-np.sqrt(1-abar[t])*eps)/np.sqrt(abar[t])
    # DDIM eta=0: keep the original time labels and both original abar values.
    xs=np.sqrt(abar[s])*predicted_x0+np.sqrt(1-abar[s])*eps
    # A common error: insert the t-th one-step coefficients for a 50-step jump.
    wrong=np.sqrt(abar[t-1])*predicted_x0+np.sqrt(1-abar[t-1])*eps
    result=dict(T=1000,beta_start=1e-4,beta_end=.02,spacing=50,
        selected_times=selected.tolist(),rows=rows,
        original_final_abar=float(abar[-1]),
        thin_beta_final_abar=float(thin_abar[-1]),
        merged_beta_final_abar=float(recomposed_abar[-1]),
        two_step_merge=dict(beta2=.2,beta3=.3,effective_beta=1-.8*.7,
            first_noise_contribution=.7*.2,second_noise_contribution=.3),
        ddim_jump=dict(s=s,t=t,clean=clean,epsilon=eps,xt=float(xt),
            predicted_x0=float(predicted_x0),xs=float(xs),
            one_step_result=float(wrong),
            sigma2_eta1=float((1-abar[s])/(1-abar[t])*(1-abar[t]/abar[s]))))
    return result,selected,abar[selected],thin_abar,recomposed_abar


def square_root_example(steps=60):
    beta=.1
    proper=np.ones(steps+1)
    linear=np.zeros(steps+1)
    linear[0]=1.0
    for t in range(1,steps+1):
        linear[t]=(1-beta)**2*linear[t-1]+beta**2
    result=dict(beta=beta,initial_variance=1.0,
        proper_coefficients=[float(np.sqrt(1-beta)),float(np.sqrt(beta))],
        proper_next_variance=(1-beta)+beta,
        linear_coefficients=[1-beta,beta],
        linear_next_variance=(1-beta)**2+beta**2,
        linear_stationary_variance=beta**2/(1-(1-beta)**2),
        values=[dict(t=t,proper_variance=float(proper[t]),linear_variance=float(linear[t]))
                for t in [0,1,5,10,20,60]])
    return result,proper,linear


def categorical_example():
    # Explicit uniforms make the first-round randomness visible.
    probs=np.array([[.7,.2,.1],[.1,.6,.3],[.2,.2,.6]])
    uniforms=np.array([[.15,.65,.8],[.85,.05,.3]])
    tokens=(uniforms[:,:,None] > np.cumsum(probs,axis=1)[None,:,:]).sum(axis=-1)
    return dict(probabilities=probs.tolist(),uniforms=uniforms.tolist(),
        sampled_ids=tokens.tolist(),greedy_ids=probs.argmax(axis=1).tolist())


def save_figures(joint,pairs,schedule,selected,original,thin,recomposed,roots,proper,linear):
    ASSETS.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,
        "axes.titlesize":14,"axes.labelsize":12,"figure.facecolor":"white"})
    titles=["Stepwise Markov","Fresh noise at each time","One shared noise"]
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.5),sharex=True,sharey=True,layout="constrained")
    for ax,title,row,xy,color in zip(axs,titles,joint["cases"],pairs,COLORS):
        ax.scatter(xy[:,0],xy[:,1],s=5,alpha=.17,color=color,rasterized=True)
        ax.axhline(joint["conditional_x2"],ls="--",color="#30343b",lw=1)
        ax.set(xlabel="x1",title=title,xlim=(-.5,2),ylim=(-1.4,2.8))
        ax.text(.04,.96,f"corr = {row['correlation']:.3f}",transform=ax.transAxes,va="top",
            bbox=dict(facecolor="white",edgecolor="none",alpha=.9))
        ax.grid(alpha=.15)
    axs[0].set_ylabel("x2")
    fig.savefig(ASSETS/"three-joints.png",dpi=150)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,5.6),layout="constrained")
    grid=np.linspace(-.2,1.6,500)
    for row,label,color in zip(joint["cases"][:2],titles[:2],COLORS[:2]):
        m,v=row["conditional_mean"],row["conditional_variance"]
        density=np.exp(-.5*(grid-m)**2/v)/np.sqrt(2*np.pi*v)
        ax.plot(grid,density,label=f"{label}: mean={m:.3f}, var={v:.3f}",color=color,lw=2.5)
    point=joint["cases"][2]["conditional_mean"]
    ax.axvline(point,color=COLORS[2],ls="--",lw=2,
        label=f"Shared noise: point mass at {point:.3f}")
    ax.set(xlabel="x1",ylabel="Conditional density",
        title=f"Given x0 = 0.8 and x2 = {joint['conditional_x2']:.3f}")
    ax.legend(frameon=False,fontsize=10,loc="upper center",bbox_to_anchor=(.5,-.16))
    ax.grid(alpha=.15)
    fig.savefig(ASSETS/"conditional-distributions.png",dpi=150)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,4.7),layout="constrained")
    ax.plot(selected,original,color=COLORS[0],lw=3,label="Original 1000-step schedule")
    ax.plot(selected,thin,color=COLORS[1],lw=2.5,label="Keep every 50th beta, then multiply")
    ax.scatter(selected,recomposed,marker="x",s=38,color=COLORS[2],
        label="Merge each 50-step block")
    ax.set(xlabel="Original time t",ylabel="Cumulative signal coefficient (abar)",
        title="20 retained times: two very different noise schedules",ylim=(-.03,1.04))
    ax.legend(frameon=False,fontsize=10)
    ax.grid(alpha=.2)
    fig.savefig(ASSETS/"skip-schedule.png",dpi=150)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,4.7),layout="constrained")
    ax.plot(proper,color=COLORS[0],lw=3,label="sqrt(0.9) x + sqrt(0.1) z")
    ax.plot(linear,color=COLORS[1],lw=2.5,label="0.9 x + 0.1 z")
    ax.axhline(roots["linear_stationary_variance"],color=COLORS[1],ls=":",lw=1.5)
    ax.set(xlabel="Step",ylabel="Variance",title="Independent x and z: coefficients get squared",
        xlim=(0,len(linear)-1),ylim=(0,1.06))
    ax.legend(frameon=False,fontsize=11)
    ax.grid(alpha=.2)
    fig.savefig(ASSETS/"square-root-variance.png",dpi=150)
    plt.close(fig)


def main():
    joint,pairs=joint_examples()
    schedule,selected,original,thin,recomposed=schedule_examples()
    roots,proper,linear=square_root_example()
    result=dict(title="Diffusion live 2023: joint paths, skipped steps, and noise scale",
        joint=joint,schedule=schedule,square_root=roots,categorical=categorical_example())
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    save_figures(joint,pairs,schedule,selected,original,thin,recomposed,roots,proper,linear)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__ == "__main__":
    main()
