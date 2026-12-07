"""Numerical companion to the 2023-04-28 LLM guest lecture.

Sources and dates are recorded in the companion source-reading JSON.
The watermark examples use an explicitly fixed list of token labels.
"""
from pathlib import Path
import ast
import contextlib
import io
import itertools
import json
import math

import numpy as np
from scipy.special import softmax
from scipy.stats import binom, kendalltau, norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
A, B, E, ALPHA, BETA = 406.4, 410.7, 1.62, .336, .283
G = ((ALPHA*A)/(BETA*B)) ** (1/(ALPHA+BETA))
K_MIN = (BETA/(ALPHA+BETA)) ** (1/ALPHA)

def loss(N, D):
    return E + A/N**ALPHA + B/D**BETA

def optimum(C):
    return G*(C/6)**(BETA/(ALPHA+BETA)), (C/6)**(ALPHA/(ALPHA+BETA))/G

def scale_data(k_n):
    return (1-(BETA/ALPHA)*(k_n**(-ALPHA)-1))**(-1/BETA)

def tradeoff(k_n, C=1.62e20):
    N, D = optimum(C)
    k_d = scale_data(k_n)
    new_N, new_D = k_n*N, k_d*D
    return dict(k_n=k_n, k_d=k_d, compute_ratio=k_n*k_d,
                overhead_percent=100*(k_n*k_d-1),
                base_N=N, base_D=D, new_N=new_N, new_D=new_D,
                original_loss=loss(N,D), new_loss=loss(new_N,new_D))

def pair_counts(x, y):
    counts = dict(concordant=0, discordant=0, tied_x_only=0,
                  tied_y_only=0, tied_both=0)
    pairs = []
    for i,j in itertools.combinations(range(len(x)), 2):
        dx, dy = x[j]-x[i], y[j]-y[i]
        if dx == 0 and dy == 0: key="tied_both"
        elif dx == 0: key="tied_x_only"
        elif dy == 0: key="tied_y_only"
        elif dx*dy > 0: key="concordant"
        else: key="discordant"
        counts[key] += 1
        pairs.append(dict(pair=chr(65+i)+chr(65+j), i=i,j=j,
                          dx=float(dx),dy=float(dy),kind=key))
    c,d,tx,ty=(counts[k] for k in
               ["concordant","discordant","tied_x_only","tied_y_only"])
    tau_b=(c-d)/math.sqrt((c+d+tx)*(c+d+ty))
    tau_a=(c-d)/math.comb(len(x),2)
    return dict(x=list(x),y=list(y),counts=counts,pairs=pairs,
                tau_b=tau_b,tau_a=tau_a, scipy_tau_b=float(kendalltau(x,y,variant="b").statistic))

def detection_example():
    original=-2.0
    perturbed=np.array([-2.1,-2.2,-2.4,-2.3])
    mean=float(perturbed.mean())
    raw=original-mean
    population_std=float(perturbed.std(ddof=0))
    sample_std=float(perturbed.std(ddof=1))
    return dict(original=original,perturbed=perturbed.tolist(),mean=mean,raw=raw,
                paper_sample_std=sample_std,code_population_std=population_std,
                paper_normalized=raw/sample_std,code_normalized=raw/population_std,
                sample_standard_error=sample_std/2,
                score_if_incorrectly_dividing_by_standard_error=raw/(sample_std/2))

def watermark_example():
    T,K,gamma=100,80,.5
    z=(K-gamma*T)/math.sqrt(T*gamma*(1-gamma))
    exact_num=sum(math.comb(T,k) for k in range(K,T+1))
    exact_den=2**T
    # A fixed list is enough to calculate the logit and probability changes.
    tokens=["A","B","C","D"]
    green=np.array([False,True,False,True])
    p=np.array([.6,.2,.15,.05])
    delta=math.log(2)
    logits=np.log(p)
    adjusted_logits=logits+delta*green
    soft=softmax(adjusted_logits)
    hard=p*green/(p*green).sum()
    low_entropy=np.array([.99,.01])
    low_soft=softmax(np.log(low_entropy)+delta*np.array([0,1]))
    uniform=np.full(4,.25)
    uniform_soft=softmax(np.log(uniform)+delta*green)
    z1000=(600-.5*1000)/math.sqrt(1000*.5*.5)
    return dict(T=T,green_count=K,gamma=gamma,z=z,
                gaussian_one_sided_p=float(norm.sf(z)),
                exact_binomial_p=exact_num/exact_den,
                scipy_exact_binomial_p=float(binom.sf(K-1,T,gamma)),
                exact_numerator=str(exact_num),exact_denominator=str(exact_den),
                tokens=tokens,fixed_green_tokens=["B","D"],original_probabilities=p.tolist(),
                delta=delta,logits=logits.tolist(),adjusted_logits=adjusted_logits.tolist(),
                soft_probabilities=soft.tolist(),hard_probabilities=hard.tolist(),
                original_green_probability=float(p[green].sum()),
                soft_green_probability=float(soft[green].sum()),
                low_entropy_original=low_entropy.tolist(),low_entropy_soft=low_soft.tolist(),
                uniform_original=uniform.tolist(),uniform_soft=uniform_soft.tolist(),
                original_paper_edit_example=dict(T=1000,edited_tokens=200,
                    minimum_green_in_token_substitution_model=600,z=z1000,
                    gaussian_one_sided_p=float(norm.sf(z1000))),
                observed_K60_of_T100_z=(60-50)/5,
                paper_figure1_as_captioned=dict(T=36,K=28,gamma=.25,delta=2,
                    caption_expected_green=9, printed_z=7.4,printed_p=6e-14,
                    recomputed_z=(28-9)/math.sqrt(36*.25*.75),
                    recomputed_normal_p=float(norm.sf((28-9)/math.sqrt(36*.25*.75))),
                    exact_binomial_p=float(binom.sf(27,36,.25))))

def original_numeric_run():
    path=ROOT/"sources/code/ml2023-llm-guest/chinchilla_analysis-20230406.ipynb"
    notebook=json.loads(path.read_text(encoding="utf-8"))
    namespace={}
    records=[]
    for i,cell in enumerate(notebook["cells"]):
        source="".join(cell.get("source",[]))
        scope="entire code cell"
        if i==5:
            source=source.split("fig = px.line")[0].replace("import plotly.express as px\n","")
            scope="original numerical prefix through pandas DataFrame; Plotly presentation omitted"
        capture=io.StringIO()
        with contextlib.redirect_stdout(capture):
            tree=ast.parse(source)
            if tree.body and isinstance(tree.body[-1],ast.Expr):
                last=tree.body.pop()
                exec(compile(tree,f"<original cell {i}>","exec"),namespace)
                value=eval(compile(ast.Expression(last.value),f"<original cell {i}>","eval"),namespace)
                if value is not None: print(repr(value))
            else:
                exec(compile(tree,f"<original cell {i}>","exec"),namespace)
        records.append(dict(cell=i,scope=scope,stdout=capture.getvalue()))
    (OUT/"original-scaling-numeric-output.txt").write_text(
        "\n".join("CELL "+str(r["cell"])+" — "+r["scope"]+"\n"+r["stdout"] for r in records),
        encoding="utf-8")
    (OUT/"original-scaling-numeric-cells.json").write_text(
        json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
    original_curve=[]
    for k in [.175,.25,.3052,.4,.5,.75,1,1.5,2,3,4,5]:
        kd,ratio=namespace["calc_compute_increase"](1.23e18,k)
        original_curve.append(dict(k_n=k,k_d=kd,compute_ratio=ratio))
    return dict(source=str(path.relative_to(ROOT)).replace("\\","/"),
                cells=9,fully_executed_cells=[0,1,2,3,4,6,7,8],
                numeric_prefix_executed_cells=[5], original_curve=original_curve,
                original_table=namespace["data"],
                loss_40B_1000B=namespace["loss"](40e9,1000e9),
                max_curve_ratio_difference=max(abs(r["compute_ratio"]-r["k_n"]*scale_data(r["k_n"])) for r in original_curve))

def all_results(include_original=True):
    ks=[.175,.25,.3,.305,.3052,.4,.5,.75,1,1.5,2,3,4,5]
    scaling=[tradeoff(k) for k in ks]
    budgets=[]
    for C in [2.21e19,1.62e20,2.46e22,1.71e23]:
        N,D=optimum(C)
        budgets.append(dict(C=C,N=N,D=D,loss=loss(N,D),
            balance_ratio=(A/N**ALPHA)/(B/D**BETA),
            reconstructed_compute=6*N*D))
    bisection_lo,bisection_hi=.25,.4
    for _ in range(70):
        mid=(bisection_lo+bisection_hi)/2
        if mid*scale_data(mid)>2: bisection_lo=mid
        else: bisection_hi=mid
    twice_compute=(bisection_lo+bisection_hi)/2
    x=[1,2,2,3,4,4];y=[1,3,2,2,4,4]
    gx=[4,4.5,5,1,1.5,2];gy=[5,4.5,4,2,1.5,1]
    group=dict(x=gx,y=gy, first_group_mean_x=float(np.mean(gx[:3])),
        first_group_mean_y=float(np.mean(gy[:3])),
        second_group_mean_x=float(np.mean(gx[3:])),
        second_group_mean_y=float(np.mean(gy[3:])),
        first_group_tau=float(kendalltau(gx[:3],gy[:3]).statistic),
        second_group_tau=float(kendalltau(gx[3:],gy[3:]).statistic),
        pooled=pair_counts(gx,gy))
    mu0=4*math.pi*1e-7;m1=4*math.pi*1e-4;m2=4*math.pi*1.5e-4;r=.1
    magnetic=dict(m1_Wb=m1,m2_Wb=m2,r_m=r,mu0_H_per_m=mu0,
                  force_N=m1*m2/(4*math.pi*mu0*r*r),
                  equivalent_q1_A_m=m1/mu0,equivalent_q2_A_m=m2/mu0)
    data=dict(parameters=dict(A=A,B=B,E=E,alpha=ALPHA,beta=BETA,G=G),
        scaling_exponents=dict(N=BETA/(ALPHA+BETA),D=ALPHA/(ALPHA+BETA)),
        k_n_lower_bound=K_MIN, k_n_for_twice_compute=twice_compute,
        scaling=scaling,budget_table=budgets,
        maximum_fixed_loss_residual=max(abs(a["new_loss"]-a["original_loss"]) for a in scaling),
        kendall_ties=pair_counts(x,y),group_mean_example=group,
        detectgpt=detection_example(),watermark=watermark_example(),magnetic_poles=magnetic,
        cot_joint=dict(total=250,correct_factual=120,incorrect_nonfactual=104,
            incorrect_factual=9,correct_nonfactual=17,
            accuracy=137/250,factuality=129/250,agreement=224/250,
            correct_given_factual=120/129,correct_given_nonfactual=17/121))
    if include_original: data["original_notebook"]=original_numeric_run()
    return data

def figure_paths():
    return [OUT/n for n in ["01-scaling-tradeoff.png","02-kendall-pairs.png",
        "03-detectgpt-discrepancy.png","04-watermark-null-tail.png","05-soft-watermark.png"]]

def make_figures(data=None):
    if data is None: data=all_results(False)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
        "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white",
        "axes.labelcolor":"#243343","text.color":"#243343","axes.titleweight":"bold"})
    paths=figure_paths()
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.6),layout="constrained")
    k=np.linspace(.175,1.5,700)
    curve=100*(k*np.array([scale_data(t) for t in k])-1)
    axes[0].plot(k,curve,color="#146f89",linewidth=2.5)
    axes[0].axvline(K_MIN,color="#b34c42",linestyle="--",label=f"Finite-data boundary {K_MIN:.5f}")
    axes[0].set(xlabel="Model fraction  k_N",ylabel="Additional training compute (%)",
        title="Same fitted loss, extra training compute",xlim=(.07,1.5),ylim=(-15,850))
    for kn,offset in [(.3052,(.36,170)),(.5,(.58,95)),(.75,(.82,55))]:
        yy=100*(kn*scale_data(kn)-1)
        axes[0].scatter([kn],[yy],s=34,color="#b34c42",zorder=3)
        axes[0].annotate(f"{kn:g}  ->  +{yy:.2f}%",(kn,yy),xytext=offset,
            arrowprops=dict(arrowstyle="-",color="#607587"),fontsize=10)
    axes[0].legend(loc="upper right",fontsize=9)
    k2=np.linspace(K_MIN+0.003,1,700)
    axes[1].semilogy(k2,[scale_data(t) for t in k2],color="#7a4d97",linewidth=2.5)
    axes[1].axvline(K_MIN,color="#b34c42",linestyle="--")
    axes[1].axvline(.3052,color="#146f89",linestyle=":")
    axes[1].set(xlabel="Model fraction  k_N",ylabel="Training-token multiplier  k_D",
        title="Data demand diverges near 0.09736",xlim=(.07,1.02))
    axes[1].annotate("k_N = 0.3052\nk_D = 6.5572",xy=(.3052,scale_data(.3052)),
        xytext=(.42,90),arrowprops=dict(arrowstyle="-",color="#607587"))
    fig.savefig(paths[0],dpi=170);plt.close(fig)
    # Every pair is explicitly enumerated; ties are included in the picture.
    counts=data["kendall_ties"]
    colors=["#edf2f6","#1b806b","#bd473f","#d69b2d","#72748d","#b7bdc5"]
    keys=["unused","concordant","discordant","tied_x_only","tied_y_only","tied_both"]
    codes=np.zeros((6,6),int);labels={}
    short={"concordant":"C","discordant":"D","tied_x_only":"X","tied_y_only":"Y","tied_both":"XY"}
    for p in counts["pairs"]:
        codes[p["i"],p["j"]]=keys.index(p["kind"]);labels[p["i"],p["j"]]=short[p["kind"]]
    fig,ax=plt.subplots(figsize=(7.2,5.5),layout="constrained")
    ax.imshow(codes,cmap=ListedColormap(colors),vmin=0,vmax=5)
    for (i,j),v in labels.items():ax.text(j,i,v,ha="center",va="center",color="white" if v!="XY" else "#243343",weight="bold")
    ax.set_xticks(range(6),[f"{chr(65+i)}\n({counts['x'][i]}, {counts['y'][i]})" for i in range(6)])
    ax.set_yticks(range(6),[chr(65+i) for i in range(6)])
    ax.set_title("15 pairs: C=11, D=1, X=1, Y=1, XY=1\nKendall tau-b = 10 / 13")
    ax.legend(handles=[Patch(color=colors[i],label=t) for i,t in
        [(1,"Concordant"),(2,"Discordant"),(3,"Tie only in x"),(4,"Tie only in y"),(5,"Tie in both")]],
        loc="upper center",bbox_to_anchor=(.5,-.13),ncol=3,fontsize=9)
    fig.savefig(paths[1],dpi=170);plt.close(fig)
    d=data["detectgpt"]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),layout="constrained")
    axes[0].scatter(range(1,5),d["perturbed"],s=65,color="#146f89",label="Perturbed texts")
    axes[0].axhline(d["mean"],color="#146f89",linestyle="--",label="Perturbed mean = -2.25")
    axes[0].axhline(d["original"],color="#bd473f",label="Original = -2.00")
    axes[0].annotate("",(4.3,-2.0),(4.3,-2.25),arrowprops=dict(arrowstyle="<->",color="#bd473f"))
    axes[0].text(4.4,-2.13,"d = 0.25",va="center")
    axes[0].set(xlim=(.6,5.3),ylim=(-2.46,-1.94),xticks=[1,2,3,4],
        xlabel="Perturbation number",ylabel="Average token log likelihood",title="Raw discrepancy")
    axes[0].legend(loc="lower left",fontsize=9)
    values=[d["paper_normalized"],d["code_normalized"]]
    axes[1].bar(["Sample SD\n(k-1)","Population SD\n(k)"],values,color=["#7a4d97","#146f89"],width=.55)
    for i,v in enumerate(values):axes[1].text(i,v+.045,f"{v:.6f}",ha="center")
    axes[1].set(ylim=(0,2.6),ylabel="Discrepancy / standard deviation",
        title="Two stated variance conventions")
    fig.savefig(paths[2],dpi=170);plt.close(fig)
    w=data["watermark"];k=np.arange(101);pmf=binom.pmf(k,100,.5)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),layout="constrained")
    for ax in axes:
        ax.bar(k,pmf,color=np.where(k>=80,"#bd473f","#146f89"),width=.9)
        ax.axvline(80,color="#bd473f",linestyle="--")
        ax.set(xlabel="Green tokens K out of 100",ylabel="Binomial probability",xlim=(0,100))
    axes[0].set_title("Null model: Binomial(100, 0.5)")
    axes[1].set_yscale("log");axes[1].set_ylim(1e-13,.2)
    axes[1].set_title("The K >= 80 tail on a log scale")
    axes[1].text(.04,.13,f"Exact tail = {w['exact_binomial_p']:.6e}\nNormal tail at z=6 = {w['gaussian_one_sided_p']:.6e}",
        transform=axes[1].transAxes,fontsize=10,bbox=dict(facecolor="white",edgecolor="#cbd5df"))
    fig.savefig(paths[3],dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),layout="constrained")
    x=np.arange(4);width=.24
    for j,(key,label,col) in enumerate([("original_probabilities","Original","#7b8997"),
        ("soft_probabilities","Soft, delta=ln(2)","#146f89"),("hard_probabilities","Hard green-only","#d69b2d")]):
        values=w[key];axes[0].bar(x+(j-1)*width,values,width=width,label=label,color=col)
    axes[0].set_xticks(x,["A (red)","B (green)","C (red)","D (green)"])
    axes[0].set(ylim=(0,.9),ylabel="Probability",title="Green logits + ln(2)")
    axes[0].legend(fontsize=9)
    low=w["low_entropy_soft"]
    axes[1].bar([0,1],w["low_entropy_original"],width=.33,color="#7b8997",label="Original")
    axes[1].bar([.36,1.36],low,width=.33,color="#146f89",label="Soft, delta=ln(2)")
    axes[1].set_xticks([.18,1.18],["Red, originally 0.99","Green, originally 0.01"])
    axes[1].set(ylim=(0,1.1),ylabel="Probability",title="Low-entropy example")
    axes[1].text(.36,low[0]+.02,f"{low[0]:.6f}",ha="center")
    axes[1].text(1.36,low[1]+.02,f"{low[1]:.6f}",ha="center")
    axes[1].legend(loc="upper right",fontsize=9)
    fig.savefig(paths[4],dpi=170);plt.close(fig)
    return paths

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results=all_results()
    make_figures(results)
    (OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    concise={k:results[k] for k in ["parameters","scaling_exponents","k_n_lower_bound",
                                  "k_n_for_twice_compute","maximum_fixed_loss_residual"]}
    concise["selected_scaling"]=[r for r in results["scaling"] if r["k_n"] in [.3,.3052,.5,.75]]
    concise["tau_b"]=results["kendall_ties"]["tau_b"]
    concise["watermark"]={k:results["watermark"][k] for k in ["z","gaussian_one_sided_p","exact_binomial_p"]}
    concise["original_notebook_curve_difference"]=results["original_notebook"]["max_curve_ratio_difference"]
    print(json.dumps(concise,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
