"""Small worked examples for the Spring 2017 Logistic Regression appendix.

Run: python experiments/logistic2017_appendix.py
Dependencies: NumPy, Matplotlib.
The fixed numerical examples below were constructed for this illustrated lesson.
Sources: official Logistic Regression (v4), appendix pp. 35-38;
Bishop PRML, section 4.3, printed pp. 203-213, with official first-print errata.
"""
from pathlib import Path
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/logistic2017-appendix"
FIG = ROOT / "assets/figures/logistic2017-appendix"

def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=float)))

def softplus(v):
    v = np.asarray(v, dtype=float)
    return np.maximum(v, 0.0) + np.log1p(np.exp(-np.abs(v)))

def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - np.max(z))
    return e / e.sum()

def bernoulli_cross_entropy(target, predicted):
    return -(target * math.log(predicted) + (1-target) * math.log1p(-predicted))

def bernoulli_entropy(q):
    return -sum(v * math.log(v) for v in (q, 1-q) if v > 0)

def bernoulli_kl(target, predicted):
    return sum(p*math.log(p/q) for p,q in ((target,predicted),(1-target,1-predicted)) if p > 0)

def build_results():
    margin_rows = []
    for y in (0, 1):
        t = 2*y-1
        for z in (-2.0, -0.1, 0.0, 0.1, 2.0):
            p = float(sigmoid(z))
            margin = t*z
            loss = float(softplus(-margin))
            prediction = int(z >= 0)
            margin_rows.append({
                "y": y, "signed_target": t, "logit": z, "margin": margin,
                "positive_probability": p, "prediction": prediction,
                "zero_one_error": int(prediction != y),
                "bce": loss, "scaled_bce": loss / math.log(2),
                "gradient_logit": p-y, "curvature_logit": p*(1-p),
            })
    extremes = []
    for y in (0, 1):
        for z in (-1000.0, 1000.0):
            t = 2*y-1
            extremes.append({
                "y":y, "signed_target":t, "logit":z, "margin":t*z,
                "positive_probability":float(sigmoid(z)),
                "bce":float(softplus(-t*z)), "gradient_logit":float(sigmoid(z))-y,
            })
    ce_rows = []
    for target in (0.0, 0.5, 1.0):
        for predicted in (0.1, 0.5, 0.9):
            ce_rows.append({
                "target_positive_probability":target,
                "predicted_positive_probability":predicted,
                "cross_entropy":bernoulli_cross_entropy(target,predicted),
                "target_entropy":bernoulli_entropy(target),
                "kl_target_to_prediction":bernoulli_kl(target,predicted),
            })
    y_data = np.array([1.,1.,1.,0.])
    b = 0.0
    irls_rows = []
    for step in range(6):
        p = float(sigmoid(b))
        residual = p-y_data
        variance = p*(1-p)
        g = float(residual.sum())
        hessian = float(len(y_data)*variance)
        working = b-residual/variance
        loss = float(np.sum(softplus(b)-y_data*b))
        row = {
            "step":step, "bias":b, "positive_probability":p,
            "total_bce":loss, "gradient":g, "hessian":hessian,
            "diagonal_R":[variance]*len(y_data),
            "working_response":working.tolist(),
            "newton_delta":-g/hessian,
            "newton_next_bias":float(b-g/hessian),
            "weighted_least_squares_next_bias":float(np.sum(variance*working)/(len(y_data)*variance)),
        }
        irls_rows.append(row)
        b = row["newton_next_bias"]
    optimum_bias = math.log(3.)
    optimum_p = .75
    optimum_loss = -3*math.log(.75)-math.log(.25)
    activation_rows = []
    for z in (-2.,-1.,0.,1.,2.):
        activation_rows.append({
            "logit":z, "sigmoid":float(sigmoid(z)),
            "standard_normal_cdf":.5*(1+math.erf(z/math.sqrt(2))),
            "standard_normal_density":math.exp(-z*z/2)/math.sqrt(2*math.pi),
        })
    flip_rows = []
    epsilon = .1
    for q in (.1,.5,.9):
        kept_positive=(1-epsilon)*q
        flipped_negative=epsilon*(1-q)
        flip_rows.append({
            "latent_positive_probability":q, "flip_probability":epsilon,
            "kept_positive_contribution":kept_positive,
            "flipped_negative_contribution":flipped_negative,
            "observed_positive_probability":kept_positive+flipped_negative,
        })
    phi=np.array([1.,2.]); w=np.array([.2,.3]); eta=float(w@phi)
    variance=2.; gaussian_target=1.5
    gaussian_gradient=(eta-gaussian_target)/variance*phi
    bernoulli_target=1.; p=float(sigmoid(eta))
    bernoulli_gradient=(p-bernoulli_target)*phi
    scores=np.array([3.,1.,-3.]); probs=softmax(scores)
    target=np.array([0.,1.,0.])
    jacobian=np.diag(probs)-np.outer(probs,probs)
    two_scores=np.array([3.,1.])
    result={
        "description":"Fixed worked examples for the Spring 2017 Logistic Regression appendix and Bishop section 4.3",
        "runtime":{"numpy":np.__version__,"dtype":"float64","device":"CPU"},
        "conventions":{"positive_label":1,"signed_target":"t = 2*y - 1","prediction":"1 if z >= 0 else 0","logarithm":"natural","irls_objective":"total BCE, four observations, intercept only","zero_one_at_zero":{"y0":1,"y1":0}},
        "sources":[
            {"title":"Hung-yi Lee, Logistic Regression (v4)","url":"https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/Logistic%20Regression%20(v4).pdf","pages":[35,36,37,38]},
            {"title":"Bishop, Pattern Recognition and Machine Learning","local":"sources/papers/bishop-prml-2006.pdf","printed_pages":[203,204,205,206,207,208,209,210,211,212,213],"pdf_pages":[223,224,225,226,227,228,229,230,231,232,233]},
            {"title":"Bishop, first-printing errata, 2011-09-21","url":"https://www.microsoft.com/en-us/research/wp-content/uploads/2016/05/prml-errata-1st-20110921.pdf","local":"sources/papers/bishop-prml-errata-first-20110921.pdf","pdf_pages":[12]},
        ],
        "margin":{"log_two":math.log(2),"rows":margin_rows,"extreme_logits":extremes},
        "cross_entropy":{"rows":ce_rows},
        "irls":{"targets":y_data.astype(int).tolist(),"design_matrix":[[1.]]*4,"initial_bias":0.,"history":irls_rows,"optimum":{"bias":optimum_bias,"positive_probability":optimum_p,"total_bce":optimum_loss}},
        "probit":{"rows":activation_rows,"cdf_formula":"0.5*(1+erf(z/sqrt(2)))"},
        "label_flip":{"rows":flip_rows,"formula":"epsilon + (1-2*epsilon)*q"},
        "canonical_gradient":{
            "feature":phi.tolist(),"weights":w.tolist(),"natural_parameter":eta,
            "gaussian":{"target":gaussian_target,"variance":variance,"predicted_mean":eta,"gradient":gaussian_gradient.tolist(),"nll_without_constant":(eta-gaussian_target)**2/(2*variance)},
            "bernoulli":{"target":bernoulli_target,"dispersion":1.,"predicted_mean":p,"gradient":bernoulli_gradient.tolist(),"bce":float(softplus(-eta))},
        },
        "softmax":{
            "scores":scores.tolist(),"target":target.tolist(),"probabilities":probs.tolist(),
            "cross_entropy":float(-math.log(probs[1])),"gradient_scores":(probs-target).tolist(),
            "jacobian":jacobian.tolist(),"jacobian_times_ones":(jacobian@np.ones(3)).tolist(),
            "common_shift":17.,"shifted_probabilities":softmax(scores+17).tolist(),
            "two_class":{"scores":two_scores.tolist(),"probabilities":softmax(two_scores).tolist(),"score_difference":2.,"sigmoid_difference":float(sigmoid(2.))},
        },
    }
    dimension=6
    result["parameter_count"]={
        "raw_dimension_excluding_constant":dimension,
        "binary_logistic_weights":dimension,
        "binary_logistic_biases":1,
        "binary_logistic_total":dimension+1,
        "gaussian_mean_parameters":2*dimension,
        "shared_covariance_parameters":dimension*(dimension+1)//2,
        "independent_prior_parameters":1,
        "shared_gaussian_total":2*dimension+dimension*(dimension+1)//2+1,
    }
    raw_x=np.array([-1.,1.])
    labels=np.array([0.,1.])
    transformed=raw_x**2
    raw_logits=2*raw_x
    result["feature_overlap"]={
        "raw_x":raw_x.tolist(),"labels":labels.astype(int).tolist(),
        "feature_map":"phi(x) = x^2","transformed_x":transformed.tolist(),
        "raw_separator_weight":2.,"raw_separator_bias":0.,
        "raw_logits":raw_logits.tolist(),
        "raw_probabilities":sigmoid(raw_logits).tolist(),
        "raw_mean_bce":float(np.mean(softplus(raw_logits)-labels*raw_logits)),
        "collapsed_optimum_probability":.5,
        "collapsed_optimum_mean_bce":math.log(2),
    }
    real_targets=np.array([1.,2.,3.]);initial_bias=0.
    ls_gradient=float(np.sum(initial_bias-real_targets))
    ls_hessian=float(len(real_targets))
    next_bias=initial_bias-ls_gradient/ls_hessian
    result["linear_least_squares"]={
        "targets":real_targets.tolist(),"design_matrix":[[1.]]*3,
        "objective":"one half times sum of squared residuals",
        "initial_bias":initial_bias,
        "initial_half_sse":float(.5*np.sum((initial_bias-real_targets)**2)),
        "initial_gradient":ls_gradient,"constant_hessian":ls_hessian,
        "newton_delta":-ls_gradient/ls_hessian,"next_bias":next_bias,
        "next_half_sse":float(.5*np.sum((next_bias-real_targets)**2)),
        "normal_equation_rhs":float(real_targets.sum()),
        "closed_form_bias":float(real_targets.mean()),
    }
    return result

def make_figures(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","savefig.facecolor":"white"})
    blue,red,green,purple="#356bb2","#c6463d","#19826e","#725ca3"

    fig,ax=plt.subplots(figsize=(10.4,5.6),layout="constrained")
    m=np.linspace(-3,4,600)
    ax.plot(m,softplus(-m),color=blue,lw=2.3,label=r"Logistic loss $\ell(m)=\ln(1+e^{-m})$")
    ax.plot(m,softplus(-m)/math.log(2),color=green,lw=2.3,label=r"Scaled loss $\ell(m)/\ln 2$")
    ax.plot([-3,0],[1,1],"--",color=red,lw=2,label=r"0-1 error for target $t=-1$")
    ax.plot([0,4],[0,0],"--",color=red,lw=2)
    ax.scatter([0],[1],color=red,s=55,zorder=5)
    ax.scatter([0],[0],facecolors="white",edgecolors=red,s=55,zorder=5)
    ax.scatter([0],[math.log(2)],color=blue,s=45,zorder=5)
    ax.annotate(r"$\ln 2\approx0.693$",xy=(0,math.log(2)),xytext=(.45,.7),color=blue)
    ax.axvline(0,color="#b8bcc2",lw=1,zorder=0)
    ax.set(xlim=(-3,4),ylim=(-.15,4.6),xlabel=r"Signed margin $m=t z$",ylabel="Loss / error",
           title="The appendix rescales logistic loss to bound classification error")
    ax.legend(loc="upper right",fontsize=10,framealpha=1)
    ax.grid(alpha=.12)
    fig.savefig(FIG/"01-margin-loss.png",dpi=150);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11.6,5.1),layout="constrained")
    bs=np.linspace(-.4,2.3,400);loss=4*softplus(bs)-3*bs
    rows=result["irls"]["history"]; optimum=result["irls"]["optimum"]
    axes[0].plot(bs,loss,color=blue,lw=2.3)
    axes[0].scatter([rows[0]["bias"],rows[1]["bias"],optimum["bias"]],
                    [rows[0]["total_bce"],rows[1]["total_bce"],optimum["total_bce"]],
                    c=[red,green,purple],s=[60,55,38],zorder=4)
    axes[0].annotate("start: b=0",xy=(0,rows[0]["total_bce"]),xytext=(-.2,3.08),color=red,
                     arrowprops={"arrowstyle":"-","color":red})
    axes[0].annotate("first step: b=1",xy=(1,rows[1]["total_bce"]),xytext=(-.2,2.48),color=green,
                     arrowprops={"arrowstyle":"-","color":green})
    axes[0].annotate(r"minimum: $b=\ln 3$",xy=(optimum["bias"],optimum["total_bce"]),
                    xytext=(1.25,2.61),color=purple,arrowprops={"arrowstyle":"-","color":purple})
    axes[0].set(xlabel="Intercept b",ylabel="Total BCE",title="Three positive labels, one negative")
    axes[1].plot([r["step"] for r in rows],[r["positive_probability"] for r in rows],"o-",color=green,lw=2)
    axes[1].axhline(.75,color=purple,linestyle="--",label="Observed positive fraction = 3/4")
    axes[1].set(xlabel="Newton / IRLS iteration",ylabel="Predicted positive probability",
                title="The fitted probability approaches 0.75",xticks=range(6),ylim=(.46,.79))
    axes[1].legend(loc="lower right",fontsize=9,framealpha=1)
    for ax in axes:ax.grid(alpha=.15)
    fig.savefig(FIG/"02-irls.png",dpi=150);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11.6,5.1),layout="constrained")
    z=np.linspace(-4,4,500);logistic=sigmoid(z);normal=np.array([.5*(1+math.erf(float(v)/math.sqrt(2))) for v in z])
    axes[0].plot(z,logistic,color=blue,lw=2,label="Logistic sigmoid")
    axes[0].plot(z,normal,color=green,lw=2,label="Standard normal CDF (inverse probit)")
    axes[0].set(xlabel="Linear score z",ylabel="Positive probability",title="A random threshold determines the activation")
    axes[0].legend(loc="upper left",fontsize=9,framealpha=1)
    q=np.linspace(0,1,300)
    axes[1].plot(q,q,"--",color="#9b9b9b",label="No label flips")
    axes[1].plot(q,.1+.8*q,color=purple,lw=2.5,label=r"Observed probability, $\epsilon=0.1$")
    axes[1].scatter([.9],[.82],color=purple,s=50,zorder=4)
    axes[1].annotate("(0.90, 0.82)",xy=(.9,.82),xytext=(.5,.88),color=purple,
                     arrowprops={"arrowstyle":"-","color":purple})
    axes[1].set(xlabel="Latent positive probability q",ylabel="Observed positive probability",
                title="Independent flips mix positive and negative cases",xlim=(0,1),ylim=(0,1))
    axes[1].legend(loc="upper left",fontsize=9,framealpha=1)
    for ax in axes:ax.grid(alpha=.15)
    fig.savefig(FIG/"03-probit-label-flips.png",dpi=150);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10.4,5.6),layout="constrained")
    q=np.linspace(.005,.995,500)
    for target,color in [(0.,blue),(.5,green),(1.,red)]:
        ce=-(target*np.log(q)+(1-target)*np.log1p(-q))
        ax.plot(q,ce,color=color,lw=2.2,label=f"Target positive probability = {target:g}")
    ax.scatter([.5],[math.log(2)],color=green,s=60,zorder=4)
    ax.annotate(r"Soft target minimum: $\ln 2$",xy=(.5,math.log(2)),xytext=(.30,1.22),
                color=green,arrowprops={"arrowstyle":"-","color":green})
    ax.set(xlim=(0,1),ylim=(0,4),xlabel="Predicted positive probability q",ylabel="Cross-entropy (nats)",
           title="Matching a soft target leaves its own entropy")
    ax.legend(loc="upper center",fontsize=10,framealpha=1)
    ax.grid(alpha=.15)
    fig.savefig(FIG/"04-cross-entropy.png",dpi=150);plt.close(fig)
    return [f"assets/figures/logistic2017-appendix/{name}" for name in (
        "01-margin-loss.png","02-irls.png","03-probit-label-flips.png","04-cross-entropy.png")]

if __name__=="__main__":
    result=build_results()
    result["figures"]=make_figures(result)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
