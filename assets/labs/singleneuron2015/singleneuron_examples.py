"""Recomputable examples for the 2015 Single Neuron deck."""
from pathlib import Path
import argparse
import json
import numpy as np

DEFAULT = {
    "fit_x": [0.0, 1.0], "fit_p": [0.1, 0.4],
    "counts": [10, 10], "spam_counts": [1, 4],
    "free_values": [0, 1, 2, 3, 4, 5, 6],
    "source_score": 1.5,
    "p_values": [0.01, 0.1, 0.25, 0.4, 0.5, 0.75, 0.9, 0.99],
    "z_values": [-8, -3, -1.5, 0, 1.5, 3, 8],
    "feature_names": ["free", "hello", "boss", "100 words"],
    "email_x": [[3, 2, 0, 5], [0, 3, 1, 1], [1, 1, 0, 2]],
    "email_weights": [1.2, -0.5, -1.5, 0.2], "email_bias": -1.0,
    "thresholds": [0.2, 0.5, 0.8],
    "multiclass_logits": [-0.6, 1.2, 0.3],
    "hidden_weights": [[-2.0, 2.0], [2.0, -2.0]],
    "hidden_bias": [-1.0, -1.0],
    "output_threshold": 0.65, "output_gain": 10.0,
    "loss_label": 1.0, "loss_scores": [-5, -2, 0, 2, 5],
    "gd_steps": 2000, "gd_rate": 1.0, "gd_initial": [0.0, 0.0]
}

def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return np.exp(-np.logaddexp(0.0, -z))

def logit(p):
    p = np.asarray(p, dtype=float)
    return np.log(p) - np.log1p(-p)

def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - np.max(z))
    return e / e.sum()

def losses(z, target):
    z = np.asarray(z, dtype=float)
    p = sigmoid(z)
    slope = p * (1.0 - p)
    residual = p - target
    return {
        "z": z, "p": p,
        "bce": np.logaddexp(0.0, z) - target * z,
        "half_se": 0.5 * residual**2,
        "bce_gradient": residual,
        "half_se_gradient": residual * slope,
        "bce_curvature": slope,
        "half_se_curvature": slope**2 + residual * slope * (1.0 - 2.0 * p)
    }

def grouped_objective(theta, x, count, positive):
    design = np.column_stack([np.ones(len(x)), x])
    z = design @ theta
    p = sigmoid(z)
    n = np.sum(count)
    value = np.sum(count * np.logaddexp(0.0, z) - positive * z) / n
    grad = design.T @ (count * p - positive) / n
    hessian = design.T @ ((count * p * (1.0 - p))[:, None] * design) / n
    return float(value), grad, hessian, p

def train_grouped(x, count, positive, initial, rate, steps):
    theta = np.asarray(initial, dtype=float).copy()
    history = []
    first_update = None
    for step in range(int(steps) + 1):
        value, grad, hessian, p = grouped_objective(theta, x, count, positive)
        history.append({
            "step": step, "theta": theta.copy(), "loss": value,
            "gradient": grad.copy(), "probabilities": p.copy()
        })
        if step == 0:
            first_update = theta - rate * grad
        if step < steps:
            theta -= rate * grad
    empirical = positive / count
    design = np.column_stack([np.ones(len(x)), x])
    closed_theta = np.linalg.solve(design, logit(empirical))
    closed_loss, closed_grad, closed_hessian, closed_p = grouped_objective(
        closed_theta, x, count, positive
    )
    return {
        "parameter_order": ["bias", "weight"],
        "counts": count, "positive": positive, "x": x,
        "initial": np.asarray(initial, dtype=float), "rate": rate, "steps": steps,
        "first_update": first_update, "final_theta": theta,
        "history": history, "closed_theta": closed_theta,
        "closed_loss": closed_loss, "closed_gradient": closed_grad,
        "closed_hessian": closed_hessian,
        "closed_hessian_eigenvalues": np.linalg.eigvalsh(closed_hessian),
        "closed_probabilities": closed_p,
        "final_parameter_difference": theta - closed_theta
    }

def hidden_forward(points, weights, bias, threshold, gain):
    points = np.asarray(points, dtype=float)
    z = points @ np.asarray(weights, dtype=float).T + np.asarray(bias, dtype=float)
    a = sigmoid(z)
    score = gain * (np.sum(a, axis=-1) - threshold)
    return {"z": z, "a": a, "sum": a.sum(axis=-1),
            "output_score": score, "xor_p": sigmoid(score), "xnor_p": sigmoid(-score)}

def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    return value

def compute(config=None):
    cfg = dict(DEFAULT)
    if config is not None:
        cfg.update(config)
    fx = np.asarray(cfg["fit_x"], dtype=float)
    fp = np.asarray(cfg["fit_p"], dtype=float)
    design = np.column_stack([np.ones(2), fx])
    linear = np.linalg.solve(design, fp)
    logistic = np.linalg.solve(design, logit(fp))
    free = np.asarray(cfg["free_values"], dtype=float)
    z_fit = logistic[0] + logistic[1] * free
    probability = sigmoid(z_fit)
    odds = np.exp(z_fit)
    probabilities = np.asarray(cfg["p_values"], dtype=float)
    scores = np.asarray(cfg["z_values"], dtype=float)
    ex = np.asarray(cfg["email_x"], dtype=float)
    ew = np.asarray(cfg["email_weights"], dtype=float)
    eb = float(cfg["email_bias"])
    contribution = ex * ew
    email_z = contribution.sum(axis=1) + eb
    email_p = sigmoid(email_z)
    tau = np.asarray(cfg["thresholds"], dtype=float)
    logits = np.asarray(cfg["multiclass_logits"], dtype=float)
    independent = sigmoid(logits)
    normalized = softmax(logits)
    corners = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    first, second = corners[:, 0].astype(int), corners[:, 1].astype(int)
    xor = np.bitwise_xor(first, second)
    xnor = 1 - xor
    hidden = hidden_forward(corners, cfg["hidden_weights"], cfg["hidden_bias"],
                            cfg["output_threshold"], cfg["output_gain"])
    augmented = np.column_stack([np.ones(4), corners])
    zero_p = np.full(4, 0.5)
    zero_gradient = augmented.T @ (zero_p - xor) / 4.0
    zero_hessian = augmented.T @ (0.25 * augmented) / 4.0
    hidden_xor_loss = np.mean(np.logaddexp(0.0, hidden["output_score"])
                              - xor * hidden["output_score"])
    grouped = train_grouped(
        fx, np.asarray(cfg["counts"], dtype=float), np.asarray(cfg["spam_counts"], dtype=float),
        cfg["gd_initial"], float(cfg["gd_rate"]), int(cfg["gd_steps"])
    )
    shift_rows = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=int)
    source_rows = shift_rows[[0, 3, 0, 3]]
    holdout_rows = shift_rows[[3, 0, 3, 0]]
    target = shift_rows[:, 0]
    brightness_prediction = shift_rows[:, 1]
    content_prediction = target.copy()
    origin = {
        "fit": "The default fit uses the two explicitly labeled probabilities on page8; edited input probabilities define a new example.",
        "source_score": "The default source score z=1.5 comes from the separate example on page13; the configured score is shown in the results.",
        "email": "Chosen coefficients and email feature vectors illustrating notes20.",
        "hidden": "The default selected W and b match the rounded corner values on page32; edited weights define a new hidden map.",
        "output": "Default threshold and gain complete XOR; negating a score gives the complementary probability.",
        "grouped_training": "Chosen group sizes illustrate learning the two displayed proportions.",
        "shortcut": "Constructed four-combination example illustrating the story in notes29."
    }
    result = {
        "config": cfg, "origin": origin,
        "two_point_fit": {
            "parameter_order": ["bias", "weight"], "x": fx, "p": fp,
            "linear_parameters": linear, "logit_parameters": logistic,
            "free": free, "linear_predictions": linear[0] + linear[1] * free,
            "logit_predictions": z_fit, "probabilities": probability, "odds": odds,
            "one_more_free_odds_multiplier": np.exp(logistic[1]),
            "half_probability_boundary": -logistic[0] / logistic[1]
        },
        "inverse_maps": {
            "p": probabilities, "odds": probabilities / (1.0 - probabilities),
            "logit": logit(probabilities), "p_roundtrip": sigmoid(logit(probabilities)),
            "z": scores, "sigmoid": sigmoid(scores),
            "sigmoid_derivative": sigmoid(scores) * (1.0 - sigmoid(scores)),
            "z_roundtrip": logit(sigmoid(scores))
        },
        "source_score": {
            "z": cfg["source_score"], "odds": np.exp(cfg["source_score"]),
            "p": sigmoid(cfg["source_score"]),
            "thresholds": tau, "decisions": sigmoid(cfg["source_score"]) >= tau
        },
        "email": {
            "feature_names": cfg["feature_names"], "x": ex, "weights": ew, "bias": eb,
            "contributions": contribution, "score": email_z, "p": email_p,
            "decisions_at_half": email_p >= 0.5, "zero_feature_p": sigmoid(eb),
            "odds_multipliers": np.exp(ew),
            "local_probability_slopes": (email_p * (1.0 - email_p))[:, None] * ew,
            "raw_word_length_weights": np.r_[ew[:-1], ew[-1] / 100.0],
            "raw_word_length_x": np.column_stack([ex[:, :-1], ex[:, -1] * 100.0])
        },
        "thresholds": {
            "tau": tau, "score_threshold": logit(tau),
            "free": free,
            "hello_boundary": (
                logit(tau)[:, None] - eb - ew[0] * free[None, :]
            ) / ew[1],
            "tie_rule": "yes for p>=tau, equivalently z>=logit(tau)"
        },
        "multiclass": {
            "logits": logits, "sigmoid": independent, "sigmoid_sum": independent.sum(),
            "softmax": normalized, "softmax_sum": normalized.sum(),
            "argmax_zero_based": int(np.argmax(logits)),
            "class_one_based": int(np.argmax(logits)) + 1
        },
        "logic": {
            "corners": corners, "not_x1": 1-first, "not_x2": 1-second,
            "and": first * second, "or": np.maximum(first, second),
            "xor": xor, "xnor": xnor,
            "xor_branch1": (1-first)*second, "xor_branch2": first*(1-second),
            "xnor_branch1": (1-first)*(1-second), "xnor_branch2": first*second
        },
        "hidden": {
            **hidden, "corners": corners, "xor_targets": xor, "xnor_targets": xnor,
            "xor_decisions": hidden["xor_p"] >= 0.5,
            "xnor_decisions": hidden["xnor_p"] >= 0.5,
            "negative_max_sum": np.max(hidden["sum"][xor == 0]),
            "positive_min_sum": np.min(hidden["sum"][xor == 1]),
            "xor_mean_bce": hidden_xor_loss,
            "output_weights": np.full(2, cfg["output_gain"]),
            "output_bias": -cfg["output_gain"] * cfg["output_threshold"]
        },
        "single_neuron_xor": {
            "parameter_order": ["bias", "x1_weight", "x2_weight"],
            "parameters": [0.0, 0.0, 0.0], "p": zero_p,
            "decisions_at_half": zero_p >= 0.5, "mean_bce": float(np.log(2.0)),
            "gradient": zero_gradient, "hessian": zero_hessian,
            "hessian_eigenvalues": np.linalg.eigvalsh(zero_hessian),
            "accuracy_with_yes_ties": float(np.mean((zero_p >= 0.5) == xor))
        },
        "loss_comparison": {**losses(cfg["loss_scores"], cfg["loss_label"]),
                            "target": cfg["loss_label"]},
        "grouped_training": grouped,
        "shortcut": {
            "feature_order": ["tank", "bright"], "four_combinations": shift_rows,
            "target": target, "brightness_prediction": brightness_prediction,
            "content_prediction": content_prediction,
            "source_like_training_rows": source_rows,
            "source_like_training_target": source_rows[:, 0],
            "same_generation_holdout_rows": holdout_rows,
            "same_generation_holdout_target": holdout_rows[:, 0],
            "source_like_training_accuracy": [float(np.mean(source_rows[:, 1] == source_rows[:, 0])), 1.0],
            "same_generation_holdout_accuracy": [float(np.mean(holdout_rows[:, 1] == holdout_rows[:, 0])), 1.0],
            "all_combinations_accuracy": [
                float(np.mean(brightness_prediction == target)),
                float(np.mean(content_prediction == target))
            ],
            "model_order": ["brightness rule", "tank feature rule"]
        }
    }
    return serializable(result)

def draw(result, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.18})
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = result["config"]
    saved = []
    teal, orange, blue, red = "#147d92", "#d57529", "#3974b5", "#c4474a"
    def save(fig, name):
        fig.tight_layout()
        path = out / name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)
    fit = result["two_point_fit"]
    grid = np.linspace(min(cfg["free_values"]), max(cfg["free_values"]), 301)
    lp, gp = np.array(fit["linear_parameters"]), np.array(fit["logit_parameters"])
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax[0].plot(grid, lp[0]+lp[1]*grid, color=orange, label="Linear probability fit")
    ax[1].plot(grid, sigmoid(gp[0]+gp[1]*grid), color=teal, label="Linear logit fit + sigmoid")
    for a in ax:
        a.scatter(cfg["fit_x"], cfg["fit_p"], color="black", s=42, zorder=4, label="Two input probabilities")
        a.axhline(1, color="gray", ls=":", lw=1)
        a.axhline(0, color="gray", ls=":", lw=1)
        a.set(xlabel="Number of 'free'", ylabel="Predicted probability")
        a.legend(fontsize=9)
    ax[0].set_title("A line through the two input probabilities")
    ax[1].set_title("A line through their logits")
    save(fig, "01-two-point-extrapolation.png")
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5))
    pp = np.linspace(.001, .999, 501); zz = np.linspace(-8, 8, 501)
    ax[0].plot(pp, logit(pp), color=blue)
    ax[0].set(xlabel="Probability p", ylabel="log(p/(1-p))", title="Logit maps (0,1) to the real line")
    ax[0].axhline(0, color="gray", lw=1); ax[0].axvline(.5, color="gray", ls=":")
    ax[1].plot(zz, sigmoid(zz), color=teal)
    sz = float(cfg["source_score"]); sp = float(sigmoid(sz))
    ax[1].scatter([sz], [sp], color=orange, zorder=4)
    ax[1].annotate(f"z={sz:g}, p={sp:.6f}", (sz, sp), xytext=(6, -30), textcoords="offset points", fontsize=10)
    ax[1].set(xlabel="Score z", ylabel="sigmoid(z)", title="The separate numerical example on page 13")
    save(fig, "02-logit-and-sigmoid.png")
    e = result["email"]; contribution = np.c_[np.full(len(e["x"]), e["bias"]), e["contributions"]]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    xs = np.arange(contribution.shape[1]); width=.8/len(contribution)
    for i, row in enumerate(contribution):
        ax.bar(xs-.4+width*(i+.5), row, width, label=f"Mail {i+1}: z={e['score'][i]:.3f}, p={e['p'][i]:.4f}")
    ax.axhline(0, color="black", lw=.8)
    ax.set_xticks(xs, ["bias"]+cfg["feature_names"])
    ax.set(ylabel="Contribution to score z", title="Add each feature's contribution, then apply sigmoid")
    ax.legend(fontsize=9)
    save(fig, "03-email-feature-contributions.png")
    xx, yy = np.meshgrid(np.linspace(0, 4, 161), np.linspace(0, 6, 181))
    ew = np.asarray(cfg["email_weights"]); eb=cfg["email_bias"]
    pp=sigmoid(ew[0]*xx+ew[1]*yy+eb)
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    im=ax.pcolormesh(xx, yy, pp, cmap="viridis", vmin=0, vmax=1, shading="auto")
    cs=ax.contour(xx, yy, pp, levels=sorted(cfg["thresholds"]), colors="white", linewidths=1.7)
    ax.clabel(cs, inline=True, fmt=lambda t: f"p={t:g}", fontsize=10)
    fig.colorbar(im, ax=ax, label="Model probability")
    ax.set(xlabel="'free' count", ylabel="'hello' count", title="Changing the threshold moves the boundary")
    save(fig, "04-threshold-boundaries.png")
    m=result["multiclass"]; loc=np.arange(len(m["logits"]))
    fig, ax=plt.subplots(figsize=(8.8, 4.8))
    for offset,key,color,label in [(-.19,"sigmoid",teal,"Separate sigmoid outputs"),(.19,"softmax",orange,"Softmax of the same scores")]:
        bars=ax.bar(loc+offset,m[key],.38,color=color,label=label)
        ax.bar_label(bars,fmt="%.4f",fontsize=9,padding=3)
    ax.set_xticks(loc,[f"Class {i+1}"for i in loc])
    ax.set(ylim=(0,1.08),ylabel="Output",title=f"Largest score: class {m['class_one_based']}")
    ax.legend(fontsize=9)
    save(fig,"05-multiclass-outputs.png")
    gx,gy=np.meshgrid(np.linspace(-.1,1.1,161),np.linspace(-.1,1.1,161))
    points=np.stack([gx,gy],axis=-1)
    hgrid=hidden_forward(points,cfg["hidden_weights"],cfg["hidden_bias"],cfg["output_threshold"],cfg["output_gain"])
    h=result["hidden"]; corners=np.asarray(h["corners"]); ha=np.asarray(h["a"]); targets=np.asarray(h["xor_targets"])
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.9))
    offsets=[(.03,.055),(.03,-.1),(-.31,.055),(-.31,-.1)]
    for j,ax in enumerate(axes):
        im=ax.pcolormesh(gx,gy,hgrid["a"][...,j],vmin=0,vmax=1,cmap="viridis",shading="auto")
        if np.min(hgrid["a"][...,j])<.5<np.max(hgrid["a"][...,j]):
            ax.contour(gx,gy,hgrid["a"][...,j],levels=[.5],colors="white",linewidths=2)
        for i,(x,y)in enumerate(corners):
            ax.scatter(x,y,c=red if targets[i]else blue,edgecolors="white",s=55,zorder=4)
            dx,dy=offsets[i];ax.text(x+dx,y+dy,f"{ha[i,j]:.6f}",color="black",fontsize=9,bbox={"facecolor":"white","alpha":.8,"edgecolor":"none","pad":1.5})
        ax.set(xlabel="x1",ylabel="x2",title=f"Hidden activation a{j+1}",aspect="equal",xlim=(-.1,1.1),ylim=(-.1,1.1))
        fig.colorbar(im,ax=ax,shrink=.8)
    save(fig,"06-hidden-activation-fields.png")
    fig,axes=plt.subplots(1,2,figsize=(11.6,5.0))
    ax=axes[0]
    for i in range(4):
        ax.scatter(ha[i,0],ha[i,1],color=red if targets[i]else blue,s=65,edgecolors="white",zorder=4)
    if np.allclose(ha[0],ha[3]):
        ax.annotate("00 and 11",ha[0],xytext=(-8,-22),ha="right",textcoords="offset points",fontsize=10,bbox={"facecolor":"white","alpha":.9,"edgecolor":"none","pad":1.5})
    else:
        for i in [0,3]:ax.annotate("00"if i==0 else"11",ha[i],xytext=(5,-15),textcoords="offset points")
    for i,label in [(1,"01"),(2,"10")]:
        right = ha[i,0] > .5
        ax.annotate(f"{label}: ({ha[i,0]:.3f}, {ha[i,1]:.3f})",ha[i],xytext=(-8 if right else 8,12),ha="right" if right else "left",textcoords="offset points",fontsize=9,bbox={"facecolor":"white","alpha":.9,"edgecolor":"none","pad":1.5})
    line=np.linspace(-.05,1.05,100)
    ax.plot(line,cfg["output_threshold"]-line,color="black",ls="--",label=f"a1+a2={cfg['output_threshold']:g}")
    ax.set(xlabel="a1",ylabel="a2",title="Coordinates after the hidden layer",xlim=(-.05,1.05),ylim=(-.05,1.05),aspect="equal")
    ax.legend(fontsize=9,loc="upper right")
    ax=axes[1]
    im=ax.pcolormesh(gx,gy,hgrid["xor_p"],vmin=0,vmax=1,cmap="viridis",shading="auto")
    if np.min(hgrid["xor_p"])<.5<np.max(hgrid["xor_p"]):
        ax.contour(gx,gy,hgrid["xor_p"],levels=[.5],colors="white",linewidths=2)
    for i,(x,y)in enumerate(corners):ax.scatter(x,y,c=red if targets[i]else blue,edgecolors="white",s=65,zorder=4)
    ax.set(xlabel="x1",ylabel="x2",title="Output back in input coordinates",aspect="equal")
    fig.colorbar(im,ax=ax,shrink=.8,label="Output probability")
    save(fig,"07-hidden-coordinates-and-boundary.png")
    fig,ax=plt.subplots(figsize=(9,4.7));loc=np.arange(4)
    for off,key,color,label in [(-.2,"xor_p",teal,"sigmoid(z)"),(.2,"xnor_p",orange,"sigmoid(-z)")]:
        bars=ax.bar(loc+off,h[key],.4,color=color,label=label)
        ax.bar_label(bars,fmt="%.4f",fontsize=9,padding=3)
    ax.axhline(.5,color="black",ls="--",lw=1,label="Threshold .5")
    ax.set_xticks(loc,["00","01","10","11"])
    ax.set(xlabel="Binary input (x1,x2)",ylabel="Output",ylim=(0,1.12),title="The output probability and its complement")
    ax.legend(fontsize=9)
    save(fig,"08-xor-and-xnor.png")
    z=np.linspace(-8,8,501);ls=losses(z,cfg["loss_label"])
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6))
    for key,color,label in [("bce",teal,"Binary cross-entropy"),("half_se",orange,"Half squared error")]:
        axes[0].plot(z,ls[key],color=color,label=label)
        axes[1].plot(z,ls[key+"_gradient"],color=color,label=label)
    axes[0].set(xlabel="Score z",ylabel="Loss",title=f"Target t={cfg['loss_label']:g}")
    axes[1].set(xlabel="Score z",ylabel="Derivative with respect to z",title="A confidently wrong prediction has different gradients")
    for ax in axes:ax.legend(fontsize=9);ax.axhline(0,color="gray",lw=.7)
    save(fig,"09-losses-and-score-gradients.png")
    g=result["grouped_training"];hist=g["history"]
    step=np.array([v["step"]for v in hist]);theta=np.array([v["theta"]for v in hist]);ps=np.array([v["probabilities"]for v in hist])
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    axes[0].semilogx(step+1,[v["loss"]for v in hist],color=teal)
    axes[0].axhline(g["closed_loss"],ls="--",color=orange,label="Closed-form optimum")
    axes[0].set(ylabel="Mean binary cross-entropy",title=f"Gradient descent on {int(sum(g['counts']))} constructed labels")
    for i,(name,color)in enumerate([("bias",teal),("weight",orange)]):
        axes[1].semilogx(step+1,theta[:,i],color=color,label=name)
        axes[1].axhline(g["closed_theta"][i],color=color,ls="--",lw=1)
    axes[1].set(ylabel="Parameter",title="Parameters approach the two-point solution")
    for i in range(2):
        axes[2].semilogx(step+1,ps[:,i],label=f"p(x={g['x'][i]:g})")
        axes[2].axhline(g["positive"][i]/g["counts"][i],color=["C0","C1"][i],ls="--",lw=1)
    axes[2].set(ylabel="Probability",title="Predictions approach the constructed proportions")
    for ax in axes:ax.set_xlabel("Update number + 1 (log scale)");ax.legend(fontsize=8)
    save(fig,"10-learning-two-proportions.png")
    sh=result["shortcut"];acc=np.array([sh["source_like_training_accuracy"],sh["same_generation_holdout_accuracy"],sh["all_combinations_accuracy"]])
    fig,ax=plt.subplots(figsize=(10,4.7));loc=np.arange(3)
    for i,color in enumerate([orange,teal]):
        bars=ax.bar(loc+(i-.5)*.36,acc[:,i],.36,color=color,label=sh["model_order"][i])
        ax.bar_label(bars,labels=[f"{v:.0%}"for v in acc[:,i]],padding=3)
    ax.set_xticks(loc,["Constructed training set","Same-generation held-out set","All four combinations"])
    ax.set(ylim=(0,1.35),ylabel="Accuracy",title="A constructed shortcut example")
    ax.legend(fontsize=9,loc="upper right")
    save(fig,"11-shortcut-and-data-shift.png")
    fig,ax=plt.subplots(figsize=(9,4.8))
    ax.plot(z,ls["bce_curvature"],color=teal,label="Binary cross-entropy")
    ax.plot(z,ls["half_se_curvature"],color=orange,label="Half squared error")
    ax.axhline(0,color="black",lw=.8)
    ax.set(xlabel="Score z",ylabel="Second derivative with respect to z",title=f"Curvature for target t={cfg['loss_label']:g}")
    ax.legend(fontsize=10)
    save(fig,"12-loss-curvature.png")
    return saved

def save_results(result, output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path)
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    config=json.loads(args.config.read_text("utf-8"))if args.config else None
    result=compute(config)
    save_results(result,args.output)
    images=draw(result,args.output)
    print(json.dumps({"output":str(args.output),"images":images,"groups":len(result)-2,"gd_steps":result["grouped_training"]["steps"]},ensure_ascii=False))

if __name__=="__main__":
    main()
