"""Small, reproducible experiments for training diagnosis and validation.

Run from the project root:
    .venv/Scripts/python.exe experiments/math_generalization_examples.py
All synthetic data and examples are labelled separately from lecture numbers.
"""
from __future__ import annotations

from itertools import product
import json
import math
from pathlib import Path
import platform

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/math-generalization"
FIG = ROOT / "assets/diagrams/math-generalization"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
CHECKS = []


def check(name, condition):
    if not bool(condition):
        raise AssertionError(name)
    CHECKS.append(name)


def mse(prediction, target):
    return float(np.mean((np.asarray(prediction) - np.asarray(target)) ** 2))


def close(a, b, atol=1e-10):
    return np.allclose(a, b, atol=atol, rtol=1e-10)


def main():
    result = {
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "dtype": "float64", "seed": 20261110},
        "groups": {},
    }
    groups = result["groups"]

    # 1. The same large training loss can have different mechanisms.
    x = np.array([-2., -1., 0., 1., 2.])
    y = x ** 2
    linear_design = np.column_stack([np.ones(len(x)), x])
    linear_coef = np.linalg.lstsq(linear_design, y, rcond=None)[0]
    quadratic_design = np.column_stack([np.ones(len(x)), x, x ** 2])
    quadratic_coef = np.linalg.lstsq(quadratic_design, y, rcond=None)[0]
    phi = x ** 2
    curvature = 2 * np.mean(phi ** 2)
    histories = {}
    for eta, steps in [(0.05, 12), (0.2, 6)]:
        weight = 0.
        history = []
        for step in range(steps + 1):
            history.append({"step": step, "weight": float(weight),
                            "loss": mse(weight * phi, y)})
            weight -= eta * 2 * np.mean(phi * (weight * phi - y))
        histories[str(eta)] = history
    w0, h = .3, 1e-5
    fd = (mse((w0+h)*phi, y)-mse((w0-h)*phi, y))/(2*h)
    analytic = 2*np.mean(phi*(w0*phi-y))
    check("linear minimum and quadratic representation", close(linear_coef, [2, 0])
          and close(mse(linear_design @ linear_coef, y), 2.8)
          and close(quadratic_coef, [0, 0, 1]))
    check("quadratic gradient finite difference", abs(fd-analytic) < 1e-8)
    check("step size changes optimization", histories["0.05"][1]["loss"] < 6.8
          < histories["0.2"][1]["loss"])
    groups["bias_and_optimization"] = {
        "x": x.tolist(), "y": y.tolist(), "linear_coefficients": linear_coef.tolist(),
        "linear_mse": mse(linear_design @ linear_coef, y),
        "quadratic_coefficients": quadratic_coef.tolist(),
        "quadratic_mse": mse(quadratic_design @ quadratic_coef, y),
        "scalar_model": "prediction = w*x^2; loss = 6.8*(w-1)^2",
        "loss_curvature": float(curvature), "stable_eta_open_interval": [0, 2/curvature],
        "gradient_at_0_3": float(analytic), "finite_difference": float(fd),
        "histories": histories,
    }

    # 2. Explicit identity extension: extra ReLU layers operate on nonnegative h.
    inputs = np.array([[-1., 2.], [0., -.5], [3., 1.]])
    weight = np.array([[1., -2.], [.5, 1.]])  # [out, in]
    hidden = np.maximum(inputs @ weight.T + np.array([.1, -.2]), 0)
    head = np.array([1.5, -.5])
    shallow = hidden @ head + .3
    extended = hidden.copy()
    for _ in range(36):
        extended = np.maximum(extended @ np.eye(2), 0)
    deep = extended @ head + .3
    check("36 identity ReLU layers preserve these hidden states", close(shallow, deep))
    groups["identity_extension"] = {
        "inputs": inputs.tolist(), "nonnegative_hidden": hidden.tolist(),
        "shallow_outputs": shallow.tolist(), "extended_outputs": deep.tolist(),
        "extra_layers": 36, "maximum_difference": float(np.max(abs(shallow-deep))),
        "conditions": "same hidden width; identity weights; zero bias; h>=0 before ReLU",
    }

    # 3. Enumerate dropout masks: evaluation mode itself changes measured loss.
    x = np.arange(1., 5.)
    p = .5
    masks = np.asarray(list(product([0., 1.], repeat=len(x))))
    predictions = masks * x / (1-p)
    losses = np.mean((predictions-x)**2, axis=1)
    expected_loss = p/(1-p)*np.mean(x*x)
    check("dropout expectation and loss", close(predictions.mean(axis=0), x)
          and close(losses.mean(), expected_loss) and close(expected_loss, 7.5))
    groups["same_evaluation_conditions"] = {
        "input_and_target": x.tolist(), "drop_probability": p, "mask_count": len(masks),
        "mean_training_mse_over_all_masks": float(losses.mean()), "evaluation_mse": 0.,
        "expected_prediction": predictions.mean(axis=0).tolist(),
    }

    # 4. A whole family interpolates three points but disagrees between them.
    train_x = np.array([-1., 0., 1.])
    val_x = np.array([-.5, .5])
    def family(z, c):
        return z*z + c*z*(z*z-1)
    rows = []
    for c in [0., 4.]:
        rows.append({"c": c, "train_predictions": family(train_x,c).tolist(),
                     "train_mse": mse(family(train_x,c), train_x**2),
                     "validation_predictions": family(val_x,c).tolist(),
                     "validation_mse": mse(family(val_x,c), val_x**2)})
    extra_x = .5
    g = extra_x*(extra_x**2-1)
    fitted_c = (extra_x**2-extra_x**2)/g
    check("interpolation family", all(close(r["train_mse"],0) for r in rows)
          and close(rows[1]["validation_predictions"], [1.75,-1.25])
          and close(rows[1]["validation_mse"],2.25))
    check("one informative extra sample fixes c", g != 0 and fitted_c == 0)
    groups["interpolation_and_more_data"] = {
        "train_x": train_x.tolist(), "train_y": (train_x**2).tolist(),
        "validation_x": val_x.tolist(), "validation_y": (val_x**2).tolist(),
        "models": rows, "extra_sample": [extra_x,extra_x**2],
        "constraint_coefficient": g, "fitted_c": fitted_c,
        "sign_flip_of_existing_train_points_adds_new_locations": False,
    }

    # 5. Label transformation matters: a sign-sensitive task y=x.
    x = np.array([-1.,1.]); y = x.copy()
    aug_x = np.concatenate([x,-x])
    wrong_y = np.concatenate([y,y])
    correct_y = np.concatenate([y,-y])
    wrong_w = float(aug_x @ wrong_y/(aug_x @ aug_x))
    correct_w = float(aug_x @ correct_y/(aug_x @ aug_x))
    check("augmentation labels", wrong_w == 0 and correct_w == 1
          and mse(aug_x*wrong_w,wrong_y) == 1 and mse(aug_x*correct_w,correct_y) == 0)
    groups["augmentation_labels"] = {
        "augmented_x": aug_x.tolist(), "unchanged_labels": wrong_y.tolist(),
        "transformed_labels": correct_y.tolist(), "wrong_weight": wrong_w,
        "correct_weight": correct_w, "wrong_training_mse": 1., "correct_training_mse": 0.,
    }

    # 6. Exact ridge solutions, with mean squared error and unpenalized no intercept.
    x = np.array([1.,2.]); observed_y = np.array([2.,5.])
    ridge_rows = []
    for lam in [0.,.5,10.]:
        w = float(x @ observed_y/(x @ x+len(x)*lam))
        train_mse = mse(x*w, observed_y)
        grad = 2*np.mean(x*(x*w-observed_y))+2*lam*w
        ridge_rows.append({"lambda":lam,"weight":w,"train_mse":train_mse,
                           "penalized_objective":train_mse+lam*w*w,
                           "validation_prediction":3*w,"validation_mse":(3*w-6)**2,
                           "stationary_gradient":float(grad)})
    check("ridge stationary gradients", max(abs(r["stationary_gradient"]) for r in ridge_rows)<1e-12)
    check("ridge reduces error in this specified clean target", close(ridge_rows[0]["weight"],2.4)
          and close(ridge_rows[1]["weight"],2.) and close(ridge_rows[1]["validation_mse"],0))
    groups["ridge_capacity"] = {"train_x":x.tolist(),"observed_train_y":observed_y.tolist(),
                               "validation_example":[3,6],"assumed_clean_rule":"y=2*x",
                               "loss_convention":"mean((w*x-y)^2)+lambda*w^2","models":ridge_rows}

    # 7. Early stopping is discrete selection along one optimization path.
    train_y = np.array([0.,2.]); val_y = np.array([.8])
    weight = 0.; early=[]
    for step in range(9):
        early.append({"step":step,"weight":weight,"train_mse":mse(weight,train_y),
                      "validation_mse":mse(weight,val_y)})
        check(f"early stopping closed form step {step}", close(weight,1-2.**(-step)))
        weight -= .25*2*(weight-train_y.mean())
    best = min(early,key=lambda r:r["validation_mse"])
    check("early stopping selects second update",best["step"]==2 and close(best["validation_mse"],.0025))
    groups["early_stopping"] = {
        "observed_train_y":train_y.tolist(),"clean_validation_y":val_y.tolist(),
        "eta":.25,"history":early,"selected_step":best["step"],
        "selected_weight":best["weight"],"training_optimum_weight":1.,
        "validation_mse_at_training_optimum":.04,
    }

    # 8. Transcribe numerical tables from the actual lecture frames.
    train_errors = np.array([.28,.18,.14,.10,.34])
    val_errors = np.array([.43,.39,.38,.44])
    cv_table = np.array([[.2,.4,.4],[.4,.5,.5],[.3,.6,.3]])
    check("lecture table selections",train_errors.argmin()+1==4 and val_errors.argmin()+1==3
          and close(cv_table.mean(axis=0),[.3,.5,.4]))
    groups["lecture_tables"] = {
        "source_video":"WeHM2xpYQpw","source_pdf":"ml2021-overfit-v6",
        "layers":[1,2,3,4,5],"training_errors_in_k":train_errors.tolist(),
        "validation_layers":[1,2,3,4],"validation_errors_in_k":val_errors.tolist(),
        "2021_02_26_three_layer_absolute_error_in_k":2.58,
        "cv_rows_are_folds_columns_are_models":cv_table.tolist(),
        "cv_model_means":cv_table.mean(axis=0).tolist(),"cv_chosen_model":1,
        "three_models_three_folds_training_runs":9,"full_data_refits":1,
    }

    # 9. Same x distribution, changed conditional target. Fresh old-regime data
    # identifies the old relation more precisely while target risk remains four.
    old_regime=[]
    target_x = np.array([-2.,-1.,1.,2.]); target_y=target_x+2
    for n in [4,40,400]:
        x=np.linspace(-2,2,n); design=np.column_stack([np.ones(n),x])
        coef=np.linalg.lstsq(design,x,rcond=None)[0]
        pred=np.column_stack([np.ones(len(target_x)),target_x]) @ coef
        old_regime.append({"n":n,"coef":coef.tolist(),"target_mse":mse(pred,target_y)})
    recent_coef=np.linalg.lstsq(np.column_stack([np.ones(4),target_x]),target_y,rcond=None)[0]
    check("old regime sample size and new conditional target",all(close(r["target_mse"],4) for r in old_regime)
          and close(recent_coef,[2,1]))
    group_accuracy=np.array([[.95,.40],[.80,.80]])  # models x groups
    old_mix=np.array([.9,.1]); new_mix=np.array([.2,.8])
    check("group mixture changes model preference",(group_accuracy@old_mix).argmax()==0
          and (group_accuracy@new_mix).argmax()==1)
    groups["distribution_and_population"]={
        "old_rule":"y=x","new_rule":"y=x+2","old_regime_fits":old_regime,
        "recent_data_coefficients":recent_coef.tolist(),
        "models_by_group_accuracy":group_accuracy.tolist(),
        "old_group_weights":old_mix.tolist(),"new_group_weights":new_mix.tolist(),
        "old_aggregate_accuracy":(group_accuracy@old_mix).tolist(),
        "new_aggregate_accuracy":(group_accuracy@new_mix).tolist(),
    }

    # 10. A user lookup exposes exactly which prediction problem a split measures.
    user_labels=np.array([0,1,1,0,0,1,1,0])
    user=np.repeat(np.arange(8),4); labels=np.repeat(user_labels,4)
    within_train=np.arange(len(user))%4 != 3
    group_train=user<4
    split_rows=[]
    for name,mask in [("same users, new messages",within_train),("new users",group_train)]:
        seen={int(g):int(labels[np.flatnonzero(mask & (user==g))[0]]) for g in np.unique(user[mask])}
        default=int(labels[mask].mean()>.5)
        guesses=np.array([seen.get(int(g),default) for g in user[~mask]])
        split_rows.append({"split":name,"train_rows":int(mask.sum()),"validation_rows":int((~mask).sum()),
                           "train_users":np.unique(user[mask]).tolist(),
                           "validation_users":np.unique(user[~mask]).tolist(),
                           "seen_user_fraction":float(np.mean([int(g) in seen for g in user[~mask]])),
                           "accuracy":float(np.mean(guesses==labels[~mask]))})
    check("split unit changes lookup task",split_rows[0]["accuracy"]==1 and split_rows[1]["accuracy"]==.5)
    groups["split_unit"]={"labels_by_user":user_labels.tolist(),"messages_per_user":4,"results":split_rows}

    # 11. Fixed random models: exact binomial order statistics plus Monte Carlo.
    def expected_best(n,k):
        pmf=np.array([math.comb(n,j)/2**n for j in range(n+1)])
        cdf=np.cumsum(pmf)
        return float(np.sum(1-cdf[:-1]**k)/n)
    rng=np.random.default_rng(20261110)
    random_rows=[]
    for k in [1,4,16,64]:
        n=4; repeats=20000
        correct_val=rng.binomial(n,.5,size=(repeats,k))
        chosen=correct_val.argmax(axis=1)
        correct_test=rng.binomial(20,.5,size=(repeats,k))
        val_accuracy=correct_val[np.arange(repeats),chosen]/n
        test_accuracy=correct_test[np.arange(repeats),chosen]/20
        exact_best=expected_best(n,k)
        perfect=1-(1-2.**(-n))**k
        check(f"random selection Monte Carlo K={k}",abs(val_accuracy.mean()-exact_best)<.006
              and abs(test_accuracy.mean()-.5)<.006)
        random_rows.append({"candidate_count":k,"validation_n":n,"independent_test_n":20,
                            "repeats":repeats,"exact_expected_best_validation":exact_best,
                            "probability_at_least_one_perfect_validation":perfect,
                            "empirical_best_validation":float(val_accuracy.mean()),
                            "empirical_selected_model_test":float(test_accuracy.mean()),
                            "true_accuracy_of_every_candidate":.5})
    # Exhaust all predictions for two models, two validation and two test cases.
    exhaustive=[]
    for bits in product([0,1],repeat=8):
        a=np.array(bits).reshape(2,4)
        chosen=int(np.argmax(a[:,:2].sum(axis=1)))
        exhaustive.append([a[chosen,:2].mean(),a[chosen,2:].mean()])
    exhaustive=np.asarray(exhaustive)
    check("exhaustive selected heldout accuracy",close(exhaustive.mean(axis=0),[.6875,.5]))
    groups["random_model_selection"]={"rows":random_rows,"exhaustive_states":len(exhaustive),
                                     "exhaustive_n":2,"exhaustive_k":2,
                                     "exhaustive_mean_validation_and_test":exhaustive.mean(axis=0).tolist()}

    # 12. Finite-class, bounded-loss uniform deviation and excess-risk inequality.
    failure=.05; epsilon=.05
    bound_rows=[]
    for k in [3,1000,10**30]:
        needed=math.ceil(math.log(2*k/failure)/(2*epsilon**2))
        check(f"minimal sufficient integer N K={k}",
              2*k*math.exp(-2*needed*epsilon**2)<=failure
              and 2*k*math.exp(-2*(needed-1)*epsilon**2)>failure)
        bound_rows.append({"fixed_candidate_count":k,"failure_probability":failure,
                           "uniform_deviation":epsilon,"sufficient_validation_n":needed,
                           "epsilon_when_n_200":math.sqrt(math.log(2*k/failure)/(2*200)),
                           "epsilon_when_n_2000":math.sqrt(math.log(2*k/failure)/(2*2000))})
    true_risks=np.array([.20,.22,.25]); observed=np.array([.23,.19,.24])
    selected=int(observed.argmin()); oracle=int(true_risks.argmin())
    uniform_error=float(abs(true_risks-observed).max())
    excess=float(true_risks[selected]-true_risks[oracle])
    check("two epsilon selection inequality",excess <= 2*uniform_error+1e-12)
    groups["finite_candidate_bound"]={
        "conditions":["candidates fixed independently of validation after conditioning on training",
                      "N independent examples from target distribution","loss in [0,1]"],
        "rows":bound_rows,"example_true_risks":true_risks.tolist(),
        "example_validation_risks":observed.tolist(),"chosen_index":selected,
        "best_true_index":oracle,"actual_uniform_error":uniform_error,"selected_excess_risk":excess,
        "two_epsilon":2*uniform_error,
    }

    # 13. Averages and preprocessing specify the evaluated unit and data flow.
    sizes=np.array([50,100,150]); correct=np.array([40,84,123])
    fold_rates=correct/sizes
    train_x=np.array([0.,2.]); validation_x=np.array([10.])
    train_mean=float(train_x.mean()); train_std=float(train_x.std())
    all_x=np.concatenate([train_x,validation_x])
    pooled_mean=float(all_x.mean()); pooled_std=float(all_x.std())
    check("fold aggregation",close(correct.sum()/sizes.sum(),247/300) and close(fold_rates.mean(),.82))
    check("train-only preprocessing",train_mean==1 and train_std==1
          and ((validation_x-train_mean)/train_std)[0]==9)
    groups["aggregation_and_preprocessing"]={
        "fold_sizes":sizes.tolist(),"correct_counts":correct.tolist(),
        "fold_rates":fold_rates.tolist(),"fold_equal_mean":float(fold_rates.mean()),
        "example_equal_mean":float(correct.sum()/sizes.sum()),
        "train_values":train_x.tolist(),"validation_values":validation_x.tolist(),
        "train_mean":train_mean,"train_std_ddof_0":train_std,
        "train_fitted_validation_z":((validation_x-train_mean)/train_std).tolist(),
        "pooled_mean":pooled_mean,"pooled_std_ddof_0":pooled_std,
        "pooled_validation_z":((validation_x-pooled_mean)/pooled_std).tolist(),
        "fixed_20_cases":{"correct":16,"accuracy":.8},
        "after_removing_four_errors":{"retained":16,"coverage":.8,"conditional_accuracy":1.},
    }

    # 14. Nested CV trains every transform inside its fold; outer data evaluates
    # the whole degree-selection procedure. The final model is refit on all data.
    rng=np.random.default_rng(20261110)
    x=np.linspace(-2.,2.,30)
    clean=lambda z: .3+1.5*z-.6*z*z
    y=clean(x)+rng.normal(0,.3,len(x))
    degrees=[0,1,2,5]
    fit_log=[]
    def fit_predict(train_ids,evaluation_ids,degree):
        train_ids=np.asarray(train_ids); evaluation_ids=np.asarray(evaluation_ids)
        check("CV heldout IDs disjoint",not np.intersect1d(train_ids,evaluation_ids).size)
        mean=float(x[train_ids].mean()); std=float(x[train_ids].std())
        std=std or 1.
        design=np.polynomial.polynomial.polyvander((x[train_ids]-mean)/std,degree)
        coef=np.linalg.lstsq(design,y[train_ids],rcond=None)[0]
        prediction=np.polynomial.polynomial.polyval((x[evaluation_ids]-mean)/std,coef)
        fit_log.append({"train_ids":train_ids.tolist(),"evaluation_ids":evaluation_ids.tolist(),
                        "degree":degree,"train_mean":mean,"train_std":std})
        return prediction, {"degree":degree,"mean":mean,"std":std,"coef":coef.tolist()}
    def select(ids,fold_count,seed):
        permutation=np.random.default_rng(seed).permutation(ids)
        folds=np.array_split(permutation,fold_count)
        scores=[]
        for degree in degrees:
            sse=0.; count=0
            for validation in folds:
                training=np.setdiff1d(ids,validation)
                pred,_=fit_predict(training,validation,degree)
                sse+=float(np.sum((pred-y[validation])**2));count+=len(validation)
            scores.append(sse/count)
        return degrees[int(np.argmin(scores))], scores
    outer_folds=np.array_split(np.random.default_rng(10).permutation(len(x)),5)
    outer_predictions=np.empty_like(y); outer_records=[]
    ids=np.arange(len(x))
    for fold,validation in enumerate(outer_folds):
        training=np.setdiff1d(ids,validation)
        degree,inner_scores=select(training,3,100+fold)
        pred,_=fit_predict(training,validation,degree)
        outer_predictions[validation]=pred
        outer_records.append({"outer_fold":fold+1,"training_ids":training.tolist(),
                              "validation_ids":validation.tolist(),"chosen_degree":degree,
                              "inner_cv_mse_by_degree":inner_scores,
                              "outer_mse":mse(pred,y[validation])})
    nested_fit_count=len(fit_log)
    final_degree,final_scores=select(ids,5,20)
    _,model=fit_predict(ids,np.array([],dtype=int),final_degree)
    grid=np.linspace(-2,2,101)
    final_prediction=np.polynomial.polynomial.polyval((grid-model["mean"])/model["std"],model["coef"])
    check("nested fit count",nested_fit_count==5*(3*4+1) and len(fit_log)==86)
    check("every observation predicted once out of fold",sorted(np.concatenate(outer_folds))==list(range(len(x))))
    groups["nested_cv_and_refit"]={
        "x":x.tolist(),"y":y.tolist(),"candidate_degrees":degrees,
        "outer_folds":outer_records,"nested_oof_mse":mse(outer_predictions,y),
        "nested_fit_count":nested_fit_count,"final_cv_mse_by_degree":final_scores,
        "selected_degree_for_final_refit":final_degree,"final_model":model,
        "total_fits_with_final_selection_and_refit":len(fit_log),
        "clean_grid_mse_after_final_refit":mse(final_prediction,clean(grid)),
        "fit_log":fit_log,
    }

    # Scientific charts are generated from these same computed arrays.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.facecolor":"#fbfaf7","axes.facecolor":"#fbfaf7",
                         "svg.fonttype":"none"})
    dense=np.linspace(-1.12,1.12,400)
    fig,ax=plt.subplots(figsize=(7.2,4.8),layout="constrained")
    ax.plot(dense,family(dense,0),color="#28676c",lw=2.6,label="c = 0")
    ax.plot(dense,family(dense,4),color="#b6593e",lw=2.6,label="c = 4")
    ax.scatter([-1,0,1],[1,0,1],s=65,color="#172c3b",zorder=5,label="Train")
    ax.scatter([-.5,.5],[.25,.25],s=70,marker="D",facecolors="#deb13a",
               edgecolors="#172c3b",zorder=6,label="Validation")
    ax.set(xlabel="x",ylabel="Prediction",title="Both fit the same three training points")
    ax.legend(ncols=2);ax.grid(alpha=.16)
    fig.savefig(FIG/"interpolation-family.svg");plt.close(fig)

    fig,ax=plt.subplots(figsize=(7.2,4.5),layout="constrained")
    ks=[r["candidate_count"] for r in random_rows]
    best_values=[r["exact_expected_best_validation"] for r in random_rows]
    ax.plot(ks,best_values,"o-",color="#b6593e",lw=2.5,label="Best validation (exact expectation)")
    ax.axhline(.5,color="#28676c",lw=2.5,label="Selected model: independent test expectation")
    ax.set(xscale="log",ylim=(.45,1.04),xlabel="Number of fixed random candidates",
           ylabel="Accuracy",title="Validation has four cases; every candidate is 50% correct")
    ax.set_xticks(ks,[str(k) for k in ks]);ax.legend(loc="lower right",fontsize=10)
    ax.grid(alpha=.16)
    fig.savefig(FIG/"selection-optimism.svg");plt.close(fig)

    result["figures"]=[(FIG/"interpolation-family.svg").relative_to(ROOT).as_posix(),
                       (FIG/"selection-optimism.svg").relative_to(ROOT).as_posix()]
    result["checks"]={"count":len(CHECKS),"all_passed":True,"names":CHECKS}
    path=OUT/"results.json"
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps({"groups":len(groups),"checks":len(CHECKS),"all_passed":True,
                      "output":path.relative_to(ROOT).as_posix(),
                      "random_selection":random_rows,"bounds":bound_rows,
                      "nested_cv_mse":groups["nested_cv_and_refit"]["nested_oof_mse"],
                      "final_degree":final_degree,"final_clean_grid_mse":groups["nested_cv_and_refit"]["clean_grid_mse_after_final_refit"]},
                     ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
