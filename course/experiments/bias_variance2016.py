"""Repeated-data experiments for Hung-yi Lee's ML2016 bias/variance lecture."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse, json, time
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import legvander

SIGMA = 0.3
SEED = 20261114

def truth(x):
    return np.sin(np.pi * np.asarray(x)) + 0.3 * np.asarray(x)

def fit_poly(x, y, degree, lam=0.0):
    """Minimize mean squared training error + lam * sum(nonintercept beta**2).
    Legendre basis is fixed in advance on [-1,1]; no data-estimated preprocessing.
    """
    a = legvander(np.asarray(x), degree)
    if lam:
        penalty = np.eye(degree + 1)[1:] * np.sqrt(len(x) * lam)
        a = np.vstack([a, penalty])
        y = np.concatenate([y, np.zeros(degree)])
    return np.linalg.lstsq(a, y, rcond=None)[0]

def fit_many(x, y, degree, lam=0.0):
    return np.stack([fit_poly(xx, yy, degree, lam) for xx, yy in zip(x, y)])

def describe_fits(coefs, x, y, qx, degree, lam):
    pred = coefs @ legvander(qx, degree).T
    mean = pred.mean(axis=0)
    bias2 = (mean - truth(qx)) ** 2
    variance = pred.var(axis=0, ddof=0)
    risks = np.mean((pred - truth(qx)[None, :]) ** 2, axis=1)
    trainpred = np.einsum("rnd,rd->rn", legvander(x, degree), coefs)
    trainerr = np.mean((trainpred - y) ** 2, axis=1)
    centered = pred - mean[None, :]
    pointmse = np.mean((pred - truth(qx)[None, :]) ** 2, axis=0)
    return {
        "n": int(x.shape[1]), "degree": degree, "lambda": lam,
        "fits": int(len(coefs)), "mean_train_mse": float(trainerr.mean()),
        "mean_bias_squared": float(bias2.mean()), "mean_variance": float(variance.mean()),
        "mean_truth_mse": float(risks.mean()),
        "expected_new_y_mse": float(risks.mean() + SIGMA**2),
        "truth_mse_quantiles": {str(q): float(np.quantile(risks, q)) for q in [0.5,0.9,0.99,1]},
        "decomposition_max_abs": float(np.max(np.abs(pointmse-bias2-variance))),
        "cross_term_max_abs": float(np.max(np.abs(centered.mean(axis=0)))),
        "mean_prediction": mean.tolist(), "point_bias_squared": bias2.tolist(),
        "point_variance": variance.tolist(),
        "prediction_p05": np.quantile(pred, .05, axis=0).tolist(),
        "prediction_p95": np.quantile(pred, .95, axis=0).tolist(),
        "largest_risk_universe": int(np.argmax(risks)),
    }, trainerr, risks

def estimator_experiment(repetitions=50000):
    rng = np.random.default_rng(SEED + 100)
    mu, variance = 2.0, 4.0
    all_draws = rng.normal(mu, np.sqrt(variance), (repetitions, 100))
    records, arrays = [], {}
    for n in [5,20,100]:
        draws = all_draws[:, :n]
        m = draws.mean(axis=1)
        ss = np.sum((draws-m[:, None])**2, axis=1)
        estimates = {"divide_N": ss/n, "divide_N_minus_1": ss/(n-1)}
        row={"n":n,"mean_empirical":float(m.mean()),"mean_variance_empirical":float(m.var()),
             "mean_variance_theory":variance/n,"fixed_c_variance":0.0,"variance_estimators":{}}
        for label,values in estimates.items():
            denom = n if label == "divide_N" else n-1
            expected = (n-1)/denom*variance
            var = 2*(n-1)*variance**2/denom**2
            row["variance_estimators"][label] = {
                "mean_empirical":float(values.mean()),"mean_theory":expected,
                "mse_empirical":float(np.mean((values-variance)**2)),
                "mse_theory":var+(expected-variance)**2,
                "variance_theory":var,"bias_theory":expected-variance}
        records.append(row)
        arrays[f"mean_n{n}"]=m
        arrays[f"biased_variance_n{n}"]=estimates["divide_N"]
        arrays[f"unbiased_variance_n{n}"]=estimates["divide_N_minus_1"]
    return {"mu":mu,"population_variance":variance,"repetitions":repetitions,"records":records},arrays

def fixed_design_experiment(qx, repetitions):
    rng=np.random.default_rng(SEED+200)
    x=np.linspace(-1,1,10)
    y=truth(x)[None,:]+rng.normal(0,SIGMA,(repetitions,len(x)))
    records=[]; arrays={"x":x,"y":y}
    for degree in [1,3,5]:
        a=legvander(x,degree); aq=legvander(qx,degree)
        # Multiple right-hand sides: every column is a genuinely different fitted dataset.
        coefs=np.linalg.lstsq(a,y.T,rcond=None)[0].T
        influence=aq@np.linalg.pinv(a)
        analytic_mean=influence@truth(x)
        analytic_var=SIGMA**2*np.sum(influence**2,axis=1)
        pred=coefs@aq.T
        records.append({"degree":degree,"mean_bias_squared_theory":float(np.mean((analytic_mean-truth(qx))**2)),
                        "mean_variance_theory":float(analytic_var.mean()),
                        "mean_variance_empirical":float(pred.var(axis=0).mean()),
                        "mean_prediction_theory":analytic_mean.tolist(),
                        "point_variance_theory":analytic_var.tolist(),
                        "mean_prediction_empirical":pred.mean(axis=0).tolist()})
        arrays[f"coef_degree{degree}"]=coefs
    return {"n":10,"repetitions":repetitions,"records":records},arrays

def selection_experiment(qx, repetitions=600):
    rng=np.random.default_rng(SEED+300)
    candidates=[{"degree":d,"lambda":lam} for lam in [0.,.001,.01,.1,1.] for d in [1,2,3,4,5]]
    losses=np.zeros((repetitions,len(candidates)))
    risks=np.zeros_like(losses); final_risk=np.zeros(repetitions)
    all_x=rng.uniform(-1,1,(repetitions,50))
    all_y=truth(all_x)+rng.normal(0,SIGMA,all_x.shape)
    all_coefs=np.zeros((repetitions,len(candidates),6))
    winners=[]
    for r,(x,y) in enumerate(zip(all_x,all_y)):
        for k,c in enumerate(candidates):
            coef=fit_poly(x[:30],y[:30],c["degree"],c["lambda"])
            all_coefs[r,k,:len(coef)]=coef
            valpred=legvander(x[30:],c["degree"])@coef
            losses[r,k]=np.mean((valpred-y[30:])**2)
            p=legvander(qx,c["degree"])@coef
            risks[r,k]=np.mean((p-truth(qx))**2)+SIGMA**2
        best=int(np.argmin(losses[r]));winners.append(best); c=candidates[best]
        coef=fit_poly(x,y,c["degree"],c["lambda"])
        final_risk[r]=np.mean((legvander(qx,c["degree"])@coef-truth(qx))**2)+SIGMA**2
    winners=np.asarray(winners); rows=np.arange(repetitions)
    groups=[]
    for count in [5,10,25]:
        chosen=np.argmin(losses[:,:count],axis=1)
        groups.append({"candidate_count":count,
                       "selected_validation_mse":float(losses[rows,chosen].mean()),
                       "selected_expected_fresh_y_mse":float(risks[rows,chosen].mean()),
                       "optimism_fresh_minus_validation":float(np.mean(risks[rows,chosen]-losses[rows,chosen]))})
    # Candidate d=3, lambda=.01 is declared before examining any holdout labels.
    declared=12
    summary={"repetitions":repetitions,"train_size":30,"validation_size":20,
             "candidates":candidates,"candidate_groups":groups,
             "declared_candidate_index":declared,
             "declared_validation_mse":float(losses[:,declared].mean()),
             "declared_expected_fresh_y_mse":float(risks[:,declared].mean()),
             "mean_expected_fresh_y_mse_after_refit50":float(final_risk.mean()),
             "winner_counts":np.bincount(winners,minlength=len(candidates)).tolist()}
    arrays={"x":all_x,"y":all_y,"coefs":all_coefs,"validation_losses":losses,
            "expected_fresh_y_risks":risks,"winners":winners,"refit50_risks":final_risk}
    return summary,arrays

def cross_validation_experiment():
    rng=np.random.default_rng(SEED+400)
    x=rng.uniform(-1,1,60);y=truth(x)+rng.normal(0,SIGMA,60)
    folds=np.array_split(rng.permutation(60),3)
    candidates=[{"degree":d,"lambda":lam} for lam in [0.,.001,.01,.1,1.] for d in [1,2,3,4,5]]
    records=[];coefs=np.zeros((len(candidates),3,6))
    for k,c in enumerate(candidates):
        scores=[]
        for f,valid in enumerate(folds):
            train=np.concatenate([folds[j] for j in range(3) if j!=f])
            coef=fit_poly(x[train],y[train],c["degree"],c["lambda"])
            coefs[k,f,:len(coef)]=coef
            scores.append(float(np.mean((legvander(x[valid],c["degree"])@coef-y[valid])**2)))
        records.append({**c,"fold_mse":scores,"mean_cv_mse":float(np.mean(scores))})
    winner=int(np.argmin([r["mean_cv_mse"] for r in records]))
    choice=records[winner]
    final=fit_poly(x,y,choice["degree"],choice["lambda"])
    # Test data is drawn only after the model choice has been fixed.
    tx=rng.uniform(-1,1,2000);ty=truth(tx)+rng.normal(0,SIGMA,2000)
    tp=legvander(tx,choice["degree"])@final
    qx=np.linspace(-1,1,201)
    summary={"n":60,"folds":3,"records":records,"selected_index":winner,"selected":choice,
             "train_indices_per_fold":[np.concatenate([folds[j] for j in range(3) if j!=f]).tolist() for f in range(3)],
             "validation_indices_per_fold":[f.tolist() for f in folds],
             "final_coefficients":final.tolist(),"untouched_test_size":2000,
             "untouched_test_mse":float(np.mean((tp-ty)**2)),
             "expected_fresh_y_mse_grid":float(np.mean((legvander(qx,choice["degree"])@final-truth(qx))**2)+SIGMA**2),
             "lecture_three_fold_table":[[.2,.4,.3],[.4,.5,.6],[.4,.5,.3]],
             "lecture_three_fold_means":[.3,.5,.4]}
    return summary,{"x":x,"y":y,"folds":np.stack(folds),"fold_coefs":coefs,
                    "final_coef":final,"test_x":tx,"test_y":ty,"test_prediction":tp}

def optimization_example():
    x=np.linspace(-1,1,21);a=np.column_stack([np.ones_like(x),x]);y=1+2*x
    coef=np.zeros(2);trace=[]
    for step in range(101):
        loss=float(np.mean((a@coef-y)**2))
        trace.append({"step":step,"loss":loss,"intercept":float(coef[0]),"slope":float(coef[1])})
        if step<100:coef-=.1*(2*a.T@(a@coef-y)/len(x))
    exact=np.linalg.lstsq(a,y,rcond=None)[0]
    return {"trace":trace,"least_squares_coefficients":exact.tolist(),
            "least_squares_loss":float(np.mean((a@exact-y)**2))}

def run(out,repetitions=5000):
    started=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    x=rng.uniform(-1,1,(repetitions,100))
    noise=rng.normal(0,SIGMA,x.shape);y=truth(x)+noise
    qx=np.linspace(-1,1,201)
    np.savez_compressed(out/"training-draws.npz",x=x,y=y,noise=noise,query_x=qx)
    records=[];fitdata={}
    for n in [10,30,100]:
        for degree in [1,2,3,4,5]:
            coef=fit_many(x[:,:n],y[:,:n],degree)
            info,trainerr,risks=describe_fits(coef,x[:,:n],y[:,:n],qx,degree,0.)
            key=f"n{n}_d{degree}_lambda0"
            records.append({"key":key,**info})
            fitdata[key+"_coef"]=coef;fitdata[key+"_train_mse"]=trainerr;fitdata[key+"_truth_mse"]=risks
            print(json.dumps({k:info[k] for k in ["n","degree","mean_bias_squared","mean_variance","expected_new_y_mse"]}),flush=True)
    regularized=[]
    for lam in [.001,.01,.1,1.]:
        coef=fit_many(x[:,:10],y[:,:10],5,lam)
        info,trainerr,risks=describe_fits(coef,x[:,:10],y[:,:10],qx,5,lam)
        key=f"n10_d5_lambda{lam:g}"
        regularized.append({"key":key,**info})
        fitdata[key+"_coef"]=coef;fitdata[key+"_train_mse"]=trainerr;fitdata[key+"_truth_mse"]=risks
    np.savez_compressed(out/"fitted-models.npz",**fitdata)
    estimators,ea=estimator_experiment();np.savez_compressed(out/"estimators.npz",**ea)
    fixed,fa=fixed_design_experiment(qx,repetitions);np.savez_compressed(out/"fixed-design.npz",**fa)
    selection,sa=selection_experiment(qx);np.savez_compressed(out/"selection.npz",**sa)
    cv,ca=cross_validation_experiment();np.savez_compressed(out/"cross-validation.npz",**ca)
    toy_pred=np.array([1.,2.,3.]);toy_truth=2.5
    toy={"predictions":toy_pred.tolist(),"truth":toy_truth,
         "mean_prediction":float(toy_pred.mean()),"bias_squared":float((toy_pred.mean()-toy_truth)**2),
         "variance":float(toy_pred.var()),"truth_mse":float(np.mean((toy_pred-toy_truth)**2)),
         "new_y_noise_variance":.25,
         "expected_new_y_mse":float(np.mean((toy_pred-toy_truth)**2)+.25)}
    result={"seed":SEED,"sigma":SIGMA,"truth":"sin(pi*x)+0.3*x","basis":"Legendre P0...Pd on [-1,1]",
            "objective":"mean squared training error + lambda * sum(beta[1:]**2)",
            "query_grid":{"start":-1,"stop":1,"points":201,"aggregation":"equal-weight mean over grid"},
            "repetitions":repetitions,"ordinary":records,"regularized":regularized,
            "estimators":estimators,"fixed_design":fixed,"selection":selection,"cross_validation":cv,
            "toy_decomposition":toy,"optimization":optimization_example(),
            "fitted_dataset_model_pairs":repetitions*(15+4+3)+600*26+25*3+1,
            "runtime_seconds":time.perf_counter()-started}
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out),"fitted_pairs":result["fitted_dataset_model_pairs"],"seconds":result["runtime_seconds"],
                      "selected":cv["selected"],"test_mse":cv["untouched_test_mse"],
                      "selection_bias":selection["candidate_groups"]},ensure_ascii=False),flush=True)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="experiments/output/bias-variance-2016")
    p.add_argument("--repetitions",type=int,default=5000);args=p.parse_args()
    run(args.out,args.repetitions)
