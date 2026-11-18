"""2022 LA HW5: monthly windows, validation selection and hourly test evaluation."""
from pathlib import Path
import csv, json, os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("MKL_NUM_THREADS","2")
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA_ROOT=ROOT/"sources/code/la2022-regression-official/data"
ATTRS=["AMB_TEMP","CH4","CO","NMHC","NO","NO2","NOx","O3","PM10","PM2.5","RAINFALL","RH","SO2","THC","WD_HR","WIND_DIREC","WIND_SPEED","WS_HR"]
DEFAULT_CONFIG=dict(history_values=list(range(1,31)),features="all",add_bias=True,show_month=1,trace_hours=48,window_target=4,toy_x=[0,1,2],toy_y=[2,3,4])

def mse(predicted, actual):
    return float(np.mean((predicted-actual)**2))

def load_months(split):
    with (DATA_ROOT/(split+".csv")).open(encoding="utf-8",newline="") as f:
        rows=list(csv.reader(f))[1:]
    values=np.array([[float(v) for v in r[3:]] for r in rows]).reshape(-1,18,24)
    dates=[rows[i][0] for i in range(0,len(rows),18)]
    result=[]
    for month in range(1,13):
        ids=[i for i,d in enumerate(dates) if int(d.split("/")[1])==month]
        blocks=values[ids]
        hours=blocks.transpose(0,2,1).reshape(-1,18)
        times=[f"{dates[i]} {h:02d}:00" for i in ids for h in range(24)]
        result.append(dict(month=month,hours=hours,times=times,days=len(ids),dates=[dates[i] for i in ids]))
    return result

def make_windows(months, history, features="all", add_bias=True, target_start=None, stride=1):
    columns=list(range(18)) if features=="all" else [9]
    xs=[];ys=[];meta=[]
    for month in months:
        hours=month["hours"]
        start=history if target_start is None else max(history,target_start)
        positions=list(range(start,len(hours),stride))
        x=np.array([hours[t-history:t,columns].reshape(-1) for t in positions])
        if add_bias:x=np.column_stack([x,np.ones(len(x))])
        xs.append(x);ys.append(hours[positions,9])
        meta.extend(dict(month=month["month"],target_hour=t,time=month["times"][t],history_start=month["times"][t-history],history_end=month["times"][t-1],persistence=float(hours[t-1,9])) for t in positions)
    return np.vstack(xs),np.concatenate(ys),meta

def fit_sweep(train,validation,history_values,features,add_bias):
    history_values=sorted(set(history_values))
    fixed_start=max(history_values)
    rows=[];weights={}
    for n in history_values:
        x,y,_=make_windows(train,n,features,add_bias)
        v,vy,_=make_windows(validation,n,features,add_bias)
        fv,fy,_=make_windows(validation,n,features,add_bias,target_start=fixed_start)
        w,_,rank,singular=np.linalg.lstsq(x,y,rcond=None)
        weights[n]=w
        rows.append(dict(N=n,features=features,add_bias=bool(add_bias),train_samples=len(y),validation_samples=len(vy),fixed_validation_samples=len(fy),columns=x.shape[1],rank=int(rank),train_mse=mse(x@w,y),validation_mse=mse(v@w,vy),fixed_validation_mse=mse(fv@w,fy),largest_singular_value=float(singular[0]),smallest_singular_value=float(singular[-1]),bias=float(w[-1]) if add_bias else None))
    best=min(rows,key=lambda r:(r["validation_mse"],r["N"]))
    fixed_best=min(rows,key=lambda r:(r["fixed_validation_mse"],r["N"]))
    return dict(rows=rows,best_N=best["N"],best_validation_mse=best["validation_mse"],fixed_best_N=fixed_best["N"],fixed_best_mse=fixed_best["fixed_validation_mse"],fixed_start=fixed_start,features=features,add_bias=bool(add_bias)),weights

def toy_fit(xs,ys):
    x=np.asarray(xs,dtype=float);y=np.asarray(ys,dtype=float)
    design=np.column_stack([x,np.ones(len(x))])
    w=np.linalg.lstsq(design,y,rcond=None)[0]
    w0=np.linalg.lstsq(x[:,None],y,rcond=None)[0]
    p=design@w;p0=x*w0[0]
    return dict(x=x.tolist(),y=y.tolist(),with_bias_weights=w.tolist(),without_bias_slope=float(w0[0]),with_bias_prediction=p.tolist(),without_bias_prediction=p0.tolist(),with_bias_mse=mse(p,y),without_bias_mse=mse(p0,y),with_bias_normal_matrix=(design.T@design).tolist(),with_bias_normal_rhs=(design.T@y).tolist())

def run_experiment(config=None,output_dir=None):
    cfg=dict(DEFAULT_CONFIG);cfg.update(config or {})
    train=load_months("train");validation=load_months("validation");test=load_months("test")
    arm_specs=[("all",True),("all",False),("pm25",True)]
    primary=(cfg["features"],bool(cfg["add_bias"]))
    if primary not in arm_specs:arm_specs.append(primary)
    arms={};primary_weights=None
    def arm_key(features,bias):return features+("_bias" if bias else "_no_bias")
    for features,bias in arm_specs:
        arm,weights=fit_sweep(train,validation,cfg["history_values"],features,bias)
        key=arm_key(features,bias);arms[key]=arm
        if (features,bias)==primary:primary_weights=weights
    primary_key=arm_key(*primary);chosen=arms[primary_key]
    n=chosen["best_N"];w=primary_weights[n]
    tx,ty,meta=make_windows(test,n,*primary)
    pred=tx@w
    persist=np.array([m["persistence"] for m in meta])
    sx,sy,smeta=make_windows(test,n,*primary,stride=n+1)
    sp=sx@w
    monthly=[]
    for month in range(1,13):
        ids=np.array([i for i,m in enumerate(meta) if m["month"]==month])
        monthly.append(dict(month=month,hours=len(test[month-1]["hours"]),samples=len(ids),mse=mse(pred[ids],ty[ids]),persistence_mse=mse(persist[ids],ty[ids])))
    predictions=[dict(**m,actual=float(y),prediction=float(p),error=float(p-y),squared_error=float((p-y)**2)) for m,y,p in zip(meta,ty,pred)]
    show=test[cfg["show_month"]-1]
    t=max(n,int(cfg["window_target"]))
    feature_cols=list(range(18)) if cfg["features"]=="all" else [9]
    window_data=show["hours"][t-n:t,feature_cols]
    row=np.r_[window_data.reshape(-1),1.] if cfg["add_bias"] else window_data.reshape(-1)
    selected=dict(month=cfg["show_month"],target_hour=t,history_start=show["times"][t-n],history_end=show["times"][t-1],target_time=show["times"][t],history_pm25=show["hours"][t-n:t,9].tolist(),actual=float(show["hours"][t,9]),prediction=float(row@w),features=cfg["features"],add_bias=cfg["add_bias"],row_columns=len(row),row_values=row.tolist())
    result=dict(config=cfg,primary_key=primary_key,arms=arms,selected_N=n,weights=w.tolist(),test=dict(samples=len(ty),columns=tx.shape[1],mse=mse(pred,ty),rmse=float(np.sqrt(mse(pred,ty))),persistence_mse=mse(persist,ty),strided_samples=len(sy),strided_mse=mse(sp,sy),strided_stride=n+1,strided_first_times=[m["time"] for m in smeta[:6]],hourly_first_times=[m["time"] for m in meta[:6]],monthly=monthly,unweighted_monthly_mean=float(np.mean([m["mse"] for m in monthly])),weighted_monthly_mean=float(sum(m["samples"]*m["mse"] for m in monthly)/len(ty))),selected_window=selected,predictions=predictions,toy=toy_fit(cfg["toy_x"],cfg["toy_y"]),data_summary=[dict(split=name,days=sum(m["days"] for m in months),hours=sum(len(m["hours"]) for m in months),monthly_days=[m["days"] for m in months],first_time=months[0]["times"][0],last_time=months[-1]["times"][-1]) for name,months in [("train",train),("validation",validation),("test",test)]],numpy_version=np.__version__)
    if output_dir is not None:
        out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
        (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        np.save(out/"weights.npy",w)
        (out/"ans.txt").write_text(str(n)+"\n"+str(result["test"]["mse"])+"\n",encoding="utf-8")
        with (out/"sweep.csv").open("w",encoding="utf-8",newline="") as f:
            keys=["arm"]+list(next(iter(arms.values()))["rows"][0])
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
            for key,arm in arms.items():
                for row in arm["rows"]:writer.writerow(dict(arm=key,**row))
        with (out/"hourly-predictions.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(predictions)
    return result

if __name__=="__main__":
    result=run_experiment(output_dir=ROOT/"experiments/output/la-regression2022/default")
    print(json.dumps(dict(selected_N=result["selected_N"],arms={k:{f:a[f] for f in ["best_N","best_validation_mse","fixed_best_N","fixed_best_mse"]} for k,a in result["arms"].items()},test=result["test"],selected_window={k:v for k,v in result["selected_window"].items() if k!="row_values"},toy=result["toy"]),ensure_ascii=False),flush=True)
