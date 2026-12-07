"""2023 LA HW5: monthly windows, 30 history lengths, and held-out predictions."""
from pathlib import Path
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="2"
import csv,json
from datetime import datetime,timedelta
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"sources/code/la2023-hw5-public/data"
OUT=ROOT/"assets/labs/la2023-hw5"
ATTRS=["AMB_TEMP","CH4","CO","NMHC","NO","NO2","NOx","O3","PM10","PM2.5","RAINFALL","RH","SO2","THC","WD_HR","WIND_DIREC","WIND_SPEED","WS_HR"]

def load_months(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.reader(f))[1:]
    days=np.array([[float(v) for v in r[3:]] for r in rows]).reshape(-1,18,24)
    dates=[datetime.strptime(rows[i][0],"%Y/%m/%d") for i in range(0,len(rows),18)]
    blocks=[]
    for month in range(1,13):
        idx=[i for i,d in enumerate(dates) if d.month==month]
        values=days[idx].transpose(0,2,1).reshape(-1,18)
        times=[(dates[i]+timedelta(hours=h)).isoformat(timespec="minutes") for i in idx for h in range(24)]
        blocks.append({"month":month,"values":values,"times":times})
    return blocks

def windows(blocks,N,features=None,bias=True):
    features=list(range(18)) if features is None else list(features)
    xs=[];ys=[];meta=[]
    for b in blocks:
        a=b["values"]
        for t in range(N,len(a)):
            row=a[t-N:t,features].reshape(-1)
            xs.append(np.r_[row,1.] if bias else row)
            ys.append(a[t,9])
            meta.append({"month":b["month"],"target_index":t,"time":b["times"][t],
                         "start_time":b["times"][t-N],"previous_pm25":float(a[t-1,9])})
    return np.asarray(xs),np.asarray(ys),meta

def mse(pred,true):
    return float(np.mean((np.asarray(pred)-np.asarray(true))**2))

def csv_out(path,rows):
    with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run_experiment(data_dir=DATA,out_dir=OUT,history_values=range(1,31)):
    data_dir=Path(data_dir);out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    train=load_months(data_dir/"train.csv");validation=load_months(data_dir/"validation.csv")
    sweep=[];models={}
    for N in history_values:
        X,y,_=windows(train,N);V,z,vm=windows(validation,N)
        w,res,rank,s=np.linalg.lstsq(X,y,rcond=None);vp=V@w
        common=np.array([m["target_index"]>=30 for m in vm])
        row={"N":int(N),"train_n":len(y),"validation_n":len(z),"parameters":len(w),"rank":int(rank),
             "train_MSE":mse(X@w,y),"validation_MSE":mse(vp,z),
             "fixed216_MSE":mse(vp[common],z[common])}
        sweep.append(row);models[N]=w;print(json.dumps(row),flush=True)
    selected=min(sweep,key=lambda r:r["validation_MSE"])["N"];w=models[selected]
    test=load_months(data_dir/"test.csv");T,t,tm=windows(test,selected);p=T@w
    baseline=np.array([m["previous_pm25"] for m in tm])
    predictions=[dict(m,true=float(y),pred=float(a),error=float(a-y),squared_error=float((a-y)**2))
                 for m,y,a in zip(tm,t,p)]
    monthly=[{"month":m,"n":sum(x["month"]==m for x in tm),
              "MSE":mse(p[[x["month"]==m for x in tm]],t[[x["month"]==m for x in tm]])}
             for m in range(1,13)]
    weights=[{"relative_hour":h-selected,"attribute":ATTRS[j],"weight":float(w[h*18+j])}
             for h in range(selected) for j in range(18)]
    weights.append({"relative_hour":"","attribute":"bias","weight":float(w[-1])})
    first={"metadata":tm[0],"x":T[0].tolist(),"true":float(t[0]),"pred":float(p[0]),
           "bias":float(w[-1]),"pm25_history":T[0,:-1].reshape(selected,18)[:,9].tolist(),
           "contribution_by_attribute":{ATTRS[j]:float((T[0,:-1].reshape(selected,18)[:,j]*w[:-1].reshape(selected,18)[:,j]).sum()) for j in range(18)}}
    results={"source_repository":"https://github.com/cyho2212/LA2023-HW5",
             "data_year":2017,"source_read":"main.py and lg.py in full; all three CSVs loaded",
             "selected_N":selected,"selected":next(r for r in sweep if r["N"]==selected),
             "fixed_target_selected_N":min(sweep,key=lambda r:r["fixed216_MSE"])["N"],
             "test_n":len(t),"test_MSE":mse(p,t),"test_RMSE":float(np.sqrt(mse(p,t))),
             "previous_hour_MSE":mse(baseline,t),"first_prediction":first,"monthly":monthly,
             "rows_per_file":{name:sum(len(b["values"])//24*18 for b in blocks)
                for name,blocks in [("train",train),("validation",validation),("test",test)]},
             "dates_per_split":{name:[{"month":b["month"],"days":len(b["values"])//24,
                "first":b["times"][0],"last":b["times"][-1]} for b in blocks]
                for name,blocks in [("train",train),("validation",validation),("test",test)]}}
    csv_out(out_dir/"sweep.csv",sweep);csv_out(out_dir/"predictions.csv",predictions)
    csv_out(out_dir/"monthly.csv",monthly);csv_out(out_dir/"weights.csv",weights)
    (out_dir/"ans.txt").write_text(str(selected)+"\n"+repr(results["test_MSE"])+"\n",encoding="utf-8")
    (out_dir/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    plt.rcParams.update({"font.size":16,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(figsize=(9,5.8),layout="constrained")
    for key,label,color in [("train_MSE","Train","#245b7a"),("validation_MSE","Validation","#c65f36")]:
        ax.plot([r["N"] for r in sweep],[r[key] for r in sweep],label=label,color=color,lw=2.5)
    ax.axvline(selected,color="#536b54",ls="--");ax.set(xlabel="History N (hours)",ylabel="MSE",title="2023 HW5: choose N on validation")
    ax.legend();ax.grid(alpha=.18);fig.savefig(out_dir/"history-sweep.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5.8),layout="constrained")
    ax.plot([r["N"] for r in sweep],[r["validation_MSE"] for r in sweep],label="Original validation",lw=2.5)
    ax.plot([r["N"] for r in sweep],[r["fixed216_MSE"] for r in sweep],label="Same 216 target hours",lw=2.5)
    ax.set(xlabel="History N (hours)",ylabel="MSE",title="Which hours enter the average?")
    ax.legend();ax.grid(alpha=.18);fig.savefig(out_dir/"fixed-targets.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.5),layout="constrained")
    n=min(120,len(t));ax.plot(t[:n],label="Measured",lw=2,color="#233d51")
    ax.plot(p[:n],label="Predicted",lw=1.6,color="#c65f36")
    ax.set(xlabel="Test sample index",ylabel="PM2.5",title=f"First {n} hourly test predictions, N={selected}")
    ax.legend();ax.grid(alpha=.18);fig.savefig(out_dir/"test-trace.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5.8),layout="constrained")
    ax.bar(range(1,13),[r["MSE"] for r in monthly],color="#35738a")
    ax.axhline(results["test_MSE"],color="#c65f36",ls="--",label="All samples")
    ax.set(xticks=range(1,13),xlabel="Month",ylabel="MSE",title="Monthly errors and sample-weighted mean")
    ax.legend();fig.savefig(out_dir/"monthly-mse.png",dpi=140);plt.close(fig)
    print("RESULT",json.dumps({k:results[k] for k in ["selected_N","test_n","test_MSE","test_RMSE","previous_hour_MSE"]}),flush=True)
    return results

if __name__=="__main__":
    run_experiment()
