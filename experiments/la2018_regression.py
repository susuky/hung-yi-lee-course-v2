"""2018 HW5: original feature-major readers, fixed test targets, and Q1--Q3."""
from pathlib import Path
import os, json, csv, importlib.util
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/code/la2018-hw5-original"
_spec = importlib.util.spec_from_file_location("la2018_completed", ROOT / "experiments/la2018_regression_solution/main.py")
official = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(official)

def read_pair(N):
    return (*official.read_TrainData(DATA / "train.csv", N),
            *official.read_TestData(DATA / "test.csv", N))

def score(X, y):
    w, _, rank, singular = np.linalg.lstsq(X, y, rcond=None)
    return w, int(rank), float(np.mean((X @ w - y) ** 2))

def target_times():
    return [f"2017/{month:02d}/{day:02d} {hour:02d}:00"
            for month, days in enumerate(official.DAYS, 1)
            for day in range(23, int(days) + 1) for hour in range(24)]

def data_description():
    rows=[]
    for name in ("train", "test"):
        frame=pd.read_csv(DATA / f"{name}.csv")
        values=frame.iloc[:,3:].to_numpy(dtype=float)
        rows.append({"split":name,"csv_rows":len(frame),"days":len(frame)//18,
                     "hours":len(frame)//18*24,"first_date":str(frame.iloc[0,0]),
                     "last_date":str(frame.iloc[-1,0]),"finite":bool(np.isfinite(values).all()),
                     "features":frame.iloc[:18,2].tolist()})
    return rows

def run_experiment(history_values=range(1,49), ablation_N=6, output=None):
    values=list(history_values)
    if not values or any(not isinstance(n,int) or not 1<=n<=48 for n in values):
        raise ValueError("history_values 請使用 1 到 48 的整數。")
    if not isinstance(ablation_N,int) or not 1<=ablation_N<=48:
        raise ValueError("ablation_N 請使用 1 到 48 的整數。")
    output=Path(output) if output else ROOT/"experiments/output/la-regression2018/default"
    output.mkdir(parents=True,exist_ok=True)
    rows=[]; target_reference=None; checks=[]
    times=target_times()
    for N in values:
        X,y,T,z=read_pair(N)
        w,rank,train_mse=score(X,y)
        pred=T@w
        row={"N":N,"train_samples":len(y),"test_samples":len(z),"columns":X.shape[1],
             "rank":rank,"train_mse":train_mse,"test_mse":official.MSE(pred,z)}
        assert X.shape==(12*(480-N),18*N+1)
        assert y.shape==(12*(480-N),1)
        assert T.shape==(2424,18*N+1) and z.shape==(2424,1)
        assert pred.shape==z.shape and np.isfinite(pred).all()
        if target_reference is None: target_reference=z.copy()
        assert np.array_equal(z,target_reference)
        rows.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    X,y,T,z=read_pair(ablation_N)
    cases=[]
    for keep in (True,False):
        A=X if keep else X[:,:-1]
        V=T if keep else T[:,:-1]
        w,rank,train_mse=score(A,y);pred=V@w
        residual=y-A@w
        scaled_normal=float(np.linalg.norm(A.T@residual) /
                            (np.linalg.norm(A)*(np.linalg.norm(A)*np.linalg.norm(w)+np.linalg.norm(y))))
        case={"add_bias":keep,"N":ablation_N,"columns":A.shape[1],"rank":rank,
              "train_mse":train_mse,"test_mse":official.MSE(pred,z),
              "mean_train_residual":float(residual.mean()),"scaled_normal_residual":scaled_normal}
        if keep:
            case["bias_weight"]=float(w[-1,0]); base_pred=pred.copy();base_w=w.copy()
        cases.append(case)
    assert cases[0]["train_mse"]<=cases[1]["train_mse"]+1e-8
    assert max(c["scaled_normal_residual"] for c in cases)<1e-12
    # Trace the first test row back to the original CSV's Jan 21--31 block.
    raw=pd.read_csv(DATA/"test.csv").iloc[:,3:].to_numpy(dtype=float)
    january=np.concatenate(np.vsplit(raw[:11*18],11),axis=1)
    expected=np.append(january[:,48-ablation_N:48].flatten(),1.)
    assert np.array_equal(T[0],expected) and z[0,0]==january[9,48]
    # Reorder the same columns to time-major and reorder the learned weights with them.
    order=np.arange(18*ablation_N).reshape(18,ablation_N).T.ravel()
    order=np.append(order,18*ablation_N)
    reordered_prediction=T[:,order]@base_w[order]
    permutation_error=float(np.max(np.abs(reordered_prediction-base_pred)))
    assert permutation_error<1e-10
    toy=np.array([[20,21],[5,6.]])
    toy_feature=np.append(toy.ravel(),1.)
    toy_time=np.append(toy.T.ravel(),1.)
    wf=np.array([1.,2.,3.,4.,10.])
    wt=wf[[0,2,1,3,4]]
    assert toy_feature@wf==toy_time@wt==111.
    checks=[
        {"name":"all_history_shapes_and_constant_targets","count":len(rows),"passed":True},
        {"name":"fixed_test_times","values":[len(times),times[0],times[-1]],"passed":len(times)==2424},
        {"name":"first_test_window_matches_original_csv","passed":True},
        {"name":"bias_nested_training_loss","passed":True},
        {"name":"normal_equations_scaled_residual","values":[c["scaled_normal_residual"] for c in cases],"passed":True},
        {"name":"feature_order_permutation","value":permutation_error,"passed":True},
        {"name":"two_feature_two_hour_toy","feature_major":toy_feature.tolist(),"time_major":toy_time.tolist(),"weights_feature":wf.tolist(),"weights_time":wt.tolist(),"prediction":111.,"wrong_unpermuted":float(toy_time@wf),"passed":True},
    ]
    first={"N":ablation_N,"history_start":f"2017/01/{21+(48-ablation_N)//24:02d} {(48-ablation_N)%24:02d}:00",
           "history_end":"2017/01/22 23:00","target_time":times[0],"history_pm25":january[9,48-ablation_N:48].tolist(),
           "target":float(z[0,0]),"prediction":float(base_pred[0,0]),"row_values":T[0].tolist(),
           "X_shape":list(X.shape),"Y_shape":list(y.shape),"W_shape":list(base_w.shape),
           "test_X_shape":list(T.shape),"test_Y_shape":list(z.shape)}
    result={"history_values":values,"ablation_N":ablation_N,"versions":{"numpy":np.__version__,"pandas":pd.__version__},
            "data":data_description(),"rows":rows,"minimum_test_row":min(rows,key=lambda r:r["test_mse"]),
            "ablation":cases,"first_test_window":first,"checks":checks,"test_samples_by_month":((official.DAYS-22)*24).tolist(),
            "target_first":times[0],"target_last":times[-1]}
    with (output/"sweep.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (output/"predictions.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(["time","actual","prediction","squared_error"])
        for tm,a,p in zip(times,z.ravel(),base_pred.ravel()):writer.writerow([tm,float(a),float(p),float((p-a)**2)])
    (output/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

def render_figures(result,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":150})
    fig,ax=plt.subplots(figsize=(10,5.4),constrained_layout=True)
    ns=[r["N"] for r in result["rows"]]
    ax.plot(ns,[r["train_mse"] for r in result["rows"]],color="#176f9b",label="Training",lw=2)
    ax.plot(ns,[r["test_mse"] for r in result["rows"]],color="#bd4a27",label="Test: same 2,424 target hours",lw=2)
    low=result["minimum_test_row"];ax.scatter([low["N"]],[low["test_mse"]],color="#bd4a27",s=40,zorder=3)
    ax.annotate(f'N={low["N"]}, MSE={low["test_mse"]:.4f}',(low["N"],low["test_mse"]),xytext=(10,15),textcoords="offset points",fontsize=10)
    ax.set(xlabel="History length N (hours)",ylabel="Mean squared error",title="2018 HW5: history-length comparison")
    ax.grid(alpha=.18);ax.legend();curve=output/"history-curve.png";fig.savefig(curve);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(10,5.8),sharex=True,constrained_layout=True)
    for ax,n in zip(axes,[6,24,48]):
        ax.broken_barh([(48-n,n)],(.22,.56),facecolors="#7cc4d1")
        ax.broken_barh([(48,24)],(.22,.56),facecolors="#d0804e")
        ax.axvline(48,color="#333333",lw=1.1)
        ax.text(48-n/2,.50,f"{n} h history",ha="center",va="center",fontsize=11)
        ax.text(60,.50,"same target hours",ha="center",va="center",fontsize=11)
        ax.set_yticks([]);ax.set_ylabel(f"N={n}",rotation=0,labelpad=26);ax.set_ylim(0,1)
        ax.spines[["left","bottom"]].set_visible(False)
    axes[-1].set_xticks([0,24,48,72],["Jan 21 00:00","Jan 22 00:00","Jan 23 00:00","Jan 24 00:00"])
    axes[0].set_title("The first test target stays at Jan 23 00:00 for every N")
    timeline=output/"fixed-test-start.png";fig.savefig(timeline);plt.close(fig)
    return [str(curve),str(timeline)]
