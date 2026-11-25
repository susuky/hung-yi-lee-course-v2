"""Manual full-batch gradient descent for ML2016 HW1. No estimator.fit."""
from pathlib import Path
import argparse,csv,json,math,shutil
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data";OUTPUT=ROOT/"output"
SENSORS=["AMB_TEMP","CH4","CO","NMHC","NO","NO2","NOx","O3","PM10","PM2.5","RAINFALL","RH","SO2","THC","WD_HR","WIND_DIREC","WIND_SPEED","WS_HR"]

def json_save(path,obj):
    def conv(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=conv,allow_nan=False)+"\n",encoding="utf-8")

def read_training(path):
    rows=list(csv.reader(Path(path).open(encoding="cp950",newline="")))
    sensor_rows=rows[1:]
    assert all(r[2]==SENSORS[i%18] for i,r in enumerate(sensor_rows))
    a=np.array([[0. if v=="NR" else float(v) for v in r[3:]] for r in sensor_rows],dtype=np.float64)
    months=a.reshape(12,20,18,24).transpose(0,2,1,3).reshape(12,18,480)
    x=[];y=[];month=[];start=[];target_hour=[]
    for m in range(12):
        for t in range(471):
            x.append(months[m,:,t:t+9]);y.append(months[m,9,t+9]);month.append(m+1);start.append(t);target_hour.append(t+9)
    return {"months":months,"windows":np.array(x),"y":np.array(y),"month":np.array(month),"start":np.array(start),"target_hour":np.array(target_hour)}

def read_test(path):
    rows=list(csv.reader(Path(path).open(encoding="utf-8-sig",newline="")))
    ids=[];windows=[]
    for i in range(0,len(rows),18):
        group=rows[i:i+18];id_=group[0][0]
        assert len(group)==18 and all(r[0]==id_ and r[1]==SENSORS[j] for j,r in enumerate(group))
        ids.append(id_);windows.append([[0. if v=="NR" else float(v) for v in r[2:]] for r in group])
    return np.array(windows,dtype=np.float64),ids

def features(windows,kind):
    x=np.asarray(windows,dtype=np.float64)
    if kind=="pm9":return x[:,9,:].copy()
    if kind=="all9":return x.reshape(len(x),-1).copy()
    if kind=="pm9_square":
        p=x[:,9,:]
        return np.concatenate([p,p*p],axis=1)
    if kind=="wind9":
        parts=[]
        for j in range(18):
            if j in (14,15):
                angle=np.deg2rad(x[:,j,:]);parts.extend([np.sin(angle),np.cos(angle)])
            else:parts.append(x[:,j,:])
        return np.concatenate(parts,axis=1)
    raise ValueError(kind)

def feature_names(kind):
    base=[s+"_lag"+str(9-t) for s in SENSORS for t in range(9)]
    if kind=="all9":return base
    if kind=="pm9":return base[81:90]
    if kind=="pm9_square":return base[81:90]+[v+"^2" for v in base[81:90]]
    names=[]
    for j,s in enumerate(SENSORS):
        for pre in (["sin","cos"] if j in (14,15) else [""]):
            names.extend([(pre+"("+s+")" if pre else s)+"_lag"+str(9-t) for t in range(9)])
    return names

def design(x,mu=None,scale=None):
    if mu is None:mu=x.mean(0);scale=x.std(0)
    scale=np.where(scale==0,1.,scale)
    return np.column_stack([np.ones(len(x)),(x-mu)/scale]),mu,scale

def moments(d,y):
    n=len(y)
    return d.T@d/n,d.T@y/n,float(y@y/n)

def mse_moments(theta,stats):
    a,c,v=stats
    return float(theta@(a@theta)-2*theta@c+v)

def evaluate(y,pred):
    r=pred-y
    return {"n":len(y),"mse":float(np.mean(r*r)),"rmse":float(np.sqrt(np.mean(r*r))),"mae":float(np.mean(np.abs(r))),"mean_error":float(r.mean())}

def fit(d,y,dv,yv,lam,steps=3000,fraction=1.):
    train=moments(d,y);valid=moments(dv,yv)
    a,c,_=train;p=np.r_[0.,np.ones(d.shape[1]-1)]
    h=2*(a+lam*np.diag(p));eigen=np.linalg.eigvalsh(h);L=float(eigen[-1]);eta=fraction/L
    theta=np.zeros(d.shape[1]);best=theta.copy();best_step=0;best_val=mse_moments(theta,valid)
    history=[];first=None;check_steps=[];check_theta=[]
    for step in range(steps+1):
        train_mse=mse_moments(theta,train);val_mse=mse_moments(theta,valid)
        objective=train_mse+lam*float(theta[1:]@theta[1:])
        history.append([step,train_mse,val_mse,objective,float(np.linalg.norm(theta[1:]))])
        if val_mse<best_val:best_val=val_mse;best=theta.copy();best_step=step
        if step%100==0 or step==steps:check_steps.append(step);check_theta.append(theta.copy())
        if step==steps:break
        gradient=2*(a@theta-c)+2*lam*p*theta
        if step==0:
            direct_gradient=2*d.T@(d@theta-y)/len(y)+2*lam*p*theta
            first={"theta_before":theta.copy(),"predictions_before":d@theta,"residuals":d@theta-y,"gradient":gradient.copy(),"direct_gradient":direct_gradient,"theta_after":theta-eta*gradient}
        theta-=eta*gradient
    return {"initial":np.zeros(d.shape[1]),"best":best,"last":theta,"best_step":best_step,"best_validation_mse":best_val,"history":np.array(history),"checkpoint_steps":np.array(check_steps),"checkpoint_theta":np.array(check_theta),"first_update":first,"hessian_eigenvalues":eigen,"L":L,"eta":eta,"lambda":lam,"fraction":fraction,"steps":steps}

def save_fit(folder,res,mu,scale,kind):
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"weights.npz",initial=res["initial"],best=res["best"],last=res["last"],mu=mu,scale=scale,best_step=res["best_step"],kind=np.array(kind))
    np.savez_compressed(folder/"history.npz",history=res["history"],checkpoint_steps=res["checkpoint_steps"],checkpoint_theta=res["checkpoint_theta"],hessian_eigenvalues=res["hessian_eigenvalues"])
    np.savez_compressed(folder/"first-update.npz",**res["first_update"])
    config={k:res[k] for k in ["best_step","best_validation_mse","L","eta","lambda","fraction","steps"]}
    config.update({"kind":kind,"parameters":len(res["best"]),"objective":"mean((prediction-y)^2) + lambda*sum(w^2); bias excluded","dtype":"float64","optimizer":"manual full-batch gradient descent","standardization":"fit training subset; population standard deviation ddof=0","feature_names":feature_names(kind),"history_columns":["step","train_mse","validation_mse","objective","weight_norm"]})
    json_save(folder/"config.json",config)
    return config

def train_all(steps=3000):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    data=read_training(DATA/"train.csv");official,official_ids=read_test(DATA/"test_X.csv")
    m=data["month"];splits={"train":np.flatnonzero(m<=8),"validation":np.flatnonzero((m>=9)&(m<=10)),"heldout":np.flatnonzero(m>=11)}
    np.savez_compressed(OUTPUT/"data.npz",**data,official_windows=official,official_ids=np.array(official_ids),**splits)
    json_save(OUTPUT/"data-report.json",{"train_csv":"data/train.csv","official_test_csv":"data/test_X.csv","station":"豐原","year":2014,"sensors":SENSORS,"monthly_hours":480,"window":9,"target":"next-hour PM2.5","window_count":len(data["y"]),"splits":{k:{"count":len(ix),"months":np.unique(m[ix]).tolist()} for k,ix in splits.items()},"numeric_policy":"NR mapped to0; all numeric values retained, including negative values","target_negative_count":int((data["y"]<0).sum()),"original_negative_pm25_count":int((data["months"][:,9]<0).sum()),"ordering":"month, then start hour; each feature row is sensor-major, oldest hour first","official_test_answers_used":False})
    rows=[];rate_rows=[];cache={}
    for kind in ["pm9","all9","wind9","pm9_square"]:
        raw=features(data["windows"],kind);dtr,mu,scale=design(raw[splits["train"]]);dall,_,_=design(raw,mu,scale)
        cache[kind]=(raw,dall,dtr,mu,scale)
        for lam in [0.,.01,.1,1.]:
            name=kind+"-lambda"+format(lam,"g")
            r=fit(dtr,data["y"][splits["train"]],dall[splits["validation"]],data["y"][splits["validation"]],lam,steps,1.)
            cfg=save_fit(OUTPUT/"models"/name,r,mu,scale,kind)
            rows.append({"id":name,**cfg})
            print(name,"best",r["best_step"],"valRMSE",math.sqrt(r["best_validation_mse"]),flush=True)
    # Freeze model and step choices from validation before evaluating heldout.
    chosen=min(rows,key=lambda r:r["best_validation_mse"])
    linear=min([r for r in rows if r["kind"] in ["pm9","all9"]],key=lambda r:r["best_validation_mse"])
    selection={"criterion":"minimum validation MSE; earliest step within a run; first listed model on an exact tie","validation_months":[9,10],"heldout_months":[11,12],"linear_required_candidates":["pm9","all9"],"linear_regression":linear["id"],"kaggle_best":chosen["id"],"refit_rule":"reuse selected feature/lambda and best_step, fit standardization on all5652 original training windows, recompute L and use1/L, initialize zero and run the fixed selected number of updates","official_test_answers_used":False}
    json_save(OUTPUT/"selection.json",selection)
    for row in rows:
        folder=OUTPUT/"models"/row["id"];w=np.load(folder/"weights.npz")
        dall=cache[row["kind"]][1];preds={};metrics={}
        for checkpoint in ["best","last"]:
            for split,ix in splits.items():
                p=dall[ix]@w[checkpoint];preds[checkpoint+"_"+split]=p;metrics[checkpoint+"_"+split]=evaluate(data["y"][ix],p)
        np.savez_compressed(folder/"predictions.npz",**preds)
        json_save(folder/"metrics.json",metrics);row["metrics"]=metrics
    # Rate study uses the same ALL9 training/validation rows and lambda=0.
    raw,dall,dtr,mu,scale=cache["all9"]
    rate_rows.append({"fraction":1.,"model":"models/all9-lambda0"})
    for fraction in [.01,.1,1.95,2.05]:
        name="fraction"+format(fraction,"g")
        r=fit(dtr,data["y"][splits["train"]],dall[splits["validation"]],data["y"][splits["validation"]],0.,steps,fraction)
        cfg=save_fit(OUTPUT/"rates"/name,r,mu,scale,"all9")
        rate_rows.append({"fraction":fraction,"model":"rates/"+name,**cfg})
        print("rate",fraction,"last train MSE",r["history"][-1,1],flush=True)
    raw_d=np.column_stack([np.ones(len(dtr)),raw[splits["train"]]])
    raw_L=float(np.linalg.eigvalsh(2*raw_d.T@raw_d/len(raw_d))[-1])
    norm_L=float(np.linalg.eigvalsh(2*dtr.T@dtr/len(dtr))[-1])
    json_save(OUTPUT/"rates.json",{"rows":rate_rows,"raw_L":raw_L,"standardized_L":norm_L,"raw_stability_upper":2/raw_L,"standardized_stability_upper":2/norm_L})
    baseline={}
    for name,p in [("last_observed_pm25",data["windows"][:,9,-1]),("training_mean",np.full(len(m),data["y"][splits["train"]].mean()))]:
        baseline[name]={split:evaluate(data["y"][ix],p[ix]) for split,ix in splits.items()}
    json_save(OUTPUT/"baselines.json",baseline)
    final={}
    for role,selected in [("linear_regression",linear),("kaggle_best",chosen)]:
        kind=selected["kind"];raw=features(data["windows"],kind);d,mu,scale=design(raw);dt,_,_=design(features(official,kind),mu,scale)
        r=fit(d,data["y"],d,data["y"],selected["lambda"],selected["best_step"],1.)
        folder=OUTPUT/("refit-"+role);cfg=save_fit(folder,r,mu,scale,kind)
        cfg["monitor"]="all original training windows; repeated in the validation history column only to reuse the same loop"
        cfg["selected_checkpoint"]="last; fixed number of steps chosen before refit"
        cfg["selected_from"]=selected["id"];json_save(folder/"config.json",cfg)
        pred=dt@r["last"];train_pred=d@r["last"]
        np.savez_compressed(folder/"predictions.npz",all_training=train_pred,official_test=pred)
        csv_path=OUTPUT/(role+".csv");write_csv(csv_path,official_ids,pred)
        final[role]={"source_model":selected["id"],"steps":selected["best_step"],"kind":kind,"lambda":selected["lambda"],"eta":r["eta"],"training":evaluate(data["y"],train_pred),"official_min":float(pred.min()),"official_max":float(pred.max()),"official_first10":pred[:10],"csv":csv_path.name}
        print("refit",role,final[role],flush=True)
    summary={"models":rows,"selection":selection,"baselines":baseline,"refit":final}
    json_save(OUTPUT/"summary.json",summary)
    return summary

def write_csv(path,ids,pred):
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["id","value"])
        for id_,p in zip(ids,pred):w.writerow([id_,format(float(p),".12g")])

def predict(model,input_path,output_path,checkpoint="last"):
    weights=np.load(model);kind=str(weights["kind"]);windows,ids=read_test(input_path)
    d,_,_=design(features(windows,kind),weights["mu"],weights["scale"])
    p=d@weights[checkpoint];write_csv(output_path,ids,p)
    return p

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train");t.add_argument("--steps",type=int,default=3000)
    q=sub.add_parser("predict");q.add_argument("--model",required=True);q.add_argument("--input",required=True);q.add_argument("--output",required=True);q.add_argument("--checkpoint",choices=["initial","best","last"],default="last")
    a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.command=="train":train_all(a.steps)
        else:
            pred=predict(a.model,a.input,a.output,a.checkpoint);print("wrote",len(pred),"rows",a.output)
if __name__=="__main__":main()
