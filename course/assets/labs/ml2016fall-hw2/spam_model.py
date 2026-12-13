"""NumPy implementations for ML2016 Fall HW2."""
from pathlib import Path
import argparse, csv, json, time
import numpy as np

def sigmoid(z):
    z=np.asarray(z,dtype=float)
    out=np.empty_like(z); pos=z>=0
    out[pos]=1/(1+np.exp(-z[pos]))
    ez=np.exp(z[~pos]);out[~pos]=ez/(1+ez)
    return out

def read_train(path):
    a=np.loadtxt(path,delimiter=",")
    return a[:,0].astype(int),a[:,1:-1],a[:,-1].astype(int)

def read_test(path):
    a=np.loadtxt(path,delimiter=",")
    return a[:,0].astype(int),a[:,1:]

def grouped_split(X,y,validation_fraction=.2,seed=2016):
    unique,inverse,counts=np.unique(X,axis=0,return_inverse=True,return_counts=True)
    positives=np.bincount(inverse,weights=y,minlength=len(unique))
    major=(positives>=counts/2).astype(int)
    rng=np.random.default_rng(seed);val_groups=[]
    for c in (0,1):
        ids=np.flatnonzero(major==c)
        ids=rng.permutation(ids)
        n=int(round(len(ids)*validation_fraction))
        val_groups.extend(ids[:n].tolist())
    is_val=np.isin(inverse,val_groups)
    return np.flatnonzero(~is_val),np.flatnonzero(is_val),inverse

def preprocess_fit(X,kind="log1p"):
    B=np.log1p(X) if kind=="log1p" else np.asarray(X,float)
    mean=B.mean(axis=0);std=B.std(axis=0,ddof=0)
    scale=np.where(std>0,std,1.0)
    return {"transform":kind,"mean":mean,"scale":scale,"training_std":std}

def preprocess_apply(X,prep):
    B=np.log1p(X) if prep["transform"]=="log1p" else np.asarray(X,float)
    return (B-prep["mean"])/prep["scale"]

def logistic_values(X,y,w,b,lam=0.0):
    z=X@w+b;p=sigmoid(z);residual=p-y
    bce=np.logaddexp(0,z)-y*z
    penalty=lam*np.dot(w,w)/2
    gw=X.T@residual/len(y)+lam*w;gb=residual.mean()
    return {"logits":z,"probabilities":p,"residuals":residual,"per_sample_bce":bce,
            "mean_bce":float(bce.mean()),"penalty":float(penalty),
            "objective":float(bce.mean()+penalty),"weight_gradient":gw,"bias_gradient":float(gb)}

def fit_logistic(Z,y,steps=1500,learning_rate=.1,lam=.001,save_trace=True):
    w=np.zeros(Z.shape[1]);b=0.0
    states=np.empty((steps+1,len(w)+1)) if save_trace else None
    gradients=np.empty((steps,len(w)+1)) if save_trace else None
    history=[];first=None
    for step in range(steps+1):
        v=logistic_values(Z,y,w,b,lam)
        history.append([step,v["mean_bce"],v["penalty"],v["objective"],
                        float(np.mean((v["logits"]>=0)==y))])
        if save_trace:states[step]=np.r_[w,b]
        if step==steps:break
        if step==0:first={k:(x.copy() if isinstance(x,np.ndarray) else x) for k,x in v.items()}
        if save_trace:gradients[step]=np.r_[v["weight_gradient"],v["bias_gradient"]]
        w=w-learning_rate*v["weight_gradient"];b=b-learning_rate*v["bias_gradient"]
    return {"w":w,"b":b},{"history":np.asarray(history),"states":states,"gradients":gradients,"first":first}

def fit_gnb(Z,y,variance_floor=.01):
    counts=np.bincount(y,minlength=2)
    means=np.vstack([Z[y==c].mean(axis=0) for c in (0,1)])
    mle_variances=np.vstack([Z[y==c].var(axis=0,ddof=0) for c in (0,1)])
    variances=np.maximum(mle_variances,variance_floor)
    return {"class_counts":counts,"prior":counts/counts.sum(),"class_mean":means,
            "mle_variance":mle_variances,"variance":variances}

def gnb_values(Z,params):
    contributions=-.5*(np.log(2*np.pi*params["variance"])[None,:,:]+
                       (Z[:,None,:]-params["class_mean"][None,:,:])**2/params["variance"][None,:,:])
    scores=np.log(params["prior"])[None,:]+contributions.sum(axis=2)
    logits=scores[:,1]-scores[:,0]
    return {"feature_log_likelihood":contributions,"class_log_scores":scores,
            "logits":logits,"probabilities":sigmoid(logits)}

def train_model(X,y,method="logistic",transform="log1p",steps=1500,learning_rate=.1,lam=.001,variance_floor=.01,save_trace=True):
    prep=preprocess_fit(X,transform);Z=preprocess_apply(X,prep)
    if method=="logistic":
        params,trace=fit_logistic(Z,y,steps,learning_rate,lam,save_trace)
    elif method=="gnb":
        params=fit_gnb(Z,y,variance_floor);trace={}
    else:raise ValueError(method)
    model={"method":method,**prep,**params}
    return model,trace

def predict_values(model,X):
    Z=preprocess_apply(X,model)
    if model["method"]=="logistic":
        z=Z@model["w"]+model["b"]
        return {"logits":z,"probabilities":sigmoid(z)}
    return gnb_values(Z,model)

def metrics(y,logits,threshold=.5):
    p=sigmoid(logits);pred=(p>=threshold).astype(int)
    tp=int(np.sum((pred==1)&(y==1)));tn=int(np.sum((pred==0)&(y==0)))
    fp=int(np.sum((pred==1)&(y==0)));fn=int(np.sum((pred==0)&(y==1)))
    return {"n":len(y),"accuracy":float((tp+tn)/len(y)),
            "mean_bce":float(np.mean(np.logaddexp(0,logits)-y*logits)),
            "tp":tp,"tn":tn,"fp":fp,"fn":fn,
            "precision":float(tp/(tp+fp)) if tp+fp else 0.,
            "recall":float(tp/(tp+fn)) if tp+fn else 0.,
            "f1":float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.,
            "threshold":threshold}

def save_model(path,model):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("wb") as f:np.savez_compressed(f,**model)

def load_model(path):
    with np.load(path,allow_pickle=False) as a:
        model={k:a[k].copy() for k in a.files}
    for k in ("method","transform"):model[k]=str(model[k].item())
    if "b" in model:model["b"]=float(model["b"])
    return model

def write_predictions(path,ids,probabilities,threshold=.5):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["id","label"])
        w.writerows((int(i),int(p>=threshold)) for i,p in zip(ids,probabilities))

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train");t.add_argument("training_data");t.add_argument("model")
    t.add_argument("--method",choices=["logistic","gnb"],default="logistic")
    t.add_argument("--transform",choices=["standard","log1p"],default="log1p")
    t.add_argument("--steps",type=int,default=1500);t.add_argument("--learning-rate",type=float,default=.1)
    t.add_argument("--lam",type=float,default=.001);t.add_argument("--variance-floor",type=float,default=.01)
    q=sub.add_parser("test");q.add_argument("model");q.add_argument("testing_data");q.add_argument("prediction")
    q.add_argument("--threshold",type=float,default=.5)
    a=p.parse_args();start=time.perf_counter()
    if a.command=="train":
        ids,X,y=read_train(a.training_data)
        model,trace=train_model(X,y,a.method,a.transform,a.steps,a.learning_rate,a.lam,a.variance_floor,False)
        save_model(a.model,model)
        print(json.dumps({"method":a.method,"training_rows":len(y),"seconds":time.perf_counter()-start}))
    else:
        model=load_model(a.model);ids,X=read_test(a.testing_data)
        values=predict_values(model,X);write_predictions(a.prediction,ids,values["probabilities"],a.threshold)
        print(json.dumps({"method":model["method"],"prediction_rows":len(ids),"seconds":time.perf_counter()-start}))

if __name__=="__main__":main()
