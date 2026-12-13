"""2020 HW2 companion examples. Original small data; NumPy training by hand."""
from pathlib import Path
import argparse,csv,json,time
import numpy as np

def sigmoid(z):
    z=np.asarray(z,dtype=float)
    return np.exp(-np.logaddexp(0,-z))

def ce_logits(z,y):
    return float(np.mean(np.logaddexp(0,z)-y*z))

def gradients(X,y,w,b,lam=0.0,reduction="mean"):
    error=sigmoid(X@w+b)-y
    divisor=len(y) if reduction=="mean" else 1
    return X.T@error/divisor+lam*w,float(error.sum()/divisor+lam*b)

def fit_scaler(X):
    mean=X.mean(axis=0);scale=X.std(axis=0)
    scale=np.where(scale==0,1.0,scale)
    return mean,scale

def fit_logistic(X,y,epochs=100,lr=0.4,lam=0.0,seed=2020,batch_size=32,dev=None):
    rng=np.random.default_rng(seed);w=np.zeros(X.shape[1]);b=0.0;step=1;history=[]
    for epoch in range(epochs):
        order=rng.permutation(len(y))
        for start in range(0,len(y),batch_size):
            ix=order[start:start+batch_size]
            dw,db=gradients(X[ix],y[ix],w,b,lam)
            rate=lr/np.sqrt(step);w-=rate*dw;b-=rate*db;step+=1
        z=X@w+b
        row={"epoch":epoch+1,"train_ce":ce_logits(z,y),"train_accuracy":float(np.mean(np.rint(sigmoid(z))==y))}
        if dev is not None:
            xd,yd=dev;zd=xd@w+b
            row.update(dev_ce=ce_logits(zd,yd),dev_accuracy=float(np.mean(np.rint(sigmoid(zd))==yd)))
        history.append(row)
    return w,b,history

def fit_generative(X,y,rcond=1e-12):
    x0=X[y==0];x1=X[y==1]
    mu0=x0.mean(axis=0);mu1=x1.mean(axis=0)
    c0=x0-mu0;c1=x1-mu1
    cov=(c0.T@c0+c1.T@c1)/len(y)
    inv=np.linalg.pinv(cov,rcond=rcond)
    # This is log P(y=0|x) / P(y=1|x), matching the course notebook.
    w0=inv@(mu0-mu1)
    b0=float(-0.5*mu0@inv@mu0+0.5*mu1@inv@mu1+np.log(len(x0)/len(x1)))
    return w0,b0,{"mean_0":mu0,"mean_1":mu1,"covariance":cov,"inverse":inv,
                  "counts":[len(x0),len(x1)],"singular_values":np.linalg.svd(cov,compute_uv=False)}

def prediction(X,w,b,method):
    rounded=np.rint(sigmoid(X@w+b)).astype(int)
    return 1-rounded if method=="generative" else rounded

def load_features(path):
    with open(path,encoding="utf-8-sig",newline="") as f:header=next(csv.reader(f))
    data=np.loadtxt(path,delimiter=",",skiprows=1,ndmin=2)
    return data[:,0].astype(int),data[:,1:],header[1:]

def load_labels(path):
    data=np.loadtxt(path,delimiter=",",skiprows=1,ndmin=2)
    return data[:,0].astype(int),data[:,1].astype(int)

def write_predictions(path,ids,labels):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n");writer.writerow(["id","label"])
        writer.writerows((int(i),int(y)) for i,y in zip(ids,labels))

def small_data(seed=2020):
    rng=np.random.default_rng(seed)
    z=rng.normal(size=(480,2))
    y=(rng.random(len(z))<sigmoid(1.8*z[:,0]-1.2*z[:,1]+0.5)).astype(int)
    raw=z*np.array([1.0,1000.0])
    return raw[:360],y[:360],raw[360:],y[360:]

def hand_examples():
    X=np.array([[-1.,0.],[0.,-1.],[1.,0.],[0.,1.]])
    y=np.array([0.,0.,1.,1.]);w=np.zeros(2);b=0.
    gs,bs=gradients(X,y,w,b,reduction="sum");gm,bm=gradients(X,y,w,b)
    ws=w-.2*gs;wm=w-.2*gm
    class0=np.array([[-2.,-2.],[-2.,2.],[0.,-2.],[0.,2.]])
    class1=np.array([[0.,-2.],[0.,2.],[2.,-2.],[2.,2.]])
    gx=np.vstack([class0,class1]);gy=np.array([0]*4+[1]*4)
    w0,b0,detail=fit_generative(gx,gy)
    probes=np.array([[-1.,0.],[0.,0.],[1.,0.]])
    p0=sigmoid(probes@w0+b0)
    cov=np.array([[.25,-.25],[-.25,.25]])
    inv=np.linalg.pinv(cov,rcond=1e-12)
    return {"batch":{"X":X.tolist(),"y":y.tolist(),"initial_probabilities":[.5]*4,
      "sum_gradient":gs.tolist(),"mean_gradient":gm.tolist(),"bias_gradient":bs,
      "sum_step_weights":ws.tolist(),"mean_step_weights":wm.tolist(),
      "sum_step_probabilities":sigmoid(X@ws).tolist(),"mean_step_probabilities":sigmoid(X@wm).tolist(),
      "initial_ce":ce_logits(np.zeros(4),y),"sum_step_ce":ce_logits(X@ws,y),"mean_step_ce":ce_logits(X@wm,y)},
      "generative":{"X":gx.tolist(),"y":gy.tolist(),"w0":w0.tolist(),"b0":b0,
      **{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in detail.items()},
      "probes":probes.tolist(),"p0":p0.tolist(),"p1":(1-p0).tolist(),
      "generative_labels":prediction(probes,w0,b0,"generative").tolist(),
      "logistic_round_p1_labels":np.rint(1-p0).astype(int).tolist()},
      "singular":{"covariance":cov.tolist(),"singular_values":np.linalg.svd(cov,compute_uv=False).tolist(),"pseudoinverse":inv.tolist()},
      "regularization_at_w_1_minus2_b_half":{"lambda":.1,"weight_gradient_addition":[.1,-.2],"bias_gradient_addition":.05,"penalty":.2625},
      "original_loop":{"train_rows":48830,"batch_size":8,"updates_per_epoch":48830//8,"rows_left_out_per_epoch":48830%8,"epochs":10,"total_updates":48830//8*10},
      "reproduction":{"kaggle_score":.87,"minimum_example":.87*.99}}

def dump_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def demo(out_dir,verbose=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    raw,y,dev,yd=small_data();mean,scale=fit_scaler(raw);X=(raw-mean)/scale;D=(dev-mean)/scale
    models={};curves={}
    for name,xx,dd in [("Raw",raw,dev),("Standardized",X,D)]:
        w,b,h=fit_logistic(xx,y,dev=(dd,yd));models[name]=(w,b);curves[name]=h
    regularization=[]
    for lam in [0,.01,.1,1.0]:
        w,b,h=fit_logistic(X,y,lam=lam,dev=(D,yd))
        regularization.append({"lambda":lam,"weights":w.tolist(),"bias":b,"weight_norm":float(np.linalg.norm(w)),**h[-1]})
    gw,gb,gdetail=fit_generative(X,y)
    baseline={"method":"generative","train_accuracy":float(np.mean(prediction(X,gw,gb,"generative")==y)),
       "dev_accuracy":float(np.mean(prediction(D,gw,gb,"generative")==yd)),
       "dev_ce":ce_logits(-(D@gw+gb),yd),"w0":gw.tolist(),"b0":gb}
    fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for name,color in [("Raw","#cc5b39"),("Standardized","#167a89")]:
        h=curves[name];epochs=[a["epoch"] for a in h]
        ax[0].plot(epochs,[a["dev_ce"] for a in h],label=name,color=color)
        ax[1].plot(epochs,[a["dev_accuracy"] for a in h],label=name,color=color)
    ax[0].set(xlabel="Epoch",ylabel="Validation mean cross-entropy",yscale="symlog")
    ax[1].set(xlabel="Epoch",ylabel="Validation accuracy",ylim=(0,1));ax[0].legend();ax[1].legend()
    fig.savefig(out/"normalization.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    labels=[str(r["lambda"]) for r in regularization];pos=np.arange(4)
    ax[0].bar(pos,[r["weight_norm"] for r in regularization],color="#167a89")
    ax[0].set(xticks=pos,xticklabels=labels,xlabel="Lambda",ylabel="Weight norm")
    ax[1].plot(pos,[r["dev_accuracy"] for r in regularization],"o-",label="Accuracy")
    ax[1].set(xticks=pos,xticklabels=labels,xlabel="Lambda",ylabel="Validation accuracy",ylim=(.5,1))
    ax[1].legend();fig.savefig(out/"regularization.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5),constrained_layout=True)
    for label,color,marker in [(0,"#167a89","o"),(1,"#cc5b39","x")]:
        ax.scatter(D[yd==label,0],D[yd==label,1],c=color,marker=marker,alpha=.7,label=f"Validation y={label}")
    xx=np.linspace(D[:,0].min(),D[:,0].max(),200);lw,lb=models["Standardized"]
    ax.plot(xx,-(lw[0]*xx+lb)/lw[1],color="#26334b",label="Logistic boundary")
    ax.plot(xx,-(gw[0]*xx+gb)/gw[1],"--",color="#a546a6",label="Generative boundary")
    ax.set(xlabel="Standardized feature 1",ylabel="Standardized feature 2",ylim=(D[:,1].min()-.2,D[:,1].max()+.2))
    ax.legend(fontsize=9);fig.savefig(out/"boundaries.png",dpi=150);plt.close(fig)
    result={"data":{"kind":"Self-authored synthetic Bernoulli classification","seed":2020,"training_rows":360,"validation_rows":120,"features":2,"raw_feature_scales":[1,1000],"training_mean":mean.tolist(),"training_scale":scale.tolist()},
     "objective":"mean binary cross-entropy + lambda/2 * (||w||^2 + b^2)",
     "settings":{"epochs":100,"batch_size":32,"base_learning_rate":.4,"schedule":"0.4/sqrt(update_step)","last_partial_batch":"included"},
     "hand_examples":hand_examples(),"normalization":{k:v[-1] for k,v in curves.items()},"regularization":regularization,"generative":baseline}
    lp=sigmoid(D@lw+lb);gp=1-sigmoid(D@gw+gb)
    result["model_comparison"]={"same_labels":int(np.sum(np.rint(lp)==(1-np.rint(1-gp)))),"validation_rows":len(yd),"mean_absolute_probability_difference":float(np.mean(np.abs(lp-gp)))}
    rw,rb,_=fit_generative(raw,y)
    rp=1-sigmoid(dev@rw+rb)
    result["generative_scaling_comparison"]={"raw_dev_ce":ce_logits(-(dev@rw+rb),yd),"raw_dev_accuracy":float(np.mean(prediction(dev,rw,rb,"generative")==yd)),"same_labels":int(np.sum(prediction(dev,rw,rb,"generative")==prediction(D,gw,gb,"generative"))),"mean_absolute_probability_difference":float(np.mean(np.abs(rp-gp)))}
    dump_json(out/"results.json",result)
    dump_json(out/"curves.json",curves)
    if verbose:print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

def fit_predict(args):
    ids,X,names=load_features(args.features);yids,y=load_labels(args.labels)
    tids,T,_=load_features(args.test)
    if not np.array_equal(ids,yids):raise ValueError("Training feature and label ids must be in the same order")
    mean,scale=fit_scaler(X);X=(X-mean)/scale;T=(T-mean)/scale
    begin=time.perf_counter()
    if args.method=="generative":w,b,_=fit_generative(X,y)
    else:w,b,_=fit_logistic(X,y,epochs=args.epochs,lam=args.regularization)
    labels=prediction(T,w,b,args.method);write_predictions(args.output,tids,labels)
    print(json.dumps({"method":args.method,"train_rows":len(y),"features":len(names),"test_rows":len(tids),
       "seconds":time.perf_counter()-begin,"output":args.output,"positive_predictions":int(labels.sum())}))
    return labels

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("demo");p.add_argument("--output-dir",default="outputs")
    p=sub.add_parser("fit-predict");p.add_argument("--method",choices=["logistic","generative"],required=True)
    for name in ["features","labels","test","output"]:p.add_argument("--"+name,required=True)
    p.add_argument("--epochs",type=int,default=100);p.add_argument("--regularization",type=float,default=0.)
    args=parser.parse_args()
    if args.command=="demo":demo(args.output_dir)
    else:fit_predict(args)
if __name__=="__main__":main()
