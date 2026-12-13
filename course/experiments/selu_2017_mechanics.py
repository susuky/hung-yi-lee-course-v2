"""SELU 2017: layer statistics, fixed points, dropout and six MNIST ablations."""
from pathlib import Path
import argparse,json,math,platform
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHA=1.6732632423543772
SCALE=1.0507009873554805
SEED=20171120

def phi(x):
    return math.exp(-x*x/2)/math.sqrt(2*math.pi)
def Phi(x):
    return .5*math.erfc(-x/math.sqrt(2))
def selu_np(x):
    return SCALE*np.where(x>0,x,ALPHA*np.expm1(np.minimum(x,0)))
def moments(mean,var,omega=0.,tau=1.):
    """Normal approximation to one weighted sum, then exact SELU integrals."""
    m=mean*omega;v=var*tau;s=math.sqrt(v);a=m/s
    neg0=Phi(-a)
    neg1=math.exp(m+v/2)*Phi((-m-v)/s)
    neg2=math.exp(2*m+2*v)*Phi((-m-2*v)/s)
    outmean=SCALE*(s*phi(a)+m*Phi(a)+ALPHA*(neg1-neg0))
    second=SCALE**2*((m*m+v)*Phi(a)+m*s*phi(a)+ALPHA**2*(neg2-2*neg1+neg0))
    return np.array([outmean,second-outmean*outmean])
def constants_and_map():
    q=math.exp(.5)*Phi(-1)
    alpha=phi(0)/(.5-q)
    c=math.exp(2)*Phi(-2)-2*q+.5
    scale=1/math.sqrt(.5+alpha**2*c)
    h=1e-5
    jac=np.column_stack([(moments(h,1)-moments(-h,1))/(2*h),(moments(0,1+h)-moments(0,1-h))/(2*h)])
    z=np.linspace(-12,12,120001);density=np.exp(-z*z/2)/math.sqrt(2*math.pi)
    y=selu_np(z);mu=float(np.trapezoid(y*density,z));v=float(np.trapezoid(y*y*density,z)-mu*mu)
    trajectories=[]
    for omega,tau in [(0.,1.),(.08,1.1)]:
        for initial in [(.2,.1),(-.2,.5),(.1,1.5),(.2,2.),(-.2,8.)]:
            xy=np.array(initial);trace=[xy.tolist()]
            for _ in range(40):
                xy=moments(*xy,omega=omega,tau=tau);trace.append(xy.tolist())
            trajectories.append({"omega":omega,"tau":tau,"initial":list(initial),"trace":trace})
    return {"q":q,"negative_squared_integral":c,"derived_alpha":alpha,"derived_scale":scale,
            "fixed_point":moments(0,1).tolist(),"quadrature":{"mean":mu,"variance":v},
            "jacobian":jac.tolist(),"spectral_norm":float(np.linalg.norm(jac,2)),"trajectories":trajectories}

def finite_input_examples(samples=200000):
    rng=np.random.default_rng(SEED)
    out=[]
    for k in [2,32,512]:
        # A balanced +/- weight vector gives this same distribution for iid signs.
        z=(2*rng.binomial(k,.5,samples)-k)/math.sqrt(k)
        y=selu_np(z)
        out.append({"case":f"independent_{k}","fan_in":k,"omega":0.,"tau":1.,
                    "z_mean":float(z.mean()),"z_var":float(z.var()),
                    "activation_mean":float(y.mean()),"activation_var":float(y.var())})
    signs=rng.choice([-1.,1.],samples)
    for name,z,omega,tau in [
        ("one_dominant_weight",signs,1.,1.),
        ("correlated_same_sign_weights",math.sqrt(32)*signs,math.sqrt(32),1.),
        ("correlated_balanced_weights",np.zeros(samples),0.,1.)]:
        y=selu_np(z)
        out.append({"case":name,"omega":omega,"tau":tau,"z_mean":float(z.mean()),"z_var":float(z.var()),
                    "activation_mean":float(y.mean()),"activation_var":float(y.var())})
    return {"samples":samples,"cases":out}

def dropout_experiment(samples=200000):
    rng=np.random.default_rng(SEED+1);x=rng.normal(size=samples)
    stats=[]
    for p in [.1,.5]:
        q=1-p;keep=rng.random(samples)<q
        ordinary=x*keep/q
        saturation=-SCALE*ALPHA
        a=(q+q*(1-q)*saturation*saturation)**-.5
        b=-a*(1-q)*saturation
        alpha=a*np.where(keep,x,saturation)+b
        stats.append({"drop_probability":p,"keep_probability":q,"a":a,"b":b,
          "ordinary":{"mean":float(ordinary.mean()),"variance":float(ordinary.var()),"expected_variance":1/q},
          "alpha":{"mean":float(alpha.mean()),"variance":float(alpha.var()),"expected_mean":0.,"expected_variance":1.}})
    return {"input":{"mean":float(x.mean()),"variance":float(x.var())},"rows":stats}

def propagation_experiment(depth=50,width=256,samples=2048):
    gen=torch.Generator().manual_seed(SEED)
    x=torch.randn(samples,width,generator=gen)
    bases=[torch.randn(width,width,generator=gen) for _ in range(depth)]
    records=[]
    for activation,init in [("relu","normal005"),("selu","normal005"),("relu","lecun"),("selu","lecun"),("relu","he")]:
        y=x.clone();trace=[]
        for i,w0 in enumerate(bases):
            gain=.05 if init=="normal005" else math.sqrt((2. if init=="he" else 1.)/width)
            z=y@(w0*gain).T
            y=torch.relu(z) if activation=="relu" else torch.nn.functional.selu(z)
            trace.append({"layer":i+1,"pooled_mean":float(y.mean()),"pooled_variance":float(y.var(unbiased=False)),
              "mean_neuron_variance":float(y.var(dim=0,unbiased=False).mean()),
              "mean_squared":float(y.square().mean())})
        records.append({"activation":activation,"initialization":init,"trace":trace})
    return {"depth":depth,"width":width,"samples":samples,"cases":records}

def make_model(activation,initialization,depth,width,seed):
    torch.manual_seed(seed)
    layers=[]
    gen=torch.Generator().manual_seed(seed)
    fan=784
    for _ in range(depth):
        layer=nn.Linear(fan,width)
        gain=.05 if initialization=="normal005" else math.sqrt((2. if initialization=="he" else 1.)/fan)
        with torch.no_grad():
            layer.weight.copy_(torch.randn(width,fan,generator=gen)*gain)
            layer.bias.zero_()
        layers.extend([layer,nn.ReLU() if activation=="relu" else nn.SELU()])
        fan=width
    final=nn.Linear(width,10)
    with torch.no_grad():
        final.weight.copy_(torch.randn(10,width,generator=gen)/math.sqrt(width));final.bias.zero_()
    layers.append(final)
    return nn.Sequential(*layers)

@torch.no_grad()
def evaluate(model,x,y,batch_size=1000):
    loss_sum=0.;correct=0;predictions=[]
    for begin in range(0,len(x),batch_size):
        out=model(x[begin:begin+batch_size]);target=y[begin:begin+batch_size]
        loss_sum+=float(nn.functional.cross_entropy(out,target,reduction="sum"))
        pred=out.argmax(1);correct+=int((pred==target).sum());predictions.extend(pred.tolist())
    return {"loss":loss_sum/len(x),"correct":correct,"count":len(x),"accuracy":correct/len(x),
            "prediction_counts":np.bincount(predictions,minlength=10).tolist()}

@torch.no_grad()
def model_stats(model,x):
    trace=[];y=x
    for layer in model:
        y=layer(y)
        if isinstance(layer,(nn.ReLU,nn.SELU)):
            yd=y.double()
            trace.append({"layer":len(trace)+1,"pooled_mean":float(yd.mean()),
                         "pooled_variance":float(yd.var(unbiased=False)),
                         "mean_neuron_variance":float(yd.var(dim=0,unbiased=False).mean())})
    return trace

def mnist_experiment(data_path,epochs=3,depth=51,width=100,seed=SEED):
    with np.load(data_path) as d:
        train=d["x_train"][:10000].reshape(-1,784).astype(np.float32)/255
        test=d["x_test"].reshape(-1,784).astype(np.float32)/255
        y=torch.from_numpy(d["y_train"][:10000].astype(np.int64))
        yt=torch.from_numpy(d["y_test"].astype(np.int64))
    mean=train.mean(0);std=train.std(0);std[std==0]=1
    variants=[
      ("relu_raw_normal","relu",False,"normal005"),
      ("selu_raw_normal","selu",False,"normal005"),
      ("selu_standardized_normal","selu",True,"normal005"),
      ("selu_standardized_lecun","selu",True,"lecun"),
      ("relu_standardized_lecun","relu",True,"lecun"),
      ("relu_standardized_he","relu",True,"he")]
    ordergen=torch.Generator().manual_seed(seed+1)
    orders=[torch.randperm(len(train),generator=ordergen) for _ in range(epochs)]
    results=[]
    for name,activation,standardized,initialization in variants:
        x=torch.from_numpy((train-mean)/std if standardized else train)
        xt=torch.from_numpy((test-mean)/std if standardized else test)
        model=make_model(activation,initialization,depth,width,seed)
        initial_stats=model_stats(model,x[:1000])
        optimizer=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-7)
        history=[]
        first_gradient=None
        for epoch,order in enumerate(orders,1):
            trainloss=0.;correct=0
            for begin in range(0,len(order),1000):
                idx=order[begin:begin+1000];optimizer.zero_grad()
                logits=model(x[idx]);loss=nn.functional.cross_entropy(logits,y[idx]);loss.backward()
                if first_gradient is None:
                    first_gradient={"first_weight_norm":float(model[0].weight.grad.double().norm()),
                                    "last_weight_norm":float(model[-1].weight.grad.double().norm())}
                optimizer.step();trainloss+=float(loss.detach())*len(idx)
                correct+=int((logits.argmax(1)==y[idx]).sum())
            history.append({"epoch":epoch,"online_train_loss":trainloss/len(train),"online_train_accuracy":correct/len(train),
                            "train":evaluate(model,x,y),"test":evaluate(model,xt,yt)})
        row={"name":name,"activation":activation,"standardized":standardized,"initialization":initialization,
             "initial_layer_stats":initial_stats,"final_layer_stats":model_stats(model,x[:1000]),
             "first_gradient":first_gradient,"history":history}
        results.append(row)
        print(json.dumps({"experiment":name,"train_accuracy":history[-1]["train"]["accuracy"],
                         "test_accuracy":history[-1]["test"]["accuracy"]}),flush=True)
    return {"seed":seed,"train_count":10000,"test_count":len(test),"width":width,"hidden_layers":depth,
            "epochs":epochs,"batch_size":1000,"updates_per_model":epochs*10,
            "adam":{"lr":.001,"betas":[.9,.999],"eps":1e-7},
            "zero_variance_input_features":int((train.std(0)==0).sum()),
            "implementation":"PyTorch normal draws; matched random bases/order across variants; LeCun variance 1/fan_in; no truncation.",
            "runs":results}

def plots(results,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    paths=[]
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/name,dpi=155,bbox_inches="tight");plt.close(fig);paths.append(name)
    x=np.linspace(-5,4,801)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for label,y in [("ReLU",np.maximum(x,0)),("Leaky ReLU (0.01)",np.where(x>0,x,.01*x)),
                    ("ELU (alpha=1)",np.where(x>0,x,np.expm1(np.minimum(x,0)))),("SELU",selu_np(x))]:
        axes[0].plot(x,y,label=label,lw=2)
    for beta in [.1,1,10]:
        axes[1].plot(x,x/(1+np.exp(-beta*x)),label=f"Swish beta={beta}",lw=2)
    for ax in axes:ax.axhline(0,c="grey",lw=.6);ax.axvline(0,c="grey",lw=.6);ax.legend();ax.set_xlabel("preactivation z");ax.set_ylabel("output")
    save(fig,"activation-shapes.png")
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for tr in results["fixed_point"]["trajectories"]:
        if tr["omega"]!=0:continue
        arr=np.array(tr["trace"]);axes[0].plot(arr[:,0],label=f"initial variance {tr['initial'][1]}")
        axes[1].plot(arr[:,1],label=f"initial variance {tr['initial'][1]}")
    axes[0].axhline(0,c="black",ls="--",lw=1);axes[1].axhline(1,c="black",ls="--",lw=1)
    axes[0].set_ylabel("mean");axes[1].set_ylabel("variance");axes[1].set_yscale("log")
    for ax in axes:ax.set_xlabel("applications of the Gaussian moment map");ax.legend(fontsize=9)
    save(fig,"fixed-point-trajectories.png")
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for row in results["propagation"]["cases"]:
        tr=row["trace"];label=row["activation"]+" / "+row["initialization"]
        axes[0].plot([r["layer"] for r in tr],[r["pooled_variance"] for r in tr],label=label)
        axes[1].plot([r["layer"] for r in tr],[r["mean_squared"] for r in tr],label=label)
    axes[0].set_ylabel("pooled variance");axes[1].set_ylabel("second moment E[a^2]")
    for ax in axes:ax.set_yscale("log");ax.set_xlabel("layer");ax.legend(fontsize=8);ax.axhline(1,c="grey",ls="--")
    save(fig,"depth-propagation.png")
    fig,ax=plt.subplots(figsize=(9,4.6))
    labels=[];vals=[]
    for row in results["dropout"]["rows"]:
        for key in ["ordinary","alpha"]:
            labels.append(f"{key}\np={row['drop_probability']}");vals.append(row[key]["variance"])
    ax.bar(labels,vals,color=["#c06b40","#267d95","#c06b40","#267d95"]);ax.axhline(1,c="black",ls="--");ax.set_ylabel("output variance");ax.set_ylim(0,2.2)
    save(fig,"dropout-variance.png")
    if "mnist" in results:
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        names=["ReLU / raw / .05","SELU / raw / .05","SELU / std / .05","SELU / std / LeCun","ReLU / std / LeCun","ReLU / std / He"]
        for name,row in zip(names,results["mnist"]["runs"]):
            h=row["history"];axes[0].plot([r["epoch"] for r in h],[r["train"]["accuracy"]*100 for r in h],marker="o",label=name)
            axes[1].plot([r["epoch"] for r in h],[r["test"]["accuracy"]*100 for r in h],marker="o",label=name)
        for ax in axes:ax.set_xlabel("epoch (10 updates each)");ax.set_ylabel("accuracy (%)");ax.set_xticks([1,2,3]);ax.set_ylim(0,100)
        axes[0].set_title("Training set after each epoch");axes[1].set_title("Independent test set after each epoch");axes[1].legend(fontsize=8)
        save(fig,"mnist-six-ablations.png")
        fig,axes=plt.subplots(1,2,figsize=(13,4.6))
        for name,row in zip(names,results["mnist"]["runs"]):
            for ax,key in zip(axes,["initial_layer_stats","final_layer_stats"]):
                ax.plot([r["layer"] for r in row[key]],[r["pooled_variance"] for r in row[key]],label=name)
        for ax in axes:ax.set_xlabel("hidden layer");ax.set_ylabel("pooled activation variance");ax.set_yscale("log")
        axes[0].set_title("Before training");axes[1].set_title("After 30 Adam updates");axes[1].legend(fontsize=8)
        save(fig,"mnist-layer-statistics.png")
        fig,axes=plt.subplots(1,2,figsize=(13,4.6))
        for name,row in zip(names,results["mnist"]["runs"]):
            for ax,key in zip(axes,["initial_layer_stats","final_layer_stats"]):
                ax.plot([r["layer"] for r in row[key]],[max(r["mean_neuron_variance"],1e-50) for r in row[key]],label=name)
        for ax in axes:ax.set_xlabel("hidden layer");ax.set_ylabel("variance across samples, averaged over neurons");ax.set_yscale("log")
        axes[0].set_title("Before training");axes[1].set_title("After 30 Adam updates");axes[1].legend(fontsize=8)
        axes[1].text(.98,.02,"Exact zeros are drawn at 1e-50",transform=axes[1].transAxes,ha="right",fontsize=8)
        save(fig,"mnist-sample-variation.png")
    fig,ax=plt.subplots(figsize=(10,4.8))
    cases=results["finite_inputs"]["cases"]
    labels=["iid / K=2","iid / K=32","iid / K=512","one weight","correlated / +","correlated / +/-"]
    pos=np.arange(len(cases))
    ax.bar(pos-.18,[r["z_var"] for r in cases],width=.36,label="preactivation variance")
    ax.bar(pos+.18,[r["activation_var"] for r in cases],width=.36,label="SELU output variance")
    ax.set_xticks(pos,labels,rotation=15,ha="right");ax.axhline(1,c="black",ls="--");ax.set_ylabel("variance");ax.legend()
    save(fig,"input-assumptions.png")
    return paths

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/data/selu2017/mnist-10k.npz")
    ap.add_argument("--output",default="experiments/output/selu-2017");ap.add_argument("--plots",default="assets/experiments/selu-2017")
    ap.add_argument("--skip-mnist",action="store_true");ap.add_argument("--threads",type=int,default=2)
    args=ap.parse_args();torch.set_num_threads(args.threads)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    result={"environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"threads":args.threads},
            "fixed_point":constants_and_map(),"finite_inputs":finite_input_examples(),
            "dropout":dropout_experiment(),"propagation":propagation_experiment()}
    if not args.skip_mnist:result["mnist"]=mnist_experiment(args.data)
    result["plots"]=plots(result,args.plots)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out/"results.json"),"plots":result["plots"],"fixed_point":result["fixed_point"]["fixed_point"]}),flush=True)
if __name__=="__main__":main()
