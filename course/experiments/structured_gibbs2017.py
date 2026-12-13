"""Exact 3x3 structured prediction and deliberately short Gibbs inference.
Run: .qa/torch-env/Scripts/python.exe experiments/structured_gibbs2017.py
All data, pre/post-update weights, batches and Gibbs random draws are retained.
"""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import json, math, time, argparse
import numpy as np

OUT=Path("experiments/output/structured-gibbs-2017")
SEEDS=(11,29,47)
SIDES=3
D=SIDES*SIDES
STATES=((np.arange(2**D)[:,None] >> np.arange(D)) & 1).astype(np.int8)*2-1
EDGES=np.array([(r*SIDES+c,r*SIDES+c+1) for r in range(SIDES) for c in range(SIDES-1)]+[(r*SIDES+c,(r+1)*SIDES+c) for r in range(SIDES-1) for c in range(SIDES)],dtype=np.int64)
NEIGHBORS=[np.array([int(b if a==j else a) for a,b in EDGES if a==j or b==j],dtype=np.int64) for j in range(D)]
PAIR=(STATES[:,EDGES[:,0]]*STATES[:,EDGES[:,1]]).sum(1).astype(np.float64)
SUM=STATES.sum(1).astype(np.float64)
FEATURES=np.empty((512,512,3),dtype=np.float64)
FEATURES[:,:,0]=STATES.astype(np.float64)@STATES.T
FEATURES[:,:,1]=PAIR
FEATURES[:,:,2]=SUM
TRUE_W=np.array([.5*np.log(.7/.3),.45,-.1])
BITS=(1<<np.arange(D))

def ids(y):
    return (((np.asarray(y)+1)//2)*BITS).sum(-1).astype(np.int64)

def probabilities(score):
    a=score-np.max(score,axis=-1,keepdims=True)
    exp=np.exp(a)
    return exp/exp.sum(axis=-1,keepdims=True)

def make_data(seed,n_train=256,n_dev=256,n_test=2048):
    rng=np.random.default_rng(seed)
    prior=probabilities(TRUE_W[1]*PAIR+TRUE_W[2]*SUM)
    data={}
    for name,n in (("train",n_train),("dev",n_dev),("test",n_test)):
        yi=rng.choice(512,size=n,p=prior)
        noise=rng.random((n,D))<.3
        x=STATES[yi]*np.where(noise,-1,1)
        data[name+"_xid"]=ids(x)
        data[name+"_yid"]=yi
        data[name+"_flips"]=noise
    return data

def evaluate(w,xi,yi,details=False):
    score=FEATURES[xi]@w
    prob=probabilities(score)
    shift=score.max(1)
    logz=shift+np.log(np.exp(score-shift[:,None]).sum(1))
    map_id=score.argmax(1)
    marginal=prob@((STATES+1)/2)
    pixel_pred=np.where(marginal>=.5,1,-1).astype(np.int8)
    truth=STATES[yi]
    metric={
      "nll":float(np.mean(logz-score[np.arange(len(yi)),yi])),
      "map_pixel_accuracy":float(np.mean(STATES[map_id]==truth)),
      "map_image_accuracy":float(np.mean(map_id==yi)),
      "marginal_pixel_accuracy":float(np.mean(pixel_pred==truth)),
      "marginal_image_accuracy":float(np.mean(np.all(pixel_pred==truth,axis=1))),
      "mean_map_score":float(np.mean(score[np.arange(len(yi)),map_id]))
    }
    if not details:return metric
    return metric,{"scores":score,"probabilities":prob,"map_id":map_id,"pixel_probability":marginal,"pixel_prediction":pixel_pred,"logz":logz}

def checkpoint(w,data):
    return {s:evaluate(w,data[s+"_xid"],data[s+"_yid"]) for s in ("train","dev")}

def best_epoch(history):
    # Common selection rule for all estimates: dev MAP pixel accuracy, then
    # dev MAP complete-image accuracy, then earliest epoch.
    return max(range(len(history)),key=lambda j:(history[j]["dev"]["map_pixel_accuracy"],history[j]["dev"]["map_image_accuracy"],-j))

def sampled_argmax(w,xid,uniforms):
    y=STATES[xid].copy()
    best=int(xid)
    best_score=float(FEATURES[xid,best]@w)
    sweeps=[]
    for one in uniforms:
        for j,u in enumerate(one):
            field=w[0]*STATES[xid,j]+w[1]*y[NEIGHBORS[j]].sum()+w[2]
            # This is the exact full conditional at the current, fresh state.
            z=2.0*field
            p=1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
            y[j]=1 if u<p else -1
        yi=int(ids(y))
        sweeps.append(yi)
        score=float(FEATURES[xid,yi]@w)
        if score>best_score or (score==best_score and yi<best):
            best,best_score=yi,score
    return best,np.asarray(sweeps,np.int16)

def train_perceptron(seed,data,epochs=40,approx=False,root=OUT):
    method="gibbs5_perceptron" if approx else "exact_perceptron"
    n=len(data["train_yid"]); total=epochs*n
    rng_order=np.random.default_rng(1000+seed)
    orders=np.stack([rng_order.permutation(n) for _ in range(epochs)])
    rng_draw=np.random.default_rng(9000+seed)
    draws=rng_draw.random((total,5,D)) if approx else np.empty((0,5,D))
    sample_states=np.empty((total,5),np.int16) if approx else np.empty((0,5),np.int16)
    w=np.zeros(3); running=np.zeros(3)
    trace_w=np.zeros((total+1,3)); trace_delta=np.zeros((total,3))
    predicted=np.empty(total,np.int16); exact_predicted=np.empty(total,np.int16)
    true_ids=np.empty(total,np.int16); input_ids=np.empty(total,np.int16)
    score_gap=np.zeros(total); mistaken_margin=np.zeros(total)
    history=[checkpoint(w,data)]; avg_history=[checkpoint(w,data)]
    epoch_weights=[w.copy()]; avg_weights=[w.copy()]
    k=0
    for epoch,order in enumerate(orders):
        for j in order:
            xi=int(data["train_xid"][j]); yi=int(data["train_yid"][j])
            scores=FEATURES[xi]@w
            ex=int(scores.argmax())
            if approx: pi,sample_states[k]=sampled_argmax(w,xi,draws[k])
            else: pi=ex
            delta=FEATURES[xi,yi]-FEATURES[xi,pi] if pi!=yi else np.zeros(3)
            score_gap[k]=scores[ex]-scores[pi]
            mistaken_margin[k]=float(w@delta)
            w=w+delta
            trace_w[k+1]=w; trace_delta[k]=delta
            predicted[k]=pi;exact_predicted[k]=ex;true_ids[k]=yi;input_ids[k]=xi
            running+=w
            k+=1
        avg=running/k
        epoch_weights.append(w.copy());avg_weights.append(avg.copy())
        history.append(checkpoint(w,data));avg_history.append(checkpoint(avg,data))
    output={"weights":trace_w,"delta":trace_delta,"predicted":predicted,
      "exact_predicted":exact_predicted,"true_yid":true_ids,"input_xid":input_ids,
      "score_gap":score_gap,"mistaken_margin":mistaken_margin,"orders":orders,
      "epoch_weights":np.stack(epoch_weights),"average_weights":np.stack(avg_weights),
      "gibbs_uniforms":draws,"gibbs_sweep_ids":sample_states}
    estimates={}
    variants=[("raw",history,epoch_weights),("averaged",avg_history,avg_weights)]
    for label,h,ws in variants:
        selected=best_epoch(h); sw=ws[selected]
        metrics={}
        for split in ("train","dev","test"):
            metric,detail=evaluate(sw,data[split+"_xid"],data[split+"_yid"],True)
            metrics[split]=metric
            for name,arr in detail.items():output[label+"_"+split+"_"+name]=arr
        estimates[label]={"selected_epoch":selected,"selected_weight":sw.tolist(),"history":h,"metrics":metrics}
    np.savez_compressed(root/f"{method}-s{seed}.npz",**output)
    return {"method":method,"seed":seed,"epochs":epochs,"presentations":total,
      "prediction_errors":int(np.count_nonzero(predicted!=true_ids)),
      "nonzero_parameter_updates":int(np.count_nonzero(np.any(trace_delta!=0,axis=1))),
      "approx_not_exact_count":int(np.count_nonzero(score_gap>1e-12)),
      "positive_update_inner_products":int(np.count_nonzero(mistaken_margin>1e-12)),
      "file":str(root/f"{method}-s{seed}.npz").replace("\\","/"),"estimates":estimates}

def train_likelihood(seed,data,epochs=40,batch_size=32,lr=.05,root=OUT):
    method="conditional_likelihood"
    n=len(data["train_yid"])
    rng=np.random.default_rng(1000+seed)
    orders=np.stack([rng.permutation(n) for _ in range(epochs)])
    w=np.zeros(3);weights=[w.copy()];gradients=[];batches=[];losses=[]
    history=[checkpoint(w,data)];epoch_weights=[w.copy()]
    first={}
    for epoch,order in enumerate(orders):
        for start in range(0,n,batch_size):
            j=order[start:start+batch_size]
            xi=data["train_xid"][j];yi=data["train_yid"][j]
            phi=FEATURES[xi];score=phi@w;prob=probabilities(score)
            expected=np.einsum("bs,bsd->bd",prob,phi)
            target=phi[np.arange(len(j)),yi]
            grad=np.mean(expected-target,axis=0)
            loss=-np.mean(np.log(prob[np.arange(len(j)),yi]))
            if not first:
                first={"first_phi":phi,"first_probability":prob,"first_expected":expected,"first_target":target}
            gradients.append(grad);batches.append(j);losses.append(loss)
            w=w-lr*grad;weights.append(w.copy())
        epoch_weights.append(w.copy());history.append(checkpoint(w,data))
    selected=best_epoch(history);sw=epoch_weights[selected]
    output={"weights":np.stack(weights),"gradient":np.stack(gradients),"batches":np.stack(batches),
      "batch_loss":np.asarray(losses),"orders":orders,"epoch_weights":np.stack(epoch_weights),**first}
    metrics={}
    for split in ("train","dev","test"):
        metric,detail=evaluate(sw,data[split+"_xid"],data[split+"_yid"],True)
        metrics[split]=metric
        for name,arr in detail.items():output[split+"_"+name]=arr
    np.savez_compressed(root/f"{method}-s{seed}.npz",**output)
    return {"method":method,"seed":seed,"epochs":epochs,"presentations":epochs*n,
      "nonzero_parameter_updates":len(gradients),"batch_size":batch_size,"learning_rate":lr,
      "file":str(root/f"{method}-s{seed}.npz").replace("\\","/"),
      "selected_epoch":selected,"selected_weight":sw.tolist(),"history":history,"metrics":metrics}

def run(seed,root=OUT,n_train=256,n_dev=256,n_test=2048,epochs=40):
    root.mkdir(parents=True,exist_ok=True)
    data=make_data(seed,n_train,n_dev,n_test)
    np.savez_compressed(root/f"data-s{seed}.npz",**data,states=STATES,edges=EDGES,true_weight=TRUE_W)
    start=time.perf_counter()
    runs=[train_perceptron(seed,data,epochs,False,root),train_perceptron(seed,data,epochs,True,root),
          train_likelihood(seed,data,epochs,root=root)]
    baseline={s:{"input_pixel_accuracy":float(np.mean(STATES[data[s+"_xid"]]==STATES[data[s+"_yid"]])),
                 "input_image_accuracy":float(np.mean(data[s+"_xid"]==data[s+"_yid"])),
                 "oracle":evaluate(TRUE_W,data[s+"_xid"],data[s+"_yid"])}
              for s in ("train","dev","test")}
    summary={"seed":seed,"sizes":{"train":n_train,"dev":n_dev,"test":n_test},
      "true_weight":TRUE_W.tolist(),"runs":runs,"baseline":baseline,"elapsed_seconds":time.perf_counter()-start}
    (root/f"seed-{seed}.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"seed":seed,"seconds":summary["elapsed_seconds"],
      "results":[{"method":x["method"],"updates":x["nonzero_parameter_updates"]} for x in runs]}),flush=True)
    return summary

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--seed",type=int);args=parser.parse_args()
    all_results=[run(seed) for seed in (SEEDS if args.seed is None else [args.seed])]
    if args.seed is None:
        result={"experiment":"3x3 conditional Ising denoising","seeds":list(SEEDS),
          "features":["sum_i x_i*y_i","sum_edges y_i*y_j","sum_i y_i"],
          "selection":"dev MAP pixel accuracy, then dev whole-image accuracy, then earliest epoch",
          "split":"iid draws from a specified finite 3x3 Ising prior and independent 30% bit-flip channel",
          "trained_runs":9,"parameter_count_per_run":3,"results":all_results}
        (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
