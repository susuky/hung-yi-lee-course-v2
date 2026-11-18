"""Learning-to-learn 2018: fixed-budget search and small, inspectable training runs.

Run from the project root:
  .qa/torch-env/Scripts/python.exe experiments/learning_to_learn2018.py

All models use float64 NumPy, a fixed train/validation/test split, and saved
weights, gradients, momentum, minibatches, and selection decisions.
"""
import json, math, time
from pathlib import Path
import numpy as np

OUT=Path("output/learning-to-learn-2018")
SEEDS=(7,19,43)
WIDTHS=(2,4,8,12,16,24,40)
LRS=np.logspace(-4,0,7)
ARCH_WIDTHS=(4,8,16,32)
ACTIVATIONS=("relu","tanh","swish")
STEPS=600
BATCH=64

def write_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-700,700)))

def activation(z, name):
    if name=="relu": return np.maximum(z,0),(z>0).astype(float)
    if name=="tanh":
        h=np.tanh(z); return h,1-h*h
    s=sigmoid(z)
    return z*s,s+z*s*(1-s)

def unpack(theta,w):
    return theta[:2*w].reshape(2,w),theta[2*w:3*w],theta[3*w:4*w],theta[-1]

def pack(W,b,v,c):
    return np.concatenate((W.ravel(),b,v,np.atleast_1d(c)))

def initial(seed,w):
    rng=np.random.default_rng(seed)
    return pack(rng.normal(size=(2,w)),np.zeros(w),rng.normal(size=w)/np.sqrt(w),0.)

def narrow(theta,maximum,w):
    W,b,v,c=unpack(theta,maximum)
    return pack(W[:,:w],b[:w],v[:w],c)

def widen(gradient,maximum,w):
    W,b,v,c=unpack(gradient,w)
    A=np.zeros((2,maximum));B=np.zeros(maximum);V=np.zeros(maximum)
    A[:,:w]=W;B[:w]=b;V[:w]=v
    return pack(A,B,V,c)

def loss_grad(theta,w,act,X,y):
    W,b,v,c=unpack(theta,w)
    z=X@W+b;h,dh=activation(z,act);logit=h@v+c
    loss=float(np.mean(np.logaddexp(0,logit)-y*logit))
    d=(sigmoid(logit)-y)/len(y); dz=d[:,None]*v[None,:]*dh
    g=pack(X.T@dz,dz.sum(axis=0),h.T@d,d.sum())
    return loss,g

def metrics(theta,w,act,X,y):
    W,b,v,c=unpack(theta,w);h,_=activation(X@W+b,act);z=h@v+c
    return {"ce":float(np.mean(np.logaddexp(0,z)-y*z)),
            "accuracy":float(np.mean((z>=0)==y))}

def moons(rng,n):
    y=np.arange(n)%2
    a=rng.uniform(0,np.pi,n)
    X=np.column_stack((np.cos(a),np.sin(a)))
    X[y==1,0]=1-X[y==1,0]
    X[y==1,1]=.5-X[y==1,1]
    X+=rng.normal(0,.16,X.shape)
    order=rng.permutation(n)
    return X[order],y[order].astype(float)

def dataset():
    rng=np.random.default_rng(220115)
    raw={}
    for split,n in (("train",320),("validation",256),("test",2048)):
        X,y=moons(rng,n);raw[split]=(X,y)
    mean=raw["train"][0].mean(axis=0);scale=raw["train"][0].std(axis=0)
    data={k:((v[0]-mean)/scale,v[1]) for k,v in raw.items()}
    arrays={"mean":mean,"scale":scale}
    for k,(X,y) in data.items():arrays[k+"_X"]=X;arrays[k+"_y"]=y;arrays[k+"_raw_X"]=raw[k][0]
    np.savez_compressed(OUT/"data.npz",**arrays)
    return data

def fit(label,seed,width,act,lr,theta0,data,steps=STEPS):
    X,y=data["train"]
    rng=np.random.default_rng(seed+10000)
    batches=rng.integers(0,len(y),(steps,BATCH),dtype=np.int32)
    theta=theta0.copy();v=np.zeros_like(theta)
    weights=[theta.copy()];grads=[];vel=[];losses=[];checkpoints=[]
    started=time.perf_counter()
    for t,idx in enumerate(batches):
        loss,g=loss_grad(theta,width,act,X[idx],y[idx])
        v=.9*v+g
        theta=theta-lr*v
        weights.append(theta.copy());grads.append(g.copy());vel.append(v.copy());losses.append(loss)
        if (t+1)%60==0:
            checkpoints.append({"step":t+1,"train":metrics(theta,width,act,*data["train"]),
                                "validation":metrics(theta,width,act,*data["validation"])})
    elapsed=time.perf_counter()-started
    record={"label":label,"seed":seed,"width":width,"activation":act,"learning_rate":float(lr),
            "steps":steps,"batch_size":BATCH,"parameters":len(theta),"optimizer":"momentum",
            "momentum":.9,"training_seconds":elapsed,"width_updates":int(width*steps*BATCH),
            "checkpoints":checkpoints,"trace":str((OUT/"traces"/(label+".npz")).as_posix())}
    for split in data:record[split]=metrics(theta,width,act,*data[split])
    np.savez_compressed(OUT/"traces"/(label+".npz"),weights=np.asarray(weights),gradients=np.asarray(grads),
                        velocity=np.asarray(vel),batch_indices=batches,batch_loss=np.asarray(losses))
    return record

def train_grid(data):
    records=[]
    for seed in SEEDS:
        common=initial(seed,40)
        for wi,w in enumerate(WIDTHS):
            for li,lr in enumerate(LRS):
                record=fit(f"grid-s{seed}-w{w}-lr{li}",seed,w,"relu",float(lr),narrow(common,40,w),data)
                record.update(width_index=wi,lr_index=li)
                records.append(record)
            print(json.dumps({"stage":"grid","seed":seed,"width":w,"models":len(records)}),flush=True)
    write_json(OUT/"grid-models.json",records)
    return records

def matern52(X,Z,length=.35):
    r=np.sqrt(np.sum(((X[:,None,:]-Z[None,:,:])/length)**2,axis=2))
    a=np.sqrt(5)*r
    return (1+a+5*r*r/3)*np.exp(-a)

def gaussian_cdf(z):
    return np.asarray([.5*(1+math.erf(float(v)/math.sqrt(2))) for v in np.ravel(z)]).reshape(np.shape(z))

def expected_improvement(mu,sd,best):
    z=(best-mu)/np.maximum(sd,1e-12)
    result=(best-mu)*gaussian_cdf(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    return np.where(sd>1e-12,np.maximum(result,0),np.maximum(best-mu,0))

def gp_predict(X,y,Q,length=.35):
    center=float(np.mean(y));scale=max(float(np.std(y)),1e-6)
    yn=(y-center)/scale
    K=matern52(X,X,length)+1e-6*np.eye(len(X))
    L=np.linalg.cholesky(K);Kq=matern52(X,Q,length)
    alpha=np.linalg.solve(L.T,np.linalg.solve(L,yn))
    mu=center+scale*Kq.T@alpha
    z=np.linalg.solve(L,Kq)
    sd=scale*np.sqrt(np.maximum(1-np.sum(z*z,axis=0),0))
    return mu,sd

def search_grid(records):
    decisions=[]
    indices=np.array([(i,j) for i in range(7) for j in range(7)])
    Q=np.column_stack((indices[:,1]/6,np.log(np.asarray(WIDTHS)[indices[:,0]]/WIDTHS[0])/np.log(WIDTHS[-1]/WIDTHS[0])))
    grid_order=[i*7+j for i in (0,3,6) for j in (0,3,6)]
    for seed in SEEDS:
        models=[r for r in records if r["seed"]==seed]
        val=np.array([r["validation"]["ce"] for r in models])
        for repeat in range(100):
            rng=np.random.default_rng(110000+seed*1000+repeat)
            random_order=rng.choice(49,9,replace=False).tolist()
            selected=rng.choice(49,3,replace=False).tolist();gp_steps=[]
            while len(selected)<9:
                mu,sd=gp_predict(Q[selected],val[selected],Q)
                ei=expected_improvement(mu,sd,float(val[selected].min()))
                ei[selected]=-np.inf
                nxt=int(np.argmax(ei))
                gp_steps.append({"observed":selected.copy(),"next":nxt,"mean":mu.tolist(),
                                 "sd":sd.tolist(),"ei":[None if not np.isfinite(v) else float(v) for v in ei]})
                selected.append(nxt)
            for method,order in (("grid",grid_order),("random",random_order),("bayes_ei",selected)):
                winner=int(order[int(np.argmin(val[order]))])
                decisions.append({"seed":seed,"repeat":repeat,"method":method,"order":list(order),
                                  "best_validation_ce":np.minimum.accumulate(val[order]).tolist(),
                                  "winner":winner,"selected_model":models[winner]["label"],
                                  "selected_validation":models[winner]["validation"],"selected_test":models[winner]["test"],
                                  "training_seconds":float(sum(models[i]["training_seconds"] for i in order)),
                                  "width_updates":int(sum(models[i]["width_updates"] for i in order)),
                                  "gp_steps":gp_steps if method=="bayes_ei" else []})
    write_json(OUT/"search-decisions.json",decisions)
    return decisions

def train_architectures(data):
    records=[];shared=[]
    arch=[(w,a) for w in ARCH_WIDTHS for a in ACTIVATIONS]
    for seed in SEEDS:
        common=initial(seed,32)
        for aid,(w,a) in enumerate(arch):
            r=fit(f"arch-s{seed}-a{aid}",seed,w,a,.03,narrow(common,32,w),data)
            r["architecture_id"]=aid;records.append(r)
        rng=np.random.default_rng(seed+10000)
        batches=rng.integers(0,len(data["train"][1]),(7200,BATCH),dtype=np.int32)
        choices=np.random.default_rng(seed+20000).integers(0,len(arch),7200)
        theta=common.copy();velocity=np.zeros_like(theta)
        weights=[theta.copy()];grads=[];vel=[];losses=[]
        started=time.perf_counter()
        for t,(idx,aid) in enumerate(zip(batches,choices)):
            w,a=arch[int(aid)]
            child=narrow(theta,32,w)
            loss,g=loss_grad(child,w,a,data["train"][0][idx],data["train"][1][idx])
            gfull=widen(g,32,w)
            # Update only the active parameter slice; inactive momentum is also frozen.
            mask=widen(np.ones(4*w+1),32,w).astype(bool)
            velocity[mask]=.9*velocity[mask]+gfull[mask]
            theta[mask]-=.03*velocity[mask]
            weights.append(theta.copy());grads.append(gfull.copy());vel.append(velocity.copy());losses.append(loss)
            if t+1 in (600,7200):
                evaluated=[]
                for j,(aw,aa) in enumerate(arch):
                    ct=narrow(theta,32,aw)
                    evaluated.append({"architecture_id":j,"width":aw,"activation":aa,
                                      "validation":metrics(ct,aw,aa,*data["validation"]),
                                      "test":metrics(ct,aw,aa,*data["test"])})
                winner=min(evaluated,key=lambda q:q["validation"]["ce"])["architecture_id"]
                shared.append({"seed":seed,"steps":t+1,"winner":winner,"models":evaluated,
                               "training_seconds":time.perf_counter()-started,
                               "width_updates":int(sum(arch[int(j)][0] for j in choices[:t+1])*BATCH),
                               "path_counts":np.bincount(choices[:t+1],minlength=12).tolist(),
                               "trace":f"output/learning-to-learn-2018/traces/shared-s{seed}.npz"})
        np.savez_compressed(OUT/"traces"/f"shared-s{seed}.npz",weights=np.asarray(weights),gradients=np.asarray(grads),
                            velocity=np.asarray(vel),batch_indices=batches,choices=choices,batch_loss=np.asarray(losses))
        print(json.dumps({"stage":"architectures","seed":seed,"independent_models":len(records),"shared_updates":7200}),flush=True)
    write_json(OUT/"architecture-models.json",records)
    write_json(OUT/"shared-models.json",shared)
    return records,shared

def policy_learning(records):
    losses=np.array([np.mean([r["validation"]["ce"] for r in records if r["architecture_id"]==a]) for a in range(12)])
    rewards=-losses
    runs=[]
    for seed in SEEDS:
        rng=np.random.default_rng(30000+seed);logits=np.zeros(12);baseline=0.
        history=[];actions=[];gradients=[];prob=[];baselines=[];expected=[]
        for t in range(1200):
            p=np.exp(logits-logits.max());p/=p.sum()
            a=int(rng.choice(12,p=p));reward=float(rewards[a])
            g=(reward-baseline)*(np.eye(12)[a]-p)
            history.append(logits.copy());actions.append(a);gradients.append(g);prob.append(p);baselines.append(baseline);expected.append(float(p@rewards))
            logits+=2*g
            baseline=.9*baseline+.1*reward
        p=np.exp(logits-logits.max());p/=p.sum()
        np.savez_compressed(OUT/"traces"/f"policy-s{seed}.npz",logits=np.asarray(history),actions=np.asarray(actions),
                            gradients=np.asarray(gradients),probabilities=np.asarray(prob),baseline=np.asarray(baselines),
                            expected_reward=np.asarray(expected),rewards=rewards,final_logits=logits,final_probabilities=p)
        runs.append({"seed":seed,"steps":1200,"learning_rate":2.,"initial_expected_reward":float(rewards.mean()),
                     "final_expected_reward":float(p@rewards),"final_probabilities":p.tolist(),"most_likely":int(p.argmax())})
    write_json(OUT/"policy.json",{"reward_definition":"negative mean validation CE across seeds 7, 19, 43; lookup only for the sampled architecture",
                                "rewards":rewards.tolist(),"runs":runs})
    return runs

def rosenbrock(x):
    a,b=x
    return float((1-a)**2+100*(b-a*a)**2),np.array([2*(a-1)-400*a*(b-a*a),200*(b-a*a)])

def optimizer_runs():
    out=[]
    rates=(1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1)
    for method in ("sgd","momentum","rmsprop","adam","powersign","addsign"):
        for k,lr in enumerate(rates):
            theta=np.array([-1.5,2.]);m=np.zeros(2);v=np.zeros(2)
            weights=[theta.copy()];grads=[];ms=[];vs=[];losses=[];status="completed"
            with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
                for t in range(1,4001):
                    loss,g=rosenbrock(theta)
                    if not np.isfinite(loss) or not np.all(np.isfinite(g)):
                        status="nonfinite";break
                    if method=="momentum":
                        m=.9*m+g;step=m
                    elif method=="rmsprop":
                        v=.9*v+.1*g*g;step=g/(np.sqrt(v)+1e-8)
                    elif method=="adam":
                        m=.9*m+.1*g;v=.999*v+.001*g*g
                        step=(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
                    elif method in ("powersign","addsign"):
                        m=.9*m+.1*g
                        sign=np.sign(g)*np.sign(m)
                        step=(np.exp(sign) if method=="powersign" else 1+sign)*g
                    else:step=g
                    theta=theta-lr*step
                    grads.append(g.copy());ms.append(m.copy());vs.append(v.copy());losses.append(loss);weights.append(theta.copy())
                final,_=rosenbrock(theta)
            if not np.isfinite(final):status="nonfinite"
            np.savez_compressed(OUT/"traces"/f"rosenbrock-{method}-lr{k}.npz",weights=np.asarray(weights),
                                gradients=np.asarray(grads),moment1=np.asarray(ms),moment2=np.asarray(vs),loss_before_step=np.asarray(losses))
            out.append({"method":method,"learning_rate":lr,"status":status,"updates":len(grads),
                        "final_loss":float(final) if np.isfinite(final) else None,
                        "final_theta":[float(x) if np.isfinite(x) else None for x in theta],
                        "trace":f"output/learning-to-learn-2018/traces/rosenbrock-{method}-lr{k}.npz"})
        print(json.dumps({"stage":"rosenbrock","method":method}),flush=True)
    write_json(OUT/"rosenbrock.json",out)
    return out

def mechanisms(data):
    # Exact random-search probabilities, with and without replacement.
    probs=[]
    for N,K in ((1000,10),(1000,100),(10000,10)):
        p=K/N;n=math.ceil(math.log(.1)/math.log1p(-p))
        miss=1.;without=0
        while miss>.1:
            miss*=(N-K-without)/(N-without);without+=1
        probs.append({"N":N,"K":K,"fraction":p,"with_replacement_trials":n,
                      "with_replacement_hit":float(-math.expm1(n*math.log1p(-p))),
                      "without_replacement_trials":without,"without_replacement_hit":1-miss})
    # A worse posterior mean can still have higher EI when uncertainty is larger.
    mu=np.array([.19,.22]);sd=np.array([.01,.10]);best=.20
    ei=expected_improvement(mu,sd,best)
    p=np.array([.2,.5,.3]);reward=np.array([.6,.8,.7])
    exact=p*(reward-p@reward);logits=np.log(p);eps=1e-6;fd=[]
    def policy_value(z):
        q=np.exp(z-z.max());q/=q.sum();return float(q@reward)
    for i in range(3):
        d=np.zeros(3);d[i]=eps;fd.append((policy_value(logits+d)-policy_value(logits-d))/(2*eps))
    lo,hi=-2.,-1.
    for _ in range(80):
        mid=(lo+hi)/2
        if 1+mid*(1-float(sigmoid(mid)))<0:lo=mid
        else:hi=mid
    minimum=(lo+hi)/2
    grads={}
    for act in ACTIVATIONS:
        theta=narrow(initial(111,32),32,4)
        _,analytic=loss_grad(theta,4,act,data["train"][0][:9],data["train"][1][:9])
        finite=[]
        for i in range(len(theta)):
            d=np.zeros_like(theta);d[i]=eps
            a,_=loss_grad(theta+d,4,act,data["train"][0][:9],data["train"][1][:9])
            b,_=loss_grad(theta-d,4,act,data["train"][0][:9],data["train"][1][:9])
            finite.append((a-b)/(2*eps))
        grads[act]={"analytic":analytic.tolist(),"finite_difference":finite,
                    "max_absolute_error":float(np.max(np.abs(analytic-finite)))}
    result={"random_search":probs,"ei_comparison":{"best":best,"mean":mu.tolist(),"sd":sd.tolist(),
             "ei":ei.tolist(),"pi":gaussian_cdf((best-mu)/sd).tolist(),"evaluation_seconds":[1,10],
             "ei_per_second":(ei/np.array([1.,10.])).tolist()},
            "policy_example":{"probabilities":p.tolist(),"reward":reward.tolist(),"expected_reward":float(p@reward),
                              "exact_gradient":exact.tolist(),"finite_difference":fd,
                              "max_absolute_error":float(np.max(np.abs(exact-fd)))},
            "swish_minimum":{"beta":1.,"x":minimum,"value":float(minimum*sigmoid(minimum))},
            "network_gradient_checks":grads}
    # Four sequential decisions on a known one-dimensional function.
    def f(x):return (x-.25)**2+.1*np.sin(12*x)
    Q=np.linspace(0,1,401);obs=[.05,.35,.65,.95];trace=[]
    for t in range(4):
        X=np.array(obs);y=f(X)
        mean,sd=gp_predict(X[:,None],y,Q[:,None],.22)
        ei=expected_improvement(mean,sd,float(y.min()))
        for x in obs:ei[np.argmin(np.abs(Q-x))]=0
        nxt=float(Q[np.argmax(ei)])
        trace.append({"step":t,"observed_x":obs.copy(),"observed_y":y.tolist(),"next":nxt,
                      "grid":Q.tolist(),"truth":f(Q).tolist(),"mean":mean.tolist(),"sd":sd.tolist(),"ei":ei.tolist()})
        obs.append(nxt)
    result["gp_demo"]=trace
    # Sign agreement changes the step even with identical current gradient magnitude.
    gs=np.array([1.,1.,-1.,-.2,1.,-2.,.2]);m=0.;rows=[]
    for i,g in enumerate(gs):
        m=.9*m+.1*g;s=float(np.sign(g)*np.sign(m))
        rows.append({"step":i+1,"g":float(g),"m":float(m),"sign_product":s,
                     "powersign_multiplier":float(np.exp(s)),"addsign_multiplier":1+s})
    result["sign_updates"]=rows
    result["powersign_aligned_to_opposed_ratio"]=math.e**2
    write_json(OUT/"mechanisms.json",result)
    return result

def summarize(grid,search,architectures,shared,policy,rosen,mech):
    table=[]
    for method in ("grid","random","bayes_ei"):
        rows=[r for r in search if r["method"]==method]
        values=np.array([r["best_validation_ce"][-1] for r in rows])
        table.append({"method":method,"selection_runs":len(rows),"median_best_val_ce":float(np.median(values)),
                      "mean_best_val_ce":float(values.mean()),"mean_selected_test_accuracy":float(np.mean([r["selected_test"]["accuracy"] for r in rows])),
                      "mean_width_updates":float(np.mean([r["width_updates"] for r in rows])),
                      "mean_training_seconds":float(np.mean([r["training_seconds"] for r in rows]))})
    result={"protocol":{"data_seed":220115,"train":320,"validation":256,"test":2048,"noise":.16,"seeds":list(SEEDS),
                        "steps":STEPS,"batch_size":BATCH,"grid_widths":list(WIDTHS),"grid_learning_rates":LRS.tolist(),
                        "initialization":"each seed has a shared 40-wide initial tensor for the grid; architecture experiments share a 32-wide initial tensor before independent training",
                        "search_budget":9,"gp":"Matern 5/2, length .35 on normalized log learning rate and log width; observed y standardized; three random initial evaluations; EI",
                        "search_repetitions_per_seed":100,
                        "shared_training":"uniformly sample one of 12 width/activation paths; update active weights and active momentum only; evaluate at 600 and 7200 updates"},
            "model_count":len(grid)+len(architectures),"grid_models":len(grid),"architecture_models":len(architectures),
            "independent_updates":int(sum(r["steps"] for r in grid+architectures)),
            "shared_updates":7200*len(SEEDS),"search_summary":table,
            "policy":policy,"rosenbrock_runs":len(rosen),"rosenbrock_nonfinite":sum(r["status"]!="completed" for r in rosen),
            "rosenbrock_best":[min([r for r in rosen if r["method"]==m and r["final_loss"] is not None],key=lambda r:r["final_loss"])
                               for m in ("sgd","momentum","rmsprop","adam","powersign","addsign")],
            "gradient_check_max":max(r["max_absolute_error"] for r in mech["network_gradient_checks"].values())}
    write_json(OUT/"results.json",result)
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/"traces").mkdir(exist_ok=True)
    data=dataset();mech=mechanisms(data)
    grid=train_grid(data);search=search_grid(grid)
    architectures,shared=train_architectures(data);policy=policy_learning(architectures)
    rosen=optimizer_runs()
    result=summarize(grid,search,architectures,shared,policy,rosen,mech)
    print(json.dumps({"complete":True,"models":result["model_count"],"independent_updates":result["independent_updates"],
                      "shared_updates":result["shared_updates"],"search":result["search_summary"],
                      "gradient_max":result["gradient_check_max"]}),flush=True)

if __name__=="__main__":main()
