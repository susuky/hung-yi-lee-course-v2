"""Real 2017 HW1 PM2.5 data: a complete introductory learning experiment."""
from pathlib import Path
import os
for _name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"
import csv,json,math,argparse,datetime
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"sources/data/ml2017-hw1-pm25"
OUT=ROOT/"experiments/output/machine-learning-introduction-2017"
CHANNELS=["AMB_TEMP","CH4","CO","NMHC","NO","NO2","NOx","O3","PM10","PM2.5","RAINFALL","RH","SO2","THC","WD_HR","WIND_DIREC","WIND_SPEED","WS_HR"]
SPLIT_MONTHS={"train":list(range(1,9)),"validation":[9,10],"test":[11,12]}
def save_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def metrics(y,p):
    r=np.asarray(p)-np.asarray(y)
    return {"n":int(len(y)),"mse":float(np.mean(r*r)),"rmse":float(np.sqrt(np.mean(r*r))),"mae":float(np.mean(np.abs(r))),"bias":float(np.mean(r))}
def binary_metrics(y,logit):
    y=np.asarray(y);p=np.exp(-np.logaddexp(0,-logit));pred=p>=.5
    tp=int(np.sum(pred&(y==1)));tn=int(np.sum(~pred&(y==0)));fp=int(np.sum(pred&(y==0)));fn=int(np.sum(~pred&(y==1)))
    return {"n":int(len(y)),"cross_entropy":float(np.mean(np.logaddexp(0,logit)-y*logit)),"accuracy":float(np.mean(pred==y)),"true_positive":tp,"true_negative":tn,"false_positive":fp,"false_negative":fn,"positive_rate":float(np.mean(y)),"precision":tp/(tp+fp) if tp+fp else 0.0,"recall":tp/(tp+fn) if tp+fn else 0.0}
def load_data():
    rows=list(csv.reader(open(DATA/"train.csv",encoding="big5")))
    monthly=np.zeros((12,18,480),dtype=np.float64);nr=np.zeros(18,dtype=np.int64);dates=set()
    for row in rows[1:]:
        year,month,day=map(int,row[0].split("/"));ch=CHANNELS.index(row[2]);dates.add((year,month,day))
        vals=[]
        for v in row[3:]:
            if v=="NR":vals.append(0.0);nr[ch]+=1
            else:vals.append(float(v))
        monthly[month-1,ch,(day-1)*24:day*24]=vals
    groups={}
    # Partition months first. Each 10-hour span remains inside a single observed month.
    for split,months in SPLIT_MONTHS.items():
        xx=[];yy=[];meta=[]
        for month in months:
            block=monthly[month-1]
            for start in range(480-9):
                xx.append(block[:,start:start+9]);yy.append(block[9,start+9])
                meta.append([month,start,start+9,(start+9)//24+1,(start+9)%24])
        groups[split]={"x":np.asarray(xx),"y":np.asarray(yy),"meta":np.asarray(meta,dtype=np.int64)}
    erows=list(csv.reader(open(DATA/"test.csv",encoding="big5")))
    external=np.empty((240,18,9),dtype=np.float64)
    for r in erows:
        idx=int(r[0].split("_")[1]);ch=CHANNELS.index(r[1])
        external[idx,ch]=[0.0 if v=="NR" else float(v) for v in r[2:]]
    ans=list(csv.reader(open(DATA/"ans.csv",encoding="utf-8-sig")))
    ansmap={r[0]:float(r[1]) for r in ans[1:]}
    groups["official240"]={"x":external,"y":np.asarray([ansmap[f"id_{i}"]for i in range(240)]),"meta":np.arange(240,dtype=np.int64)}
    info={"source":"https://github.com/ntumlta/2017fall-ml-hw1","raw_year":2014,"station":"豐原","raw_rows_without_header":len(rows)-1,"observed_days":len(dates),"channels":CHANNELS,"nr_to_zero_by_channel":dict(zip(CHANNELS,map(int,nr))),"negative_values_by_channel":{ch:int(np.sum(monthly[:,j]<0))for j,ch in enumerate(CHANNELS)},"split_months":SPLIT_MONTHS,"split_sizes":{k:len(v["y"])for k,v in groups.items()},"construction":"Choose month partition first; within each month's first 20 days take hours s..s+8 as input and s+9 as target for s=0..470. No histories cross a month or split boundary.","five_hour_comparison":"Same target hours as nine-hour models; take the final five entries of each nine-hour input.","official240_role":"Released historical test answers; evaluated after validation-based model selection; no original public/private identity is supplied.","normalization":"Mean and population standard deviation fitted only on January-August training examples."}
    OUT.mkdir(parents=True,exist_ok=True);arrays={"monthly":monthly,"channels":np.asarray(CHANNELS)}
    for k,v in groups.items():
        for n,a in v.items():arrays[k+"_"+n]=a
    np.savez_compressed(OUT/"data.npz",**arrays);save_json(OUT/"data-info.json",info)
    return groups,info
def feature(x,kind,lag):
    a=x[:,9:10,-lag:] if kind=="pm" else x[:,:,-lag:]
    return a.reshape(len(x),-1)
def prepare(groups,kind,lag):
    raw={k:feature(v["x"],kind,lag)for k,v in groups.items()}
    mu=raw["train"].mean(0);sd=raw["train"].std(0);scale=np.where(sd==0,1,sd)
    z={k:np.column_stack([np.ones(len(x)),(x-mu)/scale])for k,x in raw.items()}
    d=len(mu);A=np.zeros((d+1,d+1));A[0,0]=1;A[0,1:]=-mu/scale;A[np.arange(1,d+1),np.arange(1,d+1)]=1/scale
    return raw,z,mu,scale,A
def train_linear(groups,kind,lag,lam,steps=5000,outdir=OUT):
    raw,z,mu,scale,A=prepare(groups,kind,lag);y=groups["train"]["y"];n=len(y)
    C=z["train"].T@z["train"]/n;c=z["train"].T@y/n
    P=A.T@A;Q=C+lam*P;H=2*Q;eta=.9/np.linalg.eigvalsh(H)[-1]
    beta=np.zeros(len(c));beta[0]=y.mean();initial=beta.copy()
    checkpoints=[];checksteps=[];trmse=[];vamse=[];objective=[];gradnorm=[]
    for step in range(steps+1):
        if step%50==0 or step==steps:
            checkpoints.append(beta.copy());checksteps.append(step)
            trmse.append(np.mean((z["train"]@beta-y)**2));vamse.append(np.mean((z["validation"]@beta-groups["validation"]["y"])**2))
        if step==steps:break
        grad=2*(Q@beta-c)
        objective.append(float(beta@Q@beta-2*c@beta+y@y/n));gradnorm.append(float(np.linalg.norm(grad)))
        if step==0:firstgrad=grad.copy()
        beta=beta-eta*grad
        if step==0:firstafter=beta.copy()
    checkpoints=np.asarray(checkpoints);selected=int(np.argmin(vamse));best=checkpoints[selected]
    augx=np.vstack([z["train"]/np.sqrt(n),np.sqrt(lam)*A]);augy=np.concatenate([y/np.sqrt(n),np.zeros(A.shape[0])])
    exact=np.linalg.lstsq(augx,augy,rcond=None)[0]
    exact_obj=float(np.mean((z["train"]@exact-y)**2)+lam*np.sum((A@exact)**2))
    final_obj=float(np.mean((z["train"]@beta-y)**2)+lam*np.sum((A@beta)**2))
    model_id=f"linear-{kind}{lag}-lambda{lam:g}"
    arr={"mu":mu,"scale":scale,"penalty_map":A,"normal_matrix":C,"target_moment":c,"ridge_matrix":Q,"step_size":np.asarray(eta),"initial":initial,"first_gradient":firstgrad,"first_after":firstafter,"checkpoint_steps":np.asarray(checksteps),"checkpoints":checkpoints,"checkpoint_train_mse":np.asarray(trmse),"checkpoint_validation_mse":np.asarray(vamse),"objective_trace":np.asarray(objective),"gradient_norm_trace":np.asarray(gradnorm),"final":beta,"selected":best,"selected_raw":A@best,"exact_reference":exact}
    report={"id":model_id,"family":"linear","kind":kind,"lag":lag,"lambda":lam,"steps":steps,"parameters":len(beta),"selected_step":int(checksteps[selected]),"step_size":float(eta),"objective":"mean squared error + lambda times squared norm of every coefficient, including bias, in ORIGINAL measurement units","optimization_coordinates":"Train-standardized input coordinates; penalty_map converts coefficients back to raw units before regularization.","exact_reference_role":"Independent least-squares reference for optimization gap, never used as the trained model","exact_objective":exact_obj,"final_objective":final_obj,"final_objective_gap":final_obj-exact_obj,"metrics":{},"exact_reference_metrics":{}}
    for split in groups:
        pred=z[split]@best;arr["pred_"+split]=pred;report["metrics"][split]=metrics(groups[split]["y"],pred)
        report["exact_reference_metrics"][split]=metrics(groups[split]["y"],z[split]@exact)
    outdir.mkdir(parents=True,exist_ok=True);np.savez_compressed(outdir/(model_id+".npz"),**arr);save_json(outdir/(model_id+".json"),report)
    print(json.dumps({"model":model_id,"selected_step":report["selected_step"],"validation_rmse":report["metrics"]["validation"]["rmse"],"test_rmse":report["metrics"]["test"]["rmse"],"final_objective_gap":report["final_objective_gap"]}),flush=True)
    return report
def mlp_unpack(theta,d=162,h=24):
    p=d*h;W=theta[:p].reshape(d,h);b=theta[p:p+h];v=theta[p+h:p+2*h];b2=theta[-1]
    return W,b,v,b2
def model_forward(theta,z,family):
    if family=="logistic":return z@theta
    W,b,v,b2=mlp_unpack(theta,z.shape[1],24);a=np.maximum(z@W+b,0);return a@v+b2
def model_loss_grad(theta,z,target,family):
    if family=="logistic":
        logits=z@theta;p=np.exp(-np.logaddexp(0,-logits));loss=np.mean(np.logaddexp(0,logits)-target*logits)
        return float(loss),z.T@(p-target)/len(z)
    W,b,v,b2=mlp_unpack(theta,z.shape[1],24);pre=z@W+b;a=np.maximum(pre,0);pred=a@v+b2;r=pred-target;do=2*r/len(z);dh=do[:,None]*v[None,:]*(pre>0)
    g=np.concatenate([(z.T@dh).ravel(),dh.sum(0),a.T@do,np.asarray([do.sum()])])
    return float(np.mean(r*r)),g
def train_adam(groups,family,seed,steps=3000,outdir=OUT):
    raw,zall,mu,scale,_=prepare(groups,"all",9);rng=np.random.default_rng(seed)
    if family=="mlp":
        z={k:a[:,1:]for k,a in zall.items()};d=z["train"].shape[1];h=24
        theta=np.concatenate([rng.normal(0,np.sqrt(2/d),(d,h)).ravel(),np.zeros(h),rng.normal(0,1/np.sqrt(h),h),np.zeros(1)])
        ym=float(groups["train"]["y"].mean());ys=float(groups["train"]["y"].std());target=(groups["train"]["y"]-ym)/ys;lr=.003
    else:
        z=zall;theta=np.zeros(z["train"].shape[1]);ym=0.;ys=1.;target=(groups["train"]["y"]>=30).astype(float);lr=.01
    initial=theta.copy();m=np.zeros_like(theta);v=np.zeros_like(theta)
    allbatches=rng.integers(0,len(target),size=(steps,128),dtype=np.int64)
    checkpoints=[];checksteps=[];train_metric=[];val_metric=[];loss_trace=[];gradnorm=[];selected=0
    for step in range(steps+1):
        if step%50==0 or step==steps:
            checkpoints.append(theta.copy());checksteps.append(step)
            ps={s:model_forward(theta,z[s],family)for s in ("train","validation")}
            if family=="mlp":
                train_metric.append(np.mean((ps["train"]*ys+ym-groups["train"]["y"])**2));val_metric.append(np.mean((ps["validation"]*ys+ym-groups["validation"]["y"])**2))
            else:
                train_metric.append(binary_metrics((groups["train"]["y"]>=30).astype(float),ps["train"])["cross_entropy"])
                val_metric.append(binary_metrics((groups["validation"]["y"]>=30).astype(float),ps["validation"])["cross_entropy"])
        if step==steps:break
        idx=allbatches[step];loss,g=model_loss_grad(theta,z["train"][idx],target[idx],family);loss_trace.append(loss);gradnorm.append(float(np.linalg.norm(g)))
        if step==0:firstg=g.copy()
        m=.9*m+.1*g;v=.999*v+.001*g*g;t=step+1;theta=theta-lr*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        if step==0:firstafter=theta.copy();firstm=m.copy();firstv=v.copy()
    checkpoints=np.asarray(checkpoints);selected=int(np.argmin(val_metric));best=checkpoints[selected]
    model_id=f"{family}-all9-seed{seed}"
    report={"id":model_id,"family":family,"seed":seed,"steps":steps,"batch_size":128,"learning_rate":lr,"parameters":len(theta),"selected_step":int(checksteps[selected]),"criterion":"validation MSE"if family=="mlp"else"validation cross entropy","threshold":30 if family=="logistic"else None,"target_scaling":{"mean":ym,"std":ys},"metrics":{}}
    arr={"mu":mu,"scale":scale,"target_mean":np.asarray(ym),"target_std":np.asarray(ys),"initial":initial,"first_gradient":firstg,"first_after":firstafter,"first_m":firstm,"first_v":firstv,"batches":allbatches,"checkpoint_steps":np.asarray(checksteps),"checkpoints":checkpoints,"checkpoint_train_metric":np.asarray(train_metric),"checkpoint_validation_metric":np.asarray(val_metric),"batch_loss_trace":np.asarray(loss_trace),"gradient_norm_trace":np.asarray(gradnorm),"final":theta,"selected":best,"final_m":m,"final_v":v}
    for split in groups:
        logits=model_forward(best,z[split],family)
        if family=="mlp":pred=ym+ys*logits;report["metrics"][split]=metrics(groups[split]["y"],pred)
        else:pred=np.exp(-np.logaddexp(0,-logits));report["metrics"][split]=binary_metrics((groups[split]["y"]>=30).astype(float),logits);arr["logit_"+split]=logits
        arr["pred_"+split]=pred
    outdir.mkdir(parents=True,exist_ok=True);np.savez_compressed(outdir/(model_id+".npz"),**arr);save_json(outdir/(model_id+".json"),report)
    print(json.dumps({"model":model_id,"selected_step":report["selected_step"],"validation":report["metrics"]["validation"],"test":report["metrics"]["test"]}),flush=True)
    return report
def nearest(q,reference,batch=128):
    inds=[];dist=[]
    rr=np.sum(reference**2,axis=1)
    for start in range(0,len(q),batch):
        a=q[start:start+batch];d=np.sum(a*a,axis=1)[:,None]+rr[None,:]-2*a@reference.T;j=np.argmin(d,axis=1)
        inds.extend(j.tolist());dist.extend(np.maximum(d[np.arange(len(a)),j],0).tolist())
    return np.asarray(inds),np.asarray(dist)
def baselines(groups):
    out={};arrays={};mean=float(groups["train"]["y"].mean())
    _,z,mu,scale,_=prepare(groups,"pm",9)
    for name in ("training-mean","last-hour","nine-hour-mean","nearest-neighbor"):
        out[name]={"family":"baseline","metrics":{}}
        for split,v in groups.items():
            if name=="training-mean":p=np.full(len(v["y"]),mean)
            elif name=="last-hour":p=v["x"][:,9,-1]
            elif name=="nine-hour-mean":p=v["x"][:,9,:].mean(1)
            else:
                ii,dd=nearest(z[split][:,1:],z["train"][:,1:]);p=groups["train"]["y"][ii];arrays["nearest_"+split]=ii;arrays["nearest_distance_"+split]=dd
            arrays[name+"_"+split]=p;out[name]["metrics"][split]=metrics(v["y"],p)
    arrays["nearest_mu"]=mu;arrays["nearest_scale"]=scale
    np.savez_compressed(OUT/"baselines.npz",**arrays);save_json(OUT/"baselines.json",out)
    return out
def split_diagnostic(groups):
    raw=np.concatenate([groups[s]["x"]for s in ("train","validation","test")]);y=np.concatenate([groups[s]["y"]for s in ("train","validation","test")]);meta=np.concatenate([groups[s]["meta"]for s in ("train","validation","test")])
    perm=np.random.default_rng(2024).permutation(len(y));tr=perm[:3768];va=perm[3768:4710];te=perm[4710:]
    x=raw[:,9,:];mu=x[tr].mean(0);scale=x[tr].std(0);z=(x-mu)/scale
    ii,dd=nearest(z[te],z[tr]);p=y[tr[ii]]
    # A sampled training window overlaps a held-out observation when month agrees and start distance <=9.
    same=meta[te,None,0]==meta[tr][None,:,0];delta=np.abs(meta[te,None,1]-meta[tr][None,:,1]);overlap=np.any(same&(delta<=9),axis=1)
    rawtime_covered=np.zeros((12,480),bool)
    for k in tr:
        month,start=meta[k,:2];rawtime_covered[month-1,start:start+10]=True
    covered_targets=rawtime_covered[meta[te,0]-1,meta[te,2]]
    report={"question":"Randomly held-out windows from the same observed year, compared with complete future-month holdout.","seed":2024,"sizes":[len(tr),len(va),len(te)],"random_test_nearest_metrics":metrics(y[te],p),"heldout_windows_sharing_at_least_one_hour_with_training":int(overlap.sum()),"test_target_hours_appearing_in_a_training_input_or_target":int(covered_targets.sum()),"total_test":len(te),"interpretation":"The random split changes the prediction question and shares adjacent observations across partitions; keep its score separate from the future-month test."}
    np.savez_compressed(OUT/"split-diagnostic.npz",train_indices=tr,validation_indices=va,test_indices=te,mu=mu,scale=scale,nearest_train_local=ii,distance=dd,prediction=p,overlap=overlap,target_hour_covered=covered_targets)
    save_json(OUT/"split-diagnostic.json",report);return report
def mechanisms(groups):
    x=np.array([1.,2.,3.]);y=np.array([2.,3.,5.]);Z=np.column_stack([np.ones(3),x]);theta=np.array([0.,1.]);err=Z@theta-y;g=2*Z.T@err/3;new=theta-.1*g
    raw,z,mu,scale,A=prepare(groups,"all",9);X=np.column_stack([np.ones(len(raw["train"])),raw["train"]]);yreal=groups["train"]["y"];curves={}
    for label,design in [("raw",X),("standardized",z["train"])]:
        q=design.T@design/len(design);c=design.T@yreal/len(design);b=np.zeros(design.shape[1]);b[0]=yreal.mean();points=[]
        for t in range(13):
            points.append({"step":t,"mse":float(np.mean((design@b-yreal)**2))})
            if t<12:b-=.05*2*(q@b-c)
        curves[label]=points
    probabilities=np.array([.35,.65]);p,q=probabilities;rewards=np.array([0.,1.,0.,0.]);path_p=np.array([p*(1-q),p*q,(1-p)*(1-q),(1-p)*q])
    sl=np.array([-math.log(.8),-math.log(.4)])
    result={"toy_gradient":{"x":x.tolist(),"y":y.tolist(),"initial":theta.tolist(),"prediction":(Z@theta).tolist(),"mse_before":float(np.mean(err**2)),"gradient":g.tolist(),"learning_rate":.1,"after":new.tolist(),"prediction_after":(Z@new).tolist(),"mse_after":float(np.mean((Z@new-y)**2))},"scale_same_learning_rate":curves,"half_split_rmse":{"public":6.5,"private":5.5,"combined":math.sqrt((6.5**2+5.5**2)/2),"arithmetic_mean":6.0},"reward_paths":{"p_first_A":p,"p_second_B":q,"order":["A,A","A,B","B,A","B,B"],"probabilities":path_p.tolist(),"rewards":rewards.tolist(),"expected_reward":float(path_p@rewards),"logit_gradients":[float(p*(1-p)*q),float(p*q*(1-q))]},"cross_entropy_example":{"correct_class_probabilities":[.8,.4],"loss_each":sl.tolist(),"mean":float(sl.mean())},"metadata":{"threshold_for_binary_task":30,"binary_threshold_role":"A chosen teaching cutoff in micrograms per cubic metre, not an official air-quality category."}}
    np.savez_compressed(OUT/"mechanisms.npz",toy_x=Z,toy_y=y,toy_initial=theta,toy_gradient=g,toy_after=new,reward_path_probabilities=path_p,reward_values=rewards)
    save_json(OUT/"mechanisms.json",result);return result
def run():
    groups,info=load_data();base=baselines(groups);models=[]
    for kind in ("pm","all"):
        for lag in (9,5):
            for lam in (0.,.0001,.001,.01,.1):models.append(train_linear(groups,kind,lag,lam))
    for seed in (17,29,43):models.append(train_adam(groups,"mlp",seed,3000))
    models.append(train_adam(groups,"logistic",17,2000))
    diagnostic=split_diagnostic(groups);mech=mechanisms(groups)
    regression=[r for r in models if r["family"]!="logistic"];winner=min(regression,key=lambda r:r["metrics"]["validation"]["rmse"])
    result={"created_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),"dataset":info,"models":models,"model_count":len(models),"optimizer_updates":sum(m["steps"]for m in models),"baselines":base,"selection":{"rule":"Minimum validation RMSE among the 20 hand-trained linear models and 3 MLP runs; selected checkpoint also chosen by validation only.","winner":winner["id"],"selected_step":winner["selected_step"],"validation_rmse":winner["metrics"]["validation"]["rmse"],"test_rmse":winner["metrics"]["test"]["rmse"],"official240_rmse":winner["metrics"]["official240"]["rmse"]},"split_diagnostic":diagnostic,"mechanisms_path":"experiments/output/machine-learning-introduction-2017/mechanisms.json"}
    save_json(OUT/"results.json",result);print("COMPLETE",json.dumps({"models":len(models),"updates":result["optimizer_updates"],"winner":result["selection"]}),flush=True)
if __name__=="__main__":
    run()
