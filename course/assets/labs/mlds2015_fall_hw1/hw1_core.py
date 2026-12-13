"""Small, explicit NumPy DNN used by the 104-1 HW1 illustrated lesson."""
from pathlib import Path
import argparse, csv, json
import numpy as np

PARAMETER_ORDER = ("W1", "b1", "W2", "b2")

def jsonable(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k): jsonable(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [jsonable(v) for v in x]
    return x

def save_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(jsonable(data),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def sigmoid(z):
    z=np.asarray(z,dtype=float); out=np.empty_like(z)
    pos=z>=0
    out[pos]=1/(1+np.exp(-z[pos]))
    ez=np.exp(z[~pos]); out[~pos]=ez/(1+ez)
    return out

def log_softmax(z):
    z=np.asarray(z,dtype=float)
    shifted=z-z.max(axis=-1,keepdims=True)
    return shifted-np.log(np.exp(shifted).sum(axis=-1,keepdims=True))

def read_ark(path):
    ids=[]; values=[]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        token=line.split(); ids.append(token[0]);values.append([float(v) for v in token[1:]])
    return ids,np.asarray(values,dtype=float)

def read_lab(path):
    return {row[0]:row[1] for row in csv.reader(Path(path).read_text(encoding="utf-8").splitlines()) if row}

def read_map(path):
    return [line.split() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def utterance_id(frame_id):
    return frame_id.rsplit("_",1)[0]

def frame_number(frame_id):
    return int(frame_id.rsplit("_",1)[1])

def align_labels(ids, labels):
    return [labels[x] for x in ids]

def fit_standardizer(x):
    x=np.asarray(x,dtype=float);mean=x.mean(axis=0);std=x.std(axis=0,ddof=0)
    scale=np.where(std==0,1.,std)
    return {"mean":mean,"population_std":std,"scale":scale}

def transform(x, stats):
    return (np.asarray(x,dtype=float)-np.asarray(stats["mean"]))/np.asarray(stats["scale"])

def splice(ids,x,radius):
    """Replicate each utterance's first/last frame; never cross its boundary."""
    x=np.asarray(x,dtype=float);groups={}
    for i,fid in enumerate(ids):groups.setdefault(utterance_id(fid),[]).append(i)
    result=np.empty((len(ids),x.shape[1]*(2*radius+1)),dtype=float);sources=[None]*len(ids)
    for rows in groups.values():
        rows.sort(key=lambda i:frame_number(ids[i]))
        for t,i in enumerate(rows):
            chosen=[rows[min(len(rows)-1,max(0,t+k))] for k in range(-radius,radius+1)]
            sources[i]=[ids[j] for j in chosen];result[i]=x[chosen].reshape(-1)
    return result,sources

def initial_parameters(input_dim,hidden_dim,output_dim,seed,weight_variance=.1):
    hidden=[hidden_dim] if isinstance(hidden_dim,int) else list(hidden_dim)
    rng=np.random.default_rng(seed);widths=[input_dim,*hidden,output_dim];p={}
    for i,(n,m) in enumerate(zip(widths[:-1],widths[1:]),1):
        p["W"+str(i)]=rng.normal(0,np.sqrt(weight_variance),(n,m))
        p["b"+str(i)]=np.zeros(m)
    return p

def forward(x,p,mask=None,drop_probability=0.):
    x=np.asarray(x,dtype=float);layers=[];a=x;count=len(p)//2
    for i in range(1,count):
        z=a@p["W"+str(i)]+p["b"+str(i)];h=sigmoid(z)
        used=h*np.asarray(mask)/(1-drop_probability) if i==count-1 and mask is not None else h
        layers.append({"layer":i,"input":a,"z":z,"h":h,"used":used});a=used
    logits=a@p["W"+str(count)]+p["b"+str(count)];logp=log_softmax(logits)
    return {"x":x,"z1":layers[0]["z"],"h":layers[-1]["h"],"h_used":a,
            "hidden_layers":layers,"logits":logits,"logp":logp,"p":np.exp(logp)}

def loss_grad(x,y,p,objective="cross_entropy",weight_decay=0.,mask=None,drop_probability=0.):
    f=forward(x,p,mask,drop_probability);y=np.asarray(y,dtype=int);count=len(p)//2
    target=np.eye(p["b"+str(count)].size)[y];n=len(y)
    if objective=="cross_entropy":
        per=-f["logp"][np.arange(n),y];dz=(f["p"]-target)/n;output=f["p"]
    elif objective=="sigmoid_half_mse":
        output=sigmoid(f["logits"]);per=.5*np.sum((output-target)**2,axis=1)
        dz=(output-target)*output*(1-output)/n
    else:raise ValueError(objective)
    output_dz=dz.copy()
    gradients={"W"+str(count):f["h_used"].T@dz,"b"+str(count):dz.sum(axis=0)}
    backward=[]
    for layer in reversed(f["hidden_layers"]):
        i=layer["layer"];dh_used=dz@p["W"+str(i+1)].T
        dh=dh_used*np.asarray(mask)/(1-drop_probability) if i==count-1 and mask is not None else dh_used
        dz=dh*layer["h"]*(1-layer["h"])
        gradients["W"+str(i)]=layer["input"].T@dz;gradients["b"+str(i)]=dz.sum(axis=0)
        backward.append({"layer":i,"dh_used":dh_used,"dh":dh,"dz":dz})
    grads={k:gradients[k] for k in p}
    applied={k:g+weight_decay*p[k] if k.startswith("W") else g.copy() for k,g in grads.items()}
    penalty=.5*weight_decay*sum(float(np.sum(v**2)) for k,v in p.items() if k.startswith("W"))
    return {"forward":f,"target":target,"objective":objective,"output":output,
            "per_example_loss":per,"data_loss":float(per.mean()),"l2_penalty":penalty,
            "loss":float(per.mean()+penalty),"dlogits":output_dz,
            "dh_used":backward[0]["dh_used"],"dh":backward[0]["dh"],"dz1":backward[-1]["dz"],
            "hidden_backward":backward,"input_gradient":dz@p["W1"].T,
            "gradients":grads,"regularized_gradients":applied}

def momentum_step(p,gradient,velocity,learning_rate,momentum):
    new_v={k:momentum*velocity[k]-learning_rate*gradient[k] for k in p}
    new_p={k:p[k]+new_v[k] for k in p}
    return new_p,new_v

def evaluate(x,y,p,classes,phone_map):
    f=forward(x,p);pred=np.argmax(f["p"],axis=1)
    phones=[classes[i] for i in pred]
    result={"logits":f["logits"],"probabilities":f["p"],"predicted_index":pred,
            "predicted_phone48":phones,"predicted_phone39":[phone_map[v] for v in phones]}
    if y is not None:
        y=np.asarray(y,dtype=int);gold=[classes[i] for i in y]
        result.update({"cross_entropy":float(-f["logp"][np.arange(len(y)),y].mean()),
                       "correct48":int(np.sum(pred==y)),"total":len(y),
                       "correct39":sum(phone_map[a]==phone_map[b] for a,b in zip(phones,gold))})
    return result

def write_predictions(path,ids,phones):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["Id","Prediction"]);w.writerows(zip(ids,phones))

def train_files(data_dir,out_dir,config,classes,phone_map):
    data_dir=Path(data_dir);out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    train_ids,xtr=read_ark(data_dir/"train.ark");valid_ids,xva=read_ark(data_dir/"valid.ark")
    test_ids,xte=read_ark(data_dir/"test.ark")
    ytr=np.array([classes.index(v) for v in align_labels(train_ids,read_lab(data_dir/"train.lab"))])
    yva=np.array([classes.index(v) for v in align_labels(valid_ids,read_lab(data_dir/"valid.lab"))])
    stats=fit_standardizer(xtr)
    datasets={}
    for name,ids,x,y in [("train",train_ids,xtr,ytr),("valid",valid_ids,xva,yva),("test",test_ids,xte,None)]:
        normalized=transform(x,stats);spliced,sources=splice(ids,normalized,config["context_radius"])
        datasets[name]={"ids":ids,"raw":x,"normalized":normalized,"x":spliced,"y":y,"context_sources":sources}
    p=initial_parameters(datasets["train"]["x"].shape[1],config["hidden"],len(classes),config["seed"],config["weight_variance"])
    initial={k:v.copy() for k,v in p.items()};velocity={k:np.zeros_like(v) for k,v in p.items()}
    rng=np.random.default_rng(config["seed"]+1);history=[];updates=[];best_value=float("inf");best=None;best_epoch=None
    learning_rate=config["learning_rate"];step=0
    for epoch in range(config["epochs"]+1):
        ev={name:evaluate(q["x"],q["y"],p,classes,phone_map) for name,q in datasets.items()}
        validation_ce=ev["valid"]["cross_entropy"]
        selected=validation_ce<best_value
        if selected:best_value=validation_ce;best={k:v.copy() for k,v in p.items()};best_epoch=epoch
        history.append({"epoch":epoch,"updates":step,"learning_rate_next":learning_rate,
                        "train_ce":ev["train"]["cross_entropy"],"valid_ce":validation_ce,
                        "train_correct48":ev["train"]["correct48"],"valid_correct48":ev["valid"]["correct48"],
                        "train_correct39":ev["train"]["correct39"],"valid_correct39":ev["valid"]["correct39"],
                        "selected_at_this_epoch":selected,"parameters":{k:v.copy() for k,v in p.items()}})
        if epoch==config["epochs"]:break
        order=rng.permutation(len(ytr))
        for start in range(0,len(order),config["batch_size"]):
            batch=order[start:start+config["batch_size"]]
            trace=loss_grad(datasets["train"]["x"][batch],ytr[batch],p,weight_decay=config["weight_decay"])
            new_p,new_v=momentum_step(p,trace["regularized_gradients"],velocity,learning_rate,config["momentum"])
            updates.append({"step":step+1,"epoch":epoch+1,"batch_indices":batch,"learning_rate":learning_rate,
                            "before":{k:v.copy() for k,v in p.items()},"velocity_before":{k:v.copy() for k,v in velocity.items()},
                            "loss":trace["loss"],"data_loss":trace["data_loss"],"gradients":trace["gradients"],
                            "regularized_gradients":trace["regularized_gradients"],
                            "velocity_after":new_v,"after":new_p,
                            **({"complete_first_backward":trace} if step==0 else {})})
            p,velocity=new_p,new_v;learning_rate*=config["learning_rate_decay"];step+=1
    saved={"origin":config.get("data_origin","本講義明列的自製2維frame資料；NumPy sigmoid hidden＋softmax CE實作"),
           "config":config,"classes48":classes,"phone_map":phone_map,"standardizer":stats,
           "datasets":datasets,"initial":initial,"last":p,"selected":best,
           "selected_epoch":best_epoch,"selected_validation_ce":best_value,
           "selection":"所有epoch含0，以未四捨五入validation mean CE嚴格較小更新；同分保留較早",
           "history":history,"updates":updates,
           "selected_evaluations":{name:evaluate(q["x"],q["y"],best,classes,phone_map) for name,q in datasets.items()}}
    save_json(out_dir/"results.json",saved)
    np.savez(out_dir/"selected-model.npz",**best,mean=stats["mean"],scale=stats["scale"])
    write_predictions(out_dir/"predict.csv",test_ids,saved["selected_evaluations"]["test"]["predicted_phone39"])
    save_json(out_dir/"config.json",config)
    with (out_dir/"history.csv").open("w",newline="",encoding="utf-8") as f:
        keys=[k for k in history[0] if k!="parameters"];w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        w.writerows({k:r[k] for k in keys} for r in history)
    return saved
