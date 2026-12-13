"""Controlled Omniglot comparison of three learned comparison rules.

The compact common encoder and data protocol are an authored teaching experiment.
Models are trained once with the same episode tape and encoder initialization per
seed. Full parameters and gradients are retained for every Adam update.
"""
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import argparse,json,time,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
OUT=Path("experiments/output/metric-meta-learning-2019")
METHODS=("siamese","prototype","relation")
SEEDS=(17,29,43)
D=32
STEPS=1200
LR=.001

class Encoder(nn.Module):
 def __init__(self):
  super().__init__()
  self.c1=nn.Conv2d(1,8,3,stride=2,padding=1)
  self.c2=nn.Conv2d(8,8,3,stride=2,padding=1)
  self.c3=nn.Conv2d(8,8,3,stride=2,padding=1)
  self.fc=nn.Linear(8*4*4,D)
 def forward(self,x):
  x=F.relu(self.c1(x));x=F.relu(self.c2(x));x=F.relu(self.c3(x))
  return self.fc(x.flatten(1))

class MetricModel(nn.Module):
 def __init__(self,method,seed):
  super().__init__();self.method=method;self.encoder=Encoder()
  if method=="siamese":self.compare=nn.Linear(D,1)
  elif method in ("relation","relative"):self.compare=nn.Sequential(nn.Linear(2*D,32),nn.ReLU(),nn.Linear(32,1))
  init=np.random.default_rng(seed)
  with torch.no_grad():
   for layer in self.encoder.modules():
    if isinstance(layer,(nn.Conv2d,nn.Linear)):
     fan=int(np.prod(layer.weight.shape[1:]));a=init.uniform(-1/math.sqrt(fan),1/math.sqrt(fan),size=tuple(layer.weight.shape)).astype(np.float32)
     layer.weight.copy_(torch.from_numpy(a));layer.bias.zero_()
   if method=="siamese":
    self.compare.weight.fill_(-1/math.sqrt(D));self.compare.bias.zero_()
   elif method in ("relation","relative"):
    ri=np.random.default_rng(seed+10000)
    for layer in self.compare.modules():
     if isinstance(layer,nn.Linear):
      fan=layer.weight.shape[1];a=ri.uniform(-1/math.sqrt(fan),1/math.sqrt(fan),size=tuple(layer.weight.shape)).astype(np.float32)
      layer.weight.copy_(torch.from_numpy(a));layer.bias.zero_()

def vector(model,grad=False):
 return np.concatenate([(p.grad if grad else p).detach().cpu().numpy().reshape(-1) for p in model.parameters()]).copy()

def load_vector(model,v):
 offset=0
 with torch.no_grad():
  for p in model.parameters():
   n=p.numel();p.copy_(torch.from_numpy(v[offset:offset+n].reshape(tuple(p.shape))));offset+=n

def parameter_spec(model):
 o=0;out=[]
 for name,p in model.named_parameters():
  n=p.numel();out.append({"name":name,"shape":list(p.shape),"start":o,"end":o+n});o+=n
 return out

def tensor_images(images,class_ids,indices):
 x=images[class_ids[...,None],indices]
 return torch.from_numpy((1-x.astype(np.float32)/np.float32(255)).reshape(-1,1,28,28))

def episode_tape(class_pool,seed,count,batch,way=5,shot=5,query=5):
 rng=np.random.default_rng(seed)
 classes=np.empty((count,batch,way),np.int64)
 support=np.empty((count,batch,way,shot),np.int64)
 queries=np.empty((count,batch,way,query),np.int64)
 for t in range(count):
  for b in range(batch):
   classes[t,b]=rng.choice(class_pool,size=way,replace=False)
   for k in range(way):
    order=rng.permutation(20);support[t,b,k]=order[:shot];queries[t,b,k]=order[shot:shot+query]
 return {"classes":classes,"support":support,"query":queries}

def evaluation_bank(class_pool,seed,count,way=20):
 x=episode_tape(class_pool,seed,count,1,way,5,5)
 return {k:v[:,0] for k,v in x.items()}

def scores_from_embeddings(model,s,q,mode="native"):
 # s: [B,C,K,D], q: [B,C*Q,D]
 b,c,k,d=s.shape
 if mode=="native":mode=model.method
 if mode=="prototype":
  proto=s.mean(2);raw=-(q[:,:,None,:]-proto[:,None,:,:]).square().sum(-1)
  return raw,torch.log_softmax(raw,dim=-1)
 if mode=="cosine":
  proto=F.normalize(s.mean(2),dim=-1);qq=F.normalize(q,dim=-1)
  raw=torch.einsum("bqd,bcd->bqc",qq,proto)
  return raw,torch.log_softmax(raw,dim=-1)
 if mode=="matching_l2":
  flat=s.reshape(b,c*k,d)
  logits=-(q[:,:,None,:]-flat[:,None,:,:]).square().sum(-1)
  weights=torch.softmax(logits,dim=-1);raw=weights.reshape(b,q.shape[1],c,k).sum(-1)
 elif mode=="siamese":
  pair_logits=model.compare((q[:,:,None,None,:]-s[:,None,:,:,:]).abs()).squeeze(-1)
  raw=torch.sigmoid(pair_logits).mean(-1)
 elif mode in ("relation","relation_mean","relative"):
  proto=s.mean(2) if mode in ("relation_mean","relative") else s.sum(2)
  left=proto[:,None,:,:].expand(b,q.shape[1],c,d)
  right=q[:,:,None,:].expand(b,q.shape[1],c,d)
  pair=torch.cat(((left-right).abs(),left*right),-1) if mode=="relative" else torch.cat((left,right),-1)
  raw=torch.sigmoid(model.compare(pair).squeeze(-1))
 else:raise ValueError(mode)
 logs=raw.clamp_min(torch.finfo(raw.dtype).tiny).log()
 return raw,logs-torch.logsumexp(logs,dim=-1,keepdim=True)

def train_episode(model,images,tape,step):
 classes=tape["classes"][step];sup=tape["support"][step];que=tape["query"][step]
 b,c,k=sup.shape;nq=que.shape[-1]
 xs=tensor_images(images,classes,sup);xq=tensor_images(images,classes,que)
 z=model.encoder(torch.cat((xs,xq),0))
 s=z[:len(xs)].reshape(b,c,k,D);q=z[len(xs):].reshape(b,c*nq,D)
 y=torch.arange(c).repeat_interleave(nq).expand(b,-1)
 target=F.one_hot(y,c).to(s.dtype)
 if model.method=="prototype":
  raw,logp=scores_from_embeddings(model,s,q)
  loss=-logp.gather(-1,y[...,None]).mean()
  details={"class_raw":raw,"class_logp":logp}
 elif model.method=="siamese":
  pair=model.compare((q[:,:,None,None,:]-s[:,None,:,:,:]).abs()).squeeze(-1)
  mask=target[:,:,:,None].expand_as(pair).bool()
  positive=F.softplus(-pair)[mask].mean();negative=F.softplus(pair)[~mask].mean()
  loss=.5*(positive+negative)
  details={"pair_logits":pair,"pair_targets":mask,"positive_loss":positive,"negative_loss":negative}
 else:
  raw,logp=scores_from_embeddings(model,s,q)
  loss=(raw-target).square().mean()
  details={"class_raw":raw,"class_logp":logp,"class_target":target}
 details.update({"support_embedding":s,"query_embedding":q,"query_local_labels":y,"loss":loss})
 return loss,details

def encode_all(model,images,class_ids=None):
 if class_ids is None:class_ids=np.arange(len(images))
 a=images[class_ids].reshape(-1,28,28);parts=[]
 with torch.no_grad():
  for i in range(0,len(a),256):
   x=torch.from_numpy((1-a[i:i+256].astype(np.float32)/np.float32(255))[:,None])
   parts.append(model.encoder(x).numpy())
 return np.concatenate(parts).reshape(len(class_ids),20,D)

def evaluate(model,embedding,bank,way,shot,mode="native"):
 labels=np.tile(np.repeat(np.arange(way),5),(len(bank["classes"]),1))
 raws=[];lps=[]
 with torch.no_grad():
  for start in range(0,len(labels),10):
   cls=bank["classes"][start:start+10,:way]
   si=bank["support"][start:start+10,:way,:shot]
   qi=bank["query"][start:start+10,:way,:5]
   s=torch.from_numpy(embedding[cls[...,None],si])
   q=torch.from_numpy(embedding[cls[...,None],qi].reshape(len(cls),way*5,D))
   raw,lp=scores_from_embeddings(model,s,q,mode)
   raws.append(raw.numpy());lps.append(lp.numpy())
 raw=np.concatenate(raws);lp=np.concatenate(lps);pred=raw.argmax(-1)
 correct=pred==labels;episode_acc=correct.mean(-1)
 nll=-np.take_along_axis(lp,labels[...,None],axis=-1).squeeze(-1)
 return {"raw_scores":raw,"log_probabilities":lp,"prediction":pred,"labels":labels,"episode_accuracy":episode_acc,"nll":nll,"accuracy":float(correct.mean()),"mean_nll":float(nll.mean())}

def compact_eval(e):
 return {"accuracy":e["accuracy"],"mean_nll":e["mean_nll"],"episode_accuracy_sd":float(e["episode_accuracy"].std(ddof=1)),"episodes":len(e["episode_accuracy"]),"query_predictions":int(e["prediction"].size)}

def save_eval(path,e):
 np.savez_compressed(path,**{k:v for k,v in e.items() if isinstance(v,np.ndarray)})

def all_split_embeddings(model,images):
 return encode_all(model,images)

def run(method,seed,images,train_ids,dev_ids,dev_bank,test_bank,out,steps=STEPS,checkpoint_every=100,tape=None):
 out.mkdir(parents=True,exist_ok=True);name=f"{method}-seed-{seed}"
 model=MetricModel(method,seed);opt=torch.optim.Adam(model.parameters(),lr=LR,betas=(.9,.999),eps=1e-8,foreach=False,fused=False)
 if tape is None:tape=episode_tape(train_ids,seed+27000,steps,2)
 spec=parameter_spec(model);p=sum(x.numel() for x in model.parameters())
 weights=np.empty((steps+1,p),np.float32);gradients=np.empty((steps,p),np.float32);losses=np.empty(steps,np.float64);norms=np.empty(steps,np.float64)
 weights[0]=vector(model);history=[];dev_saved={};first={}
 check_steps=set(range(0,steps+1,checkpoint_every))|{steps}
 def checkpoint(step):
  # Cache embeddings for the validation characters only; retain global ID indexing.
  z=np.zeros((len(images),20,D),np.float32);z[dev_ids]=encode_all(model,images,dev_ids)
  row={"step":step}
  for shot in [1,5]:
   e=evaluate(model,z,dev_bank,5,shot)
   row[f"way5-shot{shot}"]=compact_eval(e)
   for key in ["raw_scores","log_probabilities","prediction","episode_accuracy","nll"]:
    dev_saved[f"step{step:04d}-shot{shot}-{key}"]=e[key]
  history.append(row);print(json.dumps({"run":name,"step":step,"dev1":row["way5-shot1"]["accuracy"],"dev5":row["way5-shot5"]["accuracy"]}),flush=True)
 checkpoint(0);started=time.time()
 for step in range(steps):
  opt.zero_grad(set_to_none=True);loss,details=train_episode(model,images,tape,step)
  loss.backward();g=vector(model,True);gradients[step]=g;norms[step]=np.linalg.norm(g.astype(np.float64));losses[step]=float(loss.detach())
  if step==0:
   first={key:v.detach().cpu().numpy() for key,v in details.items()}
   first["parameters_before"]=weights[0].copy();first["gradient"]=g.copy()
  opt.step();weights[step+1]=vector(model)
  if step==0:first["parameters_after"]=weights[1].copy()
  if step+1 in check_steps:checkpoint(step+1)
 best=max(range(len(history)),key=lambda i:history[i]["way5-shot5"]["accuracy"])
 selected_step=history[best]["step"]
 final_m=np.concatenate([opt.state[p]["exp_avg"].numpy().reshape(-1) for p in model.parameters()])
 final_v=np.concatenate([opt.state[p]["exp_avg_sq"].numpy().reshape(-1) for p in model.parameters()])
 np.savez(out/(name+".npz"),weights=weights,gradients=gradients,step_loss=losses,gradient_norm=norms,adam_final_m=final_m,adam_final_v=final_v,checkpoint_steps=np.array([h["step"] for h in history]),selected_step=np.array(selected_step),selected_parameters=weights[selected_step],final_parameters=weights[-1])
 np.savez_compressed(out/(name+"-first-step.npz"),**first)
 np.savez_compressed(out/(name+"-validation.npz"),**dev_saved)
 result={"method":method,"seed":seed,"updates":steps,"parameters":p,"parameter_spec":spec,"selected_step":selected_step,"selection":"Maximum fixed validation 5-way 5-shot accuracy; earliest checkpoint on an exact tie.","history":history,"elapsed_training_seconds":round(time.time()-started,3),"selected":{},"final":{},"readouts":{}}
 for checkpoint,index in [("selected",selected_step),("final",steps)]:
  load_vector(model,weights[index]);z=all_split_embeddings(model,images)
  np.savez_compressed(out/(name+"-"+checkpoint+"-embeddings.npz"),embeddings=z)
  for way in [5,20]:
   for shot in [1,5]:
    key=f"way{way}-shot{shot}";e=evaluate(model,z,test_bank,way,shot)
    result[checkpoint][key]=compact_eval(e);save_eval(out/(name+"-"+checkpoint+"-"+key+".npz"),e)
  if checkpoint=="selected":
   for mode in ["prototype","cosine","matching_l2"]+(["relation_mean"] if method=="relation" else []):
    e=evaluate(model,z,test_bank,5,5,mode);result["readouts"][mode]=compact_eval(e)
    save_eval(out/(name+"-readout-"+mode+".npz"),e)
 (out/(name+".json")).write_text(json.dumps(result,indent=2),encoding="utf-8")
 print(json.dumps({"complete":name,"selected_step":selected_step,"test":result["selected"]}),flush=True)
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int);ap.add_argument("--method",choices=(*METHODS,"relative"));ap.add_argument("--steps",type=int,default=STEPS);ap.add_argument("--out",default=str(OUT));args=ap.parse_args()
 out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 data=np.load(OUT/"data.npz");images=data["images_uint8"];train_ids=data["train_class_ids"];dev_ids=data["dev_class_ids"];test_ids=data["test_class_ids"]
 dev_bank=evaluation_bank(dev_ids,27002,100);test_bank=evaluation_bank(test_ids,27003,500)
 np.savez_compressed(out/"evaluation-banks.npz",**{"dev_"+k:v for k,v in dev_bank.items()},**{"test_"+k:v for k,v in test_bank.items()})
 protocol={"data":"experiments/output/metric-meta-learning-2019/data-protocol.json","seeds":[args.seed] if args.seed is not None else list(SEEDS),"methods":[args.method] if args.method else list(METHODS),"updates_per_run":args.steps,"meta_batch":2,"train_way":5,"train_shot":5,"train_query_per_class":5,"embedding_dimension":D,"encoder":"28x28 -> Conv(1,8,3,stride2,pad1),ReLU -> Conv(8,8,3,stride2,pad1),ReLU -> Conv(8,8,3,stride2,pad1),ReLU -> flatten128 -> Linear32","normalization":"Input 1 - uint8/255. No batch normalization, dropout, augmentation or embedding normalization in native heads.","initialization":"Per-seed NumPy uniform +/-1/sqrt(fan_in) encoder weights, zero biases. Encoder arrays identical across all three methods. Siamese head weights -1/sqrt(32), bias0. Relation MLP 64->32 ReLU->1 with separate seed+10000 uniform fan-in initialization.","losses":{"prototype":"Mean query cross-entropy of negative squared distances to mean support embeddings.","siamese":"0.5*mean positive-pair BCE + 0.5*mean negative-pair BCE, on linear(abs(query-support)) logits. Native class score averages sigmoid pair scores over that class's five supports.","relation":"Mean squared error across all query/class relation scores versus one-hot class targets. Relation input concatenates the sum of support embeddings, then query embedding; MLP sigmoid output."},"optimizer":{"name":"Adam","lr":LR,"betas":[.9,.999],"eps":1e-8,"weight_decay":0,"clipping":None,"foreach":False,"fused":False},"selection":"Maximum 5-way 5-shot accuracy on fixed 100 validation episodes at step0 and each100updates; earliest exact tie.","evaluation":"Shared500 test episodes, each20classes,5support and5query per class. 5-way takes first5classes;1-shot takes first support. Query images shared across conditions.","diagnostic_nll":"Prototype uses log_softmax of negative squared distance. Positive native Siamese/relation scores are divided by their row sum solely to compute diagnostic NLL; argmax uses the raw class scores.","stored":"Every pre/post-update parameter vector and gradient; first-step intermediate embeddings/scores; final Adam moments; every validation checkpoint's scores; selected/final all-image embeddings and four test-condition predictions.","runtime":{"torch":torch.__version__,"numpy":np.__version__,"device":"cpu","threads":1,"dtype":"float32"}}
 if "relative" in protocol["methods"]:
  protocol["follow_up"]={"reason":"All three original concatenation-MLP relation fits approached the class-prior solution r=0.2 and test MSE=0.16; all test-episode queries received the same predicted class at the final checkpoint.","inputs":"Replace concat(sum support embeddings, query) with concat(abs(mean support embedding-query), mean support embedding*query). Both aggregation and relative input features change; the combined variant is evaluated as such.","unchanged":"Common encoder, head parameter shapes/initialization, original episode tape, MSE reduction, Adam, 1200 updates, validation selection and evaluation banks.","original_results":"../results.json","loss":"Mean squared error across query/class sigmoid scores against one-hot class targets."}
 (out/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
 results=[]
 for seed in protocol["seeds"]:
  tape=episode_tape(train_ids,seed+27000,args.steps,2)
  np.savez_compressed(out/(f"training-episodes-seed-{seed}.npz"),**tape)
  for method in protocol["methods"]:
   results.append(run(method,seed,images,train_ids,dev_ids,dev_bank,test_bank,out,args.steps,tape=tape))
 (out/"results.json").write_text(json.dumps({"protocol":"protocol.json","runs":results,"models":len(results),"updates":sum(r["updates"] for r in results)},indent=2),encoding="utf-8")
 print(json.dumps({"all_complete":True,"models":len(results),"updates":sum(r["updates"] for r in results)}),flush=True)
if __name__=="__main__":main()
