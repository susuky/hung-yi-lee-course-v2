"""Reproduce the HW3 face classification comparisons on preserved FER2013 pixels.
Modern PyTorch reproduction; the historical Keras examples remain under sources/code.
"""
from pathlib import Path
import argparse, csv, json, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LAB = Path(__file__).resolve().parent
PROJECT = LAB.parents[2]
OUT = LAB / "training"
LABELS = ["angry","disgust","fear","happy","sad","surprise","neutral"]
SETTINGS = {
 "cnn_raw": {"architecture":"cnn","normalization":"raw","augmentation":False},
 "cnn_unit": {"architecture":"cnn","normalization":"unit","augmentation":False},
 "cnn_aug": {"architecture":"cnn","normalization":"unit","augmentation":True},
 "dnn_unit": {"architecture":"dnn","normalization":"unit","augmentation":False}
}

def write_json(path, obj):
 path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
 path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

class CNN(nn.Module):
 def __init__(self):
  super().__init__()
  self.conv1=nn.Conv2d(1,8,3)
  self.conv2=nn.Conv2d(8,16,3)
  self.fc1=nn.Linear(1600,64)
  self.fc2=nn.Linear(64,7)
 def forward(self,x,features=False):
  a1=F.relu(self.conv1(x)); p1=F.max_pool2d(a1,2)
  a2=F.relu(self.conv2(p1)); p2=F.max_pool2d(a2,2)
  h=F.relu(self.fc1(p2.flatten(1))); z=self.fc2(h)
  return (z,{"conv1":a1,"conv2":a2,"pool2":p2,"hidden":h}) if features else z

class DNN(nn.Module):
 def __init__(self):
  super().__init__(); self.fc1=nn.Linear(2304,45); self.fc2=nn.Linear(45,7)
 def forward(self,x):
  return self.fc2(F.relu(self.fc1(x.flatten(1))))

class HistoricalTACNN(nn.Module):
 """Five convolutions in the original Fall TA p1 code, including post-conv padding."""
 def __init__(self):
  super().__init__()
  self.conv1=nn.Conv2d(1,64,5); self.conv2=nn.Conv2d(64,64,3)
  self.conv3=nn.Conv2d(64,64,3); self.conv4=nn.Conv2d(64,128,3)
  self.conv5=nn.Conv2d(128,128,3)
  self.fc1=nn.Linear(3200,1024); self.fc2=nn.Linear(1024,1024); self.fc3=nn.Linear(1024,7)
 def forward(self,x):
  x=F.pad(F.relu(self.conv1(x)),(2,2,2,2)); x=F.max_pool2d(x,5,2)
  x=F.relu(self.conv2(F.pad(x,(1,1,1,1))))
  x=F.relu(self.conv3(F.pad(x,(1,1,1,1)))); x=F.avg_pool2d(x,3,2)
  x=F.relu(self.conv4(F.pad(x,(1,1,1,1))))
  x=F.relu(self.conv5(F.pad(x,(1,1,1,1))))
  x=F.avg_pool2d(F.pad(x,(1,1,1,1)),3,2)
  x=F.dropout(F.relu(self.fc1(x.flatten(1))),.5,self.training)
  x=F.dropout(F.relu(self.fc2(x)),.5,self.training)
  return self.fc3(x)

def make_model(kind, seed=17):
 torch.manual_seed(seed)
 return CNN() if kind=="cnn" else DNN()

def prepare(source=None, epochs=20):
 source=Path(source) if source else PROJECT/"sources/datasets/ml2017-fall-hw3/fer2013-pixels-labels.npz"
 d=np.load(source)
 pixels=d["pixels"]; labels=d["labels"]; usage=d["usage"]
 rng=np.random.default_rng(2717)
 original_train=np.flatnonzero(usage=="Training")
 va=[]
 for c in range(7):
  ii=original_train[labels[original_train]==c].copy(); rng.shuffle(ii)
  va.extend(ii[:int(round(.1*len(ii)))].tolist())
 valid=np.array(sorted(va),dtype=np.int64)
 train=np.setdiff1d(original_train,valid)
 public=np.flatnonzero(usage=="PublicTest"); private=np.flatnonzero(usage=="PrivateTest")
 OUT.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(OUT/"data.npz",pixels=pixels,labels=labels,usage=usage,
   train=train,valid=valid,public=public,private=private,original_row=d["original_row"])
 order_rng=np.random.default_rng(1717)
 orders=np.array([order_rng.permutation(len(train)) for _ in range(epochs)],dtype=np.int32)
 arng=np.random.default_rng(7317)
 aug=np.empty((epochs,len(train),3),dtype=np.int8)
 aug[:,:,0]=arng.integers(0,2,size=(epochs,len(train)))
 aug[:,:,1:]=arng.integers(-3,4,size=(epochs,len(train),2))
 np.savez_compressed(OUT/"paired-orders.npz",orders=orders,augmentation=aug)
 report={"source":str(source.relative_to(PROJECT)) if source.is_relative_to(PROJECT) else str(source),
  "source_scope":"Original TA pixels equal all FER2013 Training pixels in the same order. Labels and original Usage fields come from the preserved FER2013 CSV.",
  "labels":LABELS,"shape":list(pixels.shape),"pixel_range":[int(pixels.min()),int(pixels.max())],
  "splits":{n:{"n":len(ix),"class_counts":np.bincount(labels[ix],minlength=7).tolist()} for n,ix in [("train",train),("valid",valid),("public",public),("private",private)]},
  "validation_rule":"Within each Training class, seed2717 permutation; first round(0.1*n_class) for validation; save original row indices.",
  "selection":"Best validation accuracy; earlier checkpoint retained on ties; epoch0 included. Select submission CNN among CNN candidates using validation only.",
  "evaluation_names":"public/private are the original FER2013 Usage values, not a claimed ordering or score for the Fall2017 Kaggle test.",
  "normalization":"raw uses original 0..255 values; unit divides each value by255; no fitted statistics.",
  "augmentation":"Only cnn_aug training batches: horizontal flip then integer translation dy/dx in[-3,3], zero fill, same label; validation and test untouched.",
  "paired_orders":{"epochs":epochs,"train_per_epoch":len(train),"seed":1717,"augmentation_seed":7317},
  "training_budget":{"epochs":epochs,"batch_size":128,"Adam_lr":.001,"betas":[.9,.999],"epsilon":1e-8,"weight_decay":0},
  "architectures":{"cnn_parameters":sum(p.numel() for p in CNN().parameters()),"dnn_parameters":sum(p.numel() for p in DNN().parameters()),"historical_TA_parameters":sum(p.numel() for p in HistoricalTACNN().parameters())}}
 write_json(OUT/"data-report.json",report); print(json.dumps(report,ensure_ascii=False),flush=True)

def transform(x, codes):
 out=torch.zeros_like(x)
 for j,(flip,dy,dx) in enumerate(codes):
  a=torch.flip(x[j],[-1]) if flip else x[j]
  dy=int(dy); dx=int(dx)
  sy0=max(0,-dy); sy1=min(48,48-dy); sx0=max(0,-dx); sx1=min(48,48-dx)
  out[j,:,sy0+dy:sy1+dy,sx0+dx:sx1+dx]=a[:,sy0:sy1,sx0:sx1]
 return out

def metrics(logits, labels):
 z=np.asarray(logits,dtype=np.float64); y=np.asarray(labels,dtype=np.int64)
 logp=z-z.max(axis=1,keepdims=True)
 logp-=np.log(np.exp(logp).sum(axis=1,keepdims=True))
 p=np.exp(logp); pred=p.argmax(1)
 cm=np.zeros((7,7),dtype=np.int64); np.add.at(cm,(y,pred),1)
 support=cm.sum(1); recall=np.divide(cm.diagonal(),support,out=np.zeros(7,dtype=float),where=support>0)
 return {"n":len(y),"loss":float(-logp[np.arange(len(y)),y].mean()),"accuracy":float((pred==y).mean()),
  "correct":int((pred==y).sum()),"confusion":cm.tolist(),"support":support.tolist(),"recall":recall.tolist(),
  "macro_recall_nonempty":float(recall[support>0].mean())},p,pred

@torch.no_grad()
def evaluate(model, images, labels, indices, batch=256):
 model.eval(); z=[]
 for start in range(0,len(indices),batch):
  ix=indices[start:start+batch]; z.append(model(images[ix]).numpy())
 logits=np.concatenate(z,axis=0)
 m,p,pred=metrics(logits,labels[indices].numpy())
 return m,{"indices":indices,"labels":labels[indices].numpy(),"logits":logits,"probabilities":p,"predictions":pred}

def checkpoint(path, model, opt, epoch, step, setting):
 torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch,"step":step,"setting":setting},path)

def load_model(path):
 c=torch.load(path,map_location="cpu",weights_only=False)
 m=make_model(c["setting"]["architecture"]); m.load_state_dict(c["model"]); m.eval()
 return m,c

def train(name):
 cfg=dict(SETTINGS[name]); cfg.update({"name":name,"seed":17,"epochs":len(np.load(OUT/"paired-orders.npz")["orders"]),"batch_size":128,
  "optimizer":"Adam","lr":.001,"betas":[.9,.999],"eps":1e-8,"weight_decay":0,
  "best_rule":"Highest validation accuracy, strict greater-than, initial epoch0 eligible; heldout labels do not enter fitting or model selection."})
 target=OUT/name; target.mkdir(parents=True,exist_ok=True); write_json(target/"config.json",cfg)
 d=np.load(OUT/"data.npz"); orders=np.load(OUT/"paired-orders.npz")
 images=torch.from_numpy(d["pixels"]).unsqueeze(1).float()
 if cfg["normalization"]=="unit": images=images/255.
 labels=torch.from_numpy(d["labels"]).long()
 trainix=d["train"]; validix=d["valid"]
 m=make_model(cfg["architecture"],cfg["seed"])
 opt=torch.optim.Adam(m.parameters(),lr=cfg["lr"],betas=tuple(cfg["betas"]),eps=cfg["eps"])
 t0=time.time(); step=0
 initial_valid,_=evaluate(m,images,labels,validix)
 best=initial_valid["accuracy"]; best_epoch=0
 checkpoint(target/"initial.pt",m,opt,0,0,cfg)
 checkpoint(target/"best.pt",m,opt,0,0,cfg)
 hist=[{"epoch":0,"step":0,"validation":initial_valid,"elapsed_seconds":time.time()-t0}]
 trace_loss=[]; trace_correct=[]; trace_size=[]
 for epoch in range(1,cfg["epochs"]+1):
  m.train(); losses=0.; correct=0; seen=0
  order=orders["orders"][epoch-1]
  codes=orders["augmentation"][epoch-1]
  for start in range(0,len(order),cfg["batch_size"]):
   pos=order[start:start+cfg["batch_size"]]; ix=trainix[pos]
   x=images[ix]
   batchcodes=codes[start:start+len(ix)]
   if cfg["augmentation"]: x=transform(x,batchcodes)
   y=labels[ix]
   opt.zero_grad(set_to_none=True)
   z=m(x); loss=F.cross_entropy(z,y)
   loss.backward()
   if step==0:
    arrays={"indices":ix,"input":x.numpy(),"labels":y.numpy(),"logits":z.detach().numpy(),
      "augmentation_codes":batchcodes,"loss":np.array(float(loss.detach()))}
    for n,p in m.named_parameters():
     arrays["parameter__"+n]=p.detach().numpy().copy()
     arrays["gradient__"+n]=p.grad.detach().numpy().copy()
    np.savez_compressed(target/"first-update.npz",**arrays)
   opt.step(); step+=1
   if step==1:
    checkpoint(target/"step1.pt",m,opt,0,1,cfg)
   v=float(loss.detach()); c=int((z.argmax(1)==y).sum())
   trace_loss.append(v); trace_correct.append(c); trace_size.append(len(ix))
   losses+=v*len(ix); correct+=c; seen+=len(ix)
  vm,_=evaluate(m,images,labels,validix)
  if vm["accuracy"]>best:
   best=vm["accuracy"]; best_epoch=epoch
   checkpoint(target/"best.pt",m,opt,epoch,step,cfg)
  h={"epoch":epoch,"step":step,"sampled_training":{"mean_loss":losses/seen,"accuracy":correct/seen,
    "meaning":"Each batch measured before its own update; augmentation applied only for cnn_aug."},
    "validation":vm,"best_epoch":best_epoch,"elapsed_seconds":time.time()-t0}
  hist.append(h); write_json(target/"history.json",hist)
  print(name,epoch,step,round(losses/seen,6),round(vm["accuracy"],6),"best",best_epoch,flush=True)
 checkpoint(target/"last.pt",m,opt,cfg["epochs"],step,cfg)
 np.savez_compressed(target/"training-trace.npz",loss=np.array(trace_loss),correct=np.array(trace_correct),batch_size=np.array(trace_size))
 result={"config":cfg,"parameters":sum(p.numel() for p in m.parameters()),"best_epoch":best_epoch,"last_epoch":cfg["epochs"],
   "updates":step,"training_seconds":time.time()-t0,"evaluations":{}}
 for tag in ["initial","best","last"]:
  model,cp=load_model(target/(tag+".pt")); evals={}
  for split in ["train","valid","public","private"]:
   met,arrays=evaluate(model,images,labels,d[split])
   np.savez_compressed(target/(tag+"-"+split+"-predictions.npz"),**arrays)
   evals[split]=met
  result["evaluations"][tag]={"epoch":cp["epoch"],"step":cp["step"],"splits":evals}
 write_json(target/"results.json",result)
 print("COMPLETE",name,json.dumps(result,ensure_ascii=False),flush=True)

def finish():
 results={n:json.loads((OUT/n/"results.json").read_text(encoding="utf-8")) for n in SETTINGS}
 candidates=[n for n in SETTINGS if SETTINGS[n]["architecture"]=="cnn"]
 selected=max(candidates,key=lambda n:results[n]["evaluations"]["best"]["splits"]["valid"]["accuracy"])
 summary={"models":results,"selected":selected,
  "selection":"Choose among CNN candidates using best validation accuracy; use dictionary order cnn_raw, cnn_unit, cnn_aug for any model-level tie.",
  "heldout":"Original FER2013 PublicTest/PrivateTest metrics evaluated after checkpoint selection.",
  "historical_original_TA_parameters":4631559}
 write_json(OUT/"summary.json",summary); print("SELECTED",selected,flush=True)
 return summary

def read_image_csv(path, labeled=False):
 ids=[]; ys=[]; xs=[]
 with Path(path).open(encoding="utf-8-sig",newline="") as f:
  reader=csv.DictReader(f)
  for row in reader:
   field=row.get("feature",row.get("pixels"))
   x=np.fromstring(field,sep=" ",dtype=np.float64)
   if len(x)!=2304: raise ValueError("Each row must contain 2304 grayscale values.")
   if np.any(x<0) or np.any(x>255): raise ValueError("Grayscale values must be in [0,255].")
   xs.append(x.reshape(48,48))
   if labeled: ys.append(int(row["label"]))
   else: ids.append(row["id"])
 return np.array(xs,dtype=np.float32),np.array(ys,dtype=np.int64) if labeled else ids

def predict(input_csv,output_csv,model_name=None,batch=256):
 summary=json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
 name=model_name or summary["selected"]
 model,cp=load_model(OUT/name/"best.pt")
 x,ids=read_image_csv(input_csv)
 images=torch.from_numpy(x).unsqueeze(1)
 if cp["setting"]["normalization"]=="unit": images=images/255.
 pred=[]
 with torch.no_grad():
  for start in range(0,len(ids),batch): pred.extend(model(images[start:start+batch]).argmax(1).tolist())
 Path(output_csv).parent.mkdir(parents=True,exist_ok=True)
 with Path(output_csv).open("w",encoding="utf-8",newline="") as f:
  w=csv.writer(f);w.writerow(["id","label"]);w.writerows(zip(ids,pred))
 print(json.dumps({"input":str(input_csv),"output":str(output_csv),"rows":len(ids),"selected":name}),flush=True)

if __name__=="__main__":
 torch.set_num_threads(4)
 parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest="command",required=True)
 p=sub.add_parser("prepare");p.add_argument("--source");p.add_argument("--epochs",type=int,default=20)
 p=sub.add_parser("train");p.add_argument("--model",choices=list(SETTINGS),required=True)
 sub.add_parser("finish")
 p=sub.add_parser("predict");p.add_argument("input");p.add_argument("output");p.add_argument("--model",choices=list(SETTINGS))
 args=parser.parse_args()
 if args.command=="prepare":prepare(args.source,args.epochs)
 elif args.command=="train":train(args.model)
 elif args.command=="finish":finish()
 else:predict(args.input,args.output,args.model)
