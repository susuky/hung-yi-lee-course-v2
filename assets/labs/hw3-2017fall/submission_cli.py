"""The original one-argument train / two-argument test interface, using this lesson's CNN."""
from pathlib import Path
import argparse,csv,json,time
import numpy as np
import torch
from torch.nn import functional as F
from face_lab import LAB,CNN,load_model,read_image_csv,metrics

DEFAULT_MODEL=LAB/"submission/model.pt"

def predict(input_csv,output_csv,model_path=DEFAULT_MODEL,batch=256):
 model,cp=load_model(model_path)
 pixels,ids=read_image_csv(input_csv)
 x=torch.from_numpy(pixels).unsqueeze(1)
 if cp["setting"]["normalization"]=="unit":x=x/255.
 values=[]
 t0=time.perf_counter()
 with torch.no_grad():
  for start in range(0,len(ids),batch):
   values.extend(model(x[start:start+batch]).argmax(1).tolist())
 out=Path(output_csv);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open("w",encoding="utf-8",newline="") as f:
  writer=csv.writer(f);writer.writerow(["id","label"]);writer.writerows(zip(ids,values))
 rec={"rows":len(ids),"checkpoint":str(model_path),"epoch":cp["epoch"],"seconds":time.perf_counter()-t0}
 print(json.dumps(rec),flush=True)
 return rec

def train(input_csv,model_path=DEFAULT_MODEL,epochs=20):
 pixels,y=read_image_csv(input_csv,labeled=True)
 if not np.all((0<=y)&(y<7)):raise ValueError("Labels must be integers from 0 through 6.")
 rng=np.random.default_rng(2717);va=[]
 for c in range(7):
  ix=np.flatnonzero(y==c);rng.shuffle(ix)
  va.extend(ix[:int(round(.1*len(ix)))].tolist())
 valid=np.array(sorted(va),dtype=np.int64);trainix=np.setdiff1d(np.arange(len(y)),valid)
 if len(valid)==0 or len(trainix)==0:raise ValueError("Provide enough examples for a train/validation split.")
 x=torch.from_numpy(pixels).unsqueeze(1)/255.;labels=torch.from_numpy(y).long()
 torch.manual_seed(17);model=CNN();opt=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8)
 out=Path(model_path);out.parent.mkdir(parents=True,exist_ok=True)
 setting={"architecture":"cnn","normalization":"unit","augmentation":False,"name":"csv-trained-cnn",
          "seed":17,"epochs":epochs,"batch_size":128}
 def evaluate():
  model.eval()
  with torch.no_grad():
   z=np.concatenate([model(x[valid[a:a+256]]).numpy() for a in range(0,len(valid),256)])
  return metrics(z,y[valid])[0]
 def save(epoch,step):
  torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch,"step":step,"setting":setting},out)
 m=evaluate();best=m["accuracy"];best_epoch=0;history=[{"epoch":0,"validation":m}];save(0,0)
 order_rng=np.random.default_rng(1717);step=0
 for epoch in range(1,epochs+1):
  model.train();order=order_rng.permutation(len(trainix));total=0.;seen=0
  for start in range(0,len(order),128):
   ix=trainix[order[start:start+128]];opt.zero_grad(set_to_none=True)
   loss=F.cross_entropy(model(x[ix]),labels[ix]);loss.backward();opt.step();step+=1
   total+=float(loss.detach())*len(ix);seen+=len(ix)
  m=evaluate()
  if m["accuracy"]>best:best=m["accuracy"];best_epoch=epoch;save(epoch,step)
  history.append({"epoch":epoch,"training_mean_loss":total/seen,"validation":m,"best_epoch":best_epoch})
  print("epoch",epoch,"validation",m["accuracy"],"best",best_epoch,flush=True)
 rec={"input":str(input_csv),"output":str(out),"rows":len(y),"train_indices":trainix.tolist(),"validation_indices":valid.tolist(),
      "setting":setting,"history":history,"best_epoch":best_epoch,
      "selection":"maximum validation accuracy; strict improvement; epoch0 eligible"}
 out.with_suffix(".training.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 return rec

if __name__=="__main__":
 torch.set_num_threads(4)
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
 a=sub.add_parser("train");a.add_argument("input");a.add_argument("--model",type=Path,default=DEFAULT_MODEL);a.add_argument("--epochs",type=int,default=20)
 a=sub.add_parser("predict");a.add_argument("input");a.add_argument("output");a.add_argument("--model",type=Path,default=DEFAULT_MODEL)
 a=p.parse_args()
 if a.command=="train":train(a.input,a.model,a.epochs)
 else:predict(a.input,a.output,a.model)
