"""Keras lecture demos: fixed paired comparisons and readable saved results."""
import os
os.environ["KERAS_BACKEND"]="torch"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
from pathlib import Path
import argparse,json,time,platform
import numpy as np
import torch
import keras
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/keras-training-demos-2017"
OUT.mkdir(parents=True,exist_ok=True)
MNIST=ROOT/"sources/data/keras-mnist-2017/mnist.npz"
ENV={"python":platform.python_version(),"keras":keras.__version__,"torch":torch.__version__,"backend":keras.backend.backend(),"device":"CPU","threads":1}
def clean(obj):
 if isinstance(obj,dict):return {str(k):clean(v) for k,v in obj.items()}
 if isinstance(obj,(list,tuple)):return [clean(v) for v in obj]
 if isinstance(obj,np.ndarray):return clean(obj.tolist())
 if isinstance(obj,(np.floating,float)):return float(obj) if np.isfinite(obj) else None
 if isinstance(obj,np.integer):return int(obj)
 return obj
def write_json(p,obj):
 Path(p).write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def nparr(x):return keras.ops.convert_to_numpy(x)
def weights(model):return [np.array(nparr(v),copy=True) for v in model.trainable_variables]
def put_weights(model,values):
 for v,a in zip(model.trainable_variables,values):v.assign(a)
def save_weights(arrays,prefix,model):
 for i,w in enumerate(weights(model)):arrays[prefix+f"_p{i}"]=w
def build_model(cfg):
 keras.backend.clear_session()
 seed=cfg["seed"];keras.utils.set_random_seed(seed)
 layers=[keras.Input(shape=(cfg["input_dim"],))]
 for i,width in enumerate(cfg["hidden"]):
  layers.append(keras.layers.Dense(width,activation=cfg["activation"],name=f"hidden_{i+1}",kernel_initializer=keras.initializers.GlorotUniform(seed=seed*100+i),bias_initializer="zeros"))
  if cfg.get("dropout",0):
   layers.append(keras.layers.Dropout(cfg["dropout"],seed=seed*1000+i,name=f"drop_{i+1}"))
 layers.append(keras.layers.Dense(cfg["classes"],activation="softmax",name="classes",kernel_initializer=keras.initializers.GlorotUniform(seed=seed*100+len(cfg["hidden"])),bias_initializer="zeros"))
 model=keras.Sequential(layers,name=cfg["id"].replace("-","_"))
 opt=keras.optimizers.SGD(learning_rate=cfg["learning_rate"]) if cfg["optimizer"]=="SGD" else keras.optimizers.Adam(learning_rate=cfg["learning_rate"],beta_1=.9,beta_2=.999,epsilon=1e-7)
 lf=keras.losses.MeanSquaredError() if cfg["loss"]=="mse" else keras.losses.CategoricalCrossentropy()
 model.compile(optimizer=opt,loss=lf,metrics=["accuracy"],jit_compile=False)
 return model,lf
def first_update(model,lf,x,y,arrays):
 for v in model.trainable_variables:
  if v.value.grad is not None:v.value.grad.zero_()
 h=torch.as_tensor(x,dtype=torch.float32);arrays["first_x"]=x.copy();arrays["first_y"]=y.copy()
 di=0;dropi=0
 for layer in model.layers:
  if isinstance(layer,keras.layers.Dense):
   arrays[f"first_dense_{di}_input"]=h.detach().numpy().copy()
   z=h@layer.kernel.value+layer.bias.value
   arrays[f"first_dense_{di}_preactivation"]=z.detach().numpy().copy()
   h=layer(h,training=True)
   arrays[f"first_dense_{di}_output"]=h.detach().numpy().copy();di+=1
  else:
   old=h;h=layer(h,training=True)
   arrays[f"first_drop_{dropi}_input"]=old.detach().numpy().copy()
   arrays[f"first_drop_{dropi}_output"]=h.detach().numpy().copy();dropi+=1
 loss=lf(torch.as_tensor(y,dtype=torch.float32),h)
 arrays["first_probabilities"]=h.detach().numpy().copy()
 value=float(loss.detach());acc=float((h.argmax(-1)==torch.as_tensor(y.argmax(-1))).float().mean())
 loss.backward()
 gradients=[]
 for i,v in enumerate(model.trainable_variables):
  g=v.value.grad.detach().clone();gradients.append(g);arrays[f"first_grad_p{i}"]=g.numpy().copy()
 norm=float(np.sqrt(sum(np.sum(g.numpy().astype("float64")**2) for g in gradients)))
 with torch.no_grad():model.optimizer.apply_gradients(zip(gradients,model.trainable_variables))
 save_weights(arrays,"first_after",model)
 for i,v in enumerate(model.optimizer.variables):arrays[f"first_optimizer_{i}"]=np.array(nparr(v),copy=True)
 return {"loss":value,"accuracy":acc,"gradient_norm":norm,"optimizer_variable_paths":[v.path for v in model.optimizer.variables]}
def infer(model,x,batch=500):
 output=[]
 with torch.no_grad():
  for start in range(0,len(x),batch):
   h=torch.as_tensor(x[start:start+batch],dtype=torch.float32)
   for layer in model.layers[:-1]:h=layer(h,training=False)
   last=model.layers[-1];z=h@last.kernel.value+last.bias.value
   output.append(z.detach().numpy().copy())
 return np.concatenate(output)
def metrics(logits,y):
 if not np.isfinite(logits).all():
  return {"status":"nonfinite","ce":None,"mse":None,"accuracy":None,"correct":None,"n":len(y)}
 z=logits.astype("float64");z-=z.max(1,keepdims=True);logp=z-np.log(np.exp(z).sum(1,keepdims=True));p=np.exp(logp);target=y.argmax(1);pred=p.argmax(1)
 return {"status":"finite","ce":float(-logp[np.arange(len(y)),target].mean()),"mse":float(((p-y)**2).mean()),"accuracy":float((pred==target).mean()),"correct":int((pred==target).sum()),"n":len(y)}
class BatchTrace(keras.callbacks.Callback):
 def __init__(self,epoch,records):
  super().__init__();self.epoch=epoch;self.records=records;self.nonfinite=False;self.batches=0
 def on_train_batch_end(self,batch,logs=None):
  self.batches+=1
  d={"epoch":self.epoch,"batch":batch,"iteration":int(nparr(self.model.optimizer.iterations)),**{k:float(v) for k,v in (logs or {}).items()}}
  self.records.append(d)
  if not np.isfinite(d.get("loss",np.nan)):
   self.nonfinite=True;self.model.stop_training=True
def load_mnist():
 with np.load(MNIST) as d:xt=d["x_train"];yt=d["y_train"];xe=d["x_test"];ye=d["y_test"]
 ti=np.arange(10000,dtype=np.int32);vi=np.arange(50000,60000,dtype=np.int32)
 data={"train_x":xt[ti].reshape(-1,784).astype("float32")/255.,"validation_x":xt[vi].reshape(-1,784).astype("float32")/255.,"test_x":xe.reshape(-1,784).astype("float32")/255.,
       "train_y":np.eye(10,dtype="float32")[yt[ti]],"validation_y":np.eye(10,dtype="float32")[yt[vi]],"test_y":np.eye(10,dtype="float32")[ye]}
 data["noise"]=np.random.default_rng(20261115).normal(size=data["test_x"].shape).astype("float32")
 np.savez_compressed(OUT/"mnist-inputs.npz",train_indices=ti,validation_indices=vi,test_indices=np.arange(len(xe),dtype=np.int32),noise=data["noise"])
 return data
def fizz_data():
 def enc(nums):return ((nums[:,None]>>np.arange(10))&1).astype("float32")
 def target(nums):return np.where(nums%15==0,3,np.where(nums%5==0,2,np.where(nums%3==0,1,0)))
 train=np.arange(101,1001,dtype=np.int32);test=np.arange(1,101,dtype=np.int32);extension=np.arange(1001,1024,dtype=np.int32)
 d={"train_x":enc(train),"train_y":np.eye(4,dtype="float32")[target(train)],"test_x":enc(test),"test_y":np.eye(4,dtype="float32")[target(test)],
    "extension_x":enc(extension),"extension_y":np.eye(4,dtype="float32")[target(extension)]}
 np.savez(OUT/"fizz-inputs.npz",train_numbers=train,test_numbers=test,extension_numbers=extension,**d)
 return d
def train_one(cfg,data,outdir=OUT):
 print("START",cfg["id"],flush=True);started=time.perf_counter()
 model,lf=build_model(cfg);arrays={};save_weights(arrays,"initial",model)
 x=data["train_x"]*(255. if cfg.get("raw",False) else 1.)
 y=data["train_y"]
 initial_metrics=metrics(infer(model,x),y)
 rng=np.random.default_rng(cfg["seed"]+701);orders=[];history=[];batch_records=[];first=None;best_value=float("inf");best_epoch=None;best_weights=None;status="completed"
 source_epochs=cfg["epochs"]
 for epoch in range(1,source_epochs+1):
  ep_start=time.perf_counter();order=rng.permutation(len(x)).astype(np.int32);orders.append(order)
  callback=BatchTrace(epoch,batch_records);offset=0
  if epoch==1:
   b=min(cfg["batch_size"],len(x));first=first_update(model,lf,x[order[:b]],y[order[:b]],arrays);offset=b
   batch_records.append({"epoch":1,"batch":-1,"iteration":1,"loss":first["loss"],"accuracy":first["accuracy"],"kind":"explicit_first_update"})
  if offset<len(x):
   h=model.fit(x[order[offset:]],y[order[offset:]],batch_size=cfg["batch_size"],epochs=1,shuffle=False,verbose=0,callbacks=[callback])
   online_loss=float(h.history["loss"][-1]);online_acc=float(h.history["accuracy"][-1])
   if offset:
    rest_seen=min(len(x)-offset,callback.batches*cfg["batch_size"])
    online_loss=(first["loss"]*offset+online_loss*rest_seen)/(offset+rest_seen)
    online_acc=(first["accuracy"]*offset+online_acc*rest_seen)/(offset+rest_seen)
  else:online_loss=first["loss"];online_acc=first["accuracy"]
  train_logits=infer(model,x);tr=metrics(train_logits,y)
  row={"epoch":epoch,"examples_processed":offset+min(len(x)-offset,callback.batches*cfg["batch_size"]),"updates":int(nparr(model.optimizer.iterations)),"online_loss":online_loss,"online_accuracy":online_acc,"train":tr,"seconds":time.perf_counter()-ep_start}
  if "validation_x" in data:
   vx=data["validation_x"]*(255. if cfg.get("raw",False) else 1.)
   vl=metrics(infer(model,vx),data["validation_y"]);row["validation"]=vl
   if vl["ce"] is not None and vl["ce"]<best_value:
    best_value=vl["ce"];best_epoch=epoch;best_weights=weights(model)
  save_weights(arrays,f"epoch_{epoch:03d}",model);history.append(row)
  print("EPOCH",cfg["id"],epoch,clean({"train_ce":tr["ce"],"train_acc":tr["accuracy"],"validation":row.get("validation"),"updates":row["updates"],"seconds":row["seconds"]}),flush=True)
  if callback.nonfinite or tr["status"]=="nonfinite":
   status="nonfinite_training";break
 arrays["epoch_orders"]=np.stack(orders);arrays["batch_iterations"]=np.array([r["iteration"] for r in batch_records],dtype=np.int32)
 arrays["batch_running_loss"]=np.array([r["loss"] for r in batch_records],dtype=np.float64)
 arrays["batch_running_accuracy"]=np.array([r["accuracy"] for r in batch_records],dtype=np.float64)
 final_weights=weights(model);save_weights(arrays,"final",model);evaluations={}
 for name in ["train","validation","test","extension"]:
  if name+"_x" in data:
   xx=data[name+"_x"]*(255. if cfg.get("raw",False) else 1.)
   logits=infer(model,xx);arrays["final_"+name+"_logits"]=logits;evaluations["final_"+name]=metrics(logits,data[name+"_y"])
 if best_weights is not None:
  put_weights(model,best_weights);save_weights(arrays,"selected",model)
  for name in ["train","validation","test"]:
   xx=data[name+"_x"]*(255. if cfg.get("raw",False) else 1.)
   logits=infer(model,xx);arrays["selected_"+name+"_logits"]=logits;evaluations["selected_"+name]=metrics(logits,data[name+"_y"])
  put_weights(model,final_weights)
 noise_evals={}
 if "noise" in data and not cfg.get("raw",False):
  for sigma in [.25,.5,1.]:
   logits=infer(model,data["test_x"]+sigma*data["noise"]);key=str(sigma)
   arrays["noise_"+key+"_logits"]=logits;noise_evals[key]=metrics(logits,data["test_y"])
 if cfg.get("dropout",0) and status=="completed":
  tx=torch.as_tensor(x[:500],dtype=torch.float32);drop_predictions=[]
  with torch.no_grad():
   for _ in range(5):drop_predictions.append(nparr(model(tx,training=True)))
  arrays["dropout_training_probabilities"]=np.stack(drop_predictions)
  arrays["dropout_inference_probabilities"]=nparr(model(tx,training=False))
 model_file=None
 if status=="completed":
  model_file=cfg["id"]+".keras";model.save(outdir/model_file)
 np.savez_compressed(outdir/(cfg["id"]+".npz"),**arrays)
 result={"config":cfg,"environment":ENV,"status":status,"parameter_count":model.count_params(),"trainable_variables":[{"path":v.path,"shape":list(v.shape)} for v in model.trainable_variables],"initial":initial_metrics,"first_step":first,
         "history":history,"updates":int(nparr(model.optimizer.iterations)),"completed_epochs":sum(r["examples_processed"]==len(x) for r in history),"observed_epoch_records":len(history),"selection":{"criterion":"minimum clean validation cross-entropy; earliest exact tie","epoch":best_epoch,"value":best_value if best_weights is not None else None} if "validation_x" in data else {"criterion":"fixed 100 epochs; held-out 1–100 used only after training"},
         "evaluations":evaluations,"noise_evaluations":noise_evals,"seconds":time.perf_counter()-started,"array_file":str((outdir/(cfg["id"]+".npz")).relative_to(ROOT)).replace("\\","/"),"model_file":str((outdir/model_file).relative_to(ROOT)).replace("\\","/") if model_file else None}
 write_json(outdir/(cfg["id"]+".json"),result)
 print("FINISHED",cfg["id"],json.dumps(clean({"status":status,"updates":result["updates"],"test":evaluations["final_test"],"seconds":result["seconds"]})),flush=True)
 return result
def mnist_configs():
 base={"input_dim":784,"classes":10,"hidden":[689]*3,"activation":"sigmoid","loss":"mse","optimizer":"SGD","learning_rate":.1,"batch_size":100,"epochs":20,"dropout":0.,"seed":17}
 cases=[
 ("sigmoid633-mse",{"hidden":[633]*3}),
 ("sigmoid689-mse",{}),
 ("sigmoid689-d13-mse",{"hidden":[689]*13}),
 ("sigmoid689-ce",{"loss":"ce"}),
 ("sigmoid689-ce-b10000",{"loss":"ce","batch_size":10000}),
 ("sigmoid689-ce-b1",{"loss":"ce","batch_size":1,"epochs":1,"budget_note":"影片中途停止；本次預先固定完整一輪 10,000 次更新，另列時間及更新數"}),
 ("sigmoid689-d13-ce",{"hidden":[689]*13,"loss":"ce"}),
 ("relu689-d13-ce",{"hidden":[689]*13,"loss":"ce","activation":"relu"}),
 ("relu689-d13-raw",{"hidden":[689]*13,"loss":"ce","activation":"relu","raw":True}),
 ("relu689-sgd",{"loss":"ce","activation":"relu"}),
 ("relu689-adam",{"loss":"ce","activation":"relu","optimizer":"Adam","learning_rate":.001}),
 ("relu689-adam-drop07",{"loss":"ce","activation":"relu","optimizer":"Adam","learning_rate":.001,"dropout":.7})]
 configs=[{**base,**change,"id":name+"-s17"} for name,change in cases]
 repeated={"sigmoid689-mse","sigmoid689-ce","relu689-sgd","relu689-adam","relu689-adam-drop07"}
 for seed in [31,59]:
  for name,change in cases:
   if name in repeated:configs.append({**base,**change,"seed":seed,"id":name+f"-s{seed}"})
 return configs
def fizz_configs():
 return [{"id":f"fizz-h{h}-s{s}","input_dim":10,"classes":4,"hidden":[h],"activation":"relu","loss":"ce","optimizer":"Adam","learning_rate":.001,"batch_size":20,"epochs":100,"dropout":0.,"seed":s} for s in [17,31,59] for h in [100,1000]]
def run(task):
 cfgs=mnist_configs() if task=="mnist" else fizz_configs()
 data=load_mnist() if task=="mnist" else fizz_data()
 manifest={"task":task,"environment":ENV,"mnist_source":str(MNIST.relative_to(ROOT)).replace("\\","/"),"video_settings":{"mnist":"first 10000 training examples; 3 hidden layers and optional 10 additional; fixed 20 epochs except interrupted batch=1 case","fizz":"101–1000 inclusive train, 1–100 inclusive test, width100/1000, batch20,100epochs; 1001–1023 additional held-out extension"},"runs":[]}
 write_json(OUT/(task+"-plan.json"),{"configs":cfgs,**manifest})
 for cfg in cfgs:
  res=train_one(cfg,data);manifest["runs"].append(res);write_json(OUT/(task+"-results.json"),manifest)
 print("ALL_FINISHED",task,sum(r["updates"] for r in manifest["runs"]),flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--task",choices=["mnist","fizz"],required=True);args=p.parse_args();run(args.task)
