"""Two prespecified follow-ups and small numerical mechanisms for the 2017 Keras demos."""
import os
os.environ["KERAS_BACKEND"]="torch"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import json,sys
from pathlib import Path
import numpy as np
import torch
import keras
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keras_training_demos2017 as m
torch.set_num_threads(1)
OUT=m.OUT/"followup";OUT.mkdir(exist_ok=True)
def data():
 with np.load(m.MNIST) as d:
  xt=d["x_train"];yt=d["y_train"];xe=d["x_test"];ye=d["y_test"]
 return {"train_x":xt[:10000].reshape(-1,784).astype("float32")/255.,"train_y":np.eye(10,dtype="float32")[yt[:10000]],
 "validation_x":xt[50000:].reshape(-1,784).astype("float32")/255.,"validation_y":np.eye(10,dtype="float32")[yt[50000:]],
 "test_x":xe.reshape(-1,784).astype("float32")/255.,"test_y":np.eye(10,dtype="float32")[ye]}
def mechanisms():
 C=10;ys=np.eye(C)[0];u=np.ones(C)/C;J=np.diag(u)-np.outer(u,u)
 g=u-ys;gm=2/C*J@g
 scores=np.linspace(-10,10,201);curve=[]
 for s in scores:
  z=np.zeros(C);z[0]=s;z-=z.max();p=np.exp(z)/np.exp(z).sum()
  a=p-ys;b=2/C*(np.diag(p)-np.outer(p,p))@a
  curve.append([s,p[0],-np.log(p[0]),np.mean((p-ys)**2),a[0],b[0],np.linalg.norm(a),np.linalg.norm(b)])
 z=np.array([-.7,.1,1.2,-.2,.8,-.4,.3,-1.,.2,.5]);p=np.exp(z-z.max());p/=p.sum()
 def loss(q,which):
  pp=np.exp(q-q.max());pp/=pp.sum()
  return -np.log(pp[0]) if which=="ce" else np.mean((pp-ys)**2)
 fd={}
 for which in ["ce","mse"]:
  analytical=p-ys if which=="ce" else 2/C*(np.diag(p)-np.outer(p,p))@(p-ys)
  numerical=[]
  for i in range(C):
   q1=z.copy();q2=z.copy();q1[i]+=1e-5;q2[i]-=1e-5;numerical.append((loss(q1,which)-loss(q2,which))/(2e-5))
  fd[which]={"analytic":analytical.tolist(),"central_difference":numerical,"max_abs":float(np.max(np.abs(analytical-numerical)))}
 q=.3;a=np.array([2.,1.]);w=np.array([1.,-1.5]);bias=.2
 masks=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=float)
 mass=np.prod(np.where(masks==1,q,1-q),axis=1);dropped=masks*a/q
 logit=dropped@w+bias;prob=1/(1+np.exp(-logit))
 drop={"p":.7,"keep":q,"activation":a.tolist(),"weights":w.tolist(),"bias":bias,"masks":masks.tolist(),"mass":mass.tolist(),"dropped":dropped.tolist(),"logits":logit.tolist(),"probabilities":prob.tolist(),"mean_activation":(mass@dropped).tolist(),"variance":(mass@(dropped-a)**2).tolist(),"mean_logit":float(mass@logit),"mean_probability":float(mass@prob),"inference_logit":float(a@w+bias),"inference_probability":float(1/(1+np.exp(-(a@w+bias))))}
 layer=keras.layers.Dropout(.7,seed=417);layer.trainable=False
 observed=keras.ops.convert_to_numpy(layer(np.ones((40,5),dtype="float32"),training=True));evaluation=keras.ops.convert_to_numpy(layer(np.ones((40,5),dtype="float32"),training=False))
 drop["keras_training_distinct_values"]=np.unique(observed).tolist();drop["keras_kept"]=int((observed!=0).sum());drop["keras_count"]=observed.size;drop["keras_evaluation_distinct_values"]=np.unique(evaluation).tolist()
 x=np.array([[.2,.4],[.6,.1]],dtype=float);W=np.array([[.5,-.3,.2],[-.4,.1,.8]],dtype=float);bb=np.array([.1,-.2,.3]);target=np.array([[.5,-.2,.6],[.2,.4,.1]])
 def tiny(xx,ww):
  zz=xx@ww+bb;g=(zz-target)/len(xx);return zz,xx.T@g
 zz,g=tiny(x,W);zr,gr=tiny(255*x,W/255);eta=.001
 after=x@(W-eta*g)+bb;ar=255*x@(W/255-eta*gr)+bb
 scaling={"x":x.tolist(),"W":W.tolist(),"bias":bb.tolist(),"target":target.tolist(),"z":zz.tolist(),"raw_z":zr.tolist(),"gradient":g.tolist(),"raw_gradient":gr.tolist(),"forward_maxdiff":float(np.max(np.abs(zz-zr))),"gradient_ratio":255,"first_layer_function_step_ratio":255**2,"eta":eta,"after":after.tolist(),"raw_after":ar.tolist()}
 collision={"numbers":[1,1025],"bits":(((np.array([1,1025])[:,None]>>np.arange(10))&1)).tolist(),"labels":["1","Buzz"]}
 np.savez(OUT/"mechanisms.npz",loss_curve=np.array(curve),uniform_p=u,uniform_ce_gradient=g if False else u-ys,uniform_mse_gradient=gm,dropout_training=observed,dropout_inference=evaluation)
 obj={"environment":m.ENV,"uniform":{"p":u.tolist(),"ce_gradient":(u-ys).tolist(),"mean_mse_gradient":gm.tolist(),"ratio_mse_to_ce":.02},"finite_difference":fd,"dropout":drop,"input_scaling":scaling,"fizz_collision":collision}
 m.write_json(OUT/"mechanisms.json",obj);print("MECHANISMS",json.dumps({"fd":{k:v["max_abs"] for k,v in fd.items()},"dropout":drop["mean_probability"],"inference":drop["inference_probability"]}),flush=True)
 return obj
def budget20(d):
 cfg={**m.mnist_configs()[3],"id":"sigmoid689-ce-b100-budget20-s17","epochs":None,"budget":"20 updates; first 2000 of the same seed-718 epoch permutation; evaluated on all original splits"}
 model,lf=m.build_model(cfg);arrays={};m.save_weights(arrays,"initial",model)
 order=np.random.default_rng(718).permutation(10000).astype(np.int32);arrays["full_first_order"]=order;hist=[]
 for step in range(20):
  ix=order[100*step:100*(step+1)];x=d["train_x"][ix];y=d["train_y"][ix]
  m.save_weights(arrays,f"step_{step:03d}_before",model)
  for v in model.trainable_variables:
   if v.value.grad is not None:v.value.grad.zero_()
  p=model(torch.as_tensor(x),training=True);loss=lf(torch.as_tensor(y),p);loss.backward()
  gs=[]
  for k,v in enumerate(model.trainable_variables):
   g=v.value.grad.detach().clone();arrays[f"step_{step:03d}_gradient_p{k}"]=g.numpy().copy();gs.append(g)
  with torch.no_grad():model.optimizer.apply_gradients(zip(gs,model.trainable_variables))
  hist.append({"step":step+1,"online_loss":float(loss.detach()),"examples_seen":100*(step+1)})
 m.save_weights(arrays,"final",model);evals={}
 for split in ["train","validation","test"]:
  z=m.infer(model,d[split+"_x"]);arrays["final_"+split+"_logits"]=z;evals[split]=m.metrics(z,d[split+"_y"])
 np.savez_compressed(OUT/(cfg["id"]+".npz"),**arrays);model.save(OUT/(cfg["id"]+".keras"))
 result={"config":cfg,"environment":m.ENV,"updates":int(m.nparr(model.optimizer.iterations)),"history":hist,"evaluations":evals,"parameter_count":model.count_params(),"array_file":str((OUT/(cfg["id"]+".npz")).relative_to(m.ROOT)).replace("\\","/")}
 m.write_json(OUT/(cfg["id"]+".json"),result);print("BUDGET20",json.dumps(result["evaluations"]),flush=True);return result
if __name__=="__main__":
 spec={"purpose":"separate loss gradient scale from objective choice, and updates from epochs","extra_training_configs":[{"id":"sigmoid689-mse-lr5-s17","epochs":20,"batch":100,"updates":2000},{"id":"sigmoid689-ce-b100-budget20-s17","updates":20}],"set_before_observing_followup_results":True}
 m.write_json(OUT/"plan.json",spec);mech=mechanisms();d=data()
 cfg={**m.mnist_configs()[1],"id":"sigmoid689-mse-lr5-s17","learning_rate":5.0,"purpose":"50 times lr matching mean-MSE vs CE gradient at exactly uniform ten-class probabilities"}
 a=m.train_one(cfg,d,OUT);b=budget20(d)
 m.write_json(OUT/"results.json",{"environment":m.ENV,"runs":[a,b],"updates":a["updates"]+b["updates"],"mechanisms":"experiments/output/keras-training-demos-2017/followup/mechanisms.json"})
 print("FOLLOWUP_FINISHED",a["updates"]+b["updates"],flush=True)
