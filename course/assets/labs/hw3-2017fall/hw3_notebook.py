"""Small saved-weight experiments used by the HW3 Notebook."""
import numpy as np,torch
from torch.nn import functional as F
from face_lab import OUT,load_model,metrics

def get_model(name="cnn_unit",checkpoint="best"):
 model,meta=load_model(OUT/name/(checkpoint+".pt"))
 def forward(unit,features=False):
  x=unit*255. if meta["setting"]["normalization"]=="raw" else unit
  return model(x,features=True) if features else model(x)
 return model,meta,forward

def evaluate_saved(name,checkpoint,split,batch=256):
 data=np.load(OUT/"data.npz");ix=data[split];pixels=data["pixels"]
 _,meta,forward=get_model(name,checkpoint);zz=[]
 with torch.no_grad():
  for start in range(0,len(ix),batch):
   x=torch.from_numpy(pixels[ix[start:start+batch]].astype(np.float32)/255.).unsqueeze(1)
   zz.append(forward(x).numpy())
 logits=np.concatenate(zz)
 result,p,pred=metrics(logits,data["labels"][ix])
 return {"model":name,"checkpoint":checkpoint,"epoch":meta["epoch"],"split":split,**result},logits,p,pred

def inspect_image(name,checkpoint,row,threshold=.5,occlusion_size=8,target_class=None):
 data=np.load(OUT/"data.npz")
 _,meta,forward=get_model(name,checkpoint)
 pixels=data["pixels"][row];x=torch.from_numpy(pixels.astype(np.float32)/255.).reshape(1,1,48,48).requires_grad_(True)
 z,features=forward(x,True);p=z.softmax(-1);pred=int(p.argmax())
 c=pred if target_class is None else int(target_class)
 targets=[z[0,c],p[0,c],F.log_softmax(z,dim=-1)[0,c]]
 grads=np.array([torch.autograd.grad(t,x,retain_graph=True)[0].detach().numpy()[0,0] for t in targets])
 a=np.abs(grads);lo=a.min((1,2),keepdims=True);span=a.max((1,2),keepdims=True)-lo
 heat=np.divide(a-lo,span,out=np.zeros_like(a),where=span>0)
 masked=x.detach().clone();mask=heat[1]<threshold
 masked[0,0][torch.from_numpy(mask)]=x.detach().mean()
 with torch.no_grad():masked_prob=forward(masked).softmax(-1).numpy()[0]
 positions=list(range(0,48,occlusion_size));occ=[]
 with torch.no_grad():
  for r in positions:
   values=[]
   for col in positions:
    altered=x.detach().clone();altered[:,:,r:r+occlusion_size,col:col+occlusion_size]=x.detach().mean()
    values.append(float(z[0,c].detach())-float(forward(altered)[0,c]))
   occ.append(values)
 result={"model":name,"checkpoint":checkpoint,"epoch":meta["epoch"],"row":int(row),"true":int(data["labels"][row]),
   "predicted":pred,"target_class":c,"logits":z.detach().numpy()[0].tolist(),"probability":p.detach().numpy()[0].tolist(),
   "threshold":threshold,"masked_pixels":int(mask.sum()),"mask_probability":masked_prob.tolist(),
   "occlusion_size":occlusion_size,"gradient_max_abs":[float(np.abs(g).max()) for g in grads],
   "prob_logprob_heat_max_difference":float(np.abs(heat[1]-heat[2]).max())}
 arrays={"pixels":pixels,"gradient_unit":grads,"gradient_raw":grads/255,"heat":heat,
   "masked":masked.numpy()[0,0],"occlusion":np.array(occ),
   "conv1":features["conv1"].detach().numpy()[0],"conv2":features["conv2"].detach().numpy()[0]}
 return result,arrays

def filter_ascent(name,checkpoint,layer,k,steps=200,lr=.04,seed=3117):
 _,meta,forward=get_model(name,checkpoint)
 rng=np.random.default_rng(seed)
 noise={key:.5+.1*(rng.random((count,1,48,48),dtype=np.float32)-.5) for key,count in [("conv1",8),("conv2",16)]}
 x=torch.from_numpy(noise[layer][k:k+1].copy()).requires_grad_(True)
 snap_steps=sorted({0,steps}|{n for n in [1,10,50,100,200] if n<=steps})
 trace=[];snap=[];rms_trace=[]
 for step in range(steps+1):
  _,features=forward(x,True);target=features[layer][0,k].mean();trace.append(float(target.detach()))
  if step in snap_steps:snap.append(x.detach().numpy()[0,0].copy())
  if step==steps:break
  grad=torch.autograd.grad(target,x)[0];rms=(grad.square().mean()).sqrt();rms_trace.append(float(rms))
  with torch.no_grad():x=(x+lr*grad/(rms+1e-5)).clamp(0,1)
  x=x.requires_grad_(True)
 result={"model":name,"checkpoint":checkpoint,"epoch":meta["epoch"],"layer":layer,"filter":k,"steps":steps,"lr":lr,"seed":seed,
  "objective":"mean selected ReLU feature before pooling","snapshot_steps":snap_steps,"objective_trace":trace,"rms_trace":rms_trace}
 return result,np.array(snap),features[layer][0,k].detach().numpy()

def class_ascent(name,checkpoint,c,steps=100,lr=.04,seed=4117):
 _,meta,forward=get_model(name,checkpoint)
 rng=np.random.default_rng(seed)
 noise=np.array([.5+.1*(rng.random((1,1,48,48),dtype=np.float32)-.5) for _ in range(7)])
 x=torch.from_numpy(noise[c].copy()).requires_grad_(True);trace=[]
 for step in range(steps+1):
  target=forward(x)[0,c];trace.append(float(target.detach()))
  if step==steps:break
  grad=torch.autograd.grad(target,x)[0];rms=grad.square().mean().sqrt()
  with torch.no_grad():x=(x+lr*grad/(rms+1e-5)).clamp(0,1)
  x=x.requires_grad_(True)
 result={"model":name,"checkpoint":checkpoint,"epoch":meta["epoch"],"class":c,"steps":steps,"lr":lr,
   "objective":"class logit","initial_logit":trace[0],"final_logit":trace[-1],"trace":trace}
 return result,x.detach().numpy()[0,0]

def fgsm(name,checkpoint,split="private",count=256,eps_gray=4):
 data=np.load(OUT/"data.npz");ix=data[split][:count]
 _,meta,forward=get_model(name,checkpoint)
 x=torch.from_numpy(data["pixels"][ix].astype(np.float32)/255.).unsqueeze(1).requires_grad_(True)
 y=torch.from_numpy(data["labels"][ix]).long();z=forward(x);loss=F.cross_entropy(z,y)
 gradient=torch.autograd.grad(loss,x)[0]
 adv=(x.detach()+(eps_gray/255)*gradient.sign()).clamp(0,1)
 rng=np.random.default_rng(5117);signs=rng.choice([-1.,1.],size=tuple(x.shape)).astype(np.float32)
 random=(x.detach()+(eps_gray/255)*torch.from_numpy(signs)).clamp(0,1)
 with torch.no_grad():za=forward(adv);zr=forward(random)
 clean,_,pc=metrics(z.detach().numpy(),y.numpy());attacked,_,pa=metrics(za.numpy(),y.numpy());control,_,pr=metrics(zr.numpy(),y.numpy())
 result={"model":name,"checkpoint":checkpoint,"epoch":meta["epoch"],"split":split,"count":len(ix),"eps_gray":eps_gray,
  "clean":clean,"fgsm":attacked,"random_sign":control,"changed_predictions":int((pc!=pa).sum()),
  "clean_correct_now_wrong":int(((pc==y.numpy())&(pa!=y.numpy())).sum()),
  "random_seed":5117,"target":"batch mean true-class CE"}
 arrays={"indices":ix,"truth":y.numpy(),"clean":x.detach().numpy()[:,0],"adversarial":adv.numpy()[:,0],
  "random":random.numpy()[:,0],"gradient":gradient.numpy()[:,0],"clean_pred":pc,"adv_pred":pa,"random_pred":pr,
  "clean_logits":z.detach().numpy(),"adversarial_logits":za.numpy(),"random_logits":zr.numpy()}
 return result,arrays
