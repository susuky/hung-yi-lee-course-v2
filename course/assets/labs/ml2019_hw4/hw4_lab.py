"""2019 HW4 companion. Saved examples use the documented 2017 FER reference CNN."""
from pathlib import Path
import argparse,csv,json,sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB=Path(__file__).resolve().parent
LABELS=["angry","disgust","fear","happy","sad","surprise","neutral"]
class CNN(nn.Module):
 def __init__(self):
  super().__init__()
  self.conv1=nn.Conv2d(1,8,3);self.conv2=nn.Conv2d(8,16,3)
  self.fc1=nn.Linear(1600,64);self.fc2=nn.Linear(64,7)
 def forward(self,x,features=False):
  a1=F.relu(self.conv1(x));p1=F.max_pool2d(a1,2)
  a2=F.relu(self.conv2(p1));p2=F.max_pool2d(a2,2)
  h=F.relu(self.fc1(p2.flatten(1)));z=self.fc2(h)
  return (z,{"conv1":a1,"conv2":a2}) if features else z
def load_model(path=LAB/"reference-cnn.pt"):
 cp=torch.load(path,map_location="cpu",weights_only=False)
 model=CNN();model.load_state_dict(cp["state_dict"]);model.eval()
 return model,cp
def input_tensor(pixels):
 return torch.as_tensor(np.asarray(pixels,dtype=np.float32)/255.).reshape(-1,1,48,48)
def saliency(model,image,target):
 x=image.detach().clone().requires_grad_(True)
 logits=model(x);p=logits.softmax(1)
 ce=F.cross_entropy(logits,torch.tensor([target]))
 values={"logit":logits[0,target],"probability":p[0,target],"cross_entropy":ce}
 grads={name:torch.autograd.grad(v,x,retain_graph=True)[0].detach().numpy()[0,0] for name,v in values.items()}
 return grads,logits.detach().numpy()[0],p.detach().numpy()[0]
def unit_heat(a):
 a=np.abs(a);span=float(a.max()-a.min())
 return (a-a.min())/span if span else np.zeros_like(a)
def filter_ascent(model,layer="conv2",steps=160,lr=.04,seed=19):
 count=8 if layer=="conv1" else 16
 g=torch.Generator().manual_seed(seed)
 start=.45+.1*torch.rand(count,1,48,48,generator=g)
 x=start.clone().requires_grad_(True);trace=[];snapshots={}
 for step in range(steps+1):
  _,features=model(x,features=True)
  response=features[layer][torch.arange(count),torch.arange(count)]
  per_filter=response.flatten(1).sum(1);trace.append(per_filter.detach().numpy().tolist())
  if step in [0,1,10,40,steps]:snapshots[step]=x.detach().numpy()[:,0].copy()
  if step==steps:break
  grad=torch.autograd.grad(per_filter.sum(),x)[0]
  rms=grad.square().mean((1,2,3),keepdim=True).sqrt()
  with torch.no_grad():x=(x+lr*grad/(rms+1e-5)).clamp(0,1)
  x=x.detach().requires_grad_(True)
 return x.detach().numpy()[:,0],np.asarray(trace),snapshots
def integrated_gradients(model,image,target,steps=128):
 baseline=torch.zeros_like(image);delta=image-baseline
 total=torch.zeros_like(image)
 for start in range(0,steps,32):
  alpha=(torch.arange(start,min(start+32,steps),dtype=image.dtype)+.5)/steps
  path=(baseline+alpha[:,None,None,None]*delta).requires_grad_(True)
  value=model(path).softmax(1)[:,target]
  total+=torch.autograd.grad(value.sum(),path)[0].sum(0,keepdim=True)
 attribution=delta*total/steps
 with torch.no_grad():
  original=float(model(image).softmax(1)[0,target])
  base=float(model(baseline).softmax(1)[0,target])
 return attribution.numpy()[0,0],{"steps":steps,"target_probability":original,"baseline_probability":base,"difference":original-base,"attribution_sum":float(attribution.sum()),"residual":float(attribution.sum())-(original-base)}
def explain_lime(model,image,target,samples=1000,seed=19,features=100000):
 from lime import lime_image
 from skimage.segmentation import slic
 rgb=np.repeat(image.detach().numpy()[0,0,:, :,None],3,axis=2)
 def predict(batch_rgb):
  gray=np.asarray(batch_rgb,dtype=np.float32)[...,0]
  with torch.no_grad():return model(torch.from_numpy(gray[:,None])).softmax(1).numpy()
 def segment(rgb):
  return slic(rgb,n_segments=30,compactness=.1,sigma=1,start_label=0,convert2lab=False,channel_axis=-1)
 explainer=lime_image.LimeImageExplainer(random_state=seed)
 exp=explainer.explain_instance(rgb,predict,labels=(int(target),),top_labels=None,
  hide_color=0,num_features=features,num_samples=samples,batch_size=64,segmentation_fn=segment,random_seed=seed)
 rendered,mask=exp.get_image_and_mask(target,positive_only=False,negative_only=False,hide_rest=False,num_features=5,min_weight=0.)
 rendered=rgb.copy()
 for sign,color in [(1,np.array([.8,.08,.12])),(-1,np.array([.08,.25,.8]))]:
  chosen=mask==sign;rendered[chosen]=.45*rgb[chosen]+.55*color
 weights=dict(exp.local_exp[int(target)][:5])
 weight_map=np.zeros((48,48),dtype=np.float64)
 for k,w in weights.items():weight_map[exp.segments==k]=w
 return rendered,mask,exp.segments,weight_map,{"class":int(target),"segments":int(np.unique(exp.segments).size),"samples":samples,"seed":seed,"kernel_width":.25,"distance_metric":"cosine","background":0,"fitted_features":len(exp.local_exp[int(target)]),"display_features":5,"colors":"positive red, negative blue","intercept":float(exp.intercept[int(target)]),"local_prediction":float(np.asarray(exp.local_pred).ravel()[0]),"weighted_r2":float(exp.score),"weights":[[int(k),float(v)] for k,v in exp.local_exp[int(target)]]}
def draw_grid(images,path,title,columns=4,cmap="gray"):
 rows=(len(images)+columns-1)//columns
 fig,axs=plt.subplots(rows,columns,figsize=(columns*2.2,rows*2.2),squeeze=False)
 for i,ax in enumerate(axs.flat):
  if i<len(images):
   ax.imshow(images[i],cmap=cmap,**({"vmin":0,"vmax":1} if cmap=="gray" else {}));ax.set_title("filter "+str(i))
  ax.axis("off")
 fig.suptitle(title);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)
def run(out=LAB/"results",model_path=LAB/"reference-cnn.pt",sample_path=LAB/"reference-seven-faces.npz",csv_path=None,samples=1000):
 torch.set_num_threads(2)
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 model,cp=load_model(model_path)
 if csv_path:
  found={}
  with Path(csv_path).open(encoding="utf-8-sig",newline="") as f:
   for rownum,row in enumerate(csv.DictReader(f)):
    label=int(row["label"])
    if label not in found:
     pix=np.fromstring(row.get("feature",row.get("pixels")),sep=" ",dtype=np.float32).reshape(48,48)
     found[label]=(pix,rownum)
    if len(found)==7:break
  labels=np.array(sorted(found));pixels=np.stack([found[c][0] for c in labels]);rows=np.array([found[c][1] for c in labels])
  source="first CSV row of each provided label"
 else:
  d=np.load(sample_path);pixels=d["pixels"];labels=d["labels"];rows=d["original_rows"];source="seven saved FER2013 PrivateTest reference images selected in 2017 Fall companion"
 images=input_tensor(pixels)
 results={"model":cp["provenance"],"sample_source":source,"normalization":"raw pixels / 255","cases":[],"filter_ascent":{},"versions":{"python":sys.version.split()[0],"torch":torch.__version__,"numpy":np.__version__}}
 arrays={"pixels":pixels,"labels":labels,"original_rows":rows};all_ce=[];all_lime=[];all_ig=[]
 for i,(image,label,row) in enumerate(zip(images,labels,rows)):
  image=image[None]
  grads,logits,probs=saliency(model,image,int(label));heat=unit_heat(grads["cross_entropy"])
  fig,axs=plt.subplots(1,3,figsize=(9,3))
  axs[0].imshow(pixels[i],cmap="gray",vmin=0,vmax=255);axs[0].set_title("input: "+LABELS[int(label)])
  axs[1].imshow(heat,cmap="magma",vmin=0,vmax=1);axs[1].set_title("|d CE / d unit-pixel|")
  axs[2].imshow(pixels[i],cmap="gray",vmin=0,vmax=255);axs[2].imshow(heat,cmap="magma",alpha=.55);axs[2].set_title("overlay")
  for ax in axs:ax.axis("off")
  fig.tight_layout();fig.savefig(out/f"fig1_{int(label)}.jpg",dpi=150);plt.close(fig)
  rendered,mask,segments,wm,lime=explain_lime(model,image,int(label),samples=samples)
  _,_,_,_,small_lime=explain_lime(model,image,int(label),samples=samples,features=5)
  fig,axs=plt.subplots(1,3,figsize=(9,3))
  from skimage.segmentation import mark_boundaries
  axs[0].imshow(mark_boundaries(np.repeat(image.numpy()[0,0,:,:,None],3,2),segments));axs[0].set_title("SLIC regions")
  axs[1].imshow(rendered);axs[1].set_title("LIME: +red / -blue")
  lim=max(float(np.abs(wm).max()),1e-8);h=axs[2].imshow(wm,cmap="coolwarm",vmin=-lim,vmax=lim);axs[2].set_title("top 5 local coefficients");fig.colorbar(h,ax=axs[2],fraction=.046)
  for ax in axs:ax.axis("off")
  fig.tight_layout();fig.savefig(out/f"fig3_{int(label)}.jpg",dpi=150);plt.close(fig)
  ig,igm=integrated_gradients(model,image,int(label),128)
  fig,axs=plt.subplots(1,3,figsize=(9,3))
  axs[0].imshow(pixels[i],cmap="gray",vmin=0,vmax=255);axs[0].set_title("input")
  axs[1].imshow(unit_heat(grads["probability"]),cmap="magma",vmin=0,vmax=1);axs[1].set_title("|probability gradient|")
  lim=max(float(np.abs(ig).max()),1e-8);h=axs[2].imshow(ig,cmap="coolwarm",vmin=-lim,vmax=lim);axs[2].set_title("IG from black baseline");fig.colorbar(h,ax=axs[2],fraction=.046)
  for ax in axs:ax.axis("off")
  fig.tight_layout();fig.savefig(out/f"fig4_{int(label)}.jpg",dpi=150);plt.close(fig)
  all_ce.append(grads["cross_entropy"]);all_lime.append(wm);all_ig.append(ig)
  arrays[f"case_{int(label)}_gradients"]=np.stack([grads[n] for n in ["logit","probability","cross_entropy"]])
  arrays[f"case_{int(label)}_segments"]=segments;arrays[f"case_{int(label)}_lime_mask"]=mask
  results["cases"].append({"label":int(label),"name":LABELS[int(label)],"original_row":int(row),"prediction":int(probs.argmax()),"probabilities":probs.tolist(),"logits":logits.tolist(),"gradient_targets":["logit","probability","cross_entropy"],"gradient_max_abs":{k:float(np.abs(v).max()) for k,v in grads.items()},"ce_probability_heat_max_difference":float(np.abs(unit_heat(grads["cross_entropy"])-unit_heat(grads["probability"])).max()),"lime":lime,"lime_five_region_fit":small_lime,"integrated_gradients":igm})
  print("case",int(label),LABELS[int(label)],"p",round(float(probs[label]),6),"LIME R2",round(lime["weighted_r2"],4),flush=True)
  if i==0:
   ig512,meta512=integrated_gradients(model,image,int(label),512);results["ig_512_first_case"]=meta512;arrays["ig_512_first_case"]=ig512
 arrays["cross_entropy_gradients"]=np.asarray(all_ce);arrays["lime_weight_maps"]=np.asarray(all_lime);arrays["integrated_gradients"]=np.asarray(all_ig)
 for layer in ["conv1","conv2"]:
  im,trace,snapshots=filter_ascent(model,layer)
  draw_grid(im,out/("fig2_1.jpg" if layer=="conv2" else "conv1-preferred.jpg"),layer+": input ascent, 160 steps")
  arrays[layer+"_preferred"]=im;arrays[layer+"_trace"]=trace
  for step,value in snapshots.items():arrays[layer+"_step_"+str(step)]=value
  results["filter_ascent"][layer]={"steps":160,"lr":.04,"seed":19,"objective":"sum of selected ReLU filter activation","gradient_normalization":"per-image gradient RMS + 1e-5","bounds":[0,1],"initial":trace[0].tolist(),"final":trace[-1].tolist()}
  print("filter",layer,"done",flush=True)
 with torch.no_grad():_,maps=model(images[3:4],features=True)
 for layer in ["conv1","conv2"]:
  arr=maps[layer].numpy()[0];arrays[layer+"_actual_activation"]=arr
  draw_grid(arr,out/("fig2_2.jpg" if layer=="conv2" else "conv1-actual.jpg"),layer+": reference happy face",cmap="magma")
 fig,axs=plt.subplots(3,5,figsize=(11,6.8))
 for row,(layer,filter_id) in enumerate([("conv1",0),("conv2",1),("conv2",0)]):
  for col,step in enumerate([0,1,10,40,160]):
   axs[row,col].imshow(arrays[layer+"_step_"+str(step)][filter_id],cmap="gray",vmin=0,vmax=1);axs[row,col].set_title(layer+" / filter "+str(filter_id)+"\nstep "+str(step),fontsize=9);axs[row,col].axis("off")
 fig.tight_layout();fig.savefig(out/"ascent-steps.png",dpi=150);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(10,4))
 for ax,layer,ids in zip(axs,["conv1","conv2"],[[0,1,5],[0,1,11]]):
  for filter_id in ids:ax.plot(arrays[layer+"_trace"][:,filter_id],label="filter "+str(filter_id))
  ax.set_title(layer+" selected filter responses");ax.set_xlabel("input ascent step");ax.set_ylabel("sum of activation");ax.grid(alpha=.2);ax.legend()
 fig.tight_layout();fig.savefig(out/"ascent-curves.png",dpi=150);plt.close(fig)
 np.savez_compressed(out/"arrays.npz",**arrays)
 (out/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 return results
if __name__=="__main__":
 parser=argparse.ArgumentParser()
 parser.add_argument("--out",type=Path,default=LAB/"results");parser.add_argument("--model",type=Path,default=LAB/"reference-cnn.pt")
 parser.add_argument("--samples",type=int,default=1000);parser.add_argument("--input",type=Path)
 args=parser.parse_args()
 result=run(args.out,args.model,csv_path=args.input,samples=args.samples)
 print(json.dumps({"cases":len(result["cases"]),"out":str(args.out)},ensure_ascii=False),flush=True)
