"""Saved-weight diagnostics for the modern HW3 reproduction."""
from pathlib import Path
import json, numpy as np, torch
from torch.nn import functional as F
from face_lab import OUT,LAB,load_model,metrics,write_json,LABELS

def probabilities(z):
 return torch.softmax(z,dim=-1)

def run():
 torch.set_num_threads(4)
 d=np.load(OUT/"data.npz"); summary=json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
 name=summary["selected"]; model,cp=load_model(OUT/name/"best.pt")
 initial,_=load_model(OUT/name/"initial.pt")
 pixels=d["pixels"]; labels=d["labels"]; test=d["private"]
 pp=np.load(OUT/name/"best-private-predictions.npz")
 pred=pp["predictions"]; prob=pp["probabilities"]
 chosen=[]; rules=[]
 for c in range(7):
  candidates=np.flatnonzero((pp["labels"]==c)&(pred==c))
  if len(candidates): j=int(candidates[0]);rule="first correctly predicted example of this true class"
  else: j=int(np.flatnonzero(pp["labels"]==c)[0]);rule="first example of this class; there was no correct prediction"
  chosen.append(j);rules.append(rule)
 wrong=np.flatnonzero(pred!=pp["labels"])
 wrong=wrong[np.argsort(-prob[wrong].max(1),kind="stable")][:7]
 chosen.extend(wrong.tolist());rules.extend(["wrong prediction ranked by descending confidence"]*len(wrong))
 selected_ids=test[chosen]
 arrays={"example_private_positions":np.array(chosen),"example_original_rows":selected_ids,
  "example_pixels":pixels[selected_ids],"example_labels":labels[selected_ids]}
 examples=[]; all_grads=[]; all_heats=[]; all_mask=[]; all_occlusion=[]; f1=[]; f2=[]
 for pos,idx,rule in zip(chosen,selected_ids,rules):
  x=torch.from_numpy(pixels[idx].astype(np.float32)/255.).reshape(1,1,48,48).requires_grad_(True)
  z,features=model(x,features=True); p=probabilities(z); c=int(p.argmax())
  targets=[z[0,c],p[0,c],F.log_softmax(z,dim=-1)[0,c]]
  grads=np.array([torch.autograd.grad(v,x,retain_graph=True)[0].detach().numpy()[0,0] for v in targets])
  a=np.abs(grads); lo=a.min(axis=(1,2),keepdims=True); hi=a.max(axis=(1,2),keepdims=True)
  heats=np.divide(a-lo,hi-lo,out=np.zeros_like(a),where=(hi-lo)>0)
  masked=x.detach().numpy()[0,0].copy()
  masked[heats[1]<.5]=masked.mean()
  oc=[]; base=float(z[0,c].detach())
  with torch.no_grad():
   for r in range(0,48,8):
    for col in range(0,48,8):
     xx=x.detach().clone();xx[:,:,r:r+8,col:col+8]=x.detach().mean()
     oc.append(base-float(model(xx)[0,c]))
  all_grads.append(grads);all_heats.append(heats);all_mask.append(masked);all_occlusion.append(np.array(oc).reshape(6,6))
  f1.append(features["conv1"].detach().numpy()[0]);f2.append(features["conv2"].detach().numpy()[0])
  examples.append({"private_position":int(pos),"original_row":int(idx),"true":int(labels[idx]),"predicted":c,
    "rule":rule,"logits":z.detach().numpy()[0].tolist(),"probabilities":p.detach().numpy()[0].tolist(),
    "target_order":["predicted-class logit","predicted-class probability","predicted-class log probability"],
    "gradient_l1":[float(np.abs(g).sum()) for g in grads],"gradient_max_abs":[float(np.abs(g).max()) for g in grads],
    "mask_threshold":.5,"mask_fill_mean":float(x.detach().mean()),"masked_pixels":int((heats[1]<.5).sum()),
    "mask_prediction":None,"occlusion_max_logit_drop":float(max(oc)),"occlusion_min_logit_drop":float(min(oc))})
  with torch.no_grad():
   zm=model(torch.from_numpy(masked).reshape(1,1,48,48));pm=probabilities(zm)
   examples[-1]["mask_prediction"]={"predicted":int(pm.argmax()),"probabilities":pm.numpy()[0].tolist()}
 arrays.update(example_gradients_unit=np.array(all_grads),example_gradients_raw=np.array(all_grads)/255.,
  example_heatmaps=np.array(all_heats),example_masked=np.array(all_mask),example_occlusion_logit_drop=np.array(all_occlusion),
  example_conv1=np.array(f1),example_conv2=np.array(f2))
 snapshots=[0,1,10,50,100,200]
 ascent_meta=[]; rng=np.random.default_rng(3117)
 noise={layer:(.5+.1*(rng.random((count,1,48,48),dtype=np.float32)-.5)) for layer,count in [("conv1",8),("conv2",16)]}
 for tag,net in [("initial",initial),("best",model)]:
  for layer,count in [("conv1",8),("conv2",16)]:
   images=[]; objectives=[]; grad0=[]; final_features=[]; traces=[]
   for k in range(count):
    x=torch.from_numpy(noise[layer][k:k+1].copy()).requires_grad_(True)
    saved=[];vals=[];rmsvals=[]
    for step in range(201):
     _,features=net(x,features=True); value=features[layer][0,k].mean()
     vals.append(float(value.detach()))
     if step in snapshots:saved.append(x.detach().numpy()[0,0].copy())
     if step==200:
      final_features.append(features[layer][0,k].detach().numpy().copy());break
     grad=torch.autograd.grad(value,x)[0]
     rms=torch.sqrt(torch.mean(grad*grad));rmsvals.append(float(rms))
     if step==0:grad0.append(grad.detach().numpy()[0,0].copy())
     with torch.no_grad():x=(x+.04*grad/(rms+1e-5)).clamp(0,1)
     x=x.requires_grad_(True)
    images.append(saved);objectives.append(vals);traces.append(rmsvals)
   key=tag+"_"+layer
   arrays[key+"_snapshots"]=np.array(images);arrays[key+"_objective"]=np.array(objectives)
   arrays[key+"_first_gradient"]=np.array(grad0);arrays[key+"_gradient_rms"]=np.array(traces)
   arrays[key+"_final_feature"]=np.array(final_features)
   ascent_meta.append({"checkpoint":tag,"layer":layer,"filters":count,"steps":200,"learning_rate":.04,
    "gradient_normalization":"g/(sqrt(mean(g*g))+1e-5)","objective":"mean ReLU activation of selected filter before pooling",
    "input_box":[0,1],"initial_input":"seed3117,0.5+0.1*(uniform[0,1)-0.5); same initial inputs for initial/best",
    "snapshot_steps":snapshots,"initial_objectives":np.array(objectives)[:,0].tolist(),
    "final_objectives":np.array(objectives)[:,-1].tolist()})
  print("ASCENT",tag,flush=True)

 class_images=[]; class_traces=[]
 crng=np.random.default_rng(4117)
 for c in range(7):
  x=torch.from_numpy(.5+.1*(crng.random((1,1,48,48),dtype=np.float32)-.5)).requires_grad_(True)
  trace=[]
  for step in range(101):
   z=model(x);target=z[0,c];trace.append(float(target.detach()))
   if step==100:break
   grad=torch.autograd.grad(target,x)[0];rms=torch.sqrt(torch.mean(grad*grad))
   with torch.no_grad():x=(x+.04*grad/(rms+1e-5)).clamp(0,1)
   x=x.requires_grad_(True)
  class_images.append(x.detach().numpy()[0,0]);class_traces.append(trace)
 arrays["class_max_images"]=np.array(class_images);arrays["class_max_logit_trace"]=np.array(class_traces)
 fgix=test[:256];xx=torch.from_numpy(pixels[fgix].astype(np.float32)/255.).unsqueeze(1).requires_grad_(True)
 yy=torch.from_numpy(labels[fgix]);zz=model(xx)
 loss=F.cross_entropy(zz,yy);g=torch.autograd.grad(loss,xx)[0]
 cleanpred=zz.detach().argmax(1).numpy();clean_correct=cleanpred==labels[fgix]
 fg=[];fgimages=[];fglogits=[]
 for eps in [0.,1/255,2/255,4/255,8/255]:
  adv=(xx.detach()+eps*torch.sign(g)).clamp(0,1)
  with torch.no_grad():z=model(adv)
  met,predprob,pr=metrics(z.numpy(),labels[fgix])
  fg.append({"epsilon_unit":eps,"epsilon_gray_levels":eps*255,**met,
   "changed_predictions":int((pr!=cleanpred).sum()),"clean_correct":int(clean_correct.sum()),
   "clean_correct_now_wrong":int(np.sum(clean_correct&(pr!=labels[fgix])))})
  fgimages.append(adv.numpy()[:,0]);fglogits.append(z.numpy())
 rand=np.random.default_rng(5117).choice([-1.,1.],size=tuple(xx.shape)).astype(np.float32)
 random_adv=(xx.detach()+(4/255)*torch.from_numpy(rand)).clamp(0,1)
 with torch.no_grad():rz=model(random_adv)
 rm,rp,rd=metrics(rz.numpy(),labels[fgix])
 arrays.update(fgsm_indices=fgix,fgsm_clean_pixels=pixels[fgix],fgsm_labels=labels[fgix],
   fgsm_mean_loss_gradient_unit=g.detach().numpy()[:,0],fgsm_images=np.array(fgimages),fgsm_logits=np.array(fglogits),
   random_sign=rand[:,0],random_adv_images=random_adv.numpy()[:,0],random_adv_logits=rz.numpy())
 # Preserve a small directly inspectable augmentation example from the real first training batch.
 orders=np.load(OUT/"paired-orders.npz")
 first_idx=d["train"][orders["orders"][0,:8]]
 from face_lab import transform
 inp=torch.from_numpy(pixels[first_idx].astype(np.float32)/255.).unsqueeze(1)
 augcodes=orders["augmentation"][0,:8]
 arrays.update(augmentation_indices=first_idx,augmentation_original=inp.numpy()[:,0],
   augmentation_codes=augcodes,augmentation_transformed=transform(inp,augcodes).numpy()[:,0])
 np.savez_compressed(OUT/"diagnostics.npz",**arrays)
 rec={"model":name,"checkpoint":"best.pt","best_epoch":cp["epoch"],
  "examples":examples,"saliency":{"targets":["logit","probability","log_probability"],"class":"model-predicted class",
    "input":"unit pixel values","raw_gradient":"unit gradient divided by255","heatmap":"absolute gradient rescaled per image/target to[0,1]",
    "mask":"probability-gradient heatmap<.5 replaced by original unit-image mean, on a copy"},
  "occlusion":{"window":8,"stride":8,"fill":"original image mean","value":"original predicted-class logit minus occluded logit"},
  "filter_ascent":ascent_meta,
  "class_max":{"objective":"selected pre-softmax logit","steps":100,"lr":.04,"RMS_epsilon":1e-5,"input_box":[0,1],
    "initial_logits":np.array(class_traces)[:,0].tolist(),"final_logits":np.array(class_traces)[:,-1].tolist()},
  "fgsm":{"indices":"first256 Original FER2013 PrivateTest rows","loss":"batch mean true-class cross entropy",
    "steps":1,"results":fg,"random_sign_control":{"epsilon_gray_levels":4,"seed":5117,**rm}},
  "arrays":"diagnostics.npz"}
 write_json(OUT/"diagnostics.json",rec)
 print("DIAGNOSTICS COMPLETE",json.dumps({"examples":len(examples),"ascent_groups":len(ascent_meta),
   "fgsm":[[v["epsilon_gray_levels"],v["accuracy"]] for v in fg]},ensure_ascii=False),flush=True)

if __name__=="__main__":run()
