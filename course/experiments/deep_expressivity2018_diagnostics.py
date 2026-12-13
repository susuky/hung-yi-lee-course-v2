"""Actual trajectories, layer perturbations, and plotting the saved MNIST experiments."""
from pathlib import Path
import os
os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1";os.environ["OPENBLAS_NUM_THREADS"]="1"
import json,copy
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from deep_expressivity2018_mnist import make_model,measure
torch.set_num_threads(1);torch.set_num_interop_threads(1)
ROOT=Path("experiments/output/deep-expressivity-2018");OUT=ROOT/"diagnostics";OUT.mkdir(exist_ok=True)
ASSET=Path("assets/experiments/deep-expressivity-2018");ASSET.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","axes.titleweight":"bold"})
C=["#245d72","#cb683b","#7a5ba5"];NAMES=["one_hidden","two_hidden","four_hidden"];LABELS=["1 hidden","2 hidden","4 hidden"];figures=[]
def save(path,d):Path(path).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def figsave(fig,name):
 fig.tight_layout();png=OUT/(name+".png");fig.savefig(png,dpi=145,bbox_inches="tight");plt.close(fig);im=Image.open(png).convert("RGB");im.save(ASSET/(name+".webp"),quality=90);figures.append({"path":(ASSET/(name+".webp")).as_posix(),"png":png.as_posix(),"size":im.size})
main=json.loads((ROOT/"results.json").read_text(encoding="utf-8"));single=json.loads((ROOT/"single-layer/results.json").read_text(encoding="utf-8"))
hist={f"{r['model']}-{r['seed']}":json.loads((Path(r["folder"])/"history.json").read_text(encoding="utf-8")) for r in main["runs"]}
summaries=[]
for name in NAMES:
 runs=[r for r in main["runs"] if r["model"]==name]
 summaries.append({"model":name,"test_accuracy_mean":float(np.mean([r["selected_test"]["accuracy"] for r in runs])),"test_accuracy_min":min(r["selected_test"]["accuracy"] for r in runs),"test_accuracy_max":max(r["selected_test"]["accuracy"] for r in runs),"test_ce_mean":float(np.mean([r["selected_test"]["ce"] for r in runs])),"selected_epochs":[r["selected_epoch"] for r in runs]})
for measure_key,number,title in [("ce","12","Cross entropy"),("accuracy","13","Accuracy")]:
 fig,axs=plt.subplots(1,2,figsize=(11.4,4.2))
 for ax,split in zip(axs,["train","validation"]):
  for name,label,c in zip(NAMES,LABELS,C):
   v=np.array([[r[split][measure_key] for r in hist[f"{name}-{seed}"]][1:] for seed in [17,29,43]])
   if measure_key=="accuracy":v*=100
   epochs=np.arange(1,21);ax.fill_between(epochs,v.min(0),v.max(0),color=c,alpha=.13);ax.plot(epochs,v.mean(0),c=c,label=label)
  ax.set(xlabel="epoch",ylabel=title+(" (%)" if measure_key=="accuracy" else ""),title=f"{split.title()} / mean and range of3 seeds")
  if measure_key=="ce" and split=="train":ax.set_yscale("log")
  ax.legend();ax.grid(alpha=.18)
 figsave(fig,f"{number}-mnist-{measure_key}")
fig,axs=plt.subplots(1,2,figsize=(10.6,4.2))
for j,(name,label,c) in enumerate(zip(NAMES,LABELS,C)):
 runs=[r for r in main["runs"] if r["model"]==name];xx=j+np.array([-.12,0,.12])
 axs[0].scatter(xx,[r["selected_test"]["accuracy"]*100 for r in runs],c=c,s=50)
 axs[0].plot([j-.22,j+.22],[summaries[j]["test_accuracy_mean"]*100]*2,c=c,lw=3)
 axs[1].scatter(xx,[r["selected_epoch"] for r in runs],c=c,s=50)
axs[0].set(xticks=range(3),xticklabels=LABELS,ylabel="selected test accuracy (%)",title="All three seeds, one fixed test set")
axs[1].set(xticks=range(3),xticklabels=LABELS,ylabel="epoch selected by validation CE",ylim=(0,21),title="The minimum validation CE arrives earlier")
figsave(fig,"14-mnist-selection")
# Single-trainable-layer study.
fig,axs=plt.subplots(1,2,figsize=(11.1,4.1))
for layer,c in zip([2,4,6],C):
 rr=[r for r in single["runs"] if r["trainable_layer"]==layer]
 hs=[json.loads((Path(r["folder"])/"history.json").read_text(encoding="utf-8")) for r in rr]
 for ax,split,key in [(axs[0],"train","accuracy"),(axs[1],"validation","ce")]:
  v=np.array([[row[split][key] for row in h] for h in hs]);v=v*100 if key=="accuracy" else v;ax.fill_between(range(13),v.min(0),v.max(0),color=c,alpha=.13);ax.plot(range(13),v.mean(0),c=c,label=f"train hidden layer {layer}")
axs[0].set(xlabel="epoch",ylabel="train accuracy (%)",title="Exactly10,100 trainable parameters")
axs[1].set(xlabel="epoch",ylabel="validation cross entropy",title="The frozen layers still transmit gradients")
for ax in axs:ax.legend();ax.grid(alpha=.18)
figsave(fig,"15-single-layer-learning")
fig,axs=plt.subplots(1,2,figsize=(10.3,4.0))
for j,(layer,c) in enumerate(zip([2,4,6],C)):
 rr=[r for r in single["runs"] if r["trainable_layer"]==layer]
 for ax,key,scale in [(axs[0],"accuracy",100),(axs[1],"ce",1)]:
  vals=[r["test"][key]*scale for r in rr];ax.scatter([j-.07,j+.07],vals,c=c,s=55);ax.plot([j-.2,j+.2],[np.mean(vals)]*2,c=c,lw=3)
axs[0].set(xticks=range(3),xticklabels=["layer2","layer4","layer6"],ylabel="test accuracy (%)",title="More correct labels from the earlier layer")
axs[1].set(xticks=range(3),xticklabels=["layer2","layer4","layer6"],ylabel="test cross entropy",title="Cross entropy has a different ranking")
figsave(fig,"16-single-layer-metrics")
# Perturb each affine weight matrix with exactly scaled Frobenius noise.
raw=np.load("sources/data/keras-mnist-2017/mnist.npz");xt=torch.tensor(raw["x_test"].reshape(-1,784)/255.,dtype=torch.float32);yt=torch.tensor(raw["y_test"],dtype=torch.long)
chosen=next(r for r in main["runs"] if r["model"]=="four_hidden" and r["seed"]==17);model=make_model(chosen["widths"],17);state=np.load(Path(chosen["folder"])/"selected.npz")
model.load_state_dict({k:torch.from_numpy(state[k]) for k in state.files});original=copy.deepcopy(model.state_dict());base,_=measure(model,xt,yt);noise_rows=[];noise_arrays={};keynames=[k for k in original if k.endswith(".weight")]
for li,key in enumerate(keynames):
 w=original[key].numpy();norm=np.linalg.norm(w.astype(np.float64));layer=model[int(key.split(".")[0])]
 for rho in [.03,.1,.3,1.]:
  for seed in [101,103,107]:
   rng=np.random.default_rng(seed+li*1000);g=rng.normal(size=w.shape);delta=(rho*norm*g/np.linalg.norm(g)).astype(np.float32);model.load_state_dict(original)
   with torch.no_grad():layer.weight.copy_(torch.from_numpy(w+delta))
   metric,z=measure(model,xt,yt,True);idx=len(noise_rows);noise_arrays[f"delta_{idx}"]=delta;noise_arrays[f"logits_{idx}"]=z
   noise_rows.append({"layer":li+1,"weight_key":key,"rho":rho,"seed":seed,"relative_frobenius":float(np.linalg.norm(delta.astype(np.float64))/norm),"test":metric,"accuracy_change":metric["accuracy"]-base["accuracy"],"saved_array_index":idx})
model.load_state_dict(original);np.savez_compressed(OUT/"noise.npz",**noise_arrays,labels=yt.numpy())
save(OUT/"noise.json",{"base_model":"four_hidden-seed17-selected","base":base,"definition":"add rho*||W||_F*G/||G||_F to ONE affine weight matrix; biases unchanged; three fixed noise draws per layer reused across rho","rows":noise_rows})
fig,ax=plt.subplots(figsize=(8.6,4.6));heat=np.array([[np.mean([r["accuracy_change"] for r in noise_rows if r["layer"]==li and r["rho"]==rho])*100 for rho in [.03,.1,.3,1.]] for li in range(1,6)])
v=max(abs(heat).max(),1);im=ax.imshow(heat,cmap="coolwarm",vmin=-v,vmax=v);ax.set(xticks=range(4),xticklabels=[".03",".10",".30","1.00"],yticks=range(5),yticklabels=["hidden1","hidden2","hidden3","hidden4","output"],xlabel="relative Frobenius noise rho",title="Test accuracy change in percentage points / mean of3 draws")
for i in range(5):
 for j in range(4):ax.text(j,i,f"{heat[i,j]:+.2f}",ha="center",va="center",color="white" if abs(heat[i,j])>.5*v else "black")
fig.colorbar(im,ax=ax,shrink=.8);figsave(fig,"17-layer-noise")
# Random circle trajectories: input unit circle, six hidden layers of width100.
angles=np.linspace(0,2*np.pi,4097);circle=np.column_stack([np.cos(angles),np.sin(angles)]);trajectory_rows=[];trajectory_arrays={"angles":angles,"circle":circle};pca_records=[]
for seed in [19,31]:
 rng=np.random.default_rng(seed);weights=[rng.normal(size=(100,2))/np.sqrt(2)]+[rng.normal(size=(100,100))/10 for _ in range(5)]
 np.savez_compressed(OUT/f"trajectory-base-seed{seed}.npz",**{f"W{i}":w for i,w in enumerate(weights)})
 for sigma2 in [.5,1,4,16]:
  for activation in ["relu","hardtanh","tanh"]:
   h=circle.copy();codes=[]
   for li,w in enumerate(weights):
    pre=h@(np.sqrt(sigma2)*w).T
    if activation=="relu":h=np.maximum(pre,0);code=(pre>0).astype(np.int8)
    elif activation=="hardtanh":h=np.clip(pre,-1,1);code=np.where(pre<-1,-1,np.where(pre>1,1,0)).astype(np.int8)
    else:h=np.tanh(pre);code=None
    if code is not None:codes.append(code);allcodes=np.concatenate(codes,1);transitions=int(np.count_nonzero(np.any(allcodes[1:]!=allcodes[:-1],1)));unique=int(len(np.unique(allcodes[:-1],axis=0)))
    else:transitions=None;unique=None
    length=float(np.linalg.norm(np.diff(h,axis=0),axis=1).sum())
    trajectory_rows.append({"seed":seed,"sigma2":sigma2,"activation":activation,"layer":li+1,"trajectory_length":length,"sampled_joint_pattern_transitions":transitions,"sampled_unique_joint_patterns":unique})
    if seed==19 and sigma2==4 and activation=="tanh" and li in[0,2,5]:
     centered=h-h.mean(0);u,s,vh=np.linalg.svd(centered,full_matrices=False);score=centered@vh[:2].T;trajectory_arrays[f"tanh_layer{li+1}"]=h;trajectory_arrays[f"pca_scores_layer{li+1}"]=score;trajectory_arrays[f"pca_axes_layer{li+1}"]=vh[:2];pca_records.append({"layer":li+1,"explained_variance_first2":float((s[:2]**2).sum()/(s**2).sum())})
np.savez_compressed(OUT/"trajectories.npz",**trajectory_arrays)
save(OUT/"trajectories.json",{"protocol":{"input":"unit circle in R2;4097 samples including repeated endpoint","width":100,"hidden_layers":6,"seeds":[19,31],"sigma2":[.5,1,4,16],"bias":0,"weights":"same base Gaussian draws rescaled; variance sigma2/fan_in","length":"sum of Euclidean distances in full100-dimensional hidden space","pattern_count":"adjacent sampled joint-activation changes; not global count","PCA":"center and project each chosen layer onto its own first two singular vectors"},"rows":trajectory_rows,"pca":pca_records})
fig,axs=plt.subplots(1,3,figsize=(12.5,3.9))
for ax,act in zip(axs,["relu","hardtanh","tanh"]):
 for sigma2,c in zip([.5,1,4,16],C+["#36866c"]):
  ys=np.array([[r["trajectory_length"] for r in trajectory_rows if r["seed"]==seed and r["sigma2"]==sigma2 and r["activation"]==act] for seed in [19,31]])
  ax.semilogy(range(1,7),ys.mean(0),"o-",c=c,label=f"variance scale {sigma2:g}")
 ax.set(xlabel="hidden layer",ylabel="full-space path length",title=act);ax.grid(alpha=.18);ax.legend(fontsize=8)
figsave(fig,"18-trajectory-length")
fig,axs=plt.subplots(1,4,figsize=(12.5,3.3))
for ax,li in zip(axs,[0,1,3,6]):
 s=circle if li==0 else trajectory_arrays[f"pca_scores_layer{li}"];ax.plot(s[:,0],s[:,1],c=C[0],lw=.9);ax.scatter(s[0,0],s[0,1],c=C[1],s=25);ax.set_aspect("equal",adjustable="datalim");ax.set(title="input circle" if li==0 else f"tanh layer{li} / own PCA",xlabel="coordinate1",ylabel="coordinate2")
figsave(fig,"19-trajectory-projections")
fig,axs=plt.subplots(1,2,figsize=(11.0,4))
for ax,act in zip(axs,["relu","hardtanh"]):
 for sigma2,c in zip([.5,1,4,16],C+["#36866c"]):
  ys=np.array([[r["sampled_joint_pattern_transitions"] for r in trajectory_rows if r["seed"]==seed and r["sigma2"]==sigma2 and r["activation"]==act] for seed in [19,31]])
  ax.plot(range(1,7),ys.mean(0),"o-",c=c,label=f"variance scale {sigma2:g}")
 ax.set(xlabel="hidden layer",ylabel="sampled changes /4096 intervals",title=act);ax.legend(fontsize=8);ax.grid(alpha=.18)
figsave(fig,"20-sampled-activation-changes")
# Exact affine-interval propagation along a single fixed MNIST line.
def get_layers(path):
 a=np.load(path);ids=sorted(int(k.split(".")[0]) for k in a.files if k.endswith(".weight"))
 return [(a[f"{i}.weight"].astype(np.float64),a[f"{i}.bias"].astype(np.float64)) for i in ids]
def fwd(layers,x):
 h=x.copy()
 for i,(w,b) in enumerate(layers):
  h=h@w.T+b
  if i<len(layers)-1:h=np.maximum(h,0)
 return h
x0=raw["x_test"][0].reshape(-1).astype(np.float64)/255.;x1=raw["x_test"][1].reshape(-1).astype(np.float64)/255.;line_rows=[];tgrid=np.linspace(0,1,1025);line_inputs=x0[None,:]+tgrid[:,None]*(x1-x0)[None,:];line_arrays={"t":tgrid,"x0":x0,"x1":x1,"source_test_indices":np.array([0,1]),"source_labels":raw["y_test"][[0,1]]}
for run in main["runs"]:
 for phase,filename in[("initial","epoch-00.npz"),("selected","selected.npz")]:
  layers=get_layers(Path(run["folder"])/filename);bounds=np.array([0.,1.]);aa=(x1-x0)[None,:];bb=x0[None,:];counts=[];records={}
  for li,(w,b) in enumerate(layers[:-1]):
   pa=aa@w.T;pb=bb@w.T+b;newbounds=[0.];newa=[];newb=[]
   for i in range(len(bounds)-1):
    lo,hi=bounds[i:i+2];valid=abs(pa[i])>1e-14;roots=-pb[i,valid]/pa[i,valid];roots=np.sort(roots[(roots>lo+1e-10)&(roots<hi-1e-10)])
    cuts=[lo]
    for q in roots:
     if q-cuts[-1]>1e-10:cuts.append(float(q))
    cuts.append(hi)
    for u,v in zip(cuts[:-1],cuts[1:]):
     mask=((u+v)/2*pa[i]+pb[i])>0;newa.append(pa[i]*mask);newb.append(pb[i]*mask);newbounds.append(v)
   bounds=np.array(newbounds);aa=np.array(newa);bb=np.array(newb);counts.append(len(aa))
   records[f"layer{li+1}_bounds"]=bounds;records[f"layer{li+1}_a"]=aa;records[f"layer{li+1}_b"]=bb
  w,b=layers[-1];oa=aa@w.T;ob=bb@w.T+b
  same=(np.max(abs(np.diff(oa,axis=0)),axis=1)<1e-8)&(np.max(abs(np.diff(ob,axis=0)),axis=1)<1e-8)
  pieces=int(len(oa)-same.sum());idx=np.minimum(np.searchsorted(bounds,tgrid,side="right")-1,len(oa)-1);reconstructed=tgrid[:,None]*oa[idx]+ob[idx];direct=fwd(layers,line_inputs);err=float(abs(reconstructed-direct).max());assert err<1e-9
  name=f"{run['model']}-seed{run['seed']}-{phase}";np.savez_compressed(OUT/(name+"-line.npz"),**records,output_a=oa,output_b=ob,logits=direct,grid=tgrid)
  line_rows.append({"model":run["model"],"seed":run["seed"],"phase":phase,"joint_activation_intervals_per_hidden_layer":counts,"final_joint_intervals":len(oa),"merged_logit_affine_pieces":pieces,"grid_forward_max_error":err,"path":(OUT/(name+"-line.npz")).as_posix()})
  if run["model"]=="four_hidden" and run["seed"]==17 and phase=="selected":line_arrays["selected_four_hidden_logits"]=direct
np.savez_compressed(OUT/"line-summary-arrays.npz",**line_arrays)
save(OUT/"line.json",{"protocol":{"input":"(1-t)*MNIST_test[0]+t*MNIST_test[1], t in[0,1]","labels":raw["y_test"][[0,1]].tolist(),"method":"propagate affine functions per interval, split at each preactivation root; retain earlier boundaries; merge adjacent output functions with tolerance1e-8","root_tolerance":1e-10,"weights":"saved float32 values evaluated in float64","verification":"1025 direct forward values against interval formula"},"runs":line_rows})
fig,ax=plt.subplots(figsize=(9.6,4.2))
for j,(name,label,c) in enumerate(zip(NAMES,LABELS,C)):
 for phase,marker,offset in[("initial","o",-.12),("selected","s",.12)]:
  vals=[r["merged_logit_affine_pieces"] for r in line_rows if r["model"]==name and r["phase"]==phase]
  ax.scatter(np.full(3,j+offset)+np.array([-.025,0,.025]),vals,c=c,marker=marker,s=45,label=f"{label} / {phase}")
ax.set(xticks=range(3),xticklabels=LABELS,ylabel="affine logit pieces on this one line",title="Actual selected networks can partition a fixed input line differently");ax.legend(fontsize=9,ncol=2)
figsave(fig,"21-mnist-line-pieces")
fig,axs=plt.subplots(1,7,figsize=(11.3,2.1))
for ax,t in zip(axs,np.linspace(0,1,7)):
 ax.imshow(((1-t)*x0+t*x1).reshape(28,28),cmap="gray",vmin=0,vmax=1);ax.set_title(f"t={t:.2f}");ax.axis("off")
figsave(fig,"22-mnist-line-inputs")
fig,ax=plt.subplots(figsize=(10.6,4.2));zz=line_arrays["selected_four_hidden_logits"]
for k in range(10):ax.plot(tgrid,zz[:,k],label=str(k),lw=1.5 if k in[2,7] else .8,alpha=1 if k in[2,7] else .45)
ax.set(xlabel="t along the displayed digit interpolation",ylabel="logit",title="Four hidden layers / seed17 / selected epoch7");ax.legend(ncol=5,title="class")
figsave(fig,"23-mnist-line-logits")
save(OUT/"results.json",{"complete":True,"main_summary":summaries,"single_layer_training_updates":single["total_updates"],"noise_cases":len(noise_rows),"trajectory_rows":len(trajectory_rows),"line_runs":len(line_rows),"figures":figures})
print(json.dumps({"complete":True,"main_summary":summaries,"noise_cases":len(noise_rows),"trajectory_rows":len(trajectory_rows),"line_runs":line_rows,"figures":len(figures)}),flush=True)
