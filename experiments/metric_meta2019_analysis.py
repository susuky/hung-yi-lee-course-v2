"""Read-only comparisons of saved Metric2019 checkpoints."""
import os
os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1"
import json
from pathlib import Path
import numpy as np
import torch
from metric_meta2019 import MetricModel,load_vector,evaluate,scores_from_embeddings,encode_all
torch.set_num_threads(1)
OUT=Path("experiments/output/metric-meta-learning-2019")
ANA=OUT/"analysis"
def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def compact(a):
 return {"mean":float(np.mean(a)),"sd_across_seeds":float(np.std(a,ddof=1)) if len(a)>1 else 0.,"min":float(np.min(a)),"max":float(np.max(a)),"values":[float(x) for x in a]}
def main():
 ANA.mkdir(exist_ok=True)
 data=np.load(OUT/"data.npz");images=data["images_uint8"];testids=data["test_class_ids"]
 banks=np.load(OUT/"evaluation-banks.npz");bank={k:banks["test_"+k] for k in ["classes","support","query"]}
 runs=[(OUT,r) for r in read(OUT/"results.json")["runs"]]+[(OUT/"relative-followup",r) for r in read(OUT/"relative-followup/results.json")["runs"]]
 rows=[];casepred={}
 for folder,r in runs:
  name=f'{r["method"]}-seed-{r["seed"]}';model=MetricModel(r["method"],r["seed"])
  state=np.load(folder/(name+".npz"));load_vector(model,state["selected_parameters"])
  z=np.load(folder/(name+"-selected-embeddings.npz"))["embeddings"]
  shot_data={};shot_summary=[]
  for shot in range(1,6):
   ev=evaluate(model,z,bank,5,shot);shot_summary.append({"shot":shot,"accuracy":ev["accuracy"],"mean_nll":ev["mean_nll"]})
   for k in ["raw_scores","log_probabilities","prediction","episode_accuracy","nll"]:
    shot_data[f"shot{shot}_{k}"]=ev[k]
  np.savez_compressed(ANA/(name+"-shots.npz"),**shot_data)
  cls=bank["classes"][:20,:5];si=bank["support"][:20,:5];qi=bank["query"][:20,:5]
  s=torch.from_numpy(z[cls[...,None],si]);q=torch.from_numpy(z[cls[...,None],qi].reshape(20,25,32))
  perm=np.array([2,4,0,3,1])
  with torch.no_grad():
   original,_=scores_from_embeddings(model,s,q)
   reverse,_=scores_from_embeddings(model,s.flip(2),q)
   changedclass,_=scores_from_embeddings(model,s[:,perm],q)
   duplicate,_=scores_from_embeddings(model,s.repeat_interleave(2,dim=2),q)
  orig=original.numpy();rev=reverse.numpy();cla=changedclass.numpy();dup=duplicate.numpy()
  np.savez_compressed(ANA/(name+"-invariance.npz"),classes=cls,support_indices=si,query_indices=qi,class_permutation=perm,original=orig,support_reversed=rev,class_permuted=cla,all_support_duplicated=dup)
  invariance={"support_reverse_max_score_change":float(abs(orig-rev).max()),"support_reverse_prediction_changes":int((orig.argmax(-1)!=rev.argmax(-1)).sum()),"class_permutation_max_aligned_score_change":float(abs(orig-cla[:,:,np.argsort(perm)]).max()),"class_permutation_label_changes":int((orig.argmax(-1)!=perm[cla.argmax(-1)]).sum()),"duplicate_all_support_max_score_change":float(abs(orig-dup).max()),"duplicate_all_support_prediction_changes":int((orig.argmax(-1)!=dup.argmax(-1)).sum()),"evaluated_queries":int(orig.shape[0]*orig.shape[1])}
  stats={}
  for ck in ["selected","final"]:
   zz=np.load(folder/(name+"-"+ck+"-embeddings.npz"))["embeddings"][testids].astype(np.float64)
   means=zz.mean(1);center=zz.reshape(-1,32).mean(0)
   within=((zz-means[:,None,:])**2).sum(-1).mean(1)
   between=((means-center)**2).sum(1)
   stats[ck]={"mean_coordinate_sd":float(zz.reshape(-1,32).std(0).mean()),"mean_embedding_norm":float(np.linalg.norm(zz,axis=-1).mean()),"within_class_squared_distance":float(within.mean()),"between_class_centroid_squared_distance":float(between.mean())}
   np.savez_compressed(ANA/(name+"-"+ck+"-spread.npz"),test_class_ids=testids,class_means=means,within_class_squared_distance=within,between_class_centroid_squared_distance=between,global_center=center)
  native=np.load(folder/(name+"-selected-way5-shot5.npz"))
  casepred[name]=native["prediction"]
  row={"name":name,"method":r["method"],"seed":r["seed"],"selected_step":r["selected_step"],"selected":r["selected"],"final":r["final"],"readouts":r["readouts"],"shot_curve":shot_summary,"invariance":invariance,"spread":stats,"last100_training_loss":float(state["step_loss"][-100:].mean())}
  if r["method"]=="relation":
   e=np.load(folder/(name+"-final-way5-shot5.npz"));raw=e["raw_scores"];labels=e["labels"];target=np.eye(5)[labels]
   row["constant_diagnostic"]={"score_mse":float(((raw-target)**2).mean()),"mean_positive":float(raw[target.astype(bool)].mean()),"mean_negative":float(raw[~target.astype(bool)].mean()),"all_queries_same_class_episode_fraction":float(np.mean(np.all(e["prediction"]==e["prediction"][:,:1],axis=1))),"mean_within_row_score_sd":float(raw.std(-1).mean())}
  rows.append(row)
 # Raw pixels with exactly the same episodes; float64 dot-product squared distances.
 pixel=1-images.astype(np.float64)/255.
 baseline={}
 for way in [5,20]:
  for shot in [1,5]:
   raw=[]
   for i in range(0,500,5):
    cls=bank["classes"][i:i+5,:way];si=bank["support"][i:i+5,:way,:shot];qi=bank["query"][i:i+5,:way]
    ss=pixel[cls[...,None],si].reshape(len(cls),way,shot,784).mean(2)
    qq=pixel[cls[...,None],qi].reshape(len(cls),way*5,784)
    score=-(qq*qq).sum(-1)[:,:,None]-(ss*ss).sum(-1)[:,None,:]+2*np.einsum("bqd,bcd->bqc",qq,ss)
    raw.append(score)
   raw=np.concatenate(raw);labels=np.tile(np.repeat(np.arange(way),5),(500,1));pred=raw.argmax(-1)
   ea=(pred==labels).mean(1)
   key=f"way{way}-shot{shot}";baseline[key]={"accuracy":float(ea.mean()),"episode_accuracy_sd":float(ea.std(ddof=1))}
   np.savez_compressed(ANA/("pixel-prototype-"+key+".npz"),raw_scores=raw,prediction=pred,labels=labels,episode_accuracy=ea)
 # An untrained encoder baseline for each shared initialization.
 untrained=[]
 for seed in [17,29,43]:
  model=MetricModel("prototype",seed);z=encode_all(model,images)
  np.savez_compressed(ANA/f"untrained-seed-{seed}-embeddings.npz",embeddings=z)
  metrics={}
  for way in [5,20]:
   for shot in [1,5]:
    ev=evaluate(model,z,bank,way,shot);key=f"way{way}-shot{shot}"
    metrics[key]={"accuracy":ev["accuracy"],"mean_nll":ev["mean_nll"]}
    np.savez_compressed(ANA/f"untrained-seed-{seed}-{key}.npz",**{k:v for k,v in ev.items() if isinstance(v,np.ndarray)})
  untrained.append({"seed":seed,"conditions":metrics})
 aggregate={}
 for method in ["siamese","prototype","relation","relative"]:
  rr=[r for r in rows if r["method"]==method]
  aggregate[method]={k:compact([r["selected"][k]["accuracy"] for r in rr]) for k in ["way5-shot1","way5-shot5","way20-shot1","way20-shot5"]}
 pairs=[]
 for seed in [17,29,43]:
  for a,b in [("prototype","siamese"),("relative","relation"),("prototype","relative")]:
   fa=OUT/"relative-followup" if a=="relative" else OUT;fb=OUT/"relative-followup" if b=="relative" else OUT
   aa=np.load(fa/f"{a}-seed-{seed}-selected-way5-shot5.npz")["episode_accuracy"]
   bb=np.load(fb/f"{b}-seed-{seed}-selected-way5-shot5.npz")["episode_accuracy"]
   diff=aa-bb;np.savez_compressed(ANA/f"paired-{a}-minus-{b}-seed-{seed}.npz",episode_accuracy_a=aa,episode_accuracy_b=bb,difference=diff)
   pairs.append({"a":a,"b":b,"seed":seed,"mean_difference":float(diff.mean()),"episode_sd":float(diff.std(ddof=1)),"episode_positive_fraction":float((diff>0).mean()),"episode_equal_fraction":float((diff==0).mean())})
 labels=np.tile(np.repeat(np.arange(5),5),(500,1));cp=casepred["prototype-seed-17"];cs=casepred["siamese-seed-17"];cr=casepred["relative-seed-17"]
 cases={}
 for title,mask in [("prototype_correct_siamese_wrong",(cp==labels)&(cs!=labels)),("siamese_correct_prototype_wrong",(cs==labels)&(cp!=labels)),("prototype_correct_relative_wrong",(cp==labels)&(cr!=labels)),("relative_correct_prototype_wrong",(cr==labels)&(cp!=labels))]:
  loc=np.argwhere(mask);cases[title]={"total_queries":int(len(loc)),"first_episode":int(loc[0,0]),"first_query":int(loc[0,1])} if len(loc) else {"total_queries":0}
 summary={"models":12,"training_updates":14400,"fixed_test_episodes":500,"selected_results":aggregate,"pixel_prototype":baseline,"untrained_prototype":untrained,"paired_comparisons":pairs,"cases":cases,"runs":rows,"selection_and_comparison":"Checkpoint selection used only development classes; analysis keeps the original fixed test episodes. Paired episode distributions are reported per seed, not treated as independent across model seeds.","relative_followup":"Both support aggregation (sum->mean) and pair inputs (concat->absdiff/product) change together. The follow-up retains all original Relation results."}
 (OUT/"analysis.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
 print(json.dumps({k:v for k,v in summary.items() if k!="runs"},indent=2))
if __name__=="__main__":main()
