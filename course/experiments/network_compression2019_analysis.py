"""Read fixed training results and calculate comparison tables and low-rank inference."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from network_compression2019 import ROOT,OUT,SmallCNN,load_data,assign,predict,measure,write_json,complexity

def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def aggregate(rows,key):
 out=[]
 for value in dict.fromkeys(x[key] for x in rows):
  group=[x for x in rows if x[key]==value]
  vals=np.array([x["test_accuracy"] for x in group]);ces=np.array([x["test_ce"] for x in group])
  out.append({key:value,"n":len(group),"seeds":[x["seed"] for x in group],
              "test_accuracy_mean":float(vals.mean()),"test_accuracy_sample_sd":float(vals.std(ddof=1)),
              "test_ce_mean":float(ces.mean()),"test_accuracy_values":vals.tolist()})
 return out

def main():
 rows=[];prune=[];masks=[];distill=[];a={}
 raw=np.load(OUT/"inputs.npz");y=raw["test_y"]
 for seed in [17,29,43]:
  runs=read(OUT/f"base-seed{seed}.json")+read(OUT/"followups"/f"seed{seed}.json")["runs"]
  for run in runs:
   rows.append({"name":run["name"],"condition":run["name"].rsplit("-s",1)[0],"seed":seed,
   "kind":run["kind"],"width":run["width"],"parameters":run["parameters"],"macs":run["conv_linear_macs"],
   "updates":run["updates"],"selected_epoch":run["selected_epoch"],
   "train_ce":run["selected_metrics"]["train"]["ce"],"val_ce":run["selected_metrics"]["val"]["ce"],
   "test_ce":run["selected_metrics"]["test"]["ce"],"test_accuracy":run["selected_metrics"]["test"]["accuracy"]})
  follow=read(OUT/"followups"/f"seed{seed}.json");prune.append({"seed":seed,**follow["channel_pruning"]})
  info=read(OUT/f"standard-c16-s{seed}.json");mask=np.load(OUT/"followups"/f"unstructured-mask-s{seed}.npz")["mask"]
  masks.append({"seed":seed,**follow["unstructured"],"layers":[{"name":r["name"],"shape":r["shape"],
      "slots":r["end"]-r["start"],"retained_slots":int(mask[r["start"]:r["end"]].sum())} for r in info["layout"]]})
  teacher=np.load(OUT/f"standard-c16-s{seed}.npz")["selected_test_logits"]
  hard=np.load(OUT/f"depthwise-c4-s{seed}.npz")["selected_test_logits"]
  for T in [1,4]:
   kd=np.load(OUT/"followups"/f"distill-T{T}-s{seed}.npz")["selected_test_logits"]
   ph=hard.argmax(1);pk=kd.argmax(1);pt=teacher.argmax(1)
   distill.append({"seed":seed,"T":T,"hard_wrong_kd_correct":int(np.sum((ph!=y)&(pk==y))),
     "hard_correct_kd_wrong":int(np.sum((ph==y)&(pk!=y))),"changed_predictions":int(np.sum(ph!=pk)),
     "teacher_correct_student_hard_wrong":int(np.sum((pt==y)&(ph!=y))),
     "teacher_correct_student_kd_wrong":int(np.sum((pt==y)&(pk!=y)))})
   if seed==17:
    for key,condition in [("improved",(ph!=y)&(pk==y)),("hurt",(ph==y)&(pk!=y))]:
     ids=np.flatnonzero(condition)[:8]
     a[f"kdT{T}_{key}_indices"]=ids;a[f"kdT{T}_{key}_images"]=raw["test_x"][ids]
     a[f"kdT{T}_{key}_truth"]=y[ids];a[f"kdT{T}_{key}_hard_logits"]=hard[ids]
     a[f"kdT{T}_{key}_teacher_logits"]=teacher[ids];a[f"kdT{T}_{key}_kd_logits"]=kd[ids]
 # Follow the actual four colors in the lecture frame at 00:50.
 classroom_weights=np.array([[.5,1.3,4.3,-.1],[.1,-.2,-1.2,.3],[1.,3.,-.4,.1],[-.5,-.1,-3.4,-5.]])
 classroom_codes=np.array([[1,2,2,0],[1,0,0,1],[1,2,0,1],[0,0,3,3]])
 classroom_book=np.array([-.4,.4,2.9,-4.2])
 means=np.array([classroom_weights[classroom_codes==k].mean() for k in range(4)])
 a.update(classroom_weights=classroom_weights,classroom_codes=classroom_codes,
          classroom_codebook=classroom_book,classroom_centroid_exact=means)
 lecture={"original_matrix":classroom_weights.tolist(),"codes":classroom_codes.tolist(),
 "printed_codebook":classroom_book.tolist(),"means_of_colored_groups":means.tolist(),
 "group_counts":[int(np.sum(classroom_codes==k)) for k in range(4)],
 "dense_bits":512,"two_bit_indices":32,"four_float32_centroids":128,"payload_ratio":3.2,
 "note":"Printed centroids -0.4 and 2.9 are rounded; blue and orange are exact means."}
 early=[read(OUT/"early-exit"/f"heads-s{s}.json") for s in [17,29,43]]
 summary={"main_and_followup_models":len(rows),"main_and_followup_updates":sum(x["updates"] for x in rows),
 "early_exit_head_runs":len(early),"early_exit_updates":sum(x["updates"] for x in early),
 "total_model_updates":sum(x["updates"] for x in rows)+sum(x["updates"] for x in early),
 "conditions":aggregate(rows,"condition"),"models":rows,"channel_pruning_immediate":prune,
 "unstructured_masks":masks,"distillation_prediction_changes":distill,"classroom_clustering":lecture,
 "early_exit":[{"seed":x["seed"],"head_parameters":x["head_parameter_count"],"selected_epoch":x["selected_epoch"],
 "threshold":x["selected_threshold"],"selected_val":x["selected_val"],"selected_test":x["selected_test"],
 "original_final":x["original_final_metrics"],"additional_full_path_macs":4320} for x in early],
 "deployment":read(OUT/"deployment/results.json"),"sparse_storage":read(OUT/"sparse-storage/results.json"),
 "timing":read(OUT/"timing/results.json"),"counts":read(OUT/"layer-costs.json")}
 np.savez_compressed(OUT/"analysis-arrays.npz",**a);write_json(OUT/"analysis.json",summary)
 # Keep convolutional features fixed and execute two actual factorized linear operations.
 data=load_data();model=SmallCNN("standard",16,17)
 saved=np.load(OUT/"standard-c16-s17.npz");assign(model,saved["selected"])
 feat=[]
 with torch.inference_mode():
  for begin in range(0,len(data["test_x"]),256):
   _,trace=model(data["test_x"][begin:begin+256],trace=True);feat.append(trace["h3"].flatten(1))
 features=torch.cat(feat)
 W=model.p["wf"].detach().numpy();bias=model.p["bf"].detach().numpy();u,s,vh=np.linalg.svd(W.astype(np.float64),full_matrices=False)
 lr=[];arrays={"features":features.numpy(),"full_weight":W,"bias":bias,"u":u,"singular_values":s,"vh":vh,
              "teacher_test_logits":saved["selected_test_logits"]}
 for rank in [1,2,4,8,10]:
  left=(u[:,:rank]*s[:rank]).astype(np.float32);right=vh[:rank].astype(np.float32)
  with torch.inference_mode():z=F.linear(F.linear(features,torch.from_numpy(right)),torch.from_numpy(left),torch.from_numpy(bias)).numpy()
  lr.append({"rank":rank,"classifier_weight_parameters":rank*(576+10),"classifier_biases":10,
    "model_parameters":29066-5760+rank*(576+10),"conv_linear_macs":1924992-5760+rank*(576+10),
    "relative_weight_error":float(np.linalg.norm(W-left@right)/np.linalg.norm(W)),
    "max_logit_difference":float(abs(z-saved["selected_test_logits"]).max()),"test":measure(z,y)})
  arrays[f"rank{rank}_left"]=left;arrays[f"rank{rank}_right"]=right;arrays[f"rank{rank}_test_logits"]=z
 folder=OUT/"low-rank";folder.mkdir(exist_ok=True)
 np.savez_compressed(folder/"results.npz",**arrays)
 write_json(folder/"results.json",{"teacher":"standard-c16-s17 selected","shape":[10,576],"ranks":lr,
 "implementation":"SVD in float64, factors cast to float32; two actual F.linear operations, no intermediate activation, original bias added after second operation",
 "full_model_parameters":29066,"full_classifier_weight_parameters":5760,
 "full_classifier_share":5760/29066,"full_test":measure(saved["selected_test_logits"],y),"training_updates":0})
 print(json.dumps({"models":len(rows),"total_updates":summary["total_model_updates"],"conditions":summary["conditions"],
 "low_rank":lr}),flush=True)
if __name__=="__main__":main()
