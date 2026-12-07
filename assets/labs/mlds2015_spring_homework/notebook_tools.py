"""Notebook utilities for the three Spring 2015 homework lessons."""
from pathlib import Path
import copy,csv,json,sys,subprocess
import numpy as np
import pandas as pd
from IPython.display import display,Markdown,Image
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
for p in [HERE,HERE/"acoustic",HERE/"hw3"]:
 if str(p) not in sys.path:sys.path.insert(0,str(p))
import homework_examples as ex
import acoustic_lab as ac
GROUPS={
1:["frame_alignment","training_statistics","utterance_context","dnn_step","phone_marginal"],
2:["joint_feature_example","map_versions","viterbi_example","loss_augmented","perceptron_trace","phone_sequence","edit_distance"],
3:["five_option_bigram","class_softmax","rnn_step","perplexity_weighting","original_sample_score"]}
DEFAULTS={
1:{"output_name":"hw1-default","tiny_learning_rate":.2,"tiny_input_scale":1.,"context_radius":1,"held_out":[7.,6.,-2.],"phone_probabilities":{"aa":.3,"ao":.25,"b":.4,"sil":.05},"fixture_seed":2015,"fixture_noise":.65,"epochs":30,"batch_size":128,"learning_rate":.08,"momentum":.9,"l2":.001,"models":[["frame-24",24,0],["context-24",24,1],["context-48",48,1]]},
2:{"output_name":"hw2-default","emission_scale":1.,"transition_scale":1.,"hinge_learning_rate":.1,"perceptron_learning_rate":.5,"perceptron_epochs":10,"fixture_seed":2015,"fixture_noise":.65,"epochs":20,"perceptron_rate":.08,"hinge_rate":.02,"hinge_l2":.001},
3:{"output_name":"hw3-default","bigram_alpha":.5,"rnn_learning_rate":.1,"rnn_input_ids":[0,1,2],"rnn_target_ids":[1,2,4],"rnn_h0":[0.,0.],"class_target":"bird","class_logits":[.3,-.1,.2],"epochs":1,"batch_size":256,"hidden":32,"classes":64,"learning_rate":.15,"momentum":.9,"clip_norm":5.,"seed":2015,"threads":4,"monitor_sentences":512,"max_training_sentences":5120,"surface_alpha":.1}}
CUSTOM={
1:{"output_name":"hw1-custom","tiny_learning_rate":.12,"tiny_input_scale":.7,"context_radius":2,"held_out":[6.,2.,-1.],"phone_probabilities":{"aa":.2,"ao":.2,"b":.5,"sil":.1},"fixture_seed":2027,"fixture_noise":.8,"epochs":12,"batch_size":64,"learning_rate":.05,"momentum":.8,"l2":.002,"models":[["frame-16",16,0],["context-24",24,1],["context-32",32,2]]},
2:{"output_name":"hw2-custom","emission_scale":.7,"transition_scale":1.2,"hinge_learning_rate":.15,"perceptron_learning_rate":.3,"perceptron_epochs":6,"fixture_seed":2031,"fixture_noise":.75,"epochs":8,"perceptron_rate":.05,"hinge_rate":.015,"hinge_l2":.002},
3:{"output_name":"hw3-custom","bigram_alpha":.2,"rnn_learning_rate":.06,"rnn_input_ids":[2,0,3],"rnn_target_ids":[0,3,1],"rnn_h0":[.1,-.1],"class_target":"dog","class_logits":[.1,.4,-.2],"epochs":1,"batch_size":128,"hidden":24,"classes":32,"learning_rate":.08,"momentum":.7,"clip_norm":3.,"seed":2037,"threads":4,"monitor_sentences":384,"max_training_sentences":3072,"surface_alpha":.2}}
for _cfg in [DEFAULTS[3], CUSTOM[3]]:
 _cfg["rnn_parameters"]=json.loads((HERE/"data.json").read_text(encoding="utf-8"))["rnn_step"]["parameters"]
def load(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def save(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(ex.serial(value),ensure_ascii=False,indent=2),encoding="utf-8")
def path_values(value,prefix=""):
 if isinstance(value,dict):
  for k,v in value.items():yield from path_values(v,f"{prefix}.{k}" if prefix else str(k))
 elif isinstance(value,(list,tuple,np.ndarray)):
  for i,v in enumerate(value):yield from path_values(v,f"{prefix}[{i}]")
 else:
  v=ex.serial(value);yield {"path":prefix,"value":v,"type":type(v).__name__}
def begin(hw,config):
 out=HERE/"runs"/config["output_name"];out.mkdir(parents=True,exist_ok=True);(out/"csv").mkdir(exist_ok=True);save(out/"config.json",config)
 pd.set_option("display.max_columns",None);pd.set_option("display.max_rows",None);pd.set_option("display.max_colwidth",None);pd.set_option("display.float_format",lambda x:f"{x:.9g}")
 return out
def table(out,name,rows,columns=None,index=False):
 frame=rows.copy() if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows,columns=columns)
 frame.to_csv(Path(out)/"csv"/(name+".csv"),index=index,float_format="%.17g")
 display(frame);return frame
def complete(out,hw,math_results,training,figures):
 report={"homework":hw,"config":load(Path(out)/"config.json"),"math":math_results,"training":training,"figures":figures}
 save(Path(out)/"run_results.json",report)
 files=sorted((Path(out)/"csv").glob("*.csv"))
 display(Markdown("本輪完整結果："+chr(96)+str(Path(out).relative_to(ROOT)/"run_results.json")+chr(96)+"。CSV 共 "+str(len(files))+" 份；圖片與模型也在同一個 run 目錄。"))
 return report
def math_run(hw,cfg,out):
 d=load(HERE/"data.json")
 if hw==1:
  d["dnn_step"]["learning_rate"]=cfg["tiny_learning_rate"];d["dnn_step"]["x"]=(np.asarray(d["dnn_step"]["x"])*cfg["tiny_input_scale"]).tolist()
  d["utterance_context"]["radius"]=cfg["context_radius"];d["training_statistics"]["held_out"]=[cfg["held_out"]]
  d["phone_marginal"]["probabilities"]=cfg["phone_probabilities"]
 elif hw==2:
  for key in ["viterbi_example","loss_augmented"]:
   d[key]["emission"]=(np.asarray(d[key]["emission"])*cfg["emission_scale"]).tolist();d[key]["transition"]=(np.asarray(d[key]["transition"])*cfg["transition_scale"]).tolist()
  d["loss_augmented"]["learning_rate"]=cfg["hinge_learning_rate"];d["perceptron_trace"]["learning_rate"]=cfg["perceptron_learning_rate"];d["perceptron_trace"]["epochs"]=cfg["perceptron_epochs"]
 else:
  d["five_option_bigram"]["alpha"]=cfg["bigram_alpha"];d["rnn_step"].update({"learning_rate":cfg["rnn_learning_rate"],"input_ids":cfg["rnn_input_ids"],"target_ids":cfg["rnn_target_ids"],"h0":cfg["rnn_h0"]})
  d["rnn_step"]["parameters"]=cfg["rnn_parameters"]
  d["class_softmax"].update({"target":cfg["class_target"],"class_logits":cfg["class_logits"]})
 result={}
 for key in GROUPS[hw]:
  result[key]=ex.serial(ex.original_sample_score(ROOT) if key=="original_sample_score" else getattr(ex,key)(d[key]))
  pd.DataFrame(path_values(result[key])).to_csv(Path(out)/"csv"/(key+"-all-values.csv"),index=False,float_format="%.17g")
 save(Path(out)/"math-results.json",result)
 return result
def parameter_rows(result):
 b=result["before"];rows=[]
 for key,value in b["parameters"].items():
  a=np.asarray(value);g=np.asarray(b["gradients"][key]);u=np.asarray(result["updated_parameters"][key])
  for ix in np.ndindex(a.shape):rows.append({"parameter":key+"["+",".join(map(str,ix))+"]","before":a[ix],"gradient":g[ix],"after":u[ix]})
 return rows
def run_acoustic(hw,cfg,out):
 root=Path(out)/"acoustic";meta=ac.fixture(root/"data",cfg["fixture_seed"],cfg["fixture_noise"]);data,_=ac.load_fixture(root/"data");results={}
 if hw==1:
  for name,h,r in cfg["models"]:
   c={"hidden":h,"radius":r,"epochs":cfg["epochs"],"batch_size":cfg["batch_size"],"learning_rate":cfg["learning_rate"],"momentum":cfg["momentum"],"l2":cfg["l2"],"seed":cfg["fixture_seed"]}
   results[name]=ac.train_mlp(data,root/name,c)
  selected=max(results,key=lambda k:results[k]["results"]["validation"]["frame_accuracy"])
 else:
  for method in ["perceptron","hinge"]:
   c={"method":method,"epochs":cfg["epochs"],"learning_rate":cfg["perceptron_rate"] if method=="perceptron" else cfg["hinge_rate"],"l2":0. if method=="perceptron" else cfg["hinge_l2"],"seed":cfg["fixture_seed"]}
   results[method]=ac.train_sequence(data,root/method,c)
  selected=min(results,key=lambda k:results[k]["results"]["validation"]["symbol_error_rate"])
 report={"origin":meta["origin"],"data":meta["counts"],"speaker_split":meta["speakers"],"selected":selected,"models":results}
 save(Path(out)/"training-results.json",report)
 for name,r in results.items():
  for key in ["history","steps","events"]:
   if key in r:
    rows=[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in r[key]]
    pd.DataFrame(rows).to_csv(Path(out)/"csv"/(name+"-"+key+".csv"),index=False,float_format="%.17g")
  for split in ["train","validation","test"]:
   pd.DataFrame(r["results"][split]["predictions"]).to_csv(Path(out)/"csv"/(name+"-"+split+"-utterances.csv"),index=False,float_format="%.17g")
 submission=root/"submission";submission.mkdir(exist_ok=True)
 if hw==1:
  args=["frames","--ark",str(root/"data/test.ark"),"--model",str(root/selected/"best.npz"),"--config",str(root/selected/"results.json"),"--out",str(submission/"hw1-frame-predictions.csv"),"--decision","map-argmax48"]
 else:args=["sequence","--ark",str(root/"data/test.ark"),"--model",str(root/selected/"best.npz"),"--out",str(submission/"hw2-phone-sequences.csv")]
 call=subprocess.run([sys.executable,str(HERE/"acoustic/submission.py")]+args,capture_output=True,text=True,check=True)
 (submission/"cli-output.txt").write_text(call.stdout,encoding="utf-8")
 report["submission"]=(submission/("hw1-frame-predictions.csv" if hw==1 else "hw2-phone-sequences.csv")).as_posix();save(Path(out)/"training-results.json",report)
 return report
def acoustic_comparison(training):
 return [{"model":name,"best_epoch":r["best_epoch"],"validation_frames":r["results"]["validation"]["frames"],"validation_correct":r["results"]["validation"]["frame_correct"],"validation_SER":r["results"]["validation"]["symbol_error_rate"],"test_frames":r["results"]["test"]["frames"],"test_correct":r["results"]["test"]["frame_correct"],"test_edit_distance":r["results"]["test"]["edit_distance"],"test_reference_symbols":r["results"]["test"]["reference_symbols"],"test_SER":r["results"]["test"]["symbol_error_rate"],"test_exact":r["results"]["test"]["utterance_exact"],"seconds":r["seconds"]} for name,r in training["models"].items()]
def run_language(cfg,out):
 from train_language_model import train
 from evaluate_choices import score
 from lexicalize_scores import lexicalize
 keys=["epochs","batch_size","hidden","classes","learning_rate","momentum","clip_norm","seed","threads","monitor_sentences","max_training_sentences"]
 out=Path(out);data=HERE/"hw3/data";source=ROOT/"sources/data/ml2015-spring-hw3/original"
 training=train(data,out/"language", {k:cfg[k] for k in keys})
 evaluation=score(data,out/"language",HERE/"hw3/count-model",source,out/"evaluation",cfg["threads"])
 surface=lexicalize(data,source,out/"evaluation",out/"surface-evaluation",cfg["surface_alpha"])
 pd.DataFrame(training["monitors"]).to_csv(out/"csv"/"current-monitor.csv",index=False,float_format="%.17g")
 report={"training":training,"mapped_evaluation":evaluation,"surface_evaluation":surface}
 save(out/"training-results.json",report);return report
def shown_figure(out,manifest,name):
 item=next(x for x in manifest if x["id"]==name);display(Image(filename=str(Path(out)/"figures"/item["filename"])));return item
