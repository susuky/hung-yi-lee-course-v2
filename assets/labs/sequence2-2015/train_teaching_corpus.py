"""Executed teaching corpus: all text, gold segments and dictionary are supplied here."""
from pathlib import Path
import argparse,json,time
import numpy as np
from segmental_examples import params,paths,features,plain,lse,triples,char_labels
CONFIG={"steps":500,"eta":0.12,"l2":0.03,"perceptron_epochs":25,"checkpoint_every":25}
RAW=[
("train","s00",[("這位","X"),("是","X"),("李宏毅","O"),("先生","X")]),
("train","s01",[("陳小明","O"),("老師","X")]),
("train","s02",[("王美玲","O"),("小姐","X")]),
("train","s03",[("林志遠","O"),("醫師","X")]),
("train","s04",[("張文傑","O"),("教授","X")]),
("train","s05",[("黃雅婷","O"),("同學","X")]),
("train","s06",[("李宏毅","O"),("來了","X")]),
("train","s07",[("陳小明","O"),("說話","X")]),
("train","s08",[("這位","X"),("是","X"),("老師","X")]),
("train","s09",[("先生","X"),("來了","X")]),
("train","s10",[("李子","X"),("很好","X"),("吃","X")]),
("train","s11",[("王府井","X"),("很美","X")]),
("train","s12",[("林間","X"),("有","X"),("小鳥","X")]),
("train","s13",[("這","X"),("是","X"),("張文傑","O")]),
("train","s14",[("黃雅婷","O"),("笑了","X")]),
("train","s15",[("請問","X"),("王美玲","O")]),
("validation","v00",[("楊書豪","O"),("先生","X")]),
("validation","v01",[("這位","X"),("是","X"),("林怡君","O")]),
("validation","v02",[("李文華","O"),("教授","X")]),
("validation","v03",[("陳麗芳","O"),("來了","X")]),
("validation","v04",[("王府井","X"),("真美","X")]),
("validation","v05",[("這位","X"),("同學","X")])]
WORDS=["這位","是","先生","老師","小姐","醫師","教授","同學","來了","說話","李子","很好","吃","王府井","很美","林間","有","小鳥","這","笑了","請問","真美"]
CHARACTERS="李宏毅先生陳小明王美玲林志遠張文傑黃雅婷楊書豪怡君華麗芳"
def corpus():
 c=params();c["lexicon"]=set(WORDS)|set(CHARACTERS);rows=[]
 for split,i,segments in RAW:
  x="".join(t for t,y in segments);b=0;gold=[]
  for t,y in segments:gold.append((b,b+len(t),y));b+=len(t)
  ps=paths(len(x),3)
  def F(p):
   base=features(x,p,c)[0];extra=sum(e-b-1 for b,e,y in p if y=="X" and x[b:e] in c["lexicon"])
   return np.r_[base,extra]
  allF=np.array([F(p) for p in ps]);g=F(gold)
  rows.append({"id":i,"split":split,"text":x,"gold":tuple(gold),"paths":ps,"features":allF,"gold_features":g})
 return c,rows
def metrics(rows,w,k):
 exact=correct=total=tp=fp=fn=0;loss=0.;predictions=[]
 for r in rows:
  F=r["features"][:,:k];s=F@w;maximum=float(s.max());ids=np.flatnonzero(np.isclose(s,maximum,rtol=0,atol=1e-12));j=int(ids[-1])
  pred=r["paths"][j];g=r["gold"]; same=pred==g
  gl=char_labels(g,len(r["text"]));pl=char_labels(pred,len(r["text"]));nt=sum(a==b for a,b in zip(gl,pl))
  gs={(b,e) for b,e,y in g if y=="O"};ps={(b,e) for b,e,y in pred if y=="O"}
  tp+=len(gs&ps);fp+=len(ps-gs);fn+=len(gs-ps);exact+=same;correct+=nt;total+=len(gl)
  nll=lse(s)-float(r["gold_features"][:k]@w);loss+=nll
  predictions.append({"id":r["id"],"text":r["text"],"gold":triples(g),"prediction":triples(pred),"gold_features":r["gold_features"][:k],
   "predicted_features":F[j],"score":maximum,"gold_score":float(r["gold_features"][:k]@w),"nll":nll,"exact":same,"correct_characters":nt,"characters":len(gl),"tied_maximizers":len(ids)})
 return {"examples":len(rows),"exact":exact,"exact_accuracy":exact/len(rows),"correct_characters":correct,"characters":total,"character_accuracy":correct/total,
         "name_tp":tp,"name_fp":fp,"name_fn":fn,"name_precision":tp/(tp+fp) if tp+fp else 0.,
         "name_recall":tp/(tp+fn) if tp+fn else 0.,"name_f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
         "mean_nll":loss/len(rows),"predictions":predictions}
def train_crf(rows,k,cfg):
 train=[r for r in rows if r["split"]=="train"];dev=[r for r in rows if r["split"]=="validation"]
 w=np.zeros(k);trace=[];checkpoints=[];best=(float("inf"),0,w.copy());start=time.perf_counter()
 for step in range(cfg["steps"]+1):
  if step%cfg["checkpoint_every"]==0 or step==cfg["steps"]:
   tm=metrics(train,w,k);vm=metrics(dev,w,k);checkpoints.append({"step":step,"weights":w.copy(),"train":tm,"validation":vm})
   if vm["mean_nll"]<best[0]:best=(vm["mean_nll"],step,w.copy())
  if step==cfg["steps"]:break
  grad=np.zeros(k);data_loss=0.;parts=[]
  for r in train:
   F=r["features"][:,:k];s=F@w;p=np.exp(s-lse(s));mean=p@F;g=mean-r["gold_features"][:k];nl=lse(s)-float(r["gold_features"][:k]@w)
   grad+=g;data_loss+=nl
   if step==0:parts.append({"id":r["id"],"gold_features":r["gold_features"][:k],"expected_features":mean,"gradient":g,"data_loss":nl})
  grad=grad/len(train)+cfg["l2"]*w;data_loss/=len(train)
  before=w.copy();w=w-cfg["eta"]*grad
  rec={"step":step+1,"weights_before":before,"data_loss":data_loss,"regularized_loss":data_loss+.5*cfg["l2"]*float(before@before),"gradient":grad,"weights_after":w.copy()}
  if step==0:rec["per_example"]=parts
  trace.append(rec)
 return {"features":k,"seconds":time.perf_counter()-start,"trace":trace,"checkpoints":checkpoints,"selection":"minimum validation mean NLL among displayed checkpoints",
         "selected_step":best[1],"selected_weights":best[2],"last_weights":w,"selected_train":metrics(train,best[2],k),"selected_validation":metrics(dev,best[2],k)}
def train_perceptron(rows,cfg):
 train=[r for r in rows if r["split"]=="train"];dev=[r for r in rows if r["split"]=="validation"]
 w=np.zeros(3);trace=[];epochs=[];start=time.perf_counter()
 for ep in range(cfg["perceptron_epochs"]):
  mistakes=0
  for r in train:
   F=r["features"][:,:3];s=F@w;j=int(np.flatnonzero(s==s.max())[-1]);pred=r["paths"][j];wrong=pred!=r["gold"]
   delta=r["gold_features"][:3]-F[j] if wrong else np.zeros(3);old=w.copy();w+=delta;mistakes+=wrong
   trace.append({"epoch":ep+1,"id":r["id"],"weights_before":old,"prediction":triples(pred),"gold_features":r["gold_features"][:3],"predicted_features":F[j],"delta":delta,"weights_after":w.copy(),"mistake":wrong})
  epochs.append({"epoch":ep+1,"mistakes":mistakes,"weights":w.copy(),"train":metrics(train,w,3),"validation":metrics(dev,w,3)})
 return {"features":3,"seconds":time.perf_counter()-start,"trace":trace,"epochs":epochs,"last_weights":w,"train":metrics(train,w,3),"validation":metrics(dev,w,3)}
def run(out,cfg=None):
 cfg={**CONFIG,**(cfg or {})};out=Path(out);out.mkdir(parents=True,exist_ok=True)
 c,rows=corpus();data={"origin":"本講義明列的22句自訂中文辨名資料；不對應原課未公布的訓練資料。",
 "dictionary_origin":"本檔WORDS與CHARACTERS是預先明列的小詞典，含人名用字與非人名詞；不從gold labels擷取。",
 "split":{"train":16,"validation":6},"config":cfg,"lexicon":sorted(c["lexicon"]),"surnames":sorted(c["surnames"]),"titles":sorted(c["titles"]),
 "feature4":"X標記且在詞典中的片段，累加(length−1)，即獎勵詞典詞內的字間連接。",
 "tie_rule":"exact equal maxima within enumeration order; metrics treats differences <=1e-12 as numeric ties",
 "examples":[{"id":r["id"],"split":r["split"],"text":r["text"],"gold":triples(r["gold"]),"gold_features":r["gold_features"],"candidates":len(r["paths"])} for r in rows]}
 (out/"data.json").write_text(json.dumps(plain(data),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 np.savez(out/"candidate-features.npz",**{r["id"]:r["features"] for r in rows})
 result={"config":cfg,"data":"data.json","crf3":train_crf(rows,3,cfg),"crf4":train_crf(rows,4,cfg),"perceptron3":train_perceptron(rows,cfg)}
 (out/"results.json").write_text(json.dumps(plain(result),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 return plain(result)
if __name__=="__main__":
 ap=argparse.ArgumentParser();ap.add_argument("--out",default="training");ap.add_argument("--config");a=ap.parse_args()
 cfg=json.loads(Path(a.config).read_text(encoding="utf-8")) if a.config else None;r=run(a.out,cfg)
 print(json.dumps({k:{"seconds":r[k]["seconds"],"selected_step":r[k].get("selected_step"),"validation":{z:r[k].get("selected_validation",r[k].get("validation"))[z] for z in ("exact","name_f1","mean_nll")}} for k in ("crf3","crf4","perceptron3")},ensure_ascii=False))
