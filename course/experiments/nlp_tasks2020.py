"""DLHLP 2020 NLP tasks: authored hotel utterances, intent + BIO tagging."""
import argparse, json, math, random, string, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/nlp-tasks-2020"
FIG = ROOT / "assets/diagrams/nlp-tasks-2020"
SEED = 20261114
INTENTS = ["ask", "book", "cancel", "change"]
TAGS = ["O", "B-DATE", "I-DATE", "B-STAY", "I-STAY", "B-ROOM", "I-ROOM"]
DATES = ["9月9日", "9月12日", "9月15日", "9月18日", "10月2日", "10月5日", "10月8日", "10月11日"]
STAYS = ["一晚", "兩晚", "三晚"]
ROOMS = ["單人房", "雙人房", "家庭房"]
TRAIN_TEMPLATES = {
 "ask": ["請查{date}的{room}還有空房嗎？預計住{stay}。",
         "{date}，{room}，{stay}；先不要預訂，請查空房。",
         "想問{room}的空房，{date}入住，住{stay}。",
         "住{stay}，{date}入住，房型{room}；幫我查一下。"],
 "book": ["我要預訂{date}的{room}，住{stay}。",
          "{date}，{room}，{stay}；先不要查空房，請預訂。",
          "幫我訂{room}，入住{date}，住{stay}。",
          "住{stay}，{date}入住，房型{room}；幫我預訂。"],
 "cancel": ["請取消{date}的{room}，原本住{stay}。",
            "{date}，{room}，{stay}；先不要更改，請取消。",
            "不要原來的{room}了，{date}入住、住{stay}的訂單請取消。",
            "住{stay}，{date}入住，房型{room}；幫我取消。"],
 "change": ["請把房間改成{room}，入住{date}，住{stay}。",
            "{date}，{room}，{stay}；先不要取消，請更改。",
            "我要更改訂單：{date}入住，{room}，住{stay}。",
            "住{stay}，{date}入住，房型{room}；幫我更改。"]
}
OOD_TEMPLATES = {
 "ask": ["請先查空房，不要預訂：{room}，{date}，住{stay}。",
         "我還沒決定要訂，請查{date}的{room}能否住{stay}。"],
 "book": ["請先預訂，不要查空房：{room}，{date}，住{stay}。",
          "我已決定要訂，請訂{date}的{room}，住{stay}。"],
 "cancel": ["請先取消，不要更改：{room}，{date}，原本住{stay}。",
            "原訂{date}的{room}，住{stay}；現在要取消。"],
 "change": ["請先更改，不要取消：{room}，{date}，住{stay}。",
            "原訂要改成{date}的{room}，住{stay}；現在要更改。"]
}
CONFIG = dict(seed=SEED, updates=600, batch_size=24, learning_rate=0.003,
 embedding=24, hidden_per_direction=32, cpu_threads=2,
 loss="mean intent CE + mean nonpadding BIO CE",
 checkpoint_policy="Fixed steps 0, 100 and 600; no checkpoint selected on dev/test.",
 provenance="Author-created Traditional Chinese hotel templates; held-out combinations and wording.")
def save(path, obj):
 path.parent.mkdir(parents=True, exist_ok=True)
 path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
def render_record(template, values, intent, template_id, split, combo_id):
 text=""; spans=[]
 for literal, field, fmt, conv in string.Formatter().parse(template):
  text += literal
  if field:
   start=len(text); text += values[field]
   spans.append(dict(start=start,end=len(text),type={"date":"DATE","stay":"STAY","room":"ROOM"}[field],value=values[field]))
 tags=[0]*len(text)
 for sp in spans:
  tags[sp["start"]]=TAGS.index("B-"+sp["type"])
  for i in range(sp["start"]+1,sp["end"]): tags[i]=TAGS.index("I-"+sp["type"])
 return dict(text=text, intent=INTENTS.index(intent),intent_name=intent,tags=tags,spans=spans,
             template_id=template_id,split=split,combo_id=combo_id,values=values)
def build_dataset():
 combos=[dict(date=d,stay=n,room=r) for d in DATES for n in STAYS for r in ROOMS]
 order=list(range(len(combos))); random.Random(SEED).shuffle(order)
 splits={"train":order[:48],"dev":order[48:60],"test":order[60:],"unseen_wording":order[60:]}
 data={}
 for split,ids in splits.items():
  templates=OOD_TEMPLATES if split=="unseen_wording" else TRAIN_TEMPLATES
  rows=[]
  for ci in ids:
   for intent in INTENTS:
    for ti,template in enumerate(templates[intent]):
     row=render_record(template,combos[ci],intent,ti,split,ci)
     row["id"]=f"{split}-{ci}-{intent}-{ti}"; rows.append(row)
  data[split]=rows
 vocab=["<PAD>","<UNK>"]+sorted(set("".join(r["text"] for r in data["train"])))
 stoi={c:i for i,c in enumerate(vocab)}
 report=dict(config=CONFIG,intents=INTENTS,tags=TAGS,vocab=vocab,split_combo_ids=splits,
             counts={k:len(v) for k,v in data.items()},max_lengths={k:max(len(r["text"]) for r in v) for k,v in data.items()},
             unseen_characters={k:sorted(set("".join(r["text"] for r in v))-set(vocab)) for k,v in data.items()},
             data=data)
 save(OUT/"dataset.json",report)
 return data,vocab,stoi
def batch(rows,stoi):
 lengths=torch.tensor([len(r["text"]) for r in rows],dtype=torch.long)
 x=torch.zeros(len(rows),int(lengths.max()),dtype=torch.long)
 y=torch.full_like(x,-100)
 for i,r in enumerate(rows):
  n=len(r["text"]);x[i,:n]=torch.tensor([stoi.get(c,1) for c in r["text"]]);y[i,:n]=torch.tensor(r["tags"])
 return x,lengths,torch.tensor([r["intent"] for r in rows]),y
class HotelNLU(nn.Module):
 def __init__(self,vocab_size,kind):
  super().__init__();self.kind=kind
  self.embedding=nn.Embedding(vocab_size,24,padding_idx=0)
  if kind=="gru":
   self.encoder=nn.GRU(24,32,batch_first=True,bidirectional=True)
   self.attention=nn.Linear(64,1,bias=False);dim=64
  else: dim=24
  self.intent_head=nn.Linear(dim,4);self.tag_head=nn.Linear(dim,7)
 def forward(self,x,lengths):
  h=self.embedding(x);mask=torch.arange(x.shape[1])[None,:]<lengths[:,None]
  if self.kind=="gru":
   p=pack_padded_sequence(h,lengths.cpu(),batch_first=True,enforce_sorted=False)
   h,_=self.encoder(p);h,_=pad_packed_sequence(h,batch_first=True,total_length=x.shape[1])
   a=torch.softmax(self.attention(h).squeeze(-1).masked_fill(~mask,-1e9),dim=1)
  else: a=mask.float()/lengths[:,None]
  pooled=(h*a[:,:,None]).sum(1)
  return self.intent_head(pooled),self.tag_head(h),a
def chunks(tags):
 spans=[];start=None;typ=None
 for i,tagid in enumerate(list(tags)+[0]):
  tag=TAGS[int(tagid)]
  prefix,newtyp=(tag.split("-",1) if tag!="O" else ("O",None))
  continues=prefix=="I" and typ==newtyp and start is not None
  if start is not None and not continues:
   spans.append((typ,start,i));start=None;typ=None
  if prefix in ("B","I") and not continues:
   start=i;typ=newtyp
 return spans
def summarize(rows,ip,tp):
 correct=token_correct=tokens=tp_n=pred_n=gold_n=joint=exact_slots=invalid=0
 cm=np.zeros((4,4),dtype=int);records=[]
 for r,ii,tt in zip(rows,ip,tp):
  truth=r["intent"];tt=list(map(int,tt[:len(r["text"])]));ii=int(ii)
  gs=set(chunks(r["tags"]));ps=set(chunks(tt))
  correct+=ii==truth;cm[truth,ii]+=1
  token_correct+=sum(a==b for a,b in zip(tt,r["tags"]));tokens+=len(tt)
  tp_n+=len(ps&gs);pred_n+=len(ps);gold_n+=len(gs)
  exact_slots+=ps==gs;joint+=ii==truth and ps==gs
  for j,t in enumerate(tt):
   if TAGS[t].startswith("I-") and (j==0 or TAGS[tt[j-1]] not in ("B-"+TAGS[t][2:],"I-"+TAGS[t][2:])):invalid+=1
  records.append(dict(id=r["id"],text=r["text"],gold_intent=INTENTS[truth],pred_intent=INTENTS[ii],
   gold_spans=[dict(type=t,start=a,end=b,value=r["text"][a:b]) for t,a,b in sorted(gs)],
   pred_spans=[dict(type=t,start=a,end=b,value=r["text"][a:b]) for t,a,b in sorted(ps)],
   pred_tags=tt,joint_correct=ii==truth and ps==gs))
 precision=tp_n/pred_n if pred_n else 0.;recall=tp_n/gold_n if gold_n else 0.
 f1=2*tp_n/(pred_n+gold_n) if pred_n+gold_n else 0.
 return dict(n=len(rows),intent_correct=correct,intent_accuracy=correct/len(rows),
  tokens=tokens,token_correct=token_correct,token_accuracy=token_correct/tokens,
  span_tp=tp_n,predicted_spans=pred_n,gold_spans=gold_n,span_precision=precision,span_recall=recall,span_f1=f1,
  exact_slots=exact_slots,slot_exact_match=exact_slots/len(rows),joint_correct=joint,joint_exact_match=joint/len(rows),
  illegal_i_starts=invalid,intent_confusion=cm.tolist()),records
def evaluate(model,rows,stoi,prefix):
 model.eval();maxlen=max(len(r["text"]) for r in rows)
 ils=np.empty((len(rows),4),np.float32);tls=np.zeros((len(rows),maxlen,7),np.float32);att=np.zeros((len(rows),maxlen),np.float32)
 with torch.no_grad():
  for offset in range(0,len(rows),64):
   part=rows[offset:offset+64];x,l,iy,ty=batch(part,stoi)
   il,tl,a=model(x,l);b=len(part);n=x.shape[1]
   ils[offset:offset+b]=il.numpy();tls[offset:offset+b,:n]=tl.numpy();att[offset:offset+b,:n]=a.numpy()
 metrics,records=summarize(rows,ils.argmax(1),tls.argmax(2))
 np.savez_compressed(OUT/(prefix+"-forward.npz"),intent_logits=ils,tag_logits=tls,attention=att,lengths=np.array([len(r["text"]) for r in rows]))
 save(OUT/(prefix+"-predictions.json"),records)
 return metrics
def train_model(kind,data,vocab,stoi,updates=600):
 torch.manual_seed(SEED);rng=random.Random(SEED+31);model=HotelNLU(len(vocab),kind)
 opt=torch.optim.Adam(model.parameters(),lr=CONFIG["learning_rate"]);history=[];results={}
 t0=time.perf_counter()
 for step in range(updates+1):
  if step in sorted(set([0,100,updates])):
   torch.save(model.state_dict(),OUT/f"{kind}-step{step}.pt")
   results[str(step)]={split:evaluate(model,rows,stoi,f"{kind}-step{step}-{split}") for split,rows in data.items()}
   print(kind,step,json.dumps({s:{k:v[k] for k in ["intent_accuracy","span_f1","joint_exact_match"]} for s,v in results[str(step)].items()}),flush=True)
  if step==updates:break
  model.train();rows=[data["train"][rng.randrange(len(data["train"]))] for _ in range(CONFIG["batch_size"])]
  x,l,iy,ty=batch(rows,stoi);il,tl,_=model(x,l)
  li=nn.functional.cross_entropy(il,iy);lt=nn.functional.cross_entropy(tl.flatten(0,1),ty.flatten(),ignore_index=-100)
  loss=li+lt;opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
  history.append(dict(step=step+1,intent_loss=float(li.detach()),tag_loss=float(lt.detach()),total_loss=float(loss.detach())))
 info=dict(kind=kind,parameters=sum(p.numel() for p in model.parameters()),updates=updates,elapsed_seconds=time.perf_counter()-t0,history=history,checkpoints=results)
 save(OUT/f"{kind}-results.json",info);return model,info
def word_order_comparison(models,stoi):
 values=dict(date="9月9日",stay="兩晚",room="雙人房")
 rows=[render_record(TRAIN_TEMPLATES[it][1],values,it,1,"contrast",-1) for it in INTENTS]
 comparisons=[]
 for a,b in [(0,1),(2,3)]:
  comparisons.append(dict(left=rows[a]["text"],right=rows[b]["text"],same_character_counts=Counter(rows[a]["text"])==Counter(rows[b]["text"])))
 predictions={}
 for kind,model in models.items():
  model.eval()
  with torch.no_grad():
   x,l,_,_=batch(rows,stoi);il,tl,_=model(x,l);prob=il.softmax(-1).numpy()
  predictions[kind]=dict(probabilities=prob.tolist(),predicted_intents=[INTENTS[i] for i in prob.argmax(1)],same_bag_probability_max_differences=[float(np.abs(prob[a]-prob[b]).max()) for a,b in [(0,1),(2,3)]])
 out=dict(rows=rows,pairs=comparisons,models=predictions);save(OUT/"word-order-comparison.json",out);return out
def figures(results,contrast):
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,"font.size":11})
 FIG.mkdir(parents=True,exist_ok=True)
 paths=[]
 def finish(fig,name):
  p=FIG/name;fig.savefig(p,dpi=150,bbox_inches="tight",facecolor="white");plt.close(fig);paths.append(p.relative_to(ROOT).as_posix())
 fig,axes=plt.subplots(1,2,figsize=(12,4.1))
 for kind,color in [("bow","#cc7042"),("gru","#326fa8")]:
  hist=results[kind]["history"]
  for ax,key,title in zip(axes,["intent_loss","tag_loss"],["Intent cross-entropy","BIO cross-entropy"]):
   v=np.array([r[key] for r in hist]);smooth=np.convolve(v,np.ones(20)/20,mode="valid")
   ax.plot(np.arange(20,len(v)+1),smooth,label=kind,color=color);ax.set(xlabel="Update",ylabel="Mean loss",title=title);ax.grid(alpha=.2);ax.legend()
 finish(fig,"01-training.png")
 fig,axes=plt.subplots(1,2,figsize=(12,4.4))
 metrics=["intent_accuracy","span_f1","joint_exact_match"]
 for ax,split,title in zip(axes,["test","unseen_wording"],["Unseen combinations","Unseen wording + combinations"]):
  for j,kind in enumerate(["bow","gru"]):
   vals=[results[kind]["checkpoints"]["600"][split][k] for k in metrics]
   bars=ax.bar(np.arange(3)+(j-.5)*.34,vals,.34,label=kind,color=["#cc7042","#326fa8"][j])
   ax.bar_label(bars,labels=[f"{v:.1%}" for v in vals],fontsize=9,padding=3)
  ax.set(xticks=np.arange(3),xticklabels=["Intent accuracy","Span F1","Joint exact"],ylim=(0,1.28),title=title);ax.legend(loc="upper right");ax.grid(axis="y",alpha=.2)
 finish(fig,"02-heldout-results.png")
 fig,axes=plt.subplots(1,2,figsize=(10,4.8),sharey=True)
 for ax,kind in zip(axes,["bow","gru"]):
  a=np.array(contrast["models"][kind]["probabilities"]);im=ax.imshow(a,vmin=0,vmax=1,cmap="Blues")
  ax.set(xticks=range(4),xticklabels=INTENTS,yticks=range(4),yticklabels=["Ask after do-not-book","Book after do-not-ask","Cancel after do-not-change","Change after do-not-cancel"],title=kind)
  for i in range(4):
   for j in range(4):ax.text(j,i,f"{a[i,j]:.3f}",ha="center",va="center",color="white" if a[i,j]>.55 else "#153048",fontsize=10)
 axes[1].tick_params(axis="y",labelleft=False)
 fig.colorbar(im,ax=axes.ravel().tolist(),label="Intent probability",shrink=.75)
 finish(fig,"03-word-order.png")
 dataset=json.loads((OUT/"dataset.json").read_text(encoding="utf-8"))
 rows=dataset["data"]["unseen_wording"];pred=json.loads((OUT/"gru-step600-unseen_wording-predictions.json").read_text(encoding="utf-8"))
 ix=next((i for i,p in enumerate(pred) if not p["joint_correct"]),0);r=rows[ix]
 forward=np.load(OUT/"gru-step600-unseen_wording-forward.npz");a=forward["tag_logits"][ix,:len(r["text"])];a=np.exp(a-a.max(1,keepdims=True));a/=a.sum(1,keepdims=True)
 fig,ax=plt.subplots(figsize=(max(10,len(r["text"])*.3),4.3));im=ax.imshow(a.T,vmin=0,vmax=1,cmap="Blues",aspect="auto")
 ax.set(xticks=range(len(r["text"])),xticklabels=list(r["text"]),yticks=range(7),yticklabels=TAGS,title=f"Unseen wording example {ix}: BIO probabilities",xlabel="Character position");ax.tick_params(axis="x",labelsize=10)
 fig.colorbar(im,ax=ax,shrink=.85,label="Probability");finish(fig,"04-token-probabilities.png")
 fig,axes=plt.subplots(1,2,figsize=(10,4.6),sharey=True)
 common_max=max(max(row) for split in ["test","unseen_wording"] for row in results["gru"]["checkpoints"]["600"][split]["intent_confusion"])
 for ax,split in zip(axes,["test","unseen_wording"]):
  a=np.array(results["gru"]["checkpoints"]["600"][split]["intent_confusion"]);im=ax.imshow(a,vmin=0,vmax=common_max,cmap="Blues")
  ax.set(xticks=range(4),xticklabels=INTENTS,yticks=range(4),yticklabels=INTENTS,title=split,xlabel="Predicted",ylabel="Gold" if ax is axes[0] else "")
  for i in range(4):
   for j in range(4):ax.text(j,i,str(a[i,j]),ha="center",va="center",color="white" if a[i,j]>common_max*.55 else "#153048")
 axes[1].tick_params(axis="y",labelleft=False)
 fig.colorbar(im,ax=axes.ravel().tolist(),label="Utterances (shared scale)",shrink=.8);finish(fig,"05-intent-confusion.png")
 save(OUT/"figures.json",dict(paths=paths,token_example_index=ix,token_example_id=r["id"],token_example_prediction=pred[ix]))
 return paths
def run(updates=600):
 torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True);data,vocab,stoi=build_dataset();models={};results={}
 for kind in ["bow","gru"]:models[kind],results[kind]=train_model(kind,data,vocab,stoi,updates)
 contrast=word_order_comparison(models,stoi)
 report=dict(config={**CONFIG,"updates":updates},versions=dict(torch=torch.__version__,numpy=np.__version__),models=results,contrast=contrast)
 save(OUT/"results.json",report)
 if updates==600:figures(results,contrast)
 print("COMPLETE",json.dumps(dict(counts={k:len(v) for k,v in data.items()},parameters={k:v["parameters"] for k,v in results.items()},updates=updates,output=str(OUT)),ensure_ascii=False),flush=True)
 return report
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--updates",type=int,default=600);args=p.parse_args();run(args.updates)
