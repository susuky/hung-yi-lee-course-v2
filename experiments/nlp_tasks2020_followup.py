"""Evaluate frozen 600-step hotel models on partial requests and later corrections."""
import json
from pathlib import Path
import numpy as np
import torch
import nlp_tasks2020 as lab

BASE=lab.OUT
OUT=BASE/"followup"
TEMPLATES={
 "full_correction":{
  "ask":"我還沒決定是否訂{date}的{room}，住{stay}；只查空房。",
  "book":"空房我已經查過，請預訂{date}的{room}，住{stay}。",
  "cancel":"先前說要更改，現在請取消{date}的{room}，原本住{stay}。",
  "change":"我本來想取消，現在改成{date}的{room}住{stay}。"},
 "partial":{
  "ask":"請查{date}還有空房嗎？",
  "book":"我要預訂{room}。",
  "cancel":"請取消{date}的訂單。",
  "change":"房型改成{room}。"}
}
def run():
 torch.set_num_threads(2)
 dataset=json.loads((BASE/"dataset.json").read_text(encoding="utf-8"))
 vocab=dataset["vocab"];stoi={c:i for i,c in enumerate(vocab)}
 combos={}
 for row in dataset["data"]["test"]:combos[row["combo_id"]]=row["values"]
 rows=[]
 for group,templates in TEMPLATES.items():
  for ci,values in combos.items():
   for intent,template in templates.items():
    row=lab.render_record(template,values,intent,0,group,ci)
    row["id"]=f"{group}-{ci}-{intent}";rows.append(row)
 OUT.mkdir(parents=True,exist_ok=True);lab.OUT=OUT
 lab.save(OUT/"dataset.json",dict(templates=TEMPLATES,rows=rows,
   provenance="Authored after baseline training; frozen step600 weights; no retraining or checkpoint choice.",
   unseen_characters=sorted(set("".join(r["text"] for r in rows))-set(vocab))))
 models={}
 for kind in ["bow","gru"]:
  model=lab.HotelNLU(len(vocab),kind)
  model.load_state_dict(torch.load(BASE/f"{kind}-step600.pt",map_location="cpu",weights_only=True))
  models[kind]={group:lab.evaluate(model,[r for r in rows if r["split"]==group],stoi,kind+"-"+group) for group in TEMPLATES}
 report=dict(counts={group:sum(r["split"]==group for r in rows) for group in TEMPLATES},models=models,weights={k:(BASE/f"{k}-step600.pt").relative_to(lab.ROOT).as_posix() for k in models})
 lab.save(OUT/"results.json",report)
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,"font.size":11})
 fig,axes=plt.subplots(1,2,figsize=(11,4.4))
 for ax,group,title in zip(axes,TEMPLATES,["Later correction in full request","Only part of the slots supplied"]):
  for j,kind in enumerate(["bow","gru"]):
   vals=[models[kind][group][k] for k in ["intent_accuracy","span_f1","joint_exact_match"]]
   bars=ax.bar(np.arange(3)+(j-.5)*.34,vals,.34,label=kind,color=["#cc7042","#326fa8"][j])
   ax.bar_label(bars,labels=[f"{v:.1%}" for v in vals],fontsize=9,padding=3)
  ax.set(xticks=range(3),xticklabels=["Intent accuracy","Span F1","Joint exact"],ylim=(0,1.28),title=title)
  ax.grid(axis="y",alpha=.2);ax.legend()
 fig.tight_layout();fig.savefig(lab.FIG/"10-followup.png",dpi=150,bbox_inches="tight",facecolor="white");plt.close(fig)
 print(json.dumps(report,ensure_ascii=False),flush=True)
 return report
if __name__=="__main__":run()
