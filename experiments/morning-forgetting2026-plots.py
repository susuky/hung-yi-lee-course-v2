from pathlib import Path
import json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/morning-forgetting2026"
ASSET=ROOT/"assets/experiments/morning-forgetting2026";ASSET.mkdir(parents=True,exist_ok=True)
study=json.loads((OUT/"small-study-results.json").read_text(encoding="utf-8"))
data=json.loads((OUT/"data-analysis.json").read_text(encoding="utf-8"))
font=Path(r"C:\Windows\Fonts\msjh.ttc")
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({"font.family":font_manager.FontProperties(fname=str(font)).get_name(),
 "font.size":11,"axes.spines.top":False,"axes.spines.right":False,
 "axes.unicode_minus":False,"figure.facecolor":"#f8fafc","axes.facecolor":"white",
 "savefig.facecolor":"#f8fafc"})
colors=["#086e9a","#c96b19","#8063bc"]
names=["原始答案｜2e-4","原始答案｜2e-5","改寫答案｜2e-4"]
def finish(fig,name):
 fig.savefig(ASSET/name,dpi=150,bbox_inches="tight")
 plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11.5,4.6))
for ax,key,title in [(axs[0],"answer_characters","解答字元數"),(axs[1],"answer_tokens_smollm2","解答 token 數（SmolLM2）")]:
 x=np.arange(2)
 for offset,stat,color in [(-.17,"mean","#086e9a"),(.17,"median","#8063bc")]:
  vals=[data["lengths"][kind][key][stat] for kind in ["original","refined"]]
  bars=ax.bar(x+offset,vals,width=.3,label={"mean":"平均","median":"中位數"}[stat],color=color)
  ax.bar_label(bars,labels=[f"{v:.2f}" for v in vals],padding=4)
 ax.set_xticks(x,["原始答案","改寫答案"]);ax.set_title(title);ax.set_ylim(0, max(data["lengths"]["refined"][key]["mean"],data["lengths"]["original"][key]["mean"])*1.28)
 ax.legend(frameon=False);ax.grid(axis="y",alpha=.18)
fig.suptitle("同一批 7,472 題：改寫答案平均較長",fontsize=16,x=.05,ha="left")
fig.text(.05,-.03,"原始 train 多出的 1 題未計入配對比較；token 長度只計解答文字。",fontsize=10,color="#475569")
fig.tight_layout(rect=[0,0,1,.92]);finish(fig,"answer-lengths.png")
fig,axs=plt.subplots(1,2,figsize=(12,4.9))
for idx,(run,color,name) in enumerate(zip(study["runs"],colors,names)):
 x=[r["step"] for r in run["snapshots"]]
 for ax,key,title in [(axs[0],"math_heldout","16 題數學：原始參考解答的 token CE"),(axs[1],"old_english_continuations","10 句英文接句：目標 token CE")]:
  y=[r[key]["target_token_ce"] for r in run["snapshots"]]
  ax.plot(x,y,"o-",label=name,color=color,lw=2,ms=5)
  ax.annotate(f"{y[-1]:.4f}",(32,y[-1]),xytext=(6,[-2,3,-4][idx]),textcoords="offset points",color=color,fontsize=10)
  ax.set_title(title,fontsize=12);ax.set_xlabel("參數更新次數");ax.set_xticks([0,8,16,32]);ax.set_xlim(-1,38);ax.grid(alpha=.18);ax.set_ylabel("交叉熵（越低越好）")
axs[0].legend(frameon=False,loc="lower left",fontsize=10)
fig.suptitle("相同 48 題、32 次更新：新舊兩組輸入分開量測",fontsize=16,x=.05,ha="left")
fig.text(.05,-.02,"數學評估含 1,895 個答案 target token；英文接句含 21 個 target token。所有組別使用相同評估文字。",fontsize=10,color="#475569")
fig.tight_layout(rect=[0,0,1,.92]);finish(fig,"checkpoint-losses.png")
labels=["法國首都","hot 的相反詞","三角形邊數","一週天數","child 的複數","幼貓名稱","最大行星","地球繞行對象","晴天天空顏色","結冰溫標"]
fig,ax=plt.subplots(figsize=(11.5,6.8))
base=np.array(study["runs"][0]["snapshots"][0]["old_english_continuations"]["per_example_ce"])
for i,(run,color,name) in enumerate(zip(study["runs"],colors,names)):
 end=np.array(run["snapshots"][-1]["old_english_continuations"]["per_example_ce"])
 ax.scatter(end-base,np.arange(10)+(i-1)*.18,color=color,label=name,s=43)
ax.axvline(0,color="#334155",lw=1)
ax.set_yticks(np.arange(10),labels);ax.invert_yaxis();ax.grid(axis="x",alpha=.18)
ax.set_xlabel("最後 CE - 訓練前 CE    ← 降低（較好）                 升高（較差） →")
ax.set_title("平均值之外：同一組更新，十個接句各有不同變化",loc="left",fontsize=16,pad=18)
ax.legend(frameon=False,loc="lower left")
fig.tight_layout();finish(fig,"old-task-changes.png")
fig,ax=plt.subplots(figsize=(10.8,4.8))
tokens=[r["processed_target_tokens"] for r in study["runs"]]
bars=ax.barh(names,tokens,color=colors,height=.5);ax.invert_yaxis()
ax.bar_label(bars,labels=[f"{v:,} tokens" for v in tokens],padding=7)
ax.set_xlim(0,max(tokens)*1.25);ax.set_xlabel("訓練時實際計入下一 token loss 的 token 數")
ax.set_title("每組都讀 128 題次，文字長度讓計算量不同",loc="left",fontsize=16,pad=16)
ax.grid(axis="x",alpha=.18)
fig.text(.12,-.03,"32 updates × 4 microbatches；每個 microbatch 1 題。完整序列包含題目、解答與 EOS。",fontsize=10,color="#475569")
fig.tight_layout();finish(fig,"token-budget.png")
def extract(text):
 if "####" not in text:return ""
 tail=text.rsplit("####",1)[1].strip().split("\n")[0].strip()
 m=re.fullmatch(r"\$?([+-]?\d[\d,]*)(?:\s*(?:g|%))?\.?",tail)
 return str(int(m.group(1).replace(",",""))) if m else ""
summary={"base":{"math_ce":study["runs"][0]["snapshots"][0]["math_heldout"]["target_token_ce"],"old_ce":study["runs"][0]["snapshots"][0]["old_english_continuations"]["target_token_ce"]},"runs":[]}
for run in study["runs"]:
 end=run["snapshots"][-1];delta=np.array(end["old_english_continuations"]["per_example_ce"])-base
 preds=[extract(x["generated"]) for x in run["examples"]["math"]]
 refs=[extract(x["reference"]) for x in run["examples"]["math"]]
 summary["runs"].append({"name":run["name"],"math_ce":end["math_heldout"]["target_token_ce"],"old_ce":end["old_english_continuations"]["target_token_ce"],"old_probes_improved":int((delta<0).sum()),"old_probes_worsened":int((delta>0).sum()),"old_per_probe_delta":delta.tolist(),"tokens":run["processed_target_tokens"],"seconds":run["elapsed_seconds"],"generated_math_examples":4,"format_parsed":sum(bool(x) for x in preds),"correct":sum(p==r for p,r in zip(preds,refs)),"generated_parsed":preds,"references":refs})
summary["result_figures"]=[str(p.relative_to(ROOT).as_posix()) for p in sorted(ASSET.glob("*.png"))]
(OUT/"analysis-summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(summary,ensure_ascii=False))
