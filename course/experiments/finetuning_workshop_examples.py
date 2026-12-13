"""HW7 numerical examples and plots. Reads saved experiments; does no training."""
from pathlib import Path
import json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"experiments/output/finetuning-workshop"
OUT=ROOT/"assets/experiments/finetuning-workshop"
OUT.mkdir(parents=True,exist_ok=True)
def read(n): return json.loads((DATA/n).read_text(encoding="utf-8"))
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,"font.size":12,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"#f8fafc","axes.facecolor":"white","savefig.facecolor":"#f8fafc"})
blue,orange,green,red="#2563eb","#d97706","#0f766e","#dc2626"
def finish(fig,name):
 fig.tight_layout(pad=1.5);fig.savefig(OUT/name,dpi=150);plt.close(fig)
s=read("sft-metrics.json")
fig,ax=plt.subplots(figsize=(10,5))
for key,c,label in [("train_subset_loss",blue,"固定 12 筆訓練樣本"),("monitor_loss",orange,"5 筆未參與更新的監看樣本")]:
 ax.plot([x["step"] for x in s],[x[key] for x in s],"-o",color=c,label=label)
ax.annotate("第 32 步：1.464\n已記錄點中的最低監看 loss",xy=(32,s[2]["monitor_loss"]),xytext=(24,1.77),arrowprops={"arrowstyle":"->","color":orange},fontsize=11,color="#92400e")
ax.set(xlabel="Optimizer 更新次數",ylabel="Assistant token 平均 NLL",title="SFT 實跑｜訓練 loss 持續下降，監看曲線在第 32 步後略升")
ax.set_xticks([0,16,32,48,64]);ax.set_ylim(1.1,2.08);ax.grid(alpha=.17);ax.legend(loc="upper right")
finish(fig,"sft-loss.png")
d=read("dpo-metrics.json");initial=math.log(2)
fig,ax=plt.subplots(figsize=(10,5));steps=[0]+[x["step"] for x in d]
for key,c,label in [("train_subset_loss",blue,"固定 10 組訓練配對"),("monitor_loss",orange,"10 組監看配對")]:
 ax.plot(steps,[initial]+[x[key] for x in d],"-o",color=c,label=label)
ax.axhline(initial,color="#64748b",ls=":",label="初始 ln 2 = 0.6931")
ax.set(xlabel="Optimizer 更新次數",ylabel="平均 DPO loss",title="DPO 實跑｜固定問題逐步追蹤，β = 0.03")
ax.set_xticks(steps);ax.set_ylim(.57,.705);ax.grid(alpha=.17);ax.legend(loc="lower left")
finish(fig,"dpo-loss.png")
pairs=read("dpo-after.json")["monitor"]["pairs"]
fig,ax=plt.subplots(figsize=(10,6))
values=[x["relative_margin"] for x in pairs]
bars=ax.barh([x["food"] for x in pairs],values,color=[green if v>0 else red for v in values],height=.65)
ax.axvline(0,color="#475569",lw=1)
for b,v in zip(bars,values):
 ax.text(v+(.15 if v>0 else -.15),b.get_y()+b.get_height()/2,f"{v:+.2f}",va="center",ha="left" if v>0 else "right",fontsize=11)
ax.invert_yaxis();ax.set_xlim(-6.5,13.2)
ax.set(xlabel="相對 reference 的 chosen-rejected log 機率差改變",title="DPO 監看｜10 種食物中有 6 種的相對偏好差增加")
ax.grid(axis="x",alpha=.15);finish(fig,"dpo-food-margins.png")
fig,ax=plt.subplots(figsize=(10,3.8))
ax.broken_barh([(0,274)],(0,.6),facecolors="#cbd5e1")
ax.broken_barh([(274,237)],(0,.6),facecolors=blue)
ax.text(137,.3,"274 tokens\n輸入保留，label = -100",ha="center",va="center",color="#334155")
ax.text(390,.3,"237 tokens\nassistant 監督區段",ha="center",va="center",color="white")
ax.annotate("<end_of_turn>\n位置 509 也要學",xy=(509,.6),xytext=(410,1.02),ha="center",arrowprops={"arrowstyle":"->","color":orange},color="#92400e")
ax.set_xlim(0,511);ax.set_ylim(-.14,1.35);ax.set_yticks([]);ax.set_xticks([0,274,511])
ax.set_xlabel("Gemma tokenizer token 位置（區間右端不含）");ax.set_title("官方資料 idx 50｜511 個輸入 token，其中 237 個進入 loss",pad=14)
ax.spines["left"].set_visible(False);finish(fig,"official-assistant-mask.png")
p=[.4,.3,.2,.1]
temperature={str(t):[q**(1/t)/sum(z**(1/t) for z in p) for q in p] for t in [.5,1,2]}
x,a,b,w0,scale,target,lr=2.,.5,0.,1.,2.,4.,.1
pred=w0*x+scale*b*a*x;loss=.5*(pred-target)**2
grad_a=(pred-target)*scale*b*x;grad_b=(pred-target)*scale*a*x
new_b=b-lr*grad_b;new_pred=w0*x+scale*new_b*a*x
beta=.03;margin=math.log(2)
examples={"description":"Assumed numerical teaching examples, separate from saved model training.",
"assistant_two_token_nll":-(math.log(.6)+math.log(.8))/2,
"microbatch_token_weighted_nll":(2*.5+6*1.5)/8,"microbatch_naive_mean":(.5+1.5)/2,
"lora_scalar":{"W0":w0,"A":a,"B":b,"x":x,"target":target,"alpha_over_rank":scale,"before_prediction":pred,"before_loss":loss,"first_gradient_A":grad_a,"first_gradient_B":grad_b,"learning_rate":lr,"after_B":new_b,"after_prediction":new_pred,"after_loss":.5*(new_pred-target)**2},
"lora_4096_rank8":{"base_parameters":4096**2,"adapter_parameters":2*4096*8,"percent":100*2*4096*8/(4096**2)},
"dpo":{"beta":beta,"initial_loss":math.log(2),"initial_gradient_margin":-beta/2,"relative_margin_example":margin,"z":beta*margin,"loss":math.log1p(math.exp(-beta*margin))},
"decoding":{"original_probabilities":p,"temperature":temperature,"top_k_2_normalized":[.4/.7,.3/.7],"top_p_075_kept":[.4,.3,.2],"top_p_075_normalized":[.4/.9,.3/.9,.2/.9],"slide_rounded_15_percent_sum":.12+.027},
"steps":{"sft_100_batch4_epoch1":math.ceil(100/4),"dpo_500_batch4_epoch1":math.ceil(500/4),"dpo_500_batch4_epoch3":3*math.ceil(500/4),"dpo_50_batch4_epoch1":math.ceil(50/4)}}
(DATA/"numerical-examples.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(examples,ensure_ascii=False,indent=2))
print("plots:",[str(p.relative_to(ROOT)) for p in OUT.glob("*.png")])
