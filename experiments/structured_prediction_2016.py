"""Structured Learning 1：候選集合、評分、機率與 Viterbi。
執行：python experiments/structured_prediction_2016.py
套件：numpy、matplotlib、Pillow。數值皆為本講義自製。
"""
from pathlib import Path
from itertools import combinations, permutations, product
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/structured-prediction-2016"
FIG=ROOT/"assets/diagrams/structured2016"
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)

# 摘要：5 句選 2 句。第一、二句重複同一資訊，所以扣 3 分。
sentence_scores=[4.,3.8,3.5,2.,1.]
summary=[]
for ids in combinations(range(5),2):
    duplicate=3. if ids==(0,1) else 0.
    summary.append(dict(sentences=[i+1 for i in ids],individual_sum=sum(sentence_scores[i] for i in ids),
                        redundancy_penalty=duplicate,score=sum(sentence_scores[i] for i in ids)-duplicate))
summary.sort(key=lambda x:(-x["score"],x["sentences"]))

# 排名：折扣權重讓順序進入整張清單的分數。
relevance={"A":3.,"B":2.,"C":1.};weights=[1.,.5,.25]
rankings=[dict(order="".join(order),score=sum(weights[k]*relevance[d] for k,d in enumerate(order)),
               order_blind_score=sum(relevance[d] for d in order)) for order in permutations(relevance)]
rankings.sort(key=lambda x:(-x["score"],x["order"]))

# Softmax 與 log-score 在同一 x 的 argmax。
scores=np.array([2.,1.,-1.]);u=np.exp(scores-scores.max());prob=u/u.sum()
shift=scores+100;v=np.exp(shift-shift.max());shift_prob=v/v.sum()
probability=dict(scores=scores.tolist(),probabilities=prob.tolist(),
                 log_probabilities=np.log(prob).tolist(),log_partition=float(np.log(np.exp(scores).sum())),
                 winner=int(scores.argmax()),shifted_scores=shift.tolist(),shifted_probabilities=shift_prob.tolist())

# 有兩種 label 的三步鏈：局部分數與相鄰相同的獎勵。
local=np.array([[3.,0.],[0.,4.],[3.,0.]])
transition=np.array([[3.,0.],[0.,3.]])
labels=["A","B"]
def score(seq):
    return float(sum(local[t,state] for t,state in enumerate(seq))+
                 sum(transition[seq[t-1],seq[t]] for t in range(1,len(seq))))
paths=[dict(path="".join(labels[i] for i in seq),score=score(seq)) for seq in product(range(2),repeat=3)]
paths.sort(key=lambda x:(-x["score"],x["path"]))
dp=np.empty_like(local);back=np.full(local.shape,-1,dtype=int);dp[0]=local[0]
candidates=[]
for t in range(1,3):
    for current in range(2):
        alternatives=dp[t-1]+transition[:,current]
        previous=int(alternatives.argmax())
        dp[t,current]=local[t,current]+alternatives[previous]
        back[t,current]=previous
        candidates.append(dict(time=t+1,state=labels[current],previous_totals=alternatives.tolist(),
                               add_local=local[t,current],value=dp[t,current],previous=labels[previous]))
last=int(dp[-1].argmax());seq=[last]
for t in range(2,0,-1):seq.append(int(back[t,seq[-1]]))
seq.reverse();decoded="".join(labels[i] for i in seq)
greedy=tuple(local.argmax(axis=1))
viterbi=dict(local=local.tolist(),transition=transition.tolist(),all_paths=paths,
            independent_path="".join(labels[i] for i in greedy),independent_score=score(greedy),
            dp=dp.tolist(),backpointers=back.tolist(),updates=candidates,decoded=decoded,
            decoded_score=score(tuple(seq)),bruteforce_winner=paths[0])
assert decoded==paths[0]["path"] and score(tuple(seq))==paths[0]["score"]

fig,axes=plt.subplots(1,2,figsize=(12.8,5.5))
for ax,values,title in zip(axes,[local.T,dp.T],["Local scores: independent winner ABA","Best prefix scores: decoded winner AAA"]):
    im=ax.imshow(values,cmap="Blues",vmin=0,vmax=12)
    for row in range(2):
        for col in range(3):
            ax.text(col,row,f"{values[row,col]:g}",ha="center",va="center",
                    color="white" if values[row,col]>7 else "#111",fontsize=22)
    ax.set_xticks(range(3),["t=1","t=2","t=3"]);ax.set_yticks(range(2),labels)
    ax.set(title=title,xlabel="Time",ylabel="Label")
for ax,rowseq,color in [(axes[0],[0,1,0],"#b53d00"),(axes[1],[0,0,0],"#c53800")]:
    ax.plot(range(3),rowseq,color=color,lw=2.5,marker="o",markersize=32,markerfacecolor="none",markeredgewidth=2)
fig.suptitle("Transition reward: +3 for same label; 0 for a change")
fig.tight_layout()
fig.savefig(FIG/"viterbi.png",dpi=100,facecolor="white");plt.close(fig)
with Image.open(FIG/"viterbi.png") as im:im.save(FIG/"viterbi.webp","WEBP",quality=90)

def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda box:(box[2]-box[0])*(box[3]-box[1])
    return intersection/(area(a)+area(b)-intersection)
truth=[10,10,50,50]
boxes=[[10,10,50,50],[20,10,60,50],[0,0,30,30],[60,60,80,80]]
box_examples=[dict(box=box,iou=iou(truth,box),model_score=s) for box,s in zip(boxes,[10,3,2,-1])]

results=dict(summary_candidates=summary,rankings=rankings,probability=probability,
             viterbi=viterbi,box_truth=truth,box_candidates=box_examples,
             candidate_counts={"choose_5_2":math.comb(5,2),"rank_3":math.factorial(3),"binary_length_3":2**3,
                              "binary_length_30":2**30,"viterbi_length_30_transition_checks":29*2*2},
             figure="assets/diagrams/structured2016/viterbi.webp")
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(results,ensure_ascii=False,indent=2))
