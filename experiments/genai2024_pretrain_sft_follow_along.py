# 把文字切成教材
import json, math
from pathlib import Path
import numpy as np
result = {}
text = "人工智慧真神奇！"
pairs = [{"prefix":text[:i], "target":text[i]} for i in range(1,len(text))]
pairs.append({"prefix":text,"target":"[END]"})
result["next_token_pairs"] = pairs
print(json.dumps(pairs, ensure_ascii=False, indent=2))

# 同樣的訓練答案，兩個不同起點
X = np.array([[-1.,-1.],[-1.,-1.],[1.,1.],[1.,1.]])
y = np.array([-1.,-1.,1.,1.])
X_test = np.array([[1.,-1.],[-1.,1.]])
y_test = np.array([-1.,1.])
def fit(X,y,start,steps=100,lr=.2):
    w=np.array(start,dtype=float); history=[]
    for step in range(steps+1):
        e=X@w-y
        history.append({"step":step,"loss":float(.5*np.mean(e*e)),"weights":w.tolist()})
        if step<steps: w-=lr*(X.T@e/len(y))
    return w,history
fits=[]
for label,start in [("偏向顏色",[.9,0.]),("偏向外型",[0.,.9])]:
    w,h=fit(X,y,start)
    fits.append({"start":label,"weights":w.tolist(),"train_accuracy":float(np.mean(np.sign(X@w)==y)),"new_color_accuracy":float(np.mean(np.sign(X_test@w)==y_test)),"history":h})
result["correlated_features"]=fits
print(json.dumps([{k:v for k,v in r.items() if k!="history"} for r in fits],ensure_ascii=False,indent=2))

# 補進黃貓與黑狗
X_more=np.concatenate([X,X_test]); y_more=np.concatenate([y,y_test])
more=[]
for label,start in [("偏向顏色",[.9,0.]),("偏向外型",[0.,.9])]:
    w,h=fit(X_more,y_more,start,steps=200)
    more.append({"start":label,"weights":w.tolist(),"train_accuracy":float(np.mean(np.sign(X_more@w)==y_more)),"new_color_accuracy":float(np.mean(np.sign(X_test@w)==y_test)),"history":h})
result["diverse_features"]=more
print(json.dumps([{k:v for k,v in r.items() if k!="history"} for r in more],ensure_ascii=False,indent=2))

# 跟著答案算三步損失
answer=["玉","山","[END]"]
before=[.2,.4,.5]; after=[.6,.7,.9]
def loss(ps): return -sum(math.log(p) for p in ps)/len(ps)
result["answer_loss"]={"targets":answer,"before_probs":before,"after_probs":after,"before":loss(before),"after":loss(after),"after_sequence_probability":math.prod(after)}
prompt="USER:台灣最高的山是哪座？ AI:"
result["teacher_forcing"]=[{"input":prompt+"".join(answer[:i]),"target":a} for i,a in enumerate(answer)]
print(json.dumps(result["teacher_forcing"],ensure_ascii=False,indent=2))
print(json.dumps(result["answer_loss"],ensure_ascii=False,indent=2))

# 只計入回答位置
all_probs=np.array([.1,.1,.2,.3]+after)
mask=np.array([0,0,0,0,1,1,1])
masked_loss=float((-np.log(all_probs)*mask).sum()/mask.sum())
result["mask"]={"probabilities":all_probs.tolist(),"answer_mask":mask.tolist(),"loss":masked_loss,"answer_tokens":int(mask.sum())}
print(json.dumps(result["mask"],ensure_ascii=False,indent=2))

# LoRA 的小矩陣
W0=np.array([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1.,1.,1.]])
A=np.array([[.2,-.1,.3]])
B=np.array([[1.],[0.],[-1.],[.5]])
x=np.array([1.,2.,-1.])
delta=B@A
result["lora"]={"base_parameters":int(W0.size),"trainable_parameters":int(A.size+B.size),"A":A.tolist(),"B":B.tolist(),"delta_W":delta.tolist(),"input":x.tolist(),"base_output":(W0@x).tolist(),"new_output":((W0+delta)@x).tolist(),"output_change":(delta@x).tolist(),"update_norm":float(np.linalg.norm(delta)),"update_norm_scaled10":float(np.linalg.norm(10*delta)),"rank":int(np.linalg.matrix_rank(delta))}
print(json.dumps(result["lora"],ensure_ascii=False,indent=2))

# 表中的 F1 和 EM
from collections import Counter
gold=list("聖母峰"); pred=list("世界聖母峰")
overlap=sum((Counter(gold)&Counter(pred)).values())
precision=overlap/len(pred); recall=overlap/len(gold)
result["answer_scores"]={"gold":"".join(gold),"prediction":"".join(pred),"tokenization":"逐中文字元","overlap":overlap,"precision":precision,"recall":recall,"F1":2*precision*recall/(precision+recall),"EM":int(pred==gold)}
result["source_numbers"]={"SFT_train":11295+1430,"SFT_validation":1550+103,"LIMA_training_sources":[400,200,150,50,200],"LIMA_training_total":400+200+150+50+200}
print(json.dumps(result["answer_scores"],ensure_ascii=False,indent=2))
print(json.dumps(result["source_numbers"],ensure_ascii=False,indent=2))

# PaLM 題目與重跑結果
x_value=4
y_value=math.sqrt(x_value)**3
result["palm_math"]={"x":x_value,"y":y_value,"y_squared":y_value**2}
out=Path(__file__).with_name("genai2024_pretrain_sft_results.json") if "__file__" in globals() else Path("genai2024_pretrain_sft_results.json")
out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(result["palm_math"],ensure_ascii=False))
print("Saved",out.as_posix())