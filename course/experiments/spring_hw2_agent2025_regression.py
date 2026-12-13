"""Reproduce the HW2 CSV layout and a fixed validation comparison.
Uses the course training table only. The measured models are written for this lesson.
"""
from pathlib import Path
import json, csv, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"sources/datasets/spring-hw2-agent2025/ML2025Spring-hw2-public"
OUT=ROOT/"experiments/output/spring-hw2-agent2025"
FIG=ROOT/"assets/figures/spring-hw2-agent2025"
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
FONT=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.size":12,"axes.unicode_minus":False})
TARGET="tested_positive_day3"
SEED=531
VALIDATION_FRACTION=.20
RIDGE_ALPHA=1.0
train=np.genfromtxt(DATA/"train.csv",delimiter=",",names=True,dtype=np.float64,encoding="utf-8")
test=np.genfromtxt(DATA/"test.csv",delimiter=",",names=True,dtype=np.float64,encoding="utf-8")
columns=list(train.dtype.names)
features=[c for c in columns if c not in ("id",TARGET)]
states=[c for c in features if c.isupper() and len(c)==2]
day1=[c for c in features if c.endswith("_day1")]
day2=[c for c in features if c.endswith("_day2")]
day3=[c for c in features if c.endswith("_day3")]
X=np.column_stack([train[c] for c in features])
y=train[TARGET]
permutation=np.random.default_rng(SEED).permutation(len(train))
n_valid=math.ceil(len(train)*VALIDATION_FRACTION)
valid_idx=permutation[:n_valid]
train_idx=permutation[n_valid:]
y_train,y_valid=y[train_idx],y[valid_idx]

def linear_prediction(names,alpha=0.0,fit_indices=train_idx,predict_indices=valid_idx):
    matrix=np.column_stack([train[c] for c in names])
    x_train=matrix[fit_indices]
    center=x_train.mean(axis=0)
    scale=x_train.std(axis=0)
    z_train=(x_train-center)/scale
    design=np.column_stack([np.ones(len(fit_indices)),z_train])
    if alpha==0:
        weights,_,rank,_=np.linalg.lstsq(design,y[fit_indices],rcond=None)
    else:
        penalty=np.eye(design.shape[1])*alpha
        penalty[0,0]=0
        weights=np.linalg.solve(design.T@design+penalty,design.T@y[fit_indices])
        rank=int(np.linalg.matrix_rank(design))
    pred_design=np.column_stack([np.ones(len(predict_indices)),(matrix[predict_indices]-center)/scale])
    predictions=pred_design@weights
    return predictions,{"features":names,"alpha":alpha,"intercept":float(weights[0]),
                       "weights_in_standardized_units":weights[1:].tolist(),"center":center.tolist(),
                       "scale":scale.tolist(),"training_design_rank":int(rank),"training_design_columns":int(design.shape[1])}

predictions={}
details={}
predictions["mean"]=np.full(n_valid,y_train.mean())
predictions["day2_copy"]=train["tested_positive_day2"][valid_idx]
previous=["tested_positive_day1","tested_positive_day2"]
predictions["ols_two"],details["ols_two"]=linear_prediction(previous)
predictions["ols_past"],details["ols_past"]=linear_prediction(states+day1+day2)
predictions["ols_all"],details["ols_all"]=linear_prediction(features)
predictions["ridge_all"],details["ridge_all"]=linear_prediction(features,alpha=RIDGE_ALPHA)
labels={"mean":"訓練目標的平均值","day2_copy":"直接沿用第 2 天","ols_two":"前兩天陽性欄位：線性回歸",
        "ols_past":"州別＋前兩天 70 欄：線性回歸","ols_all":"全部 87 欄：線性回歸","ridge_all":"全部 87 欄：Ridge"}
scores=[{"id":name,"label":labels[name],"feature_count":0 if name=="mean" else (1 if name=="day2_copy" else len(details[name]["features"])),
         "validation_mse":float(np.mean((pred-y_valid)**2)),
         "validation_rmse":float(np.sqrt(np.mean((pred-y_valid)**2)))}
        for name,pred in predictions.items()]
toy_true=np.array([10.,20.,30.])
toy_pred=np.array([11.,18.,30.])
toy={"true":toy_true.tolist(),"predicted":toy_pred.tolist(),"errors":(toy_pred-toy_true).tolist(),
     "squared_errors":((toy_pred-toy_true)**2).tolist(),"mse":float(np.mean((toy_pred-toy_true)**2)),
     "mse_after_both_divided_by_100":float(np.mean((toy_pred/100-toy_true/100)**2)),
     "mse_if_only_prediction_divided_by_100":float(np.mean((toy_pred/100-toy_true)**2))}
layout={"train_rows":len(train),"test_rows":len(test),"train_columns":len(columns),"test_columns":len(test.dtype.names),
        "state_columns":len(states),"day1_features":len(day1),"day2_features":len(day2),"day3_known_features":len(day3),
        "total_features":len(features),"train_only_columns":[c for c in columns if c not in test.dtype.names],
        "ordered_features_match_test_without_id":features==[c for c in test.dtype.names if c!="id"],
        "one_hot_sums_train":np.unique(np.column_stack([train[c] for c in states]).sum(axis=1)).tolist(),
        "target_range":[float(y.min()),float(y.max())]}
result={"scope":"Official training CSV, one fixed held-out split; these models are authored teaching calculations.",
        "dataset":str(DATA.relative_to(ROOT)).replace("\\","/"),"target":TARGET,"seed":SEED,
        "split_method":"numpy.random.default_rng(seed).permutation; first ceil(N*validation_fraction) indices held out.",
        "validation_fraction":VALIDATION_FRACTION,"training_count":len(train_idx),"validation_count":n_valid,
        "training_row_ids":train["id"][train_idx].astype(int).tolist(),
        "validation_row_ids":train["id"][valid_idx].astype(int).tolist(),
        "training_target_mean":float(y_train.mean()),"layout":layout,"scores":scores,
        "model_details":details,"mse_scale_example":toy,
        "first_validation_rows":[{"id":int(train["id"][i]),"target":float(y[i]),
                                 **{name:float(predictions[name][j]) for name in predictions}}
                                for j,i in enumerate(valid_idx[:8])]}
(OUT/"regression-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

# Figure 1: counts read from the actual CSV headers.
parts=[("id",1,"#b9b9b9"),("州別",len(states),"#79a8c4"),("day1",len(day1),"#a7c2b5"),
       ("day2",len(day2),"#d7c486"),("day3 已知欄位",len(day3),"#c2aed1"),("目標",1,"#d58e7e")]
fig,ax=plt.subplots(figsize=(13,4.5),dpi=160)
for row,has_target in [(0,True),(1,False)]:
    left=0
    for label,count,color in parts:
        n=count if label!="目標" or has_target else 0
        if n==0:continue
        ax.barh(row,n,left=left,color=color,height=.45,edgecolor="white",label=label if row==0 else None)
        if n>=5:ax.text(left+n/2,row,str(n),ha="center",va="center",fontweight="bold",fontsize=16)
        left+=n
    ax.text(left+1,row,f"{left} 欄",fontproperties=FONT,va="center",fontsize=13)
ax.set_yticks([0,1],[f"train.csv\n{len(train):,} 筆",f"test.csv\n{len(test):,} 筆"],fontproperties=FONT)
ax.invert_yaxis();ax.set_xlim(0,len(columns)+9);ax.set_ylim(1.55,-.55)
ax.set_xlabel("依 CSV 欄位順序計數",fontproperties=FONT)
ax.set_title(f"共用 {len(features)} 個輸入欄位，訓練檔多一個目標欄",fontproperties=FONT,fontsize=18,pad=18)
ax.legend(prop=FONT,ncol=6,loc="lower left",bbox_to_anchor=(0,-.45),frameon=False)
for spine in ["top","right","left"]:ax.spines[spine].set_visible(False)
ax.tick_params(axis="y",length=0)
fig.subplots_adjust(left=.13,right=.97,top=.78,bottom=.32)
fig.savefig(FIG/"csv-columns.png");plt.close(fig)

# Figure 2: all alternatives use the same validation rows and target scale.
shown=[s for s in scores if s["id"]!="mean"]
fig,ax=plt.subplots(figsize=(12.3,5.9),dpi=160)
vals=[s["validation_mse"] for s in shown]
ax.barh(range(len(shown)),vals,color=["#b9b9b9","#79a8c4","#a7c2b5","#d7c486","#c2aed1"],height=.55)
for i,value in enumerate(vals):ax.text(value+max(vals)*.025,i,f"{value:.6f}",va="center",fontsize=13)
ax.set_yticks(range(len(shown)),[s["label"] for s in shown],fontproperties=FONT)
ax.invert_yaxis();ax.set_xlim(0,max(vals)*1.24)
ax.set_xlabel("驗證 MSE，數值越小越好",fontproperties=FONT)
ax.set_title(f"固定 {n_valid} 筆驗證資料，改動特徵與擬合方式",fontproperties=FONT,fontsize=18,pad=20)
fig.text(.28,.89,f"常數平均值基線 MSE = {scores[0]['validation_mse']:.6f}；seed = {SEED}",fontproperties=FONT,fontsize=12)
for spine in ["top","right","left"]:ax.spines[spine].set_visible(False)
ax.tick_params(axis="y",length=0)
fig.subplots_adjust(left=.28,right=.96,top=.80,bottom=.14)
fig.savefig(FIG/"validation-mse.png");plt.close(fig)
print(json.dumps({"layout":layout,"training_count":len(train_idx),"validation_count":n_valid,"scores":scores,"toy":toy},ensure_ascii=False,indent=2))
