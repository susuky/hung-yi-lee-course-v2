from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["axes.unicode_minus"] = False
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/foundation-lifelong-2025"
IMG=ROOT/"assets/experiments/foundation-lifelong-2025"
OUT.mkdir(parents=True,exist_ok=True); IMG.mkdir(parents=True,exist_ok=True)
font=FontProperties(fname="C:/Windows/Fonts/msjh.ttc").get_name()
plt.rcParams.update({"font.family":font,"font.size":12,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"#fcfbf8","axes.facecolor":"#fcfbf8","axes.unicode_minus":False})
result={"kind":"small numerical teaching examples; no pretrained LLM or ASR model training"}
theta0=np.array([1.,0.]); newx=np.array([1.,1.]); oldx=np.array([1.,0.]); target=3.
rows=[]
for label,theta in [("只看新題",np.array([2.,1.])),("加入舊題重播",np.array([1.,2.]))]:
    rows.append({"setting":label,"theta":theta.tolist(),"new_prediction":float(newx@theta),"old_prediction":float(oldx@theta)})
for label,lam in [("同樣限制兩維",[.1,.1]),("優先保留第一維",[10.,.01])]:
    delta=np.linalg.solve(np.outer(newx,newx)+np.diag(lam),newx*(target-newx@theta0))
    theta=theta0+delta
    rows.append({"setting":label,"lambda":lam,"theta":theta.tolist(),"new_prediction":float(newx@theta),"old_prediction":float(oldx@theta)})
result["locality"]={"theta0":theta0.tolist(),"new_x":newx.tolist(),"new_target":3,"old_x":oldx.tolist(),"old_target":1,"rows":rows}
fig,ax=plt.subplots(figsize=(11,5.2)); pos=np.arange(len(rows)); w=.33
ax.bar(pos-w/2,[r["new_prediction"] for r in rows],w,label="新題輸出；目標 3",color="#2a7f82")
ax.bar(pos+w/2,[r["old_prediction"] for r in rows],w,label="舊題輸出；目標 1",color="#b75f49")
ax.axhline(3,color="#2a7f82",ls="--",lw=1); ax.axhline(1,color="#b75f49",ls="--",lw=1)
for i,r in enumerate(rows):
    for shift,key in [(-w/2,"new_prediction"),(w/2,"old_prediction")]:
        ax.text(i+shift,r[key]+.045,f'{r[key]:.3f}',ha="center",fontsize=11)
ax.set_xticks(pos,[r["setting"] for r in rows]);ax.set_ylim(0,3.7);ax.set_ylabel("線性模型輸出");ax.legend(loc="upper center",ncol=2);ax.set_title("同樣學一個新答案，舊題會往哪裡移？",pad=20)
fig.tight_layout();fig.savefig(IMG/"locality-constraints.png",dpi=160);plt.close(fig)
W=np.eye(2); k=np.array([1.,1.]); v=np.array([1.,3.]); r=v-W@k
edits=[]
for label,C in [("各方向同權重",np.eye(2)),("第一個方向權重100",np.diag([100.,1.]))]:
    q=np.linalg.solve(C,k);delta=np.outer(r,q)/(k@q);Wp=W+delta
    edits.append({"setting":label,"C":C.tolist(),"delta":delta.tolist(),"W_new":Wp.tolist(),"new_key_output":(Wp@k).tolist(),"old_key1_output":(Wp@np.array([1.,0.])).tolist(),"old_key2_output":(Wp@np.array([0.,1.])).tolist(),"matrix_rank":int(np.linalg.matrix_rank(delta))})
result["rank_one_edit"]={"W":W.tolist(),"key":k.tolist(),"target":v.tolist(),"rows":edits}
fig,axs=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
for ax,e in zip(axs,edits):
    pred=[e["new_key_output"][1],e["old_key1_output"][1],e["old_key2_output"][1]]
    ax.bar(["新 key (1,1)","舊 key (1,0)","舊 key (0,1)"],pred,color=["#2a7f82","#b75f49","#798daa"])
    for i,y in enumerate(pred):ax.text(i,y+.07,f"{y:.3f}",ha="center")
    ax.set_title(e["setting"],pad=15);ax.set_ylim(-.05,3.6)
axs[0].set_ylabel("輸出的第二維")
fig.suptitle("Rank-one 更新：同樣命中新目標，保留方向可以不同",y=1.02)
fig.tight_layout();fig.savefig(IMG/"rank-one-locality.png",dpi=160,bbox_inches="tight");plt.close(fig)
base=np.array([1.,-1.,2.]);a=np.array([.4,.1,0.]);b=np.array([0.,-.3,.5])
result["merging"]={"base":base.tolist(),"task_a":a.tolist(),"task_b":b.tolist(),"merged":(base+a+b).tolist(),"average_models":((base+a+base+b)/2).tolist(),"synthetic_general":[1.,1.],"real_general":[1.2,.7],"synthetic_special":[2.,1.5],"analogy_result":[2.2,1.2]}
x=np.arange(-3.,4.);y=x*x;X=np.column_stack([x,np.ones_like(x)])
global_theta=np.linalg.lstsq(X,y,rcond=None)[0];test_x=1.5
indices=np.argsort(np.abs(x-test_x))[:2];local_theta=np.linalg.lstsq(X[indices],y[indices],rcond=None)[0]
true=test_x**2; gp=float(np.array([test_x,1.])@global_theta);lp=float(np.array([test_x,1.])@local_theta)
result["local_fit"]={"train_x":x.tolist(),"train_y":y.tolist(),"test_x":test_x,"true_for_evaluation_only":true,"nearest_training_indices":indices.tolist(),"global_theta_slope_intercept":global_theta.tolist(),"local_theta_slope_intercept":local_theta.tolist(),"global_prediction":gp,"local_prediction":lp,"global_abs_error":abs(gp-true),"local_abs_error":abs(lp-true)}
grid=np.linspace(-3.1,3.1,300);fig,ax=plt.subplots(figsize=(10,5.7))
ax.plot(grid,grid**2,color="#243746",label="用來產生資料的 y = x²")
ax.scatter(x,y,color="#243746",s=35,label="已有標註的訓練資料")
ax.plot(grid,np.column_stack([grid,np.ones_like(grid)])@global_theta,color="#b75f49",label="全部資料：y = 4")
seg=np.linspace(.7,2.3,100);ax.plot(seg,local_theta[0]*seg+local_theta[1],color="#2a7f82",lw=2.6,label="最近兩筆：y = 3x - 2")
ax.scatter([test_x]*3,[true,gp,lp],color=["#243746","#b75f49","#2a7f82"],s=85,zorder=6)
ax.annotate("測試 x = 1.5\n真值 2.25\n局部預測 2.50",(test_x,true),xytext=(.25,7),arrowprops={"arrowstyle":"->"},fontsize=11)
ax.set_xlabel("輸入 x");ax.set_ylabel("輸出 y");ax.set_ylim(-.5,10.5);ax.legend(loc="upper left",fontsize=10);ax.set_title("同一個線性模型，依這次輸入挑資料再調整",pad=16)
fig.tight_layout();fig.savefig(IMG/"local-test-time-fit.png",dpi=160);plt.close(fig)
z=np.log(np.array([.8,.2]));hist=[]
for step in range(21):
    p=np.exp(z-z.max());p=p/p.sum();H=float(-(p*np.log(p)).sum())
    hist.append({"step":step,"p_A":float(p[0]),"entropy":H,"negative_log_likelihood_if_true_B":float(-np.log(p[1]))})
    if step<20:z-=.3*(-p*(np.log(p)+H))
result["entropy_descent"]={"learning_rate":.3,"true_class_for_evaluation_only":"B","history":hist}
fig,axs=plt.subplots(1,2,figsize=(11,4.8))
axs[0].plot([h["step"] for h in hist],[h["entropy"] for h in hist],color="#2a7f82",lw=2.5);axs[0].set_ylabel("預測熵 H(p)");axs[0].set_title("更新時使用的目標")
axs[1].plot([h["step"] for h in hist],[h["negative_log_likelihood_if_true_B"] for h in hist],color="#b75f49",lw=2.5);axs[1].set_ylabel("若正確答案是 B：-log p(B)");axs[1].set_title("事後用答案 B 評估")
for ax in axs:ax.set_xlabel("梯度更新次數");ax.grid(axis="y",alpha=.17)
fig.suptitle("原本偏向 A，降低熵會把 A 推得更高",y=1.03)
fig.tight_layout();fig.savefig(IMG/"entropy-and-answer.png",dpi=160,bbox_inches="tight");plt.close(fig)
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k!="entropy_descent"},ensure_ascii=False))
print(json.dumps({"entropy_first":hist[0],"entropy_last":hist[-1],"figures":[str(p.relative_to(ROOT)).replace("\\","/") for p in IMG.glob("*.png")]},ensure_ascii=False))
