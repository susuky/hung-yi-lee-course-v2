"""Small exact examples for AI brain science. Run from the project root."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
R=Path(__file__).resolve().parents[1]
OUT=R/"assets/figures/ai-brain-science-2025"
OUT.mkdir(parents=True,exist_ok=True)
font=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":[font.get_name(),"DejaVu Sans"],"mathtext.fontset":"dejavusans","axes.unicode_minus":False,"font.size":12,
 "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","axes.facecolor":"white"})
results={"kind":"本講義自設的小型數值例子；原論文的模型成績另行引用。"}
def save(fig,name):
 fig.savefig(OUT/(name+".png"),dpi=160,bbox_inches="tight");plt.close(fig)

A=np.array([[3.,2.],[5.,0.]])
B=np.array([[1.,2.],[3.,0.]])
r=A.mean(0)-B.mean(0);rh=r/np.linalg.norm(r);h=np.array([3.,4.])
vals={"原狀態 h":h,"固定減去 r":h-r,"移除 r 的投影":h-rh*(rh@h),"加上 r":h+r}
results["direction"]={"mean_A":A.mean(0).tolist(),"mean_B":B.mean(0).tolist(),"r":r.tolist(),"h":h.tolist(),"fixed_subtraction":(h-r).tolist(),"projection_removal":(h-rh*(rh@h)).tolist(),"addition":(h+r).tolist(),"removed_dot":float(rh@(h-rh*(rh@h)))}
fig,ax=plt.subplots(figsize=(8,5))
ax.scatter(A[:,0],A[:,1],color="#31688e",label="A 組樣本")
ax.scatter(B[:,0],B[:,1],color="#b66a2a",label="B 組樣本")
colors=["#444444","#8c4d97","#2b8c7a","#bc5640"]
for (name,v),c in zip(vals.items(),colors):
 ax.annotate("",xy=v,xytext=(0,0),arrowprops={"arrowstyle":"->","lw":2,"color":c})
 ax.scatter(*v,color=c,s=35);ax.text(v[0]+.1,v[1]+(.62 if name=="移除 r 的投影" else .12),name+f" ({v[0]:g}, {v[1]:g})",color=c)
ax.set(xlim=(-.5,7),ylim=(-.5,5.3),xlabel="第一個座標",ylabel="第二個座標",title="同一個方向，三種修改")
ax.legend(loc="lower right");ax.grid(alpha=.15)
save(fig,"direction-operations")

D=np.array([[1.,0.,1/np.sqrt(2)],[0.,1.,1/np.sqrt(2)]])
x=np.array([1.,1.])
lams=np.array([0.,.2,1.,3.])
amps=np.maximum(np.sqrt(2)-lams/2,0.)
recons=amps[:,None]*D[:,2]
sse=np.sum((recons-x)**2,axis=1)
l1=amps
f=np.array([.2,0.,1.]);real=np.array([1.2,.8]);err=real-D@f;c=2.
clamped=real+(c-f[2])*D[:,2]
results["sparse"]={"dictionary":D.tolist(),"axis_coefficients":[1,1,0],"diagonal_coefficients":[0,0,float(np.sqrt(2))],"axis_L1":2.,"diagonal_L1":float(np.sqrt(2)),
 "objective":"sum squared error + lambda * L1; nonnegative coefficients; unit dictionary columns",
 "lambda":lams.tolist(),"optimal_diagonal":amps.tolist(),"reconstructions":recons.tolist(),"SSE":sse.tolist(),"L1":l1.tolist(),
 "clamp":{"x":real.tolist(),"f":f.tolist(),"error":err.tolist(),"target":c,"changed_x":clamped.tolist(),"retained_error":(clamped-D@np.array([.2,0.,2.])).tolist()}}
fig,axes=plt.subplots(1,2,figsize=(12,4.8))
ax=axes[0]
for j in range(3):
 ax.annotate("",xy=D[:,j],xytext=(0,0),arrowprops={"arrowstyle":"->","color":["#31688e","#b66a2a","#2b8c7a"][j],"lw":2})
 ax.text(*(D[:,j]*1.12),f"d{j+1}",fontsize=13)
ax.scatter(*x,c="#222",s=45);ax.text(1.02,1.03,"x = (1, 1)")
ax.set(xlim=(-.1,1.4),ylim=(-.1,1.4),aspect="equal",title="兩種精確重建：L1 為 2 或 √2")
ax=axes[1];a=ax.twinx()
ax.plot(lams,amps,"o-",label="啟動係數",color="#2b8c7a")
a.plot(lams,sse,"s--",label="重建誤差 SSE",color="#b66a2a")
ax.set(xlabel="稀疏懲罰 λ",ylabel="對角方向的係數",title="λ 增加，係數縮小、重建誤差上升")
a.set_ylabel("重建誤差 SSE");ax.grid(alpha=.15)
h1,l1_=ax.get_legend_handles_labels();h2,l2_=a.get_legend_handles_labels();ax.legend(h1+h2,l1_+l2_,loc="center right")
fig.tight_layout();save(fig,"sparse-dictionary")

W=np.array([[1.,1.,0.],[0.,1.,1.]])
s=np.array([1.,0.,0.]);o=W@s;target=np.array([0.,1.]);ds=np.linalg.pinv(W)@(target-o)
null=np.array([1.,-1.,1.]);alternative=ds+null
results["lre"]={"W":W.tolist(),"s":s.tolist(),"o":o.tolist(),"target":target.tolist(),"delta_s":ds.tolist(),"edited_s":(s+ds).tolist(),"edited_output":(W@(s+ds)).tolist(),"minimum_norm":float(np.linalg.norm(ds)),"alternative_delta":alternative.tolist(),"alternative_norm":float(np.linalg.norm(alternative)),"alternative_output":(W@(s+alternative)).tolist(),"null_dot_minimum":float(null@ds)}
fig,axes=plt.subplots(1,2,figsize=(11,4.5))
p=np.arange(3)
axes[0].bar(p-.18,ds,.35,label="最小範數 Δs",color="#31688e")
axes[0].bar(p+.18,alternative,.35,label="Δs 加一個零空間向量",color="#b66a2a")
axes[0].set(xticks=p,xticklabels=["s1","s2","s3"],ylabel="修改量",title="相同目標，可以有不同的內部修改");axes[0].axhline(0,color="#777",lw=.7);axes[0].legend()
for v,n,c0 in [(o,"原輸出 (1, 0)","#777"),(target,"目標／修改後 (0, 1)","#2b8c7a")]:
 axes[1].annotate("",xy=v,xytext=(0,0),arrowprops={"arrowstyle":"->","color":c0,"lw":2})
 axes[1].scatter(*v,color=c0);axes[1].text(v[0]+.04,v[1]+.05,n,color=c0)
axes[1].set(xlim=(-.2,1.8),ylim=(-.2,1.4),xlabel="輸出座標 1",ylabel="輸出座標 2",title="W(s + Δs) = 目標")
fig.tight_layout();save(fig,"linear-relation-edit")

names=["this","these","that","those"]
before=np.array([.0006,.028,.0001,.007224])
after=np.array([.002496,.0125,.000308,.0028])
delta=(after-before)/np.minimum(before,after)
results["grammar"]={"tokens":names,"before":before.tolist(),"after":after.tolist(),"relative_change_min_denominator":delta.tolist(),"top_before":names[int(before.argmax())],"top_after":names[int(after.argmax())],"example_status":"自設機率，展示原論文百分比定義；非圖中原始機率反推值。"}
fig,ax=plt.subplots(figsize=(9,4.8));pos=np.arange(4)
ax.bar(pos-.18,before,.36,label="修改前",color="#31688e")
ax.bar(pos+.18,after,.36,label="修改後",color="#b66a2a")
for i,d in enumerate(delta):ax.text(i,max(before[i],after[i])*1.2,f"{d:+.0%}",ha="center")
ax.set(yscale="log",ylim=(.00006,.07),xticks=pos,xticklabels=names,ylabel="機率（對數刻度）",title="-124% 的分母是前後較小值，these 仍排名第一")
from matplotlib.ticker import NullFormatter
ax.set_yticks([.0001,.001,.01],["0.0001","0.001","0.01"]);ax.yaxis.set_minor_formatter(NullFormatter())
ax.legend();save(fig,"grammar-percent")

def toy(patch=None):
 # State columns: source entity, bridge entity available, final answer available.
 z=np.zeros((2,3));z[0,0]=1;hist=[]
 for layer in range(1,5):
  if layer==2:z[1,2]=z[0,1]
  if layer==3:z[0,1]=z[0,0]
  if patch is not None and layer==1:z[0]=patch.copy()
  hist.append(z.copy())
 return np.stack(hist)
first=toy();second=toy(first[2,0])
oracle=np.zeros((10,3),dtype=int)
oracle[[0,1,2,3],0]=1;oracle[[3,4,5,6],1]=1;oracle[[6,7],2]=1
results["backpatch"]={"description":"自設四層資料流；第 2 層讀取橋接資訊，第 3 層才在來源位置形成它。第二次把第一次第 3 層的來源向量替換到第 1 層後。","first":first.tolist(),"patched":second.tolist(),"first_output":float(first[-1,1,2]),"patched_output":float(second[-1,1,2]),"oracle_matrix":oracle.tolist(),"fixed_pair_accuracy":oracle.mean(0).tolist(),"any_pair_accuracy":float(oracle.any(1).mean())}
fig,axes=plt.subplots(1,3,figsize=(13,5))
for ax,data,title in zip(axes[:2],[first,second],["第一次：答案 0","第二次：答案 1"]):
 mat=np.stack([data[:,0,1],data[:,1,2]],axis=1)
 ax.imshow(mat,cmap="Blues",vmin=0,vmax=1,aspect="auto")
 ax.set(xticks=[0,1],xticklabels=["來源位置的\n橋接資訊","最後位置的\n答案資訊"],yticks=np.arange(4),yticklabels=["第 1 層後","第 2 層後","第 3 層後","第 4 層後"],title=title)
 for i in range(4):
  for j in range(2):ax.text(j,i,str(int(mat[i,j])),ha="center",va="center",color="white" if mat[i,j] else "#222")
axes[2].bar(["固定 A","固定 B","固定 C","逐題找任一組"],[*oracle.mean(0),oracle.any(1).mean()],color=["#31688e"]*3+["#b66a2a"])
axes[2].set(ylim=(0,1),ylabel="10 題中的成功比例",title="固定選一組與逐題搜索")
axes[2].tick_params(axis="x",rotation=25)
for i,v in enumerate([*oracle.mean(0),oracle.any(1).mean()]):axes[2].text(i,v+.03,f"{v:.0%}",ha="center")
fig.tight_layout();save(fig,"backpatch-and-selection")

# ICV's uncentered second-moment example: centering would erase a shared shift.
diff=np.array([[2.,0.],[2.,0.],[2.,0.]])
eigenvalues,eigenvectors=np.linalg.eigh(diff.T@diff/len(diff))
v=eigenvectors[:,-1];v=v if v[0]>=0 else -v
results["icv"]={"paired_differences":diff.tolist(),"second_moment":(diff.T@diff/len(diff)).tolist(),"top_direction":v.tolist(),"centered_second_moment":((diff-diff.mean(0)).T@(diff-diff.mean(0))/len(diff)).tolist()}
assert np.allclose(W@(s+ds),target)
assert abs(rh@(h-rh*(rh@h)))<1e-12
assert np.allclose(err,clamped-D@np.array([.2,0.,2.]))
assert first[-1,1,2]==0 and second[-1,1,2]==1
dest=R/"sources/notes/brain-extra2025-mechanics-results.json"
dest.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"results":str(dest),"figures":[p.name for p in OUT.glob("*.png")],"sparse_sse":sse.tolist(),"delta_s":ds.tolist(),"grammar_change":delta.tolist()},ensure_ascii=False))
