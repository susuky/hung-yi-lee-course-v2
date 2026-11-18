"""Figures from fixed Metric2019 arrays; no training."""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
OUT=Path("experiments/output/metric-meta-learning-2019")
DEST=Path("assets/figures/metricmeta2019")
DEST.mkdir(parents=True,exist_ok=True)
A=json.loads((OUT/"analysis.json").read_text())
M=json.loads((OUT/"mechanisms.json").read_text())
T=np.load(OUT/"mechanisms.npz")
D=np.load(OUT/"data.npz")
B=np.load(OUT/"evaluation-banks.npz")
RUNS=json.loads((OUT/"results.json").read_text())["runs"]+json.loads((OUT/"relative-followup/results.json").read_text())["runs"]
FRESH=json.loads((OUT/"notebook-seed73/results.json").read_text())["runs"]
COL={"siamese":"#276FBF","prototype":"#2A866F","relation":"#C85C43","relative":"#8654A3"}
LAB={"siamese":"Siamese","prototype":"Prototype","relation":"Concat relation","relative":"Relative features"}
COND=["way5-shot1","way5-shot5","way20-shot1","way20-shot5"]
CT=["5-way\n1-shot","5-way\n5-shot","20-way\n1-shot","20-way\n5-shot"]
plt.rcParams.update({"font.size":11,"figure.dpi":140,"axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})
MAN=[]
def save(fig,name):
 fig.savefig(DEST/(name+".png"),dpi=140,bbox_inches="tight")
 plt.close(fig)
 im=Image.open(DEST/(name+".png"))
 MAN.append({"id":name,"path":(DEST/(name+".png")).as_posix(),"width":im.width,"height":im.height,"kind":"computed"})
def heat(ax,a,xt,yt,title,vmin=None,vmax=None,fmt=".3f",cmap="YlGnBu"):
 im=ax.imshow(a,aspect="auto",vmin=vmin,vmax=vmax,cmap=cmap)
 lo=float(np.min(a) if vmin is None else vmin);hi=float(np.max(a) if vmax is None else vmax)
 for i in range(a.shape[0]):
  for j in range(a.shape[1]):
   rgba=im.cmap(im.norm(float(a[i,j])))
   luminance=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
   ax.text(j,i,format(float(a[i,j]),fmt),ha="center",va="center",color="#111111" if luminance>.55 else "white",fontsize=10)
 ax.set(xticks=range(len(xt)),xticklabels=xt,yticks=range(len(yt)),yticklabels=yt,title=title)
 return im
# 1 actual first held-out episode
fig,axs=plt.subplots(5,6,figsize=(10,8))
for k in range(5):
 cid=B["test_classes"][0,k]
 for j in range(6):
  idx=B["test_support"][0,k,j] if j<5 else B["test_query"][0,k,0]
  axs[k,j].imshow(D["images_uint8"][cid,idx],cmap="gray",vmin=0,vmax=255)
  axs[k,j].set_title(f"S{j+1}" if j<5 else "query",fontsize=10);axs[k,j].axis("off")
 fig.text(.015,.81-k*.16,f"Class {k}",va="center",fontsize=12)
fig.suptitle("Episode 0: five support examples and one shown query per class",y=.99)
fig.subplots_adjust(left=.08,right=.99,top=.93,bottom=.03,wspace=.12,hspace=.32)
save(fig,"01-episode")
# 2 means and query points
fig,ax=plt.subplots(figsize=(8,5))
s,q,c=T["proto_support"],T["proto_query"],T["proto_centroids"]
for k,color in enumerate([COL["siamese"],COL["relation"],COL["prototype"]]):
 ax.scatter(s[k,:,0],s[k,:,1],s=65,color=color,label=f"class {k}: support")
 ax.scatter(c[k,0],c[k,1],marker="X",s=140,color=color)
 for point in s[k]:ax.plot([point[0],c[k,0]],[point[1],c[k,1]],color=color,alpha=.5)
ax.scatter(q[:,0],q[:,1],s=150,marker="*",color="#222222",label="query")
for i,p in enumerate(q):ax.annotate(f"q{i}",p,xytext=(7,5),textcoords="offset points")
ax.set(xlabel="feature 1",ylabel="feature 2",title="A class prototype is its mean (X)")
ax.legend(loc="upper left",bbox_to_anchor=(1.01,1),fontsize=10)
fig.tight_layout();save(fig,"02-prototype-geometry")
# 3 support gradients
fig,axs=plt.subplots(1,2,figsize=(10,4))
heat(axs[0],T["proto_probability"],["class 0","class 1","class 2"],["q0","q1","q2"],"Query probabilities",0,1)
g=T["proto_support_gradient"].reshape(6,2);lim=abs(g).max()
heat(axs[1],g,["feature 1","feature 2"],["0:S1","0:S2","1:S1","1:S2","2:S1","2:S2"],"Gradient on each support vector",-lim,lim,fmt=".2g",cmap="coolwarm")
fig.tight_layout();save(fig,"03-prototype-gradient")
# 4 aggregation order
fig,axs=plt.subplots(1,2,figsize=(10,4))
for k,(vals,col) in enumerate(zip(T["readout_support"][:,:,0],[COL["prototype"],COL["siamese"]])):
 axs[0].scatter(vals,[k]*len(vals),s=80,color=col,label=f"class {'AB'[k]} support")
 axs[0].scatter([vals.mean()],[k],marker="X",s=140,color=col)
axs[0].axvline(0,color="#222222",linestyle="--",label="query = 0")
axs[0].set(yticks=[0,1],yticklabels=["Class A","Class B"],xlabel="feature",ylim=(-.5,1.7),title="A mean may lie between distant examples")
axs[0].legend(fontsize=8,loc="upper center")
x=np.arange(2)
axs[1].bar(x-.18,T["readout_prototype_probability"][0],.36,label="Mean, then compare",color=COL["prototype"])
axs[1].bar(x+.18,T["readout_matching_probability"][0],.36,label="Compare, then sum",color=COL["siamese"])
axs[1].set(xticks=x,xticklabels=["Class A","Class B"],ylim=(0,1),ylabel="probability")
axs[1].legend(fontsize=9)
fig.tight_layout();save(fig,"04-readout-order")
# 5 equal score selective duplicates
fig,ax=plt.subplots(figsize=(7,4))
x=np.arange(2);v=np.array([[.5,.5],[2/3,1/3]])
for i,col in enumerate([COL["siamese"],COL["relation"]]):
 ax.bar(x+(i-.5)*.34,v[:,i],.34,color=col,label=f"Class {'AB'[i]}")
 for j in range(2):ax.text(x[j]+(i-.5)*.34,v[j,i]+.025,f"{v[j,i]:.3f}",ha="center")
ax.set(xticks=x,xticklabels=["One example per class","Duplicate only class A"],ylim=(0,.82),ylabel="class attention mass")
ax.legend();fig.tight_layout();save(fig,"05-duplicate-class")
# 6 branch gradients
fig,axs=plt.subplots(1,3,figsize=(11,3.7))
gg=[T["siamese_left_gradient"],T["siamese_right_gradient"],T["siamese_shared_gradient"]]
limit=max(abs(g).max() for g in gg)
for ax,g,title in zip(axs,gg,["Left branch","Right branch","Shared W: add both"]):
 heat(ax,g,["input 1","input 2"],["hidden 1","hidden 2"],title,-limit,limit,fmt=".3f",cmap="coolwarm")
fig.suptitle("One shared parameter receives two contributions")
fig.tight_layout();save(fig,"06-shared-gradient")
# 7 PCA nuisance
fig,axs=plt.subplots(1,2,figsize=(9,4.2))
for k,col in enumerate([COL["siamese"],COL["relation"]]):
 take=T["pca_labels"]==k
 axs[0].scatter(T["pca_samples"][take,0],T["pca_samples"][take,1],s=70,color=col,label=f"class {k}")
 axs[1].scatter(T["pca_first_coordinate"][take],np.full(take.sum(),k),s=70,color=col)
axs[0].set(xlabel="label-relevant feature",ylabel="large background variation",title="Two labels differ on the small axis")
axs[0].legend()
axs[1].set(xlabel="first principal coordinate",yticks=[0,1],yticklabels=["class 0","class 1"],ylim=(-.4,1.4),title="99.75% variance; overlapping labels")
fig.tight_layout();save(fig,"07-pca-background")
# 8 normalization
fig,axs=plt.subplots(1,2,figsize=(9,4))
for v,col,name in [(T["norm_x"],COL["siamese"],"u=(0.6,0.8)"),(T["norm_z"],COL["relation"],"v=(0.8,0.6)")]:
 u=v/np.linalg.norm(v);axs[0].arrow(0,0,*u,color=col,width=.015,length_includes_head=True)
 axs[0].text(u[0]+.03,u[1],name,color=col)
axs[0].set(xlim=(0,1.5),ylim=(0,1.1),aspect="equal",xlabel="unit feature 1",ylabel="unit feature 2",title="Cosine = 0.96; squared distance = 0.08")
heat(axs[1],T["normalization_jacobian"],["x1","x2"],["u1","u2"],"Jacobian of x / ||x||",-.13,.13,fmt=".3f",cmap="coolwarm")
fig.tight_layout();save(fig,"08-normalization")
# 9 triplet
fig,ax=plt.subplots(figsize=(8,5))
theta=np.linspace(0,np.pi/2,100);ax.plot(np.cos(theta),np.sin(theta),color="#BBBBBB")
offset=[(12,-15),(12,0),(12,-3),(12,7),(12,0)]
for i,(name,col) in enumerate(zip(["anchor 0 deg","positive 20 deg","hard 10 deg","semi-hard 30 deg","easy 90 deg"],["#222222",COL["prototype"],COL["relation"],"#B77B15",COL["siamese"]])):
 v=T["triplet_unit_vectors"][i];ax.scatter(*v,s=80,color=col)
 ax.annotate(name,v,xytext=offset[i],textcoords="offset points",fontsize=10,color=col)
ax.set(xlim=(-.08,1.65),ylim=(-.12,1.15),aspect="equal",xlabel="unit feature 1",ylabel="unit feature 2",title="FaceNet: squared-distance hinge, margin 0.2")
fig.tight_layout();save(fig,"09-triplet")
# 10 different objective definitions
fig,axs=plt.subplots(1,2,figsize=(10,4))
d=np.linspace(-4,4,301);axs[0].plot(d,2/(1+np.exp(-d))**2,color=COL["siamese"])
axs[0].set(xlabel="ordinary distance: d(pos) - d(neg)",ylabel="softmax MSE",title="Earlier Triplet Network")
d=np.linspace(-1,1,301);axs[1].plot(d,np.maximum(d+.2,0),color=COL["prototype"])
axs[1].set(xlabel="squared distance: d(pos)^2 - d(neg)^2",ylabel="hinge loss",title="FaceNet, alpha = 0.2")
fig.tight_layout();save(fig,"10-triplet-objectives")
# 11 angular formulas
fig,axs=plt.subplots(1,2,figsize=(11,4.3))
t=T["margin_theta"];mask=t<=np.deg2rad(140)
axs[0].plot(np.rad2deg(t),T["margin_sphere4_psi"],color=COL["siamese"],label="monotone piecewise psi")
axs[0].plot(np.rad2deg(t),np.cos(4*t),color="#777777",linestyle="--",label="cos(4 theta) alone")
axs[0].set(xlabel="target angle (degrees)",ylabel="score before feature norm",title="SphereFace m = 4");axs[0].legend(fontsize=9)
for key,label,col in [("ordinary_cosine","cos(theta)","#222222"),("am035","cos(theta) - 0.35",COL["relation"]),("arc05","cos(theta + 0.5)",COL["prototype"])]:
 axs[1].plot(np.rad2deg(t[mask]),T["margin_"+key][mask],label=label,color=col)
axs[1].set(xlabel="target angle (degrees)",ylabel="score before global scale",title="AM-Softmax and ArcFace")
axs[1].legend(fontsize=9)
fig.tight_layout();save(fig,"11-angular-margins")
# 12 boundaries
fig,ax=plt.subplots(figsize=(8,4))
bound=M["margins"]["class1_boundary_degrees"];names=list(bound)
ax.barh(range(4),[bound[k] for k in names],color=["#777777",COL["siamese"],COL["relation"],COL["prototype"]])
for i,k in enumerate(names):ax.text(bound[k]+.5,i,f"{bound[k]:.2f} deg",va="center")
ax.set(yticks=range(4),yticklabels=["Ordinary","Sphere m=4","AM m=0.35","Arc m=0.5"],xlim=(0,55),xlabel="angle from the class-1 weight",title="Two weight directions 90 degrees apart: class-1 training boundary")
ax.invert_yaxis();fig.tight_layout();save(fig,"12-angular-boundaries")
# 13 reads
fig,axs=plt.subplots(1,2,figsize=(10,4))
heat(axs[0],T["fce_original_attention"],["A1","A2","B1","B2"],["read 1","read 2","read 3"],"Attention before each state update",0,1)
h=T["fce_original_h"]
axs[1].plot(h[:,0],h[:,1],marker="o",color=COL["prototype"])
for i,p in enumerate(h):axs[1].annotate(f"h{i}",p,xytext=(5,5),textcoords="offset points")
axs[1].set(xlabel="hidden 1",ylabel="hidden 2",title="Fixed-weight query LSTM states")
fig.tight_layout();save(fig,"13-fce-reads")
# 14 FCE order
fig,axs=plt.subplots(1,2,figsize=(10,4))
delta=T["fce_permuted_context_aligned"]-T["fce_context"]
heat(axs[0],delta,["feature 1","feature 2"],["A1","A2","B1","B2"],"Reordered then aligned: context change",-.2,.2,fmt=".3f",cmap="coolwarm")
v=np.array([M["fce"]["basic_class_probability"],M["fce"]["original_class_probability"],M["fce"]["permuted_class_probability"]])
for k,col in enumerate([COL["siamese"],COL["relation"]]):axs[1].bar(np.arange(3)+(k-.5)*.34,v[:,k],.34,label=f"Class {'AB'[k]}",color=col)
axs[1].set(xticks=range(3),xticklabels=["Basic","FCE\noriginal","FCE\nreordered"],ylim=(0,1),ylabel="probability")
axs[1].legend();fig.tight_layout();save(fig,"14-fce-order")
# 15 relation asymmetry
fig,ax=plt.subplots(figsize=(7,4))
v=[M["relation"][k] for k in ["score_ab","score_ba","score_aa"]]
ax.bar(range(3),v,color=[COL["siamese"],COL["relation"],COL["prototype"]])
for i,x in enumerate(v):ax.text(i,x+.03,f"{x:.3f}",ha="center")
ax.set(xticks=range(3),xticklabels=["score(a, b)","score(b, a)","score(a, a)"],ylim=(0,1),ylabel="sigmoid output",title="A concatenation MLP need not be symmetric")
fig.tight_layout();save(fig,"15-relation-asymmetry")
# 16 constant optimum with actual values
fig,axs=plt.subplots(1,2,figsize=(10,4))
axs[0].plot(T["constant_relation_score"],T["constant_relation_mse"],color=COL["relation"])
axs[0].scatter([.2],[.16],color="#222222");axs[0].annotate("(0.2, 0.16)",(.2,.16),xytext=(.35,.28),arrowprops={"arrowstyle":"->"})
axs[0].set(xlabel="constant score r",ylabel="MSE",title="One positive and four negatives")
rr=[r for r in A["runs"] if r["method"]=="relation"]
x=np.arange(3)
axs[1].plot(x,[r["constant_diagnostic"]["mean_positive"] for r in rr],"o-",color=COL["prototype"],label="positive scores")
axs[1].plot(x,[r["constant_diagnostic"]["mean_negative"] for r in rr],"x--",color=COL["relation"],label="negative scores")
axs[1].axhline(.2,color="#777777",linestyle=":")
axs[1].set(xticks=x,xticklabels=[str(r["seed"]) for r in rr],xlabel="seed",ylabel="mean score",ylim=(.1997,.2002),title="Final concat models: almost equal scores")
axs[1].ticklabel_format(axis="y",useOffset=False);axs[1].legend(fontsize=9)
fig.tight_layout();save(fig,"16-constant-mse")
# 17 validation
fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
for ax,method in zip(axs.ravel(),COL):
 for i,r in enumerate(v for v in RUNS if v["method"]==method):
  xs=[v["step"] for v in r["history"]];ys=[v["way5-shot5"]["accuracy"] for v in r["history"]]
  ax.plot(xs,ys,linestyle=["-","--",":"][i],color=COL[method],label=f"seed {r['seed']}")
  j=xs.index(r["selected_step"]);ax.scatter([xs[j]],[ys[j]],s=65,facecolors="none",edgecolors=COL[method])
 ax.set(title=LAB[method],xlabel="Adam updates",ylabel="validation accuracy",ylim=(0,1))
 ax.legend(fontsize=9)
fig.suptitle("Selected checkpoints are circled; every run completes 1,200 updates")
fig.tight_layout();save(fig,"17-training-curves")
# 18 all conditions
fig,ax=plt.subplots(figsize=(9,5))
for method in COL:
 v=np.array([[r["selected"][k]["accuracy"] for k in COND] for r in RUNS if r["method"]==method])
 for i,row in enumerate(v):ax.plot(range(4),row,color=COL[method],alpha=.28,linestyle=["-","--",":"][i])
 ax.plot(range(4),v.mean(0),marker="o",lw=2.5,color=COL[method],label=LAB[method])
ax.set(xticks=range(4),xticklabels=CT,ylim=(0,1),ylabel="test accuracy",title="Thin lines: seeds 17, 29, 43; thick line: mean")
ax.legend(ncol=2,fontsize=10);fig.tight_layout();save(fig,"18-test-conditions")
# 19 baselines
fig,ax=plt.subplots(figsize=(9,4.8))
names=["Raw pixels","Untrained\nencoder","Siamese","Prototype","Concat\nrelation","Relative\nfeatures"]
vals=[A["pixel_prototype"]["way5-shot5"]["accuracy"],np.mean([r["conditions"]["way5-shot5"]["accuracy"] for r in A["untrained_prototype"]])]+[A["selected_results"][m]["way5-shot5"]["mean"] for m in COL]
ax.bar(range(6),vals,color=["#777777","#BBBBBB"]+list(COL.values()))
for i,v in enumerate(vals):
 top=max([v]+(A["selected_results"][list(COL)[i-2]]["way5-shot5"]["values"] if i>=2 else []))
 ax.text(i,top+.025,f"{100*v:.1f}%",ha="center")
for i,method in enumerate(COL):ax.scatter(np.full(3,i+2),A["selected_results"][method]["way5-shot5"]["values"],s=27,color="#222222",zorder=4)
ax.set(xticks=range(6),xticklabels=names,ylim=(0,1),ylabel="5-way 5-shot accuracy",title="Same test episodes; dots are the three trained seeds")
fig.tight_layout();save(fig,"19-baselines")
# 20 fixed embeddings readouts
mat=np.array([[np.mean([r["selected"]["way5-shot5"]["accuracy"] for r in RUNS if r["method"]==m])]+[np.mean([r["readouts"][k]["accuracy"] for r in RUNS if r["method"]==m]) for k in ["prototype","cosine","matching_l2"]] for m in COL])
fig,ax=plt.subplots(figsize=(9,4.5))
im=heat(ax,mat,["Native head","Prototype","Cosine proto","Matching L2"],[LAB[m] for m in COL],"Fixed selected embeddings; mean of three seeds",0,1)
fig.colorbar(im,ax=ax,label="5-way 5-shot accuracy")
fig.tight_layout();save(fig,"20-readouts")
# 21 increasing shot
fig,ax=plt.subplots(figsize=(9,4.8))
for method in COL:
 rows=[r for r in A["runs"] if r["method"]==method]
 v=np.array([[p["accuracy"] for p in r["shot_curve"]] for r in rows])
 for i,rr in enumerate(v):ax.plot(range(1,6),rr,color=COL[method],alpha=.25,linestyle=["-","--",":"][i])
 ax.plot(range(1,6),v.mean(0),marker="o",lw=2.3,color=COL[method],label=LAB[method])
ax.set(xticks=range(1,6),xlabel="support images per class",ylabel="5-way test accuracy",ylim=(0,1),title="The same 500 episodes and queries across all five shot counts")
ax.legend(ncol=2);fig.tight_layout();save(fig,"21-shot-curves")
# 22 score matrices common scale, final weights
fig,axs=plt.subplots(1,2,figsize=(9,7),sharey=True)
for ax,(method,folder) in zip(axs,[("relation",OUT),("relative",OUT/"relative-followup")]):
 raw=np.load(folder/f"{method}-seed-17-final-way5-shot5.npz")["raw_scores"][0]
 im=ax.imshow(raw,vmin=0,vmax=1,cmap="YlGnBu",aspect="auto")
 for b in [4.5,9.5,14.5,19.5]:ax.axhline(b,color="white",lw=1)
 ax.set(xticks=range(5),xlabel="candidate class",ylabel="query (five per true class)",title=LAB[method])
fig.colorbar(im,ax=axs.ravel().tolist(),label="raw sigmoid score",fraction=.035,pad=.04)
fig.suptitle("Episode 0, final seed 17; both panels use the same 0-1 scale")
fig.subplots_adjust(top=.88,bottom=.08,left=.09,right=.84,wspace=.25)
save(fig,"22-relation-scores")
# 23 feature spread
fig,ax=plt.subplots(figsize=(9,4.5))
x=np.arange(4)
for j,(key,title,col) in enumerate([("within_class_squared_distance","Within class",COL["siamese"]),("between_class_centroid_squared_distance","Between class means",COL["relation"])]):
 vals=[np.mean([r["spread"]["final"][key] for r in A["runs"] if r["method"]==m]) for m in COL]
 ax.bar(x+(j-.5)*.34,vals,.34,label=title,color=col)
ax.set(xticks=x,xticklabels=[LAB[m] for m in COL],yscale="log",ylabel="mean squared feature distance (log scale)",title="Final embeddings of all 659 held-out classes")
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2);fig.tight_layout();save(fig,"23-embedding-spread")
# 24 paired task differences
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,b in zip(axs,["siamese","relative"]):
 dif=np.load(OUT/"analysis"/f"paired-prototype-minus-{b}-seed-17.npz")["difference"]
 ax.hist(dif,bins=np.arange(-1.02,1.061,.04),color=COL[b],alpha=.8)
 ax.set_xlim(float(dif.min())-.06,float(dif.max())+.06)
 ax.axvline(0,color="#222222",lw=1);ax.axvline(dif.mean(),color=COL["prototype"],linestyle="--",label=f"mean {dif.mean():+.4f}")
 ax.set(xlabel=f"Prototype minus {LAB[b]} accuracy",ylabel="episodes",title="Seed 17, paired 500 test episodes");ax.legend(fontsize=9)
fig.tight_layout();save(fig,"24-paired-differences")
# 25-26 first predefined disagreements
for name,tag in [("prototype_correct_siamese_wrong","25-case-proto"),("siamese_correct_prototype_wrong","26-case-siamese")]:
 loc=A["cases"][name];eid,qi=loc["first_episode"],loc["first_query"];truth=qi//5
 pp=np.load(OUT/"prototype-seed-17-selected-way5-shot5.npz")["prediction"][eid,qi]
 sp=np.load(OUT/"siamese-seed-17-selected-way5-shot5.npz")["prediction"][eid,qi]
 wrong=int(sp if pp==truth else pp);classes=[truth,wrong]
 fig,axs=plt.subplots(2,6,figsize=(10,4.5))
 for row,k in enumerate(classes):
  cid=B["test_classes"][eid,k]
  for j in range(5):
   axs[row,j].imshow(D["images_uint8"][cid,B["test_support"][eid,k,j]],cmap="gray",vmin=0,vmax=255)
   axs[row,j].set_title(f"class {k}: S{j+1}",fontsize=9);axs[row,j].axis("off")
  axs[row,5].axis("off")
 cid=B["test_classes"][eid,truth];idx=B["test_query"][eid,truth,qi%5]
 axs[0,5].imshow(D["images_uint8"][cid,idx],cmap="gray",vmin=0,vmax=255)
 axs[0,5].set_title(f"query: true {truth}",fontsize=10)
 axs[1,5].text(.0,.6,f"Prototype: {pp}\nSiamese: {sp}",transform=axs[1,5].transAxes,fontsize=12,va="center")
 fig.suptitle(f"Episode {eid}, query {qi}: true and mistaken classes shown (2 of 5)")
 fig.tight_layout();save(fig,tag)
# 27 feature hallucination
fig,axs=plt.subplots(1,2,figsize=(10,4))
aug=T["hallucination_generated_and_seed"][:,:,0];cent=T["hallucination_centroids"][:,0]
for k,col in enumerate([COL["siamese"],COL["relation"]]):
 axs[0].scatter(aug[k],np.full(3,k),s=[100,65,65],color=col)
 axs[0].scatter([cent[k]],[k],s=120,marker="X",color="#222222",zorder=4)
 for j,x in enumerate(aug[k]):axs[0].annotate(["seed","z=-1","z=+1"][j],(x,k),xytext=(0,13 if j==0 else -23),textcoords="offset points",ha="center",fontsize=9)
axs[0].set(yticks=[0,1],yticklabels=["A","B"],ylim=(-.7,1.6),xlabel="feature",title="Black X: mean including the seed")
grad=T["hallucination_gradient"];axs[1].bar(["displacement a","noise scale b"],grad,color=[COL["prototype"],COL["siamese"]])
for i,v in enumerate(grad):axs[1].text(i,v+(.003 if v>=0 else -.004),f"{v:.5f}",ha="center",va="bottom" if v>=0 else "top")
axs[1].set(ylim=(-.08,.025),ylabel="query CE gradient",title="Symmetric noise cancels in the mean")
axs[1].axhline(0,color="#777777",lw=1)
fig.tight_layout();save(fig,"27-hallucination")
# 28 notebook new seed, shorter training
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
for r in FRESH:
 h=r["history"];xs=[x["step"] for x in h];ys=[x["way5-shot5"]["accuracy"] for x in h]
 axs[0].plot(xs,ys,marker=".",color=COL[r["method"]],label=LAB[r["method"]])
 j=xs.index(r["selected_step"]);axs[0].scatter([xs[j]],[ys[j]],s=65,facecolors="none",edgecolors=COL[r["method"]])
 axs[1].plot(range(4),[r["selected"][k]["accuracy"] for k in COND],marker="o",color=COL[r["method"]],label=LAB[r["method"]])
axs[0].set(xlabel="updates",ylabel="validation accuracy",ylim=(0,1),title="Fresh seed 73: 400 updates per model")
axs[1].set(xticks=range(4),xticklabels=CT,ylabel="test accuracy",ylim=(0,1),title="Selected checkpoints")
axs[0].legend(fontsize=8,ncol=2,loc="upper left")
fig.tight_layout();save(fig,"28-fresh-seed")
Path("sources/notes/20261115-twentyseventh-metric-meta2019-computed-assets.json").write_text(json.dumps(MAN,indent=2),encoding="utf-8")
print(json.dumps({"computed_images":len(MAN),"directory":DEST.as_posix()}))
