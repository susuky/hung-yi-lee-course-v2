"""Run from the project root: python experiments/morning-factorization2026-examples.py"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=Path("experiments/output/morning-factorization2026")
FIG=Path("assets/experiments/morning-factorization2026")
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
font=Path(r"C:\Windows\Fonts\msjh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams["axes.unicode_minus"]=False
plt.rcParams["font.size"]=12
BLUE="#1877a8";ORANGE="#d96b27";GREEN="#338251";GRAY="#777777"
def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x
def savefig(fig,name):
    fig.savefig(FIG/name,dpi=160,bbox_inches="tight");plt.close(fig)
def fit_pca(X):
    mean=X.mean(0);Xc=X-mean;C=Xc.T@Xc/len(X)
    val,W=np.linalg.eigh(C);order=np.argsort(val)[::-1];val=val[order];W=W[:,order]
    for j in range(W.shape[1]):
        if W[np.argmax(np.abs(W[:,j])),j]<0:W[:,j]*=-1
    return {"mean":mean,"centered":Xc,"covariance":C,"eigenvalues":val,"axes":W,
            "scores":Xc@W,"variance_ratio":val/val.sum()}
def reconstruct(X,fit,k):
    W=fit["axes"][:,:k]
    return (X-fit["mean"])@W@W.T+fit["mean"]
def fit_logistic(X,y,steps=1000,lr=.5):
    w=np.zeros(X.shape[1]);b=0.
    for _ in range(steps):
        p=1/(1+np.exp(-(X@w+b)));e=p-y
        w-=lr*(X.T@e/len(X));b-=lr*e.mean()
    return w,b
def fit_linear_ae(X,k=1,seed=42,steps=5000,lr=.05):
    rng=np.random.default_rng(seed)
    A=rng.normal(0,.3,(X.shape[1],k));B=rng.normal(0,.3,(k,X.shape[1]))
    trace=[]
    checkpoints={0,1,10,100,500,1000,2000,5000}
    for step in range(steps+1):
        H=X@A;E=H@B-X
        if step in checkpoints:trace.append({"step":step,"sse":np.sum(E*E),"mse":np.mean(E*E)})
        if step==steps:break
        gA=X.T@E@B.T/X.size;gB=H.T@E/X.size
        A-=lr*gA;B-=lr*gB
    return {"seed":seed,"steps":steps,"lr":lr,"objective":"0.5 * mean((X @ A @ B - X)**2)",
            "encoder":A,"decoder":B,"product":A@B,"reconstruction":X@A@B,
            "sse":np.sum((X@A@B-X)**2),"trace":trace,
            "encoder_norm":np.linalg.norm(A),"decoder_norm":np.linalg.norm(B)}
def fit_masked(Robs,M,rank=2,seed=7,steps=18000,lr=.2,positive_initial=False):
    rng=np.random.default_rng(seed)
    if positive_initial:
        P=rng.uniform(.1,2,(Robs.shape[0],rank));Q=rng.uniform(.1,2,(Robs.shape[1],rank))
    else:
        P=rng.normal(0,.3,(Robs.shape[0],rank));Q=rng.normal(0,.3,(Robs.shape[1],rank))
    n=M.sum();trace=[]
    checkpoints={0,1,10,100,1000,3000,6000,18000}
    for step in range(steps+1):
        pred=P@Q.T;E=np.where(M,pred-Robs,0.)
        if step in checkpoints:trace.append({"step":step,"observed_mse":np.sum(E*E)/n,"prediction":pred.copy()})
        if step==steps:break
        gP=E@Q/n;gQ=E.T@P/n
        P-=lr*gP;Q-=lr*gQ
    return {"rank":rank,"seed":seed,"steps":steps,"lr":lr,"P":P,"Q":Q,
            "prediction":P@Q.T,"observed_mse":np.mean(((P@Q.T-Robs)[M])**2),"trace":trace}
def fit_nmf(X,rank=2,seed=17,steps=6000,lr=2.):
    rng=np.random.default_rng(seed)
    A=rng.uniform(.1,.6,(len(X),rank));B=rng.uniform(.1,.6,(X.shape[1],rank))
    trace=[];checkpoints={0,1,10,100,500,1000,2000,4000,6000}
    for step in range(steps+1):
        E=A@B.T-X
        if step in checkpoints:trace.append({"step":step,"mse":np.mean(E*E)})
        if step==steps:break
        gA=E@B/X.size;gB=E.T@A/X.size
        A=np.maximum(0,A-lr*gA);B=np.maximum(0,B-lr*gB)
    return {"seed":seed,"steps":steps,"lr":lr,"A":A,"B":B,"prediction":A@B.T,
            "mse":np.mean((A@B.T-X)**2),"trace":trace}

X=np.array([[2.,1.],[1.,2.],[-1.,-2.],[-2.,-1.]])
fit=fit_pca(X);recon=reconstruct(X,fit,1)
mu=np.array([10.,-10.]);Xs=X+mu;shift_fit=fit_pca(Xs)
unc_C=Xs.T@Xs/len(Xs);uv,U=np.linalg.eigh(unc_C);ui=np.argsort(uv)[::-1];uv=uv[ui];U=U[:,ui]
u=U[:,0]
if u[0]<0:u=-u
unc_recon=Xs@u[:,None]@u[None,:]
angles=np.arange(0,181)
directions=np.c_[np.cos(np.deg2rad(angles)),np.sin(np.deg2rad(angles))]
angle_var=np.einsum("ij,jk,ik->i",directions,fit["covariance"],directions)
angle_sse=len(X)*(np.trace(fit["covariance"])-angle_var)
unbiased=fit["covariance"]*len(X)/(len(X)-1)
S=np.linalg.svd(X,compute_uv=False)
pca={"data":X,"fit":fit,"rank1_reconstruction":recon,"rank1_sse":np.sum((X-recon)**2),
     "rank1_per_row_squared_error":np.sum((X-recon)**2,axis=1),
     "sample_covariance_nminus1":unbiased,"eigenvalues_nminus1":fit["eigenvalues"]*4/3,
     "singular_values":S,"angles":angles,"angle_variance":angle_var,"angle_sse":angle_sse,
     "shifted":{"data":Xs,"mean":mu,"centered_fit":shift_fit,
        "centered_reconstruction":reconstruct(Xs,shift_fit,1),"centered_sse":np.sum((Xs-reconstruct(Xs,shift_fit,1))**2),
        "uncentered_second_moment":unc_C,"uncentered_eigenvalues":uv,"uncentered_axis":u,
        "uncentered_reconstruction":unc_recon,"uncentered_sse":np.sum((Xs-unc_recon)**2),
        "retained_uncentered_energy_ratio":uv[0]/uv.sum(),
        "retained_centered_variance_on_uncentered_axis":u@fit["covariance"]@u/np.trace(fit["covariance"])},
     "pair_collapse":{"rows":[0,1],"original_squared_distance":np.sum((X[0]-X[1])**2),
                     "projected_squared_distance":float((fit["scores"][0,0]-fit["scores"][1,0])**2)}}
scales=np.array([1.,100.]);Xu=X*scales;ufit=fit_pca(Xu)
std=Xu.std(0,ddof=0);Z=Xu/std;zfit=fit_pca(Z)
pca["units"]={"scaled_data":Xu,"unit_scales":scales,"raw_fit":ufit,"std_ddof0":std,"standardized_fit":zfit,
    "raw_reconstruction_original_units":reconstruct(Xu,ufit,1)/scales,
    "standardized_reconstruction_original_units":reconstruct(Z,zfit,1)*std/scales,
    "score_coefficients_in_scaled_units":zfit["axes"][:,0]/std}
train=np.array([[x,y] for x in [-3.,-1.,1.,3.] for y in [-.2,.2]])
yt=(train[:,1]>0).astype(float)
cf=fit_pca(train)
rng=np.random.default_rng(20261111)
test_x=rng.uniform(-4,4,256);test=np.array([[x,y+rng.normal(0,.02)] for x in test_x for y in [-.2,.2]])
test_y=np.tile([0,1],256)
study={}
for name,k in [("full_2d",None),("pca_1d",1),("pca_2d",2)]:
    A=train if k is None else (train-cf["mean"])@cf["axes"][:,:k]
    B=test if k is None else (test-cf["mean"])@cf["axes"][:,:k]
    w,b=fit_logistic(A,yt)
    prob=1/(1+np.exp(-(B@w+b)));pred=(prob>=.5).astype(int)
    study[name]={"k":k,"weights":w,"bias":b,"test_accuracy":np.mean(pred==test_y),
                 "test_probabilities":prob,"test_predictions":pred}
pca["classification"]={"train":train,"train_labels":yt,"test":test,"test_labels":test_y,
    "pca_fit":cf,"classifier_config":{"steps":1000,"lr":.5,"initialization":"zeros"},
    "test_seed":20261111,"threshold":.5,"models":study,
    "roles":{"pca_and_classifier_fit":"8 training rows only","evaluation":"512 separately generated test rows"}}
pca["linear_autoencoder"]=fit_linear_ae(X)
ae=pca["linear_autoencoder"]
ae["product_error_to_pca_projector"]=np.linalg.norm(ae["product"]-fit["axes"][:,:1]@fit["axes"][:,:1].T)
ae["scale_by_three_same_reconstruction_error"]=np.max(np.abs(X@(ae["encoder"]*3)@(ae["decoder"]/3)-ae["reconstruction"]))
skew=np.array([[1.,1.],[0.,1.]])
A=fit["axes"]@skew;B=np.linalg.inv(skew)@fit["axes"].T
pca["alternative_full_encoder"]={"encoder":A,"decoder":B,"gram":A.T@A,
    "hidden_covariance":(X@A).T@(X@A)/4,"reconstruction_sse":np.sum((X@A@B-X)**2)}
dep=np.array([-2.,-1.,0.,1.,2.]);D=np.c_[dep,dep**2-2]
pca["uncorrelated_dependent"]={"data":D,"covariance":D.T@D/5,"rule":"second = first**2 - 2"}

Ptrue=np.array([[2.,0.],[0.,2.],[1.,1.]])
Qtrue=np.array([[2.,0.],[0.,2.],[1.,1.],[2.,1.]])
truth=Ptrue@Qtrue.T;mask=np.ones(truth.shape,dtype=bool);mask[2,3]=False
observed=np.where(mask,truth,0.)
rank2=fit_masked(observed,mask);rank1=fit_masked(observed,mask,rank=1)
a,s,b=np.linalg.svd(observed,full_matrices=False);zerofill=(a[:,:2]*s[:2])@b[:2]
for m in [rank2,rank1]:
    m["heldout_prediction"]=m["prediction"][2,3];m["heldout_squared_error"]=(m["prediction"][2,3]-truth[2,3])**2
gauge=np.array([[1.,1.],[0.,1.]])
Pg=Ptrue@gauge;Qg=Qtrue@np.linalg.inv(gauge).T
P0=np.array([[1.,0.],[0.,1.]]);Q0=np.array([[1.,1.],[1.,-1.]])
R0=np.array([[2.,0.],[0.,1.]]);M0=np.array([[1,0],[1,1]],dtype=bool)
E0=np.where(M0,P0@Q0.T-R0,0.)
gP=E0@Q0/3;gQ=E0.T@P0/3;P1=P0-.3*gP;Q1=Q0-.3*gQ
manual={"R_observed_placeholder":R0,"mask":M0,"P_before":P0,"Q_before":Q0,"error":E0,
        "gradient_P":gP,"gradient_Q":gQ,"lr":.3,"P_after":P1,"Q_after":Q1,
        "prediction_after":P1@Q1.T,"loss_before":np.sum(E0**2)/6,
        "loss_after":np.sum(((P1@Q1.T-R0)[M0])**2)/6}
amb_obs=np.diag([1.,4.]);amb_mask=np.eye(2,dtype=bool)
amb_runs=[fit_masked(amb_obs,amb_mask,rank=1,seed=s,steps=6000,lr=.1,positive_initial=True) for s in [3,7,11]]
amb_exact=[np.array([[1.,a],[4/a,4.]]) for a in [1.,2.,4.]]
mf={"truth_used_only_for_evaluation":truth,"observed_input":observed,"mask":mask,
    "known_zero_positions":[[0,1],[1,0]],"heldout_position":[2,3],
    "rank2":rank2,"rank1":rank1,
    "zero_filled_svd":{"prediction":zerofill,"observed_mse":np.mean(((zerofill-truth)[mask])**2),
                        "heldout_prediction":zerofill[2,3],"heldout_squared_error":(zerofill[2,3]-truth[2,3])**2},
    "manual_step":manual,"gauge":{"P":Ptrue,"Q":Qtrue,"S":gauge,"P_changed":Pg,"Q_changed":Qg,
        "product_max_difference":np.max(np.abs(Pg@Qg.T-truth)),
        "squared_factor_norm_before":np.sum(Ptrue**2)+np.sum(Qtrue**2),
        "squared_factor_norm_after":np.sum(Pg**2)+np.sum(Qg**2)},
    "ambiguous":{"observed":amb_obs,"mask":amb_mask,"exact_completions":amb_exact,"runs":amb_runs,
        "chosen_evaluation_truth":amb_exact[0]},
    "bias_example":{"global_mean":3.,"user_bias":.5,"item_bias":.2,"interaction":-.4,"prediction":3.3}}
v=np.zeros((5,5));v[:,2]=1
h=np.zeros((5,5));h[2,:]=1
parts=np.stack([v.ravel(),h.ravel()],axis=1)
coef=np.array([[1.,0.],[0.,1.],[1.,1.],[2.,1.],[1.,2.],[2.,2.]])
images=coef@parts.T;nmf=fit_nmf(images)
norms=np.linalg.norm(nmf["B"],axis=0)
display_parts=nmf["B"]/norms
display_coeff=nmf["A"]*norms
zeroA=np.zeros((6,2));zeroB=np.zeros((25,2));ze=zeroA@zeroB.T-images
nmf.update({"data":images,"true_parts":parts,"true_coefficients":coef,"display_unit_norm_parts":display_parts,
            "display_rescaled_coefficients":display_coeff,
            "part_cosines":(parts/np.linalg.norm(parts,axis=0)).T@display_parts,
            "zero_initialization":{"gradient_A":ze@zeroB/images.size,"gradient_B":ze.T@zeroA/images.size,
              "mse":np.mean(ze**2),"after_one_projected_step_mse":np.mean(ze**2)}})
mf["nmf"]=nmf
term=np.array([[4.,0.],[3.,0.],[0.,5.],[0.,4.]])
tu,ts,tv=np.linalg.svd(term,full_matrices=False)
mf["topic_example"]={"term_document":term,"singular_values":ts,"rank1_reconstruction":np.outer(tu[:,0]*ts[0],tv[0]),
    "rank1_sse":np.sum(ts[1:]**2),"rank2_sse":np.sum((term-(tu*ts)@tv)**2)}
results={"config":{"dtype":"numpy float64","data_orientation":"rows are observations except term_document rows are words",
    "pca_covariance_divisor":"n","MF_objective":"sum observed squared error / (2 * observed count)",
    "NMF_objective":"0.5 * mean((A @ B.T - X)**2)","scripts":"experiments/morning-factorization2026-examples.py"},
    "pca":pca,"matrix_factorization":mf}
(OUT/"results.json").write_text(json.dumps(plain(results),ensure_ascii=False,indent=2),encoding="utf-8")
np.savez(OUT/"data-and-models.npz",pca_X=X,pca_shifted=Xs,class_train=train,class_train_y=yt,class_test=test,
         class_test_y=test_y,ratings_observed=observed,ratings_mask=mask,ratings_truth_for_scoring=truth,
         nmf_images=images,nmf_A=nmf["A"],nmf_B=nmf["B"])
print(json.dumps(plain({"PCA":{"sse":pca["rank1_sse"],"shifted_uncentered_sse":pca["shifted"]["uncentered_sse"],
    "class_accuracy":{k:v["test_accuracy"] for k,v in study.items()},"autoencoder_sse":ae["sse"]},
    "MF":{"rank2_hidden":rank2["heldout_prediction"],"rank1_observed_mse":rank1["observed_mse"],
          "zero_fill_hidden":zerofill[2,3],"ambiguous_predictions":[r["prediction"] for r in amb_runs],
          "NMF_mse":nmf["mse"],"NMF_part_cosines":nmf["part_cosines"]}}),ensure_ascii=False,indent=2),flush=True)

# All plotted values come from the arrays above.
fig,axes=plt.subplots(1,3,figsize=(15,4.6))
for ax,data,hat,title,axis,center in [
    (axes[0],X,recon,"原四點：SSE = 2",fit["axes"][:,0],np.zeros(2)),
    (axes[1],Xs,reconstruct(Xs,shift_fit,1),"平移後先中心化：SSE = 2",fit["axes"][:,0],mu),
    (axes[2],Xs,unc_recon,"直接分解未中心化資料：SSE = 18",u,np.zeros(2))]:
    ax.scatter(data[:,0],data[:,1],s=70,color=BLUE,label="原資料",zorder=3)
    ax.scatter(hat[:,0],hat[:,1],s=65,marker="x",color=ORANGE,label="重建",zorder=3)
    for a,b in zip(data,hat):ax.plot([a[0],b[0]],[a[1],b[1]],color=GRAY,linestyle=":")
    extent=4 if center.any() or data is X else 18
    line=center+np.linspace(-extent,extent,100)[:,None]*axis
    ax.plot(line[:,0],line[:,1],color=GREEN,alpha=.6)
    ax.set(xlabel="特徵 1",ylabel="特徵 2",title=title);ax.set_aspect("equal",adjustable="box");ax.grid(alpha=.2)
axes[0].legend(loc="upper left");fig.tight_layout();savefig(fig,"pca-centering.png")

fig,axes=plt.subplots(1,2,figsize=(12,4.5))
axes[0].plot(angles,angle_var,color=BLUE);axes[1].plot(angles,angle_sse,color=ORANGE)
for ax in axes:ax.axvline(45,color=GRAY,linestyle=":");ax.set_xlabel("方向角度（度）");ax.grid(alpha=.2);ax.set_xticks([0,45,90,135,180])
axes[0].set(ylabel="投影後的變異數",title="45° 留下最多變化：4.5")
axes[1].set(ylabel="四點重建平方誤差和",title="同一個 45°，重建 SSE 最小：2")
fig.tight_layout();savefig(fig,"pca-angle.png")

fig,axes=plt.subplots(1,3,figsize=(14,4.5))
for ax,data,pfit,label in [(axes[0],X,fit,"原數值"),(axes[1],Xu,ufit,"第二特徵改用 100 倍數值"),(axes[2],Z,zfit,"各欄除以自己的標準差")]:
    hat=reconstruct(data,pfit,1)
    ax.scatter(data[:,0],data[:,1],s=65,color=BLUE)
    ax.scatter(hat[:,0],hat[:,1],s=60,marker="x",color=ORANGE)
    for a,b in zip(data,hat):ax.plot([a[0],b[0]],[a[1],b[1]],color=GRAY,linestyle=":")
    ax.set(xlabel="特徵 1",ylabel="特徵 2",title=label+"\nPC1 比例 "+f'{100*pfit["variance_ratio"][0]:.4f}%')
    ax.grid(alpha=.2)
fig.tight_layout();savefig(fig,"pca-units.png")

fig,axes=plt.subplots(1,2,figsize=(12,4.8))
for lab,col in [(0,BLUE),(1,ORANGE)]:
    keep=test_y==lab
    axes[0].scatter(test[keep,0],test[keep,1],s=13,alpha=.35,color=col,label=f"類別 {lab} 測試")
    axes[0].scatter(train[yt==lab,0],train[yt==lab,1],s=100,color=col,marker="x")
    axes[1].hist(((test-cf["mean"])@cf["axes"][:,0])[keep],bins=np.linspace(-4,4,17),
                 histtype="step",linewidth=3 if lab==0 else 1.8,linestyle="-" if lab==0 else "--",
                 color=col,label=f"類別 {lab}")
axes[0].set(xlabel="大幅變動的 x",ylabel="決定類別的 y",title="二維保留分類線索：測試 100%")
axes[1].set(xlabel="PC1 分數",ylabel="測試資料筆數",title="PC1 留下 99.2063% 變異，分類 50%")
for ax in axes:ax.legend();ax.grid(alpha=.2)
fig.tight_layout();savefig(fig,"pca-class-signal.png")

fig,axes=plt.subplots(1,2,figsize=(11,4.4))
axes[0].plot([t["step"] for t in ae["trace"]],[t["sse"] for t in ae["trace"]],marker="o",color=BLUE)
axes[0].axhline(2,color=ORANGE,linestyle="--",label="PCA 的 SSE = 2")
axes[0].set(xlabel="梯度更新次數",ylabel="重建 SSE",title="線性自編碼器實際訓練");axes[0].legend();axes[0].grid(alpha=.2)
axes[1].imshow(ae["product"],vmin=0,vmax=1,cmap="Blues")
for i in range(2):
    for j in range(2):axes[1].text(j,i,f'{ae["product"][i,j]:.6f}',ha="center",va="center")
axes[1].set(xticks=[0,1],yticks=[0,1],title="編碼矩陣 × 解碼矩陣");fig.tight_layout();savefig(fig,"pca-autoencoder.png")

from matplotlib.patches import Rectangle
def heat(ax,A,title,missing=None,observed_outline=None,vmin=0,vmax=4):
    ax.imshow(A,cmap="YlGnBu",vmin=vmin,vmax=vmax)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            label="?" if missing is not None and not missing[i,j] else f"{0.0 if abs(A[i,j])<0.005 else A[i,j]:.2f}"
            ax.text(j,i,label,ha="center",va="center",color="white" if A[i,j]>2.6 and label!="?" else "black",fontsize=12)
            if observed_outline is not None and observed_outline[i,j]:
                ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,edgecolor=ORANGE,linewidth=2))
    ax.set(title=title,xticks=np.arange(A.shape[1]),yticks=np.arange(A.shape[0]))
fig,axes=plt.subplots(1,3,figsize=(13,4.2))
heat(axes[0],observed,"提供給模型的 11 格",missing=mask)
heat(axes[1],rank2["prediction"],"遮罩 rank 2：空格預測 3")
heat(axes[2],zerofill,"把空格當 0 的 rank 2 SVD")
for ax in axes:ax.set(xlabel="物品",ylabel="使用者");ax.add_patch(Rectangle((2.5,1.5),1,1,fill=False,edgecolor=ORANGE,linewidth=2))
fig.tight_layout();savefig(fig,"mf-missing-mask.png")

fig,axes=plt.subplots(2,3,figsize=(11,7))
for i,A in enumerate(amb_exact):heat(axes[0,i],A,f"精確解 a = {[1,2,4][i]}",observed_outline=amb_mask)
for i,r in enumerate(amb_runs):heat(axes[1,i],r["prediction"],f'實際訓練 seed {r["seed"]}',observed_outline=amb_mask)
fig.suptitle("只有對角線兩格已知：橘框都能吻合，另外兩格會改變",y=1.02)
fig.tight_layout();savefig(fig,"mf-ambiguous.png")

fig,axes=plt.subplots(2,2,figsize=(7.5,7))
for ax,im,title in [(axes[0,0],v,"資料使用的直線"),(axes[0,1],h,"資料使用的橫線"),
    (axes[1,0],display_parts[:,0].reshape(5,5),"學到的部件 1（範數調為 1）"),
    (axes[1,1],display_parts[:,1].reshape(5,5),"學到的部件 2（範數調為 1）")]:
    ax.imshow(im,cmap="gray",vmin=0,vmax=1 if "資料" in title else display_parts.max())
    ax.set(title=title,xticks=[],yticks=[])
fig.tight_layout();savefig(fig,"nmf-components.png")

fig,axes=plt.subplots(3,4,figsize=(11,8))
for i in range(6):
    row=i//2;col=(i%2)*2
    for ax,img,title in [(axes[row,col],images[i].reshape(5,5),f"輸入 {i+1}"),
                        (axes[row,col+1],nmf["prediction"][i].reshape(5,5),f"重建 {i+1}")]:
        ax.imshow(img,cmap="gray",vmin=0,vmax=4);ax.set(title=title,xticks=[],yticks=[])
fig.tight_layout();savefig(fig,"nmf-reconstruction.png")

fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for m,label,col in [(rank2,"rank 2",BLUE),(rank1,"rank 1",ORANGE)]:
    axes[0].semilogy([t["step"] for t in m["trace"]],[t["observed_mse"] for t in m["trace"]],marker="o",label=label,color=col)
axes[0].set(xlabel="更新次數",ylabel="已知格子的 MSE",title="同一組 11 格，rank 的選擇改變結果");axes[0].legend()
axes[1].semilogy([t["step"] for t in nmf["trace"]],[t["mse"] for t in nmf["trace"]],marker="o",color=GREEN,label="正值隨機初始")
axes[1].axhline(nmf["zero_initialization"]["mse"],color=GRAY,linestyle="--",label="全零初始：梯度為 0")
axes[1].set(xlabel="更新次數",ylabel="全部像素的 MSE",title="非負矩陣分解的初始化");axes[1].legend()
from matplotlib.ticker import FuncFormatter
for ax in axes:
    ax.grid(alpha=.2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos: f"{value:.0e}"))
fig.tight_layout();savefig(fig,"factorization-training.png")
print("Saved results, data, and 10 figures.",flush=True)
