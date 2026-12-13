from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="2"
import io,json,pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
ROOT=pathlib.Path(__file__).resolve().parents[2]
EXP=ROOT/"experiments/autoencoder-2016"
OUT=ROOT/"assets/diagrams/autoencoder-2016"
OUT.mkdir(parents=True,exist_ok=True)
R30=json.loads((EXP/"results.json").read_text(encoding="utf-8"))
R=json.loads((EXP/"budget120/results.json").read_text(encoding="utf-8"))
M=json.loads((EXP/"mechanisms.json").read_text(encoding="utf-8"))
A=np.load(EXP/"budget120/arrays.npz")
D=np.load(EXP/"data.npz")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.titlesize":14,
                     "axes.labelsize":12,"figure.facecolor":"#fafbf9","axes.facecolor":"#fafbf9",
                     "axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"#fafbf9"})
colors={"pca2":"#6b7280","pca30":"#20567d","ae2":"#b6592d","ae30":"#168578","dae30":"#7a4eab","ae2_l2":"#ad405c"}
labels={"pca2":"PCA 2D","pca30":"PCA 30D","ae2":"AE 2D","ae30":"AE 30D","dae30":"Denoising AE 30D","ae2_l2":"AE 2D + code L2"}
manifest=[]
def save(fig,name,title):
    b=io.BytesIO();fig.savefig(b,format="png",dpi=135,bbox_inches="tight",pad_inches=.18)
    b.seek(0);im=Image.open(b).convert("RGB")
    if im.width>1600: im.resize((1600,round(im.height*1600/im.width)),Image.Resampling.LANCZOS).save(OUT/(name+".webp"),"WEBP",quality=92)
    else: im.save(OUT/(name+".webp"),"WEBP",quality=92)
    with Image.open(OUT/(name+".webp")) as final:
        manifest.append({"id":name,"path":(OUT/(name+".webp")).relative_to(ROOT).as_posix(),
                         "width":final.width,"height":final.height,"bytes":(OUT/(name+".webp")).stat().st_size,
                         "title":title,"source":"experiments/autoencoder-2016/budget120/results.json" if name not in ["01-curved-data","09-pool-unpool","10-convolution-transpose","13-pretraining-flow","14-contractive-jacobian"] else "experiments/autoencoder-2016/mechanisms.json"})
    plt.close(fig)
def digits_grid(rows, rowlabels, columns, name, title):
    fig,axes=plt.subplots(len(rows),len(columns),figsize=(12,max(3,len(rows)*1.23)))
    axes=np.array(axes).reshape(len(rows),len(columns))
    for i,row in enumerate(rows):
        for j,pic in enumerate(row):
            ax=axes[i,j];ax.imshow(np.asarray(pic).reshape(28,28),cmap="gray",vmin=0,vmax=1,interpolation="nearest")
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(columns[j],fontsize=11)
            if j==0:ax.set_ylabel(rowlabels[i],rotation=0,ha="right",va="center",labelpad=12,fontsize=11)
            for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle(title,y=1.01,fontsize=16);fig.subplots_adjust(wspace=.12,hspace=.18)
    save(fig,name,title)
# 1. An explicit curved one-dimensional construction.
curve=M["curve"];x=np.array(curve["data"]);pc=np.array(curve["pca_reconstruction"])
fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharex=True,sharey=True)
tt=np.linspace(-2.1,2.1,150)
for ax in axes:
    ax.plot(tt,tt**2,color="#b6c2bf",lw=1)
    ax.scatter(x[:,0],x[:,1],s=85,color="#20567d",label="Original points",zorder=4)
    ax.set(xlim=(-2.5,2.5),ylim=(-.5,5),xlabel="x1",ylabel="x2");ax.grid(alpha=.2)
for a,b in zip(x,pc):axes[0].plot([a[0],b[0]],[a[1],b[1]],"--",c="#b6592d")
axes[0].scatter(pc[:,0],pc[:,1],marker="x",s=130,c="#b6592d",label="PCA reconstruction",zorder=5)
axes[0].set_title("One PCA coordinate: MSE = 1.00");axes[0].legend(loc="upper center",fontsize=10)
axes[1].scatter(x[:,0],x[:,1],facecolors="none",edgecolors="#168578",s=220,lw=2,label="Decoder output",zorder=5)
axes[1].set_title("z = x1; decoder(z) = (z, z squared)\nMSE = 0.00 (constructed functions)")
axes[1].legend(loc="upper center",fontsize=10)
fig.tight_layout();save(fig,"01-curved-data","Five points on a curve: linear and nonlinear one-dimensional codes")
# 2. All four dev curves, fixed budgets and training curves.
fig,axes=plt.subplots(2,2,figsize=(12,8))
for ax,name in zip(axes.flat,["ae2","ae30","dae30","ae2_l2"]):
    h=R["models"][name]["history"][1:]
    ax.plot([q["epoch"]for q in h],[q["train_mse"]for q in h],"--",c=colors[name],lw=1.7,label="Training MSE")
    ax.plot([q["epoch"]for q in h],[q["dev_mse"]for q in h],c=colors[name],lw=2.2,label="Dev MSE")
    ax.axvline(30,c="#555",ls=":",lw=1.5,label="First budget: 30")
    be=R["models"][name]["best_epoch"]
    ax.plot(be,R["models"][name]["best_dev_mse"],"o",mfc="white",mec="#111",ms=7,label=f"Saved epoch: {be}")
    ax.set(title=labels[name],xlabel="Epoch",ylabel="Mean squared pixel error",ylim=(0,.08),xlim=(0,124))
    ax.grid(alpha=.2);ax.legend(fontsize=9)
fig.suptitle("Same initialization and data; training budget extended from 30 to 120",fontsize=16)
fig.tight_layout();save(fig,"02-training-curves","Four measured training and development curves")
# 3. Clean reconstruction: first occurrence of each true digit in the saved test order.
chosen=np.array([np.flatnonzero(D["test_y"]==digit)[0]for digit in range(10)])
if chosen.max()>=64:raise RuntimeError("Preview range must include every chosen example")
rows=[D["test_x"][chosen]/255]
names=["pca2","ae2","pca30","ae30","dae30"]
rows.extend([A[name+"_clean_preview"][chosen]for name in names])
digits_grid(rows,["Input"]+[labels[n]for n in names],[f"{i}\ntest {D['test_ids'][j]}"for i,j in enumerate(chosen)],
            "03-clean-reconstruction","Clean inputs and reconstructions — 120-epoch budget")
# 4. True labels used only to color the held-out codes.
fig,axes=plt.subplots(1,3,figsize=(13,4.8))
for ax,name in zip(axes,["pca2","ae2","ae2_l2"]):
    z=A[name+"_clean_code"]
    sc=ax.scatter(z[:,0],z[:,1],c=D["test_y"],cmap="tab10",vmin=-.5,vmax=9.5,s=7,alpha=.65,rasterized=True)
    ax.set(title=labels[name],xlabel="Code coordinate 1",ylabel="Code coordinate 2")
    ax.grid(alpha=.15)
fig.subplots_adjust(wspace=.31,right=.91,top=.83,bottom=.15)
cb=fig.colorbar(sc,ax=axes,cax=fig.add_axes([.94,.18,.015,.62]),ticks=range(10));cb.set_label("True digit (after fitting)")
fig.suptitle("2,000 held-out images; each model has its own coordinate scale",fontsize=15)
save(fig,"04-code-scatter","Two-dimensional codes colored with held-out digit labels")
# 5. A test MSE panel for each input condition.
names=["pca2","ae2","ae2_l2","pca30","ae30","dae30"]
conditions=["clean","mask30","mask60","gauss30"]
titles=["Clean","30% independent pixel masking","60% independent pixel masking","Gaussian noise: sigma 0.30, then clip"]
fig,axes=plt.subplots(2,2,figsize=(12,8))
for ax,condition,title in zip(axes.flat,conditions,titles):
    vals=[R["models"][n]["conditions"][condition]["mse"]for n in names]
    bars=ax.barh(range(len(names)),vals,color=[colors[n]for n in names])
    ax.set_yticks(range(len(names)),[labels[n]for n in names],fontsize=10)
    ax.invert_yaxis();ax.set(xlim=(0,.085),title=title,xlabel="Mean squared pixel error")
    for bar,val in zip(bars,vals):ax.text(val+.001,bar.get_y()+bar.get_height()/2,f"{val:.4f}",va="center",fontsize=10)
    ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
fig.suptitle("Same 2,000 clean targets in all four conditions",fontsize=16)
fig.tight_layout();save(fig,"05-condition-errors","Reconstruction error under four input conditions")
# 6. Follow exactly the same selected digits through a masked input.
chosen_noise=chosen[[0,1,2,3,4,5,7,9]]
rows=[D["test_x"][chosen_noise]/255,A["test_input_mask30"][chosen_noise]]
rows.extend([A[n+"_mask30_preview"][chosen_noise]for n in ["pca30","ae30","dae30"]])
digits_grid(rows,["Clean target","Masked input","PCA 30D","AE 30D","Denoising AE 30D"],
            [str(int(D["test_y"][j]))for j in chosen_noise],
            "06-denoising-reconstructions","30% independent masking — clean targets and actual reconstructions")
# 7. Full retrieval metrics, no cherry-picked totals.
names=["pixel","pca2","ae2","ae2_l2","pca30","ae30","dae30"]
fig,axes=plt.subplots(1,2,figsize=(13,5.4),sharey=True)
for ax,condition,title in zip(axes,["clean","mask30"],["Clean queries","30% masked queries"]):
    xs=np.arange(len(names));v1=[R["retrieval"][n+"_"+condition]["p_at_1"]for n in names]
    v5=[R["retrieval"][n+"_"+condition]["p_at_5"]for n in names]
    ax.bar(xs-.18,v1,.36,color="#20567d",label="Top 1")
    ax.bar(xs+.18,v5,.36,color="#eab76a",edgecolor="#805b25",hatch="//",label="Top 5")
    ax.set_xticks(xs,["Pixels","PCA 2","AE 2","AE 2\n+ L2","PCA 30","AE 30","DAE 30"],fontsize=10)
    ax.set(title=title,ylim=(0,1.05),ylabel="Fraction of neighbors with the same digit")
    ax.legend(loc="lower right",fontsize=10);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
fig.suptitle("500 held-out queries against the same 2,000 training references",fontsize=16)
fig.tight_layout();save(fig,"07-retrieval-scores","Same-digit nearest-neighbor precision in clean and masked queries")
# 8. Two deterministic example queries: first in order, then first pixel-wrong/DAE-right masked query.
ref_y=D["train_y"][:2000];query_y=D["test_y"][:500]
pix=A["pixel_mask30_neighbors"][:,0];dae=A["dae30_mask30_neighbors"][:,0]
cases=np.flatnonzero((ref_y[pix]!=query_y)&(ref_y[dae]==query_y))
qids=[0,int(cases[0])]
fig,axes=plt.subplots(8,6,figsize=(10,12.3))
rows_meta=[]
for block,qi in enumerate(qids):
    for j,name in enumerate(["pixel","pca30","ae30","dae30"]):
        row=block*4+j;ids=A[name+"_mask30_neighbors"][qi]
        pics=[A["test_input_mask30"][qi]]+[D["train_x"][k]/255 for k in ids]
        for col,pic in enumerate(pics):
            ax=axes[row,col];ax.imshow(pic.reshape(28,28),cmap="gray",vmin=0,vmax=1,interpolation="nearest")
            ax.set_xticks([]);ax.set_yticks([])
            if col==0:ax.set_ylabel(("Pixels" if name=="pixel" else labels[name])+f"\nquery {qi}",rotation=0,ha="right",va="center",labelpad=9,fontsize=10)
            title=f"Query: {int(query_y[qi])}" if col==0 else f"#{col}: {int(ref_y[ids[col-1]])}"
            ax.set_title(title,fontsize=10)
            if col>0:
                correct=ref_y[ids[col-1]]==query_y[qi]
                for spine in ax.spines.values():spine.set_visible(True);spine.set_color("#168578" if correct else "#b6592d");spine.set_linewidth(2)
        rows_meta.append({"query_index":qi,"original_test_id":int(D["test_ids"][qi]),"digit":int(query_y[qi]),
                          "method":name,"neighbor_train_indices":ids.tolist(),"neighbor_original_train_ids":D["train_ids"][ids].tolist(),
                          "neighbor_digits":ref_y[ids].tolist()})
fig.suptitle("Masked-query examples: first query, then first pixel-error/DAE-success case",fontsize=13,y=.998)
fig.subplots_adjust(left=.22,right=.99,top=.95,bottom=.02,hspace=.48,wspace=.12)
save(fig,"08-retrieval-examples","Two specified masked-query examples with their five nearest neighbors")
# 9. Max-pool, saved switches, and two expansion choices.
u=M["unpooling"]
fig,axes=plt.subplots(1,4,figsize=(13,4.3))
for ax,key,title in zip(axes,["input","pooled","unpooled","nearest_repeat"],["Input","2 x 2 max-pool","Unpool using switches","Nearest-neighbor repeat"]):
    mat=np.array(u[key]);ax.imshow(mat,cmap="Blues",vmin=0,vmax=9)
    for (i,j),v in np.ndenumerate(mat):ax.text(j,i,f"{v:g}",ha="center",va="center",fontsize=15,color="white"if v>5 else"#102a42")
    ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title,fontsize=12)
    for spine in ax.spines.values():spine.set_visible(False)
fig.suptitle("Saved maxima return to their old positions; repeat fills whole blocks",fontsize=15)
fig.tight_layout();save(fig,"09-pool-unpool","Numeric comparison of max pooling, switch unpooling, and nearest repetition")
# 10. Transpose convolution as three shifted contributions.
cv=M["convolution"];C=np.array(cv["matrix"]);contributions=C*np.array(cv["transpose_input"])[:,None]
fig,axes=plt.subplots(1,3,figsize=(13,4.7),gridspec_kw={"width_ratios":[1,1,1]})
for ax,mat,title in [(axes[0],C,"Forward matrix C"),(axes[1],contributions,"Each input spreads a shifted kernel"),(axes[2],np.array([cv["transpose_output"]]),"Column sums: transpose output")]:
    ax.imshow(mat,cmap="Blues",vmin=0,vmax=12,aspect="equal")
    for (i,j),v in np.ndenumerate(mat):ax.text(j,i,f"{v:g}",ha="center",va="center",fontsize=15,color="white"if v>6 else"#102a42")
    ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(mat.shape[0]),range(1,mat.shape[0]+1))
    ax.set_xlabel("Output position in the length-5 signal");ax.set_title(title,fontsize=11)
axes[0].set_ylabel("Forward output row");axes[0].set_xlabel("Input position in the length-5 signal");axes[1].set_ylabel("Input value: 1, 2, 3")
fig.suptitle("Kernel [1, 2, 3], stride 1: [1, 2, 3] becomes [1, 4, 10, 12, 9]",fontsize=14)
fig.tight_layout();save(fig,"10-convolution-transpose","Matrix transpose and overlapping contributions of a one-dimensional convolution")
# 11-12. Actual decoder outputs on central-quantile coordinate grids.
for name,num in [("ae2",11),("ae2_l2",12)]:
    z=A[name+"_train_code"];grid=A[name+"_grid_code"];pics=A[name+"_grid_images"].reshape(13,13,28,28)
    mosaic=pics.transpose(0,2,1,3).reshape(364,364)
    distance=A[name+"_grid_nearest_train_distance"];far=int(np.argmax(distance));gz=grid[far]
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),gridspec_kw={"width_ratios":[1,1.1]})
    axes[0].scatter(z[:,0],z[:,1],s=3,c="#20567d",alpha=.22,rasterized=True,label="12,000 training codes")
    axes[0].scatter(grid[:,0],grid[:,1],marker="+",c="#b6592d",s=15,label="169 grid positions")
    axes[0].scatter(*gz,s=100,facecolors="none",edgecolors="black",lw=2,label="Farthest grid point")
    axes[0].set(xlabel="Code coordinate 1",ylabel="Code coordinate 2",title=labels[name]+" — code locations")
    axes[0].legend(fontsize=8,loc="best");axes[0].grid(alpha=.2)
    axes[1].imshow(mosaic,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
    xs=grid[:13,0];ys=grid[::13,1]
    ticks=[0,3,6,9,12];axes[1].set_xticks([14+28*k for k in ticks],[f"{xs[k]:.1f}"for k in ticks])
    axes[1].set_yticks([14+28*k for k in ticks],[f"{ys[k]:.1f}"for k in ticks])
    axes[1].set(xlabel="Code coordinate 1",ylabel="Code coordinate 2",title="Decoder at every grid position")
    r,c=divmod(far,13);axes[1].add_patch(plt.Rectangle((c*28-.5,r*28-.5),28,28,fill=False,ec="#f7a33b",lw=2))
    fig.suptitle("Grid bounds: 1st to 99th percentile of each training-code coordinate",fontsize=14)
    fig.tight_layout();save(fig,f"{num:02d}-{name}-decoder-grid",labels[name]+" decoder grid and training-code coverage")
# 13. Which parameters change during actual staged pretraining.
p=M["pretraining_flow"];changes=p["fine_tuning"]["parameter_max_changes"]
fig,axes=plt.subplots(1,2,figsize=(11,4.6))
axes[0].bar(["E1 while E2 learns"],[p["stage2"]["first_encoder_max_parameter_change"]],color="#20567d")
axes[0].set(ylim=(0,.19),ylabel="Maximum absolute parameter change",title="Stage 2: first encoder frozen")
axes[0].text(0,.008,"0.000000",ha="center",fontsize=14)
vals=[changes["0.weight"],changes["2.weight"],changes["4.weight"]]
bars=axes[1].bar(["Encoder 1","Encoder 2","Classifier"],vals,color=["#20567d","#168578","#b6592d"])
axes[1].set(ylim=(0,.20),ylabel="Maximum absolute weight change",title="50 supervised updates: all layers move")
for b,v in zip(bars,vals):axes[1].text(b.get_x()+b.get_width()/2,v+.005,f"{v:.5f}",ha="center",fontsize=12)
fig.tight_layout();save(fig,"13-pretraining-flow","Measured parameter changes during layerwise pretraining and fine-tuning")
# 14. A two-by-three encoder Jacobian with the measured finite perturbation.
ca=M["contractive"];J=np.array(ca["jacobian"])
fig,axes=plt.subplots(1,2,figsize=(11,4.5))
axes[0].imshow(J,cmap="RdBu_r",vmin=-.5,vmax=.5,aspect="equal")
for (i,j),v in np.ndenumerate(J):axes[0].text(j,i,f"{v:+.4f}",ha="center",va="center",fontsize=15,color="white" if abs(v)>.3 else "#102a42")
axes[0].set_xticks(range(3),["Input 1","Input 2","Input 3"]);axes[0].set_yticks(range(2),["Code 1","Code 2"])
axes[0].set_title("Jacobian at x = [0.2, 0.4, 0.6]\nSquared Frobenius norm = 0.475302",fontsize=12)
xx=np.arange(2);actual=np.array(ca["actual_code_delta"])*1e5;linear=np.array(ca["linear_code_delta"])*1e5
axes[1].bar(xx-.18,actual,.36,label="Actual",color="#20567d")
axes[1].bar(xx+.18,linear,.36,label="Jacobian prediction",color="#eab76a",hatch="//",edgecolor="#805b25")
axes[1].set_xticks(xx,["Code 1","Code 2"]);axes[1].set(ylabel="Code change (units of 0.00001)",title="Increase input 1 by 0.0001",ylim=(0,2.8))
axes[1].legend(fontsize=10);axes[1].grid(axis="y",alpha=.2)
fig.tight_layout();save(fig,"14-contractive-jacobian","Encoder sensitivity computed analytically, by autograd, and with a small input change")
# Small numeric tables used directly by the lesson and notebook.
numeric={"chosen_digit_test_indices":chosen.tolist(),"chosen_original_test_ids":D["test_ids"][chosen].tolist(),
         "retrieval_example_rule":"First test query; then first masked query in saved order where pixels miss and denoising AE gets top-1 digit right.",
         "retrieval_examples":rows_meta,
         "clean_test_mse":{name:{"budget30":R30["models"][name]["conditions"]["clean"]["mse"],"budget120":R["models"][name]["conditions"]["clean"]["mse"]}for name in R["models"]},
         "best_epochs":{name:v.get("best_epoch")for name,v in R["models"].items()},
         "condition_mse":{name:{c:v["conditions"][c]["mse"]for c in conditions}for name,v in R["models"].items()},
         "baselines":R["baselines"],"grid_examples":{}}
for name in ["ae2","ae2_l2"]:
    dist=A[name+"_grid_nearest_train_distance"];i=int(np.argmax(dist))
    numeric["grid_examples"][name]={"farthest_grid_index":i,"code":A[name+"_grid_code"][i].tolist(),"nearest_training_code_distance":float(dist[i])}
(OUT/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
(EXP/"figure-values.json").write_text(json.dumps(numeric,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"figures":manifest,"values":numeric},ensure_ascii=False))
