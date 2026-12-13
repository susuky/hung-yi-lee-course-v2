"""Regenerate every companion figure from the completed, saved experiment."""
from pathlib import Path
import json, numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import ROOT, load_trained, tensor
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","savefig.facecolor":"white"})
COLORS=["#2768a8","#c05b2a","#168578"]
def save(fig,name):
    path=ROOT/"figures"/(name+".png")
    fig.savefig(path,dpi=170,bbox_inches="tight");plt.close(fig);return path
def grid(images,titles,rows,filename,values=None):
    nr,nc=len(rows),len(titles)
    fig,axes=plt.subplots(nr,nc,figsize=(nc*2.0,nr*2.0),squeeze=False)
    for r in range(nr):
        for c in range(nc):
            ax=axes[r,c];ax.imshow(np.asarray(images[r][c]).squeeze(),cmap="gray",vmin=-1,vmax=1,interpolation="nearest")
            ax.set_xticks([]);ax.set_yticks([])
            if r==0:ax.set_title(titles[c],fontsize=11,pad=9)
            if c==0:ax.set_ylabel(rows[r],fontsize=10)
            if values is not None and values[r][c] is not None:ax.set_xlabel(f"MSE {values[r][c]:.5f}",fontsize=9)
    fig.tight_layout(h_pad=.8,w_pad=.5);return save(fig,filename)
def main():
    (ROOT/"figures").mkdir(exist_ok=True)
    d=json.loads((ROOT/"results/results.json").read_text(encoding="utf-8"))
    a=np.load(ROOT/"results/arrays.npz");raw=np.load(ROOT/"data/mnist-subset.npz")
    torch.set_num_threads(2);g,e=load_trained()
    x=tensor(raw["x_test"]).numpy();idx=a["display_indices"]
    files=[]
    h=d["history"];fig,ax=plt.subplots(figsize=(8,4.3))
    ax.plot([v["step"] for v in h],[v["validation_mse_01"] for v in h],marker="o",ms=4,color=COLORS[0])
    ax.scatter([d["best_step"]],[d["best_validation_mse"]],s=90,facecolor=COLORS[2],zorder=5,label="Selected on 800 validation images")
    ax.set(xlabel="Encoder update",ylabel="Mean pixel MSE on [0,1]",title="Fixed generator; only the encoder learns",ylim=(0,.11))
    ax.legend(frameon=False);ax.grid(alpha=.2);fig.tight_layout();files.append(save(fig,"encoder-validation"))
    for lo,hi in [(0,5),(5,10)]:
        rows=[];vals=[]
        for j in idx[lo:hi]:
            rows.append([x[j],a["hybrid_image_0"][j],a["random_image_100"][j],a["hybrid_image_100"][j]])
            vals.append([None,a["test_encoder_mse"][j],a["test_random_mse"][j],a["test_hybrid_mse"][j]])
        files.append(grid(rows,["Original","Encoder only","Random + 100","Encoder + 100"],[f"Digit {v}" for v in range(lo,hi)],f"reconstruction-{lo}-{hi-1}",vals))
    fig,ax=plt.subplots(figsize=(8,4.5))
    for key,label,color in [("random_history","Random initialization",COLORS[1]),("hybrid_history","Encoder initialization",COLORS[2])]:
        rows=d[key];ax.plot([v["step"] for v in rows],[v["mean_mse"] for v in rows],marker="o",label=label,color=color)
    ax.axhline(d["test"]["encoder_only_mse"],color=COLORS[0],ls="--",lw=1,label="Encoder only")
    ax.set(xlabel="Latent-vector Adam updates",ylabel="Mean pixel MSE on [0,1]",title="Same 200 test images; 100 updates per image",ylim=(0,.13))
    ax.legend(frameon=False);ax.grid(alpha=.2);fig.tight_layout();files.append(save(fig,"inversion-curves"))
    fig,ax=plt.subplots(figsize=(10,4.8));cls=d["test"]["per_class"];pos=np.arange(10);w=.25
    for k,(name,label) in enumerate([("encoder_mse","Encoder only"),("random_mse","Random + 100"),("hybrid_mse","Encoder + 100")]):
        ax.bar(pos+(k-1)*w,[r[name] for r in cls],width=w,color=COLORS[k],label=label)
    ax.set(xticks=pos,xlabel="Digit (20 test images each)",ylabel="Mean pixel MSE on [0,1]",title="All ten classes, selected before reconstruction",ylim=(0,.026))
    ax.legend(ncol=3,frameon=False,loc="upper center");ax.grid(axis="y",alpha=.2);fig.tight_layout();files.append(save(fig,"per-class-errors"))
    for key,label in [("edits","attribute"),("random_direction_edits","random-control")]:
        for lo,hi in [(0,5),(5,10)]:
            files.append(grid(a[key][lo:hi],[f"alpha = {v:g}" for v in a["alpha"]],[f"Start: {v}" for v in range(lo,hi)],f"{label}-{lo}-{hi-1}"))
    gp=((a["generated_image_100"]-a["generated_x"])/2)**2
    per_pix=gp.mean(axis=(1,2,3))
    per_lat=((a["generated_fit"]-a["generated_z"])**2).mean(axis=1)
    for lo,hi in [(0,10),(10,20)]:
        rows=[];values=[]
        for j in range(lo,hi):
            rows.append([a["generated_x"][j],a["generated_image_0"][j],a["generated_image_100"][j]])
            values.append([None,float((((a["generated_image_0"][j]-a["generated_x"][j])/2)**2).mean()),float(per_pix[j])])
        files.append(grid(rows,["Known G(z) target","Encoder only","Encoder + 100"],[f"Target {j}" for j in range(lo,hi)],f"generated-targets-{lo}-{hi-1}",values))
    fig,ax=plt.subplots(figsize=(7.6,4.8))
    ax.scatter(per_pix,per_lat,color=COLORS[2],s=45)
    for j in range(len(per_pix)):
        offset={6:(-12,8),9:(-12,-10)}.get(j,(4,3))
        ax.annotate(str(j),(per_pix[j],per_lat[j]),xytext=offset,textcoords="offset points",fontsize=8)
    ax.set(xlabel="Reconstructed-image MSE on [0,1]",ylabel="Mean squared latent-coordinate error",title="20 generated targets: similar images, different fitted codes")
    ax.grid(alpha=.2);fig.tight_layout();files.append(save(fig,"image-versus-latent-error"))
    fig,axes=plt.subplots(1,3,figsize=(10,3.7))
    for ax,key,title in zip(axes,["P","Q","D_star"],["P: data + encoder","Q: prior + generator","Optimal discriminator"]):
        vals=np.array(d["joint"][key]);ax.imshow(vals,vmin=0,vmax=1,cmap="Blues")
        for i in range(2):
            for j in range(2):ax.text(j,i,f"{vals[i,j]:.2f}",ha="center",va="center",fontsize=17,color="white" if vals[i,j]>.6 else "#172f4d")
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["z = 0","z = 1"],yticklabels=["x = 0","x = 1"],title=title)
    fig.suptitle("Matching both marginals still leaves detectable pair structure",fontsize=13)
    fig.tight_layout();files.append(save(fig,"joint-distributions"))
    inf=d["information"];fig,ax=plt.subplots(figsize=(8,4.5))
    ax.plot(inf["p_correct"],inf["lower_bound_nats"],marker="o",color=COLORS[2],label="H(c) - cross-entropy")
    ax.axhline(inf["H_c_nats"],ls="--",color=COLORS[0],label="H(c) = ln(10)")
    ax.set(xlabel="Probability Q assigns to the sampled category",ylabel="Variational lower bound (nats)",title="A ten-category code: learning to recover c",xlim=(0,1.02),ylim=(-.1,2.5))
    ax.legend(frameon=False,loc="lower right");ax.grid(alpha=.2);fig.tight_layout();files.append(save(fig,"information-bound"))
    fig,axes=plt.subplots(1,5,figsize=(10,2.8))
    original=np.array([[.1,.8,.4]]);recon=np.array([[.2,.7,.3]]);edited=np.array([[.2,.2,.9]]);mask=np.array([[0,.5,1.]]);final=mask*edited+(1-mask)*original
    for ax,v,title in zip(axes,[original,recon,edited,mask,final],["Original X","Reconstruction","Edited reconstruction","Mask M","Final blend"]):
        ax.imshow(v,cmap="gray",vmin=0,vmax=1,aspect="equal")
        for j,n in enumerate(v[0]):ax.text(j,0,f"{n:.1f}",ha="center",va="center",color="white" if n<.45 else "black",fontsize=12)
        ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title,fontsize=10)
    fig.suptitle("Illustrative three-pixel blend: M * edited + (1-M) * original",fontsize=12);fig.tight_layout();files.append(save(fig,"masked-blending"))
    metadata=[{"file":str(p.relative_to(ROOT)).replace("\\","/"),"bytes":p.stat().st_size} for p in files]
    (ROOT/"results/figure-manifest.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(files),"files":metadata},indent=2))
if __name__=="__main__":main()
