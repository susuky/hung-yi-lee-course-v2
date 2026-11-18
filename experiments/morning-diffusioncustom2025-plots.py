"""Render saved CPU results for the 2025 HW9 lesson; does not train models."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]
P="morning-diffusioncustom2025"
OUT=ROOT/f"experiments/output/{P}"
ASSET=ROOT/f"assets/figures/{P}"
ASSET.mkdir(parents=True,exist_ok=True)
r=json.loads((OUT/"results.json").read_text())
m=json.loads((OUT/"mechanics.json").read_text())
a=np.load(OUT/"arrays.npz")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.titlesize":14,
                     "axes.labelsize":12,"figure.facecolor":"white","savefig.facecolor":"white"})
COLORS=["#68727e","#1675a9","#db7d2a","#8b4bac"]
LABELS=["Before","Token only","Token + K/V","Token + Q/K/V/O"]
COND=["Plain","Snow","Jungle","Sunglasses"]
paths=[]

def finish(fig,name):
    path=ASSET/f"{name}.png"
    fig.savefig(path,dpi=150,bbox_inches="tight")
    plt.close(fig)
    with Image.open(path) as im: size=list(im.size)
    paths.append({"path":path.relative_to(ROOT).as_posix(),"size":size})

def tile(ax,im,title=None):
    if im.ndim==3 and im.shape[0] in (3,4):im=im[:3].transpose(1,2,0)
    ax.imshow(np.clip(im,0,1),interpolation="nearest",vmin=0,vmax=1)
    ax.set_xticks([]);ax.set_yticks([])
    if title:ax.set_title(title,pad=7)
    for s in ax.spines.values():s.set_visible(False)

# The five original reference photographs, kept separate from synthetic data.
fig,axes=plt.subplots(1,5,figsize=(15,3.3))
for i in range(4):
    path=ROOT/f"sources/data/{P}/data/custom_diffusion/{i+1}.jpg"
    tile(axes[i],np.asarray(Image.open(path))/255,f"Custom reference {i+1}")
tile(axes[4],np.asarray(Image.open(ROOT/f"sources/data/{P}/data/blip_diffusion/0.jpg"))/255,"BLIP reference")
fig.suptitle("Original homework inputs: four statue views and one corgi",y=1.02)
finish(fig,"official-references")

# Dataset roles: twelve base identities and two genuinely new palettes.
fig,axes=plt.subplots(4,4,figsize=(9,10))
for i in range(12):tile(axes.flat[i],a["base_references"][i],f"Base ID {i}")
tile(axes[3,0],a["custom_references"][0],"New A: four references")
tile(axes[3,1],a["reference_novel_input"][0],"New B: one reference")
tile(axes[3,2],a["novel_targets_four_conditions"][1],"A / snow target")
tile(axes[3,3],a["reference_targets"][3],"B / sunglasses target")
fig.suptitle("Base training uses IDs 0–11; novel targets enter scoring only",y=.995)
fig.tight_layout(rect=(0,0,1,.97))
finish(fig,"local-data")

# Actual fixed codec, and a disjoint scoring mask.
im=a["custom_references"][0]
small=(im*2-1).reshape(3,8,2,8,2).mean((2,4))
q=np.asarray(r["config"]["Q"])
z=.5*np.einsum("kc,chw->khw",q,small)
mask=np.zeros((8,8));mask[2:6,2:6]=1;mask[3,2:6]=0
fig,axes=plt.subplots(1,6,figsize=(16,3.5))
tile(axes[0],im,"16 × 16 RGB")
for k in range(4):
    plot=axes[k+1].imshow(z[k],cmap="coolwarm",vmin=-.75,vmax=.75,interpolation="nearest")
    axes[k+1].set_title(f"Latent channel {k}")
    axes[k+1].set_xticks([]);axes[k+1].set_yticks([])
axes[5].imshow(mask,cmap="Blues",vmin=0,vmax=1,interpolation="nearest")
axes[5].set_title("12 identity cells\n52 instruction cells")
axes[5].set_xticks([]);axes[5].set_yticks([])
fig.colorbar(plot,ax=list(axes[1:5]),orientation="horizontal",fraction=.10,pad=.13,label="Latent value (common scale)")
finish(fig,"codec-and-metrics")

fig,axes=plt.subplots(1,2,figsize=(12,4.4))
bh=r["base_history"]
for k,label,color in [("token_condition_loss","Token conditioning","#1675a9"),("reference_condition_loss","Reference conditioning","#db7d2a")]:
    axes[0].plot([x["step"] for x in bh],[x[k] for x in bh],label=label,color=color,marker=".",lw=2)
axes[0].set(title="Base: fixed noise and timesteps",xlabel="Optimizer updates",ylabel="Spatial-denominator loss",yscale="log")
axes[0].legend()
for j,x in enumerate(r["adaptation"]):
    axes[1].plot([v["step"] for v in x["history"]],[v["fixed_masked_objective"] for v in x["history"]],
                 label=LABELS[j+1],color=COLORS[j+1],marker=".",lw=2)
axes[1].set(title="Adaptation: four plain references",xlabel="Optimizer updates",ylabel="Fixed masked loss")
axes[1].legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,fontsize=10)
for ax in axes:ax.grid(alpha=.2)
fig.tight_layout()
finish(fig,"training-loss")

keys=["novel_targets_four_conditions","before_customization","token_only_generated","token_kv_generated","token_qkvo_generated"]
rows=["Target","Before","Token only","Token + K/V","Token + Q/K/V/O"]
fig,axes=plt.subplots(5,4,figsize=(10,11))
for i,key in enumerate(keys):
    for j in range(4):
        tile(axes[i,j],a[key][j],COND[j] if i==0 else None)
        if j==0:axes[i,j].set_ylabel(rows[i],rotation=0,labelpad=58,ha="right",va="center")
fig.suptitle("Same initial noise for each condition across methods; all outputs retained",y=.995)
fig.tight_layout(rect=(0,0,1,.97))
finish(fig,"customization-grid")

new=[r["generation_scores"]["before_customization"]]+[v["all_four_condition_scores"] for v in r["adaptation"]]
old=[r["generation_scores"]["two_old_identity_base_scores"]]+[v["two_old_identity_scores"] for v in r["adaptation"]]
fig,axes=plt.subplots(1,2,figsize=(12,4.8))
for j,v in enumerate(new):
    axes[0].scatter(v["identity_rgb_mse"],v["instruction_region_rgb_mse"],c=COLORS[j],s=90,label=LABELS[j])
axes[0].set(xlabel="New A: identity RGB MSE",ylabel="New A: instruction-region RGB MSE",title="Four conditions, lower is better")
axes[0].legend(loc="upper right")
xs=np.arange(4)
axes[1].bar(xs-.17,[v["identity_rgb_mse"] for v in old],width=.34,color="#1675a9",label="Identity")
axes[1].bar(xs+.17,[v["instruction_region_rgb_mse"] for v in old],width=.34,color="#db7d2a",label="Instruction region")
axes[1].set_xticks(xs,["Before","Token","K/V","Q/K/V/O"])
axes[1].set(title="Two old identities after adaptation",ylabel="RGB MSE",ylim=(0,.11))
axes[1].legend()
for ax in axes:ax.grid(axis="y",alpha=.2)
fig.tight_layout()
finish(fig,"identity-instruction")

fig,axes=plt.subplots(2,5,figsize=(13,5.4))
tile(axes[0,0],a["reference_novel_input"][0],"Input: new B")
axes[1,0].axis("off")
axes[1,0].text(.08,.65,"12 base identities\ntrained the encoder.\n\nNew B: 0 updates",va="center",fontsize=11,transform=axes[1,0].transAxes)
for j in range(4):
    tile(axes[0,j+1],a["reference_targets"][j],COND[j]+" target")
    tile(axes[1,j+1],a["reference_generated"][j],"Generated")
fig.tight_layout()
finish(fig,"reference-route")

fig,axes=plt.subplots(2,6,figsize=(14,5.1))
labels=["Initial noise","After call 1","After call 8","After call 16","After call 24","After call 32"]
for j in range(6):
    tile(axes[0,j],a["token_kv_denoising_frames"][j,1],labels[j])
    tile(axes[1,j],a["reference_denoising_frames"][j,3])
axes[0,0].set_ylabel("A: K/V\nSnow",rotation=0,labelpad=20,ha="right",va="center")
axes[1,0].set_ylabel("B: reference\nSunglasses",rotation=0,labelpad=20,ha="right",va="center")
fig.suptitle("Actual decoded intermediate latents from the saved 32-call traces",y=1.02)
fig.tight_layout()
finish(fig,"denoising-trajectory")

fig,axes=plt.subplots(5,4,figsize=(10,11))
for i,x in enumerate(r["sampler_settings"]):
    for j in range(4):
        tile(axes[i,j],a[x["key"]][j],COND[j] if i==0 else None)
        if j==0:axes[i,j].set_ylabel(f'g={x["guidance"]:g}\n{x["steps"]} calls',rotation=0,labelpad=35,va="center")
fig.suptitle("Same K/V adapter and initial noises; change only guidance or call count",y=.995)
fig.tight_layout(rect=(0,0,1,.97))
finish(fig,"sampling-settings")

fig,axes=plt.subplots(3,6,figsize=(15,7.7))
titles=["ID 0 / plain","ID 0 / jungle","ID 1 / plain","Arithmetic result","Direct ID 1 / jungle","Target"]
pal=a["base_palettes"][1]
target=np.broadcast_to(np.array([.15,.40,.22])[:,None,None],(3,8,8)).copy()
for y in range(2,6):
    for x in range(2,6):target[:,y,x]=pal[(x-2)%2]
target[:,3,3:5]=.04
for i,g in enumerate([1,3,8]):
    key=f"arithmetic_guidance_{g}"
    for j in range(6):
        im=a[key][j] if j<4 else a[key+"_direct"][0] if j==4 else target
        tile(axes[i,j],im,titles[j] if i==0 else None)
    axes[i,0].set_ylabel(f"g = {g}",rotation=0,labelpad=20,ha="right",va="center")
fig.suptitle("Same initial latent; epsilon arithmetic is repeated at every denoising call",y=1.02)
fig.tight_layout()
finish(fig,"epsilon-arithmetic")

fig,axes=plt.subplots(1,3,figsize=(12,4.2))
mask=np.zeros((64,64));mask[1:63,1:63]=1
axes[0].imshow(mask,vmin=0,vmax=1,cmap="Blues")
axes[0].set(title="Official mask: 62 × 62 = 3,844",xlabel="64 latent columns",ylabel="64 latent rows")
err=np.array([[1,0],[2,-2],[0,1],[-1,1]])
im=axes[1].imshow(err,vmin=-2,vmax=2,cmap="coolwarm")
for i in range(4):
    for j in range(2):axes[1].text(j,i,str(err[i,j]),ha="center",va="center",fontsize=18)
axes[1].set(xticks=[0,1],xticklabels=["Site 0","Site 1"],yticks=range(4),yticklabels=[f"Channel {i}" for i in range(4)],title="Errors at two valid positions")
axes[2].axis("off")
axes[2].text(.02,.8,"Sum of 8 squared errors = 12\n\nNotebook: 12 / 2 = 6\n\nPer-coordinate MSE: 12 / 8 = 1.5\n\nGradient at a valid site: error",fontsize=15,va="top",transform=axes[2].transAxes)
fig.tight_layout()
finish(fig,"mask-loss")

# Manual attention outputs and gradients use the saved autograd calculation.
att=m["attention"]

# Two 30-image banks, drawn from files actually written to disk.
fig,axes=plt.subplots(6,10,figsize=(15,9.7))
for row in range(6):
    for col in range(10):
        bank="local-custom/results_custom_diffusion" if col<5 else "local-reference/results_blip_diffusion"
        idx=row*5+(col%5)
        path=OUT/bank/f"{idx}.jpg"
        tile(axes[row,col],np.asarray(Image.open(path))/255,f"{idx}.jpg")
fig.suptitle("Actual JPEG files: 30 Custom-route snow outputs | 30 Reference-route sunglasses outputs",y=.995)
fig.tight_layout(rect=(0,0,1,.97))
finish(fig,"sixty-exported-images")
(OUT/"figures.json").write_text(json.dumps(paths,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(paths))
